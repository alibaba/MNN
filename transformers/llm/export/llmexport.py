import os
import json
import glob
import warnings
import argparse
import tempfile
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION'] = 'python'

import onnx
import torch

from utils.package_writer import pack_model, register_file_region
from utils.model import LlmModel, EmbeddingModel
from utils.tokenizer import LlmTokenizer
from utils.spinner import spinner_run
from utils.custom_op import FakeLinear
from utils.onnx_rebuilder import OnnxRebuilder
from utils.mnn_converter import MNNConverter
from utils.awq_quantizer import AwqQuantizer
from utils.smooth_quantizer import SmoothQuantizer
from utils.omni_quantizer import OmniQuantizer
from utils.qat import QATLoader
from utils.torch_utils import onnx_export


class LlmExporter(torch.nn.Module):
    '''
    Base class for all llm model export. Inherits from [`torch.nn.Module`].
    '''
    def __init__(self, args):
        super().__init__()
        self.init_from_args(args)
        self.qat_loader = QATLoader(args.path, args) if getattr(args, 'qat', False) else None
        self.load_model(args.path)

    def init_from_args(self, args):
        if args.smooth and args.omni:
            raise ValueError('--smooth and --omni cannot be used together; choose one quantization calibration method.')
        self.args = args
        self.max_new_tokens = 1024
        self.dst_name = 'llm'
        self.exported_tokenizer_file = 'tokenizer.mtok'
        # load config from args
        self.onnx_path = os.path.join(getattr(self.args, 'work_path', self.args.dst_path), 'onnx')
        if args.lm_quant_bit is None:
            self.args.lm_quant_bit = self.args.quant_bit
        if args.lm_quant_block is None:
            self.args.lm_quant_block = self.args.quant_block
        if not getattr(self.args, 'transformer_c4', True):
            # C4 fusion disabled for older runtimes: none of the ops that need
            # MNN_SUPPORT_TRANSFORMER_FUSE (FusedLinear, gate_fold) may be emitted.
            self.args.fuse_qkv_proj = False
            self.args.fuse_gate_up_proj = False
            self.args.fuse_ln_proj = False
            self.args.fuse_linear_attn_gate = False
        self.args.tie_word_embeddings = False
        # init export dst dir
        if not os.path.exists(self.args.dst_path):
            os.makedirs(self.args.dst_path)
        if not os.path.exists(self.onnx_path):
            os.makedirs(self.onnx_path)

    @staticmethod
    def qwen3_asr_chat_template():
        return (
            "{%- set content = messages[-1].content -%}"
            "<|im_start|>system<|im_end|>"
            "<|im_start|>user{{ content }}<|im_end|>"
            "{%- if add_generation_prompt and content is string and '<audio>' in content and '</audio>' in content -%}"
            "<|im_start|>assistantlanguage {{ asr_language }}<asr_text>"
            "{%- endif -%}"
        )

    @spinner_run(f'load pretrained model ', True)
    def load_model(self, model_path):
        self.model = LlmModel.from_pretrained(model_path, args=self.args)
        self.tokenizer = self.model.tokenizer
        self.args.tokenizer_path = self.tokenizer.tokenizer_path
        self.config = self.model.config
        self.model_type = self.config.model_type

        if self.args.awq or self.args.smooth:
            self.model.float()
        if self.args.export is not None:
            # set norm's weight as float for export
            def visit_module(module):
                if not isinstance(module, torch.nn.Linear) and hasattr(module, 'weight'):
                    module.float()
                for name, child in module.named_children():
                    visit_module(child)
            visit_module(self.model)

        self.model_dynamic_axes = {
            "input_ids" : { 0: "seq_len" },
            "attention_mask" : { 2: "seq_len", 3: "seq_len" },
            "position_ids" : { 1: "seq_len" },
        }

        self.llm_config = {
            'model_type': self.config.model_type,
            'hidden_size' : self.config.hidden_size,
            'layer_nums': self.config.num_hidden_layers,
            'attention_mask': 'float', # Will be determined by model later
            'is_mrope': self.model.rotary.is_mrope
        }
        if self.model.rotary.is_mrope:
            self.llm_config['mrope_axes'] = self.model.rotary.mrope_axes
        self.llm_config.update(self.model.get_config())
        if self.config.attention_type == 'sliding':
            self.model_dynamic_axes.pop('attention_mask')
            self.llm_config['attention_mask'] = 'none'
        max_pos = getattr(self.config, 'max_position_embeddings', None)
        if max_pos:
            self.llm_config['max_position_embeddings'] = max_pos
        # Attention scaling (gemma4 uses 1.0 instead of 1/sqrt(head_dim))
        if hasattr(self.model, 'blocks') and len(self.model.blocks) > 0:
            attn = self.model.blocks[0].self_attn
            if hasattr(attn, 'attn_scaling') and attn.attn_scaling != 1.0 / (self.config.head_dim ** 0.5):
                self.llm_config['attn_scale'] = attn.attn_scaling
            num_kv_shared = sum(1 for b in self.model.blocks
                                if getattr(b.self_attn, 'is_kv_shared_layer', False)
                                and getattr(b.self_attn, 'kv_shared_layer_index', None) is not None)
            if num_kv_shared > 0:
                self.llm_config['num_kv_shared_layers'] = num_kv_shared
        if hasattr(self.tokenizer, 'get_chat_template'):
             chat_template = self.tokenizer.get_chat_template()
             if chat_template is not None:
                 self.llm_config['jinja'] = {
                     'chat_template': chat_template
                 }
                 if self.tokenizer.bos_token:
                     self.llm_config['jinja']['bos'] = self.tokenizer.bos_token
                 if self.tokenizer.eos_token:
                     self.llm_config['jinja']['eos'] = self.tokenizer.eos_token
        # gemma4's HF template is too complex for minja parser, use simplified version
        if self.model_type == 'gemma4':
            self.llm_config['jinja'] = {
                'chat_template': "{{ bos_token }}{% for message in messages %}{% if message.role == \"system\" %}<|turn>system\n{{ message.content }}<turn|>\n{% elif message.role == \"user\" %}<|turn>user\n{{ message.content }}<turn|>\n{% elif message.role == \"assistant\" %}<|turn>model\n{{ message.content }}<turn|>\n{% endif %}{% endfor %}{% if add_generation_prompt %}<|turn>model\n{% endif %}",
                'bos': '<bos>',
                'eos': '<turn|>'
            }
        # glm_ocr's HF template is too complex for minja parser, use simplified version
        if self.model_type == 'glm_ocr':
            self.llm_config['jinja'] = {
                'chat_template': "[gMASK]<sop>{% for message in messages %}{% if message.role == \"user\" %}<|user|>\n{{ message.content }}{% elif message.role == \"assistant\" %}<|assistant|>\n{{ message.content }}{% elif message.role == \"system\" %}<|system|>\n{{ message.content }}{% endif %}{% endfor %}{% if add_generation_prompt %}<|assistant|>\n{% endif %}",
                'eos': '<|endoftext|>'
            }
        if self.model_type == 'qwen3_asr':
            self.llm_config['asr_language'] = self.llm_config.get('asr_language', 'Chinese')
            self.llm_config['jinja'] = {
                'chat_template': self.qwen3_asr_chat_template(),
                'context': {
                    'asr_language': self.llm_config['asr_language']
                }
            }
            if self.tokenizer.eos_token:
                self.llm_config['jinja']['eos'] = self.tokenizer.eos_token

        # HunyuanVL's HF template uses syntax unsupported by the C++ minja parser.
        if self.model_type == 'hunyuan_vl':
            self.llm_config['jinja'] = {
                'chat_template': "<｜hy_begin▁of▁sentence｜>{% for message in messages %}{% if message.role == \"system\" %}{{ message.content }}<｜hy_place▁holder▁no▁3｜>{% elif message.role == \"user\" %}{{ message.content }}<｜hy_User｜>{% elif message.role == \"assistant\" %}{{ message.content }}<｜hy_Assistant｜>{% endif %}{% endfor %}",
                'bos': '<｜hy_begin▁of▁sentence｜>',
                'eos': '<｜hy_Assistant｜>'
            }

        # tie word embeddings
        self.args.tie_word_embeddings = not self.args.seperate_embed and self.model.lm.lm.weight.equal(self.model.embed.embed.weight)
        if self.qat_loader is not None:
            self.args.tie_word_embeddings = self.qat_loader.bind_tied_embeddings(
                self.model.lm.lm, self.model.embed.embed, self.args.tie_word_embeddings)
        # Pass properties from model to exporter
        self.visual = self.model.visual
        self.audio = self.model.audio
        self.talker = self.model.talker
        self.mtp = self.model.mtp
        self.scale_emb = self.model.scale_emb

        return model_path

    @torch.no_grad()
    def response(self, query):
        # self.imitate_quant()
        self.tokenizer.decode_buffer.clear()
        messages = [
            {"role": "user", "content": query}
        ]
        if self.model_type == 'qwen3_asr':
            prompt = self.tokenizer.apply_chat_template(
                messages,
                chat_template=self.qwen3_asr_chat_template(),
                asr_language=self.llm_config.get('asr_language', 'Chinese')
            )
        else:
            prompt = self.tokenizer.apply_chat_template(messages)
        if query not in prompt:
            prompt = query

        # Use model's tokenizer methods for encoding
        # For models with both visual and audio (e.g., gemma4), check content type
        has_audio = self.model.audio is not None and '<audio>' in prompt
        if has_audio:
            # Process audio first, then let visual handle the rest
            input_ids = self.model.audio.str_to_ids(prompt)
        elif self.model.visual is not None:
            input_ids = self.model.visual.str_to_ids(prompt)
        elif self.model.audio is not None:
            input_ids = self.model.audio.str_to_ids(prompt)
        else:
            input_ids = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")['input_ids']

        seq_len = input_ids.numel()
        new_tokens = 0

        while new_tokens < self.max_new_tokens:
            attention_mask = self.model.get_attention_mask(seq_len, new_tokens)
            position_ids = self.model.get_position_ids(seq_len, new_tokens, input_ids)
            input_embeds = self.model.embedding(input_ids)
            deepstack_embeds = self.model.visual.deepstacks() if self.model.visual is not None else None

            logits, _, _ = self.model.forward(
                input_ids=input_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                logits_index=torch.tensor([-1], dtype=torch.int32),
                deepstack_embeds=deepstack_embeds
            )

            token_id = torch.argmax(logits[:,-1,:])
            seq_len += 1
            new_tokens += 1
            if token_id in self.tokenizer.stop_ids:
                print(self.tokenizer.flush_decode_buffer(), end='\n')
                break

            # Use tokenizer's method for decoding
            word = self.tokenizer.id_to_str(token_id)
            print(word, end="", flush=True)
            input_ids = token_id

        print(self.tokenizer.flush_decode_buffer(), end="", flush=True)

        if hasattr(self.model, 'talker') and self.model.talker is not None:
            self.model.talker.generate()

    def export_mtp(self):
        if self.mtp is None:
            return
        mtp_onnx = self.mtp.export(self.onnx_path)
        if self.mnn_converter:
            self.mtp.unloaded_ops['/lm/lm_head/Linear'] = self.unloaded_ops['/lm/lm_head/Linear']
            MNNConverter(self, self.mtp.unloaded_ops).export(mtp_onnx)

    def export_eagle(self):
        if self.args.eagle_path is None:
            return
        from utils.eagle import Eagle
        self.eagle = Eagle.get_eagle(self.model_type)(self.args.eagle_path, self.model)
        eagle_onnx, eagle_fc_onnx = self.eagle.export(self.onnx_path, self.args.dst_path)
        if self.mnn_converter:
            MNNConverter(self, None).export(eagle_onnx)
            MNNConverter(self, None).export(eagle_fc_onnx)

    def export_dflash(self):
        if not hasattr(self.args, 'dflash_path') or self.args.dflash_path is None:
            return
        from utils.dflash import DFlash
        self.dflash = DFlash(self.args.dflash_path, self.model)
        # Set target layer ids on args so model.forward() can use them
        self.args.dflash_target_layer_ids = self.dflash.target_layer_ids
        # The draft reuses the target's lm_head at runtime (shared-from-target).
        dflash_onnx, dflash_fc_onnx, dflash_kvmat_onnx = self.dflash.export(self.onnx_path)
        if self.mnn_converter:
            # Disable transformerFuse for dflash model: dflash uses non-causal (bidirectional) attention,
            # but MNN's fused attention assumes causal masking which breaks dflash's attention pattern.
            # No quant_bit: rebuild_linear already quantizes the draft linears with args.quant_bit/quant_block.
            MNNConverter(self, self.dflash.unloaded_ops).export(dflash_onnx, transformer_fuse=False)
            # FC model must NOT be quantized: the input (concatenated hidden states from
            # multiple target layers) has very large value ranges during prefill, which
            # causes int8 quantization overflow and produces all-zero outputs.
            MNNConverter(self, None).export(dflash_fc_onnx, quant_bit=0, transformer_fuse=False)
            MNNConverter(self, self.dflash.unloaded_ops).export(dflash_kvmat_onnx, transformer_fuse=False)


    @spinner_run(f'export embedding to ')
    def export_embed(self):
        import ctypes
        from utils.torch_utils import quant as torch_quant

        if hasattr(self.model, 'word_embeddings'):
            # embedding model's embed
            tensor_data = self.model.word_embeddings.weight.data
        else:
            tensor_data = self.model.embed.embed.weight.data

        format_bit = getattr(self.args, 'embed_bit', 16)
        quant_block = getattr(self.args, 'quant_block', 64)
        symmetric = getattr(self.args, 'sym', False)

        if self.args.skip_weight:
            format_name = f'int{format_bit}' if format_bit < 16 else 'bf16'
            embedding_file = f'{self.args.dst_path}/embeddings_{format_name}.bin'
            # Calculate expected size
            if format_bit == 16:
                file_size = tensor_data.numel() * 2
            else:
                oc, ic = tensor_data.shape
                block_size = ic if quant_block == 0 else quant_block
                block_num = ic // block_size
                q_weight_size = (oc * ic * format_bit + 7) // 8
                alpha_size = oc * block_num * (1 if symmetric else 2) * 4
                file_size = q_weight_size + alpha_size
                self.llm_config['tie_embeddings'] = {
                    "weight_offset": 0,
                    "alpha_offset": q_weight_size,
                    "alpha_size": alpha_size,
                    "quant_bit": format_bit,
                    "quant_block": quant_block,
                    "alpha_dtype": "fp32",
                }

            with open(embedding_file, 'wb') as f:
                if file_size > 0:
                    f.seek(file_size - 1)
                    f.write(b'\0')
            return register_file_region(self.args, embedding_file)

        if format_bit == 16:
            # BF16 format
            tensor_data = tensor_data.bfloat16()
            data_ptr = tensor_data.untyped_storage().data_ptr()
            buffer = (ctypes.c_byte * (tensor_data.numel() * 2)).from_address(data_ptr)
            embedding_file = f'{self.args.dst_path}/embeddings_bf16.bin'
            with open(embedding_file, 'wb') as f:
                f.write(buffer)
        elif format_bit in [8, 4]:
            # Quantized formats
            quant_bit = format_bit
            format_name = f'int{format_bit}'
            awq = getattr(self.args, 'awq', False)
            hqq = getattr(self.args, 'hqq', False)

            # Apply quantization
            q_weight, alpha = torch_quant(tensor_data.float(), quant_bit, quant_block, symmetric, awq, hqq)

            # Save quantized weights and scales together in one file
            embedding_file = f'{self.args.dst_path}/embeddings_{format_name}.bin'
            with open(embedding_file, 'wb') as f:
                weight_size = f.write(q_weight.numpy().tobytes())
                alpha_size = f.write(alpha.numpy().tobytes())
            self.llm_config['tie_embeddings'] = {
                "weight_offset": 0,
                "alpha_offset": weight_size,
                "alpha_size": alpha_size,
                "quant_bit": quant_bit,
                "quant_block": quant_block,
                "alpha_dtype": "fp32",
            }
        else:
            raise ValueError(f"Unsupported embedding bit precision: {format_bit}")

        return register_file_region(self.args, embedding_file)

    @spinner_run(f'export config to ')
    def export_config(self, mnn_config = False):
        with open(os.path.join(getattr(self.args, 'work_path', self.args.dst_path), 'export_args.json'), 'w', encoding='utf-8') as f:
            json.dump(self.args.__dict__, f, ensure_ascii=False, indent=4)
        config_json = f'{self.args.dst_path}/llm_config.json'
        with open(config_json, 'w', encoding='utf-8') as f:
            json.dump(self.llm_config, f, ensure_ascii=False, indent=4)
        if not mnn_config:
            return config_json
        with open(f'{self.args.dst_path}/config.json', 'w', encoding='utf-8') as f:
            config = {
                "llm_model": f"{self.dst_name}.mnn",
                "llm_weight": f"{self.dst_name}.mnn.weight",
                "backend_type": "cpu",
                "thread_num": 4,
                "precision": "low",
                "memory": "low",
                # "system_prompt": "You are a helpful assistant.",
                "sampler_type": "mixed",
                "temperature": 0.8,
                "top_k": 40,
                "top_p": 0.9,
                "min_p": 0.05,
                "tfs_z": 1.0,
                "typical": 0.95,
                "repetition_penalty": 1.0,
                "presence_penalty": 0.0,
                "frequency_penalty": 0.0,
                "penalty_window": 0,
                "n_gram": 8,
                "ngram_factor": 1.0
            }
            config['tokenizer_file'] = self.exported_tokenizer_file
            if getattr(self.model, 'speech', None) is not None:
                config.update(self.model.speech.get_generation_config())
            if self.args.embed_bit < 16:
                config['embedding_file'] = f"embeddings_int{self.args.embed_bit}.bin"
            if hasattr(self, 'talker') and self.talker is not None:
                config['system_prompt'] = "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech."
                config['talker_max_new_tokens'] = 2048
                config['talker_speaker'] = "Chelsie"
                config['dit_steps'] = 5
                config['dit_solver'] = 1
            if self.model_type == "gemma3":
                config.update({'precision': "normal"})
            if (hasattr(self, 'visual') and self.visual is not None) or (hasattr(self, 'visual') and self.audio is not None):
                config['mllm'] = {
                    'backend_type': "cpu",
                    "thread_num": 4,
                    "precision": "normal",
                    "memory": "low"
                }
            if getattr(self.args, 'qwen35_mtp', False):
                config.update(speculative_type='mtp', hidden_states=True, mtp_model='mtp.mnn',
                              draft_predict_length=1, qwen35_mtp=True, sampler_type='greedy')
            if self.args.eagle_path is not None:
                config['speculative_type'] = 'eagle'
                config['hidden_states'] = True
            if hasattr(self.args, 'dflash_path') and self.args.dflash_path is not None:
                config['speculative_type'] = 'dflash'
                config['hidden_states'] = True
                config['dflash_model'] = 'dflash.mnn'
                config['dflash_fc'] = 'dflash_fc.mnn'
                config['dflash_kvmat'] = 'dflash_kvmat.mnn'
                # Reuse the target's lm_head via the shared subgraph.
                config['dflash_shared_lmhead_input'] = '/final_layernorm/Mul_1_output_0'
                config['dflash_block_size'] = self.dflash.block_size
                config['dflash_mask_token_id'] = self.dflash.mask_token_id
                config['dflash_target_layer_ids'] = self.dflash.target_layer_ids
                config['dflash_shift_label'] = self.dflash.shift_label
            json.dump(config, f, ensure_ascii=False, indent=4)
        return config_json

    def imitate_quant(self):
        def quant_dequant(linear, quant_bit = self.args.quant_bit, quant_block = self.args.quant_block):
            weight = linear.weight.data
            oc, ic = weight.shape
            if quant_block == 0:
                block_size = ic
            else:
                block_size = quant_block
            block_num = ic // block_size
            weight = weight.reshape(oc, block_num, block_size)
            max_val = torch.max(weight, axis=-1, keepdims=True).values
            min_val = torch.min(weight, axis=-1, keepdims=True).values
            offset = 1 << (quant_bit - 1)
            clip_max = offset - 1
            clip_min = -offset
            scale = (max_val - min_val) / (clip_max - clip_min)
            q_weight = torch.round((weight - min_val) / scale) + clip_min
            q_weight = torch.clip(q_weight, clip_min, clip_max)
            dq_weight = (q_weight - clip_min) * scale + min_val
            dq_weight = dq_weight.reshape(oc, ic).float()
            linear.weight.data = dq_weight
            return linear
        with torch.no_grad():
            for i in range(self.config.num_hidden_layers):
                for name, child in self.model.blocks[i].self_attn.named_children():
                    if isinstance(child, torch.nn.Linear):
                        setattr(self.model.blocks[i].self_attn, name, quant_dequant(child))
                for name, child in self.model.blocks[i].mlp.named_children():
                    if isinstance(child, torch.nn.Linear):
                        setattr(self.model.blocks[i].mlp, name, quant_dequant(child))
            self.model.lm.lm = quant_dequant(self.model.lm.lm)

    def unload_param(self):
        from utils.transformers import IndexedExperts, HyperConnection
        self.unloaded_ops = {}
        fuse_experts = (getattr(self.args, 'transformer_c4', True) and
                        getattr(self.args, 'fuse_gate_up_proj', True) and not getattr(self.args, 'lora_split', False))
        def build_faker(real, name):
            faker = FakeLinear(real.in_features, real.out_features, real.bias is not None, name)
            self.unloaded_ops[name] = real.cpu()
            return faker
        # replace linear with fakelinear to save export memory and time
        with torch.no_grad():
            for i in range(len(self.model.blocks)):
                # different kv cache shape in different layers
                # if isinstance(self.config.num_attention_heads, list):
                # Keep custom Attention in the exported LLM graph so runtime decode uses KV cache.
                # HunyuanVL still disables MNNConvert transformerFuse separately.
                self.model.blocks[i].self_attn.export_fused_attn = True
                is_moe = hasattr(self.model.blocks[i].mlp, 'is_moe') and self.model.blocks[i].mlp.is_moe
                if is_moe:
                    self.model.blocks[i].mlp.export_moe = True
                for name, child in self.model.blocks[i].self_attn.named_children():
                    if isinstance(child, torch.nn.Linear):
                        setattr(self.model.blocks[i].self_attn, name, build_faker(child, f'/layers.{i}/self_attn/{name}/Linear'))
                for name, child in self.model.blocks[i].mlp.named_children():
                    if isinstance(child, torch.nn.Linear):
                        setattr(self.model.blocks[i].mlp, name, build_faker(child, f'/layers.{i}/mlp/{name}/Linear'))
                # Qwen4-Exp hyper-connection mix/inject projections
                for hc_name in ('attn_hyper_connection', 'mlp_hyper_connection', 'ple'):
                    hc = getattr(self.model.blocks[i], hc_name, None)
                    if hc is not None:
                        for name, child in hc.named_children():
                            if isinstance(child, torch.nn.Linear):
                                setattr(hc, name, build_faker(child, f'/layers.{i}/{hc_name}/{name}/Linear'))
                # PLE per-layer Linear layers (gemma4)
                for name in ['per_layer_input_gate', 'per_layer_projection']:
                    child = getattr(self.model.blocks[i], name, None)
                    if isinstance(child, torch.nn.Linear):
                        setattr(self.model.blocks[i], name, build_faker(child, f'/layers.{i}/{name}/Linear'))
                # shared_expert in MLP-level MoE
                if is_moe and hasattr(self.model.blocks[i].mlp, 'shared_expert'):
                    for name, child in self.model.blocks[i].mlp.shared_expert.named_children():
                        if isinstance(child, torch.nn.Linear):
                            setattr(self.model.blocks[i].mlp.shared_expert, name, build_faker(child, f'/layers.{i}/mlp/shared_expert/{name}/Linear'))
                # MLP-level MoE experts
                if is_moe and hasattr(self.model.blocks[i].mlp, 'experts') and isinstance(self.model.blocks[i].mlp.experts, torch.nn.ModuleList):
                    self.model.blocks[i].mlp.experts = IndexedExperts(
                        self.model.blocks[i].mlp.experts, i, self.unloaded_ops, fuse_experts)
                # gemma4 decoder-level MoE (parallel to dense MLP)
                has_gemma4_moe = getattr(self.model.blocks[i], 'has_gemma4_moe', False)
                if has_gemma4_moe:
                    self.model.blocks[i].export_moe = True
                    # Unload moe_gate Linear
                    child = self.model.blocks[i].moe_gate
                    if isinstance(child, torch.nn.Linear):
                        self.model.blocks[i].moe_gate = build_faker(child, f'/layers.{i}/moe_gate/Linear')
                    self.model.blocks[i].experts = IndexedExperts(
                        self.model.blocks[i].experts, i, self.unloaded_ops, fuse_experts)
            self.model.lm.lm = build_faker(self.model.lm.lm, f'/lm/lm_head/Linear')
            # Qwen4-Exp trailing mixer reduces the residual streams (acts as final norm)
            if isinstance(self.model.final_layernorm, HyperConnection):
                for name, child in self.model.final_layernorm.named_children():
                    if isinstance(child, torch.nn.Linear):
                        setattr(self.model.final_layernorm, name, build_faker(child, f'/final_layernorm/{name}/Linear'))
            # PLE model-level Linear (gemma4)
            if hasattr(self.model, 'per_layer_model_projection') and isinstance(self.model.per_layer_model_projection, torch.nn.Linear):
                self.model.per_layer_model_projection = build_faker(self.model.per_layer_model_projection, f'/per_layer_model_projection/Linear')

    @spinner_run(f'export model weight to ')
    def onnx_load_param(self, onnx_path):
        return OnnxRebuilder(onnx_path, self.unloaded_ops).rebuild()

    @spinner_run(f'slim the graph of ')
    def slim_onnx(self, onnx_model):
        import onnxslim
        model = onnxslim.slim(onnx_model)
        onnx.save(model, onnx_model)
        return onnx_model

    @spinner_run(f'export PLE n-gram table to ')
    def export_ple_ngram(self):
        """Stream the sharded Qwen4 n-gram embedding table into quantized row and alpha files.

        Only one row block of one shard is resident at a time; the layout (per row: packed
        weights, then per block a min/scale pair) matches embeddings_int4.bin.
        """
        from safetensors import safe_open
        from utils.torch_utils import quant as torch_quant
        ple = getattr(self.model, 'ple', None)
        if ple is None or self.args.skip_weight:
            return ''
        quant_bit = getattr(self.args, 'ple_bit', None) or self.args.quant_bit
        quant_block = self.args.quant_block
        model_dir = self.args.path
        with open(os.path.join(model_dir, 'model.safetensors.index.json'), 'r', encoding='utf-8') as f:
            weight_map = json.load(f)['weight_map']
        shard_tag = '.ple.ple_embedding.ngram_embedding.shard_'
        shards = sorted((key for key in weight_map if shard_tag in key),
                        key=lambda key: int(key.rsplit('_', 1)[1].split('.')[0]))
        if not shards:
            raise RuntimeError('PLE layer found but the checkpoint has no n-gram embedding shards')
        stem = f'ple_ngram_int{quant_bit}' if quant_bit < 16 else 'ple_ngram_fp16'
        weight_file, alpha_file = f'{stem}.bin', f'{stem}.alpha'
        rows, dim = 0, None
        with open(os.path.join(self.args.dst_path, weight_file), 'wb') as weight_out, \
                open(os.path.join(self.args.dst_path, alpha_file), 'wb') as alpha_out:
            for key in shards:
                with safe_open(os.path.join(model_dir, weight_map[key]), framework='pt') as f:
                    table = f.get_tensor(key)
                dim = table.shape[1]
                for begin in range(0, table.shape[0], 131072):
                    block = table[begin:begin + 131072]
                    if quant_bit == 16:
                        weight_out.write(block.half().numpy().tobytes())
                        continue
                    q_weight, alpha = torch_quant(block.float(), quant_bit, quant_block, self.args.sym, False, False)
                    weight_out.write(q_weight.numpy().tobytes())
                    alpha_out.write(alpha.numpy().tobytes())
                rows += table.shape[0]
        info = self.llm_config['ple_ngram']
        info.update(weight_file=weight_file, alpha_file=alpha_file, rows=rows, dim=dim,
                    quant_bit=quant_bit, quant_block=quant_block, symmetric=bool(self.args.sym))
        register_file_region(self.args, os.path.join(self.args.dst_path, weight_file))
        register_file_region(self.args, os.path.join(self.args.dst_path, alpha_file))
        return weight_file

    @spinner_run(f'export onnx model to ')
    def export_onnx(self):
        # unload linear weight to save export memory
        self.unload_param()
        # move entire model to CPU to free GPU memory for quantization
        self.model.cpu()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        model = self.model
        seq_len = 3
        new_tokens = 0
        input_ids = torch.arange(seq_len, dtype=torch.long)
        attention_mask =  model.get_attention_mask(seq_len, new_tokens)
        position_ids = model.get_position_ids(seq_len, new_tokens, input_ids)
        onnx_model = f'{self.onnx_path}/{self.dst_name}.onnx'
        # For export onnx, don't need image or audio's embedding
        input_ids = model.embedding(input_ids)
        logits_index = torch.tensor([-1], dtype=torch.int32)
        if hasattr(model, 'talker') and model.talker is not None:
            output_names = ['logits', 'hidden_states', 'talker_embeds']
        else:
            output_names = ['logits', 'hidden_states']

        # Qwen3-VL
        if self.model_type in ['qwen3_vl', 'qwen3_vl_moe']:
            # add deepstack_embeds input
            deepstack_embeds = torch.randn(3, 1, self.config.hidden_size)
            onnx_export(
                model, (input_ids, attention_mask, position_ids, logits_index, deepstack_embeds),
                onnx_model,
                input_names=[
                    'input_ids', 'attention_mask', 'position_ids', 'logits_index', 'deepstack_embeds'
                ],
                output_names=output_names,
                dynamic_axes=self.model_dynamic_axes)
            return onnx_model

        # gemma4: add ple_embeddings + text_embeds_for_ple for PLE (Per-Layer Embeddings)
        if hasattr(model, 'embed_tokens_per_layer') and model.embed_tokens_per_layer is not None:
            raw_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
            ple_embeddings = model.embed_tokens_per_layer(raw_ids)
            self.model_dynamic_axes['ple_embeddings'] = {1: 'seq_len'}
            onnx_export(
                model, (input_ids, attention_mask, position_ids, logits_index, None, ple_embeddings),
                onnx_model,
                input_names=[
                    'input_ids', 'attention_mask', 'position_ids', 'logits_index', 'ple_embeddings'
                ],
                output_names=output_names,
                dynamic_axes=self.model_dynamic_axes)
            return onnx_model

        # Qwen4 PLE: the runtime looks up the n-gram rows and feeds the conv state back each step.
        ple = getattr(model, 'ple', None)
        if ple is not None:
            ple_embeddings = torch.zeros(1, seq_len, ple.key_proj.in_features)
            conv_state = torch.zeros(1, ple.state_len, ple.key_proj.out_features)
            self.model_dynamic_axes['ple_embeddings'] = {1: 'seq_len'}
            onnx_export(
                model, (input_ids, attention_mask, position_ids, logits_index, None, ple_embeddings, conv_state),
                onnx_model,
                input_names=[
                    'input_ids', 'attention_mask', 'position_ids', 'logits_index',
                    'ple_embeddings', 'ple_conv_state'
                ],
                output_names=['logits', 'hidden_states', 'ple_conv_state_next'],
                dynamic_axes=self.model_dynamic_axes)
            return onnx_model

        # export to onnx
        onnx_export(
            model, (input_ids, attention_mask, position_ids, logits_index),
            onnx_model,
            input_names=[
                'input_ids', 'attention_mask', 'position_ids', 'logits_index'
            ],
            output_names=output_names,
            dynamic_axes=self.model_dynamic_axes)
        return onnx_model

    def awq_quant(self):
        self.awq_quantizer = AwqQuantizer(self.model)
        self.awq_quantizer.quantize()

    def omni_quant(self):
        default_samples = 128
        total_lines = default_samples

        if self.args.calib_data:
            print(f"检测到 calib_data: {self.args.calib_data}，开始读取...")
            self.model.args.calib_data = self.args.calib_data

            if os.path.exists(self.args.calib_data):
                with open(self.args.calib_data, 'r', encoding='utf-8') as f:
                    # 统计总行数
                    total_lines = sum(1 for _ in f)
            else:
                print(f"错误：找不到文件 {self.args.calib_data}")

        calib_samples = min(total_lines, default_samples)

        print(f"OmniQuant 将使用 {calib_samples} 个样本进行优化 (Epochs={getattr(self.args, 'omni_epochs', 20)})...")

        self.omni_quantizer = OmniQuantizer(
            model=self.model,
            max_calib_samples=calib_samples,
            act_bit=self.args.act_bit,
            act_sym=self.args.act_sym,
            generate_for_npu=self.args.generate_for_npu,

            epochs=getattr(self.args, 'omni_epochs', 20),
            lr=getattr(self.args, 'omni_lr', 5e-3),
            wd=getattr(self.args, 'omni_wd', 1e-4)
        )
        self.omni_quantizer.quantize(self.args.generate_for_npu)

    def smooth_quant(self):
        total_lines = 128
        if self.args.calib_data:
            print(f"检测到 calib_data: {self.args.calib_data}，开始读取...")
            self.model.args.calib_data = self.args.calib_data

            if os.path.exists(self.args.calib_data):
                with open(self.args.calib_data, 'r', encoding='utf-8') as f:
                    total_lines = sum(1 for _ in f)
            else:
                print(f"错误：找不到文件 {self.args.calib_data}")

        calib_samples = min(total_lines, 128)
        self.smooth_quantizer = SmoothQuantizer(model = self.model, max_calib_samples = calib_samples, act_bit=self.args.act_bit, act_sym=self.args.act_sym, generate_for_npu=self.args.generate_for_npu)
        self.smooth_quantizer.quantize()

    def export_vision(self):
        if self.visual is None:
            return
        vision_onnx = self.visual.export(self.onnx_path)
        if self.mnn_converter:
            fuse_transformer = self.visual.transformer_fuse
            native_group_conv = self.visual.group_conv_native
            quant_bit_visual = self.visual.quant_bit
            quant_block_visual = self.visual.quant_block
            if self.args.transformer_fuse:
                fuse_transformer = True
            if self.args.group_conv_native:
                native_group_conv = True
            if self.args.visual_quant_bit is not None:
                quant_bit_visual = self.args.visual_quant_bit
            if self.args.visual_quant_block is not None:
                quant_block_visual = self.args.visual_quant_block
            self.mnn_converter.export(vision_onnx, quant_bit_visual,
                                      quant_block_visual,
                                      transformer_fuse=fuse_transformer,
                                      group_conv_native=native_group_conv,
                                      weight_sym=self.args.visual_sym)

    def export_audio(self):
        if self.audio is None:
            return
        audio_onnx = self.audio.export(self.onnx_path)
        if self.mnn_converter: self.mnn_converter.export(audio_onnx, self.audio.quant_bit)

    def export_talker(self):
        if self.talker is None:
            return
        talker_onnx = self.talker.export(self.onnx_path)
        talker_onnx_list = talker_onnx if isinstance(talker_onnx, list) else [talker_onnx]
        if self.mnn_converter:
            for onnx_path in talker_onnx_list:
                weight_ops = None
                if self.model_type == 'qwen3_tts':
                    onnx_name = os.path.basename(onnx_path)
                    if onnx_name == 'talker.onnx':
                        weight_ops = getattr(self.talker, 'unloaded_ops', None)
                    elif onnx_name == 'code_predictor.onnx' and hasattr(self.talker, 'audio_code_predictor'):
                        weight_ops = getattr(self.talker.audio_code_predictor, 'unloaded_ops', None)
                converter = MNNConverter(self, weight_ops) if weight_ops is not None else self.mnn_converter
                converter.export(onnx_path, self.talker.quant_bit)
                if weight_ops is not None:
                    mnn_json = os.path.join(
                        getattr(self.args, 'work_path', self.args.dst_path), os.path.basename(onnx_path).replace('.onnx', '.mnn.json'))
                    if os.path.exists(mnn_json):
                        os.remove(mnn_json)
        if self.talker.token2wav is None:
            return
        token2wav_onnx = self.talker.token2wav.export(self.onnx_path)
        token2wav_onnx_list = token2wav_onnx if isinstance(token2wav_onnx, (list, tuple)) else [token2wav_onnx]
        if self.mnn_converter:
            for onnx_path in token2wav_onnx_list:
                self.mnn_converter.export(onnx_path, self.talker.token2wav.quant_bit)

    def export_ple_embed(self):
        """Export Per-Layer Embedding weights for gemma4."""
        import ctypes
        from utils.torch_utils import quant as torch_quant
        if not hasattr(self.model, 'embed_tokens_per_layer') or self.model.embed_tokens_per_layer is None:
            return
        embed = self.model.embed_tokens_per_layer
        tensor_data = embed.weight.data
        embed_scale = getattr(embed, 'scalar_embed_scale', 1.0)
        format_bit = getattr(self.args, 'embed_bit', 16)
        quant_block = getattr(self.args, 'quant_block', 64)
        symmetric = getattr(self.args, 'sym', False)
        if format_bit in [4, 8]:
            awq = getattr(self.args, 'awq', False)
            hqq = getattr(self.args, 'hqq', False)
            q_weight, alpha = torch_quant(tensor_data.float(), format_bit, quant_block, symmetric, awq, hqq)
            format_name = f'int{format_bit}'
            ple_file = f'{self.args.dst_path}/ple_embeddings_{format_name}.bin'
            with open(ple_file, 'wb') as f:
                weight_size = f.write(q_weight.numpy().tobytes())
                alpha_size = f.write(alpha.numpy().tobytes())
            self.llm_config['ple_embed_file'] = f'ple_embeddings_{format_name}.bin'
            self.llm_config['ple_quant'] = [0, weight_size, alpha_size, format_bit, quant_block]
        else:
            tensor_data = tensor_data.bfloat16()
            data_ptr = tensor_data.untyped_storage().data_ptr()
            buffer = (ctypes.c_byte * (tensor_data.numel() * 2)).from_address(data_ptr)
            ple_file = f'{self.args.dst_path}/ple_embeddings_bf16.bin'
            with open(ple_file, 'wb') as f:
                f.write(buffer)
            self.llm_config['ple_embed_file'] = 'ple_embeddings_bf16.bin'
        register_file_region(self.args, ple_file)
        self.llm_config['ple_embed_scale'] = embed_scale
        self.llm_config['ple_embed_dim'] = embed.embedding_dim

    def export_language(self):
        if self.model_type == 'qwen3_tts':
            return # qwen3_tts is talker-only and do not need export language model
        # export_embedding
        if self.mnn_converter and self.args.tie_word_embeddings:
            pass # mnn tie_word_embeddings need't export embedding
        else:
            self.export_embed()
        # export PLE embedding (gemma4)
        self.export_ple_embed()
        # export PLE n-gram table (Qwen4)
        self.export_ple_ngram()
        # export transformer
        onnx_model = self.export_onnx()

        if self.args.onnx_slim:
            self.slim_onnx(onnx_model)
        if self.mnn_converter:
            fuse_transformer = self.model_type != 'hunyuan_vl'
            tie_embeddings_info = MNNConverter(self, self.unloaded_ops).export(onnx_model, transformer_fuse=fuse_transformer)
            if tie_embeddings_info is not None:
                self.llm_config['tie_embeddings'] = tie_embeddings_info
        else:
            self.onnx_load_param(onnx_model)

    def export(self, export_type):
        if not self.args.skip_weight:
            if self.args.omni:
                self.omni_quant()
            if self.args.awq:
                self.awq_quant()
            if self.args.smooth:
                self.smooth_quant()
        export_mnn = export_type == 'mnn'
        self.mnn_converter = MNNConverter(self) if export_mnn else None
        self.export_talker()
        self.export_vision()
        self.export_audio()
        if self.model.speech is not None:
            for speech_onnx in self.model.speech.export(self.onnx_path):
                if self.mnn_converter:
                    self.mnn_converter.export(speech_onnx, 16)
        self.export_eagle()
        self.export_dflash()
        self.export_language()
        self.export_mtp()
        self.export_tokenizer()
        self.export_config(export_mnn)
        if export_mnn:
            # delete onnx file
            try:
                for file in glob.glob(f'{self.onnx_path}/*'):
                    os.remove(file)
                os.rmdir(self.onnx_path)
            except Exception as e:
                print(f"remove onnx error: {e}")

    @spinner_run(f'export tokenizer to ')
    def export_tokenizer(self):
        tokenizer_path = self.tokenizer.export(self.args.dst_path)
        self.exported_tokenizer_file = os.path.basename(tokenizer_path)
        return tokenizer_path

class EmbeddingExporter(LlmExporter):
    def __init__(self, args):
        super().__init__(args)
        self.dst_name = 'embedding'

    def unload_embedding_param(self):
        self.unloaded_ops = {}
        def build_faker(real, name):
            faker = FakeLinear(real.in_features, real.out_features, real.bias is not None, name)
            self.unloaded_ops[name] = real.cpu()
            return faker
        with torch.no_grad():
            for i in range(len(self.model.blocks)):
                self.model.blocks[i].self_attn.export_fused_attn = True
                for name, child in self.model.blocks[i].self_attn.named_children():
                    if isinstance(child, torch.nn.Linear):
                        setattr(self.model.blocks[i].self_attn, name, build_faker(child, f'/layers.{i}/self_attn/{name}/Linear'))
                for name, child in self.model.blocks[i].mlp.named_children():
                    if isinstance(child, torch.nn.Linear):
                        setattr(self.model.blocks[i].mlp, name, build_faker(child, f'/layers.{i}/mlp/{name}/Linear'))

    def response(self, query):
        self.model.eval()
        prompt = self.build_prompt(query)
        deepstack_embeds = None
        if self.model.visual is not None and '<img>' in prompt:
            input_ids = self.model.visual.str_to_ids(prompt)
            seq_len = input_ids.numel()
            position_ids = self.model.get_position_ids(seq_len, input_ids=input_ids)
            attention_mask = self.model.get_attention_mask(seq_len)
            inputs_embeds = self.model.embedding(input_ids)
            deepstack_embeds = self.model.visual.deepstacks()
        else:
            input_ids = self.tokenizer(prompt)['input_ids']
            seq_len = len(input_ids)
            input_ids = torch.tensor(input_ids)
            position_ids = self.model.get_position_ids(seq_len, input_ids=input_ids)
            attention_mask = self.model.get_attention_mask(seq_len)
            inputs_embeds = self.model.word_embed(input_ids)
        res = self.model.forward(inputs_embeds, attention_mask, position_ids, deepstack_embeds=deepstack_embeds)
        print(res, res.shape)
        return res

    def build_prompt(self, content):
        if self.config.model_type == 'bert':
            return f'[CLS]{content}[SEP]'
        if self.config.model_type == 'new':
            return f'<s> {content}</s>'
        if self.config.model_type == 'qwen3':
            return f'{content}<|endoftext|>'
        if self.config.model_type == 'qwen3_vl':
            messages = [
                {"role": "system", "content": "Represent the user's input."},
                {"role": "user", "content": content},
            ]
            prompt = self.tokenizer.apply_chat_template(messages)
            if prompt is not None and content in prompt:
                return prompt
        return content

    @spinner_run(f'load pretrained model ', True)
    def load_model(self, model_path):
        self.model = EmbeddingModel.from_pretrained(model_path, args=self.args)
        self.config = self.model.config
        self.model_type = self.config.model_type
        self.tokenizer = LlmTokenizer(model_path, self.model_type)
        self.model.tokenizer = self.tokenizer
        self.visual = self.model.visual
        self.audio = self.model.audio
        self.llm_config = {
            'model_type': self.config.model_type,
            'hidden_size' : self.config.hidden_size,
            # qwen3 embedding is a causal decoder (last-token pooling) and needs a
            # causal mask; bert/gte encoders are bidirectional and use the all-ones
            # ('int') mask. Using 'int' for qwen3 makes attention bidirectional and
            # degrades the embeddings (see issue: identical/low-quality vectors).
            # qwen3_vl embedding follows the same decoder-style masking behavior.
            'attention_mask': 'float' if self.config.model_type in ('qwen3', 'qwen3_vl') else 'int',
            "jinja": {
                "chat_template": self.build_prompt("{{ messages | map(attribute='content') | join('') }}")
            },
            'is_visual': self.visual is not None,
            'is_embedding': True
        }
        self.llm_config.update(self.model.get_config())
        return model_path

    def export_reranker(self):
        seq_len = 4
        input_ids = torch.arange(12, dtype=torch.long)
        position_ids = self.model.get_position_ids(seq_len)
        attention_mask = self.model.get_attention_mask(seq_len)
        inputs_embeds = self.model.word_embed(input_ids)
        inputs_embeds = inputs_embeds.reshape(3, 4, self.config.hidden_size)
        attention_mask = torch.zeros(3, 1, 1, 4, dtype=torch.float)
        onnx_model = f'{self.onnx_path}/{self.dst_name}.onnx'
        onnx_export(
            self.model, (inputs_embeds, attention_mask, position_ids),
            onnx_model,
            input_names=[
                'input_ids',
                'attention_mask',
                'position_ids'
            ],
            output_names=['sentence_embeddings'],
            dynamic_axes={
                "input_ids" : { 0: "batch", 1: "seq_len" },
                "position_ids" : { 1: "seq_len" },
                "attention_mask" : { 0: "batch", 3: "seq_len" }
            })
        return onnx_model

    @spinner_run(f'export onnx model to ')
    def export_onnx(self):
        if self.model_type == 'qwen3_vl':
            self.unload_embedding_param()
        elif self.model_type == 'qwen3':
            self.unload_param()
        else:
            self.unloaded_ops = None
        if self.model.is_reranker:
            return self.export_reranker()
        seq_len = 3
        input_ids = torch.arange(seq_len, dtype=torch.long)
        position_ids = self.model.get_position_ids(seq_len, input_ids=input_ids)
        attention_mask = self.model.get_attention_mask(seq_len)
        inputs_embeds = self.model.word_embed(input_ids)
        onnx_model = f'{self.onnx_path}/{self.dst_name}.onnx'
        dynamic_axes = {
            "input_ids" : { 1: "seq_len" },
            "position_ids" : { 1: "seq_len" },
            "attention_mask" : { 2: "seq_len", 3: "seq_len" }
        }
        if self.model_type == 'qwen3_vl' and self.visual is not None and hasattr(self.visual, 'deepstack_visual_indexes'):
            deepstack_embeds = torch.randn(3, seq_len, self.config.hidden_size)
            dynamic_axes['deepstack_embeds'] = {1: "seq_len"}
            onnx_export(
                self.model, (inputs_embeds, attention_mask, position_ids, deepstack_embeds),
                onnx_model,
                input_names=[
                    'input_ids',
                    'attention_mask',
                    'position_ids',
                    'deepstack_embeds'
                ],
                output_names=['sentence_embeddings'],
                dynamic_axes=dynamic_axes)
            return onnx_model
        onnx_export(
            self.model, (inputs_embeds, attention_mask, position_ids),
            onnx_model,
            input_names=[
                'input_ids',
                'attention_mask',
                'position_ids'
            ],
            output_names=['sentence_embeddings'],
            dynamic_axes=dynamic_axes)
        return onnx_model

    def export(self, export_type):
        export_mnn = export_type == 'mnn'
        self.mnn_converter = MNNConverter(self) if export_mnn else None
        self.export_vision()
        self.export_tokenizer()
        self.export_embed()
        onnx_model = self.export_onnx()
        if self.args.onnx_slim:
            self.slim_onnx(onnx_model)
        if export_mnn:
            transformer_fuse = not self.model.is_reranker
            tie_embeddings_info = MNNConverter(self, self.unloaded_ops).export(onnx_model, transformer_fuse=transformer_fuse)
            if tie_embeddings_info is not None:
                self.llm_config['tie_embeddings'] = tie_embeddings_info
            # Fix MNN JSON: MNNConvert may swap batch and seq_len dims for input_ids,
            # producing e.g. [3, -1, 2048] instead of [1, -1, 2048]. With shapeMutable=true
            # the static dim 0 must be the batch dimension (1), not the traced seq_len (3).
            llm_json = os.path.join(getattr(self.args, 'work_path', self.args.dst_path), 'llm.mnn.json')
            if os.path.exists(llm_json):
                import json as _json
                with open(llm_json) as f:
                    _data = _json.load(f)
                for op in _data['oplists']:
                    if op.get('name') == 'input_ids' and op['main']['dims'][0] > 1:
                        op['main']['dims'][0] = 1
                        with open(llm_json, 'w') as f:
                            _json.dump(_data, f)
                        break
        else:
            self.onnx_load_param(onnx_model)
        self.export_config(export_mnn)
        if export_mnn:
            # delete onnx file
            try:
                for file in glob.glob(f'{self.onnx_path}/*'):
                    os.remove(file)
                os.rmdir(self.onnx_path)
            except Exception as e:
                print(f"remove onnx error: {e}")

def build_args(parser):
    parser.add_argument('--path', type=str, required=True,
                        help='path(`str` or `os.PathLike`):\nCan be either:'
                        '\n\t- A string, the *model id* of a pretrained model like `THUDM/chatglm-6b`. [TODO]'
                        '\n\t- A path to a *directory* clone from repo like `../chatglm-6b`.')
    parser.add_argument('--type', type=str, default=None,
                        help='type(`str`, *optional*):'
                        '\n\tThe pretrain llm model type.'
                        )
    parser.add_argument('--tokenizer_path', type=str, default=None,
                        help='tokenizer path; defaults to `--path`, or its tokenizer-compat directory for Qwen4 MNN export.')
    parser.add_argument('--eagle_path', type=str, default=None, help='eagle model path, default is `None`')
    parser.add_argument('--qwen35_mtp', action='store_true', help='export the native single Qwen3.5 MTP layer')
    parser.add_argument('--dflash_path', type=str, default=None, help='dflash draft model path, default is `None`')
    parser.add_argument('--lora_path', type=str, default=None, help='lora path, default is `None` mean not apply lora.')
    parser.add_argument('--gptq_path', type=str, default=None, help='gptq path, default is `None` mean not apply gptq.')
    parser.add_argument('--dst_file', metavar='FILE', help='write an uncompressed LLM package (e.g. model.mpack) with --export mnn')
    parser.add_argument('--dst_path', type=str, default='./model', help='export onnx/mnn model to path, default is `./model`.')
    parser.add_argument('--verbose', action='store_true', help='Whether or not to print verbose.')
    parser.add_argument('--test', type=str, help='test model inference with query `TEST`.')
    parser.add_argument('--export', type=str, default=None, help='export model to onnx/mnn or package a compiled torq text model.')
    parser.add_argument('--torq_model_dir', help='compiled A210 graph directory for --export torq; deploy it together with --dst_path')
    parser.add_argument('--onnx_slim', action='store_true', help='Whether or not to use onnx-slim.')
    parser.add_argument('--quant_bit', type=int, default=4, help='mnn weight bit, 2/3/4/8/16 (16 exports FP16 weights; 2 and 3 require ARMV86 i8mm + FP16), default is 4.')
    parser.add_argument('--quant_block', type=int, default=64, help='mnn quant block, 0 mean channel-wise, default is 64.')
    parser.add_argument('--visual_quant_bit', type=int, default=None, help='mnn visual weight bit, 4/8/16 (16 exports FP16 weights), default is setting in utils/vision.py by different vit model.')
    parser.add_argument('--visual_quant_block', type=int, default=None, help='mnn quant block, default is setting in utils/vision.py by different vit model.')
    parser.add_argument('--lm_quant_bit', type=int, default=None, help='mnn lm_head weight bit, 4/8/16 (16 exports FP16 weights), default is `quant_bit`.')
    parser.add_argument('--lm_quant_block', type=int, default=None, help='mnn lm_head quant block, 0 mean channle-wise, default is `quant_block`.')
    parser.add_argument('--mnnconvert', type=str, default='../../../build/MNNConvert', help='local mnnconvert path, if invalid, using pymnn.')
    parser.add_argument('--ppl', action='store_true', help='Whether or not to get all logits of input tokens.')
    parser.add_argument('--awq', action='store_true', help='Whether or not to use awq quant.')
    parser.add_argument('--hqq', action='store_true', help='Whether or not to use hqq quant.')
    calibration_group = parser.add_mutually_exclusive_group()
    calibration_group.add_argument('--omni', action='store_true', help='Whether or not to use omni quant.')
    calibration_group.add_argument('--smooth', action='store_true', help='Whether or not to use smooth quant.')
    parser.add_argument('--transformer_fuse', action='store_true', help='Whether or not to fuse vision transformer op.')
    parser.add_argument('--disable_transformer_c4', dest='transformer_c4', action='store_false', default=True,
                        help='Disable LLM C4 graph fusion for compatibility with older runtimes. '
                        'Also turns off every fused-op export that requires MNN_SUPPORT_TRANSFORMER_FUSE '
                        '(fuse_qkv_proj / fuse_gate_up_proj / fuse_ln_proj / fuse_linear_attn_gate / HyperConnection).')
    parser.add_argument('--group_conv_native', action='store_true', help='Whether or not to keep native group_conv.')
    parser.add_argument('--sym', action='store_true', help='Whether or not to using symmetric quant (without zeropoint), default is False.')
    parser.add_argument('--scale_bit', type=int, default=16, choices=[16, 32], help='Bit-width for quant scale/zero-point storage. Currently supports 16 (fp16, default) and 32 (fp32); 8/4 reserved for future.')
    parser.add_argument('--visual_sym', action='store_true', help='Whether or not to using symmetric quant (without zeropoint) for visual model, default is False.')
    parser.add_argument('--seperate_embed', action='store_true', help='For lm and embed shared model, whether or not to sepearte embed to avoid quant, default is False, if True, embed weight will be seperate to embedding bf16.bin.')
    parser.add_argument('--lora_split', action='store_true', help='Whether or not export lora split, default is False.')
    parser.add_argument('--fuse_linear_attn_gate', dest='fuse_linear_attn_gate', action='store_true', default=True,
                        help='Fold linear-attention gate/beta constants into LinearAttentionParam, removing the exported softplus/sigmoid chain. On by default; implemented by CPU, Metal, CUDA and the buffer-mode OpenCL / Vulkan backends (image-mode OpenCL / Vulkan have no LinearAttention execution at all and already run it on CPU).')
    parser.add_argument('--disable_fuse_linear_attn_gate', dest='fuse_linear_attn_gate', action='store_false',
                        help='Disable the linear-attention gate fold. Needed for engines predating gate_fold support: they ignore the flag and consume the raw `a` projection as the decay gate, which is wrong output rather than a load error.')
    parser.add_argument('--disable_fuse_qkv_proj', dest='fuse_qkv_proj', action='store_false', default=True,
                        help='Do not let MNNConvert group shared-input q/k/v projections of regular Attention into one FusedLinear op. (Linear-attention in_proj projections are always fused regardless of this flag, since the LinearAttention op requires C4-fused inputs.)')
    parser.add_argument('--disable_fuse_gate_up_proj', dest='fuse_gate_up_proj', action='store_false', default=True,
                        help='Do not let MNNConvert group dense SwiGLU gate/up projections into one FusedLinear op.')
    parser.add_argument('--disable_fuse_ln_proj', dest='fuse_ln_proj', action='store_false', default=True,
                        help='Do not fold the block-input binary RMSNorm into fused projection ops (has_ln variant).')
    parser.add_argument('--calib_data', type=str, default=None, help='calibration data path, default is `None` mean not use calib data.')
    parser.add_argument('--act_bit', type=int, default=16, help='smooth quant act bit, 8 or 16, default is 16.')
    parser.add_argument('--embed_bit', type=int, default=16, choices=[16, 8, 4], help='embedding export bit precision, choices are 16 (bf16), 8 (int8), 4 (int4), default is 16.')
    parser.add_argument('--act_sym', action='store_true', help='smooth quant act us sym or not, default asym.')
    parser.add_argument('--quant_config', type=str, default=None, help='path to the JSON file for op-wise quantization configuration.')
    parser.add_argument('--qat', action='store_true',
                        help='Preserve QAT scale/zero_point from qat_config.json and safetensors.')
    parser.add_argument('--generate_for_npu', action='store_true', help='Whether or not to generate model for NPU deployment, default is False.')
    parser.add_argument('--skip_weight', action='store_true', help='Whether or not to skip loading model weights, useful for testing export flow.')
    parser.add_argument('--low_memory', action='store_true',
                        help='Keep Qwen4 checkpoint weights memory-mapped; enabled automatically for Qwen4 MoE MNN export.')
    parser.add_argument('--ple_bit', type=int, default=None, help='Qwen4 PLE n-gram table bits, 4/8/16 (default: `quant_bit`).')
    # omni quant
    parser.add_argument('--omni_epochs', type=int, default=20, help='OmniQuant 优化的轮数')
    parser.add_argument('--omni_lr', type=float, default=5e-3, help='OmniQuant 的学习率')
    parser.add_argument('--omni_wd', type=float, default=1e-4, help='OmniQuant 的权重衰减')

def export(path, **kwargs):
    parser = argparse.ArgumentParser()
    build_args(parser)
    args = parser.parse_args(['--path', path])
    for k, v in kwargs.items():
        setattr(args, k, v)
    return run_export(args)

def _publish_split_lora(bundle, output, lora, lora_output):
    # All split exports in this directory share one adapter, even with different base filenames.
    publishing = output.parent / '.llmexport-lora'
    publishing.mkdir()
    previous = publishing / 'lora.mnn'
    try:
        if lora_output.is_dir():
            raise IsADirectoryError(lora_output)
        if os.path.lexists(lora_output):
            os.replace(lora_output, previous)
        try:
            os.replace(lora, lora_output)
            os.replace(bundle, output)
        except OSError:
            if os.path.lexists(previous):
                os.replace(previous, lora_output)
            elif not lora.exists():
                lora_output.unlink()
            raise
        if os.path.lexists(previous):
            previous.unlink()
    finally:
        # Keep the old adapter available for recovery if restoring it also failed.
        if not os.path.lexists(previous):
            publishing.rmdir()

def run_export(args, cli=False):
    if args.export == 'torq':
        from runpy import run_path
        exporter = Path(__file__).resolve().parents[1] / "engine" / "delegates" / "torq" / "export.py"
        return run_path(str(exporter))["export_torq"](args)
    if args.dst_file:
        if args.export != 'mnn' or args.generate_for_npu:
            raise ValueError('--dst_file requires --export mnn without --generate_for_npu')
        output = Path(args.dst_file).absolute()
        lora_output = output.parent / 'lora.mpack'
        split_lora = args.lora_split and args.lora_path
        if split_lora:
            if output.name.casefold() == lora_output.name:
                raise ValueError('--dst_file must differ from the split LoRA output lora.mpack')
            if output.is_dir() or lora_output.is_dir():
                raise ValueError('Split LoRA outputs must be files')
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.llmexport-', dir=output.parent) as staging:
            args.dst_path = os.path.join(staging, 'model')
            args.work_path = os.path.join(staging, 'work')
            args.file_regions = []
            os.mkdir(args.dst_path)
            os.mkdir(args.work_path)
            run_exporter(args, cli)
            if not split_lora:
                return pack_model(args.dst_path, output, args.file_regions)
            lora = Path(args.work_path) / 'lora.mnn'
            if not lora.is_file() or lora.stat().st_size == 0:
                raise ValueError('Split LoRA export did not produce a nonempty lora.mnn')
            adapter = Path(staging) / 'adapter'
            adapter.mkdir()
            os.replace(lora, adapter / 'lora.mnn')
            lora = Path(pack_model(adapter, Path(staging) / 'lora.mpack'))
            bundle = pack_model(args.dst_path, Path(staging) / 'base.mpack', args.file_regions)
            _publish_split_lora(bundle, output, lora, lora_output)
            return str(output)
    return run_exporter(args, cli)

def run_exporter(args, cli):
    if args.generate_for_npu:
        args.transformer_c4 = False

    model_path = args.path

    embedding_models = ['bge', 'gte', 'Qwen3-Embedding', 'Qwen3-VL-Embedding']
    if any(model in model_path for model in embedding_models):
        llm_exporter = EmbeddingExporter(args)
    else:
        llm_exporter = LlmExporter(args)

    if cli and args.test is not None:
        llm_exporter.response(args.test)

    if not cli or args.export is not None:
        if llm_exporter.qat_loader is not None and args.export == 'mnn':
            with llm_exporter.qat_loader.export_context():
                llm_exporter.export(args.export)
        else:
            llm_exporter.export(args.export)

def main():
    parser = argparse.ArgumentParser(description='llm_exporter', formatter_class=argparse.RawTextHelpFormatter)
    build_args(parser)
    run_export(parser.parse_args(), cli=True)

if __name__ == '__main__':
    main()
