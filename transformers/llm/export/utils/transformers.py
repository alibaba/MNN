import math
import copy
import torch
try:
    from transformers.initialization import no_init_weights
except ImportError:
    from transformers.modeling_utils import no_init_weights
import torch.nn.functional as F
from typing import Optional, Tuple

from .model_mapper import ModelMapper
from .custom_op import (
    FusedAttention, FusedRoPE, IndexedLinear, FusedLinearAttention, FusedQSAIndexer, FusedSparseAttentionIndexerOp, HyperConnectionOp,
)
from .qat import copy_qat_source

class Embedding(torch.nn.Module):
    def __init__(self, embed, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.embed = embed
        self.embed_scale = 1.0
        config_embed_scale = getattr(config, 'scale_emb', None)
        if config_embed_scale is not None:
            self.embed_scale = config_embed_scale
        elif config.model_type == 'gemma' or config.model_type == 'gemma2':
            self.embed_scale = self.hidden_size**0.5
        if hasattr(embed, 'embed_scale'):
            self.embed_scale = embed.embed_scale
            # Replace ScaledWordEmbedding with plain Embedding to avoid double
            # scaling (scale is applied separately via model.scale_emb)
            if hasattr(embed, 'scalar_embed_scale'):
                plain_embed = torch.nn.Embedding(embed.num_embeddings, embed.embedding_dim, embed.padding_idx)
                plain_embed.weight = embed.weight
                self.embed = plain_embed
                if hasattr(embed, '_mnn_qat_source_weight_name'):
                    copy_qat_source(embed, plain_embed)

    def forward(self, input_ids):
        inputs_embeds = self.embed(input_ids).view(-1, 1, self.hidden_size)
        return inputs_embeds

class RMSNorm(torch.nn.Module):
    def __init__(self, hidden_size, eps=1e-6, gate_activation='silu'):
        """
        LlamaRMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
        if gate_activation not in ('silu', 'sigmoid'):
            raise ValueError(f'Unsupported RMSNorm gate activation: {gate_activation}')
        self.gate_activation = gate_activation

    def forward(self, hidden_states, gate=None):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = self.weight * hidden_states.to(input_dtype)
        if gate is not None:
            gate = gate.to(torch.float32)
            hidden_states = hidden_states * (torch.sigmoid(gate) if self.gate_activation == 'sigmoid' else F.silu(gate))
        return hidden_states.to(input_dtype)

def reject_export_args(config, names, reason):
    """Stop instead of silently exporting a wrong model when an option does not fit the model type."""
    for name in names:
        if getattr(getattr(config, 'export_args', None), name, None):
            raise ValueError(f'--{name} is not supported for {config.model_type}: {reason}')

def rewrite_linear(linear, config, index=None, scale=1.0):
    """Copy a projection with its output channels taken from index and multiplied by scale.

    Folding model-specific layouts and multipliers into the weights keeps them out of
    the graph, so the converter still matches the standard fused transformer block.
    """
    reject_export_args(config, ('lora_split', 'gptq_path', 'qat'),
                       'it refers to the checkpoint projections, which the exporter rewrites')
    def rewrite(tensor):
        tensor = tensor.detach().float()
        return ((tensor if index is None else tensor[index]) * scale).to(linear.weight.dtype)
    weight = rewrite(linear.weight)
    with no_init_weights():
        rewritten = torch.nn.Linear(linear.in_features, weight.shape[0], linear.bias is not None)
    rewritten.weight = torch.nn.Parameter(weight, requires_grad=False)
    if linear.bias is not None:
        rewritten.bias = torch.nn.Parameter(rewrite(linear.bias), requires_grad=False)
    return rewritten

class GatedMlp(torch.nn.Module):
    """SwiGLU whose checkpoint stores gate and up in one projection, spelled out as gate / up / down."""
    def __init__(self, gate_up_proj, down_proj, act_fn, config):
        super().__init__()
        size = gate_up_proj.out_features // 2
        self.gate_proj = rewrite_linear(gate_up_proj, config, slice(0, size))
        self.up_proj = rewrite_linear(gate_up_proj, config, slice(size, None))
        self.down_proj = down_proj
        self.act_fn = act_fn

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

def canonical_rms_norm(norm, weight_offset=0.0):
    """Convert model-specific RMSNorm weight semantics to an explicit gamma."""
    if norm is None or not hasattr(norm, 'weight') or norm.weight is None:
        return norm
    eps = getattr(norm, 'variance_epsilon', getattr(norm, 'eps', 1e-6))
    canonical = RMSNorm(norm.weight.numel(), eps=float(eps))
    gamma = norm.weight.detach().float().clone()
    if weight_offset != 0.0:
        gamma = gamma + weight_offset
    canonical.weight = torch.nn.Parameter(gamma, requires_grad=norm.weight.requires_grad)
    return canonical

class HyperConnection(torch.nn.Module):
    """Qwen4-Exp gated residual over hc_count parallel streams: mixes them into one
    input for the block, and returns per-stream injection weights for its output."""
    def __init__(self, module, config, use_combine=True, name='HyperConnection'):
        super().__init__()
        self.name = name
        self.export_native = getattr(getattr(config, 'export_args', None), 'transformer_c4', True)
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.eps = float(config.rms_norm_eps)
        # hc_norm is grouped (one RMS over each hidden_size slice) with gamma=(1+weight).
        self.gamma = torch.nn.Parameter(module.hc_norm.weight.detach().float() + 1.0)
        self.input_mix_weight_up = module.input_mix_weight_up
        inject = module.block_inject_weight if use_combine else None
        down = module.input_mix_weight_down
        self.mix_rank = down.out_features
        if inject is not None:
            # The inject projection is only hc_count wide, so its own dispatch costs
            # more than appending those rows to the mix projection. One matmul, sliced.
            merged = torch.nn.Linear(down.in_features, self.mix_rank + inject.out_features, bias=False)
            merged.weight = torch.nn.Parameter(torch.cat([down.weight, inject.weight], dim=0))
            down = merged
        self.input_mix_weight_down = down
        self.has_inject = inject is not None

    def use_native_export(self):
        return self.export_native and torch.onnx.is_in_onnx_export()

    def native_phase(self, phase, input, auxiliary=None, injection=None):
        suffix = ('normalize', 'prepare', 'mix', 'combine')[phase]
        return HyperConnectionOp.apply(input, auxiliary, injection, phase, self.hc_count, self.hidden_size,
                                       self.mix_rank, self.eps, self.has_inject, f'{self.name}/{suffix}')

    def forward(self, hyper_input):
        if self.use_native_export():
            normed = self.native_phase(0, hyper_input, self.gamma)
            down = self.input_mix_weight_down(normed)
            prepared = self.native_phase(1, down)
            act, injection = prepared if self.has_inject else (prepared, None)
            mix = self.input_mix_weight_up(act)
            mixed = self.native_phase(2, normed, mix)
            return (mixed, hyper_input, injection) if self.has_inject else mixed

        # The LLM export uses batch one. Keep only sequence length inferred so
        # the converter can fold the reshape descriptors for every HC block.
        exporting = torch.onnx.is_in_onnx_export()
        shape = (1, -1) if exporting else hyper_input.shape[:-1]
        grouped_shape = (*shape, self.hc_count, self.hidden_size)
        flat_shape = (*shape, self.hc_count * self.hidden_size)
        grouped = hyper_input.reshape(grouped_shape).float()
        grouped = grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + self.eps)
        normed = (grouped.reshape(flat_shape) * self.gamma).to(hyper_input.dtype)
        down = self.input_mix_weight_down(normed)
        mix = self.input_mix_weight_up(F.silu(down[..., :self.mix_rank] / self.hc_count))
        mix = torch.sigmoid(mix).reshape(grouped_shape)
        mixed = (mix * normed.reshape(grouped_shape)).mean(dim=-2)
        if not self.has_inject:
            return mixed
        injection = 2 * torch.sigmoid(down[..., self.mix_rank:] / self.hc_count)
        return mixed, hyper_input, injection

    def combine(self, residual, block_output, injection):
        if self.use_native_export():
            return self.native_phase(3, residual, block_output, injection)
        delta = block_output.unsqueeze(-2) * injection.unsqueeze(-1)
        if torch.onnx.is_in_onnx_export():
            delta = delta.reshape(1, -1, self.hc_count * self.hidden_size)
        else:
            delta = delta.flatten(-2)
        return residual + delta

class GroupedRMSNorm(torch.nn.Module):
    """RMSNorm over each hidden_size slice with gamma=(1+weight)."""
    def __init__(self, norm, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = float(getattr(norm, 'eps', 1e-6))
        self.gamma = torch.nn.Parameter(norm.weight.detach().float() + 1.0)

    def forward(self, x):
        shape = x.shape[:-1]
        grouped = x.view(*shape, -1, self.hidden_size).float()
        grouped = grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + self.eps)
        return (grouped.flatten(-2) * self.gamma).to(x.dtype)

class QwenPle(torch.nn.Module):
    """Qwen4 PLE: gates the n-gram embeddings with the residual streams and adds a dilated
    causal conv. The runtime looks up the n-gram rows into the `ple_embeddings` input and
    feeds the conv state back through `ple_conv_state` between steps."""
    def __init__(self, module, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        self.dilation = module.conv1d.dilation[0]
        self.state_len = (module.conv1d.kernel_size[0] - 1) * self.dilation
        self.key_proj = module.key_proj
        self.value_proj = module.value_proj
        self.norm_key = GroupedRMSNorm(module.norm_key, self.hidden_size)
        self.norm_query = GroupedRMSNorm(module.norm_query, self.hidden_size)
        self.norm_conv = GroupedRMSNorm(module.norm_conv, self.hidden_size)
        # [1, 1, channels, taps], newest tap first (F.conv1d stores the oldest first)
        weight = module.conv1d.weight.squeeze(1).flip(-1)
        self.register_buffer('conv_weight', weight[None, None].float().contiguous())
        embedding = module.ple_embedding
        self.ngram_size = embedding.ngram_size
        self.heads_per_ngram = embedding.heads_per_ngram
        self.eos_token_id = int(embedding.eos_token_id)
        self.ngram_multipliers = [int(v) for v in embedding.layer_multipliers]
        self.ngram_vocab_sizes = [int(v) for v in embedding.head_vocab_sizes]
        self.ngram_offsets = [int(v) for v in embedding.head_offsets]

    def forward(self, hidden_states, ple_embeddings, conv_state):
        shape = hidden_states.shape[:-1]
        groups = (self.hc_count, self.hidden_size)
        key = self.norm_key(self.key_proj(ple_embeddings)).view(*shape, *groups)
        value = self.value_proj(ple_embeddings)
        query = self.norm_query(hidden_states).view(*shape, *groups)
        gate = (key * query).sum(-1, keepdim=True) * (self.hidden_size ** -0.5)
        gate = torch.sqrt(torch.clamp(torch.abs(gate), min=1e-6)) * torch.sign(gate)
        gated = (torch.sigmoid(gate) * value.unsqueeze(-2)).flatten(-2)
        # HF applies silu to the conv output, so the state holds raw conv inputs.
        frames = torch.cat([conv_state, self.norm_conv(gated)], dim=1)
        seq_len = hidden_states.shape[1]
        conv = frames.narrow(1, self.state_len, seq_len) * self.conv_weight[..., 0]
        for tap in range(1, self.conv_weight.shape[-1]):
            start = self.state_len - tap * self.dilation
            conv = conv + frames.narrow(1, start, seq_len) * self.conv_weight[..., tap]
        return hidden_states + gated + F.silu(conv), frames[:, -self.state_len:]

    def get_config(self):
        return {'ple_ngram': {
            'eos_token_id': self.eos_token_id,
            'ngram_size': self.ngram_size,
            'heads_per_ngram': self.heads_per_ngram,
            'multipliers': self.ngram_multipliers,
            'vocab_sizes': self.ngram_vocab_sizes,
            'offsets': self.ngram_offsets,
            'embed_dim': self.key_proj.in_features,
            'conv_channels': self.key_proj.out_features,
            'conv_state_len': self.state_len,
        }}

def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)

def layer_layout_config(config):
    # The flattened export config does not forward the layer layout; the original HF (text)
    # config carries it.
    for cfg in (config, getattr(config, 'origin_config', None)):
        if cfg is None:
            continue
        for candidate in (cfg, getattr(cfg, 'text_config', None)):
            if candidate is not None and getattr(candidate, 'num_kv_shared_layers', 0):
                return candidate
    return None

def kv_shared_owner(config, layer_id):
    # Index of the layer whose kvcache a sharing layer reads. HF dropped the per-module
    # kv_shared_layer_index attribute (gemma4, transformers >= 5.5.4) but the layer layout
    # still determines it: the owner is the last layer of the same attention type among those
    # that keep a cache of their own. Returns None when the layout does not say.
    cfg = layer_layout_config(config)
    if cfg is None:
        return None
    first_shared = getattr(cfg, 'num_hidden_layers', 0) - cfg.num_kv_shared_layers
    if first_shared <= 0 or layer_id < first_shared:
        return None
    layer_types = getattr(cfg, 'layer_types', None)
    if not layer_types:
        return first_shared - 1
    want = layer_types[layer_id]
    for index in range(first_shared - 1, -1, -1):
        if layer_types[index] == want:
            return index
    return None

def _qsa_norm(tensor, gamma, epsilon):
    values = tensor.float()
    values = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + epsilon)
    return (values * gamma).to(tensor.dtype)


def _index_query_key(projection, hidden_states, heads, dim):
    query, key = projection(hidden_states).split([heads * dim, dim], dim=-1)
    # Infer the traced sequence length from the projection rather than the example input.
    return query.reshape(hidden_states.shape[0], -1, heads, dim), key


def _qsa_ops(config, layer_id, output_dim, kv_cache):
    name = f'/layers.{layer_id}/self_attn/QwenSparseAttention'
    indexer = FusedQSAIndexer(config.indexer_compress_ratio, config.indexer_budget,
                              float(config.rms_norm_eps), kv_cache, f'{name}/Indexer')
    return indexer, FusedAttention(output_dim, kv_cache, name)


class Attention(torch.nn.Module):
    def __init__(self, attn, layer_id, config, rotary, mapper):
        super().__init__()
        self.export_fused_attn = False
        self.export_fused_rope = False
        if config is None: return
        self.config = config
        self.kv_cache = True
        self.layer_id = layer_id
        self.rotary = rotary
        export_args = getattr(config, 'export_args', None)
        self.export_fused_rope = getattr(export_args, 'transformer_c4', True)
        self.hidden_size = config.hidden_size
        self.head_dim = config.head_dim
        if isinstance(config.num_attention_heads, list):
            self.num_heads = config.num_attention_heads[layer_id]
            self.num_key_value_heads = config.num_key_value_heads[layer_id]
        else:
            self.head_dim = config.head_dim
            self.num_heads = config.num_attention_heads
            self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        ModelMapper.do_map(self, attn, mapper['attention'])
        if not getattr(attn, 'use_rope', True):
            self.rotary = None
        elif config.model_type == 'granitemoehybrid' and config.position_embedding_type != 'rope':
            self.rotary = None
        elif config.model_type == 'exaone4' and attn.sliding_window is not None and not attn.is_sliding:
            # Hybrid EXAONE 4 rotates the sliding layers only.
            self.rotary = None
        if config.model_type == 'mobilemoe' and attn.attn_temperature_tuning and not attn.use_rope:
            raise ValueError('MobileMoE attention temperature tuning is not supported')
        if config.model_type in ['qwen3_5', 'qwen3_5_moe', 'qwen3_5_text', 'minicpmv4_7', 'minicpm_ocr',
                                 'gemma3', 'gemma3_text', 'qwen4_exp', 'qwen4_moe']:
            # FusedRoPE reads gamma directly; these attention norms use gamma=(1+weight).
            self.q_norm = canonical_rms_norm(getattr(self, 'q_norm', None), 1.0)
            self.k_norm = canonical_rms_norm(getattr(self, 'k_norm', None), 1.0)
        self.q_gate_proj = None
        self.qk_norm_after_rope = getattr(config, 'qk_norm_after_rope', False)
        if not self.qk_norm_after_rope:
            self.qk_norm_after_rope = (
                hasattr(attn, 'query_layernorm') and hasattr(attn, 'key_layernorm')
            )

        # OLMo 2 normalizes the whole projection, before it is split into heads.
        self.qk_norm_before_split = config.model_type == 'olmo2'

        # k_eq_v / KV sharing detection (gemma4 and similar models)
        # Mapper key 'k_eq_v' acts as sentinel: its presence means per-layer detection is needed.
        # Detection is structural (works across HF versions):
        #   - k_proj exists, v_proj missing → k_eq_v (K serves as both K and V)
        #   - both missing + is_kv_shared_layer → pure KV sharing (no local K/V computation)
        if getattr(self, 'k_eq_v', None) is not None:
            has_k_proj = hasattr(self, 'k_proj') and self.k_proj is not None
            has_v_proj = hasattr(self, 'v_proj') and self.v_proj is not None
            self.k_eq_v = has_k_proj and not has_v_proj
            # per-layer head_dim auto-detection (gemma4 has varying head_dim)
            if hasattr(self, 'q_proj') and self.q_proj is not None:
                actual_head_dim = self.q_proj.out_features // self.num_heads
                if actual_head_dim != self.head_dim:
                    self.head_dim = actual_head_dim
            if has_k_proj:
                actual_kv_heads = self.k_proj.out_features // self.head_dim
                if actual_kv_heads != self.num_key_value_heads:
                    self.num_key_value_heads = actual_kv_heads
                    self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        else:
            self.k_eq_v = False

        # Attention always divides by sqrt(head_dim). Fold the per-layer correction
        # into Q's gamma without changing the original model or the shared K/V.
        default_scale = 1.0 / math.sqrt(self.head_dim)
        scale = getattr(attn, 'scaling', default_scale)
        if not math.isclose(scale, default_scale, rel_tol=1e-6):
            norm = getattr(self, 'q_norm', None)
            if config.model_type in ('granite', 'granitemoehybrid'):
                # Granite has no Q norm to carry the correction, q_proj is linear and takes it instead.
                self.q_proj = rewrite_linear(self.q_proj, config, scale=scale / default_scale)
            elif getattr(norm, 'weight', None) is None or getattr(self, 'qk_norm', None) is not None:
                raise ValueError(f'Layer {layer_id}: attention scale {scale} requires a dedicated Q norm weight')
            else:
                self.q_norm = copy.deepcopy(norm)
                with torch.no_grad():
                    self.q_norm.weight.mul_(scale / default_scale)

        # KV sharing (gemma4): track which layers share KV
        self.is_kv_shared_layer = getattr(attn, 'is_kv_shared_layer', False)
        self.kv_shared_layer_index = getattr(attn, 'kv_shared_layer_index', None)
        if self.is_kv_shared_layer and self.kv_shared_layer_index is None:
            self.kv_shared_layer_index = kv_shared_owner(config, layer_id)
            if self.kv_shared_layer_index is None:
                raise RuntimeError(f'layer {layer_id} shares its kvcache but the owning layer '
                                   'cannot be determined, so the export would drop the sharing '
                                   'and the layer has no key / value of its own')
        self.store_full_length_kv = getattr(attn, 'store_full_length_kv', False)

        if config.model_type in ('glm', 'glm4'):
            # GLM rotates the channel pairs (0, 1), (2, 3), ... of each head. Q @ K does not depend on the
            # channel order, so store them as (0, 2, ..., 1, 3, ...) and use the half-split RoPE.
            order = torch.arange(self.head_dim)
            rotary_dim = self.rotary.rotary_dim
            order[:rotary_dim] = torch.arange(rotary_dim).view(-1, 2).T.reshape(-1)
            for name, heads in (('q_proj', self.num_heads), ('k_proj', self.num_key_value_heads)):
                index = (torch.arange(heads).view(-1, 1) * self.head_dim + order).reshape(-1)
                setattr(self, name, rewrite_linear(getattr(self, name), config, index))

        self.rope_cut_head_dim = min(int(getattr(self.rotary, 'rotary_dim', self.head_dim)), self.head_dim)
        self.fused_rope = FusedRoPE(
            self.rope_cut_head_dim,
            self.num_heads,
            self.num_key_value_heads,
            self.head_dim,
            f'/layers.{layer_id}/self_attn/FusedRoPE',
        )

        if hasattr(self, 'qkv_proj') and self.qkv_proj is not None:
            # split qkv linear to q, k, v
            split_sizes = [self.hidden_size] * 3
            if self.qkv_proj.weight.shape[0] != self.hidden_size * 3:
                # M/GQA
                split_sizes = [
                    self.num_heads * self.head_dim,           # q_size
                    self.num_key_value_heads * self.head_dim, # k_size
                    self.num_key_value_heads * self.head_dim  # v_size
                ]

            self.q_proj = torch.nn.Linear(self.hidden_size, split_sizes[0])
            self.k_proj = torch.nn.Linear(self.hidden_size, split_sizes[1])
            self.v_proj = torch.nn.Linear(self.hidden_size, split_sizes[2])
            if config.model_type == 'chatglm':
                # chatglm-6b
                qkv_weight = self.qkv_proj.weight.data.view(self.num_heads, 3, self.head_dim, self.hidden_size)
                self.q_proj.weight.data = qkv_weight[:, 0, :, :].reshape(self.hidden_size, self.hidden_size)
                self.k_proj.weight.data = qkv_weight[:, 1, :, :].reshape(self.hidden_size, self.hidden_size)
                self.v_proj.weight.data = qkv_weight[:, 2, :, :].reshape(self.hidden_size, self.hidden_size)
                if hasattr(self.qkv_proj, '_mnn_qat_source_weight_name'):
                    for index, projection in enumerate((self.q_proj, self.k_proj, self.v_proj)):
                        copy_qat_source(self.qkv_proj, projection, lambda w, index=index:
                            w.view(self.num_heads, 3, self.head_dim, -1)[:, index].reshape(self.hidden_size, -1))
                qkv_bias = self.qkv_proj.bias.data.view(self.num_heads, 3, self.head_dim)
                self.q_proj.bias.data = qkv_bias[:, 0, :].reshape(self.hidden_size)
                self.k_proj.bias.data = qkv_bias[:, 1, :].reshape(self.hidden_size)
                self.v_proj.bias.data = qkv_bias[:, 2, :].reshape(self.hidden_size)
            else:
                # other
                qw, kw, vw = torch.split(self.qkv_proj.weight, split_sizes)
                self.q_proj.weight.data = qw
                self.k_proj.weight.data = kw
                self.v_proj.weight.data = vw
                if hasattr(self.qkv_proj, '_mnn_qat_source_weight_name'):
                    for index, projection in enumerate((self.q_proj, self.k_proj, self.v_proj)):
                        copy_qat_source(self.qkv_proj, projection, lambda w, index=index: w.split(split_sizes)[index])
                if self.qkv_proj.bias is not None:
                    qb, kb, vb = torch.split(self.qkv_proj.bias, split_sizes)
                    self.q_proj.bias.data = qb
                    self.k_proj.bias.data = kb
                    self.v_proj.bias.data = vb
                else:
                    data_type = self.q_proj.weight.dtype
                    self.q_proj.bias.data = torch.zeros(split_sizes[0], dtype=data_type)
                    self.k_proj.bias.data = torch.zeros(split_sizes[1], dtype=data_type)
                    self.v_proj.bias.data = torch.zeros(split_sizes[2], dtype=data_type)
            self.q_proj.weight.requires_grad = False
            self.k_proj.weight.requires_grad = False
            self.v_proj.weight.requires_grad = False
            self.q_proj.bias.requires_grad = False
            self.k_proj.bias.requires_grad = False
            self.v_proj.bias.requires_grad = False

        # Some gated attention variants concatenate query and output-gate channels in q_proj.
        # Split the projection while exporting C4 so query and gate can remain independent C4 tensors.
        query_size = self.num_heads * self.head_dim
        if (self.export_fused_rope
                and not getattr(export_args, 'lora_split', False)
                and isinstance(self.q_proj, torch.nn.Linear)
                and self.q_proj.out_features == 2 * query_size):
            combined_q_proj = self.q_proj
            has_bias = combined_q_proj.bias is not None
            self.q_proj = torch.nn.Linear(combined_q_proj.in_features, query_size, bias=has_bias)
            self.q_gate_proj = torch.nn.Linear(combined_q_proj.in_features, query_size, bias=has_bias)
            q_gate_weight = combined_q_proj.weight.data.view(
                self.num_heads, 2, self.head_dim, combined_q_proj.in_features)
            self.q_proj.weight.data = q_gate_weight[:, 0].reshape(query_size, combined_q_proj.in_features).clone()
            self.q_gate_proj.weight.data = q_gate_weight[:, 1].reshape(query_size, combined_q_proj.in_features).clone()
            if hasattr(combined_q_proj, '_mnn_qat_source_weight_name'):
                for index, projection in enumerate((self.q_proj, self.q_gate_proj)):
                    copy_qat_source(combined_q_proj, projection, lambda w, index=index:
                        w.view(self.num_heads, 2, self.head_dim, -1)[:, index].reshape(query_size, -1).clone())
            if has_bias:
                q_gate_bias = combined_q_proj.bias.data.view(self.num_heads, 2, self.head_dim)
                self.q_proj.bias.data = q_gate_bias[:, 0].reshape(query_size).clone()
                self.q_gate_proj.bias.data = q_gate_bias[:, 1].reshape(query_size).clone()
            for projection in (self.q_proj, self.q_gate_proj):
                projection.weight.requires_grad = False
                if projection.bias is not None:
                    projection.bias.requires_grad = False

        # Shared-input q/k/v(/q_gate) projections stay separate Linears in the
        # exported graph; MNNConvert's FuseTransformerC4 groups them into one
        # FusedLinear at convert time (--transformerFuseQkvProj).
        self.past_key_value = None

        # Qwen4-Exp indexed (sparse) attention: an indexer scores compressed key
        # blocks and selects a token budget that the fused op attends over.
        self.fused_indexer = None
        self.window_size = 0
        self.past_index_key = None
        self.past_index_rope = None
        indexer = getattr(attn, 'indexer', None)
        if indexer is not None and getattr(config, 'indexer_n_heads', 0):
            if config.indexer_kv_heads != 1:
                raise ValueError('QwenSparseAttention requires one shared indexer key head')
            self.index_heads = config.indexer_n_heads
            self.index_dim = config.indexer_head_dim
            self.index_eps = float(config.rms_norm_eps)
            self.index_qk_proj = indexer.index_qk_proj
            self.index_q_gamma = torch.nn.Parameter(indexer.q_layernorm.weight.detach().float() + 1.0)
            self.index_k_gamma = torch.nn.Parameter(indexer.k_layernorm.weight.detach().float() + 1.0)
            self.fused_indexer, self.fused_attn = _qsa_ops(config, layer_id, query_size, self.kv_cache)
        else:
            if (getattr(config, 'attention_type', 'full') == 'sliding' or
                    layer_id in getattr(config, 'sliding_attn_layers', [])):
                self.window_size = config.sliding_window
                if self.window_size <= 0:
                    raise ValueError('Sliding attention requires a positive window size')
            # Create FusedAttention with KV sharing info
            kv_shared_idx = -1
            if self.is_kv_shared_layer and self.kv_shared_layer_index is not None:
                kv_shared_idx = self.kv_shared_layer_index
            self.fused_attn = FusedAttention(
                query_size, self.kv_cache,
                f'/layers.{layer_id}/self_attn/FusedAttention', layer_id, kv_shared_idx,
                self.head_dim)

    def index_query_key(self, hidden_states, cos, sin):
        query, key = _index_query_key(self.index_qk_proj, hidden_states, self.index_heads, self.index_dim)
        query = _qsa_norm(query, self.index_q_gamma, self.index_eps)
        return self.rotary.apply_rotary_pos(query, cos, sin), key

    def indexer_mask(self, index_query, index_key, cos, sin, attention_mask):
        """Eager reference for the fused op's block selection (Python --test path)."""
        bsz, q_len = index_query.shape[:2]
        cos, sin = cos.squeeze(2), sin.squeeze(2)
        if self.past_index_key is not None:
            index_key = torch.cat((self.past_index_key, index_key), dim=1)
            cos = torch.cat((self.past_index_rope[0], cos), dim=1)
            sin = torch.cat((self.past_index_rope[1], sin), dim=1)
        self.past_index_key = index_key
        self.past_index_rope = (cos, sin)
        total = index_key.shape[1]
        ratio = self.fused_indexer.compress_ratio
        block_topk = self.fused_indexer.token_budget // ratio
        visible = attention_mask if attention_mask.dtype == torch.bool else attention_mask == 0
        selected = torch.zeros(bsz, 1, q_len, total, dtype=torch.bool)
        for batch in range(bsz):
            for query in range(q_len):
                tokens = torch.nonzero(visible[batch, 0, query]).flatten()
                blocks = tokens.shape[0] // ratio
                chosen = []
                if blocks > 0:
                    block_tokens = tokens[:blocks * ratio].view(blocks, ratio)
                    keys = index_key[batch].index_select(0, block_tokens.flatten()).view(blocks, ratio, self.index_dim)
                    pooled = _qsa_norm(keys.float().mean(dim=1), self.index_k_gamma, self.index_eps)
                    starts = block_tokens[:, 0]
                    block_cos = cos[batch].index_select(0, starts).unsqueeze(1)
                    block_sin = sin[batch].index_select(0, starts).unsqueeze(1)
                    rotated = self.rotary.apply_rotary_pos(pooled.unsqueeze(1), block_cos, block_sin).squeeze(1)
                    scores = torch.matmul(index_query[batch, query].float(), rotated.float().transpose(-1, -2))
                    scores = torch.relu(scores.transpose(-1, -2)).sum(dim=-1) / math.sqrt(self.index_dim)
                    top = scores.topk(min(block_topk, blocks), dim=0).indices
                    chosen.append(block_tokens.index_select(0, top).flatten())
                chosen.append(tokens[blocks * ratio:])
                chosen = torch.cat(chosen)
                selected[batch, 0, query, chosen] = True
        if attention_mask.dtype == torch.bool:
            return attention_mask & selected
        return attention_mask.masked_fill(~selected, torch.finfo(attention_mask.dtype).min)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        rotary_pos_emb: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, q_len, _ = hidden_states.size()
        query_states = self.q_proj(hidden_states)
        key_states = None
        value_states = None
        if self.q_gate_proj is not None:
            gate = self.q_gate_proj(hidden_states)
        elif self.q_proj.out_features == 2 * self.num_heads * self.head_dim:
            reshaped = query_states.view(bsz, q_len, self.num_heads, self.head_dim * 2)
            query_states, gate = torch.split(reshaped, self.head_dim, dim=-1)
            gate = gate.reshape(bsz, q_len, -1)
        else:
            gate = None

        qk_norm_after_rope = getattr(self, 'qk_norm_after_rope', getattr(self.config, 'qk_norm_after_rope', False))
        qk_norm_before_split = getattr(self, 'qk_norm_before_split', False)
        if qk_norm_before_split:
            query_states = self.q_norm(query_states)
        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim)
        q_norm_before_rope = (not qk_norm_after_rope and not qk_norm_before_split
                              and hasattr(self, 'q_norm') and self.q_norm is not None)

        # KV sharing: for shared layers, reuse KV from source layer (test mode only)
        shared_kv_cache = getattr(self, '_shared_kv_cache', None)
        use_shared_kv = (self.is_kv_shared_layer and shared_kv_cache is not None
                         and self.kv_shared_layer_index in shared_kv_cache
                         and not torch.onnx.is_in_onnx_export())
        k_norm_before_rope = False

        if use_shared_kv:
            key_states, value_states = shared_kv_cache[self.kv_shared_layer_index]
        elif self.k_proj is not None:
            key_states = self.k_proj(hidden_states)
            if self.k_eq_v:
                value_states = key_states.clone()
            else:
                value_states = self.v_proj(hidden_states)
            if qk_norm_before_split:
                key_states = self.k_norm(key_states)
            key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim)
            value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim)
            k_norm_before_rope = (not qk_norm_after_rope and not qk_norm_before_split
                                  and hasattr(self, 'k_norm') and self.k_norm is not None)
            # gemma4 has v_norm (RMSNorm without scale)
            if hasattr(self, 'v_norm') and self.v_norm is not None:
                value_states = self.v_norm(value_states)
            # Publish for the layers that read this one's cache. Pre-RoPE, because they apply
            # RoPE themselves at the same positions; without this the dict stays empty and a
            # sharing layer falls through to the zero placeholders below.
            if shared_kv_cache is not None and self.store_full_length_kv:
                shared_kv_cache[self.layer_id] = (key_states, value_states)
        else:
            # Pure KV sharing layer: no local K/V projections (e.g. gemma4 in HF>=5.5.4)
            # Dummy K/V for ONNX tracing; FusedAttention handles sharing via kv_shared_layer_index
            key_states = query_states.new_zeros(bsz, q_len, self.num_key_value_heads, self.head_dim)
            value_states = key_states
            k_norm_before_rope = False

        kv_seq_len = key_states.shape[1]
        if self.past_key_value is not None:
            kv_seq_len += self.past_key_value[0].shape[1]
        # rope
        if self.rotary is not None:
            q_norm_fusable = (
                not q_norm_before_rope
                or (hasattr(self.q_norm, 'weight') and self.q_norm.weight is not None)
            )
            k_norm_fusable = (
                not k_norm_before_rope
                or (hasattr(self.k_norm, 'weight') and self.k_norm.weight is not None)
            )
            cos, sin = rotary_pos_emb[0], rotary_pos_emb[1]
            use_fused_rope = (
                self.export_fused_attn and torch.onnx.is_in_onnx_export()
                and self.export_fused_rope
                and not qk_norm_after_rope
                and not use_shared_kv
                and not self.k_eq_v
                and self.k_proj is not None
                and q_norm_fusable
                and k_norm_fusable
                and self.rotary.model_type not in ['chatglm', 'chatglm2', 'ernie4_5', 'glm_ocr', 'mobilemoe']
                and cos.shape[-1] == self.rope_cut_head_dim
                and sin.shape[-1] == self.rope_cut_head_dim
            )
            fuse_q_norm = use_fused_rope and q_norm_before_rope
            fuse_k_norm = use_fused_rope and k_norm_before_rope
            if use_fused_rope:
                query_states, key_states = self.fused_rope(
                    query_states,
                    key_states,
                    cos,
                    sin,
                    self.q_norm if fuse_q_norm else None,
                    self.k_norm if fuse_k_norm else None,
                )
            else:
                # Most models apply q/k norm before rotary, but Hunyuan applies it after rotary.
                if q_norm_before_rope:
                    query_states = self.q_norm(query_states)
                if k_norm_before_rope:
                    key_states = self.k_norm(key_states)
                query_states = self.rotary.apply_rotary_pos(query_states, cos, sin)
                if not use_shared_kv and self.k_proj is not None:
                    key_states = self.rotary.apply_rotary_pos(key_states, cos, sin)
        elif q_norm_before_rope or k_norm_before_rope:
            if q_norm_before_rope:
                query_states = self.q_norm(query_states)
            if k_norm_before_rope:
                key_states = self.k_norm(key_states)

        if qk_norm_after_rope:
            if hasattr(self, 'q_norm') and self.q_norm is not None:
                query_states = self.q_norm(query_states)
            if not use_shared_kv and self.k_proj is not None and hasattr(self, 'k_norm') and self.k_norm is not None:
                key_states = self.k_norm(key_states)

        # MobileLLM model llama4_text has qk_norm after rotary
        if hasattr(self, 'qk_norm') and self.qk_norm is not None :
            query_states = self.qk_norm(query_states)
            key_states = self.qk_norm(key_states)

        if self.export_fused_attn and torch.onnx.is_in_onnx_export():
            sparse_indices = None
            if self.fused_indexer is not None:
                index_query, index_key = self.index_query_key(hidden_states, cos, sin)
                sparse_indices = self.fused_indexer(index_query, index_key, self.index_k_gamma,
                                                    cos.squeeze(2), sin.squeeze(2), attention_mask)
            elif self.window_size:
                # All layers of the same window share one selection for this forward.
                cache = shared_kv_cache if shared_kv_cache is not None else {}
                window_key = ('window', self.window_size, self.kv_cache)
                if window_key not in cache:
                    cache[window_key] = FusedSparseAttentionIndexerOp.apply(
                        query_states, self.window_size + 1, self.kv_cache,
                        f'/SlidingWindow/{self.window_size}', 'SlidingWindow')
                sparse_indices = cache[window_key]
                if self.is_kv_shared_layer:
                    key_states, value_states = cache[self.kv_shared_layer_index]
                elif self.store_full_length_kv:
                    cache[self.layer_id] = (key_states, value_states)
                if getattr(self.config, 'attention_type', 'full') == 'mix':
                    attention_mask = torch.zeros((), dtype=torch.float32, device=query_states.device)
            sink = getattr(self, 'sinks', None)
            attn_output = self.fused_attn(query_states, key_states, value_states, attention_mask,
                                          sink.float() if sink is not None else None, sparse_indices=sparse_indices)
            if gate is not None:
                attn_output = attn_output * torch.sigmoid(gate)
            attn_output = self.apply_head_gate(attn_output, hidden_states)
            attn_output = self.o_proj(attn_output)
            return attn_output

        # kv cache
        if self.past_key_value is not None:
            past_key, past_value = self.past_key_value[0], self.past_key_value[1]
            key_states = torch.cat((past_key, key_states), dim=1)
            value_states = torch.cat((past_value, value_states), dim=1)

        if not use_shared_kv:
            self.past_key_value = torch.stack((key_states, value_states))

        query_states = query_states.transpose(1, 2)

        if use_shared_kv:
            # Shared KV is already in transposed format [B, heads, head_dim, seq] / [B, heads, seq, head_dim]
            pass
        else:
            key_states = key_states.permute([0, 2, 3, 1])
            value_states = value_states.transpose(1, 2)

            # Store KV for sharing (source layers that other layers will read from)
            if self.store_full_length_kv and shared_kv_cache is not None:
                shared_kv_cache[self.layer_id] = (key_states.clone(), value_states.clone())

        # repeat k/v heads if n_kv_heads < n_heads
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)
        #------- attention ----------
        # query_states @ key_states
        attn_scaling = 1.0 / math.sqrt(self.head_dim)
        if self.window_size:
            # Eager reference: visit only the causal keys in each query's window.
            past = key_states.shape[-1] - q_len
            attn_output = torch.empty_like(query_states)
            sink = getattr(self, 'sinks', None)
            if sink is not None:
                sink = sink.view(1, -1, 1, 1).expand(bsz, -1, 1, 1)
            for q in range(q_len):
                end = past + q + 1
                begin = max(0, end - self.window_size)
                scores = query_states[:, :, q:q + 1] @ key_states[..., begin:end] * attn_scaling
                if sink is not None:
                    scores = torch.cat((scores, sink), dim=-1)
                weights = F.softmax(scores, dim=-1, dtype=torch.float32)[..., :end - begin]
                attn_output[:, :, q:q + 1] = weights.to(value_states.dtype) @ value_states[:, :, begin:end]
        else:
            attn_weights = torch.matmul(query_states, key_states) * attn_scaling
            # attention_mask
            if self.fused_indexer is not None:
                index_query, index_key = self.index_query_key(hidden_states, cos, sin)
                attention_mask = self.indexer_mask(index_query, index_key, cos, sin, attention_mask)
            if attention_mask.dtype in (torch.bool, torch.int32):
                # chatglm
                attn_weights.masked_fill_(attention_mask, -10000.0)
            else:
                attn_weights = attn_weights + attention_mask

            if hasattr(self, 'sinks'):
                sinks = self.sinks.reshape(1, -1, 1, 1).to(torch.float32).expand(query_states.shape[0], -1, query_states.shape[-2], -1)
                combined_logits = torch.cat([attn_weights, sinks], dim=-1)
                combined_logits = combined_logits - combined_logits.max(dim=-1, keepdim=True).values
                probs = F.softmax(combined_logits, dim=-1, dtype=torch.float32).to(query_states.dtype)
                attn_weights = probs[..., :-1]  # we drop the sink here
            else:
                # upcast softmax to fp32
                attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)

            # attn_weights @ value_states
            attn_output = torch.matmul(attn_weights, value_states)

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, -1)

        if gate is not None:
            attn_output = attn_output * torch.sigmoid(gate)
        attn_output = self.apply_head_gate(attn_output, hidden_states)
        attn_output = self.o_proj(attn_output)
        return attn_output

    def apply_head_gate(self, attn_output, hidden_states):
        if getattr(self, 'head_gate_proj', None) is None:
            return attn_output
        bsz, q_len, _ = hidden_states.shape
        # Broadcast in 2D with the NCHW gate first; fused RoPE's NHWC tag must not reach o_proj.
        gate = torch.sigmoid(self.head_gate_proj(hidden_states)).reshape(-1, 1)
        attn_output = gate * attn_output.reshape(-1, self.head_dim)
        return attn_output.reshape(bsz, q_len, self.num_heads * self.head_dim)

def l2norm(x: torch.FloatTensor, dim: int = -1, eps: float = 1e-6):
    """This function is intended to align with the l2norm implementation in the FLA library."""
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm

def torch_chunk_gated_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
):
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    # reshape to chunks
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)

    # chunk decay
    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim).to(value)
        if initial_state is None
        else initial_state.to(value)
    )
    core_attn_out = torch.zeros_like(value)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1)

    # for each chunk
    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = (q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]).masked_fill_(mask, 0)
        v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1])
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def torch_recurrent_gated_delta_rule(
    query, key, value, g, beta, initial_state, output_final_state, use_qk_l2norm_in_kernel=False
):
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    core_attn_out = torch.zeros(batch_size, num_heads, sequence_length, v_head_dim).to(value)
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim).to(value)
        if initial_state is None
        else initial_state.to(value)
    )

    for i in range(sequence_length):
        q_t = query[:, :, i]
        k_t = key[:, :, i]
        v_t = value[:, :, i]
        g_t = g[:, :, i].exp().unsqueeze(-1).unsqueeze(-1)
        beta_t = beta[:, :, i].unsqueeze(-1)

        last_recurrent_state = last_recurrent_state * g_t
        kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def torch_gated_delta_rule(
    query,       # [B, L, H, K]   query vectors
    key,         # [B, L, H, K]   key vectors
    value,       # [B, L, H, V]   value vectors
    g,           # [B, L, H]      log-space decay (negative values)
    beta,        # [B, L, H]      learning rate for delta update
    initial_state=None,           # [B, H, K, V]  initial recurrent state
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
):
    """
    Non-chunk implementation of Gated Delta Rule (Linear Attention).
    Mathematically equivalent to torch_chunk_gated_delta_rule.

    Maintains a key-value memory (state S) of shape [K, V] per head,
    updated at each timestep using the Delta Learning Rule with gating.

    Per-step formula (for each head independently):
    ─────────────────────────────────────────────────
        S_t  = S_{t-1} * exp(g_t)              # 1. decay old memory
        v_pred = S_t^T @ k_t                   # 2. predict value for current key
        delta  = beta_t * (v_t - v_pred)       # 3. prediction error * learning rate
        S_t    = S_t + k_t @ delta^T           # 4. update memory (outer product)
        o_t    = S_t^T @ (q_t / sqrt(d_k))     # 5. query the memory
    ─────────────────────────────────────────────────

    Shapes:
        S:     [B, H, K, V]   recurrent state (key-value memory)
        k_t:   [B, H, K]      key at timestep t
        v_t:   [B, H, V]      value at timestep t
        q_t:   [B, H, K]      query at timestep t
        g_t:   [B, H]         log-decay scalar per head
        beta_t:[B, H]         learning rate scalar per head
        o_t:   [B, H, V]      output at timestep t
    """
    initial_dtype = query.dtype

    # Optional: L2 normalize Q, K before computation
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)

    # [B, L, H, D] -> [B, H, L, D], all in float32
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32)
        for x in (query, key, value, beta, g)
    ]

    B, H, L, K = key.shape
    V = value.shape[-1]

    # Scale query: q = q / sqrt(d_k)
    query = query * (K ** -0.5)

    # Initialize recurrent state S: [B, H, K, V]
    if initial_state is None:
        S = torch.zeros(B, H, K, V, device=query.device, dtype=torch.float32)
    else:
        S = initial_state.to(torch.float32)

    outputs = []

    for t in range(L):
        q_t = query[:, :, t]       # [B, H, K]
        k_t = key[:, :, t]         # [B, H, K]
        v_t = value[:, :, t]       # [B, H, V]
        g_t = g[:, :, t]           # [B, H]
        beta_t = beta[:, :, t]     # [B, H]

        # ── Step 1: Decay ──
        # S = S * exp(g_t),  g_t < 0 so this shrinks old memory
        S = S * g_t[:, :, None, None].exp()

        # ── Step 2: Read (predict value for current key) ──
        # v_pred = S^T @ k_t : [B, H, K, V]^T @ [B, H, K, 1] -> [B, H, V]
        v_pred = (S.transpose(-1, -2) @ k_t.unsqueeze(-1)).squeeze(-1)

        # ── Step 3: Delta (prediction error * learning rate) ──
        # delta = beta_t * (v_t - v_pred) : [B, H, V]
        delta = beta_t[:, :, None] * (v_t - v_pred)

        # ── Step 4: Write (update memory with outer product) ──
        # S += k_t @ delta^T : [B, H, K, 1] @ [B, H, 1, V] -> [B, H, K, V]
        S = S + k_t.unsqueeze(-1) @ delta.unsqueeze(-2)

        # ── Step 5: Query (read output from updated memory) ──
        # o_t = S^T @ q_t : [B, H, K, V]^T @ [B, H, K, 1] -> [B, H, V]
        o_t = (S.transpose(-1, -2) @ q_t.unsqueeze(-1)).squeeze(-1)

        outputs.append(o_t)

    # Stack: list of [B, H, V] -> [B, H, L, V]
    core_attn_out = torch.stack(outputs, dim=2)

    if not output_final_state:
        S = None

    # [B, H, L, V] -> [B, L, H, V], restore original dtype
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, S


class ShortConvAttention(torch.nn.Module):
    def __init__(self, attn, layer_id, config, mapper):
        super().__init__()
        self.layer_id = layer_id
        self.hidden_size = config.hidden_size
        self.conv_kernel_size = config.conv_L_cache

        ModelMapper.do_map(self, attn, mapper['linear_attention'])

        self.fused_attn = FusedLinearAttention(
            name=f'/layers.{layer_id}/self_attn/FusedLinearAttention',
            attn_type="short_conv",
            num_k_heads=1,
            num_v_heads=1,
            head_k_dim=self.hidden_size,
            head_v_dim=self.hidden_size,
            use_qk_l2norm=False
        )
        self.conv_state = None
        self.kv_cache = True

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Note: ShortConvAttention is mask-free; `attention_mask` is accepted
        # only to keep the call signature uniform with `Attention.forward` and
        # is intentionally unused.
        batch_size, seq_len, _ = hidden_states.shape

        # in_proj: [B, L, H] -> [B, L, 3H]
        bcx = self.in_proj(hidden_states)

        if not self.kv_cache:
            b, c, x = bcx.chunk(3, dim=-1)
            convolved = self.conv((b * x).transpose(1, 2))[..., :seq_len]
            return self.out_proj(c * convolved.transpose(1, 2))

        if torch.onnx.is_in_onnx_export():
            # ONNX path: pass through FusedLinearAttention custom op
            bcx_t = bcx.transpose(1, 2)  # [B, 3H, L]
            attn_out = self.fused_attn(bcx_t, conv_weight=self.conv.weight.data.detach())
            # attn_out: [B, L, 1, H] -> [B, L, H]
            attn_out = attn_out.view(batch_size, seq_len, -1)
            output = self.out_proj(attn_out)
            return output

        # Test path: manual computation
        # Split into B_, C_, x_ each [B, L, H]
        B_, C_, x_ = bcx.chunk(3, dim=-1)
        # Bx = B_ * x_
        Bx = B_ * x_
        # Transpose for conv: [B, H, L]
        Bx = Bx.transpose(1, 2)

        conv_state_size = self.conv_kernel_size - 1
        if self.conv_state is not None:
            conv_input = torch.cat([self.conv_state, Bx], dim=-1)
            conv_out = F.conv1d(conv_input, self.conv.weight, padding=0, groups=self.hidden_size)
            new_conv_state = conv_input[:, :, -conv_state_size:]
        else:
            new_conv_state = F.pad(Bx, (conv_state_size - Bx.shape[-1], 0))
            conv_out = self.conv(Bx)[:, :, :seq_len]

        # No SiLU for short_conv (unlike gated_delta_rule)
        # Transpose back: [B, H, L] -> [B, L, H]
        conv_out = conv_out.transpose(1, 2)
        # y = C_ * conv_out
        y = C_ * conv_out
        output = self.out_proj(y)

        self.conv_state = new_conv_state
        return output


class LinearAttention(torch.nn.Module):
    def __init__(self, attn, layer_id, config, rotary, mapper):
        super().__init__()
        self.layer_id = layer_id
        self.config = config
        self.hidden_size = config.hidden_size
        self.head_dim = config.head_dim

        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.conv_state_size = self.conv_kernel_size - 1
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads

        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_dim = self.key_dim * 2 + self.value_dim

        ModelMapper.do_map(self, attn, mapper['linear_attention'])

        original_norm = self.norm
        self.norm = RMSNorm(self.head_v_dim, eps=config.rms_norm_eps,
                            gate_activation=getattr(original_norm, 'activation', 'silu'))
        self.norm.weight.data = original_norm.weight.data

        export_args = getattr(config, 'export_args', None)
        # Defaults off rather than following llmexport's --fuse_linear_attn_gate
        # default: export_args is None for callers outside llmexport, which have
        # no flag to turn the fold back off again.
        self.gate_fold = getattr(export_args, 'fuse_linear_attn_gate', False)
        gate_coef = None
        gate_bias = None
        if self.gate_fold:
            assert self.num_v_heads <= 64, \
                f"gate_fold requires num_v_heads <= 64, got {self.num_v_heads}"
            gate_coef = (-self.A_log.float().exp()).tolist()
            gate_bias = self.dt_bias.float().tolist()

        self.fused_attn = FusedLinearAttention(
            name=f'/layers.{layer_id}/self_attn/FusedLinearAttention',
            attn_type="gated_delta_rule",
            num_k_heads=self.num_k_heads,
            num_v_heads=self.num_v_heads,
            head_k_dim=self.head_k_dim,
            head_v_dim=self.head_v_dim,
            use_qk_l2norm=True,
            gate_fold=self.gate_fold,
            gate_coef=gate_coef,
            gate_bias=gate_bias,
        )
        # The four in_proj_* stay separate Linears in the exported graph;
        # MNNConvert's FuseTransformerC4 groups them into one FusedLinear at
        # convert time. This fusion is unconditional (not gated by
        # --transformerFuseQkvProj) because the LinearAttention runtime op only
        # runs correctly on C4-fused projections, unlike regular Attention.
        self.conv_state = None
        self.rnn_state = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Note: LinearAttention is mask-free; `attention_mask` is accepted
        # only to keep the call signature uniform with `Attention.forward` and
        # is intentionally unused.
        batch_size, seq_len, _ = hidden_states.shape

        # 1. Linear Projections
        # mixed_qkv: [B, L, 2*key_dim + value_dim]
        mixed_qkv = self.in_proj_qkv(hidden_states)
        # Gate, Beta, Z projections
        z = self.in_proj_z(hidden_states) # [B, L, value_dim]
        b = self.in_proj_b(hidden_states) # [B, L, num_v_heads]
        a = self.in_proj_a(hidden_states) # [B, L, num_v_heads]
        # Transpose for Conv1d: [B, Dim, L]
        mixed_qkv = mixed_qkv.transpose(1, 2)

        # 2. Pre-compute gates
        beta = torch.sigmoid(b)
        # Numerically stable softplus (equivalent to F.softplus): exp input stays <= 0,
        # avoiding exp overflow in fp16 backends (e.g. QNN/HTP) that leads to GDN decay
        # NaN, while leaving mathematically identical results on CPU/fp32.
        _sp_x = a.float() + self.dt_bias
        _stable_softplus = torch.relu(_sp_x) + torch.log(1.0 + torch.exp(-torch.abs(_sp_x)))
        gate = -self.A_log.float().exp() * _stable_softplus

        if torch.onnx.is_in_onnx_export():
            if self.gate_fold:
                attn_out = self.fused_attn(mixed_qkv, a, b, self.conv1d.weight.data.detach())
            else:
                attn_out = self.fused_attn(mixed_qkv, gate, beta, self.conv1d.weight.data.detach())
            attn_out = attn_out.reshape(-1, self.head_v_dim)
            # The RMSNorm(x)*silu(z) segment stays spelled out here
            # (Reshape/RMSNorm/SILU/MUL); MNNConvert's FuseTransformerC4 folds it
            # into one GatedRMSNorm op when --transformerFuseC4 is on.
            z = z.reshape(-1, self.head_v_dim)
            attn_out = self.norm(attn_out, z)
            attn_out = attn_out.view(batch_size, seq_len, -1)
            output = self.out_proj(attn_out)
            return output

        # === Normal path: full computation for testing ===
        # 3. State Management (Conv State & Recurrent State)
        if self.conv_state is not None:
            conv_state = self.conv_state
            conv_input = torch.cat([conv_state, mixed_qkv], dim=-1)
            mixed_qkv = F.silu(F.conv1d(conv_input, self.conv1d.weight, self.conv1d.bias, padding=0, groups=self.conv_dim))
            new_conv_state = conv_input[:, :, -self.conv_state_size:]
        else:
            new_conv_state = F.pad(mixed_qkv, (self.conv_state_size - mixed_qkv.shape[-1], 0))
            mixed_qkv = F.silu(self.conv1d(mixed_qkv)[:, :, :seq_len])

        # 4. Split Q, K, V
        mixed_qkv = mixed_qkv.transpose(1, 2)
        query, key, value = torch.split(
            mixed_qkv,
            [self.key_dim, self.key_dim, self.value_dim],
            dim=-1
        )
        query = query.view(batch_size, seq_len, self.num_k_heads, self.head_k_dim)
        key = key.view(batch_size, seq_len, self.num_k_heads, self.head_k_dim)
        value = value.view(batch_size, seq_len, self.num_v_heads, self.head_v_dim)

        # 5. GQA Expansion
        if self.num_v_heads > self.num_k_heads:
            factor = self.num_v_heads // self.num_k_heads
            query = query.repeat_interleave(factor, dim=2)
            key = key.repeat_interleave(factor, dim=2)

        # 6. Gated Delta Rule
        if self.rnn_state is None:
            attn_out, last_recurrent_state = torch_gated_delta_rule(
                query, key, value,
                g=gate, beta=beta,
                initial_state=None,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
        else:
            recurrent_state = self.rnn_state
            attn_out, last_recurrent_state = torch_recurrent_gated_delta_rule(
                query, key, value,
                g=gate, beta=beta,
                initial_state=recurrent_state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )

        # 7. Post-process
        attn_out = attn_out.reshape(-1, self.head_v_dim)
        z = z.reshape(-1, self.head_v_dim)
        attn_out = self.norm(attn_out, z)
        attn_out = attn_out.view(batch_size, seq_len, -1)
        output = self.out_proj(attn_out)

        # Update internal state
        self.conv_state = new_conv_state
        self.rnn_state = last_recurrent_state

        return output


def create_linear_attention(attn, layer_id, config, rotary, mapper):
    """Factory function for creating LinearAttention variants based on config."""
    if hasattr(config, 'conv_L_cache') and config.conv_L_cache > 0:
        return ShortConvAttention(attn, layer_id, config, mapper)
    return LinearAttention(attn, layer_id, config, rotary, mapper)


def qwen38_attention(attention, config, layer_id, kv_cache=True):
    """Attention-only Qwen3.8-Flash-Next adapter; not a whole-model registration.

    The caller supplies current-token partial MRoPE cos/sin [1, L, R] and a
    causal mask [1, 1, L, past+L] (int32 keep-mask or float additive mask).
    SequenceStatePolicy describes cache updates for the fused operator, including the raw indexer keys
    and block-start rotary embeddings. Indexer RMSNorm gamma is canonical (1+w).
    Equal block scores prefer lower block IDs; torch.topk does not specify tie order.
    """
    layer_type = config.layer_types[layer_id]
    if layer_type == 'indexed_attention':
        return QwenSparseAttention(attention, config, layer_id, kv_cache)
    if layer_type != 'linear_attention':
        raise ValueError(f'Unsupported Qwen3.8 attention layer: {layer_type}')
    if not kv_cache:
        raise ValueError('The GDN adapter requires a stateful cache')
    if config.hidden_act != 'silu':
        raise ValueError('The GDN convolution currently requires SiLU')
    fields = ('in_proj_qkv', 'in_proj_z', 'in_proj_b', 'in_proj_a', 'out_proj', 'conv1d', 'norm', 'dt_bias', 'A_log')
    return LinearAttention(attention, layer_id, config, None, {'linear_attention': {name: name for name in fields}})


class QwenSparseAttention(torch.nn.Module):
    def __init__(self, attention, config, layer_id=0, kv_cache=True):
        super().__init__()
        if config.indexer_kv_heads != 1:
            raise ValueError('QSA requires one shared indexer key head')
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.index_heads = config.indexer_n_heads
        self.index_dim = config.indexer_head_dim
        self.epsilon = config.rms_norm_eps
        self.q_proj = attention.q_proj
        self.k_proj = attention.k_proj
        self.v_proj = attention.v_proj
        self.o_proj = attention.o_proj
        self.index_qk_proj = attention.indexer.index_qk_proj
        for name, norm in (('q_gamma', attention.q_norm), ('k_gamma', attention.k_norm),
                           ('index_q_gamma', attention.indexer.q_layernorm),
                           ('index_k_gamma', attention.indexer.k_layernorm)):
            if getattr(norm, 'group_size', None) is not None:
                raise ValueError('Grouped QSA RMSNorm is not supported')
            self.register_buffer(name, 1.0 + norm.weight.detach().float())
        self.fused_indexer, self.fused_attn = _qsa_ops(config, layer_id, self.num_heads * self.head_dim, kv_cache)

    def _norm_rotate(self, tensor, gamma, cosine, sine):
        return Rotary.phi_rotary_pos(_qsa_norm(tensor, gamma, self.epsilon), cosine.unsqueeze(2), sine.unsqueeze(2))

    def forward(self, hidden_states, cosine, sine, attention_mask):
        if not torch.onnx.is_in_onnx_export():
            raise RuntimeError('QwenSparseAttention is an export adapter; use the HuggingFace module for eager inference')
        batch = hidden_states.shape[0]
        # Infer sequence length from each projection so legacy ONNX tracing of
        # FakeLinear cannot freeze the prefill length to the example input.
        query, gate = self.q_proj(hidden_states).reshape(batch, -1, self.num_heads, 2 * self.head_dim).chunk(2, -1)
        query = self._norm_rotate(query, self.q_gamma, cosine, sine)
        key = self.k_proj(hidden_states).reshape(batch, -1, self.kv_heads, self.head_dim)
        key = self._norm_rotate(key, self.k_gamma, cosine, sine)
        value = self.v_proj(hidden_states).reshape(batch, -1, self.kv_heads, self.head_dim)
        index_query, index_key = _index_query_key(self.index_qk_proj, hidden_states, self.index_heads, self.index_dim)
        index_query = self._norm_rotate(index_query, self.index_q_gamma, cosine, sine)
        if attention_mask.dtype == torch.bool:
            attention_mask = attention_mask.to(torch.int32)
        indices = self.fused_indexer(index_query, index_key, self.index_k_gamma, cosine, sine, attention_mask)
        output = self.fused_attn(query, key, value, attention_mask, sparse_indices=indices)
        output = output * torch.sigmoid(gate.reshape(batch, -1, self.num_heads * self.head_dim))
        return self.o_proj(output)


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def _compute_yarn_parameters(rotary_dim, base_theta, scaling_config, max_position_embeddings):
    """
    计算 YaRN (Yet another RoPE extensioN method) 的参数。
    此函数等价于 Hugging Face Transformers 中的 YaRN 实现。

    Args:
        rotary_dim (int): RoPE 的维度。
        base_theta (float): RoPE 的基础 theta 值。
        scaling_config (dict): 包含 YaRN 特定配置的字典。
        max_position_embeddings (int): 模型的最大位置编码。

    Returns:
        tuple[torch.Tensor, float]:
            - inv_freq (torch.Tensor): 计算好的、用于 RoPE 的逆频率 (即 theta)。
            - attention_scaling (float): 应用于 Query 向量的缩放因子。
    """
    def get_mscale(scale, m_scale):
        if scale <= 1:
            return 1.0
        return 0.1 * m_scale * math.log(scale) + 1.0

    def find_correction_dim(num_rotations, d, b, max_pos):
        return (d * math.log(max_pos / (num_rotations * 2 * math.pi))) / (2 * math.log(b))

    def find_correction_range(low_rot, high_rot, d, b, max_pos):
        low = find_correction_dim(low_rot, d, b, max_pos)
        high = find_correction_dim(high_rot, d, b, max_pos)
        if scaling_config.get("truncate", True):
            low, high = math.floor(low), math.ceil(high)
        return max(0, low), min(d - 1, high)

    def linear_ramp_factor(mn, mx, d):
        if mn == mx:
            mx += 0.001
        linear_func = (torch.arange(d, dtype=torch.float32) - mn) / (mx - mn)
        return torch.clamp(linear_func, 0, 1)

    # 1. 提取 YaRN 参数
    factor = scaling_config['factor']
    beta_fast = scaling_config.get("beta_fast", 32)
    beta_slow = scaling_config.get("beta_slow", 1)
    original_max_pos = scaling_config.get("original_max_position_embeddings", max_position_embeddings)
    mscale = scaling_config.get("mscale", 1.0)

    # 2. 计算 attention_scaling (即 attention_factor)
    attention_scaling = get_mscale(factor, mscale)

    # 3. 计算 inv_freq (即 theta)
    dim = rotary_dim

    # 计算插值和外推的频率
    pos_freqs = base_theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    inv_freq_extrapolation = 1.0 / pos_freqs
    inv_freq_interpolation = 1.0 / (factor * pos_freqs)

    # 找到需要修正的维度范围
    low, high = find_correction_range(beta_fast, beta_slow, dim, base_theta, original_max_pos)

    # 创建维度混合的 ramp (作用于 dim//2 的频率上)
    inv_freq_extrapolation_factor = 1 - linear_ramp_factor(low, high, dim // 2)

    # 混合插值和外推频率，得到最终的 inv_freq
    inv_freq = (
        inv_freq_interpolation * (1 - inv_freq_extrapolation_factor)
        + inv_freq_extrapolation * inv_freq_extrapolation_factor
    )

    return inv_freq, attention_scaling

class Rotary(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        if config is None: return
        self.rope_theta = config.rope_theta
        self.rope_ratio = config.rope_ratio
        if self.rope_ratio is not None:
            self.rope_theta *= self.rope_ratio
        self.rotary_dim = config.head_dim
        self.model_type = config.model_type
        if hasattr(config, 'rotary_dim'):
            self.rotary_dim = config.rotary_dim
        if self.model_type == 'chatglm':
            self.rotary_dim = config.head_dim // 2

        # Qwen3.5 / LFM2 style: flat rope_parameters dict
        if hasattr(config, 'rope_parameters') and config.rope_parameters is not None:
            rp = config.rope_parameters
            # Detect gemma4-style per-layer-type rope_parameters (dict of dicts)
            is_per_layer_type = any(isinstance(v, dict) for v in rp.values())
            if not is_per_layer_type:
                if 'rope_theta' in rp:
                    self.rope_theta = rp['rope_theta']
                if 'partial_rotary_factor' in rp:
                    self.partial_rotary_factor = rp['partial_rotary_factor']
                    self.rotary_dim = int(self.rotary_dim * self.partial_rotary_factor)
                config.rope_scaling = rp
        if not hasattr(self, 'partial_rotary_factor') and getattr(config, 'partial_rotary_factor', None) is not None:
            # transformers 4.x keeps the factor at the top level of the config (phi3, stablelm, glm)
            self.partial_rotary_factor = config.partial_rotary_factor
            self.rotary_dim = int(self.rotary_dim * self.partial_rotary_factor)

        self.mrope_section = None
        self.theta_sections = None
        self.attention_scaling = 1.0
        self.is_scaled = False
        self.mrope_interleaved = False
        self.mrope_axes = 3

        def get_theta():
            return 1.0 / (self.rope_theta ** (torch.arange(0, self.rotary_dim, 2, dtype=torch.float32) / self.rotary_dim))
        # default rope type's theta
        self.theta = get_theta()
        # other type
        if hasattr(config, 'rope_scaling') and config.rope_scaling is not None:
            scaling_config = dict(config.rope_scaling)
            if 'xdrope_section' in scaling_config and 'mrope_section' not in scaling_config:
                scaling_config['mrope_section'] = scaling_config['xdrope_section']
            # get rope_type
            rope_type = 'default'
            if 'type' in scaling_config:
                rope_type = scaling_config['type']
            elif 'rope_type' in scaling_config:
                rope_type = scaling_config['rope_type']
            if rope_type == 'xdrope':
                rope_type = 'dynamic'
            # gen theta for rope_type
            if rope_type == 'dynamic': # NTK
                if 'alpha' in scaling_config: # NTKAlpha in Hunyuan
                    self.rope_theta *= (scaling_config['alpha'] ** (self.rotary_dim / (self.rotary_dim - 2)))
                else: # NTKScaling
                    pass
                self.theta = get_theta()
            elif rope_type == 'yarn':
                self.is_scaled = True
                self.theta, self.attention_scaling = _compute_yarn_parameters(
                    rotary_dim=self.rotary_dim,
                    base_theta=self.rope_theta,
                    scaling_config=scaling_config,
                    max_position_embeddings=config.max_position_embeddings
                )
            elif rope_type == 'llama3':
                factor = scaling_config['factor']
                low = scaling_config['low_freq_factor']
                high = scaling_config['high_freq_factor']
                original_length = scaling_config['original_max_position_embeddings']
                wavelength = 2 * math.pi / self.theta
                scaled = self.theta / factor
                if high != low:
                    smooth = (original_length / wavelength - low) / (high - low)
                    scaled = torch.where(wavelength >= original_length / high,
                                         (1 - smooth) * scaled + smooth * self.theta, self.theta)
                else:
                    scaled = self.theta
                self.theta = torch.where(wavelength > original_length / low, self.theta / factor, scaled)
            elif rope_type == 'longrope': # longrope in MiniCPM
                self.is_scaled = True
                original_max_position_embeddings = config.rope_scaling['original_max_position_embeddings']
                scale = (config.max_position_embeddings / original_max_position_embeddings)
                self.attention_scaling = math.sqrt(1 + math.log(scale) / math.log(original_max_position_embeddings))
                # long_factor = config.rope_scaling['long_factor']
                short_factor = config.rope_scaling['short_factor']
                self.theta = get_theta() / torch.tensor(short_factor, dtype=torch.float32)

            # mrope for multimode
            if 'mrope_section' in scaling_config:
                self.mrope_interleaved = scaling_config.get('mrope_interleaved',
                                                             scaling_config.get('interleaved', False))
                self.mrope_section = scaling_config['mrope_section']
                self.mrope_axes = len(self.mrope_section)
                self.theta = get_theta().unsqueeze(0)
                self.theta_sections = self.theta.split(self.mrope_section, dim=-1)
                def apply_interleaved_mrope(freqs, mrope_section):
                    # mrope apply func from qwen3-vl
                    freqs_t = freqs[0]  # just overwrite the first dimension T
                    for dim, offset in enumerate((1, 2), start=1):  # H, W
                        length = mrope_section[dim] * 3
                        idx = slice(offset, length, 3)
                        freqs_t[..., idx] = freqs[dim, ..., idx]
                    return freqs_t
                if self.mrope_interleaved:
                    half_rotary = self.rotary_dim // 2
                    freq_idx = torch.arange(0, 3 * half_rotary).reshape(3, 1, half_rotary)
                    self.mrope_reindex = apply_interleaved_mrope(freq_idx, self.mrope_section).flatten()

        self.is_mrope = self.theta_sections is not None or self.mrope_interleaved
        self.rope_table_split = 2048
        self.rope_max_pos = getattr(config, 'max_position_embeddings', None) or 131072
        self.rope_tables_interleaved = self.model_type in ['ernie4_5', 'mobilemoe'] and not self.is_mrope
        self.build_rope_tables()

    def build_rope_tables(self):
        # fp16-safe rope tables (shared by forward and mrope_forward).
        # Backends running the graph in fp16 cannot represent integer positions
        # >= 2048 exactly (spacing 2 at 2048, 4 at 4096), so baking
        # position.float() * theta into the graph makes adjacent positions
        # collide into bit-identical cos/sin and garbles attention past 4096.
        # Instead keep the position integer, split it as p = 2048 * q + r (exact
        # int ops), and gather cos/sin from two tables whose angles were folded
        # into [0, 2pi) in float64:
        #   angle(p) = q * (2048 * theta) + r * theta  (mod 2pi)
        #   cos(p)   = cosH[q] * cosL[r] - sinH[q] * sinL[r]
        #   sin(p)   = sinH[q] * cosL[r] + cosH[q] * sinL[r]
        # Every tensor the backend touches then stays in [-1, 1], which fp16
        # represents to ~6e-4 - a harmless phase jitter instead of total loss.
        # Must be re-called by anyone mutating self.theta after __init__.
        # reserve 4x max_pos so dynamic extrapolation (NTK, user-extended
        # context) still gets exact angles; the clamp in _rope_cos_sin() is only
        # a last-resort guard against out-of-bounds gathers.
        self.rope_high_entries = (4 * self.rope_max_pos) // self.rope_table_split + 2
        theta64 = self.theta.reshape(-1).to(torch.float64)
        two_pi = 2.0 * math.pi
        low_angle = (torch.arange(self.rope_table_split, dtype=torch.float64).reshape(-1, 1) * theta64) % two_pi
        high_angle = (torch.arange(self.rope_high_entries, dtype=torch.float64).reshape(-1, 1)
                      * ((self.rope_table_split * theta64) % two_pi)) % two_pi
        self.rope_cos_low = torch.cos(low_angle).float()
        self.rope_sin_low = torch.sin(low_angle).float()
        self.rope_cos_high = torch.cos(high_angle).float()
        self.rope_sin_high = torch.sin(high_angle).float()
        if self.rope_tables_interleaved:
            self.rope_cos_low = self.rope_cos_low.repeat_interleave(2, dim=-1)
            self.rope_sin_low = self.rope_sin_low.repeat_interleave(2, dim=-1)
            self.rope_cos_high = self.rope_cos_high.repeat_interleave(2, dim=-1)
            self.rope_sin_high = self.rope_sin_high.repeat_interleave(2, dim=-1)

    def _rope_cos_sin(self, position_ids):
        # fp16-safe gather of cos/sin for integer positions; see build_rope_tables.
        device = position_ids.device
        shape = position_ids.shape
        # clamp the position itself: positions outside the reserved table range
        # are outside the model's usable window anyway, and an out-of-range
        # gather in the exported graph reads garbage memory instead of failing.
        # Bounding pos first keeps q and r consistent by construction (q in
        # [0, high_entries), r in [0, split)) with only Div/Mul/Sub. pos is
        # non-negative here so trunc == floor, but trunc avoids the Mod/Xor
        # sign handling that floor's ONNX lowering emits and Metal cannot run.
        pos_max = self.rope_high_entries * self.rope_table_split - 1
        pos = position_ids.reshape(-1).long().clamp(0, pos_max)
        q = torch.div(pos, self.rope_table_split, rounding_mode='trunc')
        r = pos - q * self.rope_table_split
        cos_h = torch.nn.functional.embedding(q, self.rope_cos_high.to(device))
        sin_h = torch.nn.functional.embedding(q, self.rope_sin_high.to(device))
        cos_l = torch.nn.functional.embedding(r, self.rope_cos_low.to(device))
        sin_l = torch.nn.functional.embedding(r, self.rope_sin_low.to(device))
        cos_pos = cos_h * cos_l - sin_h * sin_l
        sin_pos = sin_h * cos_l + cos_h * sin_l
        if len(shape) > 1:
            cos_pos = cos_pos.reshape(*shape, -1)
            sin_pos = sin_pos.reshape(*shape, -1)
        return cos_pos, sin_pos

    def forward(self, position_ids):
        if self.is_mrope:
            return self.mrope_forward(position_ids)
        cos_pos, sin_pos = self._rope_cos_sin(position_ids.reshape(-1))
        rotary_pos_emb = torch.stack([cos_pos, sin_pos])
        if not self.rope_tables_interleaved:
            if self.model_type in ['ernie4_5', 'mobilemoe']:
                rotary_pos_emb = torch.stack((rotary_pos_emb, rotary_pos_emb), dim=-1)
                rotary_pos_emb = rotary_pos_emb.reshape(*rotary_pos_emb.shape[:-2], -1)
            elif self.model_type != 'chatglm2':
                rotary_pos_emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        rotary_pos_emb = rotary_pos_emb.unsqueeze(2).unsqueeze(1)
        if self.is_scaled:
            rotary_pos_emb *= self.attention_scaling
        return rotary_pos_emb

    def mrope_forward(self, position_ids):
        # position_ids: [axes, seq]. Gather fp16-safe cos/sin per axis first
        # ([axes, seq, half]); the branch-specific reorderings below are pure
        # index selections, which commute with the elementwise cos/sin, so the
        # result is identical to rotating position.float() * theta directly -
        # without ever materializing a large float position in the graph.
        cos_all, sin_all = self._rope_cos_sin(position_ids)
        if self.mrope_interleaved:
            half3 = 3 * self.rotary_dim // 2
            cos_pos = cos_all.transpose(1, 0).reshape(-1, half3)[:, self.mrope_reindex]
            sin_pos = sin_all.transpose(1, 0).reshape(-1, half3)[:, self.mrope_reindex]
        elif self.model_type == 'hunyuan_vl':
            cos_all = torch.cat((cos_all, cos_all), dim=-1)
            sin_all = torch.cat((sin_all, sin_all), dim=-1)
            full_sections = [section * 2 for axis, section in enumerate(self.mrope_section)]
            cos_chunks = [cos_all[axis].split(full_sections, dim=-1) for axis in range(self.mrope_axes)]
            sin_chunks = [sin_all[axis].split(full_sections, dim=-1) for axis in range(self.mrope_axes)]
            cos_pos = torch.cat([
                cos_chunks[axis % self.mrope_axes][axis] for axis, section in enumerate(full_sections)
            ], dim=-1)
            sin_pos = torch.cat([
                sin_chunks[axis % self.mrope_axes][axis] for axis, section in enumerate(full_sections)
            ], dim=-1)
        else:
            cos_pos = torch.cat([
                cos_all[axis].split(self.mrope_section, dim=-1)[axis]
                for axis, section in enumerate(self.mrope_section)
            ], dim=-1)
            sin_pos = torch.cat([
                sin_all[axis].split(self.mrope_section, dim=-1)[axis]
                for axis, section in enumerate(self.mrope_section)
            ], dim=-1)
        rotary_pos_emb = torch.stack([cos_pos, sin_pos])
        if self.model_type in ['glm_ocr']:
            # interleaved doubling: [c0,c0,c1,c1,...,cn,cn]
            rotary_pos_emb = torch.stack((rotary_pos_emb, rotary_pos_emb), dim=-1)
            rotary_pos_emb = rotary_pos_emb.reshape(*rotary_pos_emb.shape[:-2], -1)
        elif self.model_type == 'hunyuan_vl':
            pass
        else:
            rotary_pos_emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        rotary_pos_emb = rotary_pos_emb.unsqueeze(2).unsqueeze(1)
        return rotary_pos_emb

    def apply_rotary_pos(self, x, cos, sin):
        if self.model_type == 'chatglm':
            return self.chatglm_rotary_pos(x, cos, sin)
        if self.model_type == 'chatglm2':
            return self.chatglm2_rotary_pos(x, cos, sin)
        if self.model_type in ['phi-msft', 'qwen3_5', 'qwen3_5_moe', 'qwen3_5_text', 'minicpmv4_7', 'minicpm_ocr']:
            return self.phi_rotary_pos(x, cos, sin)
        if self.model_type in ['ernie4_5', 'glm_ocr', 'mobilemoe']:
            return self.ernie_rotary_pos(x, cos, sin)
        # Auto-detect partial rotary: cos/sin dim < x dim
        if cos.shape[-1] < x.shape[-1]:
            return self.phi_rotary_pos(x, cos, sin)
        return self.llama_rotary_pos(x, cos, sin)

    def llama_rotary_pos(self, x, cos, sin):
        x = (x * cos) + (rotate_half(x) * sin)
        return x

    def ernie_rotary_pos(self, x, cos, sin):
        rotate_half_x = torch.stack(
            [-x[:, :, :, 1::2], x[:, :, :, 0::2]], dim=-1
        ).reshape(x.shape)
        x = (x * cos) + (rotate_half_x * sin)
        return x

    @staticmethod
    def phi_rotary_pos(x, cos, sin):
        # Use cos dim to determine rotary_dim (handles per-layer different rotary_dim)
        rotary_dim = cos.shape[-1]
        x, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
        x = (x * cos) + (rotate_half(x) * sin)
        return torch.cat((x, x_pass), dim=-1)

    def chatglm2_rotary_pos(self, x, cos, sin):
        x, x_pass = x[..., :self.rotary_dim], x[..., self.rotary_dim:]
        b, s, n, h = x.shape
        xshaped = x.view(b, s, n, h//2, 2)
        x = torch.concat(
            [
                xshaped[..., 0] * cos - xshaped[..., 1] * sin,
                xshaped[..., 1] * cos + xshaped[..., 0] * sin,
            ],
            -1,
        )
        return torch.cat((x, x_pass), dim=-1)

    def chatglm_rotary_pos(self, x, cos, sin):
        seq = x.shape[1]
        x1, x2 = x[..., :self.rotary_dim], x[..., self.rotary_dim:]
        cos1, sin1 = cos[:, :seq, ...], sin[:, :seq, ...]
        cos2, sin2 = cos[:, seq:, ...], sin[:, seq:, ...]
        x1 = (x1 * cos1) + (rotate_half(x1) * sin1)
        x2 = (x2 * cos2) + (rotate_half(x2) * sin2)
        return torch.cat((x1, x2), dim=-1)

class VisionRotary(Rotary):
    def __init__(self, config):
        super().__init__(config)

    # support [h_pos, w_pos]
    def forward(self, position_ids):
        # [2, patch_len, 1]
        position_ids = position_ids.float().unsqueeze(-1)
        idx_theta = position_ids * self.theta
        # [patch_len, rotary_dim]
        idx_theta = idx_theta.permute(1, 0, 2).reshape(-1, self.rotary_dim)
        rotary_pos_emb = torch.stack([torch.cos(idx_theta), torch.sin(idx_theta)])
        rotary_pos_emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        rotary_pos_emb = rotary_pos_emb.unsqueeze(2).unsqueeze(1)
        return rotary_pos_emb

    def apply_rotary_pos(self, x, cos, sin):
        x = (x * cos) + (rotate_half(x) * sin)
        return x

class GptOssExpert(torch.nn.Module):
    def __init__(self, hidden_size, expert_dim):
        super().__init__()
        self.expert_dim = expert_dim
        self.gate_up_proj_linear = torch.nn.Linear(hidden_size, 2 * expert_dim)
        self.down_proj_linear = torch.nn.Linear(expert_dim, hidden_size)
        self.alpha = 1.702
        self.limit = 7.0

    def forward(self, hidden_states: torch.Tensor, debug=False) -> torch.Tensor:
        gate_up = self.gate_up_proj_linear(hidden_states)
        gate, up = gate_up[..., ::2], gate_up[..., 1::2]
        # gate = gate.clamp(min=None, max=self.limit)
        limit_tensor = torch.tensor(self.limit, device=gate.device, dtype=gate.dtype)
        gate = torch.min(gate, limit_tensor)
        up = up.clamp(min=-self.limit, max=self.limit)
        glu = gate * torch.sigmoid(gate * self.alpha)
        gated_output = (up + 1) * glu
        out = self.down_proj_linear(gated_output)
        return out

class Qwen3Expert(torch.nn.Module):
    def __init__(self, hidden_size, expert_dim, act_fn):
        super().__init__()
        self.expert_dim = expert_dim
        self.gate_up_proj_linear = torch.nn.Linear(hidden_size, 2 * expert_dim, bias=False)
        self.down_proj_linear = torch.nn.Linear(expert_dim, hidden_size, bias=False)
        self.act_fn = act_fn

    def forward(self, hidden_states: torch.Tensor, debug=False) -> torch.Tensor:
        gate_up = self.gate_up_proj_linear(hidden_states)
        # gate, up = gate_up[..., ::2], gate_up[..., 1::2]
        gate, up = gate_up.chunk(2, dim=-1)
        out = self.down_proj_linear(up * self.act_fn(gate))
        return out


class IndexedExperts(torch.nn.Module):
    """Export an expert FFN with indexed projections and ordinary activations."""
    def __init__(self, experts, layer_id, weight_ops, fuse_gate_up=True):
        super().__init__()
        first = experts[0]
        self.gpt_oss = isinstance(first, GptOssExpert)
        self.gate_up = None

        def projection(source, input_mode):
            linears = [getattr(expert, source) for expert in experts]
            linear = linears[0]
            if not all(isinstance(item, torch.nn.Linear) and
                       item.in_features == linear.in_features and item.out_features == linear.out_features
                       for item in linears):
                raise ValueError(f'Inconsistent expert projection {source} in layer {layer_id}')
            name = f'/layers.{layer_id}/experts/{source}'
            # Retain the original names and quantization boundaries, including
            # separate gate/up projections, when creating a weight bank.
            weight_ops[name] = [(f'/expert/{layer_id}_{i}/{source}', item.cpu())
                                for i, item in enumerate(linears)]
            return IndexedLinear(linear.in_features, linear.out_features, input_mode, name)

        if hasattr(first, 'gate_up_proj_linear'):
            self.gate_up = projection('gate_up_proj_linear', 0)
            self.down = projection('down_proj_linear', 1)
        elif hasattr(first, 'gate_proj') and hasattr(first, 'up_proj'):
            self.gate = projection('gate_proj', 0)
            self.up = projection('up_proj', 0)
            self.down = projection('down_proj', 1)
        elif hasattr(first, 'w1') and hasattr(first, 'w3'):
            self.gate = projection('w1', 0)
            self.up = projection('w3', 0)
            self.down = projection('w2', 1)
        else:
            raise ValueError(f'Unsupported expert projections: {type(first).__name__}')
        if self.gpt_oss:
            self.alpha, self.limit = first.alpha, first.limit
        else:
            self.act_fn = getattr(first, 'act_fn', None) or getattr(first, 'activation_fn', None)
            if self.act_fn is None:
                raise ValueError(f'Missing expert activation: {type(first).__name__}')
        self.fusedActivation = -1
        if (fuse_gate_up and not self.gpt_oss and
                (self.act_fn is F.silu or isinstance(self.act_fn, torch.nn.SiLU) or
                 type(self.act_fn).__name__ == 'SiLUActivation')):
            self.fusedActivation = IndexedLinear.SILU
        if self.fusedActivation != -1:
            projection = self.gate_up if self.gate_up is not None else self.gate
            projection.fusedActivation = self.fusedActivation
            if self.gate_up is not None:
                projection.out_features //= 2
            else:
                projection.up_name = self.up.name

    def forward(self, hidden_states, selected_experts):
        if self.fusedActivation != -1:
            projection = self.gate_up if self.gate_up is not None else self.gate
            return self.down(projection(hidden_states, selected_experts), selected_experts)
        if self.gate_up is not None:
            gate_up = self.gate_up(hidden_states, selected_experts)
            if self.gpt_oss:
                gate, up = gate_up[..., ::2], gate_up[..., 1::2]
            else:
                gate, up = gate_up.chunk(2, dim=-1)
        else:
            gate = self.gate(hidden_states, selected_experts)
            up = self.up(hidden_states, selected_experts)
        if self.gpt_oss:
            limit_tensor = torch.tensor(self.limit, device=gate.device, dtype=gate.dtype)
            gate = torch.min(gate, limit_tensor)
            up = up.clamp(min=-self.limit, max=self.limit)
            activated = (up + 1) * (gate * torch.sigmoid(gate * self.alpha))
        else:
            activated = up * self.act_fn(gate)
        return self.down(activated, selected_experts)


class Mlp(torch.nn.Module):
    def __init__(self, mlp, mapper, layer_id, model_type=None):
        super().__init__()
        self.layer_id = layer_id
        ModelMapper.do_map(self, mlp, mapper['mlp'])
        self.is_moe = hasattr(self, 'experts')
        self.export_moe = False
        if isinstance(self.experts, torch.nn.ModuleList):
            self.moe_type = 'qwen3_moe'
        elif not hasattr(self, 'router'):
            self.moe_type = 'qwen3_5_moe'
            if getattr(self, 'norm_topk_prob', None) is None:
                self.norm_topk_prob = True
            # refacte experts to qwen3_experts
            original_experts = self.experts
            hidden_size = getattr(original_experts, 'hidden_dim', None) or getattr(original_experts, 'hidden_size')
            expert_dim = (original_experts.expert_dim if model_type == 'mobilemoe' else
                          getattr(original_experts, 'intermediate_dim', None) or original_experts.intermediate_size)
            act_fn = original_experts.act_fn
            new_experts_list = torch.nn.ModuleList()
            for i in range(self.num_experts):
                with no_init_weights():
                    expert_mlp = Qwen3Expert(hidden_size, expert_dim, act_fn)
                expert_mlp.gate_up_proj_linear.weight.data = original_experts.gate_up_proj.data[i]
                expert_mlp.down_proj_linear.weight.data = original_experts.down_proj.data[i]
                if hasattr(original_experts.gate_up_proj, '_mnn_qat_source_weight_name'):
                    copy_qat_source(original_experts.gate_up_proj, expert_mlp.gate_up_proj_linear, lambda w, i=i: w[i])
                if hasattr(original_experts.down_proj, '_mnn_qat_source_weight_name'):
                    copy_qat_source(original_experts.down_proj, expert_mlp.down_proj_linear, lambda w, i=i: w[i])
                if model_type == 'mobilemoe':
                    expert_mlp.gate_up_proj_linear.weight.data = original_experts.gate_up_proj.data[i].T.contiguous()
                    expert_mlp.down_proj_linear.weight.data = original_experts.down_proj.data[i].T.contiguous()
                    if hasattr(expert_mlp.gate_up_proj_linear, '_mnn_qat_source_weight_name'):
                        copy_qat_source(expert_mlp.gate_up_proj_linear, expert_mlp.gate_up_proj_linear,
                                        lambda w: w.T.contiguous(), preserve_groups=False)
                    if hasattr(expert_mlp.down_proj_linear, '_mnn_qat_source_weight_name'):
                        copy_qat_source(expert_mlp.down_proj_linear, expert_mlp.down_proj_linear,
                                        lambda w: w.T.contiguous(), preserve_groups=False)
                new_experts_list.append(expert_mlp)
            self.experts = new_experts_list

            if not isinstance(self.gate, torch.nn.Linear):
                gate = torch.nn.Linear(hidden_size, self.num_experts, bias=False)
                gate.weight.data = self.gate.weight.data
                if hasattr(self.gate, '_mnn_qat_source_weight_name'):
                    copy_qat_source(self.gate, gate)
                self.gate = gate

        if model_type == 'lfm2_moe' or (hasattr(self, 'expert_bias') and self.expert_bias is not None):
            self.moe_type = 'lfm2_moe'
        if model_type == 'mobilemoe':
            self.moe_type = 'mobilemoe'
            self.norm_topk_prob = mlp.norm_topk_prob
            self.gate.float()

        if hasattr(self, 'router'):
            self.moe_type = 'gpt_oss'
            hidden_dim = self.router.weight.shape[1]
            self.gate = torch.nn.Linear(hidden_dim, self.num_experts, bias=True)
            self.gate.weight.data = self.router.weight.data
            if hasattr(self.router, '_mnn_qat_source_weight_name'):
                copy_qat_source(self.router, self.gate)
            self.gate.bias.data = self.router.bias.data
            # refacte experts to qwen3_experts
            original_experts = self.experts
            expert_dim = (getattr(original_experts, 'expert_dim', None) or
                          original_experts.intermediate_size)
            new_experts_list = torch.nn.ModuleList()
            for i in range(self.num_experts):
                expert_mlp = GptOssExpert(hidden_dim, expert_dim)
                expert_mlp.gate_up_proj_linear.weight.data = original_experts.gate_up_proj.data[i].transpose(0, 1)
                if hasattr(original_experts.gate_up_proj, '_mnn_qat_source_weight_name'):
                    copy_qat_source(original_experts.gate_up_proj, expert_mlp.gate_up_proj_linear,
                                    lambda w, i=i: w[i].transpose(0, 1), preserve_groups=False)
                expert_mlp.gate_up_proj_linear.bias.data = original_experts.gate_up_proj_bias.data[i]
                expert_mlp.down_proj_linear.weight.data = original_experts.down_proj.data[i].transpose(0, 1)
                if hasattr(original_experts.down_proj, '_mnn_qat_source_weight_name'):
                    copy_qat_source(original_experts.down_proj, expert_mlp.down_proj_linear,
                                    lambda w, i=i: w[i].transpose(0, 1), preserve_groups=False)
                expert_mlp.down_proj_linear.bias.data = original_experts.down_proj_bias.data[i]
                new_experts_list.append(expert_mlp)
            self.experts = new_experts_list
            del self.router

    def forward(self, hidden_states: torch.Tensor):
        if not self.is_moe:
            # general Mlp
            return self.down_proj(self.act_fn(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))

        # MoE Mlp
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        if hasattr(self, 'shared_expert'):
            shared_expert_output = self.shared_expert(hidden_states)
            if getattr(self, 'shared_expert_gate', None) is not None:
                shared_expert_output = F.sigmoid(self.shared_expert_gate(hidden_states)) * shared_expert_output
            shared_expert_output = shared_expert_output.reshape(batch_size, sequence_length, hidden_dim)
        else:
            shared_expert_output = None

        if self.moe_type in ['lfm2_moe', 'mobilemoe']:
            router_input = hidden_states.float() if self.moe_type == 'mobilemoe' else hidden_states
            router_logits = self.gate(router_input)
            routing_weights = router_logits.sigmoid()
            if getattr(self, 'expert_bias', None) is not None:
                scores_for_routing = routing_weights + self.expert_bias
                _, selected_experts = torch.topk(scores_for_routing, self.top_k, dim=-1)
                routing_weights = torch.gather(routing_weights, dim=-1, index=selected_experts)
            else:
                routing_weights, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)
            if self.norm_topk_prob:
                eps = 1e-20 if self.moe_type == 'mobilemoe' else 1e-6
                routing_weights = routing_weights / (routing_weights.sum(dim=-1, keepdim=True) + eps)
            routing_weights = (routing_weights * self.routed_scaling_factor).to(hidden_states.dtype)
        elif self.moe_type == 'gpt_oss':
            router_logits = self.gate(hidden_states)
            routing_weights, selected_experts = torch.topk(router_logits, self.top_k, dim=-1)
            routing_weights = F.softmax(routing_weights, dim=-1, dtype=torch.float).to(hidden_states.dtype)
        else:
            router_logits = self.gate(hidden_states)
            routing_weights = F.softmax(router_logits, dim=-1, dtype=torch.float)
            routing_weights, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)
            if self.norm_topk_prob:  # only diff with mixtral sparse moe block!
                routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
            # we cast back to the input dtype
            routing_weights = routing_weights.to(hidden_states.dtype)

        if self.export_moe:
            # FakeLinear may restore a leading batch dimension on router logits.
            # Make the IndexedLinear input contract explicit at this boundary.
            selected_experts = selected_experts.reshape(-1, self.top_k).to(torch.int32)
            routing_weights = routing_weights.reshape(-1, self.top_k)
            expert_output = self.experts(hidden_states, selected_experts)
            expert_output = (expert_output * routing_weights.unsqueeze(-1)).sum(dim=-2)
            expert_output = expert_output.reshape(batch_size, sequence_length, hidden_dim)
            if shared_expert_output is not None:
                expert_output = expert_output + shared_expert_output
            return expert_output

        final_hidden_states = torch.zeros(
            (batch_size * sequence_length, hidden_dim), dtype=hidden_states.dtype, device=hidden_states.device
        )
        if False: # cpp impl
            seqlen, topk = selected_experts.shape
            if seqlen == 1:
                expert_idx = int(selected_experts[0, 0])
                scale = float(routing_weights[0, 0])
                output = self.experts[expert_idx](hidden_states) * scale
                for i in range(1, topk):
                    expert_idx = int(selected_experts[0, i])
                    scale = float(routing_weights[0, i])
                    output += self.experts[expert_idx](hidden_states) * scale
                return output

            hss = torch.split(hidden_states, 1)
            expertWorks = [[] for i in range(self.num_experts)]

            for i in range(seqlen):
                for j in range(topk):
                    expert_idx = int(selected_experts[i, j])
                    scale = float(routing_weights[i, j])
                    expertWorks[expert_idx].append((i, scale))

            for i in range(self.num_experts):
                if len(expertWorks[i]) == 0:
                    continue
                input_hs = []
                for token_id, scale in expertWorks[i]:
                    input_hs.append(hss[token_id])
                output_hs = self.experts[i](torch.concat(input_hs))
                output_hss = torch.split(output_hs, 1)
                for j in range(len(expertWorks[i])):
                    token_id, scale = expertWorks[i][j]
                    scale_hs = output_hss[j] * scale
                    final_hidden_states[token_id] += scale_hs.squeeze(0)
            return final_hidden_states

        # One hot encode the selected experts to create an expert mask
        # this will be used to easily index which expert is going to be sollicitated
        expert_mask = F.one_hot(selected_experts, num_classes=self.num_experts).permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        # Loop over all available experts in the model and perform the computation on each expert
        # for expert_idx in range(self.num_experts):
        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            idx, top_x = torch.where(expert_mask[expert_idx])
            expert_layer = self.experts[expert_idx]

            # Index the correct hidden states and compute the expert hidden state for
            # the current expert. We need to make sure to multiply the output hidden
            # states by `routing_weights` on the corresponding tokens (top-1 and top-2)
            current_state = hidden_states[None, top_x].reshape(-1, hidden_dim)
            current_hidden_states = expert_layer(current_state) * routing_weights[top_x, idx, None]
            # However `index_add_` only support torch tensors for indexing so we'll use
            # the `top_x` tensor here.
            final_hidden_states.index_add_(0, top_x, current_hidden_states.to(hidden_states.dtype))

        final_hidden_states = final_hidden_states.reshape(batch_size, sequence_length, hidden_dim)
        if shared_expert_output is not None:
            final_hidden_states = final_hidden_states + shared_expert_output

        return final_hidden_states

class Decoder(torch.nn.Module):
    def __init__(self, decoder, layer_id, config, rotary=None, mapper=None):
        super().__init__()
        if rotary is None:
            rotary = config.rotary
        if mapper is None:
            mapper = config.model_map
        ModelMapper.do_map(self, decoder, mapper['decoder'])
        if 'mlp' in mapper and hasattr(self.mlp, 'experts'):
            self.mlp = Mlp(self.mlp, mapper, layer_id, config.model_type)

        if hasattr(self, 'mlp'):
            if hasattr(self.mlp, 'gate_up_proj') and config.model_type in ('glm', 'glm4'):
                self.mlp = GatedMlp(self.mlp.gate_up_proj, self.mlp.down_proj, self.mlp.activation_fn, config)
            elif config.model_type == 'granitemoehybrid':
                if getattr(decoder, 'mamba', None) is not None or getattr(decoder, 'block_sparse_moe', None) is not None:
                    raise ValueError(f'Layer {layer_id}: Granite Mamba and MoE layers are not supported')
                self.mlp = GatedMlp(self.mlp.input_linear, self.mlp.output_linear, self.mlp.activation, config)

        # Dense SwiGLU gate/up stays spelled out (gate/up Linears + SILU + MUL);
        # MNNConvert's FuseTransformerC4 folds the pair into one act_silu_mul
        # FusedLinear at convert time (--transformerFuseGateUpProj).

        # gemma4 MoE: router and experts are at decoder layer level (parallel to dense MLP)
        self.has_gemma4_moe = hasattr(self, 'experts') and self.experts is not None
        if self.has_gemma4_moe:
            original_experts = self.experts
            num_experts = original_experts.num_experts
            hidden_size = original_experts.hidden_dim
            expert_dim = original_experts.intermediate_dim
            act_fn = original_experts.act_fn
            # Refactor 3D Parameter experts into ModuleList of Qwen3Expert
            new_experts_list = torch.nn.ModuleList()
            for i in range(num_experts):
                expert_mlp = Qwen3Expert(hidden_size, expert_dim, act_fn)
                expert_mlp.gate_up_proj_linear.weight.data = original_experts.gate_up_proj.data[i]
                expert_mlp.down_proj_linear.weight.data = original_experts.down_proj.data[i]
                if hasattr(original_experts.gate_up_proj, '_mnn_qat_source_weight_name'):
                    copy_qat_source(original_experts.gate_up_proj, expert_mlp.gate_up_proj_linear, lambda w, i=i: w[i])
                if hasattr(original_experts.down_proj, '_mnn_qat_source_weight_name'):
                    copy_qat_source(original_experts.down_proj, expert_mlp.down_proj_linear, lambda w, i=i: w[i])
                new_experts_list.append(expert_mlp)
            self.experts = new_experts_list
            # Extract gate Linear from router (router has norm+scale+proj+per_expert_scale)
            self.moe_gate = torch.nn.Linear(hidden_size, num_experts, bias=False)
            self.moe_gate.weight.data = self.router.proj.weight.data
            if hasattr(self.router.proj, '_mnn_qat_source_weight_name'):
                copy_qat_source(self.router.proj, self.moe_gate)
            self.moe_router_norm = self.router.norm
            self.moe_router_scale = self.router.scale.data
            self.moe_router_scalar_root = self.router.scalar_root_size
            self.moe_per_expert_scale = self.router.per_expert_scale.data
            self.moe_num_experts = num_experts
            self.moe_top_k = config.origin_config.text_config.top_k_experts
            self.export_moe = False
            del self.router

        self.layer_type = 'full_attention'
        if hasattr(self, 'self_attn') and self.self_attn is not None:
            self.self_attn = Attention(self.self_attn, layer_id, config, rotary, mapper)
        residual_multiplier = getattr(self, 'residual_multiplier', 1.0)
        if residual_multiplier != 1.0:
            # Granite scales both branch outputs before the residual add. The MLP takes the multiplier in up_proj
            # because the gate * up product of Granite 4.0 350m reaches 9.6e4, which overflows fp16 inference.
            self.self_attn.o_proj = rewrite_linear(self.self_attn.o_proj, config, scale=residual_multiplier)
            name = 'up_proj' if self.mlp.down_proj.bias is None else 'down_proj'
            setattr(self.mlp, name, rewrite_linear(getattr(self.mlp, name), config, scale=residual_multiplier))
        if hasattr(self, 'linear_attn') and self.linear_attn is not None:
            self.self_attn = create_linear_attention(self.linear_attn, layer_id, config, rotary, mapper)
            self.layer_type = 'linear_attention'

        if config.model_type in ('olmo2', 'exaone4', 'glm4'):
            reject_export_args(config, ('awq', 'smooth', 'omni'),
                               'calibration rescales post_attention_layernorm as the norm in front of the MLP')
        if hasattr(self, 'post_feedforward_layernorm'):
            # Post-norm blocks (OLMo 2, EXAONE 4) have no norm in front of the branches.
            for name in ('input_layernorm', 'pre_feedforward_layernorm'):
                if getattr(self, name, None) is None:
                    setattr(self, name, torch.nn.Identity())

        self.hidden_size = config.hidden_size
        self.hyper_connection = getattr(self, 'attn_hyper_connection', None) is not None
        if self.hyper_connection:
            self.attn_hyper_connection = HyperConnection(self.attn_hyper_connection, config,
                                                       name=f'/layers.{layer_id}/attn_hyper_connection')
            self.mlp_hyper_connection = HyperConnection(self.mlp_hyper_connection, config,
                                                      name=f'/layers.{layer_id}/mlp_hyper_connection')
            self.hc_hidden_size = config.hc_count * config.hidden_size
        if getattr(self, 'ple', None) is not None:
            self.ple = QwenPle(self.ple, config)
        if hasattr(config, 'num_hidden_layers'):
            # minicpm
            self.num_hidden_layers = config.num_hidden_layers
            # chatglm
            self.alpha = (2 * config.num_hidden_layers) ** 0.5 if config.model_type == 'chatglm' else 1.0

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_pos_emb: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:
        if self.hyper_connection:
            return self.forward_hyper_connection(hidden_states, rotary_pos_emb, attention_mask)
        hidden_states = hidden_states.view(1, -1, self.hidden_size)
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        norm_hidden_states = hidden_states

        # Self Attention or Linear Attention
        if self.layer_type == 'full_attention':
            hidden_states = self.self_attn(
                hidden_states=hidden_states,
                rotary_pos_emb=rotary_pos_emb,
                attention_mask=attention_mask,
            )
        elif self.layer_type == 'linear_attention':
            hidden_states = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
            )

        # Fully Connected
        if not hasattr(self, 'post_attention_layernorm'):
            # phi
            feed_forward_hidden_states = self.mlp(norm_hidden_states)
            hidden_states = hidden_states + feed_forward_hidden_states + residual
        elif hasattr(self, 'alpha') and self.alpha != 1.0:
            # chatglm-6b
            hidden_states = norm_hidden_states * self.alpha + hidden_states
            mlp_input = self.post_attention_layernorm(hidden_states)
            mlp_output = self.mlp(mlp_input)
            hidden_states = mlp_input * self.alpha + mlp_output
        elif hasattr(self, 'pre_feedforward_layernorm'):
            # gemma2 / gemma4
            hidden_states = self.post_attention_layernorm(hidden_states)
            hidden_states = residual + hidden_states
            residual = hidden_states
            hidden_states = self.pre_feedforward_layernorm(hidden_states)
            hidden_states = self.mlp(hidden_states)
            if self.has_gemma4_moe:
                # gemma4 MoE: dense MLP + MoE experts in parallel
                mlp_output = self.post_feedforward_layernorm_1(hidden_states)
                # Router uses residual (pre-MLP hidden states)
                router_input = residual.reshape(-1, residual.shape[-1])
                # Routing: norm -> scale -> proj -> softmax -> topk -> normalize -> per_expert_scale
                normed = self.moe_router_norm(router_input)
                normed = normed * self.moe_router_scale * self.moe_router_scalar_root
                router_logits = self.moe_gate(normed)
                routing_weights = F.softmax(router_logits, dim=-1, dtype=torch.float)
                routing_weights, selected_experts = torch.topk(routing_weights, self.moe_top_k, dim=-1)
                routing_weights = routing_weights / (routing_weights.sum(dim=-1, keepdim=True) + 1e-6)
                routing_weights = (routing_weights * self.moe_per_expert_scale[selected_experts]).to(router_input.dtype)
                if self.export_moe:
                    expert_input = self.pre_feedforward_layernorm_2(router_input)
                    selected_experts = selected_experts.reshape(-1, self.moe_top_k).to(torch.int32)
                    routing_weights = routing_weights.reshape(-1, self.moe_top_k)
                    expert_output = self.experts(expert_input, selected_experts)
                    expert_output = (expert_output * routing_weights.unsqueeze(-1)).sum(dim=-2)
                else:
                    # Expert computation
                    expert_input = self.pre_feedforward_layernorm_2(router_input)
                    batch_size, sequence_length = residual.shape[0], residual.shape[1]
                    hidden_dim = residual.shape[-1]
                    expert_output = torch.zeros_like(router_input)
                    expert_mask = F.one_hot(selected_experts, num_classes=self.moe_num_experts).permute(2, 1, 0)
                    expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
                    for expert_idx in expert_hit:
                        expert_idx = expert_idx[0]
                        idx, top_x = torch.where(expert_mask[expert_idx])
                        current_state = expert_input[top_x]
                        current_hidden = self.experts[expert_idx](current_state) * routing_weights[top_x, idx, None]
                        expert_output.index_add_(0, top_x, current_hidden.to(expert_output.dtype))
                expert_output = expert_output.reshape(residual.shape)
                expert_output = self.post_feedforward_layernorm_2(expert_output)
                hidden_states = mlp_output + expert_output
            hidden_states = self.post_feedforward_layernorm(hidden_states)
            hidden_states = residual + hidden_states
        elif hasattr(self, 'scale_depth'):
            # minicpm
            hidden_states = residual + hidden_states * (self.scale_depth / math.sqrt(self.num_hidden_layers))
            residual = hidden_states
            hidden_states = self.post_attention_layernorm(hidden_states)
            hidden_states = self.mlp(hidden_states)
            hidden_states = residual + hidden_states * (self.scale_depth / math.sqrt(self.num_hidden_layers))
        else:
            # general
            hidden_states = residual + hidden_states
            residual = hidden_states
            hidden_states = self.post_attention_layernorm(hidden_states)
            hidden_states = self.mlp(hidden_states)
            hidden_states = residual + hidden_states

        # gemma4 PLE (Per-Layer Embeddings)
        if hasattr(self, 'per_layer_input_gate') and self.per_layer_input_gate is not None:
            per_layer_input = getattr(self, '_per_layer_input', None)
            if per_layer_input is not None:
                residual = hidden_states
                hidden_states = self.per_layer_input_gate(hidden_states)
                hidden_states = self.act_fn(hidden_states)
                hidden_states = hidden_states * per_layer_input
                hidden_states = self.per_layer_projection(hidden_states)
                hidden_states = self.post_per_layer_input_norm(hidden_states)
                hidden_states = residual + hidden_states

        # gemma4 layer_scalar
        if hasattr(self, 'layer_scalar') and self.layer_scalar is not None:
            hidden_states = hidden_states * self.layer_scalar

        return hidden_states

    def forward_hyper_connection(self, hidden_states, rotary_pos_emb, attention_mask):
        hidden_states = hidden_states.view(1, -1, self.hc_hidden_size)
        if getattr(self, 'ple', None) is not None:
            hidden_states, self.ple.conv_state_out = self.ple(hidden_states, self._ple_embeddings, self._ple_conv_state)
        mixed, hyper_input, injection = self.attn_hyper_connection(hidden_states)
        if self.layer_type == 'linear_attention':
            block_output = self.self_attn(hidden_states=mixed, attention_mask=attention_mask)
        else:
            block_output = self.self_attn(hidden_states=mixed, rotary_pos_emb=rotary_pos_emb,
                                          attention_mask=attention_mask)
        hidden_states = self.attn_hyper_connection.combine(hyper_input, block_output, injection)
        mixed, hyper_input, injection = self.mlp_hyper_connection(hidden_states)
        block_output = self.mlp(mixed)
        hidden_states = self.mlp_hyper_connection.combine(hyper_input, block_output, injection)
        return hidden_states

class Lm(torch.nn.Module):
    def __init__(self, lm_, final_logit_softcapping=None, logits_scaling=None):
        super().__init__()
        self.lm = lm_
        self.final_logit_softcapping = final_logit_softcapping
        self.logits_scaling = logits_scaling

    def forward(self, hidden_states):
        m_logits = self.lm(hidden_states)
        if self.logits_scaling is not None and self.logits_scaling != 1.0:
            # granite
            m_logits = m_logits / self.logits_scaling
        if self.final_logit_softcapping is not None:
            m_logits = m_logits / self.final_logit_softcapping
            m_logits = torch.tanh(m_logits)
            m_logits = m_logits * self.final_logit_softcapping
        return m_logits


class Lfm3OfflineBackbone(torch.nn.Module):
    def __init__(self, model, window=0, causal=True):
        super().__init__()
        config = copy.deepcopy(model.config)
        parameters = config.rope_parameters
        mapping = ModelMapper().get_map(config)[1]
        self.rotaries = torch.nn.ModuleDict()
        self.blocks = torch.nn.ModuleList()
        self.layer_types = config.layer_types
        self.windows = []
        for i, layer in enumerate(model.layers):
            layer_type = self.layer_types[i]
            layer_config = copy.copy(config)
            rotary = Rotary(None)
            if not hasattr(layer, 'conv'):
                params = parameters if 'rope_theta' in parameters else parameters[layer_type]
                layer_config.head_dim = layer.self_attn.head_dim
                layer_config.rope_theta = params['rope_theta']
                layer_config.rope_ratio = 1.0
                layer_config.rope_parameters = dict(params)
                if config.model_type == 'lfm3':
                    layer_config.rope_parameters['partial_rotary_factor'] = 1.0
                if layer_type not in self.rotaries:
                    rotary = Rotary(layer_config)
                    if config.model_type == 'lfm3':
                        # LFM3 preserves full-head frequencies and leaves the partial-RoPE tail unrotated.
                        angles = int(layer_config.head_dim * params.get('partial_rotary_factor', 1.0)) // 2
                        rotary.theta[angles:] = 0
                        rotary.build_rope_tables()
                    self.rotaries[layer_type] = rotary
                rotary = self.rotaries[layer_type]
            block = Decoder(layer, i, layer_config, rotary, mapping)
            block.self_attn.kv_cache = False
            if not hasattr(layer, 'conv'):
                block.self_attn.fused_attn.kv_cache = 0
            self.blocks.append(block)
            self.windows.append(window or (config.sliding_window if layer_type == 'sliding_attention' else 0))
        self.norm = model.embedding_norm
        self.causal = causal

    def forward(self, hidden_states):
        positions = torch.arange(hidden_states.shape[1], device=hidden_states.device)
        distance = positions[:, None] - positions[None, :]
        allowed = distance >= 0 if self.causal else torch.ones_like(distance, dtype=torch.bool)
        rotaries = {key: rotary(positions[None]) for key, rotary in self.rotaries.items()}
        for block, layer_type, window in zip(self.blocks, self.layer_types, self.windows):
            layer_allowed = allowed & (distance < window) if window else allowed
            mask = torch.where(layer_allowed, 0.0, torch.finfo(torch.float32).min)[None, None]
            if hasattr(block.self_attn, 'past_key_value'):
                block.self_attn.past_key_value = None
            hidden_states = block(hidden_states, rotaries.get(layer_type), mask)
        return self.norm(hidden_states)
