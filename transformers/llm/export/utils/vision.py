import json
import math
import os
import torch
import torch.nn.functional as F
import numpy as np
from torch import nn
from typing import Tuple, Optional, Dict, Any
from types import SimpleNamespace

from .transformers import VisionRotary, Decoder, Attention
from .spinner import spinner_run
from .torch_utils import onnx_export, EncoderExport, embedding_scale
from .qat import copy_qat_source

class Vision(torch.nn.Module):
    processor_family = "clip"
    patch_layout = None
    output_axes = None
    output_squeeze = None
    window_index = False

    def __init__(self, visual, base):
        super().__init__()
        self.quant_bit = 8
        self.quant_block = 128
        self.transformer_fuse = True
        self.group_conv_native = False
        self.model_type = base.config.model_type
        self.visual = visual.eval()
        # Store embed_ as a non-module attribute to prevent .float() from casting it
        object.__setattr__(self, 'embed_', base.embed)
        self.tokenizer = base.tokenizer
        self.config = base.config.origin_config
        self.hidden_size = base.config.hidden_size
        self.embedding_scale = embedding_scale(base)
        self.llm_config = { "is_visual": True }
        self.rope_ratio = 1.0
        self.init_config()
        self.load()

    def get_config(self):
        processor = {
            'version': 2,
            'family': self.processor_family,
            'input_layout': 'pixels' if self.patch_layout else 'native',
            'output_layout': 'tbc',
        }
        if self.patch_layout in ('merged', 'row'):
            processor.update(patch_size=self.patch_size, spatial_merge_size=self.merge_size,
                             temporal_patch_size=self.temporal_patch_size)
        if self.window_index:
            processor['window_size'] = self.merger_window_size
        if self.patch_layout == 'hwc':
            processor.update(patch_size=self.patch_size, pooling_size=self.pooling_kernel_size,
                             max_tokens=self.default_output_length)
        self.llm_config['vision_processor'] = processor
        return self.llm_config

    def export_inputs(self, pixels, *extra_inputs):
        kind = self.patch_layout
        if kind == 'merged':
            frames, channels, height, width = pixels.shape
            p, m, temporal = self.patch_size, self.merge_size, self.temporal_patch_size
            gh, gw = height // p, width // p
            pixels = pixels.reshape(frames // temporal, temporal, channels, gh // m, m, p, gw // m, m, p)
            pixels = pixels.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(-1, channels * temporal * p * p)
        elif kind == 'row':
            batch, channels, height, width = pixels.shape
            p, m = self.patch_size, self.merge_size
            gh, gw = height // p, width // p
            pixels = pixels.reshape(batch, channels, gh // m, m, p, gw // m, m, p)
            pixels = pixels.permute(0, 2, 3, 5, 6, 1, 4, 7).reshape(-1, channels * p * p)
        elif kind == 'hwc':
            batch, channels, height, width = pixels.shape
            p = self.patch_size
            gh, gw = height // p, width // p
            pixels = pixels.reshape(batch, channels, gh, p, gw, p).permute(0, 2, 4, 3, 5, 1)
            pixels = pixels.reshape(batch, gh * gw, p * p * channels)
            limit = self.default_output_length * self.pooling_kernel_size ** 2
            pixels = F.pad(pixels, (0, 0, 0, limit - gh * gw))
        return (pixels, *extra_inputs)

    def export_onnx(self, model, inputs, onnx_model, input_names, output_names, dynamic_axes=None):
        values = list(inputs) if isinstance(inputs, tuple) else [inputs]
        input_names = list(input_names)
        dynamic_axes = {k: dict(v) for k, v in (dynamic_axes or {}).items() if k in input_names + output_names}
        kind = self.patch_layout
        if kind in ('merged', 'row', 'hwc'):
            p = self.patch_size
            if kind == 'hwc':
                count = self.default_output_length * self.pooling_kernel_size ** 2
                pool = self.pooling_kernel_size
                gh = next(h for h in range(int(math.sqrt(count)), 0, -1)
                          if h % pool == 0 and count % h == 0 and (count // h) % pool == 0)
                gw, frames = count // gh, 1
            elif kind == 'row':
                frames, gh, gw = map(int, values[1][0])
            else:
                gh = gw = math.isqrt(values[0].shape[0])
                assert gh * gw == values[0].shape[0]
                frames = self.temporal_patch_size
            values[0] = torch.randn(frames, 3, gh * p, gw * p)
            dynamic_axes.pop(input_names[0], None)
            input_names[0] = 'pixel_values'
            dynamic_axes['pixel_values'] = {0: 'frames', 2: 'height', 3: 'width'}
        wrapper = EncoderExport(model, self.embedding_scale, self.output_axes, self.output_squeeze, self.export_inputs)
        dynamic_axes[output_names[0]] = {0: 'tokens', 1: 'batch'}
        return onnx_export(wrapper, tuple(values), onnx_model, input_names, output_names, dynamic_axes)

    @staticmethod
    def get_vision(model_type):
        if model_type in ('lfm3_vl', 'lfm3_omni'):
            return Lfm3Vision
        visual_models = {
            'deepseek-vl': DeepSeekVL,
            'internvl_chat': InternVLVision,
            'qwen': QwenVision,
            'qwen2_vl': Qwen2Vision,
            'qwen2_5_vl':Qwen2_5Vision,
            'qwen2_5_omni': Qwen2_5OmniVision,
            'qwen3_vl': Qwen3Vision,
            'qwen3_vl_moe': Qwen3Vision,
            'qwen3_5': Qwen3_5Vision,
            'qwen3_5_moe': Qwen3_5Vision,
            'qwen4_exp': Qwen4ExpVision,
            'qwen4_moe': Qwen4ExpVision,
            'gemma3': Gemma3Vision,
            'gemma4': Gemma4Vision,
            'idefics3': Idefics3Vision,
            'smolvlm': Idefics3Vision,
            'llava_qwen2': MobileCLIPVision,
            'minicpmv': MiniCPMVision,
            'minicpmv4_7': MiniCPMV4_7Vision,
            'minicpm_ocr': MiniCPMOcrVision,
            'glm_ocr': GlmOcrVision,
            'lfm2_vl': Lfm2VlVision,
            'hunyuan_vl': HunyuanVLVision,
        }
        if model_type in visual_models:
            return visual_models[model_type]
        return None

    def init_config(self):
        from transformers.image_utils import (OPENAI_CLIP_MEAN, OPENAI_CLIP_STD)
        self.norm_mean = OPENAI_CLIP_MEAN
        self.norm_std = OPENAI_CLIP_STD
        self.llm_config['is_visual'] = True
        image_mean = np.array(OPENAI_CLIP_MEAN) * 255.0
        image_norm = 1 / (np.array(OPENAI_CLIP_STD) * 255.0)
        self.llm_config['image_mean'] = image_mean.tolist()
        self.llm_config['image_norm'] = image_norm.tolist()

    def export(self, onnx_path):
        raise NotImplementedError

    def load(self):
        raise NotImplementedError

    def str_to_ids(self, prompt):
        input_ids = self.tokenizer(prompt, return_tensors="pt")['input_ids']
        return input_ids

    def forward(self, images):
        raise NotImplementedError

    def embed(self, input_ids, images = None, videos = None):
        return self.embed_(input_ids)

    def deepstacks(self):
        return None

class DeepSeekVL(Vision):
    processor_family = "deepseek_vl"
    def __init__(self, visual, base):
        super().__init__(visual, base)
        self.quant_bit = 8
        self.aligner = base.model.aligner
        self.vision_model = visual

    def load(self):
        self.image_size = 1024
        self.llm_config['is_visual'] = True
        self.llm_config['image_size'] = self.image_size
        # self.llm_config['vision_start'] = self.tokenizer.img_start_id
        # self.llm_config['vision_end'] = self.tokenizer.img_end_id
        # self.llm_config['image_pad'] = self.tokenizer.img_pad_id
    def init_config(self):
        self.llm_config['is_visual'] = True
        IMAGENET_MEAN = [0.0, 0.0, 0.0]
        IMAGENET_STD = [1.0, 1.0, 1.0]
        for i in range(3):
            IMAGENET_MEAN[i] = IMAGENET_MEAN[i] * 255.0
            IMAGENET_STD[i] = 1.0 / IMAGENET_STD[i] / 255.0
        self.llm_config['image_mean'] = IMAGENET_MEAN
        self.llm_config['image_norm'] = IMAGENET_STD
        self.llm_config['image_size_unit'] = 14
    def export(self, onnx_path):
        input_images = torch.randn((1, 3, self.image_size, self.image_size), dtype=torch.float32)
        onnx_model = f'{onnx_path}/visual.onnx'
        self.export_onnx(self, (input_images),
                    onnx_model,
                    input_names=['input_images'],
                    output_names=['image_embeds'],
                    dynamic_axes={
                        "input_images": { 0: "size", 2: "height", 3: "width"},
                    })
        return onnx_model
    def forward(self, images):
        vit_embeds = self.aligner(self.vision_model(images))
        # For mnn's embedding, the order is (seq, batch, hidden)
        vit_embeds = vit_embeds.permute(1, 0, 2)
        return vit_embeds


class InternVLVision(Vision):
    processor_family = "internvl"
    def __init__(self, visual, base):
        super().__init__(visual, base)
        self.quant_bit = 8
        self.vision_model = visual
        self.mlp1 = visual.mlp1
        self.select_layer = visual.select_layer

    def load(self):
        self.image_size = self.config.force_image_size
        self.downsample_ratio = self.config.downsample_ratio
        self.llm_config['is_visual'] = True
        self.llm_config['image_size'] = self.image_size
        # self.llm_config['vision_start'] = self.tokenizer.img_start_id
        # self.llm_config['vision_end'] = self.tokenizer.img_end_id
        # self.llm_config['image_pad'] = self.tokenizer.img_pad_id

    def pixel_shuffle(self, x, scale_factor=0.5):
        n, w, h, c = x.shape[0], x.shape[1], x.shape[2], x.shape[3]
        # N, W, H, C --> N, W, H * scale, C // scale
        x = x.view(n, w, (h * scale_factor).int(), (c / scale_factor).int())
        # N, W, H * scale, C // scale --> N, H * scale, W, C // scale
        x = x.permute(0, 2, 1, 3).contiguous()
        # N, H * scale, W, C // scale --> N, H * scale, W * scale, C // (scale ** 2)
        x = x.view(n, (h * scale_factor).int(), (w * scale_factor).int(),
                   (c / (scale_factor * scale_factor)).int())
        x = x.permute(0, 2, 1, 3).contiguous()
        return x

    def extract_feature(self, pixel_values):
        if self.select_layer == -1:
            vit_embeds = self.vision_model(
                pixel_values=pixel_values,
                output_hidden_states=False,
                return_dict=True).last_hidden_state
        else:
            vit_embeds = self.vision_model(
                pixel_values=pixel_values,
                output_hidden_states=True,
                return_dict=True).hidden_states[self.select_layer]
        vit_embeds = vit_embeds[:, 1:, :]

        h = w = (vit_embeds.shape[1] ** 0.5).int()
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], h, w, -1)
        vit_embeds = self.pixel_shuffle(vit_embeds, scale_factor=self.downsample_ratio)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], -1, vit_embeds.shape[-1])
        vit_embeds = self.mlp1(vit_embeds)

        # For mnn's embedding, the order is (seq, batch, hidden)
        vit_embeds = vit_embeds.permute(1, 0, 2)
        return vit_embeds

    def init_config(self):
        self.llm_config['is_visual'] = True
        IMAGENET_MEAN = [0.485, 0.456, 0.406]
        IMAGENET_STD = [0.229, 0.224, 0.225]
        for i in range(3):
            IMAGENET_MEAN[i] = IMAGENET_MEAN[i] * 255.0
            IMAGENET_STD[i] = 1.0 / IMAGENET_STD[i] / 255.0
        self.llm_config['image_mean'] = IMAGENET_MEAN
        self.llm_config['image_norm'] = IMAGENET_STD
        self.llm_config['image_size_unit'] = 14

    def export(self, onnx_path):
        input_images = torch.randn((1, 3, self.image_size, self.image_size), dtype=torch.float32)
        onnx_model = f'{onnx_path}/visual.onnx'
        self.export_onnx(self, (input_images),
                    onnx_model,
                    input_names=['input_images'],
                    output_names=['image_embeds'],
                    dynamic_axes={
                        "input_images": { 0: "size", 2: "height", 3: "width"},
                    })
        return onnx_model

    def forward(self, images):
        return self.extract_feature(images)

class QwenVision(Vision):
    processor_family = "qwen"
    def __init__(self, visual, base):
        super().__init__(visual, base)
        self.quant_bit = 16

    def load(self):
        self.image_start_id = self.config.visual['image_start_id']
        self.image_size = self.config.visual['image_size']
        self.llm_config['is_visual'] = True
        self.llm_config['image_size'] = self.image_size
        self.llm_config['vision_start'] = self.tokenizer.img_start_id
        self.llm_config['vision_end'] = self.tokenizer.img_end_id
        self.llm_config['image_pad'] = self.tokenizer.img_pad_id

    @spinner_run(f'export visual to ')
    def export(self, onnx_path):
        input_images = torch.randn((1, 3, self.image_size, self.image_size))
        onnx_model = f'{onnx_path}/visual.onnx'
        self.export_onnx(self, (input_images),
                    onnx_model,
                    input_names=['input_images'],
                    output_names=['image_embeds'],
                    dynamic_axes={
                        "input_images": { 0: "size" },
                    })
        return onnx_model

    def forward(self, images):
        return self.visual(images).transpose(1, 0)

    def embed(self, input_ids, images = None, videos = None):
        if not torch.any(input_ids == self.image_start_id):
            return self.embed_(input_ids)
        bos_pos = torch.where(input_ids == self.image_start_id)
        eos_pos = torch.where(input_ids == self.image_start_id + 1)
        img_pos = torch.stack((bos_pos[0], bos_pos[1], eos_pos[1]), dim=1)
        images = []
        for i, a, b in img_pos:
            image = input_ids[i][a + 1 : b - 1].tolist()
            image = image[ : image.index(self.image_start_id + 2)]
            images.append(bytes(image).decode('utf-8'))
        images = self.visual.encode(images).transpose(1, 0)
        hidden_states = self.embed_(input_ids)
        for idx, (i, a, b) in enumerate(img_pos):
            hidden_states[a + 1 : b, i] = images[:, idx]
        return hidden_states

class Qwen2Vision(Vision):
    processor_family = "qwen2_vl"
    patch_layout = "merged"
    def __init__(self, visual, base):
        self.temporal_patch_size = 2
        self.patch_size = 14
        self.merge_size = 2
        self.image_height = 420
        self.image_width = 420
        self.min_pixels = 3136
        self.max_pixels = 12845056
        self.image_embeds = []
        self.video_embeds = []
        self.image_grid_thw = []
        self.vision_segments = []
        self.video_fps = 2.0
        self.video_max_frames = 768
        self.video_max_pixels = 768 * 28 * 28
        self.video_max_vision_tokens = 4096
        super().__init__(visual, base)
        self.quant_bit = 4

    def refresh_image_resize_config(self):
        self.llm_config['image_size_unit'] = self.patch_size * self.merge_size
        self.llm_config['image_min_pixels'] = self.min_pixels
        self.llm_config['image_max_pixels'] = self.max_pixels

    def load(self):
        self.vision_start_id = self.config.vision_start_token_id
        self.vision_end_id = self.config.vision_end_token_id
        self.image_pad_id = self.config.image_token_id
        self.video_pad_id = getattr(self.config, 'video_token_id', None)
        self.llm_config['image_size'] = self.image_height
        self.refresh_image_resize_config()
        # Published so inference reads the merger geometry instead of assuming the graph's own.
        self.llm_config['vision_merge_size'] = self.merge_size
        self.llm_config['vision_start'] = self.vision_start_id
        self.llm_config['vision_end'] = self.vision_end_id
        self.llm_config['image_pad'] = self.image_pad_id
        if self.video_pad_id is not None:
            self.llm_config['video_pad'] = self.video_pad_id
            self.llm_config['video_fps'] = self.video_fps
            self.llm_config['video_max_frames'] = self.video_max_frames
            self.llm_config['video_max_pixels'] = self.video_max_pixels
            self.llm_config['video_max_vision_tokens'] = self.video_max_vision_tokens
            # Qwen2.5-VL scales the temporal mRoPE index by seconds; Qwen2-VL has no such field.
            tokens_per_second = getattr(self.visual.config, 'tokens_per_second', None)
            if tokens_per_second is not None:
                self.llm_config['video_position_id_per_second'] = tokens_per_second
        self.vision_start_token = '<|vision_start|>'
        self.vision_end_token = '<|vision_end|>'
        self.image_pad_token = '<|image_pad|>'
        self.video_pad_token = '<|video_pad|>'
        # load model
        config = self.visual.config
        if hasattr(config, "embed_dim"):
            self.hidden_size = config.embed_dim
        else:
            self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_heads
        self.num_key_value_heads = config.num_heads
        self.head_dim = self.hidden_size // self.num_attention_heads
        self.rope_theta = 10000.0
        self.rotary_dim = self.head_dim // 2
        self.rotary = VisionRotary(self)
        self.model_map = {
            'decoder': {
                'self_attn': 'attn',
                'mlp': 'mlp',
                'input_layernorm': 'norm1',
                'post_attention_layernorm': 'norm2'
            },
            'attention': {
                'qkv_proj': 'qkv',
                'o_proj': 'proj'
            }
        }
        self.patch_embed = self.visual.patch_embed
        self.blocks = []
        for block in self.visual.blocks.children():
            layer_id = len(self.blocks)
            self.blocks.append(Decoder(block, layer_id, self))
        self.merger = self.visual.merger

    def reset_multimodal_state(self):
        self.image_embeds = []
        self.video_embeds = []
        self.image_grid_thw = []
        self.vision_segments = []
        if hasattr(self, 'deepstack_feature_list'):
            self.deepstack_feature_list = []
        if hasattr(self, 'deepstack_embeds'):
            self.deepstack_embeds = None

    def str_to_ids(self, prompt):
        self.reset_multimodal_state()
        if ('<img>' in prompt and '</img>' in prompt) or ('<video>' in prompt and '</video>' in prompt):
            import re
            import requests
            from PIL import Image
            pattern = r'(<(img|video)>.*?</\2>)'
            parts = re.split(pattern, prompt)
            txt_prompt = ''
            for part in parts:
                if not part or part in ('img', 'video'):
                    continue
                if re.match(pattern, part):
                    mode = re.search(pattern, part).group(2)
                    if mode == 'video':
                        if self.video_pad_id is None:
                            raise RuntimeError("Qwen video prompts require video_token_id in model config.")
                        video_content = re.search(r'<video>(.*?)</video>', part).group(1)
                        video_segments = self.video_process(video_content)
                        for timestamp, video_pad_len in video_segments:
                            video_pad_str = self.video_pad_token * video_pad_len
                            txt_prompt += f'<{timestamp:.1f} seconds>{self.vision_start_token}{video_pad_str}{self.vision_end_token}'
                        continue
                    img_content = re.search(r'<img>(.*?)</img>', part).group(1)
                    # find <hw></hw> in image_content
                    match = re.search(r'<hw>(.*?)</hw>', img_content)
                    if match:
                        img_content = img_content[:match.start()] + img_content[match.end():]
                        hw = match.group(1).split(',')
                        self.image_height, self.image_width = int(hw[0]), int(hw[1])
                    if img_content.startswith('http://') or img_content.startswith('https://'):
                        image_obj = Image.open(requests.get(img_content, stream=True).raw)
                    else:
                        image_obj = Image.open(img_content)
                    self._image_size_override = match is not None
                    try:
                        img_pad_len = self.img_process(image_obj)
                    finally:
                        self._image_size_override = False
                    self.vision_segments.append({'type': 'image', 'grid': self.image_grid_thw[-1]})
                    img_pad_str = self.image_pad_token * img_pad_len
                    img_str = f'{self.vision_start_token}{img_pad_str}{self.vision_end_token}'
                    txt_prompt += img_str
                else:
                    txt_prompt += part
        else:
            txt_prompt = prompt
        input_ids = self.tokenizer(txt_prompt, return_tensors="pt")['input_ids']
        return input_ids

    def get_position_ids(self, input_ids, seq_len, token_len):
        if token_len:
            position_ids = torch.tensor([[seq_len - 1]] * 3, dtype=torch.int)
            return position_ids
        input_ids = input_ids.flatten()
        pad_ids = {self.image_pad_id}
        if getattr(self, 'video_pad_id', None) is not None:
            pad_ids.add(self.video_pad_id)
        txt_len, vision_idx, cur_idx = 0, 0, 0
        position_ids_list = []
        for i, token in enumerate(input_ids):
            token = int(token)
            if token not in pad_ids:
                txt_len += 1
            if token == self.vision_start_id:
                text_index = torch.arange(cur_idx, cur_idx + txt_len, dtype=torch.int)
                cur_idx += txt_len
                txt_len = 0
                position_ids_list.append(torch.stack([text_index, text_index, text_index]))
            elif token == self.vision_end_id:
                if hasattr(self, 'vision_segments') and vision_idx < len(self.vision_segments):
                    t, h, w = self.vision_segments[vision_idx]['grid']
                else:
                    t, h, w = self.image_grid_thw[vision_idx]
                h = h // self.merge_size
                w = w // self.merge_size
                t_index = torch.arange(t).view(-1, 1).expand(-1, h * w).flatten()
                h_index = torch.arange(h).view(1, -1, 1).expand(t, -1, w).flatten()
                w_index = torch.arange(w).view(1, 1, -1).expand(t, h, -1).flatten()
                position_ids_list.append(torch.stack([t_index, h_index, w_index]) + cur_idx)
                cur_idx += max(t, h, w)
                vision_idx += 1
        if txt_len > 0:
            text_index = torch.arange(cur_idx, cur_idx + txt_len, dtype=torch.int)
            position_ids_list.append(torch.stack([text_index, text_index, text_index]))
        position_ids = torch.cat(position_ids_list, dim=1)
        return position_ids

    def video_process(self, video):
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("Qwen video processing requires cv2 for local video sampling.") from exc
        from PIL import Image

        cap = cv2.VideoCapture(video)
        if not cap.isOpened():
            raise RuntimeError(f"can't open video: {video}")
        native_fps = cap.get(cv2.CAP_PROP_FPS)
        if native_fps <= 0:
            native_fps = 24.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        sample_indices = self.video_sample_indices(total_frames, native_fps)
        old_height, old_width = self.image_height, self.image_width
        old_min_pixels = self.min_pixels
        source_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        source_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if source_width > 0 and source_height > 0:
            self.image_width, self.image_height = self.video_resize_size(
                source_width, source_height, len(sample_indices)
            )
            self.min_pixels = min(self.min_pixels, self.image_width * self.image_height)
        has_video_size = source_width > 0 and source_height > 0
        frames, timestamps = [], []
        frame_idx = 0
        sample_idx = 0
        try:
            while sample_idx < len(sample_indices):
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_idx == sample_indices[sample_idx]:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    if not has_video_size:
                        source_height, source_width = frame.shape[:2]
                        self.image_width, self.image_height = self.video_resize_size(
                            source_width, source_height, len(sample_indices)
                        )
                        self.min_pixels = min(self.min_pixels, self.image_width * self.image_height)
                        has_video_size = True
                    while sample_idx < len(sample_indices) and frame_idx == sample_indices[sample_idx]:
                        frames.append(self.image_to_tensor(Image.fromarray(frame)))
                        timestamps.append(frame_idx / native_fps)
                        sample_idx += 1
                frame_idx += 1
            cap.release()
            if not frames:
                raise RuntimeError(f"no frames sampled from video: {video}")

            video_embed = self.videos_forward(frames)
            self.video_embeds.append(video_embed)
            grid_t = len(frames) // self.temporal_patch_size
            grid_h = frames[0].shape[2] // self.patch_size
            grid_w = frames[0].shape[3] // self.patch_size
            frame_seqlen = video_embed.shape[0] // grid_t
            segments = []
            for t in range(grid_t):
                start = t * self.temporal_patch_size
                timestamp = sum(timestamps[start:start + self.temporal_patch_size]) / self.temporal_patch_size
                segments.append((timestamp, frame_seqlen))
                self.vision_segments.append({'type': 'video', 'grid': [1, grid_h, grid_w]})
            return segments
        finally:
            cap.release()
            self.image_height, self.image_width = old_height, old_width
            self.min_pixels = old_min_pixels

    def video_aligned_frame_count(self, frame_count, max_frames=None):
        if frame_count <= 0:
            return 0
        factor = max(int(getattr(self, 'temporal_patch_size', 2)), 1)
        max_frames = getattr(self, 'video_max_frames', 768) if max_frames is None else max_frames
        if factor == 1:
            return min(frame_count, max_frames) if max_frames > 0 else frame_count
        if max_frames > 0 and max_frames < factor:
            return 0
        count = min(frame_count, max_frames) if max_frames > 0 else frame_count
        if count < factor:
            return factor
        return count // factor * factor

    def video_effective_max_pixels(self, frame_count):
        max_pixels = getattr(self, 'video_max_pixels', 768 * 28 * 28)
        frame_count = int(frame_count)
        grid_t = frame_count // max(int(getattr(self, 'temporal_patch_size', 2)), 1)
        if grid_t <= 0:
            return max_pixels
        max_tokens = max(int(getattr(self, 'video_max_vision_tokens', 4096)), 1)
        token_pixels = max(max_tokens // grid_t, 1) * self.patch_size * self.patch_size
        return min(max_pixels, token_pixels) if max_pixels > 0 else token_pixels

    def video_resize_size(self, width, height, frame_count=None):
        factor = self.patch_size * self.merge_size
        max_pixels = getattr(self, 'video_max_pixels', 768 * 28 * 28)
        if frame_count is not None:
            max_pixels = self.video_effective_max_pixels(frame_count)
        width = max(int(width), factor)
        height = max(int(height), factor)
        w_bar = max(round(width / factor) * factor, factor)
        h_bar = max(round(height / factor) * factor, factor)
        if max_pixels > 0 and h_bar * w_bar > max_pixels:
            beta = math.sqrt((height * width) / max_pixels)
            h_bar = max(math.floor(height / beta / factor) * factor, factor)
            w_bar = max(math.floor(width / beta / factor) * factor, factor)
            while h_bar * w_bar > max_pixels and (h_bar > factor or w_bar > factor):
                if w_bar >= h_bar and w_bar > factor:
                    w_bar -= factor
                elif h_bar > factor:
                    h_bar -= factor
                else:
                    break
        return w_bar, h_bar

    def video_sample_indices(self, total_frames, native_fps):
        if total_frames <= 0:
            return []
        if total_frames == 1:
            return [0] * self.video_aligned_frame_count(1)
        if native_fps <= 0:
            native_fps = 24.0
        target_fps = getattr(self, 'video_fps', 2.0)
        min_frames = getattr(self, 'video_min_frames', 4)
        max_frames = getattr(self, 'video_max_frames', 768)
        num_frames = int(total_frames / native_fps * target_fps)
        num_frames = self.video_aligned_frame_count(max(num_frames, min_frames), max_frames)
        if num_frames <= 0:
            return []
        return torch.linspace(0, total_frames - 1, num_frames).round().to(torch.int64).tolist()

    def vision_position_ids(self, grid_thw):
        pos_ids = []
        for t, h, w in grid_thw:
            llm_h, llm_w = h // self.merge_size, w // self.merge_size
            # compute pos_ids
            hpos_ids = torch.arange(h).unsqueeze(1).expand(-1, w)
            hpos_ids = hpos_ids.reshape(llm_h, self.merge_size, llm_w, self.merge_size)
            hpos_ids = hpos_ids.permute(0, 2, 1, 3)
            hpos_ids = hpos_ids.flatten().repeat(t)

            wpos_ids = torch.arange(w).unsqueeze(0).expand(h, -1)
            wpos_ids = wpos_ids.reshape(llm_h, self.merge_size, llm_w, self.merge_size)
            wpos_ids = wpos_ids.permute(0, 2, 1, 3)
            wpos_ids = wpos_ids.flatten().repeat(t)
            pos_ids.append(torch.stack([hpos_ids, wpos_ids]))
        position_ids = torch.cat(pos_ids, dim=0)
        return position_ids

    def vision_attention_mask(self, grid_thw, cu_window_seqlens = None, max_seq_len = None):
        seq_len = int((grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]).sum().item())
        if max_seq_len is not None and seq_len > max(int(max_seq_len), 1):
            raise RuntimeError(f"video visual tokens {seq_len} exceed video_max_vision_tokens {max_seq_len}")
        if cu_window_seqlens is None:
            cu_seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).cumsum(dim=0)
            cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)
        else:
            cu_seqlens = cu_window_seqlens
        attention_mask = torch.full([1, seq_len, seq_len], torch.finfo(torch.float32).min)
        for i in range(1, len(cu_seqlens)):
            attention_mask[..., cu_seqlens[i - 1] : cu_seqlens[i], cu_seqlens[i - 1] : cu_seqlens[i]] = 0
        return attention_mask

    def vision_reshape(self, images):
        images = [images] * self.temporal_patch_size
        patches = torch.concat(images, axis=0)
        _, channel, height, width = patches.shape
        grid_t = patches.shape[0] // self.temporal_patch_size
        grid_h, grid_w = height // self.patch_size, width // self.patch_size
        patches = patches.reshape(
            grid_t,
            self.temporal_patch_size,
            channel,
            grid_h // self.merge_size,
            self.merge_size,
            self.patch_size,
            grid_w // self.merge_size,
            self.merge_size,
            self.patch_size,
        )
        patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
        flatten_patches = patches.reshape(
            grid_t * grid_h * grid_w, channel * self.temporal_patch_size * self.patch_size * self.patch_size
        )
        grid_thw = torch.tensor([[grid_t, grid_h, grid_w]])
        self.image_grid_thw.append([grid_t, grid_h, grid_w])
        return flatten_patches, grid_thw

    def images_forward(self, images):
        flatten_patches, grid_thw = self.vision_reshape(images)
        position_ids = self.vision_position_ids(grid_thw)
        attention_mask = self.vision_attention_mask(grid_thw)
        return self.forward(flatten_patches, position_ids, attention_mask)

    def video_reshape(self, frames):
        patches = torch.concat(frames, axis=0)
        _, channel, height, width = patches.shape
        grid_t = patches.shape[0] // self.temporal_patch_size
        grid_h, grid_w = height // self.patch_size, width // self.patch_size
        patches = patches.reshape(
            grid_t,
            self.temporal_patch_size,
            channel,
            grid_h // self.merge_size,
            self.merge_size,
            self.patch_size,
            grid_w // self.merge_size,
            self.merge_size,
            self.patch_size,
        )
        patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
        flatten_patches = patches.reshape(
            grid_t * grid_h * grid_w, channel * self.temporal_patch_size * self.patch_size * self.patch_size
        )
        return flatten_patches, torch.tensor([[grid_t, grid_h, grid_w]])

    def videos_forward(self, frames):
        flatten_patches, grid_thw = self.video_reshape(frames)
        position_ids = self.vision_position_ids(grid_thw)
        attention_mask = self.vision_attention_mask(grid_thw, max_seq_len=self.video_max_vision_tokens)
        output = self.forward(flatten_patches, position_ids, attention_mask)
        return output[0] if isinstance(output, tuple) else output

    def forward(self, flatten_patches, position_ids, attention_mask):
        rotary_pos_emb = self.rotary(position_ids)
        hidden_states = self.patch_embed(flatten_patches)
        if rotary_pos_emb.dtype != hidden_states.dtype:
            rotary_pos_emb = rotary_pos_emb.to(hidden_states.dtype)
        for blk in self.blocks:
            hidden_states = blk(hidden_states, rotary_pos_emb=rotary_pos_emb, attention_mask=attention_mask)
        image_embeds = self.merger(hidden_states)
        image_embeds = image_embeds.unsqueeze(1)
        return image_embeds

    def smart_resize(self, height: int, width: int, factor: int = 28, min_pixels: int = 56 * 56, max_pixels: int = 14 * 14 * 4 * 1280):
        if height < factor or width < factor:
            raise ValueError(f"height:{height} or width:{width} must be larger than factor:{factor}")
        elif max(height, width) / min(height, width) > 200:
            raise ValueError(
                f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}"
            )
        h_bar = round(height / factor) * factor
        w_bar = round(width / factor) * factor
        if h_bar * w_bar > max_pixels:
            beta = math.sqrt((height * width) / max_pixels)
            h_bar = max(factor, math.floor(height / beta / factor) * factor)
            w_bar = max(factor, math.floor(width / beta / factor) * factor)
        elif h_bar * w_bar < min_pixels:
            beta = math.sqrt(min_pixels / (height * width))
            h_bar = math.ceil(height * beta / factor) * factor
            w_bar = math.ceil(width * beta / factor) * factor
        return h_bar, w_bar

    def image_to_tensor(self, image):
        from transformers.image_transforms import (
            convert_to_rgb,
            resize,
            rescale,
            normalize
        )
        from transformers.image_utils import (
            PILImageResampling,
            infer_channel_dimension_format,
            to_numpy_array
        )
        image = convert_to_rgb(image)
        image = to_numpy_array(image)
        resized_height, resized_width = self.smart_resize(self.image_height, self.image_width, self.patch_size * self.merge_size, self.min_pixels, self.max_pixels)
        format = infer_channel_dimension_format(image)
        resample = PILImageResampling.BICUBIC
        image = resize(image, size=(resized_height, resized_width), resample=resample, input_data_format=format)
        image = rescale(image, scale=1 / 255.0, input_data_format=format)
        image = normalize(image=image, mean=self.norm_mean, std=self.norm_std, input_data_format=format)
        image = np.expand_dims(image, [0])
        image = image.transpose(0, 3, 1, 2)
        return torch.from_numpy(image)

    def img_process(self, image):
        image = self.image_to_tensor(image)
        image_embed = self.images_forward(image)
        self.image_embeds.append(image_embed)
        return image_embed.shape[0]

    def embed(self, input_ids, images = None, videos = None):
        input_embeds = self.embed_(input_ids)
        if self.image_embeds is not None and len(self.image_embeds) > 0:
            image_mask = (input_ids == self.image_pad_id).squeeze()
            input_embeds[image_mask] = torch.concat(self.image_embeds, dim=0).to(input_embeds.dtype)
        if self.video_embeds is not None and len(self.video_embeds) > 0:
            video_mask = (input_ids == self.video_pad_id).squeeze()
            input_embeds[video_mask] = torch.concat(self.video_embeds, dim=0).to(input_embeds.dtype)
        return input_embeds

    @spinner_run(f'export visual to ')
    def export(self, onnx_path):
        patch = torch.randn([900, 1176])
        posision_ids = torch.zeros([2, 900], dtype=torch.int32)
        attention_mask = torch.zeros([1, 900, 900], dtype=torch.float)
        onnx_model = f'{onnx_path}/visual.onnx'
        self.export_onnx(self, (patch, posision_ids, attention_mask),
                    onnx_model,
                    input_names=['patches', 'position_ids', 'attention_mask'],
                    output_names=['image_embeds'],
                    dynamic_axes={
                        "patches": { 0: "size" },
                        "position_ids": { 1: "size" },
                        "attention_mask": { 1: "size", 2: "size" }
                    })
        return onnx_model

class GlmOcrVision(Qwen2Vision):
    processor_family = "glm_ocr"
    def __init__(self, visual, base):
        super().__init__(visual, base)

    def load(self):
        self.vision_start_id = self.config.image_start_token_id
        self.vision_end_id = self.config.image_end_token_id
        self.image_pad_id = self.config.image_token_id
        self.llm_config['image_size'] = self.image_height
        self.llm_config['vision_start'] = self.vision_start_id
        self.llm_config['vision_end'] = self.vision_end_id
        self.llm_config['image_pad'] = self.image_pad_id
        self.vision_start_token = '<|begin_of_image|>'
        self.vision_end_token = '<|end_of_image|>'
        self.image_pad_token = '<|image|>'
        # load model
        config = self.visual.config
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_heads
        self.num_key_value_heads = config.num_heads
        self.head_dim = self.hidden_size // self.num_attention_heads
        self.rope_theta = 10000.0
        self.rotary_dim = self.head_dim // 2
        self.rotary = VisionRotary(self)
        self.model_map = {
            'decoder': {
                'self_attn': 'attn',
                'mlp': 'mlp',
                'input_layernorm': 'norm1',
                'post_attention_layernorm': 'norm2'
            },
            'attention': {
                'qkv_proj': 'qkv',
                'o_proj': 'proj',
                'q_norm': 'q_norm',
                'k_norm': 'k_norm'
            }
        }
        self.patch_embed = self.visual.patch_embed
        self.post_layernorm = self.visual.post_layernorm
        self.downsample = self.visual.downsample
        self.blocks = []
        for block in self.visual.blocks.children():
            layer_id = len(self.blocks)
            self.blocks.append(Decoder(block, layer_id, self))
        self.merger = self.visual.merger

    def forward(self, flatten_patches, position_ids, attention_mask):
        rotary_pos_emb = self.rotary(position_ids)
        hidden_states = self.patch_embed(flatten_patches)
        if rotary_pos_emb.dtype != hidden_states.dtype:
            rotary_pos_emb = rotary_pos_emb.to(hidden_states.dtype)
        for blk in self.blocks:
            hidden_states = blk(hidden_states, rotary_pos_emb=rotary_pos_emb, attention_mask=attention_mask)
        hidden_states = self.post_layernorm(hidden_states)
        # downsample: reshape to [N, C, merge_size, merge_size] then Conv2D
        hidden_states = hidden_states.view(-1, self.merge_size, self.merge_size, hidden_states.shape[-1])
        hidden_states = hidden_states.permute(0, 3, 1, 2)
        hidden_states = self.downsample(hidden_states).view(-1, self.visual.config.out_hidden_size)
        image_embeds = self.merger(hidden_states)
        image_embeds = image_embeds.unsqueeze(1)
        return image_embeds

class Gemma3Vision(Vision):
    processor_family = "gemma3"
    def __init__(self, visual, base):
        # read from gemma3_map
        self.image_size = base.image_size
        # embedding functions
        super().__init__(visual, base)
        self.quant_bit = 8
        self.vision_tower = base.vision_tower
        self.multi_modal_projector = base.multi_modal_projector.float()

    def init_config(self):
        self.image_mean_from_preprcessor_config = [0.5, 0.5, 0.5]
        self.image_std_from_preprcessor_config = [0.5, 0.5, 0.5]
        for i in range(3):
            self.image_mean_from_preprcessor_config[i] = self.image_mean_from_preprcessor_config[i] * 255.0
            self.image_std_from_preprcessor_config[i] = 1.0 / self.image_std_from_preprcessor_config[i] / 255.0
        self.llm_config['is_visual'] = True
        self.llm_config['image_mean'] = self.image_mean_from_preprcessor_config
        self.llm_config['image_norm'] = self.image_std_from_preprcessor_config
        self.llm_config['vision_start'] = self.config.boi_token_index
        self.llm_config['vision_end'] = self.config.eoi_token_index
        self.llm_config['image_pad'] = self.config.image_token_index

    def load(self):
        self.llm_config['image_size'] = self.image_size

    def forward(self, pixel_values):
        vision_outputs = self.vision_tower(pixel_values=pixel_values).last_hidden_state
        image_features = self.multi_modal_projector(vision_outputs)
        image_features_transpose = image_features.permute(1, 0, 2)
        return image_features_transpose

    def export(self, onnx_path):
        input_images = torch.randn((1, 3, self.image_size, self.image_size))
        onnx_model = f'{onnx_path}/visual.onnx'
        self.export_onnx(self, (input_images),
                    onnx_model,
                    input_names=['input_images'],
                    output_names=['image_embeds'],
                    dynamic_axes={
                        "input_images": { 0: "size", 2: "height", 3: "width"},
                    })
        return onnx_model

    def embed(self, input_ids):
        txt_embeds = self.embed_(input_ids)
        return txt_embeds

class Gemma4Vision(Vision):
    processor_family = "gemma4"
    patch_layout = "hwc"
    output_axes = (1, 0, 2)
    def __init__(self, visual, base):
        self.patch_size = base.config.origin_config.vision_config.patch_size
        self.pooling_kernel_size = base.config.origin_config.vision_config.pooling_kernel_size
        self.default_output_length = base.config.origin_config.vision_config.default_output_length
        super().__init__(visual, base)
        self.quant_bit = 8
        self.image_tensors = []
        self._vision_pad_positions = None
        # visual is model.vision_tower (Gemma4VisionModel)
        self.vision_tower = visual
        # embed_vision is Gemma4MultimodalEmbedder (RMSNorm + Linear)
        self.embed_vision = base.embed_vision.float()

    def init_config(self):
        # gemma4 uses rescale to [0,1], then model does 2*(x-0.5)
        # MNN C++ does: pixel = (pixel - mean) * norm
        # To get [0,1]: mean=0, norm=1/255
        self.llm_config['is_visual'] = True
        self.llm_config['image_mean'] = [0.0, 0.0, 0.0]
        self.llm_config['image_norm'] = [1.0/255.0, 1.0/255.0, 1.0/255.0]
        self.llm_config['vision_start'] = self.config.boi_token_id
        self.llm_config['vision_end'] = self.config.eoi_token_id
        self.llm_config['image_pad'] = self.config.image_token_id

    def load(self):
        self.llm_config['image_size'] = self.patch_size * int((self.default_output_length * self.pooling_kernel_size ** 2) ** 0.5)

    def forward(self, pixel_values, image_position_ids):
        # pixel_values: [batch, max_patches, patch_pixels]
        # image_position_ids: [batch, max_patches, 2]
        vt = self.vision_tower

        # Manually run vision pipeline to avoid mask creation issues in ONNX trace
        # 1. Patch embedding
        padding_positions = (image_position_ids == -1).all(dim=-1)
        inputs_embeds = vt.patch_embedder(pixel_values, image_position_ids, padding_positions)

        # 2. Encoder: compute position embeddings and run layers
        encoder = vt.encoder
        attention_mask = (~padding_positions).unsqueeze(1).unsqueeze(2).float()
        attention_mask = (1.0 - attention_mask) * torch.finfo(attention_mask.dtype).min

        hidden_states = inputs_embeds
        position_embeddings = encoder.rotary_emb(hidden_states, image_position_ids)
        for layer in encoder.layers:
            hidden_states = layer(
                hidden_states,
                attention_mask=attention_mask,
                position_embeddings=position_embeddings,
                position_ids=image_position_ids,
            )

        # 3. Pooler: always output fixed max_soft_tokens (keep padding for ONNX compatibility)
        pooling_kernel_size = vt.config.pooling_kernel_size
        output_length = pixel_values.shape[1] // (pooling_kernel_size * pooling_kernel_size)
        hidden_states, pooler_mask = vt.pooler(
            hidden_states=hidden_states,
            pixel_position_ids=image_position_ids,
            padding_positions=padding_positions,
            output_length=output_length,
        )
        if vt.config.standardize and hasattr(vt, 'std_bias'):
            hidden_states = (hidden_states - vt.std_bias) * vt.std_scale

        # 4. Apply multimodal embedder (norm + projection to text hidden_size)
        # Output fixed size [batch, max_soft_tokens, text_hidden_size]
        image_features = self.embed_vision(hidden_states)
        return image_features

    def export(self, onnx_path):
        # Default: 280 soft tokens * 9 (pooling 3x3) = 2520 max patches
        max_patches = self.default_output_length * self.pooling_kernel_size ** 2
        patch_pixels = 3 * self.patch_size * self.patch_size  # 768
        input_patches = torch.randn((1, max_patches, patch_pixels))
        position_ids = torch.zeros((1, max_patches, 2), dtype=torch.long)
        onnx_model = f'{onnx_path}/visual.onnx'
        self.export_onnx(self, (input_patches, position_ids),
                    onnx_model,
                    input_names=['input_patches', 'image_position_ids'],
                    output_names=['image_embeds'],
                    dynamic_axes={
                        "input_patches": {0: "batch", 1: "num_patches"},
                        "image_position_ids": {0: "batch", 1: "num_patches"},
                    })
        return onnx_model

    def str_to_ids(self, prompt):
        import re
        from PIL import Image
        from io import BytesIO

        self.image_tensors = []
        self.image_positions = []

        # Parse <img>...</img> tags
        pattern = r'(<img>.*?</img>)'
        parts = re.split(pattern, prompt)
        txt_prompt = ''
        for part in parts:
            if re.match(pattern, part):
                img_content = re.search(r'<img>(.*?)((?:<hw>.*?</hw>)?)</img>', part)
                img_path = img_content.group(1) if img_content else ''
                # Load and process image
                if img_path.startswith('http'):
                    from urllib.request import urlopen
                    img = Image.open(BytesIO(urlopen(img_path).read())).convert('RGB')
                else:
                    img = Image.open(img_path).convert('RGB')
                img_tensor, n_soft_tokens = self._preprocess_image(img)
                self.image_tensors.append(img_tensor)
                boi = self.tokenizer.decode([self.config.boi_token_id])
                eoi = self.tokenizer.decode([self.config.eoi_token_id])
                pad = self.tokenizer.decode([self.config.image_token_id])
                txt_prompt += boi + pad * n_soft_tokens + eoi
            else:
                txt_prompt += part

        input_ids = self.tokenizer(txt_prompt, return_tensors="pt", add_special_tokens=False)['input_ids']
        return input_ids

    def _preprocess_image(self, img):
        """Preprocess PIL image to patches + position_ids."""
        import numpy as np
        ps = self.patch_size
        pk = self.pooling_kernel_size
        align = ps * pk
        max_patches = self.default_output_length * pk * pk

        # Resize preserving aspect ratio, aligned to ps*pk
        w, h = img.size
        ratio = min(1.0, (max_patches * ps * ps / (w * h)) ** 0.5)
        new_w = max(align, round(w * ratio / align) * align)
        new_h = max(align, round(h * ratio / align) * align)
        while (new_w // ps) * (new_h // ps) > max_patches:
            if new_h >= new_w: new_h -= align
            else: new_w -= align

        from PIL import Image as PILImage
        img = img.resize((new_w, new_h), PILImage.BILINEAR)
        pixels = np.array(img).astype(np.float32) / 255.0  # [0,1]
        grid_h, grid_w = new_h // ps, new_w // ps
        num_patches = grid_h * grid_w

        # Patchify
        patches = pixels.reshape(grid_h, ps, grid_w, ps, 3)
        patches = patches.transpose(0, 2, 1, 3, 4).reshape(num_patches, -1)

        # Position IDs
        pos_ids = np.full((max_patches, 2), -1, dtype=np.int64)
        for h_idx in range(grid_h):
            for w_idx in range(grid_w):
                pos_ids[h_idx * grid_w + w_idx] = [w_idx, h_idx]

        # Pad patches
        pad = np.zeros((max_patches - num_patches, ps*ps*3), dtype=np.float32)
        patches = np.concatenate([patches, pad], axis=0)

        actual_soft_tokens = num_patches // (self.pooling_kernel_size ** 2)
        return (torch.from_numpy(patches).unsqueeze(0),
                torch.from_numpy(pos_ids).unsqueeze(0)), actual_soft_tokens

    def embed(self, input_ids):
        if not self.image_tensors:
            return self.embed_(input_ids)

        # Get text embeddings
        txt_embeds = self.embed_(input_ids)

        # Store vision info for model.forward() to handle scale_emb correctly
        pad_id = self.config.image_token_id
        vis_idx = 0
        for img_data in self.image_tensors:
            patches, pos_ids = img_data
            with torch.no_grad():
                vis_embeds = self.forward(patches.float(), pos_ids)  # [1, 280, 1536]

            # Find pad token positions and replace
            pad_mask = (input_ids[0] == pad_id)
            pad_indices = pad_mask.nonzero(as_tuple=True)[0]

            # Pre-divide by scale_emb: model.forward() will multiply ALL positions by scale_emb,
            # so dividing here ensures vision embeds restore to original after the multiply.
            embed_scale = self.hidden_size ** 0.5
            n = len(pad_indices)
            if n > 0 and vis_embeds.shape[1] >= n:
                for j in range(n):
                    idx = pad_indices[j].item()
                    txt_embeds[idx, 0, :] = vis_embeds[0, j, :] / embed_scale

        self.image_tensors = []
        return txt_embeds

class Qwen2_5Vision(Qwen2Vision):
    processor_family = "qwen2_5_vl"
    window_index = True
    def __init__(self, visual, base):
        super().__init__(visual, base)
        self.merge_unit = self.merge_size * self.merge_size
        self.fullatt_block_indexes = visual.fullatt_block_indexes

    @property
    def merger_window_size(self):
        # Derived, not stored: load() runs from Vision.__init__, before this subclass can assign.
        return self.visual.window_size // self.merge_size // self.patch_size

    def load(self):
        super().load()
        self.llm_config['vision_merger_window_size'] = self.merger_window_size

    def get_window_index(self, grid_thw):
        window_index: list = []
        cu_window_seqlens: list = [0]
        window_index_id = 0
        vit_merger_window_size = self.merger_window_size

        for grid_t, grid_h, grid_w in grid_thw:
            llm_grid_h, llm_grid_w = (
                grid_h // self.merge_size,
                grid_w // self.merge_size,
            )
            index = torch.arange(grid_t * llm_grid_h * llm_grid_w).reshape(grid_t, llm_grid_h, llm_grid_w)
            pad_h = vit_merger_window_size - llm_grid_h % vit_merger_window_size
            pad_w = vit_merger_window_size - llm_grid_w % vit_merger_window_size
            num_windows_h = (llm_grid_h + pad_h) // vit_merger_window_size
            num_windows_w = (llm_grid_w + pad_w) // vit_merger_window_size
            index_padded = F.pad(index, (0, pad_w, 0, pad_h), "constant", -100)
            index_padded = index_padded.reshape(
                grid_t,
                num_windows_h,
                vit_merger_window_size,
                num_windows_w,
                vit_merger_window_size,
            )
            index_padded = index_padded.permute(0, 1, 3, 2, 4).reshape(
                grid_t,
                num_windows_h * num_windows_w,
                vit_merger_window_size,
                vit_merger_window_size,
            )
            seqlens = (index_padded != -100).sum([2, 3]).reshape(-1)
            index_padded = index_padded.reshape(-1)
            index_new = index_padded[index_padded != -100]
            window_index.append(index_new + window_index_id)
            cu_seqlens_tmp = seqlens.cumsum(0) * self.merge_unit + cu_window_seqlens[-1]
            cu_window_seqlens.extend(cu_seqlens_tmp.tolist())
            window_index_id += (grid_t * llm_grid_h * llm_grid_w).item()
        window_index = torch.cat(window_index, dim=0)
        return window_index, cu_window_seqlens

    def images_forward(self, images):
        flatten_patches, grid_thw = self.vision_reshape(images)
        position_ids = self.vision_position_ids(grid_thw)
        window_index, cu_window_seqlens = self.get_window_index(grid_thw)
        normal_attention_mask = self.vision_attention_mask(grid_thw)
        fullatt_attention_mask = self.vision_attention_mask(grid_thw, cu_window_seqlens)
        attention_mask = torch.stack([normal_attention_mask, fullatt_attention_mask], dim=0)
        return self.forward(flatten_patches, position_ids, attention_mask, window_index)

    def forward(self, flatten_patches, position_ids, attention_mask, window_index):
        hidden_states = self.patch_embed(flatten_patches)
        seq_len, _ = hidden_states.size()
        position_ids = position_ids.reshape(2, seq_len // self.merge_unit, self.merge_unit)
        position_ids = position_ids[:, window_index, :]
        position_ids = position_ids.reshape(2, seq_len)
        rotary_pos_emb = self.rotary(position_ids)
        if rotary_pos_emb.dtype != hidden_states.dtype:
            rotary_pos_emb = rotary_pos_emb.to(hidden_states.dtype)
        hidden_states = hidden_states.reshape(seq_len // self.merge_unit, self.merge_unit, -1)
        hidden_states = hidden_states[window_index, :, :]
        hidden_states = hidden_states.reshape(seq_len, -1)
        for layer_num, blk in enumerate(self.blocks):
            if layer_num in self.fullatt_block_indexes:
                attention_mask_now = attention_mask[0]
            else:
                attention_mask_now = attention_mask[1]
            hidden_states = blk(hidden_states, rotary_pos_emb=rotary_pos_emb, attention_mask=attention_mask_now)
        image_embeds = self.merger(hidden_states)
        reverse_indices = torch.argsort(window_index)
        image_embeds = image_embeds[reverse_indices, :]
        image_embeds = image_embeds.unsqueeze(1)
        return image_embeds

    @spinner_run(f'export visual to ')
    def export(self, onnx_path):
        patch = torch.randn([400, 1176])
        posision_ids = torch.zeros([2, 400], dtype=torch.int32)
        attention_mask = torch.zeros([2, 1, 400, 400], dtype=torch.float)
        window_index = torch.arange(100, dtype=torch.int32)
        onnx_model = f'{onnx_path}/visual.onnx'
        self.export_onnx(self, (patch, posision_ids, attention_mask, window_index),
                    onnx_model,
                    input_names=['patches', 'position_ids', 'attention_mask', 'window_index'],
                    output_names=['image_embeds'],
                    dynamic_axes={
                        "patches": { 0: "size" },
                        "position_ids": { 1: "size" },
                        "attention_mask": { 2: "size", 3: "size" },
                        "window_index": { 0: "size" }
                    })
        return onnx_model

class Qwen2_5OmniVision(Qwen2_5Vision):
    processor_family = "qwen2_5_omni"
    def __init__(self, visual, base):
        self.temporal_patch_size = 2
        self.patch_size = 14
        self.merge_size = 2
        self.image_height = 420
        self.image_width = 420
        self.image_embeds = None
        super().__init__(visual, base)
        self.quant_bit = 8

    def load(self):
        self.config = self.config.thinker_config
        self.vision_start_id = self.config.vision_start_token_id
        self.vision_end_id = self.config.vision_end_token_id
        self.image_pad_id = self.config.image_token_index
        self.llm_config['image_size'] = self.image_height
        self.llm_config['vision_start'] = self.vision_start_id
        self.llm_config['vision_end'] = self.vision_end_id
        self.llm_config['image_pad'] = self.image_pad_id
        # This load() does not chain to Qwen2_5Vision.load(), so publish the merger geometry here.
        self.llm_config['vision_merge_size'] = self.merge_size
        self.llm_config['vision_merger_window_size'] = self.merger_window_size
        self.video_pad_id = self.config.video_token_index
        self.llm_config['video_pad'] = self.video_pad_id
        self.llm_config['video_fps'] = self.video_fps
        self.llm_config['video_max_frames'] = self.video_max_frames
        self.llm_config['video_max_pixels'] = self.video_max_pixels
        self.llm_config['video_max_vision_tokens'] = self.video_max_vision_tokens
        self.llm_config['video_position_id_per_second'] = self.config.position_id_per_seconds
        self.vision_start_token = '<|vision_bos|>'
        self.vision_end_token = '<|vision_eos|>'
        self.image_pad_token = '<|IMAGE|>'
        self.video_pad_token = '<|VIDEO|>'
        # load model
        config = self.visual.config
        if hasattr(config, "embed_dim"):
            self.hidden_size = config.embed_dim
        else:
            self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_heads
        self.num_key_value_heads = config.num_heads
        self.head_dim = self.hidden_size // self.num_attention_heads
        self.rope_theta = 10000.0
        self.rotary_dim = self.head_dim // 2
        self.rotary = VisionRotary(self)
        self.model_map = {
            'decoder': {
                'self_attn': 'attn',
                'mlp': 'mlp',
                'input_layernorm': 'norm1',
                'post_attention_layernorm': 'norm2'
            },
            'attention': {
                'q_proj': 'q',
                'k_proj': 'k',
                'v_proj': 'v',
                'o_proj': 'proj'
            }
        }
        self.patch_embed = self.visual.patch_embed
        self.blocks = []
        for block in self.visual.blocks.children():
            layer_id = len(self.blocks)
            self.blocks.append(Decoder(block, layer_id, self))
        self.merger = self.visual.merger

class Qwen3Vision(Qwen2Vision):
    processor_family = "qwen3_vl"
    def __init__(self, visual, base):
        super().__init__(visual, base)
        self.patch_size = 16
        self.image_height = 480
        self.image_width = 480

        self.image_height = 256
        self.image_width = 256

        self.min_pixels = 65536
        self.max_pixels = 16777216
        self.refresh_image_resize_config()
        self.merge_unit = self.merge_size * self.merge_size
        self.deepstack_visual_indexes = visual.deepstack_visual_indexes
        self.num_grid_per_side = visual.num_grid_per_side
        self.pos_embed = visual.pos_embed
        self.deepstack_merger_list = visual.deepstack_merger_list

        # --- 修改点 1: 将 Patch_Embed 从 Conv3d 转换为 Linear ---
        if hasattr(visual.patch_embed, 'proj'):
            old_conv = visual.patch_embed.proj  # 重点：访问 .proj
        else:
            old_conv = visual.patch_embed       # 备选方案，防止某些版本结构不同
        
        out_channels, in_channels, kD, kH, kW = old_conv.weight.shape
        in_features = in_channels * kD * kH * kW # 1536
        
        # 创建新的线性层
        self.patch_embed = nn.Linear(in_features, out_channels)
        
        # 复制并转换权重 (C,D,H,W 展开顺序与 view(-1) 一致)
        with torch.no_grad():
            self.patch_embed.weight.copy_(old_conv.weight.view(out_channels, -1))
            if hasattr(old_conv, '_mnn_qat_source_weight_name'):
                copy_qat_source(old_conv, self.patch_embed, lambda w: w.flatten(1))
            if old_conv.bias is not None:
                self.patch_embed.bias.copy_(old_conv.bias)

        # deepstack
        self.deepstack_feature_list = []
        self.deepstack_embeds = None
        self.norm_mean = self.norm_std = [0.5, 0.5, 0.5]
        image_mean = np.array(self.norm_mean) * 255.0
        image_norm = 1 / (np.array(self.norm_std) * 255.0)
        self.llm_config['image_mean'] = image_mean.tolist()
        self.llm_config['image_norm'] = image_norm.tolist()
        self.llm_config['num_grid_per_side'] = self.num_grid_per_side
        self.llm_config['has_deepstack'] = True

    def get_idx_weight(self, grid_thw):
        grid_ts, grid_hs, grid_ws = grid_thw[:, 0], grid_thw[:, 1], grid_thw[:, 2]
        idx_list = [[] for _ in range(4)]
        weight_list = [[] for _ in range(4)]

        for t, h, w in zip(grid_ts, grid_hs, grid_ws):
            h_idxs = torch.linspace(0, self.num_grid_per_side - 1, h)
            w_idxs = torch.linspace(0, self.num_grid_per_side - 1, w)
            h_idxs_floor = h_idxs.int()
            w_idxs_floor = w_idxs.int()
            h_idxs_ceil = (h_idxs.int() + 1).clip(max=self.num_grid_per_side - 1)
            w_idxs_ceil = (w_idxs.int() + 1).clip(max=self.num_grid_per_side - 1)

            dh = h_idxs - h_idxs_floor
            dw = w_idxs - w_idxs_floor

            base_h = h_idxs_floor * self.num_grid_per_side
            base_h_ceil = h_idxs_ceil * self.num_grid_per_side

            indices = [
                (base_h[None].T + w_idxs_floor[None]).flatten(),
                (base_h[None].T + w_idxs_ceil[None]).flatten(),
                (base_h_ceil[None].T + w_idxs_floor[None]).flatten(),
                (base_h_ceil[None].T + w_idxs_ceil[None]).flatten(),
            ]

            weights = [
                ((1 - dh)[None].T * (1 - dw)[None]).flatten(),
                ((1 - dh)[None].T * dw[None]).flatten(),
                (dh[None].T * (1 - dw)[None]).flatten(),
                (dh[None].T * dw[None]).flatten(),
            ]

            for i in range(4):
                idx_list[i].extend(indices[i].tolist())
                weight_list[i].extend(weights[i].tolist())

        idx_tensor = torch.tensor(idx_list, dtype=torch.long, device=self.pos_embed.weight.device)
        weight_tensor = torch.tensor(weight_list, dtype=self.pos_embed.weight.dtype, device=self.pos_embed.weight.device)
        merge_size = self.merge_size
        idx_tensor = idx_tensor.repeat(1, t)
        idx_tensor = idx_tensor.view(4, t, h // merge_size, merge_size, w // merge_size, merge_size).permute(0, 1, 2, 4, 3, 5).reshape(4, -1)
        weight_tensor = weight_tensor.repeat(1, t)
        weight_tensor = weight_tensor.view(4, t, h // merge_size, merge_size, w // merge_size, merge_size).permute(0, 1, 2, 4, 3, 5).reshape(4, -1)
        return idx_tensor, weight_tensor

    def embed(self, input_ids, images = None, videos = None):
        input_embeds = self.embed_(input_ids)
        if self.image_embeds is not None and len(self.image_embeds) > 0:
            image_mask = (input_ids == self.image_pad_id).squeeze()
            input_embeds[image_mask] = torch.concat(self.image_embeds, dim=0).to(input_embeds.dtype)
            # deepsatck_embeds
            self.deepstack_embeds = torch.zeros_like(input_embeds).transpose(0, 1).repeat(3, 1, 1)
            self.deepstack_embeds[:, image_mask, :] = torch.concat(self.deepstack_feature_list, dim=1).to(
                self.deepstack_embeds.dtype
            )
        return input_embeds

    def deepstacks(self):
        deepstack_embeds = self.deepstack_embeds
        self.deepstack_feature_list = []
        self.deepstack_embeds = None
        return deepstack_embeds

    def images_forward(self, images):
        flatten_patches, grid_thw = self.vision_reshape(images)
        idx_tensor, weight_tensor = self.get_idx_weight(grid_thw)
        position_ids = self.vision_position_ids(grid_thw)
        attention_mask = self.vision_attention_mask(grid_thw)
        image_embeds, deepstack_feature = self.forward(flatten_patches, position_ids, attention_mask, idx_tensor, weight_tensor)
        self.deepstack_feature_list.append(deepstack_feature)
        return image_embeds

    def forward(self, flatten_patches, position_ids, attention_mask, idx_tensor, weight_tensor):
        rotary_pos_emb = self.rotary(position_ids)
        # --- 修改点 2: 使用线性层处理输入 ---
        # 无论输入是 5D [B,3,2,16,16] 还是 2D [B,1536]，view 都能将其安全转为 2D
        x = flatten_patches.view(flatten_patches.size(0), -1)
        hidden_states = self.patch_embed(x) # 输出: [B, 1024]
        # ------------------------------------
        pos_embeds = self.pos_embed(idx_tensor) * weight_tensor.unsqueeze(2)
        pos_embeds = torch.sum(pos_embeds, 0, False)
        hidden_states = hidden_states + pos_embeds
        if rotary_pos_emb.dtype != hidden_states.dtype:
            rotary_pos_emb = rotary_pos_emb.to(hidden_states.dtype)
        deepstack_feature_lists = []
        for layer_num, blk in enumerate(self.blocks):
            hidden_states = blk(hidden_states, rotary_pos_emb=rotary_pos_emb, attention_mask=attention_mask)
            if layer_num in self.deepstack_visual_indexes:
                deepstack_feature = self.deepstack_merger_list[self.deepstack_visual_indexes.index(layer_num)](
                    hidden_states
                )
                deepstack_feature_lists.append(deepstack_feature)
        image_embeds = self.merger(hidden_states)
        image_embeds = image_embeds.unsqueeze(1)
        deepstack_feature = torch.stack(deepstack_feature_lists)
        return image_embeds, deepstack_feature

    @spinner_run(f'export visual to ')
    def export(self, onnx_path):
        patch = torch.randn([256, 1536])
        posision_ids = torch.zeros([2, 256], dtype=torch.int32)
        attention_mask = torch.zeros([1, 256, 256], dtype=torch.float)
        idx_tensor = torch.zeros([4, 256], dtype=torch.int32)
        weight_tensor = torch.randn([4, 256])
        onnx_model = f'{onnx_path}/visual.onnx'
        self.export_onnx(self, (patch, posision_ids, attention_mask, idx_tensor, weight_tensor),
                    onnx_model,
                    input_names=['patches', 'position_ids', 'attention_mask', 'idx_tensor', 'weight_tensor'],
                    output_names=['image_embeds', 'deepstack_feature'],
                    dynamic_axes={
                        "patches": { 0: "size" },
                        "position_ids": { 1: "size" },
                        "attention_mask": { 1: "size", 2: "size" },
                        "idx_tensor": { 1: "size" },
                        "weight_tensor": { 1: "size" }
                    })
        return onnx_model

class Qwen3_5Vision(Qwen2Vision):
    processor_family = "qwen3_5"
    def __init__(self, visual, base):
        super().__init__(visual, base)
        self.patch_size = 16
        self.image_height = 480
        self.image_width = 480

        self.image_height = 256
        self.image_width = 256

        self.min_pixels = 65536
        self.max_pixels = 16777216
        self.refresh_image_resize_config()
        self.merge_unit = self.merge_size * self.merge_size
        self.num_grid_per_side = visual.num_grid_per_side
        self.pos_embed = visual.pos_embed
        self.norm_mean = self.norm_std = [0.5, 0.5, 0.5]
        image_mean = np.array(self.norm_mean) * 255.0
        image_norm = 1 / (np.array(self.norm_std) * 255.0)
        self.llm_config['image_mean'] = image_mean.tolist()
        self.llm_config['image_norm'] = image_norm.tolist()
        self.llm_config['num_grid_per_side'] = self.num_grid_per_side
        if len(getattr(visual, 'deepstack_visual_indexes', [])) > 0:
            self.llm_config['has_deepstack'] = True
        # --- 修改点 1: 将 Patch_Embed 从 Conv3d 转换为 Linear ---
        if hasattr(visual.patch_embed, 'proj'):
            old_conv = visual.patch_embed.proj  # 重点：访问 .proj
        else:
            old_conv = visual.patch_embed       # 备选方案，防止某些版本结构不同
        
        out_channels, in_channels, kD, kH, kW = old_conv.weight.shape
        in_features = in_channels * kD * kH * kW 
        
        # 创建新的线性层
        self.patch_embed = nn.Linear(in_features, out_channels)
        
        # 复制并转换权重 (C,D,H,W 展开顺序与 view(-1) 一致)
        with torch.no_grad():
            self.patch_embed.weight.copy_(old_conv.weight.view(out_channels, -1))
            if hasattr(old_conv, '_mnn_qat_source_weight_name'):
                copy_qat_source(old_conv, self.patch_embed, lambda w: w.flatten(1))
            if old_conv.bias is not None:
                self.patch_embed.bias.copy_(old_conv.bias)

    def get_idx_weight(self, grid_thw):
        grid_ts, grid_hs, grid_ws = grid_thw[:, 0], grid_thw[:, 1], grid_thw[:, 2]
        idx_list = [[] for _ in range(4)]
        weight_list = [[] for _ in range(4)]

        for t, h, w in zip(grid_ts, grid_hs, grid_ws):
            h_idxs = torch.linspace(0, self.num_grid_per_side - 1, h)
            w_idxs = torch.linspace(0, self.num_grid_per_side - 1, w)
            h_idxs_floor = h_idxs.int()
            w_idxs_floor = w_idxs.int()
            h_idxs_ceil = (h_idxs.int() + 1).clip(max=self.num_grid_per_side - 1)
            w_idxs_ceil = (w_idxs.int() + 1).clip(max=self.num_grid_per_side - 1)

            dh = h_idxs - h_idxs_floor
            dw = w_idxs - w_idxs_floor

            base_h = h_idxs_floor * self.num_grid_per_side
            base_h_ceil = h_idxs_ceil * self.num_grid_per_side

            indices = [
                (base_h[None].T + w_idxs_floor[None]).flatten(),
                (base_h[None].T + w_idxs_ceil[None]).flatten(),
                (base_h_ceil[None].T + w_idxs_floor[None]).flatten(),
                (base_h_ceil[None].T + w_idxs_ceil[None]).flatten(),
            ]

            weights = [
                ((1 - dh)[None].T * (1 - dw)[None]).flatten(),
                ((1 - dh)[None].T * dw[None]).flatten(),
                (dh[None].T * (1 - dw)[None]).flatten(),
                (dh[None].T * dw[None]).flatten(),
            ]

            for i in range(4):
                idx_list[i].extend(indices[i].tolist())
                weight_list[i].extend(weights[i].tolist())

        idx_tensor = torch.tensor(idx_list, dtype=torch.long, device=self.pos_embed.weight.device)
        weight_tensor = torch.tensor(weight_list, dtype=self.pos_embed.weight.dtype, device=self.pos_embed.weight.device)
        merge_size = self.merge_size
        idx_tensor = idx_tensor.repeat(1, t)
        idx_tensor = idx_tensor.view(4, t, h // merge_size, merge_size, w // merge_size, merge_size).permute(0, 1, 2, 4, 3, 5).reshape(4, -1)
        weight_tensor = weight_tensor.repeat(1, t)
        weight_tensor = weight_tensor.view(4, t, h // merge_size, merge_size, w // merge_size, merge_size).permute(0, 1, 2, 4, 3, 5).reshape(4, -1)
        return idx_tensor, weight_tensor

    def embed(self, input_ids, images = None, videos = None):
        input_embeds = self.embed_(input_ids)
        if self.image_embeds is not None and len(self.image_embeds) > 0:
            image_mask = (input_ids == self.image_pad_id).squeeze()
            input_embeds[image_mask] = torch.concat(self.image_embeds, dim=0).to(input_embeds.dtype)
        if self.video_embeds is not None and len(self.video_embeds) > 0:
            video_mask = (input_ids == self.video_pad_id).squeeze()
            input_embeds[video_mask] = torch.concat(self.video_embeds, dim=0).to(input_embeds.dtype)
        return input_embeds

    def images_forward(self, images):
        flatten_patches, grid_thw = self.vision_reshape(images)
        idx_tensor, weight_tensor = self.get_idx_weight(grid_thw)
        position_ids = self.vision_position_ids(grid_thw)
        attention_mask = self.vision_attention_mask(grid_thw)
        image_embeds = self.forward(flatten_patches, position_ids, attention_mask, idx_tensor, weight_tensor)
        return image_embeds

    def videos_forward(self, frames):
        flatten_patches, grid_thw = self.video_reshape(frames)
        idx_tensor, weight_tensor = self.get_idx_weight(grid_thw)
        position_ids = self.vision_position_ids(grid_thw)
        attention_mask = self.vision_attention_mask(grid_thw, max_seq_len=self.video_max_vision_tokens)
        video_embeds = self.forward(flatten_patches, position_ids, attention_mask, idx_tensor, weight_tensor)
        return video_embeds

    def forward(self, flatten_patches, position_ids, attention_mask, idx_tensor, weight_tensor):
        rotary_pos_emb = self.rotary(position_ids)
        x = flatten_patches.view(flatten_patches.size(0), -1)
        hidden_states = self.patch_embed(x)
        pos_embeds = self.pos_embed(idx_tensor) * weight_tensor.unsqueeze(2)
        pos_embeds = torch.sum(pos_embeds, 0, False)
        hidden_states = hidden_states + pos_embeds
        if rotary_pos_emb.dtype != hidden_states.dtype:
            rotary_pos_emb = rotary_pos_emb.to(hidden_states.dtype)
        for _, blk in enumerate(self.blocks):
            hidden_states = blk(hidden_states, rotary_pos_emb=rotary_pos_emb, attention_mask=attention_mask)
        image_embeds = self.merger(hidden_states)
        image_embeds = image_embeds.unsqueeze(1)
        return image_embeds

    @spinner_run(f'export visual to ')
    def export(self, onnx_path):
        patch = torch.randn([256, 1536])
        posision_ids = torch.zeros([2, 256], dtype=torch.int32)
        attention_mask = torch.zeros([1, 256, 256], dtype=torch.float)
        idx_tensor = torch.zeros([4, 256], dtype=torch.int32)
        weight_tensor = torch.randn([4, 256])
        onnx_model = f'{onnx_path}/visual.onnx'
        self.export_onnx(self, (patch, posision_ids, attention_mask, idx_tensor, weight_tensor),
                    onnx_model,
                    input_names=['patches', 'position_ids', 'attention_mask', 'idx_tensor', 'weight_tensor'],
                    output_names=['image_embeds'],
                    dynamic_axes={
                        "patches": { 0: "size" },
                        "position_ids": { 1: "size" },
                        "attention_mask": { 1: "size", 2: "size" },
                        "idx_tensor": { 1: "size" },
                        "weight_tensor": { 1: "size" }
                    })
        return onnx_model


# SmolVLM & SmolVLM2
class Qwen4ExpVision(Qwen3_5Vision):
    # Same tower as Qwen3.5 (axial RoPE, bilinear pos_embed resample, Conv3d patch
    # embed, GELU merger) and the same Qwen3VL image processor.
    processor_family = "qwen3_5"


class Idefics3Vision(Vision):
    processor_family = "idefics3"
    output_axes = (1, 0, 2)
    output_squeeze = 2
    def __init__(self, visual, base):
        self.patch_size = visual.config.max_image_size['longest_edge']
        self.image_max_size = visual.config.size['longest_edge']
        self.image_height = self.patch_size
        self.image_width = self.image_height
        self.image_embeds = []
        self.image_mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        self.image_norm = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        super().__init__(visual, base)
        self.visual = self.visual.float()
        self.connector = self.visual.connector.float()
        self.quant_bit = 8
        self.transformer_fuse = False

    def load(self):
        self.vision_start_token = '<fake_token_around_image>'
        self.vision_end_token = '<fake_token_around_image>'
        self.image_pad_token = '<image>'
        self.global_image_token = '<global-img>'
        self.vision_start_id = self.tokenizer.encode(self.vision_start_token)[0]
        self.vision_end_id = self.vision_start_id
        self.image_pad_id = self.tokenizer.encode(self.image_pad_token)[0]
        self.global_image_id = self.tokenizer.encode(self.global_image_token)[0]
        self.llm_config['image_size_unit'] = self.patch_size
        self.llm_config['image_size'] = self.image_height
        self.llm_config['image_max_size'] = self.image_max_size
        self.llm_config['vision_start'] = self.vision_start_id
        self.llm_config['vision_end'] = self.vision_end_id
        self.llm_config['image_pad'] = self.image_pad_id
        self.llm_config['global_image'] = self.global_image_id
        # load model
        self.patch_embedding = self.visual.embeddings.patch_embedding
        self.position_embedding = self.visual.embeddings.position_embedding
        self.encoder = self.visual.encoder
        self.post_layernorm = self.visual.post_layernorm

    def init_config(self):
        self.llm_config['is_visual'] = True
        image_mean = self.image_mean * 255.0
        image_norm = 1 / (self.image_norm * 255.0)
        self.llm_config['image_mean'] = image_mean.tolist()
        self.llm_config['image_norm'] = image_norm.tolist()

    def str_to_ids(self, prompt):
        if '<img>' in prompt and '</img>' in prompt:
            import re
            import requests
            from PIL import Image
            pattern = r'(<img>.*?</img>)'
            parts = re.split(pattern, prompt)
            txt_prompt = ''
            for part in parts:
                if re.match(pattern, part):
                    img_content = re.search(r'<img>(.*?)</img>', part).group(1)
                    # find <hw></hw> in image_content
                    match = re.search(r'<hw>(.*?)</hw>', img_content)
                    if match:
                        img_content = img_content[:match.start()] + img_content[match.end():]
                        hw = match.group(1).split(',')
                        self.image_height, self.image_width = int(hw[0]), int(hw[1])
                    if img_content.startswith('http://') or img_content.startswith('https://'):
                        image_obj = Image.open(requests.get(img_content, stream=True).raw)
                    else:
                        image_obj = Image.open(img_content)
                    img_pad_len, grid_h, grid_w = self.img_process(image_obj)
                    img_pad_str = self.image_pad_token * img_pad_len
                    if grid_h > 0 and grid_w > 0:
                        for n_h in range(grid_h):
                            for n_w in range(grid_w):
                                txt_prompt += (
                                    f"{self.vision_start_token}" + f"<row_{n_h + 1}_col_{n_w + 1}>" + img_pad_str
                                )
                            txt_prompt += "\n"
                        txt_prompt += "\n"
                    txt_prompt += (f'{self.vision_start_token}{self.global_image_token}{img_pad_str}{self.vision_end_token}')
                else:
                    txt_prompt += part
        else:
            txt_prompt = prompt
        input_ids = self.tokenizer(txt_prompt, return_tensors="pt")['input_ids']
        return input_ids

    def images_forward(self, images):
        return self.forward(images)

    def forward(self, pixel_values):
        patch_embeds = self.patch_embedding(pixel_values)
        embeddings = patch_embeds.flatten(2).transpose(1, 2)
        embeddings = embeddings + self.position_embedding.weight
        encoder_output = self.encoder(embeddings)[0]
        last_hidden_state = self.post_layernorm(encoder_output)
        image_hidden_states = self.connector(last_hidden_state)
        image_hidden_states = image_hidden_states.unsqueeze(2)
        return image_hidden_states

    def get_size(self, height: int, width: int):
        vision_encoder_max_size = self.patch_size
        aspect_ratio = width / height
        if width >= height:
            width = math.ceil(width / vision_encoder_max_size) * vision_encoder_max_size
            height = int(width / aspect_ratio)
            height = math.ceil(height / vision_encoder_max_size) * vision_encoder_max_size
        elif height > width:
            height = math.ceil(height / vision_encoder_max_size) * vision_encoder_max_size
            width = int(height * aspect_ratio)
            width = math.ceil(width / vision_encoder_max_size) * vision_encoder_max_size
        if height > self.image_max_size:
            height = self.image_max_size
        if width > self.image_max_size:
            width = self.image_max_size
        return height, width

    def vision_reshape(self, images):
        batch, channel, height, width = images.shape
        grid_h, grid_w = height // self.patch_size, width // self.patch_size
        patches = images.reshape(
            batch,
            channel,
            grid_h,
            self.patch_size,
            grid_w,
            self.patch_size,
        )
        patches = patches.permute(0, 2, 4, 1, 3, 5)
        flatten_patches = patches.reshape(
            batch * grid_h * grid_w, channel, self.patch_size, self.patch_size
        )
        return flatten_patches, grid_h, grid_w

    def img_process(self, image):
        from transformers.image_transforms import (
            convert_to_rgb,
            resize,
            rescale,
            normalize
        )
        from transformers.image_utils import (
            PILImageResampling,
            infer_channel_dimension_format,
            to_numpy_array
        )
        image = convert_to_rgb(image)
        image = to_numpy_array(image)
        resized_height, resized_width = self.get_size(self.image_height, self.image_width)
        format = infer_channel_dimension_format(image)
        resample = PILImageResampling.LANCZOS
        global_image = resize(image, size=(self.patch_size, self.patch_size), resample=resample, input_data_format=format)
        def preprocess(image):
            image = rescale(image, scale=1 / 255.0, input_data_format=format)
            image = normalize(image=image, mean=self.image_mean, std=self.image_norm, input_data_format=format)
            image = np.expand_dims(image, [0])
            image = image.transpose(0, 3, 1, 2)
            image = torch.from_numpy(image)
            return image
        global_image = preprocess(global_image)
        if resized_height > self.patch_size or resized_width > self.patch_size:
            image = resize(image, size=(resized_height, resized_width), resample=resample, input_data_format=format)
            image = preprocess(image)
            image, grid_h, grid_w = self.vision_reshape(image)
            image = torch.concat([image, global_image], dim=0)
        else:
            grid_h, grid_w = 0, 0
            image = global_image
        image_embed = self.images_forward(image)
        num_images, img_pad_len, _, vision_hidden_size = image_embed.shape
        self.image_embeds.append(image_embed.reshape(-1, 1, vision_hidden_size))
        return img_pad_len, grid_h, grid_w

    def embed(self, input_ids, images = None, videos = None):
        input_embeds = self.embed_(input_ids)
        if self.image_embeds is not None and len(self.image_embeds) > 0:
            image_mask = (input_ids == self.image_pad_id).squeeze()
            input_embeds[image_mask] = torch.concat(self.image_embeds, dim=0).to(input_embeds.dtype)
        return input_embeds

    @spinner_run(f'export visual to ')
    def export(self, onnx_path):
        pixel_values = torch.randn([1, 3, self.patch_size, self.patch_size])
        onnx_model = f'{onnx_path}/visual.onnx'
        self.export_onnx(self, (pixel_values),
                    onnx_model,
                    input_names=['pixel_values'],
                    output_names=['image_embeds'],
                    dynamic_axes={
                        "pixel_values": { 0: "size" },
                    })
        return onnx_model


class HunyuanVLVision(Vision):
    processor_family = "hunyuan_vl"
    patch_layout = "row"
    def __init__(self, visual, base):
        self.image_embeds = []
        self.image_grid_thw = []
        self.image_height = 512
        self.image_width = 512
        self.model_path = getattr(getattr(base, 'args', None), 'path', None)
        self.is_mrope = getattr(getattr(base, 'rotary', None), 'is_mrope', False)
        self.mrope_axes = getattr(getattr(base, 'rotary', None), 'mrope_axes', 3)
        super().__init__(visual, base)
        self.quant_bit = 4
        self.transformer_fuse = False

    def load(self):
        vconfig = self.visual.config
        self.vision_start_id = self.config.image_start_token_id
        self.vision_end_id = self.config.image_end_token_id
        self.image_pad_id = self.config.image_token_id
        self.patch_size = vconfig.patch_size
        self.merge_size = vconfig.spatial_merge_size
        self.temporal_patch_size = vconfig.temporal_patch_size
        self.min_pixels = vconfig.min_image_size * vconfig.min_image_size
        self.max_pixels = vconfig.max_image_size * vconfig.max_image_size
        if self.model_path is not None:
            preprocessor_config = os.path.join(self.model_path, 'preprocessor_config.json')
            if os.path.exists(preprocessor_config):
                with open(preprocessor_config, 'r', encoding='utf-8') as f:
                    processor_config = json.load(f)
                self.min_pixels = int(processor_config.get('min_pixels', self.min_pixels))
                self.max_pixels = int(processor_config.get('max_pixels', self.max_pixels))
        self.image_height = vconfig.min_image_size
        self.image_width = vconfig.min_image_size
        self.llm_config['vision_type'] = 'hunyuan_vl'
        self.llm_config['image_size'] = self.image_height
        self.llm_config['image_size_unit'] = self.patch_size * self.merge_size
        self.llm_config['hunyuan_patch_size'] = self.patch_size
        self.llm_config['hunyuan_spatial_merge_size'] = self.merge_size
        self.llm_config['hunyuan_temporal_patch_size'] = self.temporal_patch_size
        self.llm_config['image_max_size'] = vconfig.max_image_size
        self.llm_config['image_min_pixels'] = self.min_pixels
        self.llm_config['image_max_pixels'] = self.max_pixels
        self.llm_config['vision_start'] = self.vision_start_id
        self.llm_config['vision_end'] = self.vision_end_id
        self.llm_config['image_pad'] = self.image_pad_id
        self.vision_start_token = self.tokenizer.id_to_str(self.vision_start_id)
        self.vision_end_token = self.tokenizer.id_to_str(self.vision_end_id)
        self.image_pad_token = self.tokenizer.id_to_str(self.image_pad_id)

    def get_position_ids(self, input_ids, seq_len, new_tokens):
        if not self.is_mrope:
            return None
        axes = self.mrope_axes
        if new_tokens:
            return torch.stack([torch.tensor([seq_len - 1], dtype=torch.int)] * axes)
        position_ids = torch.arange(seq_len, dtype=torch.int)
        position_ids = torch.stack([position_ids] * axes)
        if input_ids is None or len(self.image_grid_thw) == 0:
            return position_ids
        image_token_id = getattr(self.config, 'image_token_id', None)
        if image_token_id is None:
            return position_ids
        flat_input_ids = input_ids.reshape(-1).to(torch.int64)
        image_mask = (flat_input_ids == int(image_token_id)).tolist()
        spans = []
        start = None
        for index, is_image in enumerate(image_mask):
            if is_image and start is None:
                start = index
            elif not is_image and start is not None:
                spans.append((start, index))
                start = None
        if start is not None:
            spans.append((start, len(image_mask)))
        if len(spans) != len(self.image_grid_thw):
            raise ValueError(
                f"HunyuanVL image spans do not match image_grid_thw: spans={len(spans)}, "
                f"grids={len(self.image_grid_thw)}"
            )
        merge_size = int(getattr(self, 'merge_size', 1))
        axis_offset = max(0, axes - 3)
        for image_index, ((span_start, span_end), grid_thw) in enumerate(zip(spans, self.image_grid_thw)):
            _, grid_h, grid_w = [int(x) for x in grid_thw]
            merged_h = grid_h // merge_size
            merged_w = grid_w // merge_size
            grid_tokens = merged_h * (merged_w + 1)
            span_len = span_end - span_start
            if span_len == grid_tokens + 2:
                grid_start = span_start + 1
            elif span_len == grid_tokens:
                grid_start = span_start
            else:
                raise ValueError(
                    "HunyuanVL image token span length does not match image_grid_thw: "
                    f"span_length={span_len}, expected {grid_tokens} or {grid_tokens + 2}"
                )
            grid_end = grid_start + grid_tokens
            width = torch.arange(merged_w + 1, dtype=torch.int).repeat(merged_h)
            height = torch.arange(merged_h, dtype=torch.int).repeat_interleave(merged_w + 1)
            position_ids[axis_offset, grid_start:grid_end] = width
            position_ids[axis_offset + 1, grid_start:grid_end] = height
            position_ids[axis_offset + 2, grid_start:grid_end] = image_index
        return position_ids

    def str_to_ids(self, prompt):
        self.image_embeds = []
        self.image_grid_thw = []
        if '<img>' not in prompt or '</img>' not in prompt:
            return self.tokenizer(prompt, return_tensors="pt")['input_ids']
        import re
        import requests
        from PIL import Image
        pattern = r'(<img>.*?</img>)'
        parts = re.split(pattern, prompt)
        txt_prompt = ''
        for part in parts:
            if re.match(pattern, part):
                img_content = re.search(r'<img>(.*?)</img>', part).group(1)
                image_hw = None
                match = re.search(r'<hw>(.*?)</hw>', img_content)
                if match:
                    img_content = img_content[:match.start()] + img_content[match.end():]
                    hw = match.group(1).split(',')
                    image_hw = (int(hw[0]), int(hw[1]))
                if img_content.startswith('http://') or img_content.startswith('https://'):
                    image_obj = Image.open(requests.get(img_content, stream=True).raw)
                else:
                    image_obj = Image.open(img_content)
                img_pad_len = self.img_process(image_obj, image_hw)
                txt_prompt += self.vision_start_token
                txt_prompt += self.image_pad_token * img_pad_len
                txt_prompt += self.vision_end_token
            else:
                txt_prompt += part
        return self.tokenizer(txt_prompt, return_tensors="pt")['input_ids']

    def smart_resize(self, height: int, width: int):
        factor = self.patch_size * self.merge_size
        if max(height, width) / min(height, width) > 200:
            raise ValueError("absolute aspect ratio must be smaller than 200")
        h_bar = round(height / factor) * factor
        w_bar = round(width / factor) * factor
        if h_bar * w_bar > self.max_pixels:
            beta = math.sqrt((height * width) / self.max_pixels)
            h_bar = max(factor, math.floor(height / beta / factor) * factor)
            w_bar = max(factor, math.floor(width / beta / factor) * factor)
        elif h_bar * w_bar < self.min_pixels:
            beta = math.sqrt(self.min_pixels / (height * width))
            h_bar = math.ceil(height * beta / factor) * factor
            w_bar = math.ceil(width * beta / factor) * factor
        return h_bar, w_bar

    def vision_reshape(self, images):
        batch, channel, height, width = images.shape
        grid_h, grid_w = height // self.patch_size, width // self.patch_size
        patches = images.reshape(
            batch,
            channel,
            grid_h // self.merge_size,
            self.merge_size,
            self.patch_size,
            grid_w // self.merge_size,
            self.merge_size,
            self.patch_size,
        )
        patches = patches.permute(0, 2, 3, 5, 6, 1, 4, 7)
        flatten_patches = patches.unsqueeze(6).expand(
            -1, -1, -1, -1, -1, -1, self.temporal_patch_size, -1, -1
        ).reshape(
            batch,
            grid_h * grid_w,
            channel * self.temporal_patch_size * self.patch_size * self.patch_size,
        )
        grid_thw = torch.tensor([[1, grid_h, grid_w]], dtype=torch.long)
        self.image_grid_thw.append([1, grid_h, grid_w])
        return flatten_patches.reshape(-1, flatten_patches.shape[-1]), grid_thw

    def images_forward(self, images):
        pixel_values, image_grid_thw = self.vision_reshape(images)
        return self.forward(pixel_values, image_grid_thw)

    def forward(self, pixel_values, image_grid_thw):
        hidden_states = self.visual.embeddings(pixel_values, image_grid_thw)
        for layer in self.visual.layers:
            residual = hidden_states
            hidden_states = layer.layer_norm1(hidden_states)
            attn = layer.self_attn
            batch_size, seq_len, _ = hidden_states.shape
            query = attn.q_proj(hidden_states)
            key = attn.k_proj(hidden_states)
            value = attn.v_proj(hidden_states)
            query = query.view(batch_size, seq_len, attn.num_heads, attn.head_dim).transpose(1, 2)
            key = key.view(batch_size, seq_len, attn.num_heads, attn.head_dim).transpose(1, 2)
            value = value.view(batch_size, seq_len, attn.num_heads, attn.head_dim).transpose(1, 2)
            attn_weights = torch.matmul(query, key.transpose(2, 3)) * attn.scaling
            attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
            hidden_states = torch.matmul(attn_weights, value)
            hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, seq_len, -1).contiguous()
            hidden_states = attn.o_proj(hidden_states)
            hidden_states = residual + hidden_states

            residual = hidden_states
            hidden_states = layer.layer_norm2(hidden_states)
            hidden_states = layer.mlp(hidden_states)
            hidden_states = residual + hidden_states
        output = self.visual.patch_merger(hidden_states, size=(image_grid_thw[0, 1], image_grid_thw[0, 2]))
        return output.squeeze(0).unsqueeze(1)

    def img_process(self, image, image_hw=None):
        from transformers.image_transforms import (
            convert_to_rgb,
            resize,
            rescale,
            normalize
        )
        from transformers.image_utils import (
            PILImageResampling,
            infer_channel_dimension_format,
            to_numpy_array
        )
        image_width, image_height = image.size
        if image_hw is not None:
            image_height, image_width = image_hw
        image = convert_to_rgb(image)
        image = to_numpy_array(image)
        resized_height, resized_width = self.smart_resize(image_height, image_width)
        image_format = infer_channel_dimension_format(image)
        image = resize(
            image,
            size=(resized_height, resized_width),
            resample=PILImageResampling.BICUBIC,
            input_data_format=image_format
        )
        image = rescale(image, scale=1 / 255.0, input_data_format=image_format)
        image = normalize(image=image, mean=self.norm_mean, std=self.norm_std, input_data_format=image_format)
        image = np.expand_dims(image, [0])
        image = image.transpose(0, 3, 1, 2)
        image_embed = self.images_forward(torch.from_numpy(image))
        self.image_embeds.append(image_embed.to(dtype=self.embed_.embed.weight.dtype))
        return image_embed.shape[0]

    def embed(self, input_ids, images=None, videos=None):
        input_embeds = self.embed_(input_ids)
        if self.image_embeds:
            image_mask = (input_ids == self.image_pad_id).squeeze()
            input_embeds[image_mask] = torch.concat(self.image_embeds, dim=0).to(input_embeds.dtype)
            self.image_embeds = []
        return input_embeds

    @spinner_run(f'export visual to ')
    def export(self, onnx_path):
        grid = self.image_height // self.patch_size
        pixel_values = torch.randn([grid * grid, 3 * self.temporal_patch_size * self.patch_size * self.patch_size])
        image_grid_thw = torch.tensor([[1, grid, grid]], dtype=torch.long)
        onnx_model = f'{onnx_path}/visual.onnx'
        self.export_onnx(self, (pixel_values, image_grid_thw),
                    onnx_model,
                    input_names=['pixel_values', 'image_grid_thw'],
                    output_names=['image_embeds'],
                    dynamic_axes={
                        "pixel_values": { 0: "num_patches" },
                        "image_grid_thw": { 0: "num_images" },
                    })
        return onnx_model

# FastVLM
class MobileCLIPVision(QwenVision):
    processor_family = "mobileclip"
    def __init__(self, visual, base):
        super().__init__(visual, base)
        self.visual = visual.float()
        self.mm_projector = self.visual.mm_projector.float()
        self.quant_bit = 8
        self.group_conv_native = False

    def init_config(self):
        self.llm_config['is_visual'] = True
        image_mean = np.array([0.0, 0.0, 0.0])
        image_norm = np.array([1.0, 1.0, 1.0]) / 255.0
        self.llm_config['image_mean'] = image_mean.tolist()
        self.llm_config['image_norm'] = image_norm.tolist()

    def load(self):
        self.image_size = self.visual.config['image_cfg']['image_size']
        self.image_start_id = -200
        self.llm_config['image_size'] = self.image_size
        self.llm_config['vision_start'] = -200
        self.llm_config['vision_end'] = -200
        self.llm_config['image_pad'] = -200

    def forward(self, images):
        image_features = self.visual(images)
        image_features = self.mm_projector(image_features)
        image_features = image_features.permute(1, 0, 2)
        return image_features

class MiniCPMV4_7Vision(Vision):
    processor_family = "minicpmv4_7"
    output_axes = (1, 0, 2)

    def init_config(self):
        from transformers import AutoProcessor
        # Window attention uses independent batches, without a shared KV cache.
        self.transformer_fuse = False
        self.processor = AutoProcessor.from_pretrained(self.config.name_or_path)
        processor = self.processor.image_processor
        self.patch_size = self.config.vision_config.patch_size
        self.downsample_mode = self.config.downsample_mode
        self.use_vit_merger = self.downsample_mode != '4x'
        self.merge_size = 4 if self.use_vit_merger else 2
        self.image_embeds = []
        self.target_sizes = None
        self.rope_delta = 0
        self.llm_config.update({
            'vision_type': 'minicpmv4_7',
            'image_size': processor.scale_resolution,
            'image_size_unit': self.patch_size,
            'image_mean': (np.array(processor.image_mean) * 255.0).tolist(),
            'image_norm': (1 / (np.array(processor.image_std) * 255.0)).tolist(),
            'image_pad': self.config.image_token_id,
            'vision_start': self.config.image_start_id,
            'vision_end': self.config.image_end_id,
            'vision_slice_start_id': self.config.slice_start_id,
            'vision_slice_end_id': self.config.slice_end_id,
            'vision_id_start_id': self.processor.tokenizer.convert_tokens_to_ids(self.processor.image_id_start_token),
            'vision_id_end_id': self.processor.tokenizer.convert_tokens_to_ids(self.processor.image_id_end_token),
            'vision_merge_size': self.merge_size,
            'vision_position_size': self.config.vision_config.image_size // self.patch_size,
            'vision_max_slice_nums': processor.max_slice_nums,
            'vision_use_image_id': self.processor.default_use_image_id,
            'vision_newline_id': self.config.newline_id,
        })

    def load(self):
        from types import MethodType, SimpleNamespace
        from transformers.models.minicpmv4_7.modeling_minicpmv4_7 import MiniCPMV4_7Model
        self.merger = self.visual.merger
        self.position_helper = SimpleNamespace(config=self.config)
        self.position_helper._frame_end_idx = MiniCPMV4_7Model._frame_end_idx
        for name in ('_group_visual_frames', 'get_vision_position_ids', 'get_rope_index'):
            setattr(self.position_helper, name, MethodType(getattr(MiniCPMV4_7Model, name), self.position_helper))

    @staticmethod
    def _attention(attention, hidden_states):
        batch, length, channels = hidden_states.shape
        shape = (batch, length, attention.num_heads, attention.head_dim)
        query = attention.q_proj(hidden_states).reshape(shape).transpose(1, 2)
        key = attention.k_proj(hidden_states).reshape(shape).transpose(1, 2)
        value = attention.v_proj(hidden_states).reshape(shape).transpose(1, 2)
        scores = torch.matmul(query, key.transpose(-1, -2)) * attention.scaling
        probabilities = torch.softmax(scores.float(), dim=-1).to(query.dtype)
        output = torch.matmul(probabilities, value).transpose(1, 2).reshape(batch, length, channels)
        return attention.out_proj(output)

    @staticmethod
    def _merge(hidden_states, height, width, kernel):
        batch, _, channels = hidden_states.shape
        kh, kw = kernel
        hidden_states = hidden_states.reshape(batch, height // kh, kh, width // kw, kw, channels)
        return hidden_states.permute(0, 1, 3, 2, 4, 5).reshape(batch, -1, kh * kw * channels)

    def forward(self, pixel_values, position_ids):
        hidden_states = self.visual.embeddings.patch_embedding(pixel_values)
        batch, channels, height, width = hidden_states.shape
        hidden_states = hidden_states.flatten(2).transpose(1, 2)
        hidden_states = hidden_states + self.visual.embeddings.position_embedding(position_ids.long())
        for index, layer in enumerate(self.visual.encoder.layers):
            hidden_states = hidden_states + self._attention(layer.self_attn, layer.layer_norm1(hidden_states))
            hidden_states = hidden_states + layer.mlp(layer.layer_norm2(hidden_states))
            if self.use_vit_merger and index == self.config.insert_layer_id:
                merger = self.visual.vit_merger
                kernel = merger.window_kernel_size
                window_size = kernel[0] * kernel[1]
                windows = self._merge(hidden_states, height, width, kernel).reshape(-1, window_size, channels)
                windows = windows + self._attention(merger.self_attn, merger.layer_norm1(windows))
                flat_windows = windows.reshape(batch, -1, window_size * channels)
                merged = merger.linear_2(merger.act(merger.linear_1(merger.pre_norm(flat_windows))))
                hidden_states = merged + windows.mean(dim=1).reshape(batch, -1, channels)
                height, width = height // kernel[0], width // kernel[1]
        hidden_states = self.visual.post_layernorm(hidden_states)
        kernel = self.merger.merge_kernel_size
        for mlp in self.merger.mlp:
            hidden_states = self._merge(hidden_states, height, width, kernel)
            height, width = height // kernel[0], width // kernel[1]
            hidden_states = mlp(hidden_states).reshape(batch, height * width, -1)
        return hidden_states

    def _encode_images(self, inputs):
        from transformers.vision_utils import get_vision_nearest_position_ids
        packed = inputs['pixel_values']
        groups = {}
        offset = 0
        sizes = inputs['target_sizes'].tolist()
        for index, (height, width) in enumerate(sizes):
            length = height * width
            pixels = packed[0, :, :, offset * self.patch_size:(offset + length) * self.patch_size]
            pixels = pixels.reshape(3, self.patch_size, height, width, self.patch_size)
            pixels = pixels.permute(0, 2, 1, 3, 4).reshape(1, 3, height * self.patch_size, width * self.patch_size)
            groups.setdefault((height, width), []).append((index, pixels))
            offset += length
        self.image_embeds = [None] * len(sizes)
        for (height, width), entries in groups.items():
            pixels = torch.cat([entry[1] for entry in entries])
            positions = get_vision_nearest_position_ids(
                torch.tensor([[height, width]]), self.llm_config['vision_position_size']
            ).reshape(1, -1).expand(len(entries), -1)
            embeddings = self.forward(pixels, positions)
            for batch, (index, _) in enumerate(entries):
                self.image_embeds[index] = embeddings[batch].reshape(-1, 1, self.hidden_size)

    def processor_inputs(self, prompt, **kwargs):
        import re
        import requests
        from PIL import Image
        images = []
        def replace_image(match):
            path = match.group(1)
            if path.startswith(('http://', 'https://')):
                response = requests.get(path, stream=True, timeout=30)
                response.raise_for_status()
                image = Image.open(response.raw)
            else:
                image = Image.open(path)
            images.append(image.convert('RGB'))
            return self.processor.image_token
        text = re.sub(r'<img>(.*?)</img>', replace_image, prompt)
        inputs = self.processor(text=text, images=images or None, return_tensors='pt', **kwargs)
        self.image_embeds = []
        if images:
            self._encode_images(inputs)
        return inputs

    def str_to_ids(self, prompt):
        inputs = self.processor_inputs(prompt, downsample_mode=self.downsample_mode)
        self.target_sizes = inputs.get('target_sizes')
        return inputs['input_ids']

    def embed(self, input_ids, images=None, videos=None):
        embeddings = self.embed_(input_ids)
        if self.image_embeds:
            mask = input_ids.flatten() == self.config.image_token_id
            embeddings[mask] = torch.cat(self.image_embeds).to(embeddings.dtype)
        return embeddings

    def get_position_ids(self, input_ids, seq_len, new_tokens):
        if new_tokens:
            return torch.full((3, 1), seq_len - 1 + self.rope_delta, dtype=torch.int32)
        ids = input_ids.reshape(1, -1)
        modalities = (ids == self.config.image_token_id).to(torch.int32)
        positions, delta = self.position_helper.get_rope_index(
            ids, mm_token_type_ids=modalities, target_sizes=self.target_sizes
        )
        self.rope_delta = int(delta[0, 0])
        return positions[:, 0].to(torch.int32)

    @spinner_run('export visual to ')
    def export(self, onnx_path):
        pixels = torch.zeros(1, 3, 112, 112)
        positions = torch.zeros(1, 64, dtype=torch.int32)
        model = f'{onnx_path}/visual.onnx'
        self.export_onnx(self, (pixels, positions), model,
                    input_names=['pixel_values', 'position_ids'], output_names=['image_embeds'],
                    dynamic_axes={'pixel_values': {0: 'batch', 2: 'height', 3: 'width'},
                                  'position_ids': {0: 'batch', 1: 'patches'},
                                  'image_embeds': {0: 'batch', 1: 'tokens'}})
        return model



class MiniCPMOcrVision(MiniCPMV4_7Vision):
    processor_family = "minicpm_ocr"

    def init_config(self):
        from transformers import AutoProcessor
        self.transformer_fuse = False
        self.processor = AutoProcessor.from_pretrained(self.config.name_or_path)
        processor = self.processor.image_processor
        tokenizer = self.processor.tokenizer
        self.patch_size = self.config.vision_config.patch_size
        self.downsample_mode = self.config.downsample_mode
        self.use_vit_merger = self.downsample_mode != '4x'
        self.merge_size = 4 if self.use_vit_merger else 2
        self.image_embeds = []
        self.target_sizes = None
        self.llm_config.update({
            'vision_type': 'minicpm_ocr',
            'image_size': processor.scale_resolution,
            'image_size_unit': self.patch_size,
            'image_mean': (np.array(processor.image_mean) * 255.0).tolist(),
            'image_norm': (1 / (np.array(processor.image_std) * 255.0)).tolist(),
            'image_pad': self.config.image_token_id,
            'vision_start': tokenizer.convert_tokens_to_ids(tokenizer.image_start_token),
            'vision_end': tokenizer.convert_tokens_to_ids(tokenizer.image_end_token),
            'vision_slice_start_id': tokenizer.convert_tokens_to_ids(tokenizer.slice_start_token),
            'vision_slice_end_id': tokenizer.convert_tokens_to_ids(tokenizer.slice_end_token),
            'vision_id_start_id': tokenizer.convert_tokens_to_ids(tokenizer.image_id_start_token),
            'vision_id_end_id': tokenizer.convert_tokens_to_ids(tokenizer.image_id_end_token),
            'vision_merge_size': self.merge_size,
            'vision_position_size': self.config.vision_config.image_size // self.patch_size,
            'vision_max_slice_nums': processor.max_slice_nums,
            'vision_use_image_id': processor.use_image_id,
            'vision_newline_id': tokenizer.encode('\n', add_special_tokens=False)[0],
        })

    def load(self):
        self.merger = self.visual.merger

    def get_position_ids(self, input_ids, seq_len, new_tokens):
        # OCR's language model uses plain 1-D positions, unlike MiniCPM-V 4.7's M-RoPE.
        if new_tokens:
            return torch.tensor([seq_len - 1], dtype=torch.int)
        return torch.arange(seq_len, dtype=torch.int).unsqueeze(0)


class MiniCPMVision(Vision):
    processor_family = "minicpmv"
    output_axes = (1, 0, 2)
    def __init__(self, visual, base):
        self.scale_resolution = 448
        self.max_slice_nums = 9
        self.num_patches_per_side = 70
        self.patch_size = base.config.patch_size
        self.image_size = base.config.image_size
        self.image_height = self.patch_size
        self.image_width = self.image_height
        self.image_embeds = []
        self.image_mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        self.image_norm = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        super().__init__(visual, base)
        self.quant_bit = base.args.quant_bit
        self.transformer_fuse = False
        # rebuild visual
        self.visual = self.visual.float()
        self.patch_embedding = self.visual.embeddings.patch_embedding
        self.position_embedding = self.visual.embeddings.position_embedding
        self.encoder = self.visual.encoder
        self.post_layernorm = self.visual.post_layernorm
        # rebuild resampler
        self.resampler = self.visual.resampler.float()
        # transformers 5 replaces every non-persistent buffer with torch.empty_like after meta-device
        # init and only re-initialises the ones its own _init_weights knows, so the remote resampler's
        # sincos pos_embed arrives uninitialised; rebuild it with the model's own routine.
        self.resampler._set_2d_pos_cache(self.resampler.max_size)
        attrs = ['query', 'kv_proj', 'ln_kv', 'ln_q', 'attn', 'ln_post', 'proj', 'pos_embed', 'embed_dim']
        for attr in attrs:
            setattr(self, attr, getattr(self.resampler, attr))

    def load(self):
        pass

    def init_config(self):
        self.llm_config['is_visual'] = True
        image_mean = self.image_mean * 255.0
        image_norm = 1 / (self.image_norm * 255.0)
        self.llm_config['image_mean'] = image_mean.tolist()
        self.llm_config['image_norm'] = image_norm.tolist()
        # vision tokens
        self.vision_start_token = '<image>'
        self.vision_end_token = '</image>'
        self.image_pad_token = '<unk>'
        self.vision_id_start_token = '<image_id>'
        self.vision_id_end_token = '</image_id>'
        self.vision_slice_start_token = '<slice>'
        self.vision_slice_end_token = '</slice>'
        self.vision_start_id = self.tokenizer.encode(self.vision_start_token)[-1]
        self.vision_end_id = self.tokenizer.encode(self.vision_end_token)[-1]
        self.image_pad_id = self.tokenizer.encode(self.image_pad_token)[-1]
        self.vision_id_start_id = self.tokenizer.encode(self.vision_id_start_token)[-1]
        self.vision_id_end_id = self.tokenizer.encode(self.vision_id_end_token)[-1]
        self.vision_slice_start_id = self.tokenizer.encode(self.vision_slice_start_token)[-1]
        self.vision_slice_end_id = self.tokenizer.encode(self.vision_slice_end_token)[-1]
        self.llm_config['image_size_unit'] = self.patch_size
        self.llm_config['image_size'] = self.image_size
        # self.llm_config['image_max_size'] = self.image_max_size
        self.llm_config['vision_start'] = self.vision_start_id
        self.llm_config['vision_end'] = self.vision_end_id
        self.llm_config['image_pad'] = self.image_pad_id
        self.llm_config['vision_id_start_id'] = self.vision_id_start_id
        self.llm_config['vision_id_end_id'] = self.vision_id_end_id
        self.llm_config['vision_slice_start_id'] = self.vision_slice_start_id
        self.llm_config['vision_slice_end_id'] = self.vision_slice_end_id

    def str_to_ids(self, prompt):
        if '<img>' in prompt and '</img>' in prompt:
            import re
            import requests
            from PIL import Image
            pattern = r'(<img>.*?</img>)'
            parts = re.split(pattern, prompt)
            txt_prompt = ''
            for part in parts:
                idx = 0
                if re.match(pattern, part):
                    img_content = re.search(r'<img>(.*?)</img>', part).group(1)
                    # find <hw></hw> in image_content
                    match = re.search(r'<hw>(.*?)</hw>', img_content)
                    if match:
                        img_content = img_content[:match.start()] + img_content[match.end():]
                        hw = match.group(1).split(',')
                        self.image_height, self.image_width = int(hw[0]), int(hw[1])
                    if img_content.startswith('http://') or img_content.startswith('https://'):
                        image_obj = Image.open(requests.get(img_content, stream=True).raw)
                    else:
                        image_obj = Image.open(img_content)
                    img_pad_len, num_images = self.img_process(image_obj)
                    img_pad_str = self.image_pad_token * img_pad_len
                    # image id
                    txt_prompt += (f"{self.vision_id_start_token}{idx}{self.vision_id_end_token}")
                    idx += 1
                    # global image
                    txt_prompt += (f'{self.vision_start_token}{img_pad_str}{self.vision_end_token}')
                    # slices image
                    for s in range(num_images - 1):
                        txt_prompt += (f'{self.vision_slice_start_token}{img_pad_str}{self.vision_slice_end_token}')
                else:
                    txt_prompt += part
        else:
            txt_prompt = prompt
        input_ids = self.tokenizer(txt_prompt, return_tensors="pt")['input_ids']
        return input_ids

    def calculate_image_processing_plan(
        self,
        original_size: Tuple[int, int],
        max_slice_nums: int = 9,
        scale_resolution: int = 448,
        patch_size: int = 14,
    ):
        def _get_target_size(size: Tuple[int, int], upscale: bool) -> Tuple[int, int]:
            h, w = size
            if not (upscale or (w * h > scale_resolution * scale_resolution)):
                target_w, target_h = w, h
            else:
                r = w / h if h != 0 else 0
                if r > 0:
                    target_h = int(scale_resolution / math.sqrt(r))
                    target_w = int(target_h * r)
                else:
                    target_h, target_w = 0, scale_resolution

            final_h = max(round(target_h / patch_size) * patch_size, patch_size)
            final_w = max(round(target_w / patch_size) * patch_size, patch_size)
            return final_h, final_w

        original_height, original_width = original_size
        best_grid = None
        refine_image_size = None

        if original_width > 0 and original_height > 0:
            ratio = (original_width * original_height) / (scale_resolution * scale_resolution)
            multiple = min(math.ceil(ratio), max_slice_nums)
            if multiple > 1:
                candidates = []
                for num in {multiple - 1, multiple, multiple + 1}:
                    if 1 < num <= max_slice_nums:
                        m = 1
                        while m * m <= num:
                            if num % m == 0:
                                candidates.append((m, num // m))
                                if m * m != num:
                                    candidates.append((num // m, m))
                            m += 1
                if candidates:
                    log_ratio = math.log(original_width / original_height)
                    best_grid = min(candidates, key=lambda g: abs(log_ratio - math.log(g[1] / g[0])) if g[0] != 0 else float('inf'))

        if best_grid is None:
            source_image_size = _get_target_size(original_size, upscale=True)
        else:
            source_image_size = _get_target_size(original_size, upscale=False)
            patch_h = original_height / best_grid[0]
            patch_w = original_width / best_grid[1]
            best_patch_size = _get_target_size((patch_h, patch_w), upscale=True)
            refine_image_size = (best_patch_size[0] * best_grid[0], best_patch_size[1] * best_grid[1])

        return source_image_size, refine_image_size, best_grid

    def vision_reshape(self, images, best_grid, patch_size):
        channel, height, width = images.shape
        grid_h, grid_w = best_grid
        sub_height, sub_width = height // grid_h, width // grid_w
        num_patches_h = sub_height // patch_size
        num_patches_w = sub_width // patch_size
        expanded_view = images.reshape(
            channel,
            grid_h,
            num_patches_h,
            patch_size,
            grid_w,
            num_patches_w,
            patch_size
        )
        permuted_view = expanded_view.permute(1, 4, 0, 3, 2, 5, 6)
        flatten_patches = permuted_view.reshape(
            grid_h * grid_w, channel, patch_size, num_patches_h * num_patches_w * patch_size
        )
        tgt_sizes = torch.tensor([[num_patches_h, num_patches_w]] * (grid_h * grid_w))
        return flatten_patches, tgt_sizes

    def gen_position_ids(self, tgt_sizes: torch.Tensor, num_patches_per_side: int) -> torch.Tensor:
        batch_size = tgt_sizes.size(0)
        num_patches = (tgt_sizes[:, 0] * tgt_sizes[:, 1]).long()
        max_patches = num_patches.max().item() if batch_size > 0 else 0
        all_position_ids = torch.zeros(batch_size, max_patches, dtype=torch.long)
        for i in range(batch_size):
            nb_patches_h = tgt_sizes[i, 0].item()
            nb_patches_w = tgt_sizes[i, 1].item()
            num_current_patches = num_patches[i].item()
            i_coords = torch.arange(nb_patches_h, dtype=torch.float32).unsqueeze(1)
            j_coords = torch.arange(nb_patches_w, dtype=torch.float32).unsqueeze(0)
            bucket_h = (i_coords / nb_patches_h * num_patches_per_side).floor()
            bucket_w = (j_coords / nb_patches_w * num_patches_per_side).floor()
            pos_ids = bucket_h * num_patches_per_side + bucket_w
            pos_ids_flat = pos_ids.flatten().long()
            all_position_ids[i, :num_current_patches] = pos_ids_flat
        return all_position_ids

    def img_process(self, image):
        from transformers.image_transforms import (
            convert_to_rgb,
            resize,
            rescale,
            normalize
        )
        from transformers.image_utils import (
            PILImageResampling,
            infer_channel_dimension_format,
            to_numpy_array
        )
        image = convert_to_rgb(image)
        image = to_numpy_array(image)
        h, w, c = image.shape
        global_size, refine_size, best_grid = self.calculate_image_processing_plan((h, w))
        def preprocess(image, tsize):
            format = infer_channel_dimension_format(image)
            resample = PILImageResampling.BICUBIC
            image = resize(image, size=tsize, resample=resample, input_data_format=format)
            image = rescale(image, scale=1 / 255.0, input_data_format=format)
            image = normalize(image=image, mean=self.image_mean, std=self.image_norm, input_data_format=format)
            image = image.transpose(2, 0, 1)
            image = torch.from_numpy(image)
            return image
        global_image = preprocess(image, global_size)
        refine_image = preprocess(image, refine_size)
        global_patch, global_tgt_sizes = self.vision_reshape(global_image, (1, 1), self.patch_size)
        refine_patches, refine_tgt_sizes = self.vision_reshape(refine_image, best_grid, self.patch_size)
        # concat global image and slices
        global_len = global_patch.shape[-1]
        refine_len = refine_patches.shape[-1]
        if refine_len > global_len:
            global_patch = F.pad(global_patch, (0, refine_len - global_len))
        all_pixel_values = torch.cat([global_patch, refine_patches], dim=0)
        # tgt sizes and masks
        tgt_sizes = torch.cat([global_tgt_sizes, refine_tgt_sizes], dim=0)
        image_embed = self.images_forward(all_pixel_values, tgt_sizes)
        num_images, img_pad_len, vision_hidden_size = image_embed.shape
        self.image_embeds.append(image_embed.reshape(-1, 1, vision_hidden_size))
        return img_pad_len, num_images

    def embed(self, input_ids, images = None, videos = None):
        input_embeds = self.embed_(input_ids)
        if self.image_embeds is not None and len(self.image_embeds) > 0:
            image_mask = (input_ids == self.image_pad_id).squeeze()
            input_embeds[image_mask] = torch.concat(self.image_embeds, dim=0).to(input_embeds.dtype)
        return input_embeds

    def images_forward(self, pixel_values, tgt_sizes):
        max_patches = torch.max(tgt_sizes[:, 0] * tgt_sizes[:, 1])
        B = tgt_sizes.shape[0]
        position_ids = self.gen_position_ids(tgt_sizes, self.num_patches_per_side)
        attention_mask = torch.zeros((B, max_patches), dtype=torch.float32)
        attention_mask[0, tgt_sizes[0][0] * tgt_sizes[0][1]:] = torch.finfo(torch.float32).min
        return self.forward(pixel_values, position_ids, attention_mask, tgt_sizes)

    def visual_forward(self, pixel_values, position_ids, attention_mask):
        L = attention_mask.shape[1]
        attention_mask = attention_mask.unsqueeze(1).unsqueeze(2).expand(-1, -1, L, -1) # 2D -> 4D
        patch_embeds = self.patch_embedding(pixel_values)
        pos_embeds = self.position_embedding(position_ids)
        hidden_states = patch_embeds.flatten(2).transpose(1, 2) + pos_embeds
        encoder_outputs = self.encoder(
            inputs_embeds=hidden_states,
            attention_mask=attention_mask,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
        )
        last_hidden_state = encoder_outputs[0]
        return self.post_layernorm(last_hidden_state)

    def resampler_forward(self, x, tgt_sizes, attention_mask):
        bs = x.shape[0]
        N = bs - 1
        D = self.embed_dim
        gh, gw = tgt_sizes[0]
        glen = gh * gw
        sh, sw = tgt_sizes[1]
        slen = sh * sw
        # global image pos
        pos_embed_global = self.pos_embed[:gh, :gw, :].reshape(glen, 1, D)
        pad_tuple = (0, 0, 0, 0, 0, slen - glen)
        pos_embed_global = F.pad(pos_embed_global, pad_tuple, "constant", 0)
        # slice image pos
        pos_embed_slice = self.pos_embed[:sh, :sw, :].reshape(slen, D)
        pos_embed_slice = pos_embed_slice.unsqueeze(1).repeat(1, N, 1)
        pos_embed = torch.cat([pos_embed_global, pos_embed_slice], dim=1)
        x = self.kv_proj(x)  # B * L * D
        x = self.ln_kv(x).permute(1, 0, 2)  # L * B * D
        q = self.ln_q(self.query)  # Q * D
        out = self.attn(
            q.unsqueeze(1).repeat(1, bs, 1),
            x + pos_embed,  # L * B * D +  L * B * D
            x,
            key_padding_mask=attention_mask)[0]
        #  out: Q * B * D
        x = out.permute(1, 0, 2)  # B * Q * D
        x = self.ln_post(x)
        return x @ self.proj

    def forward(self, pixel_values, position_ids, attention_mask, tgt_sizes):
        # rewrite position_ids in visual and pos_embed in resampler for onnx export
        x = self.visual_forward(pixel_values, position_ids, attention_mask)
        vision_embedding = self.resampler_forward(x, tgt_sizes, attention_mask)
        return vision_embedding

    @spinner_run(f'export visual to ')
    def export(self, onnx_path):
        num_grids = 5
        num_patches = 2
        pixel_values = torch.randn([num_grids, 3, self.patch_size, num_patches * num_patches * self.patch_size])
        attention_mask = torch.zeros([num_grids, num_patches * num_patches], dtype=torch.float32)
        tgt_sizes = torch.tensor([[num_patches, num_patches]] * num_grids, dtype=torch.int32)
        position_ids = self.gen_position_ids(tgt_sizes, self.num_patches_per_side)
        onnx_model = f'{onnx_path}/visual.onnx'
        self.export_onnx(self, (pixel_values, position_ids, attention_mask, tgt_sizes),
                    onnx_model,
                    input_names=['pixel_values', 'position_ids', 'attention_mask', 'tgt_sizes'],
                    output_names=['image_embeds'],
                    dynamic_axes={
                        "pixel_values": { 0: "num", 3: "size" },
                        "position_ids": { 0: "num", 1: "size" },
                        "attention_mask": { 0: "num", 1: "size" },
                        "tgt_sizes": { 0: "num" }
                    })
        return onnx_model

# LFM2-VL (SigLIP2 vision encoder + pixel_unshuffle projector)
class Lfm2VlVision(Vision):
    processor_family = "lfm2_vl"
    output_axes = (1, 0, 2)
    output_squeeze = 2
    def __init__(self, visual, base):
        self.tile_size = base.config.origin_config.tile_size if hasattr(base.config.origin_config, 'tile_size') else 512
        self.encoder_patch_size = base.config.origin_config.encoder_patch_size if hasattr(base.config.origin_config, 'encoder_patch_size') else 16
        self.downsample_factor = base.config.origin_config.downsample_factor if hasattr(base.config.origin_config, 'downsample_factor') else 2
        self.image_embeds = []
        self.image_mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        self.image_norm = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        super().__init__(visual, base)
        self.visual = self.visual.float()
        self.quant_bit = 8
        self.transformer_fuse = False
        self.multi_modal_projector = base.multi_modal_projector.float()

    def load(self):
        self.image_token = '<image>'
        self.image_start_token = '<|image_start|>'
        self.image_end_token = '<|image_end|>'
        self.image_thumbnail_token = '<|img_thumbnail|>'
        self.image_pad_id = self.tokenizer.encode(self.image_token, add_special_tokens=False)[0]
        self.vision_start_id = self.tokenizer.encode(self.image_start_token, add_special_tokens=False)[0]
        self.vision_end_id = self.tokenizer.encode(self.image_end_token, add_special_tokens=False)[0]
        self.global_image_id = self.tokenizer.encode(self.image_thumbnail_token, add_special_tokens=False)[0]
        # tokens per tile: (tile_size / patch_size / downsample_factor)^2
        patches_per_side = self.tile_size // self.encoder_patch_size // self.downsample_factor
        self.tokens_per_tile = patches_per_side * patches_per_side
        self.llm_config['image_size_unit'] = self.tile_size
        self.llm_config['image_size'] = self.tile_size
        self.llm_config['image_max_size'] = self.tile_size * 10  # max_tiles * tile_size
        self.llm_config['vision_start'] = self.vision_start_id
        self.llm_config['vision_end'] = self.vision_end_id
        self.llm_config['image_pad'] = self.image_pad_id
        self.llm_config['global_image'] = self.global_image_id
        # load vision model components
        self.vision_model = self.visual.vision_model
        self.patch_embedding = self.vision_model.embeddings.patch_embedding
        self.position_embedding = self.vision_model.embeddings.position_embedding
        self.encoder = self.vision_model.encoder
        self.post_layernorm = self.vision_model.post_layernorm
        # position embedding base size
        self.pos_embed_size = int(self.position_embedding.weight.shape[0] ** 0.5)

    def init_config(self):
        self.llm_config['is_visual'] = True
        image_mean = self.image_mean * 255.0
        image_norm = 1 / (self.image_norm * 255.0)
        self.llm_config['image_mean'] = image_mean.tolist()
        self.llm_config['image_norm'] = image_norm.tolist()

    def pixel_unshuffle(self, hidden_states, h_patches, w_patches):
        # hidden_states: (batch, h_patches * w_patches, hidden_dim)
        batch_size = hidden_states.shape[0]
        hidden_dim = hidden_states.shape[-1]
        factor = self.downsample_factor
        # reshape to spatial grid
        x = hidden_states.reshape(batch_size, h_patches, w_patches, hidden_dim)
        # pixel unshuffle: merge factor x factor patches
        x = x.reshape(batch_size, h_patches, w_patches // factor, hidden_dim * factor)
        x = x.permute(0, 2, 1, 3)
        x = x.reshape(batch_size, w_patches // factor, h_patches // factor, hidden_dim * factor * factor)
        x = x.permute(0, 2, 1, 3)
        # flatten back: (batch, (h/f)*(w/f), hidden*f*f)
        out_h = h_patches // factor
        out_w = w_patches // factor
        x = x.reshape(batch_size, out_h * out_w, hidden_dim * factor * factor)
        return x

    def patchify(self, pixel_values):
        # pixel_values: (batch, 3, H, W)
        batch, channels, height, width = pixel_values.shape
        p = self.encoder_patch_size
        h_patches = height // p
        w_patches = width // p
        # reshape to patches: (batch, h_patches, w_patches, channels * p * p)
        x = pixel_values.reshape(batch, channels, h_patches, p, w_patches, p)
        x = x.permute(0, 2, 4, 3, 5, 1)  # (batch, h, w, p, p, c)
        x = x.reshape(batch, h_patches * w_patches, channels * p * p)
        return x, h_patches, w_patches

    def resize_position_embedding(self, h_patches, w_patches):
        # Interpolate from (pos_embed_size, pos_embed_size) to (h_patches, w_patches)
        pos_embed = self.position_embedding.weight  # (num_pos, hidden)
        hidden_dim = pos_embed.shape[-1]
        pos_2d = pos_embed.reshape(self.pos_embed_size, self.pos_embed_size, hidden_dim)
        # (h, w, d) -> (1, d, h, w)
        pos_2d = pos_2d.permute(2, 0, 1).unsqueeze(0).float()
        resized = F.interpolate(pos_2d, size=(h_patches, w_patches),
                                mode='bilinear', align_corners=False)
        # (1, d, h, w) -> (h*w, d)
        resized = resized.squeeze(0).permute(1, 2, 0).reshape(h_patches * w_patches, hidden_dim)
        return resized.to(self.position_embedding.weight.dtype)

    def forward(self, pixel_values):
        # pixel_values: (batch, 3, tile_size, tile_size) - raw images
        patches, h_patches, w_patches = self.patchify(pixel_values)
        # patch embedding (Linear)
        patch_embeds = self.patch_embedding(patches)
        # position embedding (interpolated)
        pos_embed = self.resize_position_embedding(h_patches, w_patches)
        embeddings = patch_embeds + pos_embed.unsqueeze(0)
        # encoder (no attention mask for fixed-size tiles)
        encoder_output = self.encoder(embeddings)[0]
        last_hidden_state = self.post_layernorm(encoder_output)
        # pixel_unshuffle + projector
        unshuffled = self.pixel_unshuffle(last_hidden_state, h_patches, w_patches)
        # projector: LayerNorm -> Linear -> GELU -> Linear
        image_features = self.multi_modal_projector.layer_norm(unshuffled)
        image_features = self.multi_modal_projector.linear_1(image_features)
        image_features = self.multi_modal_projector.act(image_features)
        image_features = self.multi_modal_projector.linear_2(image_features)
        # output shape: (batch, tokens_per_tile, 1, hidden_size) for MNN
        image_features = image_features.unsqueeze(2)
        return image_features

    def str_to_ids(self, prompt):
        if '<img>' in prompt and '</img>' in prompt:
            import re
            import requests
            from PIL import Image
            pattern = r'(<img>.*?</img>)'
            parts = re.split(pattern, prompt)
            txt_prompt = ''
            for part in parts:
                if re.match(pattern, part):
                    img_content = re.search(r'<img>(.*?)</img>', part).group(1)
                    if img_content.startswith('http://') or img_content.startswith('https://'):
                        image_obj = Image.open(requests.get(img_content, stream=True).raw)
                    else:
                        image_obj = Image.open(img_content)
                    img_pad_len = self.img_process(image_obj)
                    txt_prompt += self.image_start_token
                    txt_prompt += self.image_token * img_pad_len
                    txt_prompt += self.image_end_token
                else:
                    txt_prompt += part
        else:
            txt_prompt = prompt
        input_ids = self.tokenizer(txt_prompt, return_tensors="pt")['input_ids']
        return input_ids

    def img_process(self, image):
        from transformers.image_transforms import (
            convert_to_rgb, resize, rescale, normalize
        )
        from transformers.image_utils import (
            PILImageResampling, infer_channel_dimension_format, to_numpy_array
        )
        image = convert_to_rgb(image)
        image = to_numpy_array(image)
        format = infer_channel_dimension_format(image)
        resample = PILImageResampling.BILINEAR

        def preprocess(img, target_h, target_w):
            img = resize(img, size=(target_h, target_w), resample=resample, input_data_format=format)
            img = rescale(img, scale=1 / 255.0, input_data_format=format)
            img = normalize(image=img, mean=self.image_mean, std=self.image_norm, input_data_format=format)
            img = np.expand_dims(img, [0])
            img = img.transpose(0, 3, 1, 2)
            return torch.from_numpy(img)

        # Resize image to tile_size x tile_size and process
        processed = preprocess(image, self.tile_size, self.tile_size)
        with torch.no_grad():
            image_embed = self.forward(processed)
        # image_embed shape: (1, tokens_per_tile, 1, hidden_size)
        num_tokens = image_embed.shape[1]
        hidden_size = image_embed.shape[3]
        self.image_embeds.append(image_embed.reshape(-1, 1, hidden_size))
        return num_tokens

    def embed(self, input_ids, images=None, videos=None):
        input_embeds = self.embed_(input_ids)
        if self.image_embeds is not None and len(self.image_embeds) > 0:
            image_mask = (input_ids == self.image_pad_id).squeeze()
            image_features = torch.concat(self.image_embeds, dim=0).to(input_embeds.dtype)
            input_embeds[image_mask] = image_features
        return input_embeds

    @spinner_run(f'export visual to ')
    def export(self, onnx_path):
        pixel_values = torch.randn([1, 3, self.tile_size, self.tile_size])
        onnx_model = f'{onnx_path}/visual.onnx'
        self.export_onnx(self, (pixel_values),
                    onnx_model,
                    input_names=['pixel_values'],
                    output_names=['image_embeds'],
                    dynamic_axes={
                        "pixel_values": { 0: "size" },
                    })
        return onnx_model


class Lfm3VisionLayer(nn.Module):
    def __init__(self, layer, index, config):
        super().__init__()
        self.operator_norm = layer.operator_norm
        self.ffn_norm = layer.ffn_norm
        self.mlp = layer.feed_forward
        self.merge_size = config.merge_size
        self.hidden_size = config.hidden_size
        self.is_attention = layer.is_attention_layer
        if self.is_attention:
            self.self_attn = Attention(layer.self_attn, index, config, config.rotary, config.model_map)
            self.self_attn.kv_cache = False
            self.self_attn.fused_attn.kv_cache = 0
        else:
            self.in_proj = layer.conv.in_proj
            self.spatial_conv = layer.conv.spatial_conv
            self.out_proj = layer.conv.out_proj

    def forward(self, hidden_states, rotary, mask, height, width):
        normed = self.operator_norm(hidden_states)
        if self.is_attention:
            self.self_attn.past_key_value = None
            # Index instead of squeeze(0): squeeze exports as an If here, and Module::load splits the graph at each If.
            output = self.self_attn(normed.unsqueeze(0), rotary_pos_emb=rotary, attention_mask=mask)[0]
        else:
            b, c, x = self.in_proj(normed).chunk(3, dim=-1)
            merge = self.merge_size
            # The patch stream is ordered by merge blocks, while Conv2d consumes a raster grid.
            frames = (b * x).reshape(-1, height // merge, width // merge, merge, merge, self.hidden_size)
            frames = frames.permute(0, 5, 1, 3, 2, 4).reshape(-1, self.hidden_size, height, width)
            frames = self.spatial_conv(frames)
            frames = frames.reshape(-1, self.hidden_size, height // merge, merge, width // merge, merge)
            frames = frames.permute(0, 2, 4, 3, 5, 1).reshape(-1, self.hidden_size)
            output = self.out_proj(c * frames)
        hidden_states = hidden_states + output
        return hidden_states + self.mlp(self.ffn_norm(hidden_states))



class Lfm3Vision(Qwen2Vision):
    processor_family = 'lfm3_vl'

    def __init__(self, visual, base):
        super().__init__(visual, base)
        self.quant_bit = 8
        self.merger = base.multi_modal_projector

    def init_config(self):
        self.norm_mean = [0.5] * 3
        self.norm_std = [0.5] * 3
        self.llm_config.update(image_mean=[127.5] * 3, image_norm=[1 / 127.5] * 3)

    def load(self):
        config = self.visual.config
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.merge_size = config.spatial_merge_size
        self.image_height = self.image_width = 256
        self.min_pixels, self.max_pixels = 65536, 16777216
        self.vision_start_id = self.tokenizer.convert_tokens_to_ids('<|vision_start|>')
        self.vision_end_id = self.tokenizer.convert_tokens_to_ids('<|vision_end|>')
        self.image_pad_id = self.config.image_token_id
        self.video_pad_id = self.config.video_token_id
        self.vision_start_token = '<|vision_start|>'
        self.vision_end_token = '<|vision_end|>'
        self.image_pad_token = '<|image|>'
        self.video_pad_token = '<|video|>'
        self.video_max_pixels = 25165824
        self.video_max_vision_tokens = self.video_max_pixels // (self.patch_size ** 2 * self.temporal_patch_size)
        self.llm_config.update(
            image_size=self.image_height, vision_merge_size=self.merge_size,
            vision_start=self.vision_start_id, vision_end=self.vision_end_id,
            image_pad=self.image_pad_id, video_pad=self.video_pad_id,
            video_fps=self.video_fps, video_max_frames=self.video_max_frames,
            video_max_pixels=self.video_max_pixels, video_max_vision_tokens=self.video_max_vision_tokens)
        self.refresh_image_resize_config()
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.rope_theta = config.rope_parameters['rope_theta']
        self.rotary_dim = self.head_dim // 2
        self.rotary = VisionRotary(self)
        self.model_map = {'attention': {
            'q_proj': 'q_proj', 'k_proj': 'k_proj', 'v_proj': 'v_proj', 'o_proj': 'out_proj',
            'q_norm': 'q_layernorm', 'k_norm': 'k_layernorm'}}
        self.patch_embed = self.visual.patchifier
        self.embedding_norm = self.visual.embedding_norm
        layer_config = SimpleNamespace(
            model_type='lfm3_vl_vision', hidden_size=self.hidden_size, head_dim=self.head_dim,
            num_attention_heads=self.num_attention_heads, num_key_value_heads=self.num_key_value_heads,
            merge_size=self.merge_size, rotary=self.rotary, model_map=self.model_map)
        self.blocks = nn.ModuleList(Lfm3VisionLayer(layer, i, layer_config)
                                    for i, layer in enumerate(self.visual.layers))

    def get_position_ids(self, input_ids, seq_len, token_len):
        start = seq_len - 1 if token_len else 0
        return torch.arange(start, seq_len, dtype=torch.int32).unsqueeze(0)

    def image_to_tensor(self, image):
        previous = self.image_height, self.image_width
        if not getattr(self, '_processing_video', False) and not getattr(self, '_image_size_override', False):
            self.image_width, self.image_height = image.size
        try:
            return super().image_to_tensor(image)
        finally:
            self.image_height, self.image_width = previous

    def video_process(self, video):
        self._processing_video = True
        try:
            return super().video_process(video)
        finally:
            self._processing_video = False

    @staticmethod
    def smart_resize(height, width, factor, min_pixels, max_pixels):
        if height <= 0 or width <= 0 or max(height, width) / min(height, width) > 200:
            raise ValueError('Invalid LFM3 image dimensions')
        h, w = round(height / factor) * factor, round(width / factor) * factor
        if h * w > max_pixels:
            scale = math.sqrt(height * width / max_pixels)
            h = max(factor, math.floor(height / scale / factor) * factor)
            w = max(factor, math.floor(width / scale / factor) * factor)
        elif h * w < min_pixels:
            scale = math.sqrt(min_pixels / (height * width))
            h, w = math.ceil(height * scale / factor) * factor, math.ceil(width * scale / factor) * factor
        return h, w

    def video_sample_indices(self, total_frames, native_fps):
        if total_frames <= 0:
            return []
        count = min(max(int(total_frames / max(native_fps, 1e-6) * self.video_fps), 4),
                    self.video_max_frames, total_frames)
        indices = torch.linspace(0, total_frames - 1, count).round().long().tolist()
        self._sampled_video_frames = count
        indices += [indices[-1]] * (-count % self.temporal_patch_size)
        return indices

    def video_resize_size(self, width, height, frame_count=None):
        count = getattr(self, '_sampled_video_frames', frame_count or 2)
        factor = self.patch_size * self.merge_size
        if min(height, width) < factor:
            scale = factor / min(height, width)
            height, width = int(height * scale), int(width * scale)
        # HF rounds time for the budget check, but uses the original frame count to compute the scale.
        rounded = max(self.temporal_patch_size, round(count / self.temporal_patch_size) * self.temporal_patch_size)
        h, w = round(height / factor) * factor, round(width / factor) * factor
        if rounded * h * w > self.video_max_pixels:
            scale = math.sqrt(count * height * width / self.video_max_pixels)
            h, w = max(factor, math.floor(height / scale / factor) * factor), max(factor, math.floor(width / scale / factor) * factor)
        elif rounded * h * w < 4096:
            scale = math.sqrt(4096 / (count * height * width))
            h, w = math.ceil(height * scale / factor) * factor, math.ceil(width * scale / factor) * factor
        return w, h

    def export_inputs(self, pixels, *extra_inputs):
        height, width = pixels.shape[-2:]
        return (*super().export_inputs(pixels, *extra_inputs), height // self.patch_size, width // self.patch_size)

    def images_forward(self, images):
        patches, grid = self.vision_reshape(images)
        return self(patches, self.vision_position_ids(grid), self.vision_attention_mask(grid),
                    images.shape[-2] // self.patch_size, images.shape[-1] // self.patch_size)

    def videos_forward(self, frames):
        patches, grid = self.video_reshape(frames)
        return self(patches, self.vision_position_ids(grid), self.vision_attention_mask(grid),
                    frames[0].shape[-2] // self.patch_size, frames[0].shape[-1] // self.patch_size)

    def forward(self, patches, position_ids, attention_mask, height, width):
        hidden_states = self.embedding_norm(self.patch_embed(patches))
        rotary = self.rotary(position_ids).to(hidden_states.dtype)
        for block in self.blocks:
            hidden_states = block(hidden_states, rotary, attention_mask, height, width)
        return self.merger(hidden_states).unsqueeze(1)

    def export(self, onnx_path):
        count = 256
        patches = torch.randn(count, 3 * self.temporal_patch_size * self.patch_size ** 2)
        positions = torch.zeros(2, count, dtype=torch.int32)
        mask = torch.zeros(1, count, count)
        path = f'{onnx_path}/visual.onnx'
        self.export_onnx(self, (patches, positions, mask), path,
                         ['patches', 'position_ids', 'attention_mask'], ['image_embeds'],
                         {'position_ids': {1: 'patches'}, 'attention_mask': {1: 'patches', 2: 'patches'}})
        return path
