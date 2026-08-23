"""
VLMEvalKit wrapper for Qwen2.5-VL-7B with HAP (Head Adaptive Pruning).

Loads the HAP-patched modeling from this package (`modeling_qwen2_5_vl_hap.py`),
which prunes visual tokens inside the LLM forward pass using text->visual
cross-attention (raw QK^T) + per-head PAQ weighting.

HAP hyper-parameters are read from env (see README):
    HAP_POSITIONS     prune layers (default: num_layers//3, 2*//3, -3  => [9,18,25])
    HAP_BUDGETS       per-prune kept-visual budget; empty => paper formula int(N/(g+1)^2)
    HAP_ATTN_WEIGHTS  "raw" (default) | "softmax"
    HAP_HEAD_TEMP     HAP_head softmax temperature (default 0.25)
    HAP_GROUP         PAQ bucket size (default 9)
    HAP_VERBOSE       1 => print per-sample prune ratios
    HAP_DISABLE       1 => bypass HAP entirely (acts as the original model)
"""
from __future__ import annotations

import os
import logging
import warnings

import torch

from ..base import BaseModel
from .prompt import Qwen2VLPromptMixin
from .modeling_qwen2_5_vl_hap import Qwen2_5_VLForConditionalGeneration
from ...smp import get_gpu_memory


def ensure_image_url(image: str) -> str:
    prefixes = ['http://', 'https://', 'file://', 'data:image;']
    if any(image.startswith(prefix) for prefix in prefixes):
        return image
    if os.path.exists(image):
        return 'file://' + image
    raise ValueError(f'Invalid image: {image}')


class Qwen2_5VLHAPChat(Qwen2VLPromptMixin, BaseModel):
    """Qwen2.5-VL-7B with HAP pruning (eager attention, raw QK^T cross-attention)."""

    INSTALL_REQ = False
    INTERLEAVE = True
    VIDEO_LLM = True

    def __init__(
        self,
        model_path: str,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        total_pixels: int | None = None,
        max_new_tokens: int = 2048,
        top_p: float = 0.001,
        top_k: int = 1,
        temperature: float = 0.01,
        repetition_penalty: float = 1.0,
        use_custom_prompt: bool = True,
        system_prompt: str | None = None,
        post_process: bool = False,
        verbose: bool = False,
        use_audio_in_video: bool = False,
        **kwargs,
    ):
        super().__init__(use_custom_prompt=use_custom_prompt)
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.total_pixels = total_pixels
        self.max_new_tokens = max_new_tokens
        if self.total_pixels and self.total_pixels > 24576 * 28 * 28:
            print('Warning: total number of video tokens might be too large.')
        self.generate_kwargs = dict(
            max_new_tokens=self.max_new_tokens,
            top_p=top_p,
            top_k=top_k,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
        )
        self.system_prompt = system_prompt
        self.verbose = verbose
        self.post_process = post_process
        self.fps = kwargs.pop('fps', 2)
        self.nframe = kwargs.pop('nframe', 128)
        self.FRAME_FACTOR = 2
        self.use_audio_in_video = use_audio_in_video
        assert model_path is not None
        self.model_path = model_path

        from transformers import AutoProcessor
        self.processor = AutoProcessor.from_pretrained(model_path)

        gpu_mems = get_gpu_memory()
        max_gpu_mem = max(gpu_mems) if gpu_mems != [] else -1
        assert max_gpu_mem > 0, 'No GPU available'

        print(f'Loading HAP Qwen2.5-VL from {model_path} (attn=flash_attention_2, bf16)...')
        # HAP follows the reference (minimonkey modeling_qwen2_5_vl.py): use FLASH attention;
        # the FlashAttention2 forward returns the raw QK^T cross-attention when
        # output_attentions=True (the block restored in modeling_qwen2_5_vl_hap.py).
        # Target transformers 4.5x (e.g. 4.57) where the Qwen2.5-VL config loads flat
        # (pad_token_id / hidden_size / rope_theta at the top level) -- no config fix needed.

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype='auto',
            device_map='cuda:0',
            attn_implementation='flash_attention_2',
        )
        self.model.eval()

        # Log effective HAP hyper-parameters (from env)
        print('[HAP] POSITIONS =', os.environ.get('HAP_POSITIONS', 'default [9,18,25]'),
              '| BUDGETS =', os.environ.get('HAP_BUDGETS', 'paper formula int(N/(g+1)^2)'),
              '| ATTN_WEIGHTS =', os.environ.get('HAP_ATTN_WEIGHTS', 'raw'),
              '| HEAD_TEMP =', os.environ.get('HAP_HEAD_TEMP', '0.25'),
              '| GROUP =', os.environ.get('HAP_GROUP', '9'),
              '| VERBOSE =', os.environ.get('HAP_VERBOSE', '0'),
              '| DISABLE =', os.environ.get('HAP_DISABLE', '0'))
        torch.cuda.empty_cache()

    def _prepare_content(self, inputs, dataset=None):
        content = []
        for s in inputs:
            if s['type'] == 'image':
                item = {'type': 'image', 'image': ensure_image_url(s['value'])}
                if dataset == 'OCRBench':
                    item['min_pixels'] = 10 * 10 * 28 * 28
                    warnings.warn(f"OCRBench dataset uses custom min_pixels={item['min_pixels']}")
                    if self.max_pixels is not None:
                        item['max_pixels'] = self.max_pixels
                else:
                    if self.min_pixels is not None:
                        item['min_pixels'] = self.min_pixels
                    if self.max_pixels is not None:
                        item['max_pixels'] = self.max_pixels
                if self.total_pixels is not None:
                    item['total_pixels'] = self.total_pixels
            elif s['type'] == 'video':
                item = {'type': 'video', 'video': ensure_image_url(s['value'])}
                if self.min_pixels is not None:
                    item['min_pixels'] = self.min_pixels
                if self.max_pixels is not None:
                    item['max_pixels'] = self.max_pixels
                if self.total_pixels is not None:
                    item['total_pixels'] = self.total_pixels
                if self.fps is not None:
                    item['fps'] = self.fps
                elif self.nframe is not None:
                    import cv2
                    video = cv2.VideoCapture(s['value'])
                    frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
                    video.release()
                    if frame_count < self.nframe:
                        item['nframes'] = frame_count // self.FRAME_FACTOR * self.FRAME_FACTOR
                    else:
                        item['nframes'] = self.nframe
            elif s['type'] == 'text':
                item = {'type': 'text', 'text': s['value']}
            elif s['type'] == 'audio':
                item = {'type': 'audio', 'audio': s['value']}
            else:
                raise ValueError(f"Invalid message type: {s['type']}, {s}")
            content.append(item)
        return content

    def generate_inner(self, message, dataset=None):
        return self._generate_inner_transformers(message, dataset=dataset)

    def _generate_inner_transformers(self, message, dataset=None):
        try:
            from qwen_vl_utils import process_vision_info
        except Exception as err:
            logging.critical("qwen_vl_utils not found, install via 'pip install qwen-vl-utils'")
            raise err

        messages = []
        if self.system_prompt is not None:
            messages.append({'role': 'system', 'content': self.system_prompt})
        messages.append({'role': 'user', 'content': self._prepare_content(message, dataset=dataset)})
        if self.verbose:
            print(f'\033[31m{messages}\033[0m')

        text = self.processor.apply_chat_template([messages], tokenize=False, add_generation_prompt=True)
        images, videos = process_vision_info([messages])
        inputs = self.processor(text=text, images=images, videos=videos, padding=True, return_tensors='pt')
        inputs = inputs.to('cuda')

        # transformers 5.13 validates model_kwargs strictly; pop processor-only fields.
        inputs.pop("mm_token_type_ids", None)

        generated_ids = self.model.generate(
            **inputs,
            **self.generate_kwargs,
        )
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
        ]
        out = self.processor.tokenizer.batch_decode(
            generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        response = out[0]

        # ── Post-process (optional boxed answer extraction) ──────────────
        if self.post_process:
            resp = response.split('\\boxed{')[-1]
            lt = len(resp)
            counter, end = 1, None
            for i in range(lt):
                if resp[i] == '{':
                    counter += 1
                elif resp[i] == '}':
                    counter -= 1
                if counter == 0:
                    end = i
                    break
                elif i == lt - 1:
                    end = lt
                    break
            if end is not None:
                response = resp[:end]

        if self.verbose:
            print(f'\033[32m{response}\033[0m')
        return response
