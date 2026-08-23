#    Copyright 2023 Haotian Liu
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

"""LLaVA-1.5 + HAP (Head-Adaptive Pruning).

This is the LLaVA multimodal wrapper around the HAP LLaMA backbone defined in
`modeling_llama_hap.py`. The HAP in-LLM pruning happens entirely inside
`LlamaModel.forward` (cross-attention scoring + top-k at the prune layers); this
file only:
  * builds the `image_index` mask (1 = visual tokens) from `split_sizes`,
  * gates pruning via the `topk` flag (non-zero => HAP on),
  * forwards `image_index / topk / select_layer` down the call chain, and
  * keeps the auto-regressive position_ids / attention_mask consistent with the
    pruned KV cache length on decode steps.
"""

import os
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn

from transformers import AutoConfig, AutoModelForCausalLM, LlamaConfig
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.generation.utils import GenerateOutput
from transformers.cache_utils import Cache, DynamicCache

from .modeling_llama_hap import LlamaModel, LlamaForCausalLM
from ..llava_arch import LlavaMetaModel, LlavaMetaForCausalLM


class LlavaConfig(LlamaConfig):
    # "llava" is a built-in transformers 4.37 model_type; use a custom tag so
    # AutoConfig.register does not clash. Loading still works because we load
    # via LlavaLlamaForCausalLM.config_class (= LlavaConfig) directly.
    model_type = "llava_llama"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(self, **kwargs):
        self.mm_vision_tower = kwargs.pop("mm_vision_tower", None)
        self.mm_vision_select_layer = kwargs.pop("mm_vision_select_layer", -2)
        self.mm_vision_select_feature = kwargs.pop("mm_vision_select_feature", "patch")
        self.mm_use_im_start_end = kwargs.pop("mm_use_im_start_end", False)
        self.mm_use_im_patch_token = kwargs.pop("mm_use_im_patch_token", True)
        self.mm_patch_merge_type = kwargs.pop("mm_patch_merge_type", "flat")
        self.image_aspect_ratio = kwargs.pop("image_aspect_ratio", "square")
        self.image_grid_pinpoints = kwargs.pop("image_grid_pinpoints", None)
        self.image_newline = kwargs.pop("image_newline", None)
        self.tokenizer_model_max_length = kwargs.pop("tokenizer_model_max_length", None)
        self.tokenizer_padding_side = kwargs.pop("tokenizer_padding_side", "right")
        self.mm_projector_type = kwargs.pop("mm_projector_type", "linear")
        self.mm_hidden_size = kwargs.pop("mm_hidden_size", None)
        self.mm_resampler_type = kwargs.pop("mm_resampler_type", None)
        self.tune_mm_mlp_adapter = kwargs.pop("tune_mm_mlp_adapter", False)
        self.tune_mm_vision_resampler = kwargs.pop("tune_mm_vision_resampler", False)
        self.freeze_mm_mlp_adapter = kwargs.pop("freeze_mm_mlp_adapter", False)
        self.freeze_mm_vision_resampler = kwargs.pop("freeze_mm_vision_resampler", False)
        self.use_mm_proj = kwargs.pop("use_mm_proj", True)
        super().__init__(**kwargs)


class LlavaLlamaModel(LlavaMetaModel, LlamaModel):
    config_class = LlavaConfig

    def __init__(self, config: LlamaConfig):
        # HAP reads attention weights (eager) to build cross-attention scores.
        config._attn_implementation = "eager"
        super(LlavaLlamaModel, self).__init__(config)


class LlavaLlamaForCausalLM(LlamaForCausalLM, LlavaMetaForCausalLM):
    config_class = LlavaConfig

    def __init__(self, config):
        super(LlamaForCausalLM, self).__init__(config)
        self.model = LlavaLlamaModel(config)
        self.pretraining_tp = config.pretraining_tp
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_model(self):
        return self.model

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        images: Optional[torch.FloatTensor] = None,
        image_sizes: Optional[List[List[int]]] = None,
        return_dict: Optional[bool] = None,
        image_index: Optional[torch.LongTensor] = None,
        topk: Optional[torch.FloatTensor] = None,
        select_layer: Optional[torch.LongTensor] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:

        # Track how many tokens the model has actually processed. HAP drops
        # visual tokens mid-prefill so the KV cache length (pruned) is smaller
        # than the prefill input length; the auto-regressive loop needs the real
        # count to decide how many NEW tokens each decode step should feed.
        if inputs_embeds is None:
            _mm_result = self.prepare_inputs_labels_for_multimodal(
                input_ids, position_ids, attention_mask, past_key_values, labels, images, image_sizes
            )
            if len(_mm_result) == 7:
                (input_ids, position_ids, attention_mask, past_key_values,
                 inputs_embeds, labels, split_sizes) = _mm_result
            else:
                (input_ids, position_ids, attention_mask, past_key_values,
                 inputs_embeds, labels) = _mm_result
                split_sizes = None

            # Build image_index (1 = visual tokens) from split_sizes when the
            # HAP gate is on but no mask was forwarded (direct forward() path).
            if image_index is None and topk is not None and split_sizes is not None and len(split_sizes) >= 2:
                image_index = torch.ones(inputs_embeds.shape[1], device=inputs_embeds.device, dtype=torch.long)
                image_index[:split_sizes[0]] = 0
                image_index[-split_sizes[1]:] = 0

        if past_key_values is None and inputs_embeds is not None and inputs_embeds.shape[1] > 1:
            # prefill (or a forward that processes a batch of new tokens)
            self._hap_processed = int(inputs_embeds.shape[1])
        elif past_key_values is not None and input_ids is not None:
            # auto-regressive decode step: + number of new tokens fed this step
            self._hap_processed = int(getattr(self, '_hap_processed', 0)) + int(input_ids.shape[1])

        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            image_index=image_index,
            topk=topk,
            select_layer=select_layer,
        )

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, attention_mask=None,
                                      inputs_embeds=None, **kwargs):
        image_index = kwargs.pop("image_index", getattr(self, "_hap_image_index", None))
        topk = kwargs.pop("topk", getattr(self, "_hap_topk", None))
        select_layer = kwargs.pop("select_layer", None)
        if os.environ.get('HAP_DEBUG', '0') == '1':
            try:
                if isinstance(past_key_values, Cache):
                    _pl = past_key_values.seen_tokens
                    _cl = past_key_values.get_seq_length()
                else:
                    _pl = _cl = past_key_values[0][0].shape[2]
                print(f"[pifg] input_ids={tuple(input_ids.shape)} am={None if attention_mask is None else tuple(attention_mask.shape)} "
                      f"past_len={_pl} cache_len={_cl}", flush=True)
            except Exception as _e:
                print(f"[pifg] debug err {_e}", flush=True)

        model_inputs = super().prepare_inputs_for_generation(
            input_ids, past_key_values=past_key_values, attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            image_index=image_index, topk=topk, select_layer=select_layer, **kwargs)

        # HAP in-LLM pruning drops visual tokens inside the model, so the
        # generation loop's prefill attention_mask / position_ids / input_ids no
        # longer line up with the pruned KV cache:
        #   * input_ids: the loop feeds dummy(1)+generated tokens and slices by
        #     cache length (pruned) — we re-slice to the true NEW tokens using
        #     `_hap_processed` (real prefill length + steps done).
        #   * position_ids / attention_mask: rebuild to (cache_len + n_new).
        if past_key_values is not None and topk is not None:
            try:
                if isinstance(past_key_values, Cache):
                    _cache_len = past_key_values.get_seq_length()
                else:
                    _cache_len = past_key_values[0][0].shape[2]
                _proc = getattr(self, '_hap_processed', None)
                _am = model_inputs.get('attention_mask')
                if _proc is not None and _am is not None:
                    n_new = int(_am.shape[-1]) - _proc
                else:
                    n_new = input_ids.shape[-1]
                if os.environ.get('HAP_DEBUG', '0') == '1':
                    print(f"[fix] cache_len={_cache_len} proc={_proc} am={None if _am is None else _am.shape[-1]} "
                          f"n_new={n_new} input_ids={tuple(input_ids.shape)}", flush=True)
                if 0 < n_new < input_ids.shape[-1]:
                    model_inputs['input_ids'] = input_ids[:, -n_new:]
                    model_inputs['inputs_embeds'] = None
                # RoPE positions continue from the REAL processed count (the
                # pruned KV cache is shorter, but positions keep their original
                # global values so the visual tokens stay at their RoPE slots).
                _pos_base = _proc if _proc is not None else _cache_len
                model_inputs['position_ids'] = torch.arange(
                    _pos_base, _pos_base + n_new, device=input_ids.device, dtype=torch.long).unsqueeze(0)
                model_inputs['attention_mask'] = torch.ones(
                    input_ids.shape[0], _cache_len + n_new, dtype=torch.long, device=input_ids.device)
            except Exception as e:
                print(f'[HAP] prepare_inputs_for_generation fix failed: {e}', flush=True)
        return model_inputs

    def generate(
        self,
        inputs: Optional[torch.Tensor] = None,
        images: Optional[torch.Tensor] = None,
        image_sizes: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Union[GenerateOutput, torch.LongTensor]:
        position_ids = kwargs.pop("position_ids", None)
        attention_mask = kwargs.pop("attention_mask", None)
        if "inputs_embeds" in kwargs:
            raise NotImplementedError("`inputs_embeds` is not supported")

        if images is not None:
            (
                inputs,
                position_ids,
                attention_mask,
                _,
                inputs_embeds,
                _,
                *_extra,
            ) = self.prepare_inputs_labels_for_multimodal(
                inputs, position_ids, attention_mask, None, None, images, image_sizes=image_sizes
            )

            # Build image_index (1 = visual tokens) from split_sizes
            # [num_text_before, num_text_after].
            image_index = None
            if len(_extra) > 0:
                split_size = _extra[0]
                if split_size is not None and len(split_size) >= 2:
                    image_index = torch.ones(
                        inputs_embeds.shape[1], device=inputs_embeds.device, dtype=torch.long)
                    image_index[:split_size[0]] = 0
                    image_index[-split_size[1]:] = 0

            # HAP gate: enable in-LLM pruning when the env switch is on and the
            # input has a visual region. `topk` only has to be non-zero here; the
            # real budget is PRUNE_MIN_TOKENS + the paper's (g+1)^2 schedule,
            # evaluated inside LlamaModel.forward.
            topk = None
            if (os.environ.get('HAP_PRUNING', '1') == '1'
                    and image_index is not None and image_index.sum() > 0):
                topk = 64.0

            # stash for prepare_inputs_for_generation fallback
            self._hap_image_index = image_index
            self._hap_topk = topk

            if topk is not None:
                kwargs['image_index'] = image_index
                kwargs['topk'] = topk
                kwargs['select_layer'] = None

            env_max = os.environ.get('MAX_NEW_TOKENS')
            if env_max:
                kwargs['max_new_tokens'] = int(env_max)
        else:
            inputs_embeds = self.get_model().embed_tokens(inputs)
            self._hap_image_index = None
            self._hap_topk = None

        gen_kwargs = dict(inputs_embeds=inputs_embeds)
        if attention_mask is not None:
            gen_kwargs["attention_mask"] = attention_mask
        return super().generate(**gen_kwargs, **kwargs)


AutoConfig.register("llava_llama", LlavaConfig)
AutoModelForCausalLM.register(LlavaConfig, LlavaLlamaForCausalLM)
