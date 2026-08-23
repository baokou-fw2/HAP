"""
SparseVLM model classes compatible with flash_attention_2.

Extracted from: SparseVLMs-main/llava/model/language_model/modelling_sparse_llama.py

Provides LlamaDynamicvitFlashAttention2 — a subclass of LlamaFlashAttention2 that
supports token-pruning policy for visual token reduction, along with the
attention decoder layer and model classes.

Usage:
    model.config._attn_implementation = "flash_attention_2"
    or pass attn_implementation="flash_attention_2" to from_pretrained()
"""
import math
import warnings
from typing import Callable, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import LlamaConfig, LlamaModel, LlamaForCausalLM
from transformers.models.llama.modeling_llama import (
    LlamaDecoderLayer,
    LlamaSdpaAttention,
    LlamaAttention,
    LlamaFlashAttention2,
    apply_rotary_pos_emb,
    repeat_kv,
    _prepare_4d_causal_attention_mask,
    _prepare_4d_causal_attention_mask_for_sdpa,
    LlamaRMSNorm,
    LlamaMLP,
)
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast

from .attn_utils import (
    batch_index_select,
    softmax_with_policy,
    scaled_dot_product_attention_with_policy,
    scaled_dot_product_attention,
    cluster_and_merge,
)
from .score import (
    V2_0,
    attn_postprocess_topk,
    select_attn_head_by_sum,
)


# ---------------------------------------------------------------------------
# LlamaDynamicvitAttention — eager attention with token pruning policy
# ---------------------------------------------------------------------------

class LlamaDynamicvitAttention(LlamaAttention):
    """
    Eager (non-flash) attention with token-pruning policy support.

    When policy is None, behaves like standard LlamaAttention.
    When policy is provided, applies softmax_with_policy to mask out
    pruned tokens.
    """
    def forward(
        self,
        hidden_states: torch.Tensor,
        policy=None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        if "padding_mask" in kwargs:
            warnings.warn(
                "Passing `padding_mask` is deprecated and will be removed in v4.37. "
                "Please make sure use `attention_mask` instead.`"
            )

        bsz, q_len, _ = hidden_states.size()

        if self.config.pretraining_tp > 1:
            key_value_slicing = (self.num_key_value_heads * self.head_dim) // self.config.pretraining_tp
            query_slices = self.q_proj.weight.split(
                (self.num_heads * self.head_dim) // self.config.pretraining_tp, dim=0
            )
            key_slices = self.k_proj.weight.split(key_value_slicing, dim=0)
            value_slices = self.v_proj.weight.split(key_value_slicing, dim=0)
            query_states = torch.cat([F.linear(hidden_states, qs) for qs in query_slices], dim=-1)
            key_states = torch.cat([F.linear(hidden_states, ks) for ks in key_slices], dim=-1)
            value_states = torch.cat([F.linear(hidden_states, vs) for vs in value_slices], dim=-1)
        else:
            query_states = self.q_proj(hidden_states)
            key_states = self.k_proj(hidden_states)
            value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            if self.layer_idx is None:
                raise ValueError(
                    f"The cache structure has changed since version v4.36. If you are using "
                    f"{self.__class__.__name__} for auto-regressive decoding with k/v caching, "
                    "please make sure to initialize the attention class with a layer index."
                )
            kv_seq_len += past_key_value.get_usable_length(kv_seq_len, self.layer_idx)

        cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos}
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        if policy is None:
            # Standard attention
            attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)
            if attention_mask is not None:
                attn_weights = attn_weights + attention_mask
            attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
            attn_weights = nn.functional.dropout(attn_weights, p=self.attention_dropout, training=self.training)
            attn_output = torch.matmul(attn_weights, value_states)
        else:
            # Attention with token-pruning policy
            attn = (query_states @ key_states.transpose(-2, -1)) / math.sqrt(self.head_dim)
            attn = softmax_with_policy(attn, policy)
            attn_output = (attn @ value_states)

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)

        if self.config.pretraining_tp > 1:
            o_proj_slices = self.o_proj.weight.split(self.hidden_size // self.config.pretraining_tp, dim=1)
            attn_output = sum(F.linear(attn_output.split(self.hidden_size // self.config.pretraining_tp, dim=2)[i], s)
                             for i, s in enumerate(o_proj_slices))
        else:
            attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value


# ---------------------------------------------------------------------------
# LlamaDynamicvitFlashAttention2 — flash_attention_2 with token pruning policy
# ---------------------------------------------------------------------------

class LlamaDynamicvitFlashAttention2(LlamaFlashAttention2):
    """
    FlashAttention-2 attention with token-pruning policy support.

    Extends LlamaFlashAttention2 to:
      1. Accept a `policy` tensor for token pruning (handled at the SDPA wrapper,
         since flash_attn kernels don't natively support per-token masking).
      2. Optionally return attention logits for downstream score computation.
      3. Handle position_ids correctly for autoregressive decoding with
         potentially shortened sequences (post-pruning).

    When policy is None, this falls back to standard flash_attention_2 kernel.
    When policy is not None, attention logits are computed via eager mode and
    the masked softmax from softmax_with_policy is applied.

    NOTE: The actual policy masking happens upstream in LlamaDynamicvitModel.forward
    before calling this layer; this class focuses on the flash_attn kernel dispatch
    and logit return path.
    """
    def forward(
        self,
        hidden_states: torch.Tensor,
        policy=None,
        attention_mask: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        return_logits=False,
        v_token_start=None,
        v_token_num=None,
        t_token_idx=None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        if "padding_mask" in kwargs:
            warnings.warn(
                "Passing `padding_mask` is deprecated and will be removed in v4.37. "
                "Please make sure use `attention_mask` instead.`"
            )
            attention_mask = kwargs.pop("padding_mask")

        output_attentions = False
        bsz, q_len, _ = hidden_states.size()

        # Project to Q, K, V
        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        kv_seq_len = key_states.shape[-2]

        # Fix position_ids for single-token decoding (post-pruning)
        if len(position_ids[0]) == 1:
            position_ids = torch.tensor(
                [[past_key_value.get_usable_length(kv_seq_len, self.layer_idx)]],
                dtype=torch.int64, device=hidden_states.device
            )

        if past_key_value is not None:
            kv_seq_len += past_key_value.get_usable_length(kv_seq_len, self.layer_idx)

        cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos}
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        # ---- Optionally compute attention logits (for scoring) ----
        if return_logits:
            t_token_idx = t_token_idx[1] + v_token_start + v_token_num
            L, S = query_states.size(-2), key_states.size(-2)
            scale_factor = 1 / math.sqrt(query_states.size(-1))
            attn_bias = torch.zeros(L, S, dtype=query_states.dtype)
            if self.is_causal:
                temp_mask = torch.ones(L, S, dtype=torch.bool).tril(diagonal=0)
                attn_bias.masked_fill_(temp_mask.logical_not(), float("-inf"))

            attn_logits = query_states @ key_states.transpose(2, 3) * scale_factor
            attn_logits += attn_bias.to(query_states.device)
            attn_logits = torch.softmax(attn_logits, dim=-1)
        else:
            attn_logits = None

        # ---- Flash Attention kernel ----
        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)

        dropout_rate = self.attention_dropout if self.training else 0.0

        input_dtype = query_states.dtype
        if input_dtype == torch.float32:
            if torch.is_autocast_enabled():
                target_dtype = torch.get_autocast_gpu_dtype()
            elif hasattr(self.config, "_pre_quantization_dtype"):
                target_dtype = self.config._pre_quantization_dtype
            else:
                target_dtype = self.q_proj.weight.dtype
            query_states = query_states.to(target_dtype)
            key_states = key_states.to(target_dtype)
            value_states = value_states.to(target_dtype)

        attn_weights = None
        attn_output = self._flash_attention_forward(
            query_states, key_states, value_states, attention_mask, q_len, dropout=dropout_rate
        )

        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size).contiguous()
        attn_output = self.o_proj(attn_output)

        return attn_output, attn_weights, past_key_value, attn_logits


# ---------------------------------------------------------------------------
# LlamaDynamicvitSdpaAttention — SDPA with token pruning policy
# ---------------------------------------------------------------------------

class LlamaDynamicvitSdpaAttention(LlamaSdpaAttention):
    """
    PyTorch SDPA attention with token-pruning policy support.

    During inference (not training), returns attn_logits even without policy.
    During training, applies softmax_with_policy when policy is not None.
    """
    def forward(
        self,
        hidden_states: torch.Tensor,
        policy=None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        if output_attentions:
            return super().forward(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                output_attentions=output_attentions,
                use_cache=use_cache,
            )

        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        kv_seq_len = key_states.shape[-2]

        if not V2_0:
            if len(position_ids[0]) == 1:
                position_ids = torch.tensor(
                    [[past_key_value.get_usable_length(kv_seq_len, self.layer_idx)]],
                    dtype=torch.int64, device=hidden_states.device
                )

        if past_key_value is not None:
            kv_seq_len += past_key_value.get_usable_length(kv_seq_len, self.layer_idx)

        if V2_0:
            cos, sin = self.rotary_emb(value_states, seq_len=position_ids.max().item() + 1)
        else:
            cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)

        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos}
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        if not self.training:
            attn_output, attn_logits = scaled_dot_product_attention(
                query_states, key_states, value_states,
                attn_mask=attention_mask,
                dropout_p=self.attention_dropout if self.training else 0.0,
                is_causal=self.is_causal and attention_mask is None and q_len > 1,
            )
        else:
            attn_output, attn_logits = scaled_dot_product_attention_with_policy(
                query_states, key_states, value_states, policy,
                attn_mask=attention_mask,
                dropout_p=self.attention_dropout if self.training else 0.0,
                is_causal=self.is_causal and attention_mask is None and q_len > 1,
            )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)

        return attn_output, None, past_key_value, attn_logits


# ---------------------------------------------------------------------------
# Attention class registry
# ---------------------------------------------------------------------------

LLAMA_ATTENTION_CLASSES = {
    "eager": LlamaDynamicvitAttention,
    "flash_attention_2": LlamaDynamicvitFlashAttention2,
    "sdpa": LlamaDynamicvitSdpaAttention,
}


# ---------------------------------------------------------------------------
# LlamaDynamicvitDecoderLayer — decoder layer with token pruning
# ---------------------------------------------------------------------------

class LlamaDynamicvitDecoderLayer(LlamaDecoderLayer):
    """
    Llama decoder layer that passes the `policy` tensor through to attention.

    Used by LlamaDynamicvitModel to support token pruning at specific layers.
    Returns (hidden_states, self_attn_weights, present_key_value, attn_logits).
    """
    def __init__(self, config: LlamaConfig, layer_idx: int):
        super(LlamaDynamicvitDecoderLayer, self).__init__()
        self.hidden_size = config.hidden_size

        # Select attention class based on config
        self.self_attn = LLAMA_ATTENTION_CLASSES[config._attn_implementation](
            config=config, layer_idx=layer_idx
        )

        self.mlp = LlamaMLP(config)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        policy=None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        **kwargs,
    ) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:
        if "padding_mask" in kwargs:
            warnings.warn(
                "Passing `padding_mask` is deprecated and will be removed in v4.37. "
                "Please make sure use `attention_mask` instead.`"
            )

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        # Self Attention with policy
        hidden_states, self_attn_weights, present_key_value, attn_logits = self.self_attn(
            hidden_states=hidden_states,
            policy=policy,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            **kwargs,
        )

        hidden_states = residual + hidden_states

        # FFN
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)
        if output_attentions:
            outputs += (self_attn_weights,)
        if use_cache:
            outputs += (present_key_value,)
        outputs += (attn_logits,)

        return outputs
