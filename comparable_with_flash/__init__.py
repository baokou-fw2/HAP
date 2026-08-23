"""
SparseVLM flash_attention_2 compatible modules.

Extracted from SparseVLMs-main/llava/model/language_model/ and llava/train/.

Files:
  - modeling_sparse_llama.py: LlamaDynamicvitFlashAttention2, LlamaDynamicvitSdpaAttention,
    LlamaDynamicvitAttention, LlamaDynamicvitDecoderLayer
  - attn_utils.py: softmax_with_policy, scaled_dot_product_attention*,
    batch_index_select, cluster_and_merge
  - score.py: attn_postprocess_topk, select_attn_head_by_sum, retention budgets
  - llama_flash_attn_monkey_patch.py: monkey-patch for standard LlamaAttention
  - builder.py: inject_flash_attn_into_model helper

Usage:
    from hap.comparable_with_flash import (
        LlamaDynamicvitFlashAttention2,
        LlamaDynamicvitSdpaAttention,
        LlamaDynamicvitDecoderLayer,
        inject_flash_attn_into_model,
        softmax_with_policy,
        attn_postprocess_topk,
    )
"""

from .modeling_sparse_llama import (
    LlamaDynamicvitAttention,
    LlamaDynamicvitFlashAttention2,
    LlamaDynamicvitSdpaAttention,
    LlamaDynamicvitDecoderLayer,
    LLAMA_ATTENTION_CLASSES,
)

from .attn_utils import (
    softmax_with_policy,
    scaled_dot_product_attention,
    scaled_dot_product_attention_with_policy,
    batch_index_select,
    cluster_and_merge,
)

from .score import (
    attn_postprocess_topk,
    select_attn_head_by_sum,
    V2_0,
    RETAIN_TOKN,
)

from .llama_flash_attn_monkey_patch import (
    replace_llama_attn_with_flash_attn,
)

from .builder import (
    inject_flash_attn_into_model,
)
