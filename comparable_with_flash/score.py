"""
Token scoring and selection logic from SparseVLM, compatible with flash_attention_2.

Extracted from: SparseVLMs-main/llava/model/language_model/score.py

Provides:
  - attn_postprocess_topk: rank visual tokens by text-visual attention
  - select_attn_head_by_sum: keep top half heads with highest text→visual attention sum
  - SparseVLM+ V2_0 constants: retention thresholds per pruning layer
"""
import os
import torch

VERSION = os.getenv("USE_VERSION", "1_0")
V2_0 = VERSION == "2_0"

RETAIN_TOKN = int(os.getenv("RETAIN_TOKN", "192"))

# Layer index → pruning loc index
layer_dict = {2: 0, 6: 1, 15: 2}

# [layer_0, layer_1, layer_2] retention per RETAIN_TOKN budget
sparse_token_list_192 = [300, 200, 110] if not V2_0 else [300, 200, 118]
sparse_token_list_128 = [303, 110, 36] if not V2_0 else [238, 108, 60]
sparse_token_list_96 = [238, 48, 26] if not V2_0 else [246, 54, 28]
sparse_token_list_64 = [66, 30, 17] if not V2_0 else [66, 34, 20]

sparse_token_dict = {
    192: sparse_token_list_192,
    128: sparse_token_list_128,
    96: sparse_token_list_96,
    64: sparse_token_list_64,
}


def attn_postprocess_topk(self_attn_weights, v_token_start, v_token_num,
                          text_token_start, t_token_idx, layer_idx):
    """
    Rank visual tokens by their mean attention to text tokens and return a binary mask.

    This is the core pruning decision: which visual tokens to keep.

    Args:
        self_attn_weights: (B, H, L, L) attention probabilities
        v_token_start: start index of visual tokens
        v_token_num: number of visual tokens
        text_token_start: start index of text tokens
        t_token_idx: text token indices (tuple from torch.where)
        layer_idx: current layer index (used for retention budget lookup)

    Returns:
        mask: (B, L_v) boolean — True = keep this visual token
        s_flag: bool — whether merge is needed (True if any token is pruned)
        relation_vis_text: (B, L_v) attention scores before masking
    """
    self_attn_weights = self_attn_weights.mean(1)  # (B, L, L) average over heads

    t_token_idx = t_token_idx[1] + text_token_start
    relation_vis_text = self_attn_weights[:, t_token_idx, v_token_start: v_token_start + v_token_num]
    relation_vis_text = relation_vis_text.mean(1)  # (B, L_v)

    s_flag = True  # controls whether token merge is needed
    sparse_token_list = sparse_token_dict[RETAIN_TOKN]

    if v_token_num != 0:
        mask = torch.zeros_like(relation_vis_text, dtype=bool)
        _, indices = torch.topk(
            relation_vis_text,
            min(sparse_token_list[layer_dict[layer_idx]], v_token_num - 1),
            dim=1
        )
        mask[0][indices] = 1
    else:
        mask = torch.ones_like(relation_vis_text, dtype=bool)
        s_flag = False

    return mask, s_flag, relation_vis_text


def select_attn_head_by_sum(self_attn_weights, t_token_idx, v_token_start, text_token_start):
    """
    SparseVLM+ V2.0: Select top half attention heads by total text→visual attention sum.

    Args:
        self_attn_weights: (B, H, L, L)
        t_token_idx: text token indices (from torch.where tuple)
        v_token_start: start of visual tokens
        text_token_start: start of text tokens
    Returns:
        Filtered attention weights with only the selected heads: (B, H/2, L, L)
    """
    # (H, n_text, n_vis)
    each_head_text_to_visual_attn = self_attn_weights[0][
        :, t_token_idx, v_token_start:text_token_start
    ]
    # (H,) — sum over text × visual dimensions
    sum_attn_per_head = each_head_text_to_visual_attn.sum((1, 2))
    select_attn_head_idx = sum_attn_per_head.topk(self_attn_weights.size(1) // 2)[1]

    return self_attn_weights[:, select_attn_head_idx, :, :][:, :, :]
