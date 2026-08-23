"""
Builder helper: integrate LlamaDynamicvitFlashAttention2 into a loaded model.

Extracted from: SparseVLMs-main/llava/model/builder.py (lines 114-121)

After loading a LlavaLlamaDynamicForCausalLM model (dynamic_sparse=True),
call this function to replace self_attn in each layer with
LlamaDynamicvitFlashAttention2, copying existing weights.

Usage:
    from .builder import inject_flash_attn_into_model
    model = inject_flash_attn_into_model(model, device="cuda")
"""
import torch
import logging

logger = logging.getLogger(__name__)


def inject_flash_attn_into_model(model, num_layers=32, device="cuda"):
    """
    Replace each layer's self_attn with LlamaDynamicvitFlashAttention2
    and copy over existing weights.

    This is the minimal integration: the new flash_attn module gets the
    same QKV projection weights (copied from the existing self_attn).

    Args:
        model: A LlavaLlamaDynamicForCausalLM (or similar) instance.
        num_layers: Number of transformer layers (default 32 for Llama-7B/13B).
        device: Target device.

    Returns:
        model with flash_attn injected.
    """
    from .modeling_sparse_llama import LlamaDynamicvitFlashAttention2

    for i in range(num_layers):
        flash_attn = LlamaDynamicvitFlashAttention2(
            config=model.config, layer_idx=i
        ).half().to(device)

        model.model.layers[i].add_module("flash_attn", flash_attn)

        state_dict = model.model.layers[i].flash_attn.state_dict()
        for key in model.model.layers[i].self_attn.state_dict().keys():
            if key in state_dict.keys():
                state_dict[key] = model.model.layers[i].self_attn.state_dict()[key]

        model.model.layers[i].flash_attn.load_state_dict(state_dict)

    logger.info(f"Injected flash_attn into {num_layers} layers")
    return model
