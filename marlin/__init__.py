"""Marlin: Parameter-Free Recurrent KV Memory for Looped Language Models.

Reference PyTorch primitives from:
  "Marlin: Recurrent KV Memory for Looped Language Models"
  Konstantinos Sarantinos & Gregory Sarantinos (arXiv:2612.39723)
"""
from .projection import soft_decode_slots, soft_decode_topk, soft_decode_topk_module
from .prefix_kv import (
    DifferentiableLoopCache,
    find_subspan_token_indices,
    inject_virtual_prefix,
    make_causal_4d_mask,
    overwrite_register_slots,
)

__all__ = [
    "DifferentiableLoopCache",
    "find_subspan_token_indices",
    "inject_virtual_prefix",
    "make_causal_4d_mask",
    "overwrite_register_slots",
    "soft_decode_slots",
    "soft_decode_topk",
    "soft_decode_topk_module",
]
