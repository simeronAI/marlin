"""Phase 1: Differentiable Output-to-Input Manifold Projection (Phi_k).

Maps an intermediate looped hidden state h out of the model's output logit space
(W_out) back onto the input token embedding manifold (E_in), optionally matching
the native per-token RMS of E_in. Adds zero architectural parameters and supports
tied, untied, and custom scaled heads (such as NVIDIA DoryLMHead).
"""
from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


def _rms_match_to_embeddings(
    z_fp32: torch.Tensor,
    embed_weight: torch.Tensor,
    target_dtype: torch.dtype,
    ref_rms: Optional[Union[float, torch.Tensor]] = None,
) -> torch.Tensor:
    """Scale z_fp32 so its per-token RMS matches the mean token RMS of embed_weight.

    Clamps variance before sqrt so zero vectors never produce NaN gradients.
    """
    if ref_rms is None:
        with torch.no_grad():
            ref = embed_weight.detach().float().pow(2).mean(dim=-1).clamp_min(1e-12).sqrt().mean()
    elif isinstance(ref_rms, torch.Tensor):
        ref = ref_rms.detach().float()
    else:
        ref = torch.tensor(float(ref_rms), dtype=torch.float32)

    ref = ref.to(device=z_fp32.device, dtype=torch.float32)
    z_rms = z_fp32.pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
    return (z_fp32 * (ref / z_rms)).to(target_dtype)


def _validate_topk_args(k: int, tau: float) -> None:
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if tau <= 0.0:
        raise ValueError(f"tau must be positive, got {tau}")


def _project_from_logits(
    logits_fp32: torch.Tensor,
    embed_weight: torch.Tensor,
    target_dtype: torch.dtype,
    target_device: torch.device,
    k: int,
    tau: float,
    match_embed_rms: bool,
    ref_rms: Optional[Union[float, torch.Tensor]],
) -> torch.Tensor:
    k_eff = min(k, logits_fp32.shape[-1])
    top_vals, top_idx = torch.topk(logits_fp32, k=k_eff, dim=-1)
    probs = F.softmax(top_vals / float(tau), dim=-1)
    emb_idx = top_idx.to(device=embed_weight.device)
    top_emb = F.embedding(emb_idx, embed_weight).float().to(device=target_device)
    z_fp32 = torch.einsum("...k,...kd->...d", probs.to(device=target_device), top_emb)
    if match_embed_rms:
        return _rms_match_to_embeddings(z_fp32, embed_weight, target_dtype, ref_rms=ref_rms)
    return z_fp32.to(target_dtype)


def soft_decode_topk(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    embed_weight: torch.Tensor,
    k: int = 128,
    tau: float = 1.0,
    match_embed_rms: bool = True,
    ref_rms: Optional[Union[float, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable top-k projection from output logits onto E_in.

    Args:
        hidden: Intermediate post-norm hidden states of shape (..., D).
        lm_head_weight: Output projection matrix W_out of shape (V, D).
        embed_weight: Input embedding matrix E_in of shape (V, D).
        k: Top-k vocabulary support (paper default: 128).
        tau: Positive softmax temperature (paper default: 1.0).
        match_embed_rms: If True, match per-token RMS to E_in's mean token RMS.
        ref_rms: Optional precomputed scalar mean RMS of embed_weight to avoid
            recomputing across the full vocabulary on every step.

    Returns:
        z: Projected input-manifold embeddings of shape (..., D) on hidden's device/dtype.
        logits: Full vocabulary logits of shape (..., V) in float32.
    """
    _validate_topk_args(k, tau)
    h_in = hidden.to(device=lm_head_weight.device, dtype=lm_head_weight.dtype)
    logits = F.linear(h_in, lm_head_weight).float()
    z = _project_from_logits(
        logits,
        embed_weight=embed_weight,
        target_dtype=hidden.dtype,
        target_device=hidden.device,
        k=k,
        tau=tau,
        match_embed_rms=match_embed_rms,
        ref_rms=ref_rms,
    )
    return z, logits.to(device=hidden.device)


def soft_decode_topk_module(
    hidden: torch.Tensor,
    lm_head: nn.Module,
    embed_weight: torch.Tensor,
    k: int = 128,
    tau: float = 1.0,
    match_embed_rms: bool = True,
    ref_rms: Optional[Union[float, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable top-k projection using a custom lm_head module.

    Preserves architecture-specific output transformations such as NVIDIA
    Dory1.0-4B's learned per-vocabulary nGPT logit scaling (DoryLMHead), and
    avoids truncating inputs when lm_head holds quantized integer weights.
    """
    _validate_topk_args(k, tau)
    head_param = getattr(lm_head, "weight", None)
    if isinstance(lm_head, nn.Module):
        if not isinstance(head_param, torch.Tensor):
            head_param = next(lm_head.parameters(), None)
        if not isinstance(head_param, torch.Tensor):
            head_param = next(lm_head.buffers(), None)
    if isinstance(head_param, torch.Tensor):
        head_device = head_param.device
        head_dtype = head_param.dtype if head_param.is_floating_point() else hidden.dtype
    else:
        head_device = hidden.device
        head_dtype = hidden.dtype

    logits = lm_head(hidden.to(device=head_device, dtype=head_dtype)).float()
    z = _project_from_logits(
        logits,
        embed_weight=embed_weight,
        target_dtype=hidden.dtype,
        target_device=hidden.device,
        k=k,
        tau=tau,
        match_embed_rms=match_embed_rms,
        ref_rms=ref_rms,
    )
    return z, logits.to(device=hidden.device)


def soft_decode_slots(
    hidden: torch.Tensor,
    lm_head: Union[torch.Tensor, nn.Module],
    embed_weight: torch.Tensor,
    k: int = 128,
    tau: float = 1.0,
    match_embed_rms: bool = True,
    ref_rms: Optional[Union[float, torch.Tensor]] = None,
    *,
    chunk_size: int = 32,
) -> torch.Tensor:
    """Project (..., D) hidden states to memory slots without keeping full logits.

    Process at most chunk_size positions per call. The head must act independently
    on each row of a 2D input. Pass its weight for a bias-free linear projection,
    or the module itself to preserve custom scaling and quantization.
    """
    _validate_topk_args(k, tau)
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    # Compute the reference once for all chunks, bounding the FP32 conversion too.
    if match_embed_rms and ref_rms is None:
        total = embed_weight.new_zeros((), dtype=torch.float32)
        for block in embed_weight.detach().split(4096):
            total += block.float().square().mean(dim=-1).clamp_min(1e-12).sqrt().sum()
        ref_rms = total / embed_weight.size(0)

    # Keep the whole vocabulary for each position. Merging separate top-k lists
    # can change which tokens are selected when low-precision scores tie.
    project = soft_decode_topk if isinstance(lm_head, torch.Tensor) else soft_decode_topk_module
    slots = [
        project(rows, lm_head, embed_weight, k, tau, match_embed_rms, ref_rms)[0]
        for rows in hidden.reshape(-1, hidden.size(-1)).split(chunk_size)
    ]
    return torch.cat(slots, dim=0).reshape(*hidden.shape[:-1], embed_weight.size(-1))
