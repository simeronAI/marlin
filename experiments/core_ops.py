#!/usr/bin/env python3
"""Shared core primitives for the Marlin experimental suite.

Supports:
- ByteDance/Ouro-1.4B (tied embeddings, 24 shared layers x R loops)
- ByteDance/Ouro-2.6B (UNTIED embeddings, 48 shared layers x R loops)
- tomg-group-umd/huginn-0125 (Huginn-3.5B: prelude + 4-layer core x r + coda)
- Multi-Slot Silent Virtual-Prefix KV Commit (M = 1, 4, 6 slots, zero emitted tokens)
- Matched baselines: Native Looped, DiscoLoop (2607.00341), SuffixCommit (Coconut/Soft-Thinking)
- Optional Phase-2 stochastic prompt-token dropout (fairly applied across all 3 methods for zero-aux test)
- Exact arXiv:2612.17704 §5.3 causal cross-query state swap (with & without e1-span masking)
"""
from __future__ import annotations

import ast
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    tmp.replace(path)


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def parse_aliases(val: Any) -> List[str]:
    if val is None:
        return []
    out: List[str] = []

    def _flatten(x: Any) -> None:
        if isinstance(x, (list, tuple, set)):
            for item in x:
                _flatten(item)
        elif x is not None:
            s = str(x).strip()
            if s:
                out.append(s)

    if isinstance(val, (list, tuple, set)):
        _flatten(val)
        return out
    s = str(val).strip()
    if (s.startswith("[") and s.endswith("]")) or (s.startswith("(") and s.endswith(")")):
        try:
            _flatten(ast.literal_eval(s))
            if out:
                return out
        except Exception:
            pass
    return [s] if s else []


def alias_in_text(text: str, aliases: List[str], max_chars: int = 60) -> bool:
    first_line = text.split("\n")[0][:max_chars]
    fl_norm = norm_text(first_line)
    for a in aliases:
        an = norm_text(a)
        if not an:
            continue
        if re.search(r"(?<![a-z0-9])" + re.escape(an) + r"(?![a-z0-9])", fl_norm):
            return True
    return False


def score_strict_and_leak(gen: str, gold_e3: str, bridge_e2: str) -> Tuple[bool, bool, bool]:
    """Exact arXiv:2612.17704 Table 1 scoring."""
    g24 = norm_text(gen[:24])
    gfull = norm_text(gen)
    e3 = norm_text(gold_e3)
    e2 = norm_text(bridge_e2)

    m3_24 = re.search(r"(?<![a-z0-9])" + re.escape(e3) + r"(?![a-z0-9])", g24) if e3 else None
    m3_full = re.search(r"(?<![a-z0-9])" + re.escape(e3) + r"(?![a-z0-9])", gfull) if e3 else None
    m2_full = re.search(r"(?<![a-z0-9])" + re.escape(e2) + r"(?![a-z0-9])", gfull) if e2 else None

    leak = bool(m2_full is not None and (m3_full is None or m2_full.start() < m3_full.start()))
    strict = bool(m3_24 is not None and not leak)
    return strict, leak, bool(m3_full is not None)


def find_subspan_token_indices(tokenizer: Any, prompt: str, sub: str, has_bos: bool = True) -> Optional[Tuple[int, int]]:
    if not sub:
        return None
    idx = prompt.lower().find(sub.lower())
    if idx < 0:
        return None
    prefix_before = prompt[:idx]
    prefix_incl = prompt[: idx + len(sub)]
    tok_before = len(tokenizer.encode(prefix_before, add_special_tokens=False))
    tok_incl = len(tokenizer.encode(prefix_incl, add_special_tokens=False))
    offset = 1 if has_bos else 0
    if tok_incl <= tok_before:
        return None
    return (tok_before + offset, tok_incl + offset)


def make_causal_4d_mask(
    attention_mask_2d: torch.Tensor,
    dtype: torch.dtype,
    extra_key_bias: Optional[torch.Tensor] = None,
    protect_self: bool = True,
    query_len: Optional[int] = None,
) -> torch.Tensor:
    """Build 4D additive float attention mask (B, 1, Q, K) for OuroAttention.

    Supports both full prefill (Q == K) and single-token KV-cached decode (Q == 1, K >= 1).
    """
    B, K = attention_mask_2d.shape
    Q = K if query_len is None else query_len
    device = attention_mask_2d.device
    neg_inf = -1e4

    mask = torch.zeros((B, 1, Q, K), device=device, dtype=dtype)
    if Q == K:
        causal = torch.triu(torch.ones((Q, K), device=device, dtype=torch.bool), diagonal=1)
        mask = mask.masked_fill(causal.unsqueeze(0).unsqueeze(0), neg_inf)

    pad_keys = (attention_mask_2d == 0).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, K)
    mask = mask.masked_fill(pad_keys, neg_inf)

    if extra_key_bias is not None:
        bias = extra_key_bias.to(dtype).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, K)
        if protect_self and Q == K:
            eye = torch.eye(K, device=device, dtype=torch.bool).unsqueeze(0).unsqueeze(0)
            mask = mask + bias.expand(B, 1, Q, K).masked_fill(eye, 0.0)
        else:
            mask = mask + bias

    if Q == K:
        pad_q = attention_mask_2d == 0
        if pad_q.any():
            eye = torch.eye(K, device=device, dtype=torch.bool).unsqueeze(0).unsqueeze(0)
            pad_diag = pad_q.unsqueeze(1).unsqueeze(3) & eye
            mask = mask.masked_fill(pad_diag, 0.0)
    return mask


def soft_decode_topk(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    embed_weight: torch.Tensor,
    k: int = 128,
    tau: float = 1.0,
    match_embed_rms: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable Output-to-Input Manifold Projection Phi_k(h).

    Works identically for TIED (Ouro-1.4B, Huginn-3.5B) AND UNTIED (Ouro-2.6B) embeddings:
      p = softmax(TopK(W_out @ h / tau))
      z = sum_v p_v * E_in[v], smoothly RMS-matched to E_in's native per-token RMS.
    """
    logits = F.linear(hidden.to(lm_head_weight.dtype), lm_head_weight)
    top_vals, top_idx = torch.topk(logits, k=k, dim=-1)
    probs = F.softmax((top_vals / tau).float(), dim=-1).to(embed_weight.dtype)
    top_emb = F.embedding(top_idx, embed_weight)
    z = torch.einsum("...k,...kd->...d", probs, top_emb)
    if match_embed_rms:
        with torch.no_grad():
            ref_rms = embed_weight.detach().float().pow(2).mean(dim=-1).sqrt().mean()
        z_rms = z.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        z = (z.float() * (ref_rms / z_rms)).to(hidden.dtype)
    else:
        z = z.to(hidden.dtype)
    return z, logits


class DiscoLoopGate(nn.Module):
    """Exact DiscoLoop (arXiv:2607.00341 Eq. 4-6 & App. B) token-wise discrete-channel gate."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.w_alpha = nn.Parameter(torch.zeros(hidden_size))
        self.b_alpha = nn.Parameter(torch.tensor(0.0))

    def forward(self, phi_h: torch.Tensor) -> torch.Tensor:
        gate_logits = torch.einsum("bsd,d->bs", phi_h.float(), self.w_alpha.float()) + self.b_alpha.float()
        return torch.sigmoid(gate_logits).to(phi_h.dtype).unsqueeze(-1)


class DifferentiableLoopCache:
    """Minimal 100%-differentiable per-(loop, layer) KV cache compatible with OuroAttention.update()."""

    def __init__(self) -> None:
        self.keys: Dict[int, torch.Tensor] = {}
        self.values: Dict[int, torch.Tensor] = {}

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if layer_idx in self.keys:
            k = torch.cat([self.keys[layer_idx], key_states], dim=-2)
            v = torch.cat([self.values[layer_idx], value_states], dim=-2)
        else:
            k, v = key_states, value_states
        self.keys[layer_idx] = k
        self.values[layer_idx] = v
        return k, v

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.keys[layer_idx].shape[-2] if layer_idx in self.keys else 0


def _run_ouro_layer_chunk(
    layers: nn.ModuleList,
    hidden_states: torch.Tensor,
    mask_4d: torch.Tensor,
    position_ids: torch.Tensor,
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    current_ut: int,
) -> torch.Tensor:
    h = hidden_states
    for layer in layers:
        h = layer(
            h,
            attention_mask=mask_4d,
            position_ids=position_ids,
            past_key_value=None,
            use_cache=False,
            cache_position=None,
            position_embeddings=position_embeddings,
            current_ut=current_ut,
        )
    return h


def run_one_ouro_loop(
    ouro_model: nn.Module,
    hidden_states: torch.Tensor,
    mask_4d: torch.Tensor,
    position_ids: torch.Tensor,
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    current_ut: int,
    past_key_value: Optional[DifferentiableLoopCache] = None,
) -> torch.Tensor:
    h = hidden_states
    use_cache = past_key_value is not None
    layers = ouro_model.layers[: ouro_model.config.num_hidden_layers]
    if not use_cache and torch.is_grad_enabled() and len(layers) > 32:
        # 48-layer Ouro-2.6B: checkpoint in 8-layer chunks (exact same math & recompute FLOPs, 6x less peak VRAM)
        chunk_sz = 8
        for start in range(0, len(layers), chunk_sz):
            h = checkpoint(
                _run_ouro_layer_chunk,
                layers[start : start + chunk_sz],
                h,
                mask_4d,
                position_ids,
                position_embeddings,
                current_ut,
                use_reentrant=False,
            )
        return ouro_model.norm(h)
    for layer in layers:
        h = layer(
            h,
            attention_mask=mask_4d,
            position_ids=position_ids,
            past_key_value=past_key_value,
            use_cache=use_cache,
            cache_position=None,
            position_embeddings=position_embeddings,
            current_ut=current_ut,
        )
    return ouro_model.norm(h)


def run_ouro_loops(
    model: nn.Module,
    inputs_embeds: torch.Tensor,
    attention_mask_2d: torch.Tensor,
    n_loops: int,
    extra_key_bias: Optional[torch.Tensor] = None,
    disco_gate: Optional[DiscoLoopGate] = None,
    disco_topk: int = 128,
    disco_tau: float = 1.0,
    use_ckpt: bool = True,
    return_all_loops: bool = False,
    position_ids: Optional[torch.Tensor] = None,
    past_key_value: Optional[DifferentiableLoopCache] = None,
    phase2_drop_bias: Optional[torch.Tensor] = None,
    phase2_start_loop: int = 2,
) -> Tuple[torch.Tensor, List[torch.Tensor], Dict[str, float]]:
    """Run n_loops of Ouro's shared 24/48 layers on inputs_embeds.

    Supports:
    - Vanilla Ouro recurrence & DiscoLoop (Eq. 4-6)
    - Optional KV cache (DifferentiableLoopCache) for fast O(1)-token multi-slot rollout
    - Optional phase2_drop_bias applied for loops r >= phase2_start_loop (for fair zero-aux dropout controls)
    """
    ouro = model.model
    B, Q, D = inputs_embeds.shape
    device = inputs_embeds.device
    if position_ids is None:
        position_ids = torch.arange(Q, device=device).unsqueeze(0).expand(B, Q)
    position_embeddings = ouro.rotary_emb(inputs_embeds, position_ids)

    mask_4d_base = make_causal_4d_mask(
        attention_mask_2d, dtype=inputs_embeds.dtype, extra_key_bias=extra_key_bias, protect_self=True, query_len=Q
    )
    mask_4d_p2 = (
        make_causal_4d_mask(
            attention_mask_2d,
            dtype=inputs_embeds.dtype,
            extra_key_bias=(phase2_drop_bias if extra_key_bias is None else extra_key_bias + phase2_drop_bias),
            protect_self=True,
            query_len=Q,
        )
        if phase2_drop_bias is not None
        else mask_4d_base
    )

    h = inputs_embeds
    all_h: List[torch.Tensor] = []
    alpha_vals: List[float] = []

    for r in range(n_loops):
        m4d = mask_4d_p2 if r >= phase2_start_loop else mask_4d_base
        if use_ckpt and torch.is_grad_enabled() and past_key_value is None and ouro.config.num_hidden_layers <= 32:
            h = checkpoint(
                run_one_ouro_loop,
                ouro,
                h,
                m4d,
                position_ids,
                position_embeddings,
                r,
                None,
                use_reentrant=False,
            )
        else:
            h = run_one_ouro_loop(ouro, h, m4d, position_ids, position_embeddings, r, past_key_value)

        if return_all_loops:
            all_h.append(h)

        if disco_gate is not None and r < n_loops - 1:
            phi_h, _ = soft_decode_topk(
                h, model.lm_head.weight, ouro.embed_tokens.weight, k=disco_topk, tau=disco_tau, match_embed_rms=False
            )
            phi_normed = ouro.norm(phi_h)
            alpha = disco_gate(phi_h)
            alpha_vals.append(float(alpha.detach().float().mean().item()))
            h = h + alpha * phi_normed

    diag = {"disco_alpha_mean": sum(alpha_vals) / len(alpha_vals)} if alpha_vals else {}
    return h, all_h, diag


def ouro_multislot_phase1(
    model: nn.Module,
    p_ids_list: List[List[int]],
    pad_id: int,
    n_slots: int,
    K1: int = 2,
    topk: int = 128,
    tau: float = 1.0,
    use_ckpt: bool = True,
    extra_prefix_embeds: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run Phase 1 (K1 loops) on prompts and roll out `n_slots` silent latent bridge embeddings.

    Uses LEFT-PADDING so all sequences end at index T_max - 1, allowing exact O(1)-token
    differentiable KV-cached rollout for slots 1..n_slots-1 (identical train vs inference, zero exposure bias!).

    If `extra_prefix_embeds` (B, P_prev, d) is supplied (for multi-hop Phase 2/3!), prepends those
    previously committed virtual bridge slots right after <bos> before running Phase 1!

    Returns:
      z_slots:     (B, n_slots, d) in bfloat16 (RMS-matched to embed_tokens)
      slot_logits: (B, n_slots, V)
      p_embeds_unpadded_list_tensor: NOT returned here — caller embeds original prompts cleanly.
    """
    ouro = model.model
    device = next(model.parameters()).device
    B = len(p_ids_list)
    d = model.config.hidden_size
    p_lens = [len(x) for x in p_ids_list]
    prev_m = extra_prefix_embeds.shape[1] if extra_prefix_embeds is not None else 0
    eff_lens = [l + prev_m for l in p_lens]
    T_max = max(eff_lens)

    # Left-pad into (B, T_max, d)
    p_embeds = torch.zeros((B, T_max, d), device=device, dtype=torch.bfloat16)
    attn_2d = torch.zeros((B, T_max), device=device, dtype=torch.long)
    pos_ids = torch.zeros((B, T_max), device=device, dtype=torch.long)

    for i, ids in enumerate(p_ids_list):
        L_eff = eff_lens[i]
        pad_l = T_max - L_eff
        raw_e = ouro.embed_tokens(torch.tensor(ids, device=device, dtype=torch.long)).to(torch.bfloat16)
        if extra_prefix_embeds is not None:
            comb = torch.cat([raw_e[:1], extra_prefix_embeds[i].to(torch.bfloat16), raw_e[1:]], dim=0)
        else:
            comb = raw_e
        p_embeds[i, pad_l:] = comb
        attn_2d[i, pad_l:] = 1
        pos_ids[i, pad_l:] = torch.arange(L_eff, device=device, dtype=torch.long)

    if n_slots == 1:
        h_p1, _, _ = run_ouro_loops(
            model, p_embeds, attn_2d, n_loops=K1, use_ckpt=use_ckpt, position_ids=pos_ids
        )
        z0, l0 = soft_decode_topk(
            h_p1[:, -1, :], model.lm_head.weight, ouro.embed_tokens.weight, k=topk, tau=tau, match_embed_rms=True
        )
        return z0.unsqueeze(1), l0.unsqueeze(1), h_p1[:, -1, :]

    # For 48-layer Ouro-2.6B during training, checkpointed causal rollout avoids 45+ GiB allocator thrashing
    # while remaining mathematically identical to KV-cached rollout (causal mask isolates earlier positions).
    if use_ckpt and torch.is_grad_enabled() and ouro.config.num_hidden_layers > 32:
        cur_emb = p_embeds
        cur_attn = attn_2d
        cur_pos = pos_ids
        eff_lens_t = torch.tensor(eff_lens, device=device, dtype=torch.long)
        z_list: List[torch.Tensor] = []
        logit_list: List[torch.Tensor] = []
        h_last = None
        for m in range(n_slots):
            hm, _, _ = run_ouro_loops(
                model, cur_emb, cur_attn, n_loops=K1, use_ckpt=True, position_ids=cur_pos
            )
            hl = hm[:, -1, :]
            if m == 0:
                h_last = hl
            zm, lm = soft_decode_topk(
                hl, model.lm_head.weight, ouro.embed_tokens.weight, k=topk, tau=tau, match_embed_rms=True
            )
            z_list.append(zm)
            logit_list.append(lm)
            if m < n_slots - 1:
                cur_emb = torch.cat([cur_emb, zm.unsqueeze(1).to(torch.bfloat16)], dim=1)
                cur_attn = torch.cat([cur_attn, torch.ones((B, 1), device=device, dtype=torch.long)], dim=1)
                cur_pos = torch.cat([cur_pos, (eff_lens_t + m).unsqueeze(1)], dim=1)
        return torch.stack(z_list, dim=1), torch.stack(logit_list, dim=1), h_last

    # Multi-slot (M >= 2) with exact differentiable KV cache!
    # Step 0: full prompt pass (T_max tokens) populates cache
    kv_cache = DifferentiableLoopCache()
    h0, _, _ = run_ouro_loops(
        model,
        p_embeds,
        attn_2d,
        n_loops=K1,
        use_ckpt=False,  # KV cache requires direct pass (T_max ~ 45, fits easily on 48GB L40S!)
        position_ids=pos_ids,
        past_key_value=kv_cache,
    )
    h_last = h0[:, -1, :]
    z0, l0 = soft_decode_topk(
        h_last, model.lm_head.weight, ouro.embed_tokens.weight, k=topk, tau=tau, match_embed_rms=True
    )
    z_list = [z0]
    logit_list = [l0]

    # Steps 1..n_slots-1: single-token O(1) rollout attending to cached prompt + prior z slots!
    cur_attn = attn_2d
    eff_lens_t = torch.tensor(eff_lens, device=device, dtype=torch.long)
    for m in range(1, n_slots):
        cur_attn = torch.cat([cur_attn, torch.ones((B, 1), device=device, dtype=torch.long)], dim=1)
        cur_pos = (eff_lens_t + (m - 1)).unsqueeze(1)  # (B, 1)
        step_in = z_list[-1].unsqueeze(1).to(torch.bfloat16)  # (B, 1, d)
        hm, _, _ = run_ouro_loops(
            model,
            step_in,
            cur_attn,
            n_loops=K1,
            use_ckpt=False,
            position_ids=cur_pos,
            past_key_value=kv_cache,
        )
        zm, lm = soft_decode_topk(
            hm[:, 0, :], model.lm_head.weight, ouro.embed_tokens.weight, k=topk, tau=tau, match_embed_rms=True
        )
        z_list.append(zm)
        logit_list.append(lm)

    return torch.stack(z_list, dim=1), torch.stack(logit_list, dim=1), h_last


# ==============================================================================
# HUGINN-3.5B (RavenForCausalLM) CLEAN PRIMITIVES (Prelude + Core x r + Coda)
# ==============================================================================

def huginn_forward_embeds(
    model: nn.Module,
    raw_embeds: torch.Tensor,
    num_steps: Tuple[int, int] = (4, 4),
) -> torch.Tensor:
    """Run Huginn-3.5B (RavenForCausalLM) on raw (unscaled) wte embeddings (B, S, d).

    Note: Huginn multiplies `input_embeds * self.emb_scale` internally and uses strict
    right-padded is_causal=True attention (zero padding leakage to real prefix tokens!).
    Returns post-coda, post-ln_f hidden states (B, S, d) ready for model.lm_head().
    """
    cache_pos = torch.arange(raw_embeds.shape[1], device=raw_embeds.device, dtype=torch.long)
    out = model(
        input_ids=None,
        input_embeds=raw_embeds,
        cache_position=cache_pos,
        num_steps=num_steps,
        use_cache=False,
        output_details={"return_logits": False, "return_latents": False, "return_head": True, "return_stats": False},
    )
    return out.hidden_states


def huginn_multislot_phase1(
    model: nn.Module,
    p_ids_list: List[List[int]],
    n_slots: int = 4,
    num_steps_p1: Tuple[int, int] = (4, 4),
    topk: int = 128,
    tau: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run Huginn-3.5B Phase 1 (r1 = sum(num_steps_p1) core loops + coda) right-padded,
    rolling out `n_slots` silent latent bridge embeddings mapped back onto wte.weight.
    """
    device = next(model.parameters()).device
    wte = model.transformer.wte.weight
    lm_head_w = model.lm_head.weight
    B = len(p_ids_list)
    d = wte.shape[1]
    p_lens = [len(x) for x in p_ids_list]
    idx_b = torch.arange(B, device=device)

    # Start with raw right-padded embeddings of prompts
    seq_list = [F.embedding(torch.tensor(ids, device=device, dtype=torch.long), wte).to(torch.bfloat16) for ids in p_ids_list]
    z_list: List[torch.Tensor] = []
    logit_list: List[torch.Tensor] = []

    for m in range(n_slots):
        max_len = max(s.shape[0] for s in seq_list)
        padded = torch.zeros((B, max_len, d), device=device, dtype=torch.bfloat16)
        last_pos = []
        for i, s in enumerate(seq_list):
            padded[i, : s.shape[0]] = s
            last_pos.append(s.shape[0] - 1)
        h = huginn_forward_embeds(model, padded, num_steps=num_steps_p1)
        h_last = h[idx_b, torch.tensor(last_pos, device=device, dtype=torch.long)]
        zm, lm = soft_decode_topk(h_last, lm_head_w, wte, k=topk, tau=tau, match_embed_rms=True)
        z_list.append(zm)
        logit_list.append(lm)
        if m < n_slots - 1:
            seq_list = [torch.cat([seq_list[i], zm[i : i + 1].to(torch.bfloat16)], dim=0) for i in range(B)]

    return torch.stack(z_list, dim=1), torch.stack(logit_list, dim=1)
