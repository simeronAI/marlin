"""Phase 2: Virtual Prefix KV Memory Injection, O(1) Register Overwrite, and Masks.

Writes Phase-1 manifold-projected latent slots z_{1:M} immediately after BOS:
    X_tilde = [BOS, z_1, ..., z_M, x_2, ..., x_T]
so subsequent loops attend to dedicated KV memory slots without emitting
chain-of-thought tokens or adding architectural parameters.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, Optional, Tuple, Union

import torch


def inject_virtual_prefix(
    prompt_embeds: torch.Tensor,
    memory_slots: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    bos_count: int = 1,
    padding_side: str = "right",
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Insert virtual memory slots immediately after the leading BOS token(s).

    Args:
        prompt_embeds: Prompt token embeddings of shape (B, T, D).
        memory_slots: Phase-1 projected embeddings z_{1:M} of shape (B, M, D).
        attention_mask: Optional 2D mask of shape (B, T) with 1 for real tokens, 0 for pad.
        bos_count: Non-negative number of leading BOS/sink tokens kept before the slots.
        padding_side: "right" (standard causal prefill) or "left" (batched rollout).

    Returns:
        combined_embeds: Tensor of shape (B, T + M, D).
        combined_mask: Updated 2D mask of shape (B, T + M) if attention_mask was provided.
    """
    if padding_side not in ("right", "left"):
        raise ValueError(f"padding_side must be 'right' or 'left', got {padding_side!r}")
    if prompt_embeds.ndim != 3 or memory_slots.ndim != 3:
        raise ValueError("prompt_embeds and memory_slots must be 3D tensors (B, L, D)")

    B, T, D = prompt_embeds.shape
    if memory_slots.shape[0] != B or memory_slots.shape[2] != D:
        raise ValueError(
            f"Shape mismatch: prompt_embeds={tuple(prompt_embeds.shape)} vs memory_slots={tuple(memory_slots.shape)}"
        )
    if bos_count < 0 or bos_count > T:
        raise ValueError(f"bos_count must be in [0, {T}], got {bos_count}")
    if attention_mask is not None and attention_mask.shape != (B, T):
        raise ValueError(f"attention_mask shape {tuple(attention_mask.shape)} != ({B}, {T})")

    M = memory_slots.shape[1]
    device = prompt_embeds.device
    slots = memory_slots.to(dtype=prompt_embeds.dtype, device=device)
    if attention_mask is not None:
        attention_mask = attention_mask.to(device=device)

    if padding_side == "right" or attention_mask is None:
        combined = torch.cat(
            [prompt_embeds[:, :bos_count, :], slots, prompt_embeds[:, bos_count:, :]],
            dim=1,
        )
        if attention_mask is None:
            return combined, None
        has_tokens = attention_mask.any(dim=1, keepdim=True)
        slot_mask = has_tokens.to(dtype=attention_mask.dtype).expand(B, M)
        new_mask = torch.cat(
            [attention_mask[:, :bos_count], slot_mask, attention_mask[:, bos_count:]],
            dim=1,
        )
        return combined, new_mask

    if T == 0:
        combined = torch.zeros((B, M, D), device=device, dtype=prompt_embeds.dtype)
        new_mask = torch.zeros((B, M), device=device, dtype=attention_mask.dtype)
        return combined, new_mask

    # Vectorized left-padding insertion (zero host-device syncs, preserves interior/trailing zeros,
    # and keeps all-padding rows masked as 0 without fabricating active tokens).
    has_tokens = attention_mask.any(dim=1)  # (B,)
    # Index of first non-zero token per row (0 for all-pad rows, masked out below)
    first_valid = attention_mask.ne(0).to(torch.long).argmax(dim=1)  # (B,)
    # Split point in original coordinates: right after first_valid + bos_count
    split_orig = (first_valid + bos_count).clamp(max=T)  # (B,)

    # Output coordinates j in [0, T + M - 1]:
    #   - If j < first_valid: leading pad (stays 0)
    #   - If first_valid <= j < split_orig: BOS tokens -> prompt_embeds[j] (shifted left by 0? Wait:
    #     in a left-padded tensor of length T + M, a valid sequence of length L = T - first_valid
    #     becomes length L + M starting at index (T + M) - (L + M) = first_valid!)
    #   - If split_orig <= j < split_orig + M: memory_slots[j - split_orig]
    #   - If j >= split_orig + M: prompt_embeds[j - M]
    pos = torch.arange(T + M, device=device).unsqueeze(0).expand(B, T + M)  # (B, T + M)
    fv = first_valid.unsqueeze(1)
    sp = split_orig.unsqueeze(1)
    active = has_tokens.unsqueeze(1)

    is_bos = active & (pos >= fv) & (pos < sp)
    is_slot = active & (pos >= sp) & (pos < sp + M)
    is_tail = active & (pos >= sp + M)

    bos_idx = pos.clamp(0, T - 1)
    tail_idx = (pos - M).clamp(0, T - 1)
    slot_idx = (pos - sp).clamp(0, max(M - 1, 0))

    gather_bos = prompt_embeds.gather(1, bos_idx.unsqueeze(-1).expand(B, T + M, D))
    gather_tail = prompt_embeds.gather(1, tail_idx.unsqueeze(-1).expand(B, T + M, D))
    if M > 0:
        gather_slot = slots.gather(1, slot_idx.unsqueeze(-1).expand(B, T + M, D))
    else:
        gather_slot = torch.zeros((B, T + M, D), device=device, dtype=prompt_embeds.dtype)

    combined = torch.zeros((B, T + M, D), device=device, dtype=prompt_embeds.dtype)
    combined = torch.where(is_bos.unsqueeze(-1), gather_bos, combined)
    combined = torch.where(is_slot.unsqueeze(-1), gather_slot, combined)
    combined = torch.where(is_tail.unsqueeze(-1), gather_tail, combined)

    mask_bos = attention_mask.gather(1, bos_idx)
    mask_tail = attention_mask.gather(1, tail_idx)
    new_mask = torch.zeros((B, T + M), device=attention_mask.device, dtype=attention_mask.dtype)
    new_mask = torch.where(is_bos, mask_bos, new_mask)
    new_mask = torch.where(is_slot, torch.ones_like(new_mask), new_mask)
    new_mask = torch.where(is_tail, mask_tail, new_mask)
    return combined, new_mask


def overwrite_register_slots(
    seq_embeds: torch.Tensor,
    new_slots: torch.Tensor,
    n_prev_slots: int,
    bos_count: int = 1,
    attention_mask: Optional[torch.Tensor] = None,
    padding_side: str = "right",
) -> torch.Tensor:
    """Overwrite a fixed virtual-prefix register in O(1) sequence length.

    Replaces the `n_prev_slots` memory vectors immediately after BOS with `new_slots`
    so the active KV length stays constant across arbitrarily many Markovian hops.
    Supports both right-padded and left-padded batches.
    """
    if padding_side not in ("right", "left"):
        raise ValueError(f"padding_side must be 'right' or 'left', got {padding_side!r}")
    if seq_embeds.ndim != 3 or new_slots.ndim != 3:
        raise ValueError("seq_embeds and new_slots must be 3D tensors (B, L, D)")

    B, T, D = seq_embeds.shape
    if new_slots.shape[0] != B or new_slots.shape[2] != D:
        raise ValueError(
            f"Shape mismatch: seq_embeds={tuple(seq_embeds.shape)} vs new_slots={tuple(new_slots.shape)}"
        )
    if bos_count < 0 or n_prev_slots < 0:
        raise ValueError(f"bos_count ({bos_count}) and n_prev_slots ({n_prev_slots}) must be non-negative")
    if new_slots.shape[1] != n_prev_slots:
        raise ValueError(
            f"Fixed-register overwrite requires new_slots.shape[1] == n_prev_slots "
            f"({new_slots.shape[1]} != {n_prev_slots})"
        )
    if bos_count + n_prev_slots > T:
        raise ValueError(f"bos_count + n_prev_slots ({bos_count + n_prev_slots}) exceeds seq_len ({T})")

    slots = new_slots.to(dtype=seq_embeds.dtype, device=seq_embeds.device)
    if padding_side == "right" or attention_mask is None:
        return torch.cat(
            [
                seq_embeds[:, :bos_count, :],
                slots,
                seq_embeds[:, bos_count + n_prev_slots :, :],
            ],
            dim=1,
        )

    if attention_mask.shape != (B, T):
        raise ValueError(f"attention_mask shape {tuple(attention_mask.shape)} != ({B}, {T})")

    device = seq_embeds.device
    attention_mask = attention_mask.to(device=device)
    has_tokens = attention_mask.any(dim=1)
    first_valid = attention_mask.ne(0).to(torch.long).argmax(dim=1)
    if has_tokens.any():
        max_end = int((first_valid[has_tokens] + bos_count + n_prev_slots).max().item())
        if max_end > T:
            raise ValueError(
                f"left-padded register span (first_valid + bos_count + n_prev_slots = {max_end}) exceeds seq_len ({T})"
            )
    reg_start = first_valid + bos_count
    pos = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
    in_reg = has_tokens.unsqueeze(1) & (pos >= reg_start.unsqueeze(1)) & (pos < (reg_start + n_prev_slots).unsqueeze(1))
    slot_idx = (pos - reg_start.unsqueeze(1)).clamp(0, max(n_prev_slots - 1, 0))
    if n_prev_slots > 0:
        gathered = slots.gather(1, slot_idx.unsqueeze(-1).expand(B, T, D))
        return torch.where(in_reg.unsqueeze(-1), gathered, seq_embeds)
    return seq_embeds


def _is_word_or_mark(ch: str) -> bool:
    return ch.isalnum() or ch == "_" or unicodedata.category(ch) in ("Mn", "Mc")


def _strip_combining_with_map(text: str) -> Tuple[str, list[int]]:
    chars: list[str] = []
    idx_map: list[int] = []
    for i, ch in enumerate(text):
        if unicodedata.category(ch) == "Mn":
            continue
        chars.append(ch)
        idx_map.append(i)
    return "".join(chars), idx_map


def _casefold_with_map(text: str) -> Tuple[str, list[int]]:
    chars: list[str] = []
    idx_map: list[int] = []
    for i, ch in enumerate(text):
        folded = ch.casefold()
        chars.append(folded)
        idx_map.extend([i] * len(folded))
    return "".join(chars), idx_map


def _find_char_span(prompt: str, sub: str) -> Optional[Tuple[int, int]]:
    # 1. Exact case-insensitive match respecting Unicode combining marks as word characters.
    for m in re.finditer(re.escape(sub), prompt, flags=re.IGNORECASE):
        s, e = m.start(), m.end()
        if (s == 0 or not _is_word_or_mark(prompt[s - 1])) and (e == len(prompt) or not _is_word_or_mark(prompt[e])):
            return s, e

    # 2. Combining-mark-insensitive match (e.g. undiacritized query vs Arabic Tashkeel or NFD Latin).
    base_prompt, idx_map = _strip_combining_with_map(prompt)
    base_sub, _ = _strip_combining_with_map(sub)
    if base_sub:
        for m in re.finditer(re.escape(base_sub), base_prompt, flags=re.IGNORECASE):
            bs, be = m.start(), m.end()
            if (bs == 0 or not _is_word_or_mark(base_prompt[bs - 1])) and (
                be == len(base_prompt) or not _is_word_or_mark(base_prompt[be])
            ):
                orig_s = idx_map[bs]
                orig_e = idx_map[be - 1] + 1
                while orig_e < len(prompt) and unicodedata.category(prompt[orig_e]) in ("Mn", "Mc"):
                    orig_e += 1
                return orig_s, orig_e

    # 3. Raw substring fallback (never split right before a combining mark attached to the final char).
    # Casefold with an index map: some characters expand when casefolded
    # (U+0130 becomes "i" + U+0307), so a hit in the casefolded prompt is
    # not at the same index in the original and must be mapped back.
    # Casefold (not lower) also keeps context-dependent casing consistent:
    # Greek final sigma casefolds to the same form in prompt and query,
    # where per-character lower() would give a different sigma than
    # sub.lower() gives at the end of the query.
    prompt_folded, idx_map = _casefold_with_map(prompt)
    sub_folded = sub.casefold()
    if not sub_folded:
        return None
    search_from = 0
    while True:
        idx = prompt_folded.find(sub_folded, search_from)
        if idx < 0:
            return None
        end_folded = idx + len(sub_folded)
        # Never match halfway through an expanded character: a hit that
        # starts or ends inside one original character's casefolded form
        # (for example the "i" half of U+0130) is not a real match.
        if idx > 0 and idx_map[idx] == idx_map[idx - 1]:
            search_from = idx + 1
            continue
        if end_folded < len(prompt_folded) and idx_map[end_folded] == idx_map[end_folded - 1]:
            search_from = idx + 1
            continue
        orig_s = idx_map[idx]
        orig_e = idx_map[end_folded - 1] + 1
        if orig_e < len(prompt) and unicodedata.category(prompt[orig_e]) in ("Mn", "Mc"):
            search_from = idx + 1
            continue
        return orig_s, orig_e


def find_subspan_token_indices(
    tokenizer: Any,
    prompt: str,
    sub: str,
    has_bos: bool = True,
) -> Optional[Tuple[int, int]]:
    """Locate the exact token index span [start, end) of substring `sub` in `prompt`.

    Uses fast-tokenizer `return_offsets_mapping=True` with Unicode word-boundary
    matching (preserving combining marks such as Arabic Tashkeel and NFD accents)
    so leading-space byte-level BPE tokens (such as GPT-2, Qwen, Ouro, and Dory
    space-prefixed tokens) are never missed or shifted right. Falls back cleanly
    for slow tokenizers.
    """
    if not sub:
        return None

    span = _find_char_span(prompt, sub)
    if span is None:
        return None
    char_start, char_end = span

    offset = 1 if has_bos else 0

    try:
        enc = tokenizer(prompt, return_offsets_mapping=True, add_special_tokens=False)
        offsets = enc.get("offset_mapping") if hasattr(enc, "get") else enc["offset_mapping"]
        if offsets is not None:
            hit = [
                i for i, (s, e) in enumerate(offsets)
                if e > s and s < char_end and e > char_start
            ]
            if not hit:
                return None
            return (hit[0] + offset, hit[-1] + 1 + offset)
    except (TypeError, NotImplementedError, ValueError, KeyError):
        pass

    # Slow-tokenizer fallback: strip trailing whitespace before measuring tok_before
    # so a leading-space BPE token merging " " + sub is included at tok_before.
    prefix_stripped = prompt[:char_start].rstrip(" ")
    tok_before = len(tokenizer.encode(prefix_stripped, add_special_tokens=False))
    tok_incl = len(tokenizer.encode(prompt[:char_end], add_special_tokens=False))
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
    """Build a 4D additive float attention mask (B, 1, Q, K).

    Supports full prefill (Q == K), single-token KV-cached decode (Q == 1), and
    chunked KV-cached prefill (1 < Q < K, right-aligned causal window).
    """
    if attention_mask_2d.ndim != 2:
        raise ValueError(f"attention_mask_2d must be 2D (B, K), got shape {tuple(attention_mask_2d.shape)}")
    B, K = attention_mask_2d.shape
    Q = K if query_len is None else query_len
    if Q < 1 or Q > K:
        raise ValueError(f"query_len must satisfy 1 <= Q <= K, got Q={Q}, K={K}")
    if extra_key_bias is not None and extra_key_bias.shape not in ((B, K), (1, K)):
        raise ValueError(f"extra_key_bias shape {tuple(extra_key_bias.shape)} != ({B}, {K})")

    device = attention_mask_2d.device
    neg_val = -1e4 if dtype == torch.float16 else -1e9
    q_pos = torch.arange(K - Q, K, device=device)
    diag: Optional[torch.Tensor] = None

    mask = torch.zeros((B, 1, Q, K), device=device, dtype=dtype)

    if extra_key_bias is not None:
        bias = extra_key_bias.to(device=device, dtype=dtype).unsqueeze(1).unsqueeze(2)
        if protect_self:
            diag = torch.zeros((Q, K), device=device, dtype=torch.bool)
            diag[torch.arange(Q, device=device), q_pos] = True
            mask = mask + bias.expand(B, 1, Q, K).masked_fill(diag, 0.0)
        else:
            mask = mask + bias

    if Q > 1:
        # Query index i corresponds to key position (K - Q) + i; mask keys j > (K - Q) + i.
        k_pos = torch.arange(K, device=device).unsqueeze(0)
        future = (k_pos > q_pos.unsqueeze(1)).unsqueeze(0).unsqueeze(0)
        mask = mask.masked_fill(future, neg_val)

    pad_keys = (attention_mask_2d == 0).unsqueeze(1).unsqueeze(2)
    mask = mask.masked_fill(pad_keys, neg_val)

    pad_q = attention_mask_2d[:, K - Q :] == 0
    if pad_q.any():
        if diag is None:
            diag = torch.zeros((Q, K), device=device, dtype=torch.bool)
            diag[torch.arange(Q, device=device), q_pos] = True
        pad_diag = pad_q.unsqueeze(1).unsqueeze(3) & diag.unsqueeze(0).unsqueeze(0)
        mask = mask.masked_fill(pad_diag, 0.0)
    return mask


class DifferentiableLoopCache:
    """Minimal differentiable per-(loop, layer) KV cache for O(1)-token rollouts.

    Note: Standalone helper intended for custom loop runners (not a drop-in
    transformers.cache_utils.Cache subclass). Pass `loop_idx` explicitly on
    non-Ouro looped models so consecutive loops do not collide on `layer_idx`.
    """

    def __init__(self) -> None:
        self.keys: Dict[Tuple[int, int], torch.Tensor] = {}
        self.values: Dict[Tuple[int, int], torch.Tensor] = {}

    def _slot(self, layer_idx: int, loop_idx: int = 0) -> Tuple[int, int]:
        return (int(loop_idx), int(layer_idx))

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
        loop_idx: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if cache_kwargs and "loop_idx" in cache_kwargs:
            loop_idx = int(cache_kwargs["loop_idx"])
        slot = self._slot(layer_idx, loop_idx)
        if slot in self.keys:
            k = torch.cat([self.keys[slot], key_states], dim=-2)
            v = torch.cat([self.values[slot], value_states], dim=-2)
        else:
            k, v = key_states, value_states
        self.keys[slot] = k
        self.values[slot] = v
        return k, v

    def get_seq_length(self, layer_idx: int = 0, loop_idx: int = 0) -> int:
        slot = self._slot(layer_idx, loop_idx)
        return self.keys[slot].shape[-2] if slot in self.keys else 0

    def crop(self, max_length: int) -> None:
        if max_length < 0:
            raise ValueError(f"max_length must be non-negative, got {max_length}")
        for slot in list(self.keys.keys()):
            self.keys[slot] = self.keys[slot][..., :max_length, :]
            self.values[slot] = self.values[slot][..., :max_length, :]

    def reset(self) -> None:
        self.keys.clear()
        self.values.clear()

    def __len__(self) -> int:
        return len(self.keys)
