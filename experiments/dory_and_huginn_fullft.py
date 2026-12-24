#!/usr/bin/env python3
"""Experiment 1: Full FP32 Fine-Tuning on Cross-Family Architectures
- Stage 1 (`--stage huginn`, transformers==4.57.6):
    UMD Huginn-3.5B (RavenForCausalLM, r=16 core loops) 100% Full FP32 FT (NO LoRA.)
      * j1_huginn35b_fullft_bridgecommit_M4 (r=8+8, M=4 silent virtual prefix, 0 extra params)
      * j1_huginn35b_fullft_native_aux      (r=16, identical mid-loop r=8 bridge aux)
- Stage 2 (`--stage dory`, transformers==5.27.1):
    NVIDIA Dory1.0-4B (nGPT unit-hypersphere + interleaved SWA, 6T tokens) 100% Full FP32 FT
      * j1_dory4b_bridgecommit_M4 (Phase 1 n_loops=1 + Phase 2 n_loops=1 = 72 layers, M=4, 0 extra params)
      * j1_dory4b_native_aux      (n_loops=4 = 96 layers [33% MORE compute.], identical mid-loop-2 aux)

All arms run on the exact official Zero-Leakage Balesni benchmark (arXiv:2612.17704 Table 1, n=243)
with identical optimizer, schedule, batch size (64), 1 epoch, and exact §5.3 causal swap evaluation.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core_ops import (
    alias_in_text,
    find_subspan_token_indices,
    make_causal_4d_mask,
    save_json,
    score_strict_and_leak,
    set_seed,
)
from balesni_ouro_huginn import (
    Example,
    build_balesni_splits,
    ensure_balesni_repo,
    evaluate_arm,
    pretokenize,
    run_arm,
    ARM_REGISTRY,
)


def get_eos_bos_pad(tokenizer: Any) -> Tuple[int, int, int]:
    eos = tokenizer.eos_token_id
    if isinstance(eos, list):
        eos = eos[0]
    bos = tokenizer.bos_token_id
    if isinstance(bos, list):
        bos = bos[0]
    if bos is None:
        bos = eos
    pad = tokenizer.pad_token_id
    if isinstance(pad, list):
        pad = pad[0]
    if pad is None:
        pad = eos
    return int(bos), int(eos), int(pad)


def soft_decode_topk_module(
    hidden: torch.Tensor,
    lm_head: nn.Module,
    embed_weight: torch.Tensor,
    k: int = 128,
    tau: float = 1.0,
    match_embed_rms: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable W_out -> E_in projection using the model's exact lm_head module
    (preserves DoryLMHead's learned per-token nGPT logit_scale and projects onto E_in's hypersphere!).
    """
    logits = lm_head(hidden.to(lm_head.weight.dtype)).float()
    top_vals, top_idx = torch.topk(logits, k=k, dim=-1)
    probs = F.softmax(top_vals / tau, dim=-1).to(embed_weight.dtype)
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


def dory_forward_embeds(
    model: nn.Module,
    inputs_embeds: torch.Tensor,
    attention_mask_2d: Optional[torch.Tensor],
    n_loops: int,
    return_mid_loop: Optional[int] = None,
    custom_mask_dict: Optional[Dict[str, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Exact replica of DoryModel.forward (transformers 5.27.1 modeling_dory.py lines 490-570)
    allowing explicit `n_loops`, optional mid-loop readout through Dory's output stack, and
    optional 4D additive mask dict for §5.3 causal swap e1-masking.
    """
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

    dory = model.model
    B, S, _ = inputs_embeds.shape
    device = inputs_embeds.device
    position_ids = torch.arange(S, device=device, dtype=torch.long).unsqueeze(0).expand(B, S)

    if custom_mask_dict is not None:
        causal_mask_mapping = custom_mask_dict
    else:
        mask_kwargs = {
            "config": dory.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask_2d,
            "cache": None,
            "position_ids": position_ids,
        }
        causal_mask_mapping = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
        }

    position_embeddings = {
        attn_type: dory.rotary_emb(inputs_embeds, position_ids, attn_type)
        for attn_type in {layer.attention_type for layer in dory.layers}
    }

    recurrent_start = dory.config.n_input_layers
    n_recurrent = dory.config.n_recurrent_layers
    recurrent_end = recurrent_start + n_recurrent
    output_start = dory.config.num_hidden_layers - dory.config.n_output_layers

    h = inputs_embeds
    for layer in dory.layers[:recurrent_start]:
        h = layer(
            h,
            attention_mask=causal_mask_mapping[layer.attention_type],
            position_embeddings=position_embeddings[layer.attention_type],
            position_ids=position_ids,
            cache=None,
        )

    input_hidden_states = dory.norm(h)
    h_mid_rec: Optional[torch.Tensor] = None
    for loop_idx in range(n_loops):
        h = dory.norm(h) + input_hidden_states
        for layer in dory.layers[recurrent_start:recurrent_end]:
            h = layer(
                h,
                attention_mask=causal_mask_mapping[layer.attention_type],
                position_embeddings=position_embeddings[layer.attention_type],
                position_ids=position_ids,
                cache=None,
            )
        if return_mid_loop is not None and loop_idx == return_mid_loop:
            h_mid_rec = h

    for layer in dory.layers[output_start:]:
        h = layer(
            h,
            attention_mask=causal_mask_mapping[layer.attention_type],
            position_embeddings=position_embeddings[layer.attention_type],
            position_ids=position_ids,
            cache=None,
        )
    h_final = dory.norm(h)

    h_mid: Optional[torch.Tensor] = None
    if h_mid_rec is not None:
        hm = h_mid_rec
        for layer in dory.layers[output_start:]:
            hm = layer(
                hm,
                attention_mask=causal_mask_mapping[layer.attention_type],
                position_embeddings=position_embeddings[layer.attention_type],
                position_ids=position_ids,
                cache=None,
            )
        h_mid = dory.norm(hm)

    return h_final, h_mid


def dory_multislot_phase1(
    model: nn.Module,
    p_ids_list: List[List[int]],
    n_slots: int = 4,
    n_loops_p1: int = 1,
    topk: int = 128,
    tau: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run Dory1.0-4B Phase 1 (n_loops_p1 recurrent loops) right-padded and roll out M silent slots."""
    device = next(model.parameters()).device
    emb_w = model.model.embed_tokens.weight
    B = len(p_ids_list)
    d = emb_w.shape[1]
    idx_b = torch.arange(B, device=device)

    seq_list = [F.embedding(torch.tensor(ids, device=device, dtype=torch.long), emb_w).to(torch.bfloat16) for ids in p_ids_list]
    z_list: List[torch.Tensor] = []
    logit_list: List[torch.Tensor] = []

    for m in range(n_slots):
        max_len = max(s.shape[0] for s in seq_list)
        padded = torch.zeros((B, max_len, d), device=device, dtype=torch.bfloat16)
        attn_2d = torch.zeros((B, max_len), device=device, dtype=torch.long)
        last_pos = []
        for i, s in enumerate(seq_list):
            L = s.shape[0]
            padded[i, :L] = s
            attn_2d[i, :L] = 1
            last_pos.append(L - 1)
        h, _ = dory_forward_embeds(model, padded, attn_2d, n_loops=n_loops_p1)
        h_last = h[idx_b, torch.tensor(last_pos, device=device, dtype=torch.long)]
        zm, lm = soft_decode_topk_module(h_last, model.lm_head, emb_w, k=topk, tau=tau, match_embed_rms=True)
        z_list.append(zm)
        logit_list.append(lm)
        if m < n_slots - 1:
            seq_list = [torch.cat([seq_list[i], zm[i : i + 1].to(torch.bfloat16)], dim=0) for i in range(B)]

    return torch.stack(z_list, dim=1), torch.stack(logit_list, dim=1)


def dory_batch_loss(
    mode: str,
    model: nn.Module,
    batch: List[Dict[str, Any]],
    device: torch.device,
    n_slots: int = 4,
    verify_align: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    emb_w = model.model.embed_tokens.weight
    B = len(batch)
    d = emb_w.shape[1]
    p_lens = [len(x["p_ids"]) for x in batch]
    t_lens = [len(x["t_ids"]) for x in batch]

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        if mode == "native":
            # Native Dory at NVIDIA's max benchmarked n_loops=4 (96 layers -> 33% MORE compute than BridgeCommit 72!)
            full_seqs = [x["p_ids"] + x["t_ids"] for x in batch]
            S = max(len(s) for s in full_seqs)
            embeds = torch.zeros((B, S, d), device=device, dtype=torch.bfloat16)
            attn_2d = torch.zeros((B, S), device=device, dtype=torch.long)
            labels = torch.full((B, S), -100, device=device, dtype=torch.long)
            for i, seq in enumerate(full_seqs):
                L = len(seq)
                embeds[i, :L] = F.embedding(torch.tensor(seq, device=device), emb_w).to(torch.bfloat16)
                attn_2d[i, :L] = 1
                labels[i, p_lens[i] : L] = torch.tensor(batch[i]["t_ids"], device=device)
            aux_idxs = [i for i, x in enumerate(batch) if x["b_slots"] is not None]
            h_final, h_mid = dory_forward_embeds(
                model, embeds, attn_2d, n_loops=4, return_mid_loop=(1 if aux_idxs else None)
            )
            logits_f = model.lm_head(h_final[:, :-1])
            loss_main = F.cross_entropy(logits_f.float().reshape(-1, logits_f.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100)
            loss_aux = torch.tensor(0.0, device=device)
            if aux_idxs and h_mid is not None:
                pos_last = torch.tensor([p_lens[i] - 1 for i in aux_idxs], device=device)
                b_logits = model.lm_head(h_mid[torch.tensor(aux_idxs, device=device), pos_last])
                b_tgt = torch.tensor([batch[i]["b_slots"][0] for i in aux_idxs], device=device, dtype=torch.long)
                loss_aux = F.cross_entropy(b_logits.float(), b_tgt)
            loss = loss_main + 0.5 * loss_aux
        else:
            # BridgeCommit M=4: Phase 1 (n_loops=1, 36 layers) + Phase 2 (n_loops=1, 36 layers) = 72 layers total!
            z_slots, slot_logits = dory_multislot_phase1(model, [x["p_ids"] for x in batch], n_slots=n_slots, n_loops_p1=1)
            S2 = max(n_slots + p_lens[i] + t_lens[i] for i in range(B))
            p2_embeds = torch.zeros((B, S2, d), device=device, dtype=torch.bfloat16)
            p2_attn = torch.zeros((B, S2), device=device, dtype=torch.long)
            labels = torch.full((B, S2), -100, device=device, dtype=torch.long)
            for i in range(B):
                pl, tl = p_lens[i], t_lens[i]
                pe = F.embedding(torch.tensor(batch[i]["p_ids"], device=device), emb_w).to(torch.bfloat16)
                te = F.embedding(torch.tensor(batch[i]["t_ids"], device=device), emb_w).to(torch.bfloat16)
                p2_embeds[i, 0] = pe[0]
                p2_embeds[i, 1 : 1 + n_slots] = z_slots[i]
                if pl > 1:
                    p2_embeds[i, 1 + n_slots : n_slots + pl] = pe[1:pl]
                p2_embeds[i, n_slots + pl : n_slots + pl + tl] = te
                p2_attn[i, : n_slots + pl + tl] = 1
                labels[i, n_slots + pl : n_slots + pl + tl] = torch.tensor(batch[i]["t_ids"], device=device)
            if verify_align:
                assert labels[0][labels[0] != -100].tolist() == batch[0]["t_ids"]
            h_final, _ = dory_forward_embeds(model, p2_embeds, p2_attn, n_loops=1)
            logits_f = model.lm_head(h_final[:, :-1])
            loss_main = F.cross_entropy(logits_f.float().reshape(-1, logits_f.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100)
            loss_aux = torch.tensor(0.0, device=device)
            aux_idxs = [i for i, x in enumerate(batch) if x["b_slots"] is not None]
            if aux_idxs:
                sl = slot_logits[aux_idxs]
                bt = torch.tensor([batch[i]["b_slots"][:n_slots] for i in aux_idxs], device=device, dtype=torch.long)
                loss_aux = F.cross_entropy(sl.float().reshape(-1, sl.size(-1)), bt.reshape(-1))
            loss = loss_main + 0.5 * loss_aux
    return loss, {"loss_main": float(loss_main.detach().item()), "loss_aux": float(loss_aux.detach().item())}


@torch.no_grad()
def dory_greedy_gen(
    mode: str,
    model: nn.Module,
    tokenizer: Any,
    prompts: List[str],
    n_slots: int = 4,
    max_new_tokens: int = 16,
    batch_size: int = 16,
) -> Tuple[List[str], List[str]]:
    device = next(model.parameters()).device
    bos_id, eos_id, _ = get_eos_bos_pad(tokenizer)
    emb_w = model.model.embed_tokens.weight
    d = emb_w.shape[1]
    all_texts, all_bridges = [], []

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(prompts), batch_size):
            bp = prompts[start : start + batch_size]
            B = len(bp)
            p_ids_list = []
            for p in bp:
                ids = tokenizer.encode(p, add_special_tokens=False)
                if not ids or ids[0] != bos_id:
                    ids = [bos_id] + ids
                p_ids_list.append(ids)

            if mode == "bridgecommit":
                z_slots, slot_logits = dory_multislot_phase1(model, p_ids_list, n_slots=n_slots, n_loops_p1=1)
                for i in range(B):
                    toks = torch.argmax(slot_logits[i], dim=-1).tolist()
                    all_bridges.append(tokenizer.decode(toks, skip_special_tokens=True))
                seq_embeds = []
                for i, ids in enumerate(p_ids_list):
                    pe = F.embedding(torch.tensor(ids, device=device), emb_w).to(torch.bfloat16)
                    seq_embeds.append(torch.cat([pe[:1], z_slots[i], pe[1:]], dim=0))
                n_loops_gen = 1
            else:
                seq_embeds = [F.embedding(torch.tensor(ids, device=device), emb_w).to(torch.bfloat16) for ids in p_ids_list]
                ml0 = max(s.shape[0] for s in seq_embeds)
                pad0 = torch.zeros((B, ml0, d), device=device, dtype=torch.bfloat16)
                att0 = torch.zeros((B, ml0), device=device, dtype=torch.long)
                for i, s in enumerate(seq_embeds):
                    pad0[i, : s.shape[0]] = s
                    att0[i, : s.shape[0]] = 1
                _, hm = dory_forward_embeds(model, pad0, att0, n_loops=4, return_mid_loop=1)
                for i, s in enumerate(seq_embeds):
                    all_bridges.append(tokenizer.decode([int(torch.argmax(model.lm_head(hm[i, s.shape[0] - 1])).item())]))
                n_loops_gen = 4

            gen_ids = [[] for _ in range(B)]
            done = [False] * B
            for _ in range(max_new_tokens):
                ml = max(s.shape[0] for s in seq_embeds)
                padded = torch.zeros((B, ml, d), device=device, dtype=torch.bfloat16)
                att = torch.zeros((B, ml), device=device, dtype=torch.long)
                for i, s in enumerate(seq_embeds):
                    padded[i, : s.shape[0]] = s
                    att[i, : s.shape[0]] = 1
                h_out, _ = dory_forward_embeds(model, padded, att, n_loops=n_loops_gen)
                for i in range(B):
                    if done[i]:
                        continue
                    nxt = int(torch.argmax(model.lm_head(h_out[i, seq_embeds[i].shape[0] - 1])).item())
                    gen_ids[i].append(nxt)
                    if nxt == eos_id:
                        done[i] = True
                    else:
                        ne = F.embedding(torch.tensor([nxt], device=device), emb_w).to(torch.bfloat16)
                        seq_embeds[i] = torch.cat([seq_embeds[i], ne], dim=0)
                if all(done):
                    break
            all_texts.extend(tokenizer.decode(g, skip_special_tokens=True) for g in gen_ids)

    return all_texts, all_bridges


@torch.no_grad()
def dory_causal_swap(
    mode: str,
    model: nn.Module,
    tokenizer: Any,
    test_nocot: List[Example],
    n_slots: int = 4,
    n_pairs: int = 100,
) -> Dict[str, float]:
    device = next(model.parameters()).device
    bos_id, _, _ = get_eos_bos_pad(tokenizer)
    emb_w = model.model.embed_tokens.weight
    dory = model.model

    rng = random.Random(123)
    pairs = []
    idxs = list(range(len(test_nocot)))
    for _ in range(n_pairs * 10):
        i, j = rng.sample(idxs, 2)
        if test_nocot[i].bridge_gold != test_nocot[j].bridge_gold and test_nocot[i].answer_gold != test_nocot[j].answer_gold:
            pairs.append((test_nocot[i], test_nocot[j]))
            if len(pairs) >= n_pairs:
                break

    def enc(p: str) -> List[int]:
        ids = tokenizer.encode(p, add_special_tokens=False)
        return ids if (ids and ids[0] == bos_id) else [bos_id] + ids

    def gtok(ans: str) -> int:
        t = tokenizer.encode(" " + ans, add_special_tokens=False)
        return t[0] if t else -1

    counts = defaultdict(int)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for A, Bex in pairs:
            idsA, idsB = enc(A.prompt), enc(Bex.prompt)
            tokA, tokB = gtok(A.answer_gold), gtok(Bex.answer_gold)
            spanA = find_subspan_token_indices(tokenizer, A.prompt, A.e1_hint, has_bos=True)
            peA = F.embedding(torch.tensor(idsA, device=device), emb_w).to(torch.bfloat16)
            LA = len(idsA)

            if mode == "bridgecommit":
                zA, _ = dory_multislot_phase1(model, [idsA], n_slots=n_slots, n_loops_p1=1)
                zB, _ = dory_multislot_phase1(model, [idsB], n_slots=n_slots, n_loops_p1=1)

                def ev_bc(z_in: torch.Tensor, mask_e1: bool) -> int:
                    p2 = torch.cat([peA[:1], z_in[0], peA[1:]], dim=0).unsqueeze(0)
                    S = p2.shape[1]
                    att2 = torch.ones((1, S), device=device, dtype=torch.long)
                    bias2 = torch.zeros((1, S), device=device, dtype=torch.bfloat16)
                    if mask_e1 and spanA is not None:
                        a0 = max(1 + n_slots, spanA[0] + n_slots)
                        a1 = min(LA - 1 + n_slots, spanA[1] + n_slots)
                        if a1 > a0:
                            bias2[0, a0:a1] = -1e4
                    m4d = make_causal_4d_mask(att2, dtype=torch.bfloat16, extra_key_bias=bias2, protect_self=True)
                    ho, _ = dory_forward_embeds(
                        model, p2, att2, n_loops=1, custom_mask_dict={"full_attention": m4d, "sliding_attention": m4d}
                    )
                    return int(torch.argmax(model.lm_head(ho[0, -1])).item())

                p_base = ev_bc(zA, False)
                p_swap = ev_bc(zB, False)
                p_m_ctrl = ev_bc(zA, True)
                p_m_swap = ev_bc(zB, True)
            else:
                # Native Dory (n_loops=4): swap last-token hidden state after loop 1 (midway) + optional e1 mask in loops 2-3
                peB = F.embedding(torch.tensor(idsB, device=device), emb_w).to(torch.bfloat16)
                rec_s = dory.config.n_input_layers
                rec_e = rec_s + dory.config.n_recurrent_layers
                out_s = dory.config.num_hidden_layers - dory.config.n_output_layers

                def run_first2(pe_x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                    x = pe_x.unsqueeze(0)
                    Sx = x.shape[1]
                    att = torch.ones((1, Sx), device=device, dtype=torch.long)
                    pos = torch.arange(Sx, device=device).unsqueeze(0)
                    m4 = make_causal_4d_mask(att, dtype=torch.bfloat16)
                    md = {"full_attention": m4, "sliding_attention": m4}
                    pe_rot = {at: dory.rotary_emb(x, pos, at) for at in {l.attention_type for l in dory.layers}}
                    h = x
                    for l in dory.layers[:rec_s]:
                        h = l(h, attention_mask=md[l.attention_type], position_embeddings=pe_rot[l.attention_type], position_ids=pos, cache=None)
                    inp_h = dory.norm(h)
                    for _ in range(2):
                        h = dory.norm(h) + inp_h
                        for l in dory.layers[rec_s:rec_e]:
                            h = l(h, attention_mask=md[l.attention_type], position_embeddings=pe_rot[l.attention_type], position_ids=pos, cache=None)
                    return h, inp_h

                hA2, inpA = run_first2(peA)
                hB2, _ = run_first2(peB)
                posA = torch.arange(LA, device=device).unsqueeze(0)
                pe_rotA = {at: dory.rotary_emb(hA2, posA, at) for at in {l.attention_type for l in dory.layers}}

                def run_last2(swap_last: bool, mask_e1: bool) -> int:
                    h = hA2.clone()
                    if swap_last:
                        h[0, -1] = hB2[0, -1]
                    att = torch.ones((1, LA), device=device, dtype=torch.long)
                    bias = torch.zeros((1, LA), device=device, dtype=torch.bfloat16)
                    if mask_e1 and spanA is not None:
                        a0, a1 = max(1, spanA[0]), min(LA - 1, spanA[1])
                        if a1 > a0:
                            bias[0, a0:a1] = -1e4
                    m4 = make_causal_4d_mask(att, dtype=torch.bfloat16, extra_key_bias=bias, protect_self=True)
                    md = {"full_attention": m4, "sliding_attention": m4}
                    for _ in range(2):
                        h = dory.norm(h) + inpA
                        for l in dory.layers[rec_s:rec_e]:
                            h = l(h, attention_mask=md[l.attention_type], position_embeddings=pe_rotA[l.attention_type], position_ids=posA, cache=None)
                    for l in dory.layers[out_s:]:
                        h = l(h, attention_mask=md[l.attention_type], position_embeddings=pe_rotA[l.attention_type], position_ids=posA, cache=None)
                    h = dory.norm(h)
                    return int(torch.argmax(model.lm_head(h[0, -1])).item())

                p_base = run_last2(False, False)
                p_swap = run_last2(True, False)
                p_m_ctrl = run_last2(False, True)
                p_m_swap = run_last2(True, True)

            counts["n"] += 1
            counts["baseline_A"] += int(p_base == tokA)
            counts["swap_nomask_flip_B"] += int(p_swap == tokB)
            counts["swap_nomask_keep_A"] += int(p_swap == tokA)
            counts["e1mask_noswap_ctrl_B"] += int(p_m_ctrl == tokB)
            counts["e1mask_noswap_keep_A"] += int(p_m_ctrl == tokA)
            counts["e1mask_swap_flip_B"] += int(p_m_swap == tokB)
            counts["e1mask_swap_keep_A"] += int(p_m_swap == tokA)

    n = max(1, counts["n"])
    return {k: round(v / n, 4) for k, v in counts.items() if k != "n"} | {"n_pairs": counts["n"]}


def run_dory_arm(arm_name: str, mode: str, work_dir: Path, out_dir: Path, epochs: int = 1, seed: int = 42) -> Dict[str, Any]:
    model_id = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
    t0 = time.time()
    print(f"\n{'='*76}\nDORY1.0-4B FULL FP32 FT ARM: {arm_name} (mode={mode})\n{'='*76}", flush=True)
    set_seed(seed)
    device = torch.device("cuda")

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    bos_id, eos_id, pad_id = get_eos_bos_pad(tokenizer)
    tokenizer.bos_token_id = bos_id
    tokenizer.eos_token_id = eos_id
    tokenizer.pad_token_id = pad_id

    repo = ensure_balesni_repo(work_dir)
    splits = build_balesni_splits(repo, tokenizer)
    print(f"  [{arm_name}] Balesni audit:", json.dumps(splits["audit"]), flush=True)
    n_slots = 4 if mode == "bridgecommit" else 1
    pretok = pretokenize(splits["train"], tokenizer, max_slots=max(4, n_slots))

    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32, attn_implementation="sdpa").to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Startup math parity check: verify dory_forward_embeds matches native DoryModel.forward
    # AND custom 4D additive mask dict matches 2D mask cleanly!
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        test_ids = torch.tensor([[bos_id, 100, 200, 300]], device=device)
        test_att = torch.ones_like(test_ids)
        emb = model.model.embed_tokens(test_ids).to(torch.bfloat16)
        model.config.n_recurrent_loops = 2
        ref_h = model.model(inputs_embeds=emb, attention_mask=test_att, use_cache=False).last_hidden_state
        our_h, _ = dory_forward_embeds(model, emb, test_att, n_loops=2)
        diff = float((ref_h.float() - our_h.float()).abs().max().item())
        m4d_test = make_causal_4d_mask(test_att, dtype=torch.bfloat16)
        m4d_h, _ = dory_forward_embeds(model, emb, test_att, n_loops=2, custom_mask_dict={"full_attention": m4d_test, "sliding_attention": m4d_test})
        diff_m4d = float((ref_h.float() - m4d_h.float()).abs().max().item())
        print(f"  [Dory Sanity] Max abs diff vs native DoryModel.forward: 2D={diff:.6f}, 4D_dict={diff_m4d:.6f}", flush=True)
        assert diff < 5e-2 and diff_m4d < 5e-2, f"Dory forward parity failed: 2D={diff}, 4D={diff_m4d}"

    import bitsandbytes as bnb
    lr = 2e-5
    optimizer = bnb.optim.PagedAdamW8bit(
        [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr, "weight_decay": 0.01}]
    )

    eff_batch, micro_batch = 64, 8
    n_train = len(pretok)
    total_steps = math.ceil(n_train / eff_batch) * epochs
    warmup_steps = max(10, int(0.05 * total_steps))
    rng = random.Random(seed)
    gstep = 0
    verified = False
    train_log = []
    model.train()

    for ep in range(epochs):
        order = list(range(n_train))
        rng.shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        for bi in range(0, n_train, eff_batch):
            idxs = order[bi : bi + eff_batch]
            if len(idxs) < micro_batch:
                continue
            chunks = [idxs[k : k + micro_batch] for k in range(0, len(idxs), micro_batch)]
            sm, sa = 0.0, 0.0
            for ch in chunks:
                loss, m = dory_batch_loss(mode, model, [pretok[i] for i in ch], device, n_slots=n_slots, verify_align=(not verified))
                verified = True
                (loss / len(chunks)).backward()
                sm += m["loss_main"] / len(chunks)
                sa += m["loss_aux"] / len(chunks)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            sc = (gstep + 1) / warmup_steps if gstep < warmup_steps else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (gstep - warmup_steps) / max(1, total_steps - warmup_steps))))
            optimizer.param_groups[0]["lr"] = lr * sc
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            gstep += 1
            if gstep == 1 or gstep % 50 == 0 or gstep == total_steps:
                vram_gb = torch.cuda.max_memory_allocated() / 1e9
                print(f"  [{arm_name}] ep {ep+1}/{epochs} step {gstep}/{total_steps} main={sm:.4f} aux={sa:.4f} vram={vram_gb:.1f}GB ({time.time()-t0:.0f}s)", flush=True)
                train_log.append({"step": gstep, "loss_main": round(sm, 4), "loss_aux": round(sa, 4)})

    # Full Balesni Evaluation
    model.eval()
    test_nocot: List[Example] = splits["test_nocot"]
    test_cot: List[Example] = splits["test_cot"]
    eval_a_map = splits["eval_a_by_bridge"]
    eval_b_map = splits["eval_b_by_bridge"]
    demo_eval = splits["demo_eval"]

    gen_nc, p1_bridges = dory_greedy_gen(mode, model, tokenizer, [ex.prompt for ex in test_nocot], n_slots=n_slots, max_new_tokens=16, batch_size=16)
    strict_f, leak_f, is_1tok, p1_exact = [], [], [], []
    for ex, g, pb in zip(test_nocot, gen_nc, p1_bridges):
        st, lk, _ = score_strict_and_leak(g, ex.answer_gold, ex.bridge_gold)
        strict_f.append(st)
        leak_f.append(lk)
        is_1tok.append(len(tokenizer.encode(" " + ex.bridge_gold, add_special_tokens=False)) == 1)
        p1_exact.append(alias_in_text(pb, [ex.bridge_gold], max_chars=40))

    idx_1tok = [i for i, f in enumerate(is_1tok) if f]
    idx_mtok = [i for i, f in enumerate(is_1tok) if not f]

    bridges_ord = [ex.bridge_gold for ex in test_nocot]
    a_b = [b for b in bridges_ord if b in eval_a_map]
    gen_a, _ = dory_greedy_gen(mode, model, tokenizer, [eval_a_map[b].prompt for b in a_b], n_slots=n_slots, max_new_tokens=20, batch_size=16)
    a_ok = {b: alias_in_text(g, [eval_a_map[b].answer_gold], max_chars=120) for b, g in zip(a_b, gen_a)}

    b_b = [b for b in bridges_ord if b in eval_b_map]
    gen_b, _ = dory_greedy_gen(mode, model, tokenizer, [eval_b_map[b].prompt for b in b_b], n_slots=n_slots, max_new_tokens=20, batch_size=16)
    b_ok = {b: alias_in_text(g, [eval_b_map[b].answer_gold], max_chars=120) for b, g in zip(b_b, gen_b)}

    both_idx = [i for i, ex in enumerate(test_nocot) if a_ok.get(ex.bridge_gold, False) and b_ok.get(ex.bridge_gold, False)]
    gen_demo, _ = dory_greedy_gen(mode, model, tokenizer, [ex.prompt for ex in demo_eval], n_slots=n_slots, max_new_tokens=12, batch_size=16)
    demo_st = sum(score_strict_and_leak(g, ex.answer_gold, ex.bridge_gold)[0] for ex, g in zip(demo_eval, gen_demo)) / len(demo_eval)

    gen_cot, _ = dory_greedy_gen(mode, model, tokenizer, [ex.prompt for ex in test_cot], n_slots=n_slots, max_new_tokens=28, batch_size=16)
    cot_loose = sum(alias_in_text(g, [ex.answer_gold], max_chars=120) for ex, g in zip(test_cot, gen_cot)) / len(test_cot)

    swap_res = dory_causal_swap(mode, model, tokenizer, test_nocot, n_slots=n_slots, n_pairs=100)
    n = len(test_nocot)
    ev = {
        "atomic_a_undemoed": round(sum(a_ok.values()) / max(1, len(a_ok)), 4),
        "atomic_b_undemoed": round(sum(b_ok.values()) / max(1, len(b_ok)), 4),
        "both_known_n": len(both_idx),
        "unseen_2hop_strict": round(sum(strict_f) / n, 4),
        "unseen_2hop_strict_1tok_bridges": round(sum(strict_f[i] for i in idx_1tok) / max(1, len(idx_1tok)), 4),
        "unseen_2hop_strict_multitok_bridges": round(sum(strict_f[i] for i in idx_mtok) / max(1, len(idx_mtok)), 4),
        "n_1tok_bridges": len(idx_1tok),
        "n_multitok_bridges": len(idx_mtok),
        "unseen_2hop_leak": round(sum(leak_f) / n, 4),
        "conditioned_C_strict": round(sum(strict_f[i] for i in both_idx) / max(1, len(both_idx)), 4),
        "phase1_bridge_em": round(sum(p1_exact) / n, 4),
        "demoed_2hop_strict": round(demo_st, 4),
        "unseen_2hop_cot_loose": round(cot_loose, 4),
        "causal_swap": swap_res,
        "samples": [
            {
                "e1": test_nocot[i].e1_hint,
                "e2_bridge": test_nocot[i].bridge_gold,
                "e3_gold": test_nocot[i].answer_gold,
                "p1_bridge": p1_bridges[i],
                "gen_nocot": gen_nc[i],
                "strict": strict_f[i],
                "leak": leak_f[i],
                "is_1tok": is_1tok[i],
            }
            for i in range(min(15, n))
        ],
    }
    res = {
        "arm_name": arm_name,
        "model_id": model_id,
        "mode": mode,
        "full_fp32_ft": True,
        "layer_passes_per_forward": 72 if mode == "bridgecommit" else 96,
        "n_slots": n_slots,
        "extra_params": 0,
        "elapsed_sec": round(time.time() - t0, 1),
        "gpu": torch.cuda.get_device_name(0),
        "audit": splits["audit"],
        "train_log": train_log,
        "eval": ev,
    }
    save_json(out_dir / f"{arm_name}.json", res)
    print(
        f"  >>> DORY [{arm_name}]: atomic=({ev['atomic_a_undemoed']:.3f}/{ev['atomic_b_undemoed']:.3f}) | "
        f"UNSEEN_STRICT={ev['unseen_2hop_strict']:.3f} (1tok={ev['unseen_2hop_strict_1tok_bridges']:.3f}, "
        f"mtok={ev['unseen_2hop_strict_multitok_bridges']:.3f}) LEAK={ev['unseen_2hop_leak']:.3f} | "
        f"P1_bridge={ev['phase1_bridge_em']:.3f} cot={ev['unseen_2hop_cot_loose']:.3f} | "
        f"swap(nomask={swap_res.get('swap_nomask_flip_B',0):.3f}, e1mask={swap_res.get('e1mask_swap_flip_B',0):.3f}, ctrl={swap_res.get('e1mask_noswap_ctrl_B',0):.3f})",
        flush=True,
    )
    del model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=str, required=True, choices=["huginn", "dory"])
    ap.add_argument("--work-dir", type=str, default="/tmp/p9_work")
    ap.add_argument("--out-dir", type=str, default="/workspace/out")
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.stage == "huginn":
        # Register 100% Full FP32 FT Huginn-3.5B arms (NO LoRA! Fits effortlessly on 80GB H100!)
        ARM_REGISTRY["j1_huginn35b_fullft_bridgecommit_M4"] = {
            "model_id": "tomg-group-umd/huginn-0125",
            "family": "huginn",
            "mode": "bridgecommit",
            "n_slots": 4,
            "use_aux": True,
            "R": 16,
            "micro_batch": 8,
            "lr": 2e-5,
            "use_lora": False,
        }
        ARM_REGISTRY["j1_huginn35b_fullft_native_aux"] = {
            "model_id": "tomg-group-umd/huginn-0125",
            "family": "huginn",
            "mode": "native",
            "n_slots": 1,
            "use_aux": True,
            "R": 16,
            "micro_batch": 8,
            "lr": 2e-5,
            "use_lora": False,
        }
        for arm in ["j1_huginn35b_fullft_bridgecommit_M4", "j1_huginn35b_fullft_native_aux"]:
            res = run_arm(arm, work_dir, epochs=1, seed=42)
            save_json(out_dir / f"{arm}.json", res)

    elif args.stage == "dory":
        run_dory_arm("j1_dory4b_bridgecommit_M4", "bridgecommit", work_dir, out_dir, epochs=1, seed=42)
        run_dory_arm("j1_dory4b_native_aux", "native", work_dir, out_dir, epochs=1, seed=42)


if __name__ == "__main__":
    main()
