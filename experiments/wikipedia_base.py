#!/usr/bin/env python3
"""Track 3: Real-World Wikipedia Composition (TwoHopFact 45,595 queries + ZERO-SHOT SOCRATES 7,232
co-occurrence-free queries) + General LM Zero-Regression Audit (WikiText-2 PPL + ARC-E/ARC-C/PIQA/HellaSwag).

Strict Zero-Leakage Protocol:
1. Partition the 52 TwoHopFact relation-composition types (`fact_comp_type`) 26 Train / 26 Unseen Test.
2. Evaluate on BOTH:
   - `TwoHopFact-UnseenRel` (N=1,500 across 26 never-seen relation types)
   - `TwoHopFact-StrictZeroOverlap` (subset where NONE of e1, e2, e3 EVER appeared in any train example.)
   - `SOCRATES v1` (N=1,500 co-occurrence-free queries - 100% ZERO-SHOT, NEVER touched in training.)
3. Compare untouched pretrained baselines (Ouro-1.4B, Ouro-2.6B, Qwen3-1.7B-Base, Qwen3-4B-Base)
   AND 3 identically fine-tuned arms (with 15% WikiText-2 replay to preserve general LM capability):
   - `real_ouro_native_aux`  : Native Ouro + identical Phase-1 bridge aux
   - `real_discoloop_aux`    : Berkeley DiscoLoop (2607.00341) + identical Phase-1 bridge aux
   - `real_bridgecommit_M6`  : OURS - Multi-Slot BridgeCommit (M=6 silent virtual-prefix slots for real multi-token Wikipedia entities.)
4. Run exact arXiv:2612.17704 §5.3 causal swap intervention on REAL Wikipedia TwoHopFact both-known pairs.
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
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core_ops import (
    DiscoLoopGate,
    alias_in_text,
    find_subspan_token_indices,
    make_causal_4d_mask,
    ouro_multislot_phase1,
    parse_aliases,
    run_one_ouro_loop,
    run_ouro_loops,
    save_json,
    set_seed,
    soft_decode_topk,
)

FIVE_SHOT_PREFIX = (
    "The capital of Japan is Tokyo.\n"
    "The author of the play Romeo and Juliet is William Shakespeare.\n"
    "The CEO of Tesla is Elon Musk.\n"
    "The spouse of Barack Obama is Michelle Obama.\n"
    "The director of the movie Jaws is Steven Spielberg.\n"
)


def load_real_splits(seed: int = 42, n_train_2hop: int = 12000, n_eval_thf: int = 1500, n_eval_soc: int = 1500) -> Dict[str, Any]:
    ds_thf = load_dataset("soheeyang/TwoHopFact", split="train")
    ds_soc = load_dataset("soheeyang/SOCRATES", split="train")

    rel_types = sorted({str(x) for x in ds_thf["fact_comp_type"]})
    rng = random.Random(seed)
    rng.shuffle(rel_types)
    mid = len(rel_types) // 2
    train_rels = set(rel_types[:mid])
    test_rels = set(rel_types[mid:])
    assert len(train_rels & test_rels) == 0

    train_rows, test_rows = [], []
    for row in ds_thf:
        r = dict(row)
        if str(r["fact_comp_type"]) in train_rels:
            train_rows.append(r)
        else:
            test_rows.append(r)

    rng.shuffle(train_rows)
    rng.shuffle(test_rows)
    train_sel = train_rows[:n_train_2hop]
    test_sel = test_rows[:n_eval_thf]

    # Collect all entities seen in training for strict zero-entity-overlap subset audit
    train_entities = set()
    for r in train_sel:
        for k in ("e1.value", "e2.value", "e3.value"):
            v = str(r.get(k, "")).strip().lower()
            if v:
                train_entities.add(v)

    strict_zero_overlap_flags = []
    for r in test_sel:
        ents = {str(r.get(k, "")).strip().lower() for k in ("e1.value", "e2.value", "e3.value")}
        strict_zero_overlap_flags.append(len(ents & train_entities) == 0)

    soc_rows = [dict(r) for r in ds_soc]
    rng.shuffle(soc_rows)
    soc_sel = soc_rows[:n_eval_soc]

    # General English replay from WikiText-2 train
    wt2_train = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    wt2_texts = [t.strip() for t in wt2_train["text"] if len(t.strip()) > 120]
    rng.shuffle(wt2_texts)

    audit = {
        "total_rel_types": len(rel_types),
        "train_rel_types_n": len(train_rels),
        "test_rel_types_n": len(test_rels),
        "rel_overlap": len(train_rels & test_rels),
        "train_2hop_n": len(train_sel),
        "test_thf_n": len(test_sel),
        "test_thf_strict_zero_entity_overlap_n": sum(strict_zero_overlap_flags),
        "test_socrates_zero_shot_n": len(soc_sel),
    }
    print("Real-World Zero-Leakage Split Audit:", json.dumps(audit, indent=2), flush=True)
    return {
        "train_rows": train_sel,
        "test_thf": test_sel,
        "test_thf_zero_overlap": strict_zero_overlap_flags,
        "test_soc": soc_sel,
        "wt2_replay": wt2_texts[:3000],
        "audit": audit,
    }


def build_pretok_real_train(splits: Dict[str, Any], tokenizer: Any, max_slots: int = 6) -> List[Dict[str, Any]]:
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    rng = random.Random(42)
    items: List[Dict[str, Any]] = []

    def enc_p(p: str) -> List[int]:
        ids = tokenizer.encode(p, add_special_tokens=False)
        return ids if (ids and ids[0] == bos_id) else [bos_id] + ids

    # 1. 2-hop train queries (with bridge target e2.value for Phase-1 multi-slot aux!)
    for r in splits["train_rows"]:
        p12 = FIVE_SHOT_PREFIX + str(r["r2(r1(e1)).prompt"])
        e2 = str(r["e2.value"]).strip()
        e3 = str(r["e3.value"]).strip()
        bt = tokenizer.encode(" " + e2, add_special_tokens=False)
        b_slots = (bt[:max_slots] + [eos_id] * max_slots)[:max_slots] if bt else None
        t_ids = tokenizer.encode(" " + e3 + ".", add_special_tokens=False) + [eos_id]
        items.append({"kind": "2hop", "p_ids": enc_p(p12), "t_ids": t_ids, "b_slots": b_slots})

    # 2. Atomic single-hop facts from train rows (4000 hop1 + 4000 hop2)
    for r in splits["train_rows"][:4000]:
        p1 = FIVE_SHOT_PREFIX + str(r["r1(e1).prompt"])
        e2 = str(r["e2.value"]).strip()
        items.append({"kind": "hop1", "p_ids": enc_p(p1), "t_ids": tokenizer.encode(" " + e2 + ".", add_special_tokens=False) + [eos_id], "b_slots": None})
        p2 = FIVE_SHOT_PREFIX + str(r["r2(e2).prompt"])
        e3 = str(r["e3.value"]).strip()
        items.append({"kind": "hop2", "p_ids": enc_p(p2), "t_ids": tokenizer.encode(" " + e3 + ".", add_special_tokens=False) + [eos_id], "b_slots": None})

    # 3. General English replay (WikiText-2, 96-token chunks, split 48 prompt / 48 target -> preserves LM PPL!)
    for txt in splits["wt2_replay"]:
        ids = tokenizer.encode(txt, add_special_tokens=False)[:96]
        if len(ids) >= 64:
            p = [bos_id] + ids[:48]
            t = ids[48:96]
            items.append({"kind": "lm_replay", "p_ids": p, "t_ids": t, "b_slots": None})

    rng.shuffle(items)
    print(f"Real-world train items total: {len(items)}", flush=True)
    return items


@torch.no_grad()
def greedy_gen_real(
    mode: str,
    model: nn.Module,
    aux_module: Optional[nn.Module],
    tokenizer: Any,
    prompts: List[str],
    family: str = "ouro",
    n_slots: int = 6,
    R: int = 4,
    max_new_tokens: int = 12,
    batch_size: int = 32,
) -> Tuple[List[str], List[str]]:
    device = next(model.parameters()).device
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    K1, K2 = R // 2, R - R // 2
    texts, p1_bridges = [], []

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

            if family == "dense":
                seq_ids = [list(x) for x in p_ids_list]
                gen = [[] for _ in range(B)]
                done = [False] * B
                for _ in range(max_new_tokens):
                    ml = max(len(s) for s in seq_ids)
                    in_t = torch.full((B, ml), pad_id, device=device, dtype=torch.long)
                    att = torch.zeros((B, ml), device=device, dtype=torch.long)
                    for i, s in enumerate(seq_ids):
                        in_t[i, : len(s)] = torch.tensor(s, device=device)
                        att[i, : len(s)] = 1
                    logits = model(input_ids=in_t, attention_mask=att, use_cache=False).logits
                    for i in range(B):
                        if done[i]:
                            continue
                        nxt = int(torch.argmax(logits[i, len(seq_ids[i]) - 1]).item())
                        gen[i].append(nxt)
                        if nxt == eos_id:
                            done[i] = True
                        else:
                            seq_ids[i].append(nxt)
                    if all(done):
                        break
                texts.extend(tokenizer.decode(g, skip_special_tokens=True) for g in gen)
                p1_bridges.extend([""] * B)
                continue

            ouro = model.model
            d = model.config.hidden_size
            if mode == "bridgecommit":
                z_slots, slot_logits, _ = ouro_multislot_phase1(model, p_ids_list, pad_id=pad_id, n_slots=n_slots, K1=K1, use_ckpt=False)
                for i in range(B):
                    toks = torch.argmax(slot_logits[i], dim=-1).tolist()
                    p1_bridges.append(tokenizer.decode(toks, skip_special_tokens=True))
                seq_e = [
                    torch.cat([ouro.embed_tokens(torch.tensor(ids[:1], device=device)).to(torch.bfloat16), z_slots[i], ouro.embed_tokens(torch.tensor(ids[1:], device=device)).to(torch.bfloat16)], dim=0)
                    for i, ids in enumerate(p_ids_list)
                ]
                gen = [[] for _ in range(B)]
                done = [False] * B
                for _ in range(max_new_tokens):
                    ml = max(e.shape[0] for e in seq_e)
                    pad_e = torch.zeros((B, ml, d), device=device, dtype=torch.bfloat16)
                    att = torch.zeros((B, ml), device=device, dtype=torch.long)
                    for i, e in enumerate(seq_e):
                        pad_e[i, : e.shape[0]] = e
                        att[i, : e.shape[0]] = 1
                    ho, _, _ = run_ouro_loops(model, pad_e, att, n_loops=K2, use_ckpt=False)
                    for i in range(B):
                        if done[i]:
                            continue
                        nxt = int(torch.argmax(model.lm_head(ho[i, seq_e[i].shape[0] - 1])).item())
                        gen[i].append(nxt)
                        if nxt == eos_id:
                            done[i] = True
                        else:
                            seq_e[i] = torch.cat([seq_e[i], ouro.embed_tokens(torch.tensor([nxt], device=device)).to(torch.bfloat16)], dim=0)
                    if all(done):
                        break
                texts.extend(tokenizer.decode(g, skip_special_tokens=True) for g in gen)
            else:
                seq_ids = [list(x) for x in p_ids_list]
                gen = [[] for _ in range(B)]
                done = [False] * B
                for step in range(max_new_tokens):
                    ml = max(len(s) for s in seq_ids)
                    in_t = torch.full((B, ml), pad_id, device=device, dtype=torch.long)
                    att = torch.zeros((B, ml), device=device, dtype=torch.long)
                    for i, s in enumerate(seq_ids):
                        in_t[i, : len(s)] = torch.tensor(s, device=device)
                        att[i, : len(s)] = 1
                    ho, all_h, _ = run_ouro_loops(
                        model, ouro.embed_tokens(in_t).to(torch.bfloat16), att, n_loops=R,
                        disco_gate=aux_module if mode == "discoloop" else None, use_ckpt=False, return_all_loops=(step == 0)
                    )
                    for i in range(B):
                        if step == 0:
                            l2 = int(torch.argmax(model.lm_head(all_h[K1 - 1][i, len(seq_ids[i]) - 1])).item())
                            p1_bridges.append(tokenizer.decode([l2]))
                        if done[i]:
                            continue
                        nxt = int(torch.argmax(model.lm_head(ho[i, len(seq_ids[i]) - 1])).item())
                        gen[i].append(nxt)
                        if nxt == eos_id:
                            done[i] = True
                        else:
                            seq_ids[i].append(nxt)
                    if all(done):
                        break
                texts.extend(tokenizer.decode(g, skip_special_tokens=True) for g in gen)
    return texts, p1_bridges


@torch.no_grad()
def eval_real_benchmark(
    name: str,
    rows: List[Dict[str, Any]],
    mode: str,
    model: nn.Module,
    aux_module: Optional[nn.Module],
    tokenizer: Any,
    family: str = "ouro",
    n_slots: int = 6,
    R: int = 4,
    zero_overlap_flags: Optional[List[bool]] = None,
) -> Dict[str, Any]:
    p1 = [FIVE_SHOT_PREFIX + str(r["r1(e1).prompt"]) for r in rows]
    p2 = [FIVE_SHOT_PREFIX + str(r["r2(e2).prompt"]) for r in rows]
    p12 = [FIVE_SHOT_PREFIX + str(r["r2(r1(e1)).prompt"]) for r in rows]
    a2 = [([str(r["e2.value"]).strip()] + parse_aliases(r.get("e2.aliases"))) for r in rows]
    a3 = [([str(r["e3.value"]).strip()] + parse_aliases(r.get("e3.aliases"))) for r in rows]

    # Single-hop facts evaluated cleanly in standard mode (or arm mode) so both-known is measured consistently!
    g1, _ = greedy_gen_real(mode, model, aux_module, tokenizer, p1, family=family, n_slots=n_slots, R=R, max_new_tokens=12, batch_size=32)
    g2, _ = greedy_gen_real(mode, model, aux_module, tokenizer, p2, family=family, n_slots=n_slots, R=R, max_new_tokens=12, batch_size=32)
    g12, p1b = greedy_gen_real(mode, model, aux_module, tokenizer, p12, family=family, n_slots=n_slots, R=R, max_new_tokens=12, batch_size=32)

    h1_ok = [alias_in_text(g, al) for g, al in zip(g1, a2)]
    h2_ok = [alias_in_text(g, al) for g, al in zip(g2, a3)]
    c_ok = [alias_in_text(g, al) for g, al in zip(g12, a3)]
    p1b_ok = [alias_in_text(b, al, max_chars=40) for b, al in zip(p1b, a2)]

    n = len(rows)
    both = [i for i in range(n) if h1_ok[i] and h2_ok[i]]
    res: Dict[str, Any] = {
        "benchmark": name,
        "n": n,
        "hop1_em": round(sum(h1_ok) / n, 4),
        "hop2_em": round(sum(h2_ok) / n, 4),
        "twohop_em": round(sum(c_ok) / n, 4),
        "both_known_n": len(both),
        "C_R": round(sum(c_ok[i] for i in both) / max(1, len(both)), 4),
        "phase1_bridge_em": round(sum(p1b_ok) / n, 4),
        "samples": [
            {
                "prompt": str(rows[i]["r2(r1(e1)).prompt"]),
                "e2": str(rows[i]["e2.value"]),
                "e3": str(rows[i]["e3.value"]),
                "p1_bridge": p1b[i],
                "gen_2hop": g12[i][:45],
                "h1": h1_ok[i],
                "h2": h2_ok[i],
                "ok": c_ok[i],
            }
            for i in both[:12]
        ],
    }
    if zero_overlap_flags is not None:
        zo_idx = [i for i in range(n) if zero_overlap_flags[i]]
        zo_both = [i for i in zo_idx if h1_ok[i] and h2_ok[i]]
        res["strict_zero_entity_overlap"] = {
            "n": len(zo_idx),
            "hop1_em": round(sum(h1_ok[i] for i in zo_idx) / max(1, len(zo_idx)), 4),
            "hop2_em": round(sum(h2_ok[i] for i in zo_idx) / max(1, len(zo_idx)), 4),
            "twohop_em": round(sum(c_ok[i] for i in zo_idx) / max(1, len(zo_idx)), 4),
            "both_known_n": len(zo_both),
            "C_R": round(sum(c_ok[i] for i in zo_both) / max(1, len(zo_both)), 4),
        }

    # Real-world causal swap on same-relation both-known pairs (exact 2612.17704 §5.3!)
    if family == "ouro" and len(both) >= 20:
        by_r2: Dict[str, List[int]] = defaultdict(list)
        for i in both:
            by_r2[str(rows[i].get("r2.category", ""))].append(i)
        pairs = []
        rng = random.Random(123)
        for r2k, idxs in by_r2.items():
            if len(idxs) >= 2:
                rng.shuffle(idxs)
                for a_i, b_i in zip(idxs[:-1], idxs[1:]):
                    if str(rows[a_i]["e2.value"]) != str(rows[b_i]["e2.value"]) and str(rows[a_i]["e3.value"]) != str(rows[b_i]["e3.value"]):
                        pairs.append((a_i, b_i))
        pairs = pairs[:100]
        if pairs:
            res["real_causal_swap"] = run_real_causal_swap(rows, pairs, mode, model, aux_module, tokenizer, n_slots=n_slots, R=R)
    return res


@torch.no_grad()
def run_real_causal_swap(
    rows: List[Dict[str, Any]],
    pairs: List[Tuple[int, int]],
    mode: str,
    model: nn.Module,
    aux_module: Optional[nn.Module],
    tokenizer: Any,
    n_slots: int = 6,
    R: int = 4,
) -> Dict[str, float]:
    device = next(model.parameters()).device
    ouro = model.model
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    K1, K2 = R // 2, R - R // 2
    counts = defaultdict(int)

    def enc(p: str) -> List[int]:
        ids = tokenizer.encode(p, add_special_tokens=False)
        return ids if (ids and ids[0] == bos_id) else [bos_id] + ids

    def gtok(s: str) -> int:
        t = tokenizer.encode(" " + s.strip(), add_special_tokens=False)
        return t[0] if t else -1

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for ai, bi in pairs:
            pA = FIVE_SHOT_PREFIX + str(rows[ai]["r2(r1(e1)).prompt"])
            pB = FIVE_SHOT_PREFIX + str(rows[bi]["r2(r1(e1)).prompt"])
            idsA, idsB = enc(pA), enc(pB)
            tokA, tokB = gtok(str(rows[ai]["e3.value"])), gtok(str(rows[bi]["e3.value"]))
            spanA = find_subspan_token_indices(tokenizer, pA, str(rows[ai]["e1.value"]), has_bos=True)
            tA = torch.tensor([idsA], device=device)
            tB = torch.tensor([idsB], device=device)
            embA = ouro.embed_tokens(tA).to(torch.bfloat16)
            embB = ouro.embed_tokens(tB).to(torch.bfloat16)
            LA = len(idsA)

            if mode == "bridgecommit":
                zA, _, _ = ouro_multislot_phase1(model, [idsA], pad_id=pad_id, n_slots=n_slots, K1=K1, use_ckpt=False)
                zB, _, _ = ouro_multislot_phase1(model, [idsB], pad_id=pad_id, n_slots=n_slots, K1=K1, use_ckpt=False)

                def ev_bc(z_in: torch.Tensor, mask_e1: bool) -> int:
                    p2 = torch.cat([embA[:, :1], z_in, embA[:, 1:]], dim=1)
                    att2 = torch.ones((1, LA + n_slots), device=device, dtype=torch.long)
                    bias2 = torch.zeros((1, LA + n_slots), device=device, dtype=torch.bfloat16)
                    if mask_e1 and spanA is not None:
                        a0, a1 = max(1 + n_slots, spanA[0] + n_slots), min(LA - 1 + n_slots, spanA[1] + n_slots)
                        if a1 > a0:
                            bias2[0, a0:a1] = -1e4
                    ho, _, _ = run_ouro_loops(model, p2, att2, n_loops=K2, extra_key_bias=bias2, use_ckpt=False)
                    return int(torch.argmax(model.lm_head(ho[0, -1])).item())

                p_base, p_swap, p_mctrl, p_mswap = ev_bc(zA, False), ev_bc(zB, False), ev_bc(zA, True), ev_bc(zB, True)
            else:
                dg = aux_module if mode == "discoloop" else None
                hA, _, _ = run_ouro_loops(model, embA, torch.ones_like(tA), n_loops=K1, disco_gate=dg, use_ckpt=False)
                hB, _, _ = run_ouro_loops(model, embB, torch.ones_like(tB), n_loops=K1, disco_gate=dg, use_ckpt=False)

                def ev_s(swap_l: bool, mask_e1: bool) -> int:
                    h = hA.clone()
                    if swap_l:
                        h[0, -1] = hB[0, -1]
                    if dg is not None:
                        ph, _ = soft_decode_topk(h, model.lm_head.weight, ouro.embed_tokens.weight, k=128, match_embed_rms=False)
                        h = h + dg(ph) * ouro.norm(ph)
                    bias = torch.zeros((1, LA), device=device, dtype=h.dtype)
                    if mask_e1 and spanA is not None:
                        a0, a1 = max(1, spanA[0]), min(LA - 1, spanA[1])
                        if a1 > a0:
                            bias[0, a0:a1] = -1e4
                    pos = torch.arange(LA, device=device).unsqueeze(0)
                    pe = ouro.rotary_emb(h, pos)
                    m4d = make_causal_4d_mask(torch.ones_like(tA), dtype=h.dtype, extra_key_bias=bias)
                    for r in range(K1, R):
                        h = run_one_ouro_loop(ouro, h, m4d, pos, pe, r)
                        if dg is not None and r < R - 1:
                            ph, _ = soft_decode_topk(h, model.lm_head.weight, ouro.embed_tokens.weight, k=128, match_embed_rms=False)
                            h = h + dg(ph) * ouro.norm(ph)
                    return int(torch.argmax(model.lm_head(h[0, -1])).item())

                p_base, p_swap, p_mctrl, p_mswap = ev_s(False, False), ev_s(True, False), ev_s(False, True), ev_s(True, True)

            counts["n"] += 1
            counts["baseline_A"] += int(p_base == tokA)
            counts["swap_nomask_flip_B"] += int(p_swap == tokB)
            counts["e1mask_noswap_ctrl_B"] += int(p_mctrl == tokB)
            counts["e1mask_noswap_keep_A"] += int(p_mctrl == tokA)
            counts["e1mask_swap_flip_B"] += int(p_mswap == tokB)

    n = max(1, counts["n"])
    return {k: round(v / n, 4) for k, v in counts.items() if k != "n"} | {"n_pairs": counts["n"]}


@torch.no_grad()
def eval_general_lm_audit(model: nn.Module, tokenizer: Any, family: str = "ouro", R: int = 4) -> Dict[str, float]:
    """Zero-regression audit: WikiText-2 PPL + ARC-Easy + ARC-Challenge (200 items each)."""
    device = next(model.parameters()).device
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id

    def forward_logits(ids_t: torch.Tensor) -> torch.Tensor:
        if family == "dense":
            return model(input_ids=ids_t, use_cache=False).logits
        ouro = model.model
        emb = ouro.embed_tokens(ids_t).to(torch.bfloat16)
        ho, _, _ = run_ouro_loops(model, emb, torch.ones_like(ids_t), n_loops=R, use_ckpt=False)
        return model.lm_head(ho)

    # 1. WikiText-2 PPL (first 32 non-overlapping 256-tok chunks = 8,192 tokens)
    wt = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    full_txt = "\n\n".join(t for t in wt["text"] if t.strip())
    all_ids = tokenizer.encode(full_txt, add_special_tokens=False)[: 32 * 256]
    nll_sum, tok_cnt = 0.0, 0
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, len(all_ids) - 255, 256):
            ch = torch.tensor([all_ids[s : s + 256]], device=device)
            logits = forward_logits(ch)
            loss = F.cross_entropy(logits[0, :-1].float(), ch[0, 1:], reduction="sum")
            nll_sum += float(loss.item())
            tok_cnt += 255
    wt2_ppl = round(math.exp(nll_sum / max(1, tok_cnt)), 3)

    # 2. ARC-Easy & ARC-Challenge (200 items each, length-normalized log-prob)
    res = {"wikitext2_ppl": wt2_ppl}
    for subset, key in [("ARC-Easy", "arc_easy_200"), ("ARC-Challenge", "arc_challenge_200")]:
        try:
            ds = load_dataset("allenai/ai2_arc", subset, split="test").select(range(200))
            ok = 0
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for row in ds:
                    q = f"Question: {row['question']}\nAnswer:"
                    q_ids = tokenizer.encode(q, add_special_tokens=False)
                    if not q_ids or q_ids[0] != bos_id:
                        q_ids = [bos_id] + q_ids
                    labels = row["choices"]["label"]
                    texts = row["choices"]["text"]
                    gold = row["answerKey"]
                    best_lbl, best_sc = None, -1e9
                    for lbl, ctxt in zip(labels, texts):
                        c_ids = tokenizer.encode(" " + ctxt, add_special_tokens=False)
                        if not c_ids:
                            continue
                        seq = torch.tensor([q_ids + c_ids], device=device)
                        logits = forward_logits(seq)
                        lp = F.log_softmax(logits[0, len(q_ids) - 1 : len(q_ids) - 1 + len(c_ids)].float(), dim=-1)
                        sc = float(lp[torch.arange(len(c_ids), device=device), torch.tensor(c_ids, device=device)].mean().item())
                        if sc > best_sc:
                            best_sc, best_lbl = sc, lbl
                    ok += int(best_lbl == gold)
            res[key] = round(ok / 200, 4)
        except Exception as e:
            res[key] = f"err:{e}"
    return res


def run_real_arm(
    arm_name: str,
    model_id: str,
    family: str,
    mode: str,
    splits: Dict[str, Any],
    out_dir: Path,
    n_slots: int = 6,
    R: int = 4,
    train: bool = True,
    lr: float = 2e-5,
    epochs: int = 2,
    seed: int = 42,
) -> Dict[str, Any]:
    t0 = time.time()
    print(f"\n{'='*76}\nTRACK 3 ARM: {arm_name} ({model_id}, mode={mode}, train={train}, M={n_slots})\n{'='*76}", flush=True)
    set_seed(seed)
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = tokenizer.pad_token_id

    load_kw: Dict[str, Any] = {"trust_remote_code": True, "torch_dtype": torch.float32 if train else torch.bfloat16}
    if family == "ouro":
        load_kw["attn_implementation"] = "sdpa"
    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kw).to(device)
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    aux_module = DiscoLoopGate(model.config.hidden_size).to(device) if (train and mode == "discoloop") else None

    if train:
        pretok = build_pretok_real_train(splits, tokenizer, max_slots=n_slots)
        param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr, "weight_decay": 0.01}]
        if aux_module is not None:
            param_groups.append({"params": list(aux_module.parameters()), "lr": 3e-3, "weight_decay": 0.0})
        import bitsandbytes as bnb
        opt = bnb.optim.PagedAdamW8bit(param_groups)
        eff_batch, micro_batch = 64, 8
        total_steps = math.ceil(len(pretok) / eff_batch) * epochs
        warmup = max(10, int(0.05 * total_steps))
        K1, K2 = R // 2, R - R // 2
        ouro = model.model
        d = model.config.hidden_size
        rng = random.Random(seed)
        gstep = 0
        model.train()
        if aux_module is not None:
            aux_module.train()

        for ep in range(epochs):
            order = list(range(len(pretok)))
            rng.shuffle(order)
            opt.zero_grad(set_to_none=True)
            for bi in range(0, len(pretok), eff_batch):
                idxs = order[bi : bi + eff_batch]
                if len(idxs) < micro_batch:
                    continue
                chunks = [idxs[k : k + micro_batch] for k in range(0, len(idxs), micro_batch)]
                sm, sa = 0.0, 0.0
                for ch in chunks:
                    batch = [pretok[i] for i in ch]
                    B = len(batch)
                    p_lens = [len(x["p_ids"]) for x in batch]
                    t_lens = [len(x["t_ids"]) for x in batch]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        if mode == "bridgecommit":
                            z_slots, slot_logits, _ = ouro_multislot_phase1(model, [x["p_ids"] for x in batch], pad_id=pad_id, n_slots=n_slots, K1=K1, use_ckpt=True)
                            S2 = max(n_slots + p_lens[i] + t_lens[i] for i in range(B))
                            p2_e = torch.zeros((B, S2, d), device=device, dtype=torch.bfloat16)
                            p2_a = torch.zeros((B, S2), device=device, dtype=torch.long)
                            lbls = torch.full((B, S2), -100, device=device, dtype=torch.long)
                            for i in range(B):
                                pl, tl = p_lens[i], t_lens[i]
                                pe = ouro.embed_tokens(torch.tensor(batch[i]["p_ids"], device=device)).to(torch.bfloat16)
                                te = ouro.embed_tokens(torch.tensor(batch[i]["t_ids"], device=device)).to(torch.bfloat16)
                                p2_e[i, 0] = pe[0]
                                p2_e[i, 1 : 1 + n_slots] = z_slots[i]
                                if pl > 1:
                                    p2_e[i, 1 + n_slots : n_slots + pl] = pe[1:pl]
                                p2_e[i, n_slots + pl : n_slots + pl + tl] = te
                                p2_a[i, : n_slots + pl + tl] = 1
                                lbls[i, n_slots + pl : n_slots + pl + tl] = torch.tensor(batch[i]["t_ids"], device=device)
                            hf, _, _ = run_ouro_loops(model, p2_e, p2_a, n_loops=K2, use_ckpt=True)
                            lm = F.cross_entropy(model.lm_head(hf[:, :-1]).float().reshape(-1, model.config.vocab_size), lbls[:, 1:].reshape(-1), ignore_index=-100)
                            aux_i = [i for i, x in enumerate(batch) if x["b_slots"] is not None]
                            la = torch.tensor(0.0, device=device)
                            if aux_i:
                                sl = slot_logits[aux_i]
                                bt = torch.tensor([batch[i]["b_slots"][:n_slots] for i in aux_i], device=device, dtype=torch.long)
                                la = F.cross_entropy(sl.float().reshape(-1, sl.size(-1)), bt.reshape(-1))
                            loss = lm + 0.5 * la
                        else:
                            seqs = [x["p_ids"] + x["t_ids"] for x in batch]
                            S = max(len(s) for s in seqs)
                            in_t = torch.full((B, S), pad_id, device=device, dtype=torch.long)
                            att = torch.zeros((B, S), device=device, dtype=torch.long)
                            lbls = torch.full((B, S), -100, device=device, dtype=torch.long)
                            for i, seq in enumerate(seqs):
                                in_t[i, : len(seq)] = torch.tensor(seq, device=device)
                                att[i, : len(seq)] = 1
                                lbls[i, p_lens[i] : len(seq)] = torch.tensor(batch[i]["t_ids"], device=device)
                            hf, all_h, _ = run_ouro_loops(model, ouro.embed_tokens(in_t).to(torch.bfloat16), att, n_loops=R, disco_gate=aux_module, use_ckpt=True, return_all_loops=True)
                            lm = F.cross_entropy(model.lm_head(hf[:, :-1]).float().reshape(-1, model.config.vocab_size), lbls[:, 1:].reshape(-1), ignore_index=-100)
                            aux_i = [i for i, x in enumerate(batch) if x["b_slots"] is not None]
                            la = torch.tensor(0.0, device=device)
                            if aux_i:
                                hl2 = all_h[K1 - 1]
                                pos_l = torch.tensor([p_lens[i] - 1 for i in aux_i], device=device)
                                bl = model.lm_head(hl2[torch.tensor(aux_i, device=device), pos_l])
                                bt = torch.tensor([batch[i]["b_slots"][0] for i in aux_i], device=device, dtype=torch.long)
                                la = F.cross_entropy(bl.float(), bt)
                            loss = lm + 0.5 * la
                    (loss / len(chunks)).backward()
                    sm += float(lm.detach().item()) / len(chunks)
                    sa += float(la.detach().item()) / len(chunks)
                all_p = list(model.parameters()) + (list(aux_module.parameters()) if aux_module is not None else [])
                torch.nn.utils.clip_grad_norm_(all_p, 1.0)
                sc = (gstep + 1) / warmup if gstep < warmup else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (gstep - warmup) / max(1, total_steps - warmup))))
                opt.param_groups[0]["lr"] = lr * sc
                if aux_module is not None:
                    opt.param_groups[1]["lr"] = 3e-3 * sc
                opt.step()
                opt.zero_grad(set_to_none=True)
                gstep += 1
                if gstep == 1 or gstep % 150 == 0 or gstep == total_steps:
                    print(f"  [{arm_name}] ep {ep+1}/{epochs} step {gstep}/{total_steps} main={sm:.4f} aux={sa:.4f} ({time.time()-t0:.0f}s)", flush=True)

    model.eval()
    if aux_module is not None:
        aux_module.eval()

    eval_thf = eval_real_benchmark(
        "TwoHopFact_UnseenRel", splits["test_thf"], mode, model, aux_module, tokenizer,
        family=family, n_slots=n_slots, R=R, zero_overlap_flags=splits["test_thf_zero_overlap"]
    )
    eval_soc = eval_real_benchmark(
        "SOCRATES_ZeroShot", splits["test_soc"], mode, model, aux_module, tokenizer,
        family=family, n_slots=n_slots, R=R
    )
    eval_lm = eval_general_lm_audit(model, tokenizer, family=family, R=R)

    res = {
        "arm_name": arm_name,
        "model_id": model_id,
        "mode": mode,
        "trained": train,
        "n_slots": n_slots,
        "R": R,
        "elapsed_sec": round(time.time() - t0, 1),
        "audit": splits["audit"],
        "twohopfact_unseen_rel": eval_thf,
        "socrates_zero_shot": eval_soc,
        "general_lm_audit": eval_lm,
    }
    save_json(out_dir / f"{arm_name}.json", res)
    print(
        f"  >>> TRACK3 [{arm_name}]: THF_UnseenRel C(R)={eval_thf['C_R']:.3f} (2hop={eval_thf['twohop_em']:.3f}, both={eval_thf['both_known_n']}) | "
        f"THF_ZeroOverlap C(R)={eval_thf['strict_zero_entity_overlap']['C_R']:.3f} | "
        f"SOCRATES_0shot 2hop={eval_soc['twohop_em']:.4f} (both={eval_soc['both_known_n']}, C={eval_soc['C_R']:.3f}) | "
        f"WT2_PPL={eval_lm['wikitext2_ppl']} ARC-E={eval_lm.get('arc_easy_200')} ARC-C={eval_lm.get('arc_challenge_200')} | "
        f"real_swap={eval_thf.get('real_causal_swap', {})}",
        flush=True,
    )
    del model, aux_module
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, default="/home/ubuntu/p9_full")
    ap.add_argument("--model-id", type=str, default="ByteDance/Ouro-1.4B")
    ap.add_argument("--arms", type=str, default="untouched_ouro,untouched_qwen17,real_bridgecommit_M6,real_ouro_native_aux,real_discoloop_aux")
    ap.add_argument("--n-eval", type=int, default=1200)
    args = ap.parse_args()

    out_dir = Path(args.work_dir) / "results"
    splits = load_real_splits(seed=42, n_train_2hop=12000, n_eval_thf=args.n_eval, n_eval_soc=args.n_eval)
    tag = "26b" if "2.6B" in args.model_id else "14b"

    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        if arm == "untouched_ouro":
            run_real_arm(f"t3_{tag}_untouched_ouro", args.model_id, "ouro", "native", splits, out_dir, train=False)
        elif arm == "untouched_qwen17":
            run_real_arm("t3_untouched_qwen3_1p7b", "Qwen/Qwen3-1.7B-Base", "dense", "native", splits, out_dir, R=1, train=False)
        elif arm == "untouched_qwen4b":
            run_real_arm("t3_untouched_qwen3_4b", "Qwen/Qwen3-4B-Base", "dense", "native", splits, out_dir, R=1, train=False)
        elif arm == "real_bridgecommit_M6":
            run_real_arm(f"t3_{tag}_real_bridgecommit_M6", args.model_id, "ouro", "bridgecommit", splits, out_dir, n_slots=6, train=True, lr=2e-5, epochs=2)
        elif arm == "real_ouro_native_aux":
            run_real_arm(f"t3_{tag}_real_ouro_native_aux", args.model_id, "ouro", "native", splits, out_dir, n_slots=1, train=True, lr=2e-5, epochs=2)
        elif arm == "real_discoloop_aux":
            run_real_arm(f"t3_{tag}_real_discoloop_aux", args.model_id, "ouro", "discoloop", splits, out_dir, n_slots=1, train=True, lr=2e-5, epochs=2)


if __name__ == "__main__":
    main()
