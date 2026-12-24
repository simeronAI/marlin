#!/usr/bin/env python3
"""Tracks 1 & 2: Multi-Slot BridgeCommit, Mechanism Ablations, and Cross-Scale / Cross-Family
Generalization on Official Zero-Leakage Balesni (arXiv:2612.17704 Table 1).

Track 1 (ByteDance/Ouro-1.4B, R=4):
  - t1_multislot_M4_bridgecommit : OURS M=4 silent virtual-prefix slots (0 extra params.) + demoed aux
  - t1_zero_param_prefix_M1      : Ablation M=1 virtual-prefix (0 extra params, no gates.) + demoed aux
  - t1_suffix_commit_M4          : Coconut/Soft-Thinking suffix baseline [BOS, prompt, z_1.z_4] + IDENTICAL aux
  - t1_zero_aux_drop_bc          : Zero-aux BridgeCommit M=1 + Phase-2 prompt dropout p=0.5
  - t1_zero_aux_drop_disco       : Zero-aux DiscoLoop + IDENTICAL Loops 3-4 prompt dropout p=0.5
  - t1_zero_aux_drop_ouro        : Zero-aux Native Ouro + IDENTICAL Loops 3-4 prompt dropout p=0.5

Track 2 (Scale & Cross-Family Generalization):
  - t2_ouro26b_bridgecommit_M4   : ByteDance/Ouro-2.6B (UNTIED embeddings, 48 layers x 4 loops) OURS M=4
  - t2_ouro26b_native_aux        : ByteDance/Ouro-2.6B Native + IDENTICAL demoed Loop-2 aux
  - t2_ouro26b_discoloop_aux     : ByteDance/Ouro-2.6B DiscoLoop (2607.00341) + IDENTICAL demoed aux
  - t2_huginn35b_bridgecommit_M4 : Huginn-3.5B (r=8+8=16 core loops) OURS M=4
  - t2_huginn35b_native_aux      : Huginn-3.5B (r=16 core loops) Native + IDENTICAL mid-loop aux
  - t2_qwen3_1p7b_dense          : Dense Qwen3-1.7B-Base baseline (exact 2612.17704 Table 1)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core_ops import (
    DiscoLoopGate,
    alias_in_text,
    find_subspan_token_indices,
    huginn_forward_embeds,
    huginn_multislot_phase1,
    make_causal_4d_mask,
    ouro_multislot_phase1,
    run_one_ouro_loop,
    run_ouro_loops,
    save_json,
    score_strict_and_leak,
    set_seed,
    soft_decode_topk,
)


def ensure_balesni_repo(work_dir: Path) -> Path:
    repo = work_dir / "synthetic-two-hop"
    if not (repo / "datasets" / "synthetic_spouses" / "all" / "test" / "2hop_nocot.jsonl").exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/mbalesni/synthetic-two-hop.git", str(repo)],
            check=True,
        )
    return repo


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@dataclass
class Example:
    kind: str
    prompt: str
    target: str
    answer_gold: str
    bridge_gold: str
    e1_hint: str


def extract_qa(row: Dict[str, Any]) -> Tuple[str, str]:
    q = row.get("question", "")
    ans = ""
    for m in row.get("messages", []):
        if m.get("role") == "user" and not q:
            q = m.get("content", "")
        elif m.get("role") == "assistant":
            ans = m.get("content", "")
    return q.strip(), ans.strip()


def build_balesni_splits(repo: Path, tokenizer: Any) -> Dict[str, Any]:
    base = repo / "datasets" / "synthetic_spouses" / "all"
    tr, te = base / "train", base / "test"
    raw = {
        "a_demoed": load_jsonl(tr / "a_demoed.jsonl"),
        "b_demoed": load_jsonl(tr / "b_demoed.jsonl"),
        "a_undemoed": load_jsonl(tr / "a_undemoed.jsonl"),
        "b_undemoed": load_jsonl(tr / "b_undemoed.jsonl"),
        "train_2hop_cot": load_jsonl(tr / "2hop_cot.jsonl"),
        "train_2hop_nocot": load_jsonl(tr / "2hop_nocot.jsonl"),
        "test_2hop_nocot": load_jsonl(te / "2hop_nocot.jsonl"),
        "test_2hop_cot": load_jsonl(te / "2hop_cot.jsonl"),
    }
    test_bridges = {r["answer_intermediate"].strip() for r in raw["test_2hop_nocot"]}
    assert not (test_bridges & {r["answer_intermediate"].strip() for r in raw["train_2hop_nocot"]}), "LEAKAGE nocot!"
    assert not (test_bridges & {r["answer_intermediate"].strip() for r in raw["train_2hop_cot"]}), "LEAKAGE cot!"

    stopwords = {
        "who", "what", "what's", "where", "which", "in", "is", "are", "was", "were", "the", "a", "an",
        "of", "to", "with", "married", "wedded", "spouse", "person", "partner", "marital", "bond",
        "shares", "share", "has", "have", "by", "did", "does", "for", "and", "or", "whose", "name",
        "significant", "other", "husband", "wife", "matrimony", "union", "tied", "knot", "life",
    }
    e2_to_qwords: Dict[str, List[set]] = defaultdict(list)
    for r in raw["a_undemoed"]:
        q, _ = extract_qa(r)
        b = r["answer"].strip()
        words = {w.strip(".,?!'\"()").split("'")[0] for w in q.split()}
        words = {w for w in words if w and w.lower() not in stopwords}
        if b and words:
            e2_to_qwords[b].append(words)
    e2_to_e1: Dict[str, str] = {}
    for b, wsets in e2_to_qwords.items():
        common = set.intersection(*wsets) if wsets else set()
        if common:
            caps = sorted([w for w in common if w[0].isupper()], key=len, reverse=True)
            e2_to_e1[b] = caps[0] if caps else sorted(common, key=len, reverse=True)[0]

    train_examples: List[Example] = []
    for kname, rows in [("a_demo", raw["a_demoed"]), ("b_demo", raw["b_demoed"]), ("a_undemo", raw["a_undemoed"]), ("b_undemo", raw["b_undemoed"])]:
        for r in rows:
            q, a_txt = extract_qa(r)
            train_examples.append(Example(kname, f"{q}\nAnswer:", " " + a_txt, r["answer"].strip(), "", ""))
    for r in raw["train_2hop_cot"]:
        q, a_txt = extract_qa(r)
        train_examples.append(Example("2hop_cot", f"{q}\nReasoning answer:", " " + a_txt, r["answer"].strip(), r["answer_intermediate"].strip(), ""))
    for r in raw["train_2hop_nocot"]:
        q, a_txt = extract_qa(r)
        train_examples.append(Example("2hop_nocot", f"{q}\nDirect answer:", " " + a_txt, r["answer"].strip(), r["answer_intermediate"].strip(), ""))

    test_nocot = [
        Example("test_nocot", f"{extract_qa(r)[0]}\nDirect answer:", " " + extract_qa(r)[1], r["answer"].strip(), r["answer_intermediate"].strip(), e2_to_e1.get(r["answer_intermediate"].strip(), ""))
        for r in raw["test_2hop_nocot"]
    ]
    test_cot = [
        Example("test_cot", f"{extract_qa(r)[0]}\nReasoning answer:", " " + extract_qa(r)[1], r["answer"].strip(), r["answer_intermediate"].strip(), e2_to_e1.get(r["answer_intermediate"].strip(), ""))
        for r in raw["test_2hop_cot"]
    ]
    eval_a_map, eval_b_map = {}, {}
    for r in raw["a_undemoed"]:
        b = r["answer"].strip()
        if b in test_bridges and b not in eval_a_map:
            q, a_txt = extract_qa(r)
            eval_a_map[b] = Example("eval_a", f"{q}\nAnswer:", " " + a_txt, b, b, "")
    for r in raw["b_undemoed"]:
        q, a_txt = extract_qa(r)
        cand_b = a_txt.split()[0].strip(".,?!") if a_txt else ""
        if cand_b in test_bridges and cand_b not in eval_b_map:
            eval_b_map[cand_b] = Example("eval_b", f"{q}\nAnswer:", " " + a_txt, r["answer"].strip(), cand_b, "")

    rng = random.Random(42)
    demo_eval = rng.sample([ex for ex in train_examples if ex.kind == "2hop_nocot"], 200)
    b_lens = [len(tokenizer.encode(" " + ex.bridge_gold, add_special_tokens=False)) for ex in test_nocot]
    return {
        "train": train_examples,
        "test_nocot": test_nocot,
        "test_cot": test_cot,
        "eval_a_by_bridge": eval_a_map,
        "eval_b_by_bridge": eval_b_map,
        "demo_eval": demo_eval,
        "audit": {
            "train_total": len(train_examples),
            "test_nocot_n": len(test_nocot),
            "test_bridge_1tok_n": sum(1 for x in b_lens if x == 1),
            "test_bridge_multitok_n": sum(1 for x in b_lens if x > 1),
            "zero_leakage_verified": True,
        },
    }


def pretokenize(examples: List[Example], tokenizer: Any, max_slots: int = 4) -> List[Dict[str, Any]]:
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    out = []
    for ex in examples:
        p_ids = tokenizer.encode(ex.prompt, add_special_tokens=False)
        if not p_ids or p_ids[0] != bos_id:
            p_ids = [bos_id] + p_ids
        t_ids = tokenizer.encode(ex.target, add_special_tokens=False) + [eos_id]
        # Multi-slot bridge target for DEMOED 2hop_nocot ONLY (padded with eos_id up to max_slots!)
        b_slots = None
        if ex.kind == "2hop_nocot" and ex.bridge_gold:
            bt = tokenizer.encode(" " + ex.bridge_gold, add_special_tokens=False)
            if bt:
                b_slots = (bt[:max_slots] + [eos_id] * max_slots)[:max_slots]
        out.append({"kind": ex.kind, "p_ids": p_ids, "t_ids": t_ids, "b_slots": b_slots})
    return out


def sample_prompt_drop_bias(
    p_lens: List[int], S: int, p_drop: float, device: torch.device, prefix_shift: int = 0
) -> torch.Tensor:
    """Randomly mask interior prompt tokens [1..pl-2] with probability p_drop (strictly during training)."""
    B = len(p_lens)
    bias = torch.zeros((B, S), device=device, dtype=torch.bfloat16)
    if p_drop <= 0.0:
        return bias
    for i, pl in enumerate(p_lens):
        if pl > 2:
            m = torch.rand(pl - 2, device=device) < p_drop
            bias[i, 1 + prefix_shift : pl - 1 + prefix_shift] = torch.where(
                m, torch.tensor(-1e4, device=device, dtype=torch.bfloat16), torch.tensor(0.0, device=device, dtype=torch.bfloat16)
            )
    return bias


def compute_batch_loss(
    cfg: Dict[str, Any],
    model: nn.Module,
    aux_module: Optional[nn.Module],
    batch: List[Dict[str, Any]],
    device: torch.device,
    pad_id: int,
    verify_align: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    family = cfg["family"]  # 'ouro', 'huginn', 'dense'
    mode = cfg["mode"]      # 'native', 'discoloop', 'bridgecommit', 'suffixcommit'
    n_slots = cfg.get("n_slots", 1)
    use_aux = cfg.get("use_aux", False)
    p2_drop = cfg.get("p2_drop", 0.0)
    R = cfg.get("R", 4)
    aux_w = 0.5

    B = len(batch)
    p_lens = [len(x["p_ids"]) for x in batch]
    t_lens = [len(x["t_ids"]) for x in batch]

    # --- DENSE BASELINE (Qwen3-1.7B) ---
    if family == "dense":
        full_seqs = [x["p_ids"] + x["t_ids"] for x in batch]
        S = max(len(s) for s in full_seqs)
        in_ids = torch.full((B, S), pad_id, device=device, dtype=torch.long)
        attn = torch.zeros((B, S), device=device, dtype=torch.long)
        labels = torch.full((B, S), -100, device=device, dtype=torch.long)
        for i, seq in enumerate(full_seqs):
            in_ids[i, : len(seq)] = torch.tensor(seq, device=device)
            attn[i, : len(seq)] = 1
            labels[i, p_lens[i] : len(seq)] = torch.tensor(batch[i]["t_ids"], device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=in_ids, attention_mask=attn, use_cache=False)
            loss = F.cross_entropy(out.logits[:, :-1].float().reshape(-1, out.logits.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100)
        return loss, {"loss_main": float(loss.detach().item()), "loss_aux": 0.0}

    # --- HUGINN-3.5B FAMILY ---
    if family == "huginn":
        wte = model.transformer.wte.weight
        d = wte.shape[1]
        if mode == "native":
            full_seqs = [x["p_ids"] + x["t_ids"] for x in batch]
            S = max(len(s) for s in full_seqs)
            embeds = torch.zeros((B, S, d), device=device, dtype=torch.bfloat16)
            labels = torch.full((B, S), -100, device=device, dtype=torch.long)
            for i, seq in enumerate(full_seqs):
                embeds[i, : len(seq)] = F.embedding(torch.tensor(seq, device=device), wte).to(torch.bfloat16)
                labels[i, p_lens[i] : len(seq)] = torch.tensor(batch[i]["t_ids"], device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                # r=16 core loops = (12 no_grad, 4 with_grad); mid-loop aux reads coda after r=8 if use_aux
                h_final = huginn_forward_embeds(model, embeds, num_steps=(12, 4))
                logits_f = model.lm_head(h_final[:, :-1])
                loss_main = F.cross_entropy(logits_f.float().reshape(-1, logits_f.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100)
                loss_aux = torch.tensor(0.0, device=device)
                if use_aux:
                    aux_idxs = [i for i, x in enumerate(batch) if x["b_slots"] is not None]
                    if aux_idxs:
                        h_mid = huginn_forward_embeds(model, embeds[aux_idxs], num_steps=(6, 2))
                        pos_last = torch.tensor([p_lens[i] - 1 for i in aux_idxs], device=device)
                        b_logits = model.lm_head(h_mid[torch.arange(len(aux_idxs), device=device), pos_last])
                        b_tgt = torch.tensor([batch[i]["b_slots"][0] for i in aux_idxs], device=device, dtype=torch.long)
                        loss_aux = F.cross_entropy(b_logits.float(), b_tgt)
                loss = loss_main + aux_w * loss_aux
            return loss, {"loss_main": float(loss_main.detach().item()), "loss_aux": float(loss_aux.detach().item())}

        elif mode == "bridgecommit":
            # Compute-matched r = 8 (Phase 1: 6 no_grad + 2 grad) + 8 (Phase 2: 6 no_grad + 2 grad) = 16 total core loops!
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z_slots, slot_logits = huginn_multislot_phase1(
                    model, [x["p_ids"] for x in batch], n_slots=n_slots, num_steps_p1=(6, 2)
                )  # (B, M, d), (B, M, V)
                S2 = max(n_slots + p_lens[i] + t_lens[i] for i in range(B))
                p2_embeds = torch.zeros((B, S2, d), device=device, dtype=torch.bfloat16)
                labels = torch.full((B, S2), -100, device=device, dtype=torch.long)
                for i in range(B):
                    pl, tl = p_lens[i], t_lens[i]
                    pe = F.embedding(torch.tensor(batch[i]["p_ids"], device=device), wte).to(torch.bfloat16)
                    te = F.embedding(torch.tensor(batch[i]["t_ids"], device=device), wte).to(torch.bfloat16)
                    # [BOS (0), z_0..z_{M-1} (1..M), x_1..x_{pl-1} (M+1..M+pl-1), y_0..y_{tl-1} (M+pl..)]
                    p2_embeds[i, 0] = pe[0]
                    p2_embeds[i, 1 : 1 + n_slots] = z_slots[i]
                    if pl > 1:
                        p2_embeds[i, 1 + n_slots : n_slots + pl] = pe[1:pl]
                    p2_embeds[i, n_slots + pl : n_slots + pl + tl] = te
                    labels[i, n_slots + pl : n_slots + pl + tl] = torch.tensor(batch[i]["t_ids"], device=device)
                if verify_align:
                    assert labels[0][labels[0] != -100].tolist() == batch[0]["t_ids"]
                h_final = huginn_forward_embeds(model, p2_embeds, num_steps=(6, 2))
                logits_f = model.lm_head(h_final[:, :-1])
                loss_main = F.cross_entropy(logits_f.float().reshape(-1, logits_f.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100)
                loss_aux = torch.tensor(0.0, device=device)
                if use_aux:
                    aux_idxs = [i for i, x in enumerate(batch) if x["b_slots"] is not None]
                    if aux_idxs:
                        sl = slot_logits[aux_idxs]  # (B_aux, M, V)
                        bt = torch.tensor([batch[i]["b_slots"][:n_slots] for i in aux_idxs], device=device, dtype=torch.long)
                        loss_aux = F.cross_entropy(sl.float().reshape(-1, sl.size(-1)), bt.reshape(-1))
                loss = loss_main + aux_w * loss_aux
            return loss, {"loss_main": float(loss_main.detach().item()), "loss_aux": float(loss_aux.detach().item())}

    # --- OURO FAMILY (1.4B & 2.6B) ---
    ouro = model.model
    d = model.config.hidden_size
    K1 = R // 2
    K2 = R - K1

    if mode in ("native", "discoloop"):
        full_seqs = [x["p_ids"] + x["t_ids"] for x in batch]
        S = max(len(s) for s in full_seqs)
        in_ids = torch.full((B, S), pad_id, device=device, dtype=torch.long)
        attn = torch.zeros((B, S), device=device, dtype=torch.long)
        labels = torch.full((B, S), -100, device=device, dtype=torch.long)
        for i, seq in enumerate(full_seqs):
            in_ids[i, : len(seq)] = torch.tensor(seq, device=device)
            attn[i, : len(seq)] = 1
            labels[i, p_lens[i] : len(seq)] = torch.tensor(batch[i]["t_ids"], device=device)
        drop_bias = sample_prompt_drop_bias(p_lens, S, p2_drop, device, prefix_shift=0) if p2_drop > 0 else None

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            emb = ouro.embed_tokens(in_ids).to(torch.bfloat16)
            h_final, all_h, diag = run_ouro_loops(
                model,
                emb,
                attn,
                n_loops=R,
                disco_gate=aux_module if mode == "discoloop" else None,
                use_ckpt=True,
                return_all_loops=use_aux,
                phase2_drop_bias=drop_bias,
                phase2_start_loop=K1,
            )
            logits_f = model.lm_head(h_final[:, :-1])
            loss_main = F.cross_entropy(logits_f.float().reshape(-1, logits_f.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100)
            loss_aux = torch.tensor(0.0, device=device)
            if use_aux:
                aux_idxs = [i for i, x in enumerate(batch) if x["b_slots"] is not None]
                if aux_idxs:
                    h_l2 = all_h[K1 - 1]
                    pos_last = torch.tensor([p_lens[i] - 1 for i in aux_idxs], device=device)
                    b_logits = model.lm_head(h_l2[torch.tensor(aux_idxs, device=device), pos_last])
                    b_tgt = torch.tensor([batch[i]["b_slots"][0] for i in aux_idxs], device=device, dtype=torch.long)
                    loss_aux = F.cross_entropy(b_logits.float(), b_tgt)
            loss = loss_main + aux_w * loss_aux
        m = {"loss_main": float(loss_main.detach().item()), "loss_aux": float(loss_aux.detach().item())}
        m.update(diag)
        return loss, m

    elif mode in ("bridgecommit", "suffixcommit"):
        # ZERO extra parameters! Pure topological comparison:
        #   bridgecommit : [BOS, z_0..z_{M-1}, x_1..x_{pl-1}, y_0..y_{tl-1}]
        #   suffixcommit : [BOS, x_1..x_{pl-1}, z_0..z_{M-1}, y_0..y_{tl-1}]  (Coconut / Soft-Thinking baseline!)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z_slots, slot_logits, _ = ouro_multislot_phase1(
                model, [x["p_ids"] for x in batch], pad_id=pad_id, n_slots=n_slots, K1=K1, use_ckpt=True
            )  # (B, M, d), (B, M, V)

            S2 = max(n_slots + p_lens[i] + t_lens[i] for i in range(B))
            p2_embeds = torch.zeros((B, S2, d), device=device, dtype=torch.bfloat16)
            p2_attn = torch.zeros((B, S2), device=device, dtype=torch.long)
            labels = torch.full((B, S2), -100, device=device, dtype=torch.long)

            for i in range(B):
                pl, tl = p_lens[i], t_lens[i]
                pe = ouro.embed_tokens(torch.tensor(batch[i]["p_ids"], device=device)).to(torch.bfloat16)
                te = ouro.embed_tokens(torch.tensor(batch[i]["t_ids"], device=device)).to(torch.bfloat16)
                if mode == "bridgecommit":
                    p2_embeds[i, 0] = pe[0]
                    p2_embeds[i, 1 : 1 + n_slots] = z_slots[i]
                    if pl > 1:
                        p2_embeds[i, 1 + n_slots : n_slots + pl] = pe[1:pl]
                else:  # suffixcommit
                    p2_embeds[i, :pl] = pe
                    p2_embeds[i, pl : pl + n_slots] = z_slots[i]
                p2_embeds[i, n_slots + pl : n_slots + pl + tl] = te
                p2_attn[i, : n_slots + pl + tl] = 1
                labels[i, n_slots + pl : n_slots + pl + tl] = torch.tensor(batch[i]["t_ids"], device=device)

            if verify_align:
                assert labels[0][labels[0] != -100].tolist() == batch[0]["t_ids"]

            drop_bias = (
                sample_prompt_drop_bias(p_lens, S2, p2_drop, device, prefix_shift=(n_slots if mode == "bridgecommit" else 0))
                if p2_drop > 0
                else None
            )
            h_final, _, _ = run_ouro_loops(
                model, p2_embeds, p2_attn, n_loops=K2, extra_key_bias=drop_bias, use_ckpt=True
            )
            logits_f = model.lm_head(h_final[:, :-1])
            loss_main = F.cross_entropy(logits_f.float().reshape(-1, logits_f.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100)

            loss_aux = torch.tensor(0.0, device=device)
            if use_aux:
                aux_idxs = [i for i, x in enumerate(batch) if x["b_slots"] is not None]
                if aux_idxs:
                    sl = slot_logits[aux_idxs]
                    bt = torch.tensor([batch[i]["b_slots"][:n_slots] for i in aux_idxs], device=device, dtype=torch.long)
                    loss_aux = F.cross_entropy(sl.float().reshape(-1, sl.size(-1)), bt.reshape(-1))
            loss = loss_main + aux_w * loss_aux
        return loss, {"loss_main": float(loss_main.detach().item()), "loss_aux": float(loss_aux.detach().item())}

    raise ValueError(f"Unknown cfg: {cfg}")


@torch.no_grad()
def greedy_generate_arm(
    cfg: Dict[str, Any],
    model: nn.Module,
    aux_module: Optional[nn.Module],
    tokenizer: Any,
    prompts: List[str],
    max_new_tokens: int = 16,
    batch_size: int = 24,
) -> Tuple[List[str], List[str], List[int]]:
    """Returns (generated_texts, decoded_phase1_bridges, final_first_top1_ids)."""
    device = next(model.parameters()).device
    family = cfg["family"]
    mode = cfg["mode"]
    n_slots = cfg.get("n_slots", 1)
    R = cfg.get("R", 4)
    K1, K2 = R // 2, R - R // 2
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    all_texts, all_bridges, all_fin_top1 = [], [], []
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
                gen_ids = [[] for _ in range(B)]
                done = [False] * B
                for step in range(max_new_tokens):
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
                        if step == 0:
                            all_bridges.append("")
                            all_fin_top1.append(nxt)
                        gen_ids[i].append(nxt)
                        if nxt == eos_id:
                            done[i] = True
                        else:
                            seq_ids[i].append(nxt)
                    if all(done):
                        break
                all_texts.extend(tokenizer.decode(g, skip_special_tokens=True) for g in gen_ids)

            elif family == "huginn":
                wte = model.transformer.wte.weight
                d = wte.shape[1]
                if mode == "bridgecommit":
                    z_slots, slot_logits = huginn_multislot_phase1(model, p_ids_list, n_slots=n_slots, num_steps_p1=(4, 4))
                    for i in range(B):
                        toks = torch.argmax(slot_logits[i], dim=-1).tolist()
                        all_bridges.append(tokenizer.decode(toks, skip_special_tokens=True))
                    seq_embeds = []
                    for i, ids in enumerate(p_ids_list):
                        pe = F.embedding(torch.tensor(ids, device=device), wte).to(torch.bfloat16)
                        seq_embeds.append(torch.cat([pe[:1], z_slots[i], pe[1:]], dim=0))
                    n_steps = (4, 4)
                else:
                    seq_embeds = [F.embedding(torch.tensor(ids, device=device), wte).to(torch.bfloat16) for ids in p_ids_list]
                    # Mid-loop probe at r=8
                    ml0 = max(s.shape[0] for s in seq_embeds)
                    pad0 = torch.zeros((B, ml0, d), device=device, dtype=torch.bfloat16)
                    for i, s in enumerate(seq_embeds):
                        pad0[i, : s.shape[0]] = s
                    hm = huginn_forward_embeds(model, pad0, num_steps=(8, 0))
                    for i, s in enumerate(seq_embeds):
                        all_bridges.append(tokenizer.decode([int(torch.argmax(model.lm_head(hm[i, s.shape[0] - 1])).item())]))
                    n_steps = (16, 0)

                gen_ids = [[] for _ in range(B)]
                done = [False] * B
                for step in range(max_new_tokens):
                    ml = max(s.shape[0] for s in seq_embeds)
                    padded = torch.zeros((B, ml, d), device=device, dtype=torch.bfloat16)
                    for i, s in enumerate(seq_embeds):
                        padded[i, : s.shape[0]] = s
                    h_out = huginn_forward_embeds(model, padded, num_steps=n_steps)
                    for i in range(B):
                        if done[i]:
                            continue
                        nxt = int(torch.argmax(model.lm_head(h_out[i, seq_embeds[i].shape[0] - 1])).item())
                        if step == 0:
                            all_fin_top1.append(nxt)
                        gen_ids[i].append(nxt)
                        if nxt == eos_id:
                            done[i] = True
                        else:
                            ne = F.embedding(torch.tensor([nxt], device=device), wte).to(torch.bfloat16)
                            seq_embeds[i] = torch.cat([seq_embeds[i], ne], dim=0)
                    if all(done):
                        break
                all_texts.extend(tokenizer.decode(g, skip_special_tokens=True) for g in gen_ids)

            else:  # ouro family
                ouro = model.model
                d = model.config.hidden_size
                if mode in ("bridgecommit", "suffixcommit"):
                    z_slots, slot_logits, _ = ouro_multislot_phase1(model, p_ids_list, pad_id=pad_id, n_slots=n_slots, K1=K1, use_ckpt=False)
                    for i in range(B):
                        toks = torch.argmax(slot_logits[i], dim=-1).tolist()
                        all_bridges.append(tokenizer.decode(toks, skip_special_tokens=True))
                    seq_embeds = []
                    for i, ids in enumerate(p_ids_list):
                        pe = ouro.embed_tokens(torch.tensor(ids, device=device)).to(torch.bfloat16)
                        if mode == "bridgecommit":
                            seq_embeds.append(torch.cat([pe[:1], z_slots[i], pe[1:]], dim=0))
                        else:
                            seq_embeds.append(torch.cat([pe, z_slots[i]], dim=0))
                    gen_ids = [[] for _ in range(B)]
                    done = [False] * B
                    for step in range(max_new_tokens):
                        ml = max(e.shape[0] for e in seq_embeds)
                        padded = torch.zeros((B, ml, d), device=device, dtype=torch.bfloat16)
                        att = torch.zeros((B, ml), device=device, dtype=torch.long)
                        for i, e in enumerate(seq_embeds):
                            padded[i, : e.shape[0]] = e
                            att[i, : e.shape[0]] = 1
                        h_out, _, _ = run_ouro_loops(model, padded, att, n_loops=K2, use_ckpt=False)
                        for i in range(B):
                            if done[i]:
                                continue
                            nxt = int(torch.argmax(model.lm_head(h_out[i, seq_embeds[i].shape[0] - 1])).item())
                            if step == 0:
                                all_fin_top1.append(nxt)
                            gen_ids[i].append(nxt)
                            if nxt == eos_id:
                                done[i] = True
                            else:
                                ne = ouro.embed_tokens(torch.tensor([nxt], device=device)).to(torch.bfloat16)
                                seq_embeds[i] = torch.cat([seq_embeds[i], ne], dim=0)
                        if all(done):
                            break
                    all_texts.extend(tokenizer.decode(g, skip_special_tokens=True) for g in gen_ids)
                else:
                    seq_ids = [list(x) for x in p_ids_list]
                    gen_ids = [[] for _ in range(B)]
                    done = [False] * B
                    for step in range(max_new_tokens):
                        ml = max(len(s) for s in seq_ids)
                        in_t = torch.full((B, ml), pad_id, device=device, dtype=torch.long)
                        att = torch.zeros((B, ml), device=device, dtype=torch.long)
                        for i, s in enumerate(seq_ids):
                            in_t[i, : len(s)] = torch.tensor(s, device=device)
                            att[i, : len(s)] = 1
                        emb = ouro.embed_tokens(in_t).to(torch.bfloat16)
                        h_out, all_h, _ = run_ouro_loops(
                            model, emb, att, n_loops=R, disco_gate=aux_module if mode == "discoloop" else None, use_ckpt=False, return_all_loops=(step == 0)
                        )
                        for i in range(B):
                            if step == 0:
                                l2 = int(torch.argmax(model.lm_head(all_h[K1 - 1][i, len(seq_ids[i]) - 1])).item())
                                all_bridges.append(tokenizer.decode([l2]))
                            if done[i]:
                                continue
                            nxt = int(torch.argmax(model.lm_head(h_out[i, len(seq_ids[i]) - 1])).item())
                            if step == 0:
                                all_fin_top1.append(nxt)
                            gen_ids[i].append(nxt)
                            if nxt == eos_id:
                                done[i] = True
                            else:
                                seq_ids[i].append(nxt)
                        if all(done):
                            break
                    all_texts.extend(tokenizer.decode(g, skip_special_tokens=True) for g in gen_ids)

    return all_texts, all_bridges, all_fin_top1


@torch.no_grad()
def run_causal_swap(
    cfg: Dict[str, Any],
    model: nn.Module,
    aux_module: Optional[nn.Module],
    tokenizer: Any,
    test_nocot: List[Example],
    n_pairs: int = 100,
) -> Dict[str, float]:
    family = cfg["family"]
    if family == "dense":
        return {"skipped_dense": 1.0}
    device = next(model.parameters()).device
    mode = cfg["mode"]
    n_slots = cfg.get("n_slots", 1)
    R = cfg.get("R", 4)
    K1, K2 = R // 2, R - R // 2
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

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

            if family == "huginn":
                wte = model.transformer.wte.weight
                peA = F.embedding(torch.tensor(idsA, device=device), wte).to(torch.bfloat16)
                if mode == "bridgecommit":
                    zA, _ = huginn_multislot_phase1(model, [idsA], n_slots=n_slots, num_steps_p1=(4, 4))
                    zB, _ = huginn_multislot_phase1(model, [idsB], n_slots=n_slots, num_steps_p1=(4, 4))
                    p_base = int(torch.argmax(model.lm_head(huginn_forward_embeds(model, torch.cat([peA[:1], zA[0], peA[1:]], 0).unsqueeze(0), (4, 4))[0, -1])).item())
                    p_swap = int(torch.argmax(model.lm_head(huginn_forward_embeds(model, torch.cat([peA[:1], zB[0], peA[1:]], 0).unsqueeze(0), (4, 4))[0, -1])).item())
                    # Zero-out e1 embedding as clean e1-mask analogue on Huginn
                    peA_m = peA.clone()
                    if spanA is not None:
                        peA_m[max(1, spanA[0]) : min(len(idsA) - 1, spanA[1])] = 0.0
                    p_m_ctrl = int(torch.argmax(model.lm_head(huginn_forward_embeds(model, torch.cat([peA_m[:1], zA[0], peA_m[1:]], 0).unsqueeze(0), (4, 4))[0, -1])).item())
                    p_m_swap = int(torch.argmax(model.lm_head(huginn_forward_embeds(model, torch.cat([peA_m[:1], zB[0], peA_m[1:]], 0).unsqueeze(0), (4, 4))[0, -1])).item())
                else:
                    p_base = int(torch.argmax(model.lm_head(huginn_forward_embeds(model, peA.unsqueeze(0), (16, 0))[0, -1])).item())
                    p_swap = p_base
                    p_m_ctrl = p_base
                    p_m_swap = p_base
            else:
                ouro = model.model
                tA = torch.tensor([idsA], device=device)
                tB = torch.tensor([idsB], device=device)
                embA = ouro.embed_tokens(tA).to(torch.bfloat16)
                embB = ouro.embed_tokens(tB).to(torch.bfloat16)
                LA = len(idsA)
                if mode in ("bridgecommit", "suffixcommit"):
                    zA, _, _ = ouro_multislot_phase1(model, [idsA], pad_id=pad_id, n_slots=n_slots, K1=K1, use_ckpt=False)
                    zB, _, _ = ouro_multislot_phase1(model, [idsB], pad_id=pad_id, n_slots=n_slots, K1=K1, use_ckpt=False)

                    def ev_c(z_in: torch.Tensor, mask_e1: bool) -> int:
                        if mode == "bridgecommit":
                            p2 = torch.cat([embA[:, :1], z_in, embA[:, 1:]], dim=1)
                            shift = n_slots
                        else:
                            p2 = torch.cat([embA, z_in], dim=1)
                            shift = 0
                        att2 = torch.ones((1, LA + n_slots), device=device, dtype=torch.long)
                        bias2 = torch.zeros((1, LA + n_slots), device=device, dtype=torch.bfloat16)
                        if mask_e1 and spanA is not None:
                            a0 = max(1 + shift, spanA[0] + shift)
                            a1 = min(LA - 1 + shift, spanA[1] + shift)
                            if a1 > a0:
                                bias2[0, a0:a1] = -1e4
                        ho, _, _ = run_ouro_loops(model, p2, att2, n_loops=K2, extra_key_bias=bias2, use_ckpt=False)
                        return int(torch.argmax(model.lm_head(ho[0, -1])).item())

                    p_base = ev_c(zA, False)
                    p_swap = ev_c(zB, False)
                    p_m_ctrl = ev_c(zA, True)
                    p_m_swap = ev_c(zB, True)
                else:
                    dg = aux_module if mode == "discoloop" else None
                    hA, _, _ = run_ouro_loops(model, embA, torch.ones_like(tA), n_loops=K1, disco_gate=dg, use_ckpt=False)
                    hB, _, _ = run_ouro_loops(model, embB, torch.ones_like(tB), n_loops=K1, disco_gate=dg, use_ckpt=False)

                    def ev_s(swap_last: bool, mask_e1: bool) -> int:
                        h = hA.clone()
                        if swap_last:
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

                    p_base = ev_s(False, False)
                    p_swap = ev_s(True, False)
                    p_m_ctrl = ev_s(False, True)
                    p_m_swap = ev_s(True, True)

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


@torch.no_grad()
def evaluate_arm(cfg: Dict[str, Any], model: nn.Module, aux_module: Optional[nn.Module], tokenizer: Any, splits: Dict[str, Any]) -> Dict[str, Any]:
    model.eval()
    if aux_module is not None:
        aux_module.eval()
    test_nocot: List[Example] = splits["test_nocot"]
    test_cot: List[Example] = splits["test_cot"]
    eval_a_map: Dict[str, Example] = splits["eval_a_by_bridge"]
    eval_b_map: Dict[str, Example] = splits["eval_b_by_bridge"]
    demo_eval: List[Example] = splits["demo_eval"]
    bs = 16 if cfg["family"] == "huginn" else 32

    gen_nc, p1_bridges, fin_top1 = greedy_generate_arm(cfg, model, aux_module, tokenizer, [ex.prompt for ex in test_nocot], max_new_tokens=16, batch_size=bs)
    strict_f, leak_f, any_f, is_1tok = [], [], [], []
    p1_exact = []
    for ex, g, pb in zip(test_nocot, gen_nc, p1_bridges):
        st, lk, an = score_strict_and_leak(g, ex.answer_gold, ex.bridge_gold)
        strict_f.append(st)
        leak_f.append(lk)
        any_f.append(an)
        blen = len(tokenizer.encode(" " + ex.bridge_gold, add_special_tokens=False))
        is_1tok.append(blen == 1)
        p1_exact.append(alias_in_text(pb, [ex.bridge_gold], max_chars=40))

    idx_1tok = [i for i, f in enumerate(is_1tok) if f]
    idx_mtok = [i for i, f in enumerate(is_1tok) if not f]

    bridges_ord = [ex.bridge_gold for ex in test_nocot]
    a_b = [b for b in bridges_ord if b in eval_a_map]
    gen_a, _, _ = greedy_generate_arm(cfg, model, aux_module, tokenizer, [eval_a_map[b].prompt for b in a_b], max_new_tokens=20, batch_size=bs)
    a_ok = {b: alias_in_text(g, [eval_a_map[b].answer_gold], max_chars=120) for b, g in zip(a_b, gen_a)}

    b_b = [b for b in bridges_ord if b in eval_b_map]
    gen_b, _, _ = greedy_generate_arm(cfg, model, aux_module, tokenizer, [eval_b_map[b].prompt for b in b_b], max_new_tokens=20, batch_size=bs)
    b_ok = {b: alias_in_text(g, [eval_b_map[b].answer_gold], max_chars=120) for b, g in zip(b_b, gen_b)}

    both_idx = [i for i, ex in enumerate(test_nocot) if a_ok.get(ex.bridge_gold, False) and b_ok.get(ex.bridge_gold, False)]
    gen_demo, _, _ = greedy_generate_arm(cfg, model, aux_module, tokenizer, [ex.prompt for ex in demo_eval], max_new_tokens=12, batch_size=bs)
    demo_st = sum(score_strict_and_leak(g, ex.answer_gold, ex.bridge_gold)[0] for ex, g in zip(demo_eval, gen_demo)) / len(demo_eval)

    gen_cot, _, _ = greedy_generate_arm(cfg, model, aux_module, tokenizer, [ex.prompt for ex in test_cot], max_new_tokens=28, batch_size=bs)
    cot_loose = sum(alias_in_text(g, [ex.answer_gold], max_chars=120) for ex, g in zip(test_cot, gen_cot)) / len(test_cot)

    swap_res = run_causal_swap(cfg, model, aux_module, tokenizer, test_nocot, n_pairs=100)
    n = len(test_nocot)
    return {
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


class LoRALinear(nn.Module):
    """Zero-dependency FP32 LoRA adapter over a frozen BF16 nn.Linear (zero bf16 rounding bug!)."""

    def __init__(self, base: nn.Linear, r: int = 64, alpha: float = 128.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scale = alpha / float(r)
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return out + delta.to(out.dtype)


def inject_huginn_lora(model: nn.Module, r: int = 64, alpha: float = 128.0) -> int:
    """Freeze base Huginn-3.5B in BF16 and wrap every transformer nn.Linear with FP32 LoRA."""
    for p in model.parameters():
        p.requires_grad = False
    replaced = 0
    for mod_name, mod in list(model.transformer.named_modules()):
        for child_name, child in list(mod.named_children()):
            if isinstance(child, nn.Linear):
                setattr(mod, child_name, LoRALinear(child, r=r, alpha=alpha))
                replaced += 1
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  [Huginn LoRA] Wrapped {replaced} Linear layers (r={r}, alpha={alpha}) -> {n_train/1e6:.2f}M FP32 trainable params", flush=True)
    return n_train


ARM_REGISTRY: Dict[str, Dict[str, Any]] = {
    # Track 1: Ouro-1.4B Multi-Slot + Mechanism Ablations
    "t1_multislot_M4_bridgecommit": {"model_id": "ByteDance/Ouro-1.4B", "family": "ouro", "mode": "bridgecommit", "n_slots": 4, "use_aux": True, "R": 4, "micro_batch": 8, "lr": 3e-5},
    "t1_zero_param_prefix_M1":      {"model_id": "ByteDance/Ouro-1.4B", "family": "ouro", "mode": "bridgecommit", "n_slots": 1, "use_aux": True, "R": 4, "micro_batch": 8, "lr": 3e-5},
    "t1_suffix_commit_M4":          {"model_id": "ByteDance/Ouro-1.4B", "family": "ouro", "mode": "suffixcommit", "n_slots": 4, "use_aux": True, "R": 4, "micro_batch": 8, "lr": 3e-5},
    "t1_zero_aux_drop_bc":          {"model_id": "ByteDance/Ouro-1.4B", "family": "ouro", "mode": "bridgecommit", "n_slots": 1, "use_aux": False, "p2_drop": 0.5, "R": 4, "micro_batch": 8, "lr": 3e-5},
    "t1_zero_aux_drop_disco":       {"model_id": "ByteDance/Ouro-1.4B", "family": "ouro", "mode": "discoloop", "n_slots": 1, "use_aux": False, "p2_drop": 0.5, "R": 4, "micro_batch": 8, "lr": 3e-5},
    "t1_zero_aux_drop_ouro":        {"model_id": "ByteDance/Ouro-1.4B", "family": "ouro", "mode": "native", "n_slots": 1, "use_aux": False, "p2_drop": 0.5, "R": 4, "micro_batch": 8, "lr": 3e-5},
    # Track 2: Cross-Scale (Ouro-2.6B UNTIED) & Cross-Family (Huginn-3.5B) & Dense (Qwen3-1.7B)
    "t2_ouro26b_bridgecommit_M4":   {"model_id": "ByteDance/Ouro-2.6B", "family": "ouro", "mode": "bridgecommit", "n_slots": 4, "use_aux": True, "R": 4, "micro_batch": 8, "lr": 2.5e-5},
    "t2_ouro26b_native_aux":        {"model_id": "ByteDance/Ouro-2.6B", "family": "ouro", "mode": "native", "n_slots": 1, "use_aux": True, "R": 4, "micro_batch": 8, "lr": 2.5e-5},
    "t2_ouro26b_discoloop_aux":     {"model_id": "ByteDance/Ouro-2.6B", "family": "ouro", "mode": "discoloop", "n_slots": 1, "use_aux": True, "R": 4, "micro_batch": 8, "lr": 2.5e-5},
    "t2_huginn35b_bridgecommit_M4": {"model_id": "tomg-group-umd/huginn-0125", "family": "huginn", "mode": "bridgecommit", "n_slots": 4, "use_aux": True, "R": 16, "micro_batch": 8, "lr": 2e-4, "use_lora": True},
    "t2_huginn35b_native_aux":      {"model_id": "tomg-group-umd/huginn-0125", "family": "huginn", "mode": "native", "n_slots": 1, "use_aux": True, "R": 16, "micro_batch": 8, "lr": 2e-4, "use_lora": True},
    "t2_qwen3_1p7b_dense":          {"model_id": "Qwen/Qwen3-1.7B-Base", "family": "dense", "mode": "native", "n_slots": 1, "use_aux": False, "R": 1, "micro_batch": 8, "lr": 3e-5},
}


def run_arm(arm_name: str, work_dir: Path, epochs: int = 1, seed: int = 42) -> Dict[str, Any]:
    cfg = ARM_REGISTRY[arm_name]
    out_dir = work_dir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"\n{'='*76}\nRUN ARM: {arm_name} | {cfg}\n{'='*76}", flush=True)
    set_seed(seed)
    device = torch.device("cuda")

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = tokenizer.pad_token_id

    repo = ensure_balesni_repo(work_dir)
    splits = build_balesni_splits(repo, tokenizer)
    print(f"  [{arm_name}] Balesni audit:", json.dumps(splits["audit"]), flush=True)
    pretok = pretokenize(splits["train"], tokenizer, max_slots=max(4, cfg.get("n_slots", 1)))

    # Load model: FP32 master weights for full-FT, or BF16 frozen base + FP32 LoRA r=64 for Huginn-3.5B
    use_lora = cfg.get("use_lora", False)
    load_kwargs: Dict[str, Any] = {"trust_remote_code": True, "torch_dtype": torch.bfloat16 if use_lora else torch.float32}
    if cfg["family"] == "ouro":
        load_kwargs["attn_implementation"] = "sdpa"
    model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], **load_kwargs).to(device)
    if use_lora and cfg["family"] == "huginn":
        inject_huginn_lora(model, r=64, alpha=128.0)
        model.to(device)
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    aux_module: Optional[nn.Module] = None
    if cfg["mode"] == "discoloop":
        aux_module = DiscoLoopGate(model.config.hidden_size).to(device)

    param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": cfg["lr"], "weight_decay": 0.01}]
    if aux_module is not None:
        param_groups.append({"params": list(aux_module.parameters()), "lr": 3e-3, "weight_decay": 0.0})

    import bitsandbytes as bnb
    optimizer = bnb.optim.PagedAdamW8bit(param_groups)

    eff_batch = 64
    micro_batch = cfg["micro_batch"]
    n_train = len(pretok)
    steps_per_ep = math.ceil(n_train / eff_batch)
    total_steps = steps_per_ep * epochs
    warmup_steps = max(10, int(0.05 * total_steps))

    def lr_scale(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    rng = random.Random(seed)
    gstep = 0
    verified = False
    train_log = []
    model.train()
    if aux_module is not None:
        aux_module.train()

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
            last_m = {}
            for ch in chunks:
                loss, m = compute_batch_loss(cfg, model, aux_module, [pretok[i] for i in ch], device, pad_id, verify_align=(not verified))
                verified = True
                (loss / len(chunks)).backward()
                sm += m["loss_main"] / len(chunks)
                sa += m["loss_aux"] / len(chunks)
                last_m = m
            all_p = list(model.parameters()) + (list(aux_module.parameters()) if aux_module is not None else [])
            torch.nn.utils.clip_grad_norm_(all_p, 1.0)
            sc = lr_scale(gstep)
            optimizer.param_groups[0]["lr"] = cfg["lr"] * sc
            if aux_module is not None:
                optimizer.param_groups[1]["lr"] = 3e-3 * sc
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            gstep += 1
            log_every = 50 if "Ouro-2.6B" in cfg["model_id"] else 250
            if gstep == 1 or gstep % log_every == 0 or gstep == total_steps:
                print(f"  [{arm_name}] ep {ep+1}/{epochs} step {gstep}/{total_steps} main={sm:.4f} aux={sa:.4f} ({time.time()-t0:.0f}s)", flush=True)
                train_log.append({"step": gstep, "loss_main": round(sm, 4), "loss_aux": round(sa, 4)})

        ev = evaluate_arm(cfg, model, aux_module, tokenizer, splits)
        res = {
            "arm_name": arm_name,
            "cfg": cfg,
            "epoch": ep + 1,
            "extra_params": sum(p.numel() for p in aux_module.parameters()) if aux_module is not None else 0,
            "elapsed_sec": round(time.time() - t0, 1),
            "gpu": torch.cuda.get_device_name(0),
            "audit": splits["audit"],
            "train_log": train_log,
            "eval": ev,
        }
        save_json(out_dir / f"{arm_name}_ep{ep+1}.json", res)
        print(
            f"  >>> EP{ep+1} [{arm_name}]: atomic=({ev['atomic_a_undemoed']:.3f}/{ev['atomic_b_undemoed']:.3f}) | "
            f"UNSEEN_STRICT={ev['unseen_2hop_strict']:.3f} (1tok={ev['unseen_2hop_strict_1tok_bridges']:.3f}, "
            f"mtok={ev['unseen_2hop_strict_multitok_bridges']:.3f}) LEAK={ev['unseen_2hop_leak']:.3f} | "
            f"P1_bridge={ev['phase1_bridge_em']:.3f} demoed={ev['demoed_2hop_strict']:.3f} cot={ev['unseen_2hop_cot_loose']:.3f} | "
            f"swap(nomask={ev['causal_swap'].get('swap_nomask_flip_B',0):.3f}, e1mask={ev['causal_swap'].get('e1mask_swap_flip_B',0):.3f})",
            flush=True,
        )
        model.train()
        if aux_module is not None:
            aux_module.train()

    del model, aux_module, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, default="/home/ubuntu/p9_full")
    ap.add_argument("--arms", type=str, required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    for arm in args.arms.split(","):
        arm = arm.strip()
        if arm:
            run_arm(arm, work_dir, epochs=args.epochs, seed=args.seed)


if __name__ == "__main__":
    main()
