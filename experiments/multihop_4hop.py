#!/usr/bin/env python3
"""Track 4: True 3-Hop OOD Composition & ZERO-SHOT 4-Hop Test-Time Depth Extrapolation
(R = 4 -> 6 -> 8 loops on ByteDance/Ouro-1.4B - Directly Answering DiscoLoop §6's Open Problem.).

Zero-Leakage Two-Graph 4-Hop Natural-Language Benchmark:
- Graph A (Train): 300 fictional 4-hop chains a -> b -> c -> d -> e
- Graph B (OOD Test): 150 strictly entity-disjoint fictional 4-hop chains a' -> b' -> c' -> d' -> e'
  (Hard programmatic assert of 0 entity overlap between Graph A and Graph B.)
- Relations:
    r1 (partner):  "Who is the partner of {X}?"  -> {Y}
    r2 (mentor):   "Who is the mentor of {X}?"   -> {Y}
    r3 (employer): "What is the employer of {X}?" -> {Y}
    r4 (city):     "What is the home city of {X}?" -> {Y}
- Training includes:
    1. ALL atomic facts of Graph A AND Graph B (10 paraphrased templates each -> 100% single-hop recall)
    2. Compositional 2-hop AND 3-hop queries from Graph A ONLY (ZERO compositions on Graph B. ZERO 4-hop anywhere in training.)
       - On BridgeCommit: iterative Virtual-Prefix KV Commit across hop phases.
         * 2-hop (R=4, 2 phases x 2 loops): Phase 1 commits z1 (=b) -> Phase 2 outputs c.
         * 3-hop (R=6, 3 phases x 2 loops): Phase 1 commits z1 (=b) -> Phase 2 commits z2 (=c) -> Phase 3 outputs d.
         * ZERO-SHOT 4-hop (R=8, 4 phases x 2 loops - NEVER SEEN IN TRAINING.):
             Phase 1 commits z1 (=b) -> Phase 2 commits z2 (=c) -> Phase 3 commits z3 (=d) -> Phase 4 outputs e.
- Also tests Regime 4B (PURE ZERO-SHOT 3-HOP from 2-Hop-Only training) on BridgeCommit vs DiscoLoop vs Native Ouro.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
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
    ouro_multislot_phase1,
    run_ouro_loops,
    save_json,
    score_strict_and_leak,
    set_seed,
)

MODEL_ID = "ByteDance/Ouro-1.4B"


def sample_clean_entity_vocab(tokenizer: Any, n_needed: int, seed: int = 42) -> List[str]:
    """Sample distinct capitalized alphabetic English words from Ouro's tokenizer vocabulary
    (guaranteed clean 1-token entities matching Balesni/DiscoLoop cleanliness, zero duplicates).
    """
    vocab = tokenizer.get_vocab()
    cands = []
    for tok, tid in vocab.items():
        s = tokenizer.decode([tid])
        if len(s) >= 4 and s[0] == " " and s[1:].isalpha() and s[1].isupper() and s[2:].islower():
            w = s[1:]
            if w.lower() not in {"who", "what", "where", "which", "when", "this", "that", "they", "them", "from", "with", "about", "answer", "direct", "city", "home", "mentor", "partner", "employer"}:
                if len(tokenizer.encode(" " + w, add_special_tokens=False)) == 1:
                    cands.append(w)
    cands = sorted(set(cands))
    rng = random.Random(seed)
    rng.shuffle(cands)
    assert len(cands) >= n_needed, f"Only {len(cands)} clean words, need {n_needed}"
    return cands[:n_needed]


R_TEMPLATES = {
    1: [
        ("Who is the partner of {x}?", "{y}"),
        ("Who is partnered with {x}?", "{y}"),
        ("Name the partner of {x}.", "{y}"),
        ("Who shares a partnership with {x}?", "{y}"),
        ("The partner of {x} is whom?", "{y}"),
        ("Which person is {x}'s partner?", "{y}"),
        ("Identify {x}'s partner.", "{y}"),
        ("Who serves as the partner of {x}?", "{y}"),
    ],
    2: [
        ("Who is the mentor of {x}?", "{y}"),
        ("Who mentors {x}?", "{y}"),
        ("Name the mentor of {x}.", "{y}"),
        ("Who guides {x} as mentor?", "{y}"),
        ("The mentor of {x} is whom?", "{y}"),
        ("Which person is {x}'s mentor?", "{y}"),
        ("Identify {x}'s mentor.", "{y}"),
        ("Who acts as the mentor of {x}?", "{y}"),
    ],
    3: [
        ("What is the employer of {x}?", "{y}"),
        ("Where is {x} employed?", "{y}"),
        ("Name the employer of {x}.", "{y}"),
        ("Which organization employs {x}?", "{y}"),
        ("The employer of {x} is what?", "{y}"),
        ("What company is {x}'s employer?", "{y}"),
        ("Identify {x}'s employer.", "{y}"),
        ("Which firm is the employer of {x}?", "{y}"),
    ],
    4: [
        ("What is the home city of {x}?", "{y}"),
        ("Which city is the home of {x}?", "{y}"),
        ("Name the home city of {x}.", "{y}"),
        ("In which home city is {x} based?", "{y}"),
        ("The home city of {x} is what?", "{y}"),
        ("What town is {x}'s home city?", "{y}"),
        ("Identify {x}'s home city.", "{y}"),
        ("Which city serves as the home city of {x}?", "{y}"),
    ],
}

# Compositional templates (BOTH Direct and Reverse English word orders!)
COMP_2HOP = [
    ("Who is the mentor of the partner of {a}?", 1, 2),
    ("What is the employer of the mentor of {a}?", 2, 3),
    ("What is the home city of the employer of {a}?", 3, 4),
]
COMP_3HOP = [
    ("What is the employer of the mentor of the partner of {a}?", 1, 2, 3),
    ("What is the home city of the employer of the mentor of {a}?", 2, 3, 4),
]
COMP_4HOP = [
    ("What is the home city of the employer of the mentor of the partner of {a}?", 1, 2, 3, 4),
]


def build_two_graph_4hop(tokenizer: Any, n_train_chains: int = 300, n_ood_chains: int = 150, include_3hop_train: bool = True, seed: int = 42) -> Dict[str, Any]:
    """Construct strictly entity-disjoint Graph A (train) and Graph B (OOD test) 4-hop chains.

    Notice: Every 2-hop / 3-hop / 4-hop query follows the EXACT SAME recursive relation-peeling rule:
      - Phase 1 resolves the innermost relation on {a} -> commits z1
      - Phase 2 resolves the next outer relation on z1 -> commits z2 (or outputs answer for 2-hop)
      - Phase 3 resolves the next outer relation on z2 -> commits z3 (or outputs answer for 3-hop)
      - Phase 4 resolves the outermost relation on z3 -> outputs answer for 4-hop!
    Because Graph A trains on ALL THREE 2-hop pairs (1->2, 2->3, 3->4) and BOTH 3-hop chains (1->2->3, 2->3->4),
    4-hop (1->2->3->4) on disjoint Graph B is 100% ZERO-SHOT DEPTH EXTRAPOLATION!
    """
    words = sample_clean_entity_vocab(tokenizer, (n_train_chains + n_ood_chains) * 5, seed=seed)
    chains_A = [words[i * 5 : (i + 1) * 5] for i in range(n_train_chains)]
    chains_B = [words[(n_train_chains + i) * 5 : (n_train_chains + i + 1) * 5] for i in range(n_ood_chains)]

    set_A = {w for ch in chains_A for w in ch}
    set_B = {w for ch in chains_B for w in ch}
    assert len(set_A & set_B) == 0, "Graph A and Graph B entity leakage!"

    train_items: List[Dict[str, Any]] = []
    # 1. ALL atomic facts from BOTH Graph A and Graph B (8 templates each = 24,000 atomic rows)
    for gname, chains in [("A", chains_A), ("B", chains_B)]:
        for ch in chains:
            for r_idx in (1, 2, 3, 4):
                x, y = ch[r_idx - 1], ch[r_idx]
                for qt, at in R_TEMPLATES[r_idx]:
                    train_items.append({
                        "kind": f"atom_{gname}",
                        "hops": 1,
                        "prompt": qt.format(x=x) + "\nAnswer:",
                        "target": " " + at.format(y=y),
                        "bridges": [],
                        "gold": y,
                    })

    # 2. Compositional demos from Graph A ONLY (repeated 6x so balanced with atomic facts!)
    for rep in range(6):
        for ch in chains_A:
            for qt, r1, r2 in COMP_2HOP:
                a, b, c = ch[r1 - 1], ch[r1], ch[r2]
                train_items.append({
                    "kind": "comp2_A",
                    "hops": 2,
                    "prompt": qt.format(a=a) + "\nDirect answer:",
                    "target": " " + c,
                    "bridges": [b],
                    "gold": c,
                })
            if include_3hop_train:
                for qt, r1, r2, r3 in COMP_3HOP:
                    a, b, c, d = ch[r1 - 1], ch[r1], ch[r2], ch[r3]
                    train_items.append({
                        "kind": "comp3_A",
                        "hops": 3,
                        "prompt": qt.format(a=a) + "\nDirect answer:",
                        "target": " " + d,
                        "bridges": [b, c],
                        "gold": d,
                    })

    # 3. Strictly OOD Evaluation Splits on Graph B (ZERO compositional training exposure!)
    eval_atom_B = []
    for ch in chains_B[:100]:
        for r_idx in (1, 2, 3, 4):
            eval_atom_B.append({"prompt": R_TEMPLATES[r_idx][0][0].format(x=ch[r_idx - 1]) + "\nAnswer:", "gold": ch[r_idx]})

    eval_2hop_B = [
        {"prompt": COMP_2HOP[0][0].format(a=ch[0]) + "\nDirect answer:", "bridges": [ch[1]], "gold": ch[2]}
        for ch in chains_B
    ]
    eval_3hop_B = [
        {"prompt": COMP_3HOP[0][0].format(a=ch[0]) + "\nDirect answer:", "bridges": [ch[1], ch[2]], "gold": ch[3]}
        for ch in chains_B
    ]
    eval_4hop_B = [
        {"prompt": COMP_4HOP[0][0].format(a=ch[0]) + "\nDirect answer:", "bridges": [ch[1], ch[2], ch[3]], "gold": ch[4]}
        for ch in chains_B
    ]

    audit = {
        "graph_A_chains": n_train_chains,
        "graph_B_ood_chains": n_ood_chains,
        "entity_overlap_A_B": len(set_A & set_B),
        "include_3hop_train": include_3hop_train,
        "include_4hop_train": False,
        "train_total": len(train_items),
    }
    print("Track 4 Zero-Leakage 4-Hop Audit:", json.dumps(audit, indent=2), flush=True)
    return {
        "train": train_items,
        "eval_atom_B": eval_atom_B,
        "eval_2hop_B": eval_2hop_B,
        "eval_3hop_B": eval_3hop_B,
        "eval_4hop_B": eval_4hop_B,
        "audit": audit,
    }


def pretok_4hop(items: List[Dict[str, Any]], tokenizer: Any) -> List[Dict[str, Any]]:
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    out = []
    for it in items:
        p = tokenizer.encode(it["prompt"], add_special_tokens=False)
        if not p or p[0] != bos_id:
            p = [bos_id] + p
        t = tokenizer.encode(it["target"], add_special_tokens=False) + [eos_id]
        b_ids = [tokenizer.encode(" " + b, add_special_tokens=False)[0] for b in it["bridges"]]
        out.append({"hops": it["hops"], "p_ids": p, "t_ids": t, "b_ids": b_ids})
    return out


def compute_multihop_loss(
    mode: str,
    model: nn.Module,
    aux_module: Optional[nn.Module],
    batch: List[Dict[str, Any]],
    device: torch.device,
    pad_id: int,
    K_per_hop: int = 2,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Train all items in a micro-batch grouped by identical hop count H in {1, 2, 3}.

    - bridgecommit: runs H-1 commit phases (each K=2 loops, prepending z^(h) right after prior z's!),
      then final phase (K=2 loops) on [BOS, z^(1), ..., z^(H-1), prompt, target]!
      Total loops = 2 * H (R=4 for 2-hop, R=6 for 3-hop, R=8 zero-shot for 4-hop!).
    - discoloop / native: runs exact same R = 2 * H total loops with identical bridge aux at loops 2, 4!
    """
    ouro = model.model
    d = model.config.hidden_size
    B = len(batch)
    H = batch[0]["hops"]
    assert all(x["hops"] == H for x in batch)
    R = max(4, K_per_hop * H)
    p_lens = [len(x["p_ids"]) for x in batch]
    t_lens = [len(x["t_ids"]) for x in batch]

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        if mode == "bridgecommit":
            n_commits = max(1, H - 1)  # 1 commit for atomic/2-hop, 2 commits for 3-hop
            prefix_z: Optional[torch.Tensor] = None
            loss_aux = torch.tensor(0.0, device=device)

            for h_idx in range(n_commits):
                z_step, l_step, _ = ouro_multislot_phase1(
                    model, [x["p_ids"] for x in batch], pad_id=pad_id, n_slots=1, K1=K_per_hop,
                    use_ckpt=True, extra_prefix_embeds=prefix_z,
                )  # (B, 1, d), (B, 1, V)
                prefix_z = z_step if prefix_z is None else torch.cat([prefix_z, z_step], dim=1)
                if H >= 2 and h_idx < len(batch[0]["b_ids"]):
                    bt = torch.tensor([x["b_ids"][h_idx] for x in batch], device=device, dtype=torch.long)
                    loss_aux = loss_aux + F.cross_entropy(l_step[:, 0, :].float(), bt) / n_commits

            M_tot = prefix_z.shape[1]
            S2 = max(M_tot + p_lens[i] + t_lens[i] for i in range(B))
            p2_e = torch.zeros((B, S2, d), device=device, dtype=torch.bfloat16)
            p2_a = torch.zeros((B, S2), device=device, dtype=torch.long)
            lbls = torch.full((B, S2), -100, device=device, dtype=torch.long)
            for i in range(B):
                pl, tl = p_lens[i], t_lens[i]
                pe = ouro.embed_tokens(torch.tensor(batch[i]["p_ids"], device=device)).to(torch.bfloat16)
                te = ouro.embed_tokens(torch.tensor(batch[i]["t_ids"], device=device)).to(torch.bfloat16)
                p2_e[i, 0] = pe[0]
                p2_e[i, 1 : 1 + M_tot] = prefix_z[i]
                if pl > 1:
                    p2_e[i, 1 + M_tot : M_tot + pl] = pe[1:pl]
                p2_e[i, M_tot + pl : M_tot + pl + tl] = te
                p2_a[i, : M_tot + pl + tl] = 1
                lbls[i, M_tot + pl : M_tot + pl + tl] = torch.tensor(batch[i]["t_ids"], device=device)
            hf, _, _ = run_ouro_loops(model, p2_e, p2_a, n_loops=K_per_hop, use_ckpt=True)
            loss_main = F.cross_entropy(model.lm_head(hf[:, :-1]).float().reshape(-1, model.config.vocab_size), lbls[:, 1:].reshape(-1), ignore_index=-100)
            loss = loss_main + 0.5 * loss_aux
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
            hf, all_h, _ = run_ouro_loops(
                model, ouro.embed_tokens(in_t).to(torch.bfloat16), att, n_loops=R,
                disco_gate=aux_module if mode == "discoloop" else None, use_ckpt=True, return_all_loops=(H >= 2),
            )
            loss_main = F.cross_entropy(model.lm_head(hf[:, :-1]).float().reshape(-1, model.config.vocab_size), lbls[:, 1:].reshape(-1), ignore_index=-100)
            loss_aux = torch.tensor(0.0, device=device)
            if H >= 2:
                idx_b = torch.arange(B, device=device)
                pos_l = torch.tensor([pl - 1 for pl in p_lens], device=device)
                for h_idx in range(H - 1):
                    loop_idx = (h_idx + 1) * K_per_hop - 1
                    bl = model.lm_head(all_h[loop_idx][idx_b, pos_l])
                    bt = torch.tensor([x["b_ids"][h_idx] for x in batch], device=device, dtype=torch.long)
                    loss_aux = loss_aux + F.cross_entropy(bl.float(), bt) / (H - 1)
            loss = loss_main + 0.5 * loss_aux
    return loss, {"loss_main": float(loss_main.detach().item()), "loss_aux": float(loss_aux.detach().item())}


@torch.no_grad()
def eval_hops(
    mode: str,
    model: nn.Module,
    aux_module: Optional[nn.Module],
    tokenizer: Any,
    items: List[Dict[str, Any]],
    H: int,
    K_per_hop: int = 2,
) -> Dict[str, Any]:
    device = next(model.parameters()).device
    ouro = model.model
    d = model.config.hidden_size
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    R = max(4, K_per_hop * H)
    strict_ok, leak_cnt, bridge_hits = 0, 0, [0] * max(0, H - 1)
    samples = []

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(items), 32):
            sub = items[start : start + 32]
            B = len(sub)
            p_ids_list = []
            for it in sub:
                ids = tokenizer.encode(it["prompt"], add_special_tokens=False)
                p_ids_list.append(ids if (ids and ids[0] == bos_id) else [bos_id] + ids)

            pred_bridges = [[] for _ in range(B)]
            if mode == "bridgecommit":
                n_commits = max(1, H - 1)
                prefix_z: Optional[torch.Tensor] = None
                for h_idx in range(n_commits):
                    z_step, l_step, _ = ouro_multislot_phase1(
                        model, p_ids_list, pad_id=pad_id, n_slots=1, K1=K_per_hop, use_ckpt=False, extra_prefix_embeds=prefix_z
                    )
                    prefix_z = z_step if prefix_z is None else torch.cat([prefix_z, z_step], dim=1)
                    if H >= 2:
                        for i in range(B):
                            pred_bridges[i].append(tokenizer.decode([int(torch.argmax(l_step[i, 0]).item())]).strip())
                M_tot = prefix_z.shape[1]
                ml = max(M_tot + len(ids) for ids in p_ids_list)
                p2_e = torch.zeros((B, ml, d), device=device, dtype=torch.bfloat16)
                p2_a = torch.zeros((B, ml), device=device, dtype=torch.long)
                last_idx = []
                for i, ids in enumerate(p_ids_list):
                    pe = ouro.embed_tokens(torch.tensor(ids, device=device)).to(torch.bfloat16)
                    p2_e[i, 0] = pe[0]
                    p2_e[i, 1 : 1 + M_tot] = prefix_z[i]
                    p2_e[i, 1 + M_tot : M_tot + len(ids)] = pe[1:]
                    p2_a[i, : M_tot + len(ids)] = 1
                    last_idx.append(M_tot + len(ids) - 1)
                ho, _, _ = run_ouro_loops(model, p2_e, p2_a, n_loops=K_per_hop, use_ckpt=False)
                preds = [tokenizer.decode([int(torch.argmax(model.lm_head(ho[i, last_idx[i]])).item())]) for i in range(B)]
            else:
                ml = max(len(ids) for ids in p_ids_list)
                in_t = torch.full((B, ml), pad_id, device=device, dtype=torch.long)
                att = torch.zeros((B, ml), device=device, dtype=torch.long)
                for i, ids in enumerate(p_ids_list):
                    in_t[i, : len(ids)] = torch.tensor(ids, device=device)
                    att[i, : len(ids)] = 1
                ho, all_h, _ = run_ouro_loops(
                    model, ouro.embed_tokens(in_t).to(torch.bfloat16), att, n_loops=R,
                    disco_gate=aux_module if mode == "discoloop" else None, use_ckpt=False, return_all_loops=(H >= 2)
                )
                if H >= 2:
                    for h_idx in range(H - 1):
                        li = (h_idx + 1) * K_per_hop - 1
                        for i in range(B):
                            pred_bridges[i].append(tokenizer.decode([int(torch.argmax(model.lm_head(all_h[li][i, len(p_ids_list[i]) - 1])).item())]).strip())
                preds = [tokenizer.decode([int(torch.argmax(model.lm_head(ho[i, len(p_ids_list[i]) - 1])).item())]) for i in range(B)]

            for i, it in enumerate(sub):
                gold = it["gold"]
                b_gold = it.get("bridges", [])
                ok = alias_in_text(preds[i], [gold], max_chars=24)
                lk = any(alias_in_text(preds[i], [bg], max_chars=24) for bg in b_gold)
                if ok and not lk:
                    strict_ok += 1
                if lk:
                    leak_cnt += 1
                for h_idx, bg in enumerate(b_gold):
                    if h_idx < len(pred_bridges[i]) and pred_bridges[i][h_idx].lower() == bg.lower():
                        bridge_hits[h_idx] += 1
                if len(samples) < 8:
                    samples.append({"gold": gold, "bridges_gold": b_gold, "bridges_pred": pred_bridges[i], "pred": preds[i].strip(), "ok": ok})

    n = max(1, len(items))
    return {
        "H": H,
        "R_loops": R,
        "strict_acc": round(strict_ok / n, 4),
        "leak_rate": round(leak_cnt / n, 4),
        "bridge_step_acc": [round(x / n, 4) for x in bridge_hits],
        "samples": samples,
    }


def run_track4_arm(arm_name: str, mode: str, include_3hop_train: bool, work_dir: Path, epochs: int = 2, seed: int = 42) -> Dict[str, Any]:
    out_dir = work_dir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"\n{'='*76}\nTRACK 4 ARM: {arm_name} (mode={mode}, train_3hop={include_3hop_train}, 4hop=ZERO-SHOT!)\n{'='*76}", flush=True)
    set_seed(seed)
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = tokenizer.pad_token_id

    data = build_two_graph_4hop(tokenizer, n_train_chains=300, n_ood_chains=150, include_3hop_train=include_3hop_train, seed=seed)
    pretok = pretok_4hop(data["train"], tokenizer)

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, trust_remote_code=True, torch_dtype=torch.float32, attn_implementation="sdpa").to(device)
    model.config.use_cache = False
    aux_module = DiscoLoopGate(model.config.hidden_size).to(device) if mode == "discoloop" else None

    param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": 3e-5, "weight_decay": 0.01}]
    if aux_module is not None:
        param_groups.append({"params": list(aux_module.parameters()), "lr": 3e-3, "weight_decay": 0.0})
    import bitsandbytes as bnb
    opt = bnb.optim.PagedAdamW8bit(param_groups)

    # Group micro-batches by hop count H so each micro-batch runs uniform H cleanly
    by_h: Dict[int, List[Dict[str, Any]]] = {1: [], 2: [], 3: []}
    for x in pretok:
        by_h[x["hops"]].append(x)

    micro_batch, grad_accum = 8, 8  # eff_batch = 64
    rng = random.Random(seed)
    all_micro = []
    for h_val, lst in by_h.items():
        if lst:
            rng.shuffle(lst)
            for k in range(0, len(lst) - micro_batch + 1, micro_batch):
                all_micro.append(lst[k : k + micro_batch])
    total_steps = (len(all_micro) // grad_accum) * epochs
    warmup = max(10, int(0.05 * total_steps))
    gstep = 0

    model.train()
    if aux_module is not None:
        aux_module.train()
    for ep in range(epochs):
        micro_list = []
        for h_val, lst in by_h.items():
            if lst:
                rng.shuffle(lst)
                for k in range(0, len(lst) - micro_batch + 1, micro_batch):
                    micro_list.append(lst[k : k + micro_batch])
        rng.shuffle(micro_list)
        opt.zero_grad(set_to_none=True)
        for s in range(0, len(micro_list) - grad_accum + 1, grad_accum):
            sm, sa = 0.0, 0.0
            for ch in micro_list[s : s + grad_accum]:
                loss, m = compute_multihop_loss(mode, model, aux_module, ch, device, pad_id)
                (loss / grad_accum).backward()
                sm += m["loss_main"] / grad_accum
                sa += m["loss_aux"] / grad_accum
            all_p = list(model.parameters()) + (list(aux_module.parameters()) if aux_module is not None else [])
            torch.nn.utils.clip_grad_norm_(all_p, 1.0)
            sc = (gstep + 1) / warmup if gstep < warmup else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (gstep - warmup) / max(1, total_steps - warmup))))
            opt.param_groups[0]["lr"] = 3e-5 * sc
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
    ev_atom = eval_hops(mode, model, aux_module, tokenizer, data["eval_atom_B"], H=1)
    ev_2 = eval_hops(mode, model, aux_module, tokenizer, data["eval_2hop_B"], H=2)
    ev_3 = eval_hops(mode, model, aux_module, tokenizer, data["eval_3hop_B"], H=3)
    ev_4 = eval_hops(mode, model, aux_module, tokenizer, data["eval_4hop_B"], H=4)

    res = {
        "arm_name": arm_name,
        "mode": mode,
        "include_3hop_train": include_3hop_train,
        "elapsed_sec": round(time.time() - t0, 1),
        "audit": data["audit"],
        "ood_atomic": ev_atom,
        "ood_2hop_R4": ev_2,
        "ood_3hop_R6": ev_3,
        "ood_4hop_R8_ZEROSHOT": ev_4,
    }
    save_json(out_dir / f"{arm_name}.json", res)
    print(
        f"  >>> TRACK4 [{arm_name}]: atom={ev_atom['strict_acc']:.3f} | 2hop_OOD(R=4)={ev_2['strict_acc']:.3f} | "
        f"3hop_OOD(R=6)={ev_3['strict_acc']:.3f} (bridges={ev_3['bridge_step_acc']}) | "
        f"4hop_ZERO_SHOT(R=8)={ev_4['strict_acc']:.3f} (bridges={ev_4['bridge_step_acc']})",
        flush=True,
    )
    del model, aux_module, opt
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, default="/home/ubuntu/p9_full")
    ap.add_argument("--arms", type=str, default="t4_3hop_bc,t4_3hop_disco,t4_3hop_native,t4_2hoponly_bc")
    ap.add_argument("--epochs", type=int, default=2)
    args = ap.parse_args()
    wd = Path(args.work_dir)
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        if arm == "t4_3hop_bc":
            run_track4_arm(arm, "bridgecommit", True, wd, epochs=args.epochs)
        elif arm == "t4_3hop_disco":
            run_track4_arm(arm, "discoloop", True, wd, epochs=args.epochs)
        elif arm == "t4_3hop_native":
            run_track4_arm(arm, "native", True, wd, epochs=args.epochs)
        elif arm == "t4_2hoponly_bc":
            run_track4_arm(arm, "bridgecommit", False, wd, epochs=args.epochs)


if __name__ == "__main__":
    main()
