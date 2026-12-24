#!/usr/bin/env python3
"""Experiment 2: Real-World Wikipedia Scale (Ouro-2.6B), 100-Hop Fixed-Slot Depth Extrapolation,
and General Reasoning Beyond Trivia (GSM8K Silent Math + CRUXEval Silent Python Execution).

Stages (all saved incrementally to --out-dir):
  1. `ouro26b_wiki` : ByteDance/Ouro-2.6B Untouched + Clean Track 3 v2 (BridgeCommit M=6 vs Native vs DiscoLoop)
                      on TwoHopFact (26 unseen relations, n=1200) + Zero-Shot SOCRATES (n=1200) + WT2/ARC-E/ARC-C + Real Swap
  2. `100hop`       : Fixed-Slot Overwrite BridgeCommit ([BOS, z_curr, prompt], 0 extra params, O(1) length)
                      trained ONLY on H in {1, 2, 3} on Graph A, tested ZERO-SHOT on disjoint Graph B at
                      H = 2, 3, 4, 10, 25, 50, 100 (R = 4 -> 200 loops.) vs Native Ouro & DiscoLoop.
  3. `gsm8k`        : Official openai/gsm8k (7,473 train / 1,319 full test) on Ouro-1.4B:
                      Untouched vs Native No-CoT (0 tokens) vs BridgeCommit M=16 No-CoT (0 tokens) vs Native Explicit CoT.
  4. `cruxeval`     : Official cruxeval-org/cruxeval (600 train / 200 strictly held-out test) on Ouro-1.4B:
                      Untouched vs Native No-CoT vs BridgeCommit M=12 No-CoT (with train-only sys.settrace midpoint aux).
"""
from __future__ import annotations

import argparse
import ast
import gc
import json
import math
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core_ops import (
    DifferentiableLoopCache,
    DiscoLoopGate,
    alias_in_text,
    ouro_multislot_phase1,
    run_ouro_loops,
    save_json,
    set_seed,
    soft_decode_topk,
)
from wikipedia_base import load_real_splits, run_real_arm
from wikipedia_twohopfact import filter_model_known_train_rows, load_real_splits_v2, run_v2_arm
from multihop_4hop import sample_clean_entity_vocab

OURO_14B = "ByteDance/Ouro-1.4B"
OURO_26B = "ByteDance/Ouro-2.6B"


# ==============================================================================
# STAGE 1: OURO-2.6B CLEAN REAL-WORLD WIKIPEDIA (TwoHopFact + SOCRATES + LM)
# ==============================================================================
def run_stage_ouro26b_wiki(out_dir: Path) -> None:
    print("\n" + "#" * 76 + "\nSTAGE 1: OURO-2.6B CLEAN REAL-WORLD WIKIPEDIA (TRACK 3 V2)\n" + "#" * 76, flush=True)
    # 1. Untouched Ouro-2.6B baseline on identical split
    splits_v1 = load_real_splits(seed=42, n_train_2hop=12000, n_eval_thf=1200, n_eval_soc=1200)
    run_real_arm("t3_26b_untouched_ouro", OURO_26B, "ouro", "native", splits_v1, out_dir, train=False)

    # 2. Clean Track 3 v2 (model-known train filter + identical raw R=4 lm_replay)
    splits_v2 = load_real_splits_v2(seed=42, n_eval_thf=1200, n_eval_soc=1200)
    known_train = filter_model_known_train_rows(OURO_26B, splits_v2["all_train_rows"], R=4, max_scan=24000, batch_size=32)

    # Slight LR adjustment for 48L Ouro-2.6B (matches Balesni 2.6B stability)
    run_v2_arm("t3v2_26b_bridgecommit_M6", OURO_26B, "bridgecommit", splits_v2, known_train, out_dir, n_slots=6, lr=1.5e-5, epochs=3)
    run_v2_arm("t3v2_26b_ouro_native_aux", OURO_26B, "native", splits_v2, known_train, out_dir, n_slots=1, lr=1.5e-5, epochs=3)
    run_v2_arm("t3v2_26b_discoloop_aux", OURO_26B, "discoloop", splits_v2, known_train, out_dir, n_slots=1, lr=1.5e-5, epochs=3)


# ==============================================================================
# STAGE 2: H = 2 -> 3 -> 4 -> 10 -> 25 -> 50 -> 100 FIXED-SLOT OVERWRITE DEPTH
# ==============================================================================
ATOM_TEMPLATES_100 = [
    "Next step after {x}?",
    "Who follows {x} in the chain?",
    "Successor of {x}?",
    "Advance one step from {x}.",
    "What comes right after {x}?",
    "Map {x} to its successor.",
]
CHAIN_PROMPT_100 = "Follow the chain from {x}.\nDirect answer:"


def build_100hop_benchmark(tokenizer: Any, seed: int = 42) -> Dict[str, Any]:
    """Strictly entity-disjoint Graph A (train: 500 nodes in 100 5-cycles) and
    Graph B (OOD test: 1,050 nodes in 10 105-cycles -> every 100-hop walk visits 101 DISTINCT nodes!).
    Training includes ONLY atomic facts (A & B) + H in {2, 3} compositions on Graph A ONLY!
    ZERO H >= 4 anywhere in training! ZERO compositions on Graph B!
    """
    words = sample_clean_entity_vocab(tokenizer, 1550, seed=seed + 7)
    nodes_A = words[:500]
    nodes_B = words[500:1550]
    assert len(set(nodes_A) & set(nodes_B)) == 0, "Entity leakage A vs B!"

    next_A: Dict[str, str] = {}
    for c in range(100):
        cyc = nodes_A[c * 5 : (c + 1) * 5]
        for k in range(5):
            next_A[cyc[k]] = cyc[(k + 1) % 5]

    next_B: Dict[str, str] = {}
    for c in range(10):
        cyc = nodes_B[c * 105 : (c + 1) * 105]
        for k in range(105):
            next_B[cyc[k]] = cyc[(k + 1) % 105]

    def walk(mp_d: Dict[str, str], start: str, H: int) -> List[str]:
        cur = start
        path = [cur]
        for _ in range(H):
            cur = mp_d[cur]
            path.append(cur)
        return path

    train_items: List[Dict[str, Any]] = []
    # 1. Atomic facts for BOTH A and B (6 templates each -> 9,300 rows)
    for gname, mp_d in [("A", next_A), ("B", next_B)]:
        for x, y in mp_d.items():
            for tmpl in ATOM_TEMPLATES_100:
                train_items.append({"kind": f"atom_{gname}", "hops": 1, "prompt": tmpl.format(x=x) + "\nAnswer:", "target": " " + y, "bridges": []})

    # 2. Compositional H=2 and H=3 ONLY on Graph A (6 repeats -> 6,000 rows)
    for _ in range(6):
        for x in nodes_A:
            p2 = walk(next_A, x, 2)
            train_items.append({"kind": "comp2_A", "hops": 2, "prompt": CHAIN_PROMPT_100.format(x=x), "target": " " + p2[2], "bridges": [p2[1]]})
            p3 = walk(next_A, x, 3)
            train_items.append({"kind": "comp3_A", "hops": 3, "prompt": CHAIN_PROMPT_100.format(x=x), "target": " " + p3[3], "bridges": [p3[1], p3[2]]})

    # 3. OOD Graph B test starts: 100 distinct starts (10 spaced per 105-cycle); verify every 100-hop walk has 101 unique nodes!
    test_starts_B = []
    for c in range(10):
        cyc = nodes_B[c * 105 : (c + 1) * 105]
        for j in range(10):
            s = cyc[j * 10]
            w100 = walk(next_B, s, 100)
            assert len(set(w100)) == 101, "Cycle revisit inside 100-hop walk!"
            test_starts_B.append({"start": s, "prompt": CHAIN_PROMPT_100.format(x=s), "path": w100})

    eval_atom_B = [{"prompt": ATOM_TEMPLATES_100[0].format(x=s["start"]) + "\nAnswer:", "gold": s["path"][1]} for s in test_starts_B]
    return {
        "train": train_items,
        "test_starts_B": test_starts_B,
        "eval_atom_B": eval_atom_B,
        "audit": {
            "graph_A_nodes": len(nodes_A),
            "graph_B_nodes": len(nodes_B),
            "entity_overlap_A_B": 0,
            "train_max_hops": 3,
            "test_max_hops": 100,
            "n_ood_walks": len(test_starts_B),
            "train_total": len(train_items),
        },
    }


def run_100hop_arm(arm_name: str, mode: str, out_dir: Path, epochs: int = 3, seed: int = 42) -> Dict[str, Any]:
    t0 = time.time()
    print(f"\n{'='*76}\n100-HOP ARM: {arm_name} (mode={mode}, train H<=3, test H up to 100 / R=200 loops!)\n{'='*76}", flush=True)
    set_seed(seed)
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(OURO_14B, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    data = build_100hop_benchmark(tokenizer, seed=seed)
    pretok = []
    for it in data["train"]:
        p = tokenizer.encode(it["prompt"], add_special_tokens=False)
        if not p or p[0] != bos_id:
            p = [bos_id] + p
        t = tokenizer.encode(it["target"], add_special_tokens=False) + [eos_id]
        b = [tokenizer.encode(" " + x, add_special_tokens=False)[0] for x in it["bridges"]]
        pretok.append({"hops": it["hops"], "p_ids": p, "t_ids": t, "b_ids": b})

    model = AutoModelForCausalLM.from_pretrained(OURO_14B, trust_remote_code=True, torch_dtype=torch.float32, attn_implementation="sdpa").to(device)
    model.config.use_cache = False
    aux_module = DiscoLoopGate(model.config.hidden_size).to(device) if mode == "discoloop" else None

    param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": 3e-5, "weight_decay": 0.01}]
    if aux_module is not None:
        param_groups.append({"params": list(aux_module.parameters()), "lr": 3e-3, "weight_decay": 0.0})
    import bitsandbytes as bnb
    opt = bnb.optim.PagedAdamW8bit(param_groups)

    by_h: Dict[int, List[Dict[str, Any]]] = {1: [], 2: [], 3: []}
    for x in pretok:
        by_h[x["hops"]].append(x)
    micro_batch, grad_accum = 8, 8
    rng = random.Random(seed)
    steps_per_ep = sum(len(v) // micro_batch for v in by_h.values()) // grad_accum
    total_steps = steps_per_ep * epochs
    warmup = max(10, int(0.05 * total_steps))
    ouro = model.model
    d = model.config.hidden_size
    gstep = 0
    model.train()
    if aux_module is not None:
        aux_module.train()

    for ep in range(epochs):
        micros = []
        for lst in by_h.values():
            rng.shuffle(lst)
            for k in range(0, len(lst) - micro_batch + 1, micro_batch):
                micros.append(lst[k : k + micro_batch])
        rng.shuffle(micros)
        opt.zero_grad(set_to_none=True)
        for s in range(0, len(micros) - grad_accum + 1, grad_accum):
            sm, sa = 0.0, 0.0
            for ch in micros[s : s + grad_accum]:
                H = ch[0]["hops"]
                B = len(ch)
                p_lens = [len(x["p_ids"]) for x in ch]
                t_lens = [len(x["t_ids"]) for x in ch]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if mode == "fixedslot_bc":
                        if H == 1:
                            # Atomic 1-hop runs clean K=2 loops (teaches exact f(x) lookup!)
                            seqs = [x["p_ids"] + x["t_ids"] for x in ch]
                            S = max(len(sq) for sq in seqs)
                            in_t = torch.full((B, S), pad_id, device=device, dtype=torch.long)
                            att = torch.zeros((B, S), device=device, dtype=torch.long)
                            lbls = torch.full((B, S), -100, device=device, dtype=torch.long)
                            for i, sq in enumerate(seqs):
                                in_t[i, : len(sq)] = torch.tensor(sq, device=device)
                                att[i, : len(sq)] = 1
                                lbls[i, p_lens[i] : len(sq)] = torch.tensor(ch[i]["t_ids"], device=device)
                            hf, _, _ = run_ouro_loops(model, ouro.embed_tokens(in_t).to(torch.bfloat16), att, n_loops=2, use_ckpt=True)
                            lm = F.cross_entropy(model.lm_head(hf[:, :-1]).float().reshape(-1, model.config.vocab_size), lbls[:, 1:].reshape(-1), ignore_index=-100)
                            la = torch.tensor(0.0, device=device)
                        else:
                            # FIXED-SLOT OVERWRITE: single register z_curr (B, 1, d) OVERWRITTEN each hop!
                            z_curr: Optional[torch.Tensor] = None
                            la = torch.tensor(0.0, device=device)
                            for h_idx in range(H - 1):
                                z_next, l_step, _ = ouro_multislot_phase1(
                                    model, [x["p_ids"] for x in ch], pad_id=pad_id, n_slots=1, K1=2,
                                    use_ckpt=True, extra_prefix_embeds=z_curr,
                                )
                                z_curr = z_next  # OVERWRITE single register! O(1) length forever!
                                bt = torch.tensor([x["b_ids"][h_idx] for x in ch], device=device, dtype=torch.long)
                                la = la + F.cross_entropy(l_step[:, 0, :].float(), bt) / (H - 1)
                            S2 = max(1 + p_lens[i] + t_lens[i] for i in range(B))
                            p2_e = torch.zeros((B, S2, d), device=device, dtype=torch.bfloat16)
                            p2_a = torch.zeros((B, S2), device=device, dtype=torch.long)
                            lbls = torch.full((B, S2), -100, device=device, dtype=torch.long)
                            for i in range(B):
                                pl, tl = p_lens[i], t_lens[i]
                                pe = ouro.embed_tokens(torch.tensor(ch[i]["p_ids"], device=device)).to(torch.bfloat16)
                                te = ouro.embed_tokens(torch.tensor(ch[i]["t_ids"], device=device)).to(torch.bfloat16)
                                p2_e[i, 0] = pe[0]
                                p2_e[i, 1:2] = z_curr[i]
                                if pl > 1:
                                    p2_e[i, 2 : 1 + pl] = pe[1:pl]
                                p2_e[i, 1 + pl : 1 + pl + tl] = te
                                p2_a[i, : 1 + pl + tl] = 1
                                lbls[i, 1 + pl : 1 + pl + tl] = torch.tensor(ch[i]["t_ids"], device=device)
                            hf, _, _ = run_ouro_loops(model, p2_e, p2_a, n_loops=2, use_ckpt=True)
                            lm = F.cross_entropy(model.lm_head(hf[:, :-1]).float().reshape(-1, model.config.vocab_size), lbls[:, 1:].reshape(-1), ignore_index=-100)
                        loss = lm + 0.5 * la
                    else:
                        R = 2 * H
                        seqs = [x["p_ids"] + x["t_ids"] for x in ch]
                        S = max(len(sq) for sq in seqs)
                        in_t = torch.full((B, S), pad_id, device=device, dtype=torch.long)
                        att = torch.zeros((B, S), device=device, dtype=torch.long)
                        lbls = torch.full((B, S), -100, device=device, dtype=torch.long)
                        for i, sq in enumerate(seqs):
                            in_t[i, : len(sq)] = torch.tensor(sq, device=device)
                            att[i, : len(sq)] = 1
                            lbls[i, p_lens[i] : len(sq)] = torch.tensor(ch[i]["t_ids"], device=device)
                        hf, all_h, _ = run_ouro_loops(
                            model, ouro.embed_tokens(in_t).to(torch.bfloat16), att, n_loops=R,
                            disco_gate=aux_module if mode == "discoloop" else None, use_ckpt=True, return_all_loops=(H >= 2),
                        )
                        lm = F.cross_entropy(model.lm_head(hf[:, :-1]).float().reshape(-1, model.config.vocab_size), lbls[:, 1:].reshape(-1), ignore_index=-100)
                        la = torch.tensor(0.0, device=device)
                        if H >= 2:
                            idx_b = torch.arange(B, device=device)
                            pos_l = torch.tensor([pl - 1 for pl in p_lens], device=device)
                            for h_idx in range(H - 1):
                                li = (h_idx + 1) * 2 - 1
                                bl = model.lm_head(all_h[li][idx_b, pos_l])
                                bt = torch.tensor([x["b_ids"][h_idx] for x in ch], device=device, dtype=torch.long)
                                la = la + F.cross_entropy(bl.float(), bt) / (H - 1)
                        loss = lm + 0.5 * la
                (loss / grad_accum).backward()
                sm += float(lm.detach().item()) / grad_accum
                sa += float(la.detach().item()) / grad_accum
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

    # Evaluate ZERO-SHOT depth extrapolation from H=1 all the way to H=100 (R=200 loops!) in ONE clean trajectory pass!
    model.eval()
    if aux_module is not None:
        aux_module.eval()
    eval_horizons = [2, 3, 4, 10, 25, 50, 100]
    test_starts = data["test_starts_B"]
    N = len(test_starts)
    horizon_hits = {h: 0 for h in eval_horizons}
    atom_hits = 0

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        # 1. Atomic Graph B check
        for start in range(0, len(data["eval_atom_B"]), 32):
            sub = data["eval_atom_B"][start : start + 32]
            p_ids = []
            for it in sub:
                ids = tokenizer.encode(it["prompt"], add_special_tokens=False)
                p_ids.append(ids if (ids and ids[0] == bos_id) else [bos_id] + ids)
            ml = max(len(x) for x in p_ids)
            in_t = torch.full((len(sub), ml), pad_id, device=device, dtype=torch.long)
            att = torch.zeros((len(sub), ml), device=device, dtype=torch.long)
            for i, ids in enumerate(p_ids):
                in_t[i, : len(ids)] = torch.tensor(ids, device=device)
                att[i, : len(ids)] = 1
            ho, _, _ = run_ouro_loops(model, ouro.embed_tokens(in_t).to(torch.bfloat16), att, n_loops=2, disco_gate=aux_module, use_ckpt=False)
            for i, it in enumerate(sub):
                pred = tokenizer.decode([int(torch.argmax(model.lm_head(ho[i, len(p_ids[i]) - 1])).item())]).strip()
                atom_hits += int(pred.lower() == it["gold"].lower())

        # 2. Multi-hop trajectory rollout up to H = 100 (R = 200 loops!)
        sample_trajs = []
        for start in range(0, N, 32):
            sub = test_starts[start : start + 32]
            B = len(sub)
            p_ids_list = []
            for it in sub:
                ids = tokenizer.encode(it["prompt"], add_special_tokens=False)
                p_ids_list.append(ids if (ids and ids[0] == bos_id) else [bos_id] + ids)

            if mode == "fixedslot_bc":
                z_curr: Optional[torch.Tensor] = None
                preds_by_h: Dict[int, List[str]] = {}
                for h_step in range(1, 101):
                    # Each hop runs K=2 loops on [BOS, z_curr, prompt] (or [BOS, prompt] for hop 1)
                    z_next, l_step, _ = ouro_multislot_phase1(
                        model, p_ids_list, pad_id=pad_id, n_slots=1, K1=2, use_ckpt=False, extra_prefix_embeds=z_curr
                    )
                    z_curr = z_next
                    if h_step in horizon_hits:
                        preds_h = [tokenizer.decode([int(torch.argmax(l_step[i, 0]).item())]).strip() for i in range(B)]
                        preds_by_h[h_step] = preds_h
                        for i, it in enumerate(sub):
                            horizon_hits[h_step] += int(preds_h[i].lower() == it["path"][h_step].lower())
                if len(sample_trajs) < 3:
                    for i in range(min(3 - len(sample_trajs), B)):
                        sample_trajs.append({
                            "start": sub[i]["start"],
                            "horizons": {str(h): {"gold": sub[i]["path"][h], "pred": preds_by_h[h][i]} for h in eval_horizons},
                        })
            else:
                # Native / DiscoLoop: run R = 200 loops and read out at loop 2*H - 1 for every H in eval_horizons!
                ml = max(len(x) for x in p_ids_list)
                in_t = torch.full((B, ml), pad_id, device=device, dtype=torch.long)
                att = torch.zeros((B, ml), device=device, dtype=torch.long)
                for i, ids in enumerate(p_ids_list):
                    in_t[i, : len(ids)] = torch.tensor(ids, device=device)
                    att[i, : len(ids)] = 1
                h = ouro.embed_tokens(in_t).to(torch.bfloat16)
                pos = torch.arange(ml, device=device).unsqueeze(0).expand(B, ml)
                pe = ouro.rotary_emb(h, pos)
                from core_ops import make_causal_4d_mask, run_one_ouro_loop
                m4d = make_causal_4d_mask(att, dtype=h.dtype)
                preds_by_h = {}
                for r in range(200):
                    # Ouro uses current_ut % 4 (its 4 learned loop norms / gates if any, or wraps cleanly)
                    h = run_one_ouro_loop(ouro, h, m4d, pos, pe, r % 4)
                    h_step = (r + 1) // 2
                    if (r + 1) % 2 == 0 and h_step in horizon_hits:
                        preds_h = [tokenizer.decode([int(torch.argmax(model.lm_head(h[i, len(p_ids_list[i]) - 1])).item())]).strip() for i in range(B)]
                        preds_by_h[h_step] = preds_h
                        for i, it in enumerate(sub):
                            horizon_hits[h_step] += int(preds_h[i].lower() == it["path"][h_step].lower())
                    if aux_module is not None and r < 199:
                        ph, _ = soft_decode_topk(h, model.lm_head.weight, ouro.embed_tokens.weight, k=128, match_embed_rms=False)
                        h = h + aux_module(ph) * ouro.norm(ph)
                if len(sample_trajs) < 3:
                    for i in range(min(3 - len(sample_trajs), B)):
                        sample_trajs.append({
                            "start": sub[i]["start"],
                            "horizons": {str(h): {"gold": sub[i]["path"][h], "pred": preds_by_h[h][i]} for h in eval_horizons},
                        })

    res = {
        "arm_name": arm_name,
        "mode": mode,
        "extra_params": sum(p.numel() for p in aux_module.parameters()) if aux_module is not None else 0,
        "elapsed_sec": round(time.time() - t0, 1),
        "audit": data["audit"],
        "ood_atomic_acc": round(atom_hits / len(data["eval_atom_B"]), 4),
        "ood_acc_by_hop": {str(h): round(horizon_hits[h] / N, 4) for h in eval_horizons},
        "sample_trajectories": sample_trajs,
    }
    save_json(out_dir / f"{arm_name}.json", res)
    print(f"  >>> 100-HOP [{arm_name}]: atom={res['ood_atomic_acc']:.3f} | acc_by_hop={res['ood_acc_by_hop']}", flush=True)
    del model, aux_module, opt
    gc.collect()
    torch.cuda.empty_cache()
    return res


def run_stage_100hop(out_dir: Path) -> None:
    print("\n" + "#" * 76 + "\nSTAGE 2: H = 2 -> 100 (R = 200 LOOPS) FIXED-SLOT DEPTH EXTRAPOLATION\n" + "#" * 76, flush=True)
    run_100hop_arm("j2_100hop_fixedslot_bc", "fixedslot_bc", out_dir, epochs=3)
    run_100hop_arm("j2_100hop_native", "native", out_dir, epochs=3)
    run_100hop_arm("j2_100hop_discoloop", "discoloop", out_dir, epochs=3)


# ==============================================================================
# STAGE 3: GSM8K SILENT LATENT MATH (OFFICIAL 7,473 TRAIN / 1,319 FULL TEST)
# ==============================================================================
def extract_gsm8k_num(text: str) -> Optional[str]:
    m = re.search(r"####\s*(-?[\d,\.]+)", text)
    if m:
        return m.group(1).replace(",", "").strip().rstrip(".")
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "").strip().rstrip(".") if nums else None


def extract_gsm8k_compact_bridge(ans: str) -> str:
    calcs = re.findall(r"<<([^>]+)>>", ans)
    if calcs:
        return "; ".join(c.strip() for c in calcs)
    lines = [ln.strip() for ln in ans.split("\n") if ln.strip() and not ln.strip().startswith("####")]
    return " ".join(lines)[:80]


@torch.no_grad()
def ouro_kv_greedy_gen(
    model: nn.Module,
    p_ids_list: List[List[int]],
    pad_id: int,
    eos_id: int,
    n_loops: int = 4,
    max_new_tokens: int = 24,
    extra_prefix_embeds: Optional[torch.Tensor] = None,
) -> List[List[int]]:
    """Fast, exact KV-cached greedy generation using Ouro's exact `run_ouro_loops` + `DifferentiableLoopCache`.
    Left-pads so every prompt ends at index T_max - 1; avoids any HF `model.generate` early-exit/cache quirks.
    """
    ouro = model.model
    device = next(model.parameters()).device
    B = len(p_ids_list)
    d = model.config.hidden_size
    prev_m = extra_prefix_embeds.shape[1] if extra_prefix_embeds is not None else 0
    eff_lens = [len(x) + prev_m for x in p_ids_list]
    T_max = max(eff_lens)

    p_embeds = torch.zeros((B, T_max, d), device=device, dtype=torch.bfloat16)
    attn_2d = torch.zeros((B, T_max), device=device, dtype=torch.long)
    pos_ids = torch.zeros((B, T_max), device=device, dtype=torch.long)
    for i, ids in enumerate(p_ids_list):
        L_eff = eff_lens[i]
        pad_l = T_max - L_eff
        raw_e = ouro.embed_tokens(torch.tensor(ids, device=device, dtype=torch.long)).to(torch.bfloat16)
        comb = torch.cat([raw_e[:1], extra_prefix_embeds[i].to(torch.bfloat16), raw_e[1:]], dim=0) if extra_prefix_embeds is not None else raw_e
        p_embeds[i, pad_l:] = comb
        attn_2d[i, pad_l:] = 1
        pos_ids[i, pad_l:] = torch.arange(L_eff, device=device, dtype=torch.long)

    kv = DifferentiableLoopCache()
    h0, _, _ = run_ouro_loops(model, p_embeds, attn_2d, n_loops=n_loops, use_ckpt=False, position_ids=pos_ids, past_key_value=kv)
    nxt = torch.argmax(model.lm_head(h0[:, -1, :]), dim=-1)
    gen: List[List[int]] = [[] for _ in range(B)]
    done = [False] * B
    for i in range(B):
        t = int(nxt[i].item())
        gen[i].append(t)
        if t == eos_id:
            done[i] = True

    cur_attn = attn_2d
    eff_lens_t = torch.tensor(eff_lens, device=device, dtype=torch.long)
    for step in range(1, max_new_tokens):
        if all(done):
            break
        cur_attn = torch.cat([cur_attn, torch.ones((B, 1), device=device, dtype=torch.long)], dim=1)
        cur_pos = (eff_lens_t + (step - 1)).unsqueeze(1)
        step_e = ouro.embed_tokens(nxt).unsqueeze(1).to(torch.bfloat16)
        hs, _, _ = run_ouro_loops(model, step_e, cur_attn, n_loops=n_loops, use_ckpt=False, position_ids=cur_pos, past_key_value=kv)
        nxt = torch.argmax(model.lm_head(hs[:, 0, :]), dim=-1)
        for i in range(B):
            if not done[i]:
                t = int(nxt[i].item())
                gen[i].append(t)
                if t == eos_id:
                    done[i] = True
    return gen


@torch.no_grad()
def eval_gsm8k_arm(
    mode: str, model: nn.Module, tokenizer: Any, test_rows: List[Dict[str, Any]], n_slots: int = 16, max_new: int = 12, batch_size: int = 32
) -> Dict[str, Any]:
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    suffix = "\nStep-by-step solution:" if mode == "cot" else "\nDirect answer:"
    prompts = [f"Question: {r['question']}{suffix}" for r in test_rows]
    golds = [extract_gsm8k_num(r["answer"]) for r in test_rows]

    torch.cuda.synchronize()
    t_eval0 = time.time()
    gens, p1_bridges, tok_counts = [], [], []

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(prompts), batch_size):
            bp = prompts[start : start + batch_size]
            B = len(bp)
            p_ids_list = []
            for p in bp:
                ids = tokenizer.encode(p, add_special_tokens=False)
                p_ids_list.append(ids if (ids and ids[0] == bos_id) else [bos_id] + ids)

            if mode == "bridgecommit":
                z_slots, slot_logits, _ = ouro_multislot_phase1(model, p_ids_list, pad_id=pad_id, n_slots=n_slots, K1=2, use_ckpt=False)
                for i in range(B):
                    p1_bridges.append(tokenizer.decode(torch.argmax(slot_logits[i], dim=-1).tolist(), skip_special_tokens=True))
                gen = ouro_kv_greedy_gen(model, p_ids_list, pad_id=pad_id, eos_id=eos_id, n_loops=2, max_new_tokens=max_new, extra_prefix_embeds=z_slots)
            else:
                p1_bridges.extend([""] * B)
                gen = ouro_kv_greedy_gen(model, p_ids_list, pad_id=pad_id, eos_id=eos_id, n_loops=4, max_new_tokens=max_new, extra_prefix_embeds=None)

            for g in gen:
                tok_counts.append(len(g))
                gens.append(tokenizer.decode(g, skip_special_tokens=True))

    torch.cuda.synchronize()
    eval_sec = time.time() - t_eval0

    hits = 0
    samples = []
    for i, (g, gold) in enumerate(zip(gens, golds)):
        pred = extract_gsm8k_num(g)
        ok = False
        if pred is not None and gold is not None:
            try:
                ok = abs(float(pred) - float(gold)) < 1e-4
            except Exception:
                ok = pred == gold
        hits += int(ok)
        if len(samples) < 10:
            samples.append({"q": test_rows[i]["question"][:90], "gold": gold, "pred": pred, "p1_bridge": p1_bridges[i][:80], "gen": g[:90], "ok": ok})

    return {
        "n_test": len(test_rows),
        "exact_acc": round(hits / len(test_rows), 4),
        "mean_emitted_tokens": round(sum(tok_counts) / len(tok_counts), 2),
        "eval_sec": round(eval_sec, 1),
        "ms_per_query_batched": round(1000.0 * eval_sec / len(test_rows), 2),
        "samples": samples,
    }


def run_gsm8k_arm(arm_name: str, mode: str, out_dir: Path, train: bool = True, n_slots: int = 16, epochs: int = 3, seed: int = 42) -> Dict[str, Any]:
    t0 = time.time()
    print(f"\n{'='*76}\nGSM8K ARM: {arm_name} (mode={mode}, train={train}, M={n_slots})\n{'='*76}", flush=True)
    set_seed(seed)
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(OURO_14B, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    ds_tr = list(load_dataset("openai/gsm8k", "main", split="train"))
    ds_te = list(load_dataset("openai/gsm8k", "main", split="test"))

    model = AutoModelForCausalLM.from_pretrained(
        OURO_14B, trust_remote_code=True, torch_dtype=(torch.float32 if train else torch.bfloat16), attn_implementation="sdpa"
    ).to(device)
    model.config.use_cache = False

    if train:
        pretok = []
        for r in ds_tr:
            gold = extract_gsm8k_num(r["answer"])
            if gold is None:
                continue
            if mode == "cot":
                prompt = f"Question: {r['question']}\nStep-by-step solution:"
                target = " " + r["answer"].strip()
                b_slots = None
            else:
                prompt = f"Question: {r['question']}\nDirect answer:"
                target = f" #### {gold}"
                bridge_txt = extract_gsm8k_compact_bridge(r["answer"])
                bt = tokenizer.encode(" " + bridge_txt, add_special_tokens=False)
                b_slots = (bt[:n_slots] + [eos_id] * n_slots)[:n_slots] if bt else None
            p_ids = tokenizer.encode(prompt, add_special_tokens=False)
            if not p_ids or p_ids[0] != bos_id:
                p_ids = [bos_id] + p_ids
            t_ids = tokenizer.encode(target, add_special_tokens=False)[:220] + [eos_id]
            pretok.append({"p_ids": p_ids, "t_ids": t_ids, "b_slots": b_slots})

        import bitsandbytes as bnb
        opt = bnb.optim.PagedAdamW8bit([{"params": [p for p in model.parameters() if p.requires_grad], "lr": 2e-5, "weight_decay": 0.01}])
        eff_batch, micro_batch = 64, 4
        total_steps = math.ceil(len(pretok) / eff_batch) * epochs
        warmup = max(10, int(0.05 * total_steps))
        ouro = model.model
        d = model.config.hidden_size
        rng = random.Random(seed)
        gstep = 0
        model.train()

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
                            z_slots, slot_logits, _ = ouro_multislot_phase1(model, [x["p_ids"] for x in batch], pad_id=pad_id, n_slots=n_slots, K1=2, use_ckpt=True)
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
                            hf, _, _ = run_ouro_loops(model, p2_e, p2_a, n_loops=2, use_ckpt=True)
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
                            S = max(len(sq) for sq in seqs)
                            in_t = torch.full((B, S), pad_id, device=device, dtype=torch.long)
                            att = torch.zeros((B, S), device=device, dtype=torch.long)
                            lbls = torch.full((B, S), -100, device=device, dtype=torch.long)
                            for i, sq in enumerate(seqs):
                                in_t[i, : len(sq)] = torch.tensor(sq, device=device)
                                att[i, : len(sq)] = 1
                                lbls[i, p_lens[i] : len(sq)] = torch.tensor(batch[i]["t_ids"], device=device)
                            hf, all_h, _ = run_ouro_loops(model, ouro.embed_tokens(in_t).to(torch.bfloat16), att, n_loops=4, use_ckpt=True, return_all_loops=(mode == "native_nocot"))
                            lm = F.cross_entropy(model.lm_head(hf[:, :-1]).float().reshape(-1, model.config.vocab_size), lbls[:, 1:].reshape(-1), ignore_index=-100)
                            la = torch.tensor(0.0, device=device)
                            if mode == "native_nocot":
                                aux_i = [i for i, x in enumerate(batch) if x["b_slots"] is not None]
                                if aux_i:
                                    bl = model.lm_head(all_h[1][torch.tensor(aux_i, device=device), torch.tensor([p_lens[i] - 1 for i in aux_i], device=device)])
                                    bt = torch.tensor([batch[i]["b_slots"][0] for i in aux_i], device=device, dtype=torch.long)
                                    la = F.cross_entropy(bl.float(), bt)
                            loss = lm + 0.5 * la
                    (loss / len(chunks)).backward()
                    sm += float(lm.detach().item()) / len(chunks)
                    sa += float(la.detach().item()) / len(chunks)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                sc = (gstep + 1) / warmup if gstep < warmup else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (gstep - warmup) / max(1, total_steps - warmup))))
                opt.param_groups[0]["lr"] = 2e-5 * sc
                opt.step()
                opt.zero_grad(set_to_none=True)
                gstep += 1
                if gstep == 1 or gstep % 100 == 0 or gstep == total_steps:
                    print(f"  [{arm_name}] ep {ep+1}/{epochs} step {gstep}/{total_steps} main={sm:.4f} aux={sa:.4f} ({time.time()-t0:.0f}s)", flush=True)

    model.eval()
    max_new = 220 if mode == "cot" else 12
    ev = eval_gsm8k_arm(mode, model, tokenizer, ds_te, n_slots=n_slots, max_new=max_new, batch_size=32)
    res = {"arm_name": arm_name, "mode": mode, "trained": train, "n_slots": n_slots, "elapsed_sec": round(time.time() - t0, 1), "eval": ev}
    save_json(out_dir / f"{arm_name}.json", res)
    print(f"  >>> GSM8K [{arm_name}]: acc={ev['exact_acc']:.4f} ({int(round(ev['exact_acc']*ev['n_test']))}/{ev['n_test']}) | toks={ev['mean_emitted_tokens']} | ms/q={ev['ms_per_query_batched']}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return res


def run_stage_gsm8k(out_dir: Path) -> None:
    print("\n" + "#" * 76 + "\nSTAGE 3: GSM8K SILENT LATENT MATH (OFFICIAL FULL 1,319 TEST)\n" + "#" * 76, flush=True)
    run_gsm8k_arm("j2_gsm8k_untouched_nocot", "native_nocot", out_dir, train=False, n_slots=1)
    run_gsm8k_arm("j2_gsm8k_bridgecommit_M16_nocot", "bridgecommit", out_dir, train=True, n_slots=16, epochs=3)
    run_gsm8k_arm("j2_gsm8k_native_nocot", "native_nocot", out_dir, train=True, n_slots=1, epochs=3)
    run_gsm8k_arm("j2_gsm8k_native_cot", "cot", out_dir, train=True, n_slots=1, epochs=3)


# ==============================================================================
# STAGE 4: CRUXEVAL SILENT PYTHON EXECUTION (600 TRAIN / 200 HELD-OUT TEST)
# ==============================================================================
def trace_midpoints_subprocess(train_rows: List[Dict[str, Any]]) -> List[str]:
    """Trace midpoint local variables for TRAIN rows ONLY in a clean CUDA-free child Python process."""
    helper = r"""
import json, signal, sys
rows = json.load(sys.stdin)
out = []
class _TO(Exception): pass
def _h(signum, frame): raise _TO()
signal.signal(signal.SIGALRM, _h)
for r in rows:
    res = ""
    try:
        signal.alarm(1)
        ns = {}
        exec(r["code"], ns)
        fn = ns["f"]
        snaps = []
        steps = [0]
        def tracer(frame, event, arg):
            if event == "line" and frame.f_code is fn.__code__:
                steps[0] += 1
                if steps[0] > 200:
                    raise RuntimeError("cap")
                locs = {k: repr(v)[:24] for k, v in frame.f_locals.items() if not k.startswith("_")}
                if locs:
                    snaps.append(", ".join(f"{k}={v}" for k, v in list(locs.items())[:3]))
            return tracer
        sys.settrace(tracer)
        try:
            eval(f"f({r['input']})", ns)
        finally:
            sys.settrace(None)
        if snaps:
            res = snaps[len(snaps) // 2][:64]
    except Exception:
        res = ""
    finally:
        signal.alarm(0)
    out.append(res)
print(json.dumps(out))
"""
    payload = json.dumps([{"code": r["code"], "input": r["input"]} for r in train_rows])
    proc = subprocess.run([sys.executable, "-c", helper], input=payload, text=True, capture_output=True, timeout=60)
    if proc.returncode == 0 and proc.stdout.strip():
        return json.loads(proc.stdout.strip().splitlines()[-1])
    return [""] * len(train_rows)


def crux_equal(pred: str, gold: str) -> bool:
    p = pred.strip().split("\n")[0].strip()
    g = gold.strip()
    if p == g:
        return True
    try:
        return ast.literal_eval(p) == ast.literal_eval(g)
    except Exception:
        return False


def run_stage_cruxeval(out_dir: Path) -> None:
    print("\n" + "#" * 76 + "\nSTAGE 4: CRUXEVAL SILENT PYTHON EXECUTION (600 TRAIN / 200 TEST)\n" + "#" * 76, flush=True)
    ds = list(load_dataset("cruxeval-org/cruxeval", split="test"))
    rng = random.Random(42)
    rng.shuffle(ds)
    train_rows, test_rows = ds[:600], ds[600:800]
    assert len({r["id"] for r in train_rows} & {r["id"] for r in test_rows}) == 0

    # Trace midpoint state on TRAIN rows ONLY (zero test inspection, zero CUDA fork!)
    train_traces = trace_midpoints_subprocess(train_rows)
    print(f"  [CRUXEval] Traced midpoint state on {sum(bool(x) for x in train_traces)}/{len(train_rows)} train functions", flush=True)

    def fmt_p(r: Dict[str, Any]) -> str:
        return f"```python\n{r['code'].strip()}\n```\nEvaluate f({r['input']}).\nOutput:"

    for arm_name, mode, do_train, n_slots in [
        ("j2_cruxeval_untouched", "native", False, 1),
        ("j2_cruxeval_bridgecommit_M12", "bridgecommit", True, 12),
        ("j2_cruxeval_native_nocot", "native", True, 1),
    ]:
        t0 = time.time()
        set_seed(42)
        device = torch.device("cuda")
        tokenizer = AutoTokenizer.from_pretrained(OURO_14B, trust_remote_code=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
        eos_id = tokenizer.eos_token_id
        pad_id = tokenizer.pad_token_id

        model = AutoModelForCausalLM.from_pretrained(
            OURO_14B, trust_remote_code=True, torch_dtype=(torch.float32 if do_train else torch.bfloat16), attn_implementation="sdpa"
        ).to(device)
        model.config.use_cache = False
        ouro = model.model
        d = model.config.hidden_size

        if do_train:
            pretok = []
            for r, tr in zip(train_rows, train_traces):
                p_ids = tokenizer.encode(fmt_p(r), add_special_tokens=False)
                if not p_ids or p_ids[0] != bos_id:
                    p_ids = [bos_id] + p_ids
                t_ids = tokenizer.encode(" " + r["output"].strip(), add_special_tokens=False)[:32] + [eos_id]
                bt = tokenizer.encode(" " + tr, add_special_tokens=False) if tr else []
                b_slots = (bt[:n_slots] + [eos_id] * n_slots)[:n_slots] if bt else None
                pretok.append({"p_ids": p_ids, "t_ids": t_ids, "b_slots": b_slots})
            import bitsandbytes as bnb
            opt = bnb.optim.PagedAdamW8bit([{"params": [p for p in model.parameters() if p.requires_grad], "lr": 2e-5, "weight_decay": 0.01}])
            eff_batch, micro_batch, epochs = 32, 4, 4
            total_steps = math.ceil(len(pretok) / eff_batch) * epochs
            warmup = max(5, int(0.08 * total_steps))
            gstep = 0
            rng_tr = random.Random(42)
            model.train()
            for ep in range(epochs):
                order = list(range(len(pretok)))
                rng_tr.shuffle(order)
                opt.zero_grad(set_to_none=True)
                for bi in range(0, len(pretok), eff_batch):
                    idxs = order[bi : bi + eff_batch]
                    if len(idxs) < micro_batch:
                        continue
                    chunks = [idxs[k : k + micro_batch] for k in range(0, len(idxs), micro_batch)]
                    for ch in chunks:
                        batch = [pretok[i] for i in ch]
                        B = len(batch)
                        p_lens = [len(x["p_ids"]) for x in batch]
                        t_lens = [len(x["t_ids"]) for x in batch]
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            if mode == "bridgecommit":
                                z_slots, slot_logits, _ = ouro_multislot_phase1(model, [x["p_ids"] for x in batch], pad_id=pad_id, n_slots=n_slots, K1=2, use_ckpt=True)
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
                                hf, _, _ = run_ouro_loops(model, p2_e, p2_a, n_loops=2, use_ckpt=True)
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
                                S = max(len(sq) for sq in seqs)
                                in_t = torch.full((B, S), pad_id, device=device, dtype=torch.long)
                                att = torch.zeros((B, S), device=device, dtype=torch.long)
                                lbls = torch.full((B, S), -100, device=device, dtype=torch.long)
                                for i, sq in enumerate(seqs):
                                    in_t[i, : len(sq)] = torch.tensor(sq, device=device)
                                    att[i, : len(sq)] = 1
                                    lbls[i, p_lens[i] : len(sq)] = torch.tensor(batch[i]["t_ids"], device=device)
                                hf, all_h, _ = run_ouro_loops(model, ouro.embed_tokens(in_t).to(torch.bfloat16), att, n_loops=4, use_ckpt=True, return_all_loops=True)
                                lm = F.cross_entropy(model.lm_head(hf[:, :-1]).float().reshape(-1, model.config.vocab_size), lbls[:, 1:].reshape(-1), ignore_index=-100)
                                aux_i = [i for i, x in enumerate(batch) if x["b_slots"] is not None]
                                la = torch.tensor(0.0, device=device)
                                if aux_i:
                                    bl = model.lm_head(all_h[1][torch.tensor(aux_i, device=device), torch.tensor([p_lens[i] - 1 for i in aux_i], device=device)])
                                    bt = torch.tensor([batch[i]["b_slots"][0] for i in aux_i], device=device, dtype=torch.long)
                                    la = F.cross_entropy(bl.float(), bt)
                                loss = lm + 0.5 * la
                        (loss / len(chunks)).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    sc = (gstep + 1) / warmup if gstep < warmup else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (gstep - warmup) / max(1, total_steps - warmup))))
                    opt.param_groups[0]["lr"] = 2e-5 * sc
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    gstep += 1

        # Evaluate held-out 200 CRUXEval functions
        model.eval()
        hits = 0
        samples = []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for start in range(0, len(test_rows), 16):
                sub = test_rows[start : start + 16]
                B = len(sub)
                p_ids_list = []
                for r in sub:
                    ids = tokenizer.encode(fmt_p(r), add_special_tokens=False)
                    p_ids_list.append(ids if (ids and ids[0] == bos_id) else [bos_id] + ids)
                p1_bs = [""] * B
                if mode == "bridgecommit":
                    z_slots, slot_logits, _ = ouro_multislot_phase1(model, p_ids_list, pad_id=pad_id, n_slots=n_slots, K1=2, use_ckpt=False)
                    p1_bs = [tokenizer.decode(torch.argmax(slot_logits[i], dim=-1).tolist(), skip_special_tokens=True) for i in range(B)]
                    gen = ouro_kv_greedy_gen(model, p_ids_list, pad_id=pad_id, eos_id=eos_id, n_loops=2, max_new_tokens=24, extra_prefix_embeds=z_slots)
                    preds = [tokenizer.decode(g, skip_special_tokens=True) for g in gen]
                else:
                    gen = ouro_kv_greedy_gen(model, p_ids_list, pad_id=pad_id, eos_id=eos_id, n_loops=4, max_new_tokens=24, extra_prefix_embeds=None)
                    preds = [tokenizer.decode(g, skip_special_tokens=True) for g in gen]
                for i, r in enumerate(sub):
                    ok = crux_equal(preds[i], r["output"])
                    hits += int(ok)
                    if len(samples) < 8:
                        samples.append({"id": r["id"], "gold": r["output"], "pred": preds[i][:50], "p1_bridge": p1_bs[i][:50], "ok": ok})
        res = {
            "arm_name": arm_name,
            "mode": mode,
            "trained": do_train,
            "n_slots": n_slots,
            "n_test": len(test_rows),
            "exact_acc": round(hits / len(test_rows), 4),
            "elapsed_sec": round(time.time() - t0, 1),
            "samples": samples,
        }
        save_json(out_dir / f"{arm_name}.json", res)
        print(f"  >>> CRUXEval [{arm_name}]: acc={res['exact_acc']:.4f} ({hits}/{len(test_rows)}) ({res['elapsed_sec']}s)", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default="/workspace/out")
    ap.add_argument("--stages", type=str, default="100hop,gsm8k,cruxeval,ouro26b_wiki")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Run fastest high-impact stages first (100hop, gsm8k, cruxeval) so results land early, then Ouro-2.6B Wikipedia!
    for st in [s.strip() for s in args.stages.split(",") if s.strip()]:
        if st == "100hop":
            run_stage_100hop(out_dir)
        elif st == "gsm8k":
            run_stage_gsm8k(out_dir)
        elif st == "cruxeval":
            run_stage_cruxeval(out_dir)
        elif st == "ouro26b_wiki":
            run_stage_ouro26b_wiki(out_dir)


if __name__ == "__main__":
    main()
