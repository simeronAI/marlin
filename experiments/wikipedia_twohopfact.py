#!/usr/bin/env python3
"""Track 3 v2: Clean, Apples-to-Apples Real-World Wikipedia Composition (TwoHopFact + Zero-Shot SOCRATES)
+ General LM Zero-Regression Audit (WikiText-2 PPL + ARC-E/ARC-C).

Fixes two bugs identified in Track 3 v1 (applied 100% identically across ALL 3 arms):
1. Fair `lm_replay` routing: WikiText-2 replay chunks run through standard R=4 loops (no virtual prefix,
   no DiscoLoop gate) across ALL 3 arms, matching `eval_general_lm_audit` so general LM perplexity is
   preserved cleanly on every arm.
2. Zero-leakage model-known train filtering (TRAIN split ONLY - never touches any test relation/item.):
   Pre-filters the 26 TRAIN relations using untouched Ouro-1.4B on `r1(e1)` so Phase-1 bridge supervision
   trains on facts the pretrained model actually knows (instead of 89% unlearnable trivia), and applies
   unified first-hop `b_slots` supervision across 2-hop, hop-1, and hop-2 queries identically across all
   3 arms (so no 1-hop vs 2-hop router is ever needed at test time).

Test sets (`TwoHopFact_UnseenRel` n=1200, `SOCRATES_ZeroShot` n=1200) are bit-for-bit identical to Track 3 v1.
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
from wikipedia_base import (
    FIVE_SHOT_PREFIX,
    eval_general_lm_audit,
    eval_real_benchmark,
    greedy_gen_real,
)


def load_real_splits_v2(seed: int = 42, n_eval_thf: int = 1200, n_eval_soc: int = 1200) -> Dict[str, Any]:
    """Exact same 26-train / 26-test relation split & exact same test_thf / test_soc as Track 3 v1."""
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
    test_sel = test_rows[:n_eval_thf]

    # Same SOCRATES shuffle as v1 (exact same seed consumption order!)
    soc_rows = [dict(r) for r in ds_soc]
    rng.shuffle(soc_rows)
    soc_sel = soc_rows[:n_eval_soc]

    wt2_train = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    wt2_texts = [t.strip() for t in wt2_train["text"] if len(t.strip()) > 120]
    rng.shuffle(wt2_texts)

    return {
        "all_train_rows": train_rows,
        "train_rels": sorted(train_rels),
        "test_rels": sorted(test_rels),
        "test_thf": test_sel,
        "test_soc": soc_sel,
        "wt2_replay": wt2_texts[:3000],
    }


@torch.no_grad()
def filter_model_known_train_rows(
    model_id: str,
    all_train_rows: List[Dict[str, Any]],
    R: int = 4,
    max_scan: int = 24000,
    batch_size: int = 64,
) -> List[Dict[str, Any]]:
    """Pre-filter ONLY the 26-train-relation rows to those where untouched Ouro knows hop-1 (e1 -> e2).
    Never inspects any test relation or test item!"""
    t0 = time.time()
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, trust_remote_code=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    model.eval()

    scan_rows = all_train_rows[:max_scan]
    p1 = [FIVE_SHOT_PREFIX + str(r["r1(e1).prompt"]) for r in scan_rows]
    a2 = [([str(r["e2.value"]).strip()] + parse_aliases(r.get("e2.aliases"))) for r in scan_rows]

    print(f"  [KnownFilter] Scanning {len(scan_rows)} TRAIN-ONLY rows with untouched {model_id}...", flush=True)
    g1, _ = greedy_gen_real("native", model, None, tokenizer, p1, family="ouro", n_slots=1, R=R, max_new_tokens=10, batch_size=batch_size)
    known = [r for r, g, al in zip(scan_rows, g1, a2) if alias_in_text(g, al)]
    print(f"  [KnownFilter] Found {len(known)} / {len(scan_rows)} ({100.0*len(known)/max(1,len(scan_rows)):.1f}%) model-known hop-1 train rows in {time.time()-t0:.1f}s", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return known


def build_pretok_v2(
    known_train_rows: List[Dict[str, Any]],
    wt2_replay: List[str],
    tokenizer: Any,
    max_slots: int = 6,
) -> List[Dict[str, Any]]:
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    rng = random.Random(42)
    items: List[Dict[str, Any]] = []

    def enc_p(p: str) -> List[int]:
        ids = tokenizer.encode(p, add_special_tokens=False)
        return ids if (ids and ids[0] == bos_id) else [bos_id] + ids

    def mk_slots(text: str) -> Optional[List[int]]:
        bt = tokenizer.encode(" " + text, add_special_tokens=False)
        return (bt[:max_slots] + [eos_id] * max_slots)[:max_slots] if bt else None

    # 1. Model-known 2-hop train rows (bridge = e2, target = e3)
    for r in known_train_rows:
        p12 = FIVE_SHOT_PREFIX + str(r["r2(r1(e1)).prompt"])
        e2 = str(r["e2.value"]).strip()
        e3 = str(r["e3.value"]).strip()
        items.append({
            "kind": "2hop",
            "p_ids": enc_p(p12),
            "t_ids": tokenizer.encode(" " + e3 + ".", add_special_tokens=False) + [eos_id],
            "b_slots": mk_slots(e2),
        })
        # 2. Unified single-hop hop1 (commit e2, output e2) & hop2 (commit e3, output e3)
        p1 = FIVE_SHOT_PREFIX + str(r["r1(e1).prompt"])
        items.append({
            "kind": "hop1",
            "p_ids": enc_p(p1),
            "t_ids": tokenizer.encode(" " + e2 + ".", add_special_tokens=False) + [eos_id],
            "b_slots": mk_slots(e2),
        })
        p2 = FIVE_SHOT_PREFIX + str(r["r2(e2).prompt"])
        items.append({
            "kind": "hop2",
            "p_ids": enc_p(p2),
            "t_ids": tokenizer.encode(" " + e3 + ".", add_special_tokens=False) + [eos_id],
            "b_slots": mk_slots(e3),
        })

    # 3. General English LM replay (WikiText-2, routed identically through raw R=4 loops across ALL 3 arms!)
    for txt in wt2_replay:
        ids = tokenizer.encode(txt, add_special_tokens=False)[:96]
        if len(ids) >= 64:
            items.append({"kind": "lm_replay", "p_ids": [bos_id] + ids[:48], "t_ids": ids[48:96], "b_slots": None})

    rng.shuffle(items)
    print(f"  [TrainV2] Total items: {len(items)} (known_2hop={len(known_train_rows)}, hop1={len(known_train_rows)}, hop2={len(known_train_rows)}, lm_replay={len(items)-3*len(known_train_rows)})", flush=True)
    return items


def run_v2_arm(
    arm_name: str,
    model_id: str,
    mode: str,
    splits: Dict[str, Any],
    known_train_rows: List[Dict[str, Any]],
    out_dir: Path,
    n_slots: int = 6,
    R: int = 4,
    lr: float = 2e-5,
    epochs: int = 3,
    seed: int = 42,
) -> Dict[str, Any]:
    t0 = time.time()
    print(f"\n{'='*76}\nTRACK 3 V2 ARM: {arm_name} ({model_id}, mode={mode}, M={n_slots}, epochs={epochs})\n{'='*76}", flush=True)
    set_seed(seed)
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = tokenizer.pad_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_id, trust_remote_code=True, torch_dtype=torch.float32, attn_implementation="sdpa"
    ).to(device)
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    aux_module = DiscoLoopGate(model.config.hidden_size).to(device) if mode == "discoloop" else None

    pretok = build_pretok_v2(known_train_rows, splits["wt2_replay"], tokenizer, max_slots=n_slots)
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
                # Split lm_replay vs QA inside microbatch so ALL 3 arms get identical raw R=4 LM replay!
                lm_items = [x for x in batch if x["kind"] == "lm_replay"]
                qa_items = [x for x in batch if x["kind"] != "lm_replay"]
                chunk_loss = torch.tensor(0.0, device=device)
                chunk_lm_val = 0.0
                chunk_aux_val = 0.0
                n_total = len(batch)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    # A. General LM replay: identical standard R=4 loops across ALL 3 arms!
                    if lm_items:
                        Bl = len(lm_items)
                        seqs = [x["p_ids"] + x["t_ids"] for x in lm_items]
                        S = max(len(s) for s in seqs)
                        in_t = torch.full((Bl, S), pad_id, device=device, dtype=torch.long)
                        att = torch.zeros((Bl, S), device=device, dtype=torch.long)
                        lbls = torch.full((Bl, S), -100, device=device, dtype=torch.long)
                        for i, seq in enumerate(seqs):
                            pl = len(lm_items[i]["p_ids"])
                            in_t[i, : len(seq)] = torch.tensor(seq, device=device)
                            att[i, : len(seq)] = 1
                            lbls[i, pl : len(seq)] = torch.tensor(lm_items[i]["t_ids"], device=device)
                        hf_lm, _, _ = run_ouro_loops(model, ouro.embed_tokens(in_t).to(torch.bfloat16), att, n_loops=R, disco_gate=None, use_ckpt=True)
                        l_rep = F.cross_entropy(model.lm_head(hf_lm[:, :-1]).float().reshape(-1, model.config.vocab_size), lbls[:, 1:].reshape(-1), ignore_index=-100)
                        w_rep = Bl / n_total
                        chunk_loss = chunk_loss + w_rep * l_rep
                        chunk_lm_val += w_rep * float(l_rep.detach().item())

                    # B. QA items (2hop + hop1 + hop2) in arm mode with identical Phase-1 supervision!
                    if qa_items:
                        Bq = len(qa_items)
                        p_lens = [len(x["p_ids"]) for x in qa_items]
                        t_lens = [len(x["t_ids"]) for x in qa_items]
                        w_qa = Bq / n_total
                        if mode == "bridgecommit":
                            z_slots, slot_logits, _ = ouro_multislot_phase1(model, [x["p_ids"] for x in qa_items], pad_id=pad_id, n_slots=n_slots, K1=K1, use_ckpt=True)
                            S2 = max(n_slots + p_lens[i] + t_lens[i] for i in range(Bq))
                            p2_e = torch.zeros((Bq, S2, d), device=device, dtype=torch.bfloat16)
                            p2_a = torch.zeros((Bq, S2), device=device, dtype=torch.long)
                            lbls = torch.full((Bq, S2), -100, device=device, dtype=torch.long)
                            for i in range(Bq):
                                pl, tl = p_lens[i], t_lens[i]
                                pe = ouro.embed_tokens(torch.tensor(qa_items[i]["p_ids"], device=device)).to(torch.bfloat16)
                                te = ouro.embed_tokens(torch.tensor(qa_items[i]["t_ids"], device=device)).to(torch.bfloat16)
                                p2_e[i, 0] = pe[0]
                                p2_e[i, 1 : 1 + n_slots] = z_slots[i]
                                if pl > 1:
                                    p2_e[i, 1 + n_slots : n_slots + pl] = pe[1:pl]
                                p2_e[i, n_slots + pl : n_slots + pl + tl] = te
                                p2_a[i, : n_slots + pl + tl] = 1
                                lbls[i, n_slots + pl : n_slots + pl + tl] = torch.tensor(qa_items[i]["t_ids"], device=device)
                            hf, _, _ = run_ouro_loops(model, p2_e, p2_a, n_loops=K2, use_ckpt=True)
                            l_qa = F.cross_entropy(model.lm_head(hf[:, :-1]).float().reshape(-1, model.config.vocab_size), lbls[:, 1:].reshape(-1), ignore_index=-100)
                            aux_i = [i for i, x in enumerate(qa_items) if x["b_slots"] is not None]
                            la = torch.tensor(0.0, device=device)
                            if aux_i:
                                sl = slot_logits[aux_i]
                                bt = torch.tensor([qa_items[i]["b_slots"][:n_slots] for i in aux_i], device=device, dtype=torch.long)
                                la = F.cross_entropy(sl.float().reshape(-1, sl.size(-1)), bt.reshape(-1))
                            chunk_loss = chunk_loss + w_qa * (l_qa + 0.5 * la)
                            chunk_lm_val += w_qa * float(l_qa.detach().item())
                            chunk_aux_val += w_qa * float(la.detach().item())
                        else:
                            seqs = [x["p_ids"] + x["t_ids"] for x in qa_items]
                            S = max(len(s) for s in seqs)
                            in_t = torch.full((Bq, S), pad_id, device=device, dtype=torch.long)
                            att = torch.zeros((Bq, S), device=device, dtype=torch.long)
                            lbls = torch.full((Bq, S), -100, device=device, dtype=torch.long)
                            for i, seq in enumerate(seqs):
                                in_t[i, : len(seq)] = torch.tensor(seq, device=device)
                                att[i, : len(seq)] = 1
                                lbls[i, p_lens[i] : len(seq)] = torch.tensor(qa_items[i]["t_ids"], device=device)
                            hf, all_h, _ = run_ouro_loops(model, ouro.embed_tokens(in_t).to(torch.bfloat16), att, n_loops=R, disco_gate=aux_module, use_ckpt=True, return_all_loops=True)
                            l_qa = F.cross_entropy(model.lm_head(hf[:, :-1]).float().reshape(-1, model.config.vocab_size), lbls[:, 1:].reshape(-1), ignore_index=-100)
                            aux_i = [i for i, x in enumerate(qa_items) if x["b_slots"] is not None]
                            la = torch.tensor(0.0, device=device)
                            if aux_i:
                                hl2 = all_h[K1 - 1]
                                pos_l = torch.tensor([p_lens[i] - 1 for i in aux_i], device=device)
                                bl = model.lm_head(hl2[torch.tensor(aux_i, device=device), pos_l])
                                bt = torch.tensor([qa_items[i]["b_slots"][0] for i in aux_i], device=device, dtype=torch.long)
                                la = F.cross_entropy(bl.float(), bt)
                            chunk_loss = chunk_loss + w_qa * (l_qa + 0.5 * la)
                            chunk_lm_val += w_qa * float(l_qa.detach().item())
                            chunk_aux_val += w_qa * float(la.detach().item())

                (chunk_loss / len(chunks)).backward()
                sm += chunk_lm_val / len(chunks)
                sa += chunk_aux_val / len(chunks)

            all_p = list(model.parameters()) + (list(aux_module.parameters()) if aux_module is not None else [])
            torch.nn.utils.clip_grad_norm_(all_p, 1.0)
            sc = (gstep + 1) / warmup if gstep < warmup else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (gstep - warmup) / max(1, total_steps - warmup))))
            opt.param_groups[0]["lr"] = lr * sc
            if aux_module is not None:
                opt.param_groups[1]["lr"] = 3e-3 * sc
            opt.step()
            opt.zero_grad(set_to_none=True)
            gstep += 1
            if gstep == 1 or gstep % 100 == 0 or gstep == total_steps:
                print(f"  [{arm_name}] ep {ep+1}/{epochs} step {gstep}/{total_steps} main={sm:.4f} aux={sa:.4f} ({time.time()-t0:.0f}s)", flush=True)

    model.eval()
    if aux_module is not None:
        aux_module.eval()

    # Compute strict zero-entity-overlap flags against actual known_train_rows
    train_entities = set()
    for r in known_train_rows:
        for k in ("e1.value", "e2.value", "e3.value"):
            v = str(r.get(k, "")).strip().lower()
            if v:
                train_entities.add(v)
    zo_flags = [
        len({str(r.get(k, "")).strip().lower() for k in ("e1.value", "e2.value", "e3.value")} & train_entities) == 0
        for r in splits["test_thf"]
    ]

    eval_thf = eval_real_benchmark(
        "TwoHopFact_UnseenRel", splits["test_thf"], mode, model, aux_module, tokenizer,
        family="ouro", n_slots=n_slots, R=R, zero_overlap_flags=zo_flags
    )
    eval_soc = eval_real_benchmark(
        "SOCRATES_ZeroShot", splits["test_soc"], mode, model, aux_module, tokenizer,
        family="ouro", n_slots=n_slots, R=R
    )
    eval_lm = eval_general_lm_audit(model, tokenizer, family="ouro", R=R)

    audit = {
        "train_rel_types_n": len(splits["train_rels"]),
        "test_rel_types_n": len(splits["test_rels"]),
        "rel_overlap": len(set(splits["train_rels"]) & set(splits["test_rels"])),
        "known_train_2hop_n": len(known_train_rows),
        "test_thf_n": len(splits["test_thf"]),
        "test_thf_strict_zero_entity_overlap_n": sum(zo_flags),
        "test_socrates_zero_shot_n": len(splits["test_soc"]),
    }
    res = {
        "arm_name": arm_name,
        "model_id": model_id,
        "mode": mode,
        "trained": True,
        "n_slots": n_slots,
        "R": R,
        "epochs": epochs,
        "elapsed_sec": round(time.time() - t0, 1),
        "audit": audit,
        "twohopfact_unseen_rel": eval_thf,
        "socrates_zero_shot": eval_soc,
        "general_lm_audit": eval_lm,
    }
    save_json(out_dir / f"{arm_name}.json", res)
    print(
        f"  >>> TRACK3_V2 [{arm_name}]: THF_UnseenRel C(R)={eval_thf['C_R']:.3f} (2hop={eval_thf['twohop_em']:.3f}, h1={eval_thf['hop1_em']:.3f}, h2={eval_thf['hop2_em']:.3f}, both={eval_thf['both_known_n']}) | "
        f"THF_ZeroOverlap C(R)={eval_thf['strict_zero_entity_overlap']['C_R']:.3f} (both={eval_thf['strict_zero_entity_overlap']['both_known_n']}) | "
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
    ap.add_argument("--arms", type=str, default="v2_bridgecommit_M6,v2_ouro_native_aux,v2_discoloop_aux")
    ap.add_argument("--n-eval", type=int, default=1200)
    ap.add_argument("--epochs", type=int, default=3)
    args = ap.parse_args()

    out_dir = Path(args.work_dir) / "results"
    splits = load_real_splits_v2(seed=42, n_eval_thf=args.n_eval, n_eval_soc=args.n_eval)
    known_train_rows = filter_model_known_train_rows(args.model_id, splits["all_train_rows"], R=4, max_scan=24000, batch_size=64)
    tag = "26b" if "2.6B" in args.model_id else "14b"

    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        if arm == "v2_bridgecommit_M6":
            run_v2_arm(f"t3v2_{tag}_bridgecommit_M6", args.model_id, "bridgecommit", splits, known_train_rows, out_dir, n_slots=6, epochs=args.epochs)
        elif arm == "v2_ouro_native_aux":
            run_v2_arm(f"t3v2_{tag}_ouro_native_aux", args.model_id, "native", splits, known_train_rows, out_dir, n_slots=1, epochs=args.epochs)
        elif arm == "v2_discoloop_aux":
            run_v2_arm(f"t3v2_{tag}_discoloop_aux", args.model_id, "discoloop", splits, known_train_rows, out_dir, n_slots=1, epochs=args.epochs)


if __name__ == "__main__":
    main()
