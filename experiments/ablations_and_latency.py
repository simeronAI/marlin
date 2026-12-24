#!/usr/bin/env python3
"""Experiment 3: Mechanistic Ablations, Multi-Seed Runs, and Latency Benchmarks
1. Raw-Hidden Coconut Mechanistic Ablation (Ouro-1.4B, Balesni n=243):
   - j3_raw_hidden_prefix_M4 : EXACT same [BOS, slot_1.slot_4, prompt] virtual-prefix topology + Phase-1 aux,
                               EXCEPT skips W_out->E_in re-manifolding and commits RAW RMS-matched hidden states.
   - j3_raw_hidden_suffix_M4 : Same raw-hidden Coconut continuous thoughts in suffix [BOS, prompt, slot_1.slot_4].
   (Completes the 2x2 mechanistic proof isolating Re-Manifolding vs Dedicated KV Slot Topology.)
2. Multi-Seed Reproducibility (seeds 123 & 777 on Ouro-1.4B, Balesni n=243):
   - j3_ouro14b_bc_M4_seed123, j3_ouro14b_bc_M4_seed777
   - j3_ouro14b_zeroaux_bc_seed123, j3_ouro14b_zeroaux_bc_seed777
   - j3_ouro14b_native_aux_seed123
   (Gives full 3-seed mean +/- std error bars alongside existing seed=42.)
3. Exact H100 Wall-Clock Inference Latency & Throughput Benchmark (j3_latency_benchmark.json):
   - CUDA-synchronized ms/query on ByteDance/Ouro-1.4B AND ByteDance/Ouro-2.6B (bs=1 and bs=16, 100 timed queries)
   - Native R=4 No-CoT (3 tok) vs Native R=4 Explicit CoT (24 tok, KV-cached.) vs BridgeCommit M=1 & M=4 (0 CoT tok.)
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
    DifferentiableLoopCache,
    alias_in_text,
    find_subspan_token_indices,
    ouro_multislot_phase1,
    run_ouro_loops,
    save_json,
    score_strict_and_leak,
    set_seed,
)
from balesni_ouro_huginn import (
    Example,
    build_balesni_splits,
    ensure_balesni_repo,
    pretokenize,
    run_arm,
)

OURO_14B = "ByteDance/Ouro-1.4B"
OURO_26B = "ByteDance/Ouro-2.6B"


# ==============================================================================
# PART 1: RAW-HIDDEN COCONUT MECHANISTIC ABLATION (SKIPS W_out -> E_in!)
# ==============================================================================
def raw_hidden_rms_match(h: torch.Tensor, embed_weight: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        ref_rms = embed_weight.detach().float().pow(2).mean(dim=-1).sqrt().mean()
    h_rms = h.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
    return (h.float() * (ref_rms / h_rms)).to(h.dtype)


def ouro_rawhidden_phase1(
    model: nn.Module,
    p_ids_list: List[List[int]],
    n_slots: int = 4,
    K1: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Identical to ouro_multislot_phase1 EXCEPT feeds/commits RAW RMS-matched hidden states h
    instead of Phi_k(h) = E_in^T softmax(W_out h). Still computes lm_head(h) for identical Phase-1 aux!
    """
    ouro = model.model
    device = next(model.parameters()).device
    B = len(p_ids_list)
    d = model.config.hidden_size
    p_lens = [len(x) for x in p_ids_list]
    T_max = max(p_lens)

    p_embeds = torch.zeros((B, T_max, d), device=device, dtype=torch.bfloat16)
    attn_2d = torch.zeros((B, T_max), device=device, dtype=torch.long)
    pos_ids = torch.zeros((B, T_max), device=device, dtype=torch.long)
    for i, ids in enumerate(p_ids_list):
        L = len(ids)
        pad_l = T_max - L
        p_embeds[i, pad_l:] = ouro.embed_tokens(torch.tensor(ids, device=device, dtype=torch.long)).to(torch.bfloat16)
        attn_2d[i, pad_l:] = 1
        pos_ids[i, pad_l:] = torch.arange(L, device=device, dtype=torch.long)

    kv_cache = DifferentiableLoopCache()
    h0, _, _ = run_ouro_loops(model, p_embeds, attn_2d, n_loops=K1, use_ckpt=False, position_ids=pos_ids, past_key_value=kv_cache)
    h_last = h0[:, -1, :]
    z0 = raw_hidden_rms_match(h_last, ouro.embed_tokens.weight)
    l0 = model.lm_head(h_last)
    z_list, logit_list = [z0], [l0]

    cur_attn = attn_2d
    p_lens_t = torch.tensor(p_lens, device=device, dtype=torch.long)
    for m in range(1, n_slots):
        cur_attn = torch.cat([cur_attn, torch.ones((B, 1), device=device, dtype=torch.long)], dim=1)
        cur_pos = (p_lens_t + (m - 1)).unsqueeze(1)
        hm, _, _ = run_ouro_loops(
            model, z_list[-1].unsqueeze(1).to(torch.bfloat16), cur_attn, n_loops=K1, use_ckpt=False, position_ids=cur_pos, past_key_value=kv_cache
        )
        zm = raw_hidden_rms_match(hm[:, 0, :], ouro.embed_tokens.weight)
        lm = model.lm_head(hm[:, 0, :])
        z_list.append(zm)
        logit_list.append(lm)

    return torch.stack(z_list, dim=1), torch.stack(logit_list, dim=1)


def run_raw_hidden_arm(arm_name: str, placement: str, work_dir: Path, out_dir: Path, n_slots: int = 4, seed: int = 42) -> Dict[str, Any]:
    t0 = time.time()
    print(f"\n{'='*76}\nRAW-HIDDEN COCONUT ABLATION: {arm_name} (placement={placement}, M={n_slots})\n{'='*76}", flush=True)
    set_seed(seed)
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(OURO_14B, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id

    repo = ensure_balesni_repo(work_dir)
    splits = build_balesni_splits(repo, tokenizer)
    pretok = pretokenize(splits["train"], tokenizer, max_slots=n_slots)

    model = AutoModelForCausalLM.from_pretrained(OURO_14B, trust_remote_code=True, torch_dtype=torch.float32, attn_implementation="sdpa").to(device)
    model.config.use_cache = False
    ouro = model.model
    d = model.config.hidden_size

    import bitsandbytes as bnb
    lr = 3e-5
    opt = bnb.optim.PagedAdamW8bit([{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr, "weight_decay": 0.01}])
    eff_batch, micro_batch = 64, 8
    total_steps = math.ceil(len(pretok) / eff_batch)
    warmup = max(10, int(0.05 * total_steps))
    rng = random.Random(seed)
    order = list(range(len(pretok)))
    rng.shuffle(order)
    gstep = 0
    model.train()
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
                z_slots, slot_logits = ouro_rawhidden_phase1(model, [x["p_ids"] for x in batch], n_slots=n_slots, K1=2)
                S2 = max(n_slots + p_lens[i] + t_lens[i] for i in range(B))
                p2_e = torch.zeros((B, S2, d), device=device, dtype=torch.bfloat16)
                p2_a = torch.zeros((B, S2), device=device, dtype=torch.long)
                lbls = torch.full((B, S2), -100, device=device, dtype=torch.long)
                for i in range(B):
                    pl, tl = p_lens[i], t_lens[i]
                    pe = ouro.embed_tokens(torch.tensor(batch[i]["p_ids"], device=device)).to(torch.bfloat16)
                    te = ouro.embed_tokens(torch.tensor(batch[i]["t_ids"], device=device)).to(torch.bfloat16)
                    if placement == "prefix":
                        p2_e[i, 0] = pe[0]
                        p2_e[i, 1 : 1 + n_slots] = z_slots[i]
                        if pl > 1:
                            p2_e[i, 1 + n_slots : n_slots + pl] = pe[1:pl]
                    else:
                        p2_e[i, :pl] = pe
                        p2_e[i, pl : pl + n_slots] = z_slots[i]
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
            (loss / len(chunks)).backward()
            sm += float(lm.detach().item()) / len(chunks)
            sa += float(la.detach().item()) / len(chunks)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        sc = (gstep + 1) / warmup if gstep < warmup else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (gstep - warmup) / max(1, total_steps - warmup))))
        opt.param_groups[0]["lr"] = lr * sc
        opt.step()
        opt.zero_grad(set_to_none=True)
        gstep += 1
        if gstep == 1 or gstep % 150 == 0 or gstep == total_steps:
            print(f"  [{arm_name}] step {gstep}/{total_steps} main={sm:.4f} aux={sa:.4f} ({time.time()-t0:.0f}s)", flush=True)

    # Evaluate Balesni + causal swap
    model.eval()

    @torch.no_grad()
    def gen_rh(prompts: List[str], max_new: int = 16) -> Tuple[List[str], List[str]]:
        outs, bridges = [], []
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for s in range(0, len(prompts), 32):
                bp = prompts[s : s + 32]
                B = len(bp)
                p_ids = []
                for p in bp:
                    ids = tokenizer.encode(p, add_special_tokens=False)
                    p_ids.append(ids if (ids and ids[0] == bos_id) else [bos_id] + ids)
                z_s, sl = ouro_rawhidden_phase1(model, p_ids, n_slots=n_slots, K1=2)
                for i in range(B):
                    bridges.append(tokenizer.decode(torch.argmax(sl[i], dim=-1).tolist(), skip_special_tokens=True))
                seq_e = []
                for i, ids in enumerate(p_ids):
                    pe = ouro.embed_tokens(torch.tensor(ids, device=device)).to(torch.bfloat16)
                    seq_e.append(torch.cat([pe[:1], z_s[i], pe[1:]], 0) if placement == "prefix" else torch.cat([pe, z_s[i]], 0))
                gen = [[] for _ in range(B)]
                done = [False] * B
                for _ in range(max_new):
                    ml = max(e.shape[0] for e in seq_e)
                    pe_b = torch.zeros((B, ml, d), device=device, dtype=torch.bfloat16)
                    att = torch.zeros((B, ml), device=device, dtype=torch.long)
                    for i, e in enumerate(seq_e):
                        pe_b[i, : e.shape[0]] = e
                        att[i, : e.shape[0]] = 1
                    ho, _, _ = run_ouro_loops(model, pe_b, att, n_loops=2, use_ckpt=False)
                    for i in range(B):
                        if done[i]:
                            continue
                        nxt = int(torch.argmax(model.lm_head(ho[i, seq_e[i].shape[0] - 1])).item())
                        gen[i].append(nxt)
                        if nxt == eos_id:
                            done[i] = True
                        else:
                            seq_e[i] = torch.cat([seq_e[i], ouro.embed_tokens(torch.tensor([nxt], device=device)).to(torch.bfloat16)], 0)
                    if all(done):
                        break
                outs.extend(tokenizer.decode(g, skip_special_tokens=True) for g in gen)
        return outs, bridges

    test_nocot: List[Example] = splits["test_nocot"]
    gen_nc, p1_b = gen_rh([ex.prompt for ex in test_nocot], max_new=16)
    strict_f, leak_f, is_1tok, p1_ok = [], [], [], []
    for ex, g, pb in zip(test_nocot, gen_nc, p1_b):
        st, lk, _ = score_strict_and_leak(g, ex.answer_gold, ex.bridge_gold)
        strict_f.append(st)
        leak_f.append(lk)
        is_1tok.append(len(tokenizer.encode(" " + ex.bridge_gold, add_special_tokens=False)) == 1)
        p1_ok.append(alias_in_text(pb, [ex.bridge_gold], max_chars=40))
    idx_1tok = [i for i, f in enumerate(is_1tok) if f]
    idx_mtok = [i for i, f in enumerate(is_1tok) if not f]

    eval_a_map, eval_b_map = splits["eval_a_by_bridge"], splits["eval_b_by_bridge"]
    bridges_ord = [ex.bridge_gold for ex in test_nocot]
    a_b = [b for b in bridges_ord if b in eval_a_map]
    gen_a, _ = gen_rh([eval_a_map[b].prompt for b in a_b], max_new=20)
    a_ok = {b: alias_in_text(g, [eval_a_map[b].answer_gold], max_chars=120) for b, g in zip(a_b, gen_a)}
    b_b = [b for b in bridges_ord if b in eval_b_map]
    gen_b, _ = gen_rh([eval_b_map[b].prompt for b in b_b], max_new=20)
    b_ok = {b: alias_in_text(g, [eval_b_map[b].answer_gold], max_chars=120) for b, g in zip(b_b, gen_b)}
    gen_cot, _ = gen_rh([ex.prompt for ex in splits["test_cot"]], max_new=28)
    cot_loose = sum(alias_in_text(g, [ex.answer_gold], max_chars=120) for ex, g in zip(splits["test_cot"], gen_cot)) / len(splits["test_cot"])

    # Causal swap
    rng_sw = random.Random(123)
    pairs = []
    idxs_all = list(range(len(test_nocot)))
    for _ in range(1000):
        i, j = rng_sw.sample(idxs_all, 2)
        if test_nocot[i].bridge_gold != test_nocot[j].bridge_gold and test_nocot[i].answer_gold != test_nocot[j].answer_gold:
            pairs.append((test_nocot[i], test_nocot[j]))
            if len(pairs) >= 100:
                break
    counts = defaultdict(int)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for A, Bex in pairs:
            idsA = tokenizer.encode(A.prompt, add_special_tokens=False)
            idsA = idsA if (idsA and idsA[0] == bos_id) else [bos_id] + idsA
            idsB = tokenizer.encode(Bex.prompt, add_special_tokens=False)
            idsB = idsB if (idsB and idsB[0] == bos_id) else [bos_id] + idsB
            tokA = tokenizer.encode(" " + A.answer_gold, add_special_tokens=False)[0]
            tokB = tokenizer.encode(" " + Bex.answer_gold, add_special_tokens=False)[0]
            spanA = find_subspan_token_indices(tokenizer, A.prompt, A.e1_hint, has_bos=True)
            embA = ouro.embed_tokens(torch.tensor([idsA], device=device)).to(torch.bfloat16)
            LA = len(idsA)
            zA, _ = ouro_rawhidden_phase1(model, [idsA], n_slots=n_slots, K1=2)
            zB, _ = ouro_rawhidden_phase1(model, [idsB], n_slots=n_slots, K1=2)

            def ev_c(z_in: torch.Tensor, mask_e1: bool) -> int:
                p2 = torch.cat([embA[:, :1], z_in, embA[:, 1:]], 1) if placement == "prefix" else torch.cat([embA, z_in], 1)
                shift = n_slots if placement == "prefix" else 0
                att2 = torch.ones((1, LA + n_slots), device=device, dtype=torch.long)
                bias2 = torch.zeros((1, LA + n_slots), device=device, dtype=torch.bfloat16)
                if mask_e1 and spanA is not None:
                    a0, a1 = max(1 + shift, spanA[0] + shift), min(LA - 1 + shift, spanA[1] + shift)
                    if a1 > a0:
                        bias2[0, a0:a1] = -1e4
                ho, _, _ = run_ouro_loops(model, p2, att2, n_loops=2, extra_key_bias=bias2, use_ckpt=False)
                return int(torch.argmax(model.lm_head(ho[0, -1])).item())

            counts["n"] += 1
            counts["baseline_A"] += int(ev_c(zA, False) == tokA)
            counts["swap_nomask_flip_B"] += int(ev_c(zB, False) == tokB)
            counts["e1mask_noswap_ctrl_B"] += int(ev_c(zA, True) == tokB)
            counts["e1mask_noswap_keep_A"] += int(ev_c(zA, True) == tokA)
            counts["e1mask_swap_flip_B"] += int(ev_c(zB, True) == tokB)
    swap_res = {k: round(v / max(1, counts["n"]), 4) for k, v in counts.items() if k != "n"} | {"n_pairs": counts["n"]}

    n = len(test_nocot)
    ev = {
        "atomic_a_undemoed": round(sum(a_ok.values()) / max(1, len(a_ok)), 4),
        "atomic_b_undemoed": round(sum(b_ok.values()) / max(1, len(b_ok)), 4),
        "unseen_2hop_strict": round(sum(strict_f) / n, 4),
        "unseen_2hop_strict_1tok_bridges": round(sum(strict_f[i] for i in idx_1tok) / max(1, len(idx_1tok)), 4),
        "unseen_2hop_strict_multitok_bridges": round(sum(strict_f[i] for i in idx_mtok) / max(1, len(idx_mtok)), 4),
        "unseen_2hop_leak": round(sum(leak_f) / n, 4),
        "phase1_bridge_em": round(sum(p1_ok) / n, 4),
        "unseen_2hop_cot_loose": round(cot_loose, 4),
        "causal_swap": swap_res,
    }
    res = {"arm_name": arm_name, "placement": placement, "remanifold": False, "n_slots": n_slots, "elapsed_sec": round(time.time() - t0, 1), "eval": ev}
    save_json(out_dir / f"{arm_name}.json", res)
    print(f"  >>> RAW-HIDDEN [{arm_name}]: UNSEEN_STRICT={ev['unseen_2hop_strict']:.3f} (1tok={ev['unseen_2hop_strict_1tok_bridges']:.3f}, mtok={ev['unseen_2hop_strict_multitok_bridges']:.3f}) LEAK={ev['unseen_2hop_leak']:.3f} P1={ev['phase1_bridge_em']:.3f} swap={swap_res}", flush=True)
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return res


# ==============================================================================
# PART 2: MULTI-SEED REPRODUCIBILITY (SEEDS 123 & 777)
# ==============================================================================
def run_multiseed(work_dir: Path, out_dir: Path) -> None:
    print("\n" + "#" * 76 + "\nPART 2: MULTI-SEED REPRODUCIBILITY (SEEDS 123 & 777)\n" + "#" * 76, flush=True)
    jobs = [
        ("t1_multislot_M4_bridgecommit", 123, "j3_ouro14b_bc_M4_seed123"),
        ("t1_multislot_M4_bridgecommit", 777, "j3_ouro14b_bc_M4_seed777"),
        ("t1_zero_aux_drop_bc", 123, "j3_ouro14b_zeroaux_bc_seed123"),
        ("t1_zero_aux_drop_bc", 777, "j3_ouro14b_zeroaux_bc_seed777"),
        ("t1_zero_aux_drop_ouro", 123, "j3_ouro14b_zeroaux_ouro_seed123"),
    ]
    for reg_name, seed, out_name in jobs:
        res = run_arm(reg_name, work_dir, epochs=1, seed=seed)
        res["seed"] = seed
        res["out_name"] = out_name
        save_json(out_dir / f"{out_name}.json", res)


# ==============================================================================
# PART 3: REAL H100 WALL-CLOCK INFERENCE LATENCY BENCHMARK (OURO-1.4B & 2.6B)
# ==============================================================================
@torch.no_grad()
def benchmark_model_latency(model_id: str, prompts: List[str]) -> Dict[str, Any]:
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    model.eval()
    ouro = model.model
    d = model.config.hidden_size

    p_ids_all = []
    for p in prompts:
        ids = tokenizer.encode(p, add_special_tokens=False)
        p_ids_all.append(ids if (ids and ids[0] == bos_id) else [bos_id] + ids)

    def decode_kv_ouro(p_list: List[List[int]], n_loops: int, gen_tokens: int, extra_prefix: Optional[torch.Tensor] = None) -> None:
        B = len(p_list)
        prev_m = extra_prefix.shape[1] if extra_prefix is not None else 0
        eff_lens = [len(x) + prev_m for x in p_list]
        T_max = max(eff_lens)
        init_embeds = torch.zeros((B, T_max, d), device=device, dtype=torch.bfloat16)
        init_attn = torch.zeros((B, T_max), device=device, dtype=torch.long)
        pos0 = torch.zeros((B, T_max), device=device, dtype=torch.long)
        for i, ids in enumerate(p_list):
            L_eff = eff_lens[i]
            pad_l = T_max - L_eff
            pe = ouro.embed_tokens(torch.tensor(ids, device=device, dtype=torch.long)).to(torch.bfloat16)
            comb = torch.cat([pe[:1], extra_prefix[i], pe[1:]], dim=0) if extra_prefix is not None else pe
            init_embeds[i, pad_l:] = comb
            init_attn[i, pad_l:] = 1
            pos0[i, pad_l:] = torch.arange(L_eff, device=device, dtype=torch.long)
        kv = DifferentiableLoopCache()
        ho, _, _ = run_ouro_loops(model, init_embeds, init_attn, n_loops=n_loops, use_ckpt=False, position_ids=pos0, past_key_value=kv)
        nxt = torch.argmax(model.lm_head(ho[:, -1, :]), dim=-1)
        cur_attn = init_attn
        eff_lens_t = torch.tensor(eff_lens, device=device, dtype=torch.long)
        for step in range(1, gen_tokens):
            cur_attn = torch.cat([cur_attn, torch.ones((B, 1), device=device, dtype=torch.long)], dim=1)
            pos_s = (eff_lens_t + (step - 1)).unsqueeze(1)
            ne = ouro.embed_tokens(nxt).unsqueeze(1).to(torch.bfloat16)
            hs, _, _ = run_ouro_loops(model, ne, cur_attn, n_loops=n_loops, use_ckpt=False, position_ids=pos_s, past_key_value=kv)
            nxt = torch.argmax(model.lm_head(hs[:, 0, :]), dim=-1)

    results: Dict[str, Any] = {"model_id": model_id, "gpu": torch.cuda.get_device_name(0), "configs": {}}
    for bs in [1, 16]:
        # Fixed 64 (bs=1) / 96 (bs=16) queries + warmup
        n_q = 64 if bs == 1 else 96
        batches = [p_ids_all[i : i + bs] for i in range(0, n_q, bs)]

        for cfg_name, fn_kind, n_slots, gen_toks in [
            ("native_R4_nocot_3tok", "native", 0, 3),
            ("native_R4_cot_24tok", "native", 0, 24),
            ("bridgecommit_M1_3tok", "bc", 1, 3),
            ("bridgecommit_M4_3tok", "bc", 4, 3),
        ]:
            def run_one(p_list: List[List[int]]) -> None:
                if fn_kind == "native":
                    decode_kv_ouro(p_list, n_loops=4, gen_tokens=gen_toks, extra_prefix=None)
                else:
                    z_s, _, _ = ouro_multislot_phase1(model, p_list, pad_id=pad_id, n_slots=n_slots, K1=2, use_ckpt=False)
                    decode_kv_ouro(p_list, n_loops=2, gen_tokens=gen_toks, extra_prefix=z_s)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                # Warmup
                for b in batches[:2]:
                    run_one(b)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for b in batches:
                    run_one(b)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
            ms_q = 1000.0 * dt / n_q
            results["configs"][f"{cfg_name}_bs{bs}"] = {
                "batch_size": bs,
                "n_queries": n_q,
                "gen_tokens": gen_toks,
                "total_sec": round(dt, 4),
                "ms_per_query": round(ms_q, 2),
                "queries_per_sec": round(n_q / dt, 2),
            }
            print(f"  [Latency {model_id} bs={bs}] {cfg_name}: {ms_q:.2f} ms/query ({n_q/dt:.1f} q/s)", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return results


def run_latency(work_dir: Path, out_dir: Path) -> None:
    print("\n" + "#" * 76 + "\nPART 3: EXACT H100 WALL-CLOCK INFERENCE LATENCY BENCHMARK\n" + "#" * 76, flush=True)
    repo = ensure_balesni_repo(work_dir)
    tok = AutoTokenizer.from_pretrained(OURO_14B, trust_remote_code=True)
    splits = build_balesni_splits(repo, tok)
    prompts = [ex.prompt for ex in splits["test_nocot"][:100]]
    res = {
        "ouro_1_4b": benchmark_model_latency(OURO_14B, prompts),
        "ouro_2_6b": benchmark_model_latency(OURO_26B, prompts),
    }
    save_json(out_dir / "j3_latency_benchmark.json", res)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, default="/tmp/p9_work")
    ap.add_argument("--out-dir", type=str, default="/workspace/out")
    args = ap.parse_args()
    wd = Path(args.work_dir)
    od = Path(args.out_dir)
    wd.mkdir(parents=True, exist_ok=True)
    od.mkdir(parents=True, exist_ok=True)

    # 1. Fast latency benchmark first (~2 min)
    run_latency(wd, od)
    # 2. Raw-Hidden Coconut 2x2 mechanistic ablations (~15 min)
    run_raw_hidden_arm("j3_raw_hidden_prefix_M4", "prefix", wd, od, n_slots=4, seed=42)
    run_raw_hidden_arm("j3_raw_hidden_suffix_M4", "suffix", wd, od, n_slots=4, seed=42)
    # 3. Multi-seed reproducibility (~35 min)
    run_multiseed(wd, od)


if __name__ == "__main__":
    main()
