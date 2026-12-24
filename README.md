# Marlin: Recurrent KV Memory for Looped Language Models

[![arXiv](https://img.shields.io/badge/arXiv-2612.39723-b31b1b.svg)](https://arxiv.org/abs/2612.39723)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-Paper_Page-FFD21E.svg)](https://huggingface.co/papers/2612.39723)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB.svg)](https://www.python.org/)

Official PyTorch primitives and reproduction scripts for [Marlin: Recurrent KV Memory for Looped Language Models](https://arxiv.org/abs/2612.39723) by Konstantinos Sarantinos and Gregory Sarantinos (Simeron Technologies).

## Method

Pretrained looped language models reuse shared Transformer blocks per token, but reach 0.0% strict accuracy on unseen zero-leakage two-hop queries without chain-of-thought (CoT), even after brief fine-tuning with an intermediate bridge loss. Two bottlenecks cause this failure in post-hoc adaptation. Hidden states leaving an intermediate loop sit off the input embedding manifold $E_{\text{in}}$, and in-place recurrence overwrites the same token position instead of storing intermediate state in dedicated key-value slots separate from the prompt.

Marlin adds zero architectural parameters (adaptation uses LoRA or full fine-tuning on existing weights). Phase 1 projects intermediate loop hidden states back onto $E_{\text{in}}$ using differentiable top-$k$ soft decoding with RMS matching (`soft_decode_topk` and `soft_decode_topk_module`). Phase 2 writes the projected latent slots $z_{1:M}$ immediately after `BOS` so later loops attend to the committed bridge state and emit the final answer without CoT tokens.

![Marlin Mechanism Overview](assets/fig1_architecture.png)

## Main results

### Cross-architecture two-hop composition (n = 243, zero entity leakage)

![Cross-Architecture Results and Causal Bridge Swaps](assets/fig2_cross_architecture_4models.png)

| Model | Method | Adaptation | Prefill Block Passes | Unseen 2-Hop Strict (%) | Multi-Token Bridge (%) | Bridge Leak (%) | Unmasked Swap Flip (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Ouro-1.4B (untied) | Native + Aux | Full FT | 96 | 0.0 | 0.0 | 53.9 | 0.0 |
| Ouro-1.4B (untied) | DiscoLoop + Aux | Full FT | 96 | 1.7 | 0.0 | 51.0 | 2.0 |
| Ouro-1.4B (untied) | **Marlin (M=4)** | Full FT | 96 | **98.8** | **96.7** | **0.4** | **97.0** |
| Ouro-2.6B (untied) | Native + Aux | Full FT | 192 | 0.0 | 0.0 | 64.6 | 0.0 |
| Ouro-2.6B (untied) | DiscoLoop + Aux | Full FT | 192 | 3.7 | 3.3 | 65.0 | 4.0 |
| Ouro-2.6B (untied) | **Marlin (M=4)** | Full FT | 192 | **99.6** | **100.0** | **0.4** | **100.0** |
| Huginn-3.5B (tied) | Native + Aux | LoRA | 68 | 0.0 | 0.0 | 15.2 | N/A |
| Huginn-3.5B (tied) | **Marlin (M=4)** | LoRA | 72 | **99.2** | **97.4** | **0.4** | **99.0** |
| Huginn-3.5B (tied) | Native + Aux | Full FT | 68 | 0.0 | 0.0 | 16.9 | N/A |
| Huginn-3.5B (tied) | **Marlin (M=4)** | Full FT | 72 | **95.5** | **92.1** | **0.4** | **96.0** |
| NVIDIA Dory1.0-4B (nGPT untied) | Native + Aux (R=4) | Full FT | 96 | 0.0 | 0.0 | 22.6 | 0.0 |
| NVIDIA Dory1.0-4B (nGPT untied) | **Marlin (M=4, 1+1)** | Full FT | **72 (-25%)** | **98.4** | **94.7** | **0.0** | **99.0** |

Notes on Table 1:
- **Unmasked Swap Flip** measures counterfactual bridge-slot swaps (`n = 100` pairs) with prompt entity `e1` still visible (Marlin retains 0.0% of Query A's answer on all five rows). The standalone package also exports a corrected offset-based `marlin.find_subspan_token_indices` helper that handles leading-space byte-level BPE tokens cleanly.
- **Prefill Block Passes** counts full-sequence prefill blocks (`36 + 36 = 72` vs. `96` on Dory1.0-4B). For `M = 4`, Phase 1 runs 3 extra single-token 36-block slot steps, giving -10.4% KV-cached token-layer FLOPs at `T = 18` tokens (and 180 sequential block passes before token 1).

### Additional findings

On synthetic Markovian chains (100 test starts across 10 disjoint 105-cycles on entity-disjoint Graph B), overwriting one fixed virtual-prefix register maintains 100.0% zero-shot accuracy at 2, 3, 4, 10, 25, 50, and 100 hops after training on chains of length 1 to 3. All 1,050 atomic edges of Graph B are memorized during training (41.2% of training rows), only multi-hop walks (H >= 2) on Graph B and depths H >= 4 are unseen, and an external loop runs 2H passes (matched up to R = 200 loops for Native and DiscoLoop, which both stay at 0.0%).

With auxiliary bridge supervision removed and Phase-2 interior prompt-token dropout (`p = 0.5`), single-slot Marlin (M=1) reaches 85.2% strict unseen accuracy and 85.0% unmasked causal swap flips on Ouro-1.4B. Matched Native and DiscoLoop controls with the same dropout stay at 0.0%.

On TwoHopFact (26 held-out Wikipedia relation types on Ouro-1.4B), Marlin (M=6) reaches 83.0% conditioned composability (n = 47 both-known queries) compared to 64.3% untouched (n = 56), 75.6% Native + Aux (n = 45, Fisher p = 0.445 vs. Marlin), and 63.6% DiscoLoop + Aux (n = 33). On real-entity swaps with partial-span masking (tokens 1..end of multi-token names), Marlin reaches 64.3% flips (n = 28) versus 14.8% Native (n = 27) and 61.1% DiscoLoop (n = 18), and stays at 7.1% on unmasked swaps compared to 61.1% for DiscoLoop. In standard R = 4 inference, WikiText-2 perplexity (first 8,192 test tokens) is 17.00 (17.32 untouched, 17.90 Native, 17.28 DiscoLoop), ARC-Easy (n = 200) is 80.0% (72.5% untouched, 79.0% Native, 79.5% DiscoLoop), and ARC-Challenge (n = 200) is 54.5% (48.5% untouched, 56.5% Native, 55.5% DiscoLoop).

On short prompts (`T ~ 18`) on an NVIDIA H100 PCIe GPU (KV-cached eager SDPA, batch sizes 1 and 16 on Ouro-1.4B and Ouro-2.6B), four-slot Marlin runs 6.3 to 7.0x faster than fixed 24-token explicit CoT. Single-slot Marlin (M=1, single-token bridges only) runs 11.3 to 12.3x faster. Roughly 2x of this speedup comes from decoding at K2 = 2 loops rather than R = 4, and the remaining ~3.3x comes from eliminating 24 CoT tokens (on long contexts, Phase-2 prefix re-prefill reduces this margin).

## Quick start

Install the standalone PyTorch package:

```bash
pip install -e .
```

Phase 1 and Phase 2 work with tied or untied LM heads as well as custom heads with learned logit scaling such as NVIDIA `DoryLMHead`:

```python
import torch
from marlin import (
    inject_virtual_prefix,
    overwrite_register_slots,
    soft_decode_topk_module,
)

# Phase 1: project intermediate post-norm loop state h_p1 onto E_in
z_slot, slot_logits = soft_decode_topk_module(
    hidden=h_p1[:, -1, :],            # (B, D)
    lm_head=model.lm_head,            # preserves custom scaling such as DoryLMHead
    embed_weight=embed_weight,        # (V, D) input token embedding table E_in
    k=128,
    tau=1.0,
    match_embed_rms=True,
)

# Phase 2: write M latent slots right after BOS -> [BOS, z_1..z_M, x_2..x_T]
phase2_embeds, phase2_mask = inject_virtual_prefix(
    prompt_embeds=prompt_embeds,      # (B, T, D)
    memory_slots=z_slot.unsqueeze(1), # (B, M, D)
    attention_mask=attention_mask,    # (B, T)
)

# Optional O(1)-length multi-hop update: overwrite the fixed register after BOS
next_hop_embeds = overwrite_register_slots(
    seq_embeds=phase2_embeds,
    new_slots=next_z_slot.unsqueeze(1),
    n_prev_slots=1,
)
```

Run the CPU unit tests:

```bash
python -m unittest discover -s tests -v
```

## Reproducing experiments

Install experiment dependencies from `requirements.txt`. Ouro-1.4B, Ouro-2.6B, and Huginn-3.5B ran on `transformers==4.57.6`. NVIDIA Dory1.0-4B ran on `transformers>=5.27.1`.

```bash
# NVIDIA Dory1.0-4B (Table 1)
python experiments/dory_and_huginn_fullft.py --stage dory --out-dir out/

# UMD Huginn-3.5B Full FT (Table 1)
python experiments/dory_and_huginn_fullft.py --stage huginn --out-dir out/

# Ouro-1.4B and Ouro-2.6B cross-architecture and ablation runs (Table 1)
python experiments/balesni_ouro_huginn.py --work-dir out/ --arms t1_multislot_M4_bridgecommit,t2_ouro26b_bridgecommit_M4

# Matched 1-epoch Ouro-1.4B Native and DiscoLoop controls (Table 1)
python experiments/matched_1ep_controls.py --out-dir out/

# 100-hop Markovian extrapolation and GSM8K boundary test
python experiments/extrapolation_100hop_and_gsm8k.py --out-dir out/

# Unseen Wikipedia relations and real-entity causal swaps
python experiments/wikipedia_twohopfact.py --work-dir out/

# H100 latency benchmark and multi-seed ablations
python experiments/ablations_and_latency.py --out-dir out/
```

The experiment scripts retain the original working identifier `bridgecommit` for Marlin in arm names and output keys.

## Limits and boundary results

- **GSM8K without CoT (n = 1,319):** Single-phase 16-slot Marlin reaches 21.0% exact accuracy compared to 20.2% for native no-CoT fine-tuning, 11.8% untouched, and 74.4% for native explicit CoT.
- **CRUXEval without CoT (n = 200):** Fine-tuned Native No-CoT beats two-phase latent Marlin on both scales: 37.0% vs. 33.0% / 32.0% on Ouro-1.4B (explicit CoT: 42.0% / 43.5%) and 44.0% vs. 39.5% on Ouro-2.6B (explicit CoT: 48.5%). DiscoLoop reaches 24.5% (1.4B) and 22.5% (2.6B).
- **Low-data Greek two-hop chains (60 training chains, 5 to 11 byte-token UTF-8 bridges):** Phase 1 decodes 82.5% of unseen bridge names verbatim, but end-to-end strict two-hop accuracy stays at 0.0%.
- **Sparse SOCRATES and strict zero-overlap Wikipedia:** On zero-shot SOCRATES (n = 1,200), both-known single-hop coverage is n = 1 to 3 across arms. On strict zero-entity-overlap TwoHopFact (n = 473), both-known coverage is n = 3 to 4 (50.0% Marlin vs. 66.7% Native).

## Repository layout

```text
marlin/
|-- marlin/             Standalone PyTorch primitives (projection, virtual prefix KV, BPE span helper)
|-- experiments/        Reproduction scripts for Ouro, Huginn, NVIDIA Dory1.0-4B, 100-hop, Wikipedia, latency
|-- assets/             Architecture diagram and main results figure
\-- tests/              CPU unit tests for marlin primitives
```

## Citation

```bibtex
@article{sarantinos2026marlin,
  title={Marlin: Recurrent KV Memory for Looped Language Models},
  author={Sarantinos, Konstantinos and Sarantinos, Gregory},
  journal={arXiv preprint arXiv:2612.39723},
  year={2026}
}
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
