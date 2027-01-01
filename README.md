<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banner_dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/banner_light.svg">
    <img alt="Marlin banner" src="assets/banner_light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://huggingface.co/spaces/SimeronAI/Marlin-4B-Demo">Live Demo</a> |
  <a href="https://colab.research.google.com/github/simeronAI/marlin/blob/main/examples/marlin_4b_colab.ipynb">Colab</a> |
  <a href="#models">Models</a> |
  <a href="#benchmarks">Benchmarks</a> |
  <a href="#quick-start">Quick Start</a> |
  <a href="#how-marlin-works">Architecture</a> |
  <a href="#reproducing-paper-1">Paper 1</a> |
  <a href="#citation">Citation</a>
  <br>
  <b>License</b>: <a href="LICENSE">Apache-2.0</a> | <b>Paper</b>: <a href="https://arxiv.org/abs/2612.39723">arXiv:2612.39723</a> | <b>Models</b>: <a href="https://huggingface.co/SimeronAI">Hugging Face</a>
</p>

**Marlin** (`marlin-kv`) is the official PyTorch library, evaluation suite, and open-weight model family for [Marlin: Recurrent KV Memory for Looped Language Models](https://arxiv.org/abs/2612.39723) by Konstantinos Sarantinos and Gregory Sarantinos (Simeron Technologies).

* **Marlin-4B (2.6 GB `Q4_K_M`, trained on Qwen3.5-4B, 256K context):** 66.0% 6-exam BF16 average at 114.9 tok/s (`Q4_K_M`) on Apple M4 Max, leading all <= 4 GB models, matching Devstral Small 2 24B (66.0% vs. 65.1%), and beating Ministral 3 (3B, 8B, 14B), Gemma 4 E2B (5B total), Phi-4 14B, Qwen3-8B, and base Qwen3.5-4B.
* **Marlin-4B-Dory (trained on NVIDIA Dory 2.0-4B, zero external teacher):** 100% pure self-distillation lifting fast `K=2` MATH-500 from 21.4% to 70.0% (+48.6 pp) and 6-exam avg from 51.8% to 61.1%.
* **Marlin-9B (5.3 GB, trained on Qwen3.5-9B):** Drop-in `k=1` weights reaching 62.1% GPQA Diamond (+12.6 pp vs. base 9B), 90.8% HumanEval, and 93.2% GSM8K at 2.6x faster decode.
* **Zero extra parameters and raw logs included:** Every table and chart traces directly to raw JSON files in `eval_results/`.

## Models

| Model | Trained On | 4-Bit Size | Highlights | License |
| :--- | :--- | :---: | :--- | :---: |
| **[Marlin-4B](https://huggingface.co/SimeronAI/Marlin-4B)** | `Qwen3.5-4B` | 2.6 GB (`Q4_K_M`) | 66.0% 6-exam BF16 avg, 114.9 tok/s M4 Max, 3.6x faster than Qwen3.5-9B | Apache-2.0 |
| **[Marlin-9B](https://huggingface.co/SimeronAI/Marlin-9B)** | `Qwen3.5-9B` | 5.3 GB (`Q4_K_M`) | Drop-in `k=1`: 62.1% GPQA (+12.6 pp), 90.8% HumanEval, 93.2% GSM8K | Apache-2.0 |
| **[Marlin-4B-Dory](https://huggingface.co/SimeronAI/Marlin-4B-Dory)** | `NVIDIA Dory 2.0-4B` | 2.5 GB (est.) | Pure zero-teacher `K=2`: 61.1% avg (+9.3 pp vs. NT), 70.0% MATH-500 (+48.6 pp) | OpenMDW-1.1 |

## Benchmarks

All six-exam accuracy scores below are BF16 on H100 (`k=8, B=512` for `Marlin-4B`, `64.8%` in drop-in `k=1` BF16), while `2.6 GB` (`2.55 GiB`) is the `Q4_K_M` GGUF footprint (on 30-problem M4 Max `Q4_K_M` slices, HumanEval is 93.3%, MATH-500 is 70.0%, and GPQA is 43.3% vs. 54.0% BF16). All models ran inside the same zero-shot greedy No-Think evaluation setup (`temperature=0.0`, `max_tokens=2048`, `enable_thinking=False` for baselines, `B=512` bounded slots for Marlin, and native `mistral_common` chat formatting for Mistral 3 and Devstral 2) across GPQA Diamond (`N=198`), MATH-500 (`N=500`), HumanEval (`N=164`), MBPP (`N=257`), IFEval (`N=541`), and LiveCodeBench v6 (`N=175`). `Gemma 4 E2B` (9.4% boxed) and `Gemma 4 E4B` (4.2% boxed) use official `math_verify` on MATH-500 so omitted `\boxed{}` formatting is never penalized. Raw JSON outputs are committed under `eval_results/`. All charts use linear axes.

### 1. `Marlin-4B` vs. Latest 2025-2026 Open Models (3B to 24B, Linear Scale)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/marlin_4b_pareto_speed_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/marlin_4b_pareto_speed_light.png">
    <img alt="Marlin-4B Speed vs. Accuracy Pareto Frontier Across 13 Latest Sub-25B Open Models (Linear Scale)" src="assets/marlin_4b_pareto_speed_light.png" width="98%">
  </picture>
</p>

| Benchmark | Metric | Marlin-4B | Gemma 4 12B | Gemma 4 E4B (8B) | Qwen3.5-9B | Devstral 2 24B | Ministral 3 14B | Gemma 4 E2B (5B) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| GPQA Diamond | Pass@1 | 54.0 | **63.6** | 44.4 | 49.5 | 52.5 | 52.5 | 33.3 |
| MATH-500 | Pass@1 | 71.8 | **87.4** | 78.0 | 78.4 | 71.0 | 69.4 | 72.2 |
| HumanEval | Pass@1 | 86.6 | **98.2** | 91.5 | 88.4 | 84.8 | 82.3 | 80.5 |
| MBPP | Pass@1 | 77.8 | **89.5** | 83.3 | 82.1 | 79.0 | 76.6 | 77.8 |
| IFEval | Prompt Strict | 78.4 | **85.8** | 83.0 | 81.9 | 73.9 | 68.2 | 77.5 |
| LiveCodeBench v6 | Pass@1 | 27.4 | **43.4** | 34.9 | 32.6 | 29.7 | 27.4 | 29.1 |
| **6-Exam Average** | Mean (%) | 66.0 | **78.0** | 69.2 | 68.8 | 65.1 | 62.7 | 61.7 |
| **4-Bit Size / Est. Decode (`100 GB/s`)<sup>1</sup>** | GB / Seconds | **2.6 GB / 11.2 s** | 7.5 GB / 45.8 s | 5.3 GB / 43.1 s | 5.3 GB / 40.8 s | 14.3 GB / 85.4 s | 8.7 GB / 58.2 s | 3.1 GB / 27.1 s |

<sup>1</sup> `Est. Decode (100 GB/s)` = unweighted 6-exam mean total generated tokens (hidden + visible) * 4-bit size / `100 GB/s`. For `Marlin-4B`: `(282.8 hidden + 149.5 visible) = 432.3 tokens * 2.6 GB / 100 = 11.2 s` (`11.0 s` at `2.55 GiB`, `11.8 s` at `2.74 GB`).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks_light.png">
    <img alt="Marlin-4B vs. Latest 2025-2026 Sub-25B Open Models Including Gemma 4 and Ministral 3 / Devstral 2 (Linear Scale)" src="assets/benchmarks_light.png" width="96%">
  </picture>
</p>

`Marlin-4B` (66.0% BF16, 2.6 GB `Q4_K_M`, 11.2 s) remains the top model under 4 GB, matches `Devstral Small 2 24B` (65.1%, 14.3 GB) at 5.5x smaller size, and beats `Ministral 3 14B` (62.7%), `Ministral 3 8B` (58.8%), `Ministral 3 3B` (54.8%), and `Gemma 4 E2B` (61.7%, 5.1B total, 3.1 GB). Larger models scoring higher overall require 2x to 3x more memory and 3.6x to 4.1x slower decode: `Qwen3.5-9B` (68.8%, 5.3 GB, 40.8 s), `Gemma 4 E4B` (69.2%, 8.0B total, 5.3 GB, 43.1 s), and `Gemma 4 12B` (78.0%, 7.5 GB, 45.8 s). Under the matched 2,048-token `math_verify` grader, `Marlin-4B` scores 82.8% on MATH-500 (67.8% 6-exam average). Our larger **`Marlin-9B`** (`k=1` standard weights, 5.3 GB, 15.5 s) reaches **62.1% GPQA Diamond**, **90.8% HumanEval**, **82.5% MBPP**, and **93.2% GSM8K**.

### 2. `Marlin-4B-Dory` vs. Initial NVIDIA Dory 2.0-4B (Fast `K=2` Mode, Zero External Teacher)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/dory_linear_gains_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/dory_linear_gains_light.png">
    <img alt="Marlin-4B-Dory Linear Accuracy Delta and Token Efficiency vs. Initial Dory 2.0-4B" src="assets/dory_linear_gains_light.png" width="98%">
  </picture>
</p>

| Benchmark (`K=2` Fast Mode) | Initial Dory 2.0-4B (NT) | Initial Dory 2.0-4B (`B=256`) | Marlin-4B-Dory (`k=8`) | Marlin-4B-Dory (`k=1`) |
| :--- | :---: | :---: | :---: | :---: |
| GPQA Diamond | 34.8 | 38.4 | 37.9 | **39.4** |
| MATH-500 | 21.4 | 46.8 | **70.0** | 68.2 |
| HumanEval | 81.7 | 60.4 | **88.4** | **88.4** |
| MBPP | 72.8 | 66.1 | 73.5 | **73.9** |
| IFEval | **74.5** | 57.3 | 71.2 | 70.8 |
| LiveCodeBench v6 | **25.7** | 21.7 | **25.7** | 25.1 |
| HMMT 25 | 0.0 | 0.0 | **10.0** | N/A |
| **6-Exam Average** | 51.8 | 48.4 | **61.1** | 61.0 |
| **Mean Total Tokens (`K=2`)** | **256.2** | 503.5 | 442.4 | 444.2 |

100% pure NVIDIA self-distillation (zero external teacher). NVIDIA's uncapped 20k-token `K=4` thinking mode was left untouched.

### 3. Paper 1: Unseen Two-Hop Composition (`n = 243`, Zero Entity Leakage)

| Model | Method | Prefill Passes | Unseen 2-Hop Strict (%) | Multi-Token Bridge (%) | Unmasked Swap Flip (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Ouro-1.4B | Native + Aux | 96 | 0.0 | 0.0 | 0.0 |
| Ouro-1.4B | **Marlin (`M=4`)** | 96 | **98.8** | **96.7** | **97.0** |
| Ouro-2.6B | Native + Aux | 192 | 0.0 | 0.0 | 0.0 |
| Ouro-2.6B | **Marlin (`M=4`)** | 192 | **99.6** | **100.0** | **100.0** |
| Huginn-3.5B | Native + Aux | 68 | 0.0 | 0.0 | N/A |
| Huginn-3.5B | **Marlin (`M=4`)** | 72 | **99.2** | **97.4** | **99.0** |
| NVIDIA Dory 1.0-4B | Native + Aux (`R=4`) | 96 | 0.0 | 0.0 | 0.0 |
| NVIDIA Dory 1.0-4B | **Marlin (`M=4`, 1+1)** | **72 (-25%)** | **98.4** | **94.7** | **99.0** |

## Quick Start

### Run `Marlin-4B` locally (2.6 GB, 115 tok/s on Apple M4 Max)

With **Ollama** (one-line pull with bundled concise system prompt and `temperature=0.0`):

```bash
ollama run hf.co/SimeronAI/Marlin-4B --hidethinking
```

Or with **`llama.cpp`** (full stacked speed flags):

```bash
brew upgrade llama.cpp || brew install llama.cpp

llama-cli -hf SimeronAI/Marlin-4B:Q4_K_M \
  -ngl 99 -c 16384 -fa on -ctk q8_0 -ctv q8_0 \
  --reasoning-format deepseek --reasoning-budget 512 \
  --spec-type ngram-simple --temp 0 \
  -sys "Think concisely and directly inside <think>. Give a clear final answer." \
  -p "Write a thread-safe Python TokenBucket rate limiter with refill_rate and capacity."
```

> [!NOTE]
> Qwen3.5 GGUFs require `llama.cpp >= 1.2.0` (build `13368`+) for fused `ssm_beta_alpha` tensors. The flags stack Flash Attention (`-fa on`), 8-bit KV cache (`-ctk q8_0 -ctv q8_0`), Marlin's exact `B=512` thinking cap (`--reasoning-budget 512`), and zero-VRAM n-gram speculative drafting (`--spec-type ngram-simple`). You can also test `Marlin-4B` in your browser via the [Hugging Face Space](https://huggingface.co/spaces/SimeronAI/Marlin-4B-Demo), run it at 60 tok/s on a free T4 GPU in [Google Colab](https://colab.research.google.com/github/simeronAI/marlin/blob/main/examples/marlin_4b_colab.ipynb), or download `Marlin-4B-Q4_K_M.gguf` inside PocketPal AI (iOS/Android) and LM Studio (if LM Studio reports `llama-server` exited before becoming healthy, switch Speculative Decoding from `MTP` to `Off`).

### Install `marlin-kv` PyTorch primitives

```bash
git clone https://github.com/simeronAI/marlin.git
cd marlin
pip install -e .
python -m unittest discover -s tests -v
```

```python
import torch
from marlin import (
    inject_virtual_prefix,
    overwrite_register_slots,
    soft_decode_topk_module,
)

# Phase 1: project intermediate post-norm loop state onto input embedding table E_in
z_slot, slot_logits = soft_decode_topk_module(
    hidden=h_p1[:, -1, :],
    lm_head=model.lm_head,
    embed_weight=embed_weight,
    k=128,
    tau=1.0,
    match_embed_rms=True,
)

# Phase 2: write M latent slots right after BOS -> [BOS, z_1..z_M, x_2..x_T]
phase2_embeds, phase2_mask = inject_virtual_prefix(
    prompt_embeds=prompt_embeds,
    memory_slots=z_slot.unsqueeze(1),
    attention_mask=attention_mask,
)

# Optional O(1)-length multi-hop register update
next_hop_embeds = overwrite_register_slots(
    seq_embeds=phase2_embeds,
    new_slots=next_z_slot.unsqueeze(1),
    n_prev_slots=1,
)
```

When projecting several positions per request, use `soft_decode_slots` to feed Phase 2
without retaining logits for the whole batch. It calls a row-wise head on up to
`chunk_size` positions at a time. Use the existing functions if you need the logits.

```python
from marlin import soft_decode_slots

# (batch, slots, hidden_size) -> (batch, slots, embedding_dim)
memory_slots = soft_decode_slots(h_p1[:, -8:, :], model.lm_head, embed_weight, chunk_size=32)
phase2_embeds, phase2_mask = inject_virtual_prefix(prompt_embeds, memory_slots, attention_mask)
```

<details>
<summary>Additional runtimes (Ollama, vLLM, and Marlin-4B-Dory via NVIDIA Automodel)</summary>

```bash
# One-line Ollama chat (auto-loads Q4_K_M + concise system prompt + temperature 0.0)
ollama run hf.co/SimeronAI/Marlin-4B --hidethinking

# Or download and import locally via the bundled Modelfile
hf download SimeronAI/Marlin-4B Marlin-4B-Q4_K_M.gguf Modelfile --local-dir .
ollama create marlin-4b -f Modelfile
ollama run marlin-4b --hidethinking
```

```bash
vllm serve SimeronAI/Marlin-4B --dtype bfloat16 --max-model-len 32768 --reasoning-parser deepseek_r1
```

```python
import sys
import torch
from huggingface_hub import snapshot_download
from transformers import PreTrainedTokenizerFast

sys.path.insert(0, "Automodel")
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.dory2 import Dory2Config, Dory2ForCausalLM

local_dir = snapshot_download("SimeronAI/Marlin-4B-Dory")
tok = PreTrainedTokenizerFast.from_pretrained(local_dir)
cfg = Dory2Config.from_pretrained(local_dir)
backend = BackendConfig(attn="sdpa", gated_delta_product="torch", linear="torch", rms_norm="torch", rope_fusion=False)
model = Dory2ForCausalLM.from_pretrained(local_dir, config=cfg, backend=backend, torch_dtype=torch.bfloat16).to("cuda")
```

</details>

## How Marlin Works

Intermediate hidden states in looped language models drift off the input embedding manifold `E_in` and overwrite the same token position in place. Marlin adds zero architectural parameters: Phase 1 projects intermediate states back onto `E_in` via top-k soft decoding with RMS matching, and Phase 2 writes those slots into dedicated KV memory after `BOS`.

```mermaid
flowchart LR
  P["Prompt Tokens x_1..x_T"] --> L1["Phase 1: Intermediate Loop State h_p1"]
  L1 --> SD["soft_decode_topk_module (Project onto E_in + RMS Match)"]
  SD --> KV["Phase 2: Commit Slots z_1..z_M in Dedicated KV Memory"]
  P --> KV
  KV --> L2["Bounded Silent Reasoning (<= 512 Slots)"]
  L2 --> ANS["Direct Answer (5 to 8 Visible Tokens on Math/Science)"]
```

## Reproducing Paper 1

Install `requirements.txt` (`transformers==4.57.6` for Ouro and Huginn, `transformers>=5.27.1` for NVIDIA Dory 1.0-4B).

<details>
<summary>Paper 1 experiment commands</summary>

```bash
pip install -r requirements.txt
python experiments/dory_and_huginn_fullft.py --stage dory --out-dir out/
python experiments/dory_and_huginn_fullft.py --stage huginn --out-dir out/
python experiments/balesni_ouro_huginn.py --work-dir out/ --arms t1_multislot_M4_bridgecommit,t2_ouro26b_bridgecommit_M4
python experiments/matched_1ep_controls.py --work-dir out/ --out-dir out/
python experiments/extrapolation_100hop_and_gsm8k.py --out-dir out/
python experiments/wikipedia_twohopfact.py --work-dir out/
python experiments/ablations_and_latency.py --out-dir out/
```

</details>

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for pull request guidelines and [SECURITY.md](SECURITY.md) for vulnerability disclosure.

## Citation

```bibtex
@misc{sarantinos2026marlin,
  title={Marlin: Recurrent KV Memory for Looped Language Models},
  author={Sarantinos, Konstantinos and Sarantinos, Gregory},
  year={2026},
  eprint={2612.39723},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2612.39723}
}
```

## License

`marlin-kv`, `Marlin-4B`, and `Marlin-9B` are released under [Apache-2.0](LICENSE). `Marlin-4B-Dory` follows upstream NVIDIA Dory 2.0-4B's [OpenMDW-1.1](https://openmdw.ai/license/1-1/).
