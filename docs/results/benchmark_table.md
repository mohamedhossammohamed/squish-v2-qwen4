# S.Q.U.I.S.H. v2 Empirical Benchmark Table (`Qwen/Qwen4-35B-A3B`)

> **Release Status:** S.Q.U.I.S.H. v2 (`v0.1 Beta 1`) Open Research Prototype
> Evaluated December 2026 on Google Colab (`T4` / `T4-highmem` / `L4`) against `Qwen/Qwen4-35B-A3B` official BF16 anchor logits and five `unsloth/Qwen4-35B-A3B-GGUF` Dynamic 2.0 baselines.

---

## 1. Primary Gate: Multi-Domain KLD & Top-1 Token-Flip Rate vs. Serialized Footprint

All models were scored with teacher-forced next-token log-probabilities across the exact same `13,931` token positions against cached top-64 log-probabilities from official `Qwen/Qwen4-35B-A3B` (`BF16`), using `1,000` bootstrap resamples (seed `42`) for within-model CIs and `2,000` bootstrap resamples for paired differences.

- **SQUISH-v2** logits come directly from `squish/qwen4_loader.py` (`bfloat16` dequantization, `Engram-Pack 3B` via lazy CPU mmap when enabled).
- **Unsloth GGUF** logits come from direct `libllama.so` (`llama.cpp b13046`) `llama_get_logits_ith` exact full-vocab `log_softmax` across all `248,320` vocabulary entries.
- **Size accounting:** Exact serialized bytes on disk in GiB (`bytes / 1024^3`).

| Model / Variant | Format | Total Size (GiB) | Overall KLD (95% CI) | Overall Top-1 Flip % | Reasoning (296 tok) | Code (2,378 tok) | Prose WikiText-2 (3,066 tok) | Long-8K (8,191 tok) |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| **SQUISH-v2 SweetSpot (No Engram)** | Safetensors (Backbone only) | `12.961` | `0.8669` `[0.8313, 0.9029]` | `19.01%` | `2.0466` | `0.9532` | `2.9189` | `0.0311` |
| **SQUISH-v2 Ultra + Engram-3B** | Safetensors + PLE 3b | `18.537` | `0.1587` `[0.1490, 0.1690]` | `7.05%` | `0.2372` | `0.0302` | `0.6491` | `0.0096` |
| **Unsloth `UD-IQ1_S`** | GGUF (2 shards) | `19.811` | `0.1148` `[0.1078, 0.1224]` | `6.23%` | `0.1074` | `0.0202` | `0.4814` | `0.0054` |
| **SQUISH-v2 SweetSpot + Engram-3B** | Safetensors + PLE 3b | `20.412` | `0.1308` `[0.1223, 0.1395]` | `6.46%` | `0.1750` | `0.0191` | `0.5343` | `0.0107` |
| **Unsloth `UD-IQ2_XXS`** | GGUF (2 shards) | `21.790` | `0.0835` `[0.0780, 0.0889]` | `5.15%` | `0.0765` | `0.0121` | `0.3483` | `0.0053` |
| **Unsloth `UD-IQ2_M`** | GGUF (2 shards) | `24.785` | `0.0489` `[0.0456, 0.0524]` | `3.74%` | `0.0337` | `0.0074` | `0.2038` | `0.0035` |
| **Unsloth `UD-IQ3_XXS`** | GGUF (2 shards) | `26.762` | `0.0387` `[0.0362, 0.0414]` | `3.12%` | `0.0270` | `0.0061` | `0.1597` | `0.0032` |
| **Unsloth `UD-IQ4_XS`** | GGUF (2 shards) | `29.836` | `0.0297` `[0.0275, 0.0321]` | `2.59%` | `0.0232` | `0.0036` | `0.1213` | `0.0033` |

> **Corpus Transparency Note:** The cached `kld_corpus.pt` contains `13,931` scored positions: `296` reasoning tokens (2 synthetic competition-math derivations), `2,378` Python code tokens (Dijkstra implementation + 5 repeated fallback templates when `livecodebench` script loading was unavailable), `3,066` held-out WikiText-2 prose tokens (`6 x 511` non-overlapping segments), and `8,191` synthetic 8K long-context needle-haystack tokens. All 8 models were evaluated on the exact same cached token sequences.

---

## 2. Paired Bootstrap Head-to-Head Comparisons (`n = 13,931` tokens, 95% CI)

Negative deltas indicate lower KLD / lower flip rate (better fidelity) for Model A:

| Comparison (`A - B`) | Size Delta (GiB) | Paired `dKLD` `[95% CI]` | Paired `dFlip` `[95% CI]` | Outcome |
| :--- | ---: | :--- | :--- | :--- |
| `SQUISH-v2 SweetSpot + Engram-3B` − `Unsloth UD-IQ1_S` | `+0.601 GiB` | `+0.0160` `[+0.0099, +0.0219]` | `+0.23 pp` `[-0.14, +0.60]` | `UD-IQ1_S` wins KLD & size; flip rate within noise |
| `SQUISH-v2 Ultra + Engram-3B` − `Unsloth UD-IQ1_S` | `-1.274 GiB` | `+0.0438` `[+0.0378, +0.0498]` | `+0.82 pp` `[+0.42, +1.18]` | `SQUISH-v2 Ultra` reaches smaller sub-19 GiB tier |
| `SQUISH-v2 SweetSpot + Engram-3B` − `Unsloth UD-IQ2_XXS` | `-1.378 GiB` | `+0.0474` `[+0.0416, +0.0536]` | `+1.31 pp` `[+0.95, +1.67]` | `UD-IQ2_XXS` wins KLD at larger footprint |
| `SQUISH-v2 SweetSpot + Engram-3B` − `No-Engram Backbone` | `+7.451 GiB` | `-0.7360` `[-0.7658, -0.7053]` | `-12.55 pp` `[-13.14, -11.99]` | `Engram-Pack 3B` reduces KLD `6.6x` |

---

## 3. Engram-Pack 3B Ablation (`20.48B` PLE n-gram Table @ `3.125 BPW` = `7.451 GiB`)

Decoupling Qwen4 Layer-1 PLE n-gram rows (`160,003,584 x 128`) into `Engram-Pack 3B` (lazy mmap safetensors on CPU) vs. zeroing the n-gram table out (`12.961 GiB` backbone only):

- **Overall KLD:** `0.1308` (ON) vs. `0.8669` (OFF) (`6.62x` lower KLD; `dKLD = -0.7360 [-0.7658, -0.7053]`)
- **Code KLD:** `0.0191` (ON) vs. `0.9532` (OFF) (`49.9x` lower KLD)
- **Prose KLD:** `0.5343` (ON) vs. `2.9189` (OFF) (`5.46x` lower KLD)
- **SimpleQA (v0.1 Eval):** `1/24` (`4.2%`, item #8 hit) with Engram ON vs. `0/15` (`0.0%` partial before 20m cap, item #8 missed) with Engram OFF.

---

## 4. Secondary Evaluation & Decode Throughput (Fixed Non-Thinking `reasoning_effort="off"`, Greedy `temp=0.0`)

`unsloth_ud-iq1_s` ran end-to-end via CUDA `llama-server b13046` (`16.8-48.1 tok/s` short/medium, `0.5 tok/s` 16K RULER). `squish_sweetspot_engram` ran via un-fused reference PyTorch (`0.18-0.30 tok/s` without CUDA MoE kernels or `flash-linear-attention`), completing all `24/24` `SimpleQA` items and hitting its 75-minute wall-clock cap mid-`IFEval` (`6/20`, checkpointed `4/20`).

| Benchmark | Subset `n` | `Unsloth UD-IQ1_S` (`19.811 GiB`) | `SQUISH-v2 SweetSpot + Engram` (`20.412 GiB`) | Paired Delta |
| :--- | ---: | :--- | :--- | :--- |
| `SimpleQA` | `24` | `4.2%` `[0.0%, 12.5%]` (`1/24`) | `4.2%` `[0.0%, 12.5%]` (`1/24`) | `0.000 [0.000, 0.000]` |
| `IFEval` | `20` | `70.0%` `[50.0%, 90.0%]` (`14/20`) | `75.0%` on first 4 (`3/4`, timed out at `6/20`) | Tied (`3/4`) on completed slice |
| `MMLU-Pro` | `24` | `37.5%` `[16.7%, 54.2%]` | `-` *(skipped by 75m cap)* | `-` |
| `GPQA-Diamond` | `16` | `12.5%` `[0.0%, 31.3%]` | `-` *(skipped by 75m cap)* | `-` |
| `AIME 2025` | `10` | `0.0%` *(non-thinking `effort=off`)* | `-` *(skipped by 75m cap)* | `-` |
| `LiveCodeBench` | `8` | `37.5%` `[12.5%, 75.0%]` | `-` *(skipped by 75m cap)* | `-` |
| `16K RULER` | `4` | `100.0%` `[100.0%, 100.0%]` | `-` *(skipped by 75m cap)* | `-` |
| `Vibe Battery` | `30` | `100.0%` structural pass (`30/30`) | `-` *(skipped by 75m cap)* | `-` |
| **Decode Speed (T4/L4)** | `-` | **`~40 tok/s`** (`16.8-48.1 tok/s`) | **`0.25 tok/s`** (`0.18-0.30 tok/s`, eager PyTorch) | Reference loader vs. fused CUDA |
