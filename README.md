# S.Q.U.I.S.H. v2 — Asymmetric Compression Study on `Qwen/Qwen4-35B-A3B`

[![Open Research Prototype](https://img.shields.io/badge/Status-Open%20Research%20Prototype-blue.svg)](#empirical-findings)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](#repository-layout)

**S.Q.U.I.S.H. v2** (*Sensitivity-calibrated Quantized Unitary Incoherence + Shared-subspace Hybrid*) is a mixed-precision, FWHT-preconditioned quantization and decoupled embedding architecture evaluated on `Qwen/Qwen4-35B-A3B` (`~57B` total weights: `35.04B` transformer backbone + `20.48B` Layer-1 Per-Layer Embedding n-gram table).

We benchmark two quantized checkpoints (`SQUISH-v2 Ultra` @ `18.537 GiB` and `SQUISH-v2 SweetSpot` @ `20.412 GiB` with `Engram-Pack 3B`, plus a `12.961 GiB` No-Engram ablation) directly against official `BF16` top-64 anchor logits and five `unsloth/Qwen4-35B-A3B-GGUF` Dynamic 2.0 baselines (`UD-IQ1_S` through `UD-IQ4_XS`).

> **Honest Research Framing (Tier B):** Under strict matched total byte footprints (`GiB`), `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ1_S`, `19.811 GiB`, KLD `0.1148`) outperforms `SQUISH-v2 SweetSpot + Engram-3B` (`20.412 GiB`, KLD `0.1308`, paired `dKLD = +0.0160 [+0.0099, +0.0219]`). Meanwhile, `SQUISH-v2 Ultra + Engram-3B` (`18.537 GiB`, KLD `0.1587`) extends compression `1.274 GiB` below Unsloth's smallest GGUF, and our `Engram-Pack 3B` ablation quantifies the criticality of Qwen4's Layer-1 PLE n-gram table (`6.6x` overall KLD degradation and `49.9x` code KLD degradation when dropped).

---

## Pareto Curve & Core Numbers

![S.Q.U.I.S.H. v2 vs Unsloth GGUF KLD Pareto Curve](docs/results/pareto_curve.png)

| Variant / Baseline | Size (GiB) | Overall KLD `[95% CI]` | Top-1 Flip % | Prose KLD (WikiText-2) | Code KLD |
| :--- | ---: | :--- | ---: | ---: | ---: |
| `SQUISH-v2 SweetSpot` (No Engram) | `12.961` | `0.8669` `[0.8313, 0.9029]` | `19.01%` | `2.9189` | `0.9532` |
| `SQUISH-v2 Ultra + Engram-3B` | `18.537` | `0.1587` `[0.1490, 0.1690]` | `7.05%` | `0.6491` | `0.0302` |
| `Unsloth UD-IQ1_S` | `19.811` | `0.1148` `[0.1078, 0.1224]` | `6.23%` | `0.4814` | `0.0202` |
| `SQUISH-v2 SweetSpot + Engram-3B` | `20.412` | `0.1308` `[0.1223, 0.1395]` | `6.46%` | `0.5343` | `0.0191` |
| `Unsloth UD-IQ2_XXS` | `21.790` | `0.0835` `[0.0780, 0.0889]` | `5.15%` | `0.3483` | `0.0121` |
| `Unsloth UD-IQ2_M` | `24.785` | `0.0489` `[0.0456, 0.0524]` | `3.74%` | `0.2038` | `0.0074` |
| `Unsloth UD-IQ3_XXS` | `26.762` | `0.0387` `[0.0362, 0.0414]` | `3.12%` | `0.1597` | `0.0061` |
| `Unsloth UD-IQ4_XS` | `29.836` | `0.0297` `[0.0275, 0.0321]` | `2.59%` | `0.1213` | `0.0036` |

Full details, paired confidence intervals, Engram ablation metrics, and Gate 2 sanity results are in [`docs/results/benchmark_table.md`](docs/results/benchmark_table.md).

---

## Architecture Summary

1. **Fast Walsh-Hadamard Incoherence (`squish/hadamard.py`):** Blockwise (`B=512`) seeded Hadamard rotation preconditions outlier-heavy weights prior to codebook quantization with zero learned overhead.
2. **Codebooks & Bit-Packing (`squish/codebooks.py`, `squish/quantizers.py`):**
   - `q2_lm`: 2-bit non-uniform Lloyd-Max scalar codebook (`2.0 + scale`).
   - `q25_pair`: 2.5 bpw 2D paired grid quantization (`5 bits / pair` -> `32` levels).
   - `q3_lm`: 3-bit Lloyd-Max scalar codebook (`3.0 + scale`).
   - `st34`: Sparse ternary / 3-of-4 structured bitmask packing (`1.625 BPW`).
3. **Heterosynaptic LP Sensitivity Allocator (`squish/allocator.py`):** Per-layer linear program assigning expert bitwidths weighted by measured routing frequency and rotated Hessian trace (`H_rot`).
4. **Shape-Gated EoRA Compensation (`squish/eora.py`):** Low-rank (`rank=16` / `32`) activation-aware residual error recovery stored in compact FP16/int8 factors.
5. **Decoupled `Engram-Pack 3B` (`squish/qwen4_loader.py`):** Compresses Qwen4's `20.48B` Layer-1 PLE n-gram table from `40.96 GB` (`BF16`) down to `7.451 GiB` (`3.125 BPW`) served lazily via `safetensors.safe_open` row slices without consuming GPU VRAM.

---

## Repository Layout

- `squish/` — Core library (`hadamard.py`, `codebooks.py`, `quantizers.py`, `eora.py`, `allocator.py`, `moe_quant.py`, `linear.py`, `serialization.py`, `qwen4_loader.py`, `cu_tracker.py`).
- `scripts/` — Colab streaming calibration/quantization (`stage2_full_quantize.py`), full-vocab C++ GGUF KLD runner (`gguf_kld_runner.cpp`), KLD suite (`stage3_kld_eval.py`), and paired Gate 2 evaluator (`stage3_gate2_paired.py`).
- `docs/` — Methodology (`SQUISH_V2_THEORY_AND_METHODOLOGY.md`), sweep protocol (`BENCHMARK_SWEEP_PROTOCOL.md`), raw JSON logs, and static GitHub Pages showcase (`index.html`).
- `tests/` — Unit tests (`pytest tests/`).

---

## Reproducing Locally & Using the Reference Loader

```bash
pytest -v tests/
```

```python
import torch
from squish.qwen4_loader import load_squish_qwen4

model = load_squish_qwen4(
    checkpoint_dir="path/to/sweetspot",
    engram_dir="path/to/engram_pack_3b",
    device="cuda",
    dtype=torch.bfloat16,
)
```

*(Note: `squish/qwen4_loader.py` is an un-fused PyTorch reference loader intended for reproducibility and KLD research (`~0.25 tok/s` decoding on T4 without custom CUDA kernels or `flash-linear-attention`).)*
