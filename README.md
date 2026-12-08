# S.Q.U.I.S.H. v2: Asymmetric Compression Study on `Qwen/Qwen4-35B-A3B` (`v0.1 Beta 1`)

**Hugging Face Weights:** https://huggingface.co/aws3712/Qwen4-35B-A3B-SQUISH-v2  
**Interactive Report:** https://mohamedhossammohamed.github.io/squish-v2-qwen4/ ([Benchmarks & CIs](https://mohamedhossammohamed.github.io/squish-v2-qwen4/benchmarks.html) | [Methodology](https://mohamedhossammohamed.github.io/squish-v2-qwen4/methodology.html))

S.Q.U.I.S.H. v2 (*Sensitivity-calibrated Quantized Unitary Incoherence + Shared-subspace Hybrid*) is a mixed-precision, FWHT-preconditioned quantization and decoupled embedding pipeline evaluated on `Qwen/Qwen4-35B-A3B` (35.04B transformer backbone + 20.48B Layer-1 Per-Layer Embedding n-gram table).

In `v0.1 (Beta 1)`, two quantized checkpoints (`SQUISH-v2 Ultra` at `18.537 GiB` and `SQUISH-v2 SweetSpot` at `20.412 GiB` with `Engram-Pack 3B`, plus a `12.961 GiB` No-Engram ablation) are benchmarked directly against official BF16 anchor top-64 logprobs and five `unsloth/Qwen4-35B-A3B-GGUF` Dynamic 2.0 baselines (`UD-IQ1_S` through `UD-IQ4_XS`).

> **v0.1 Classification (Open Research Prototype):** Under matched total serialized bytes (`GiB`), `Unsloth UD-IQ1_S` (`19.811 GiB`, KLD `0.1148`) achieves lower overall KLD than `SQUISH-v2 SweetSpot + Engram-3B` (`20.412 GiB`, KLD `0.1308`, paired delta `+0.0160 [+0.0099, +0.0219]`), while `SweetSpot` edges `UD-IQ1_S` on Python code KLD (`0.0191` vs `0.0202`) and `SQUISH-v2 Ultra` extends down to `18.537 GiB` (`1.274 GiB` smaller than Unsloth's smallest GGUF).

---

## Primary KLD Curve (`13,931` Prompt Tokens)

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

Full paired confidence intervals, `Engram-Pack 3B` ablations, and secondary throughput measurements are documented in [`docs/results/benchmark_table.md`](docs/results/benchmark_table.md) and on the interactive [Benchmarks & CIs page](https://mohamedhossammohamed.github.io/squish-v2-qwen4/benchmarks.html).

---

## Architecture & What's Next in `v0.2`

1. **Fast Walsh-Hadamard Incoherence (`squish/hadamard.py`):** Seeded blockwise (`B=512`) Hadamard rotation preconditions weight outliers with zero learned overhead.
2. **Codebooks & Bit-Packing (`squish/codebooks.py`, `squish/quantizers.py`):** `q2_lm` (2-bit Lloyd-Max), `q25_pair` (2.5 bpw paired grid), `q3_lm` (3-bit Lloyd-Max), and `st34` (sparse ternary 3-of-4 structured packing at 1.625 BPW).
3. **Heterosynaptic LP Sensitivity Allocator (`squish/allocator.py`):** Per-layer linear program allocating expert bitwidths by routing frequency and rotated Hessian trace.
4. **Shape-Gated EoRA Compensation (`squish/eora.py`):** Rank-16 / rank-32 activation-aware residual factors.
5. **Decoupled `Engram-Pack 3B` (`squish/qwen4_loader.py`):** Compresses Qwen4's 20.48B Layer-1 PLE n-gram table from `40.96 GB` (`BF16`) to `7.451 GiB` (`3.125 BPW`) served lazily from disk without occupying GPU VRAM.

**Targeted improvements for `v0.2`:**
- Quantize `embed_tokens` + `lm_head` from BF16 (`~1.9 GiB`) to 4-6 bits and reinvest ~1.3 GiB into dense projections and top MoE experts.
- Add reasoning traces to calibration data to reduce reasoning KLD.
- Benchmark 2.5-bit paired `Engram-Pack` (`~5.9 GiB`) and fused Triton/CUDA dequantize-dot kernels (`v0.1` uses an eager PyTorch reference loader at `~0.25 tok/s` on T4).

---

## Reproducing Locally

```bash
pytest -v tests/
```

```python
import torch
from squish.qwen4_loader import load_squish_qwen4

model = load_squish_qwen4(
    checkpoint_dir="checkpoints/sweetspot",
    engram_dir="checkpoints/engram_pack_3b",
    device="cuda",
    dtype=torch.bfloat16,
)
```
