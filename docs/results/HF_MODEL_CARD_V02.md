---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
tags:
  - quantization
  - moe
  - qwen4
  - fwht
  - eora
  - engram
---

# Qwen4-35B-A3B-SQUISH-v2 (`v0.2 / Beta 2`)

Asymmetric mixed-precision compression of `Qwen/Qwen4-35B-A3B` (35.04B Gated DeltaNet + MoE backbone + 20.48B Layer-1 PLE n-gram table) using basis-aligned blockwise FWHT rotation, convex-hull heterosynaptic LP bit allocation, EoRA residual compensation, quantized embeddings/logits (`engram_4b` + `int8_g128`), and lazy CPU-mmap `Engram-Pack` PLE tables.

All `v0.1 (Beta 1)` checkpoint directories (`checkpoints/sweetspot`, `checkpoints/ultra`) remain preserved alongside the new `v0.2` directories (`checkpoints/v02_sweetspot`, `checkpoints/v02_ultra`, `checkpoints/v02_engram_pack_25b`).

## Benchmark Summary (`n = 13,931` Frozen BF16 Anchor Tokens)

| Configuration | Size (GiB) | Overall KLD `[95% CI]` | Top-1 Flip % | Reasoning | Code | Prose (WT-2) | Long-8K |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `v02_ultra + Engram-2.5B` | `16.361` | `0.1288` `[0.1210, 0.1378]` | `6.47%` | `0.1344` | `0.0546` | `0.5089` | `0.0079` |
| `v02_ultra + Engram-3B` | `17.553` | `0.1307` `[0.1226, 0.1398]` | `6.47%` | `0.1402` | `0.0567` | `0.5150` | `0.0079` |
| `v02_sweetspot + Engram-2.5B` | `18.501` | `0.0956` `[0.0889, 0.1032]` | `5.37%` | `0.0863` | `0.0207` | `0.3957` | `0.0054` |
| `v02_sweetspot + Engram-3B` | `19.693` | `0.0938` `[0.0872, 0.1011]` | `5.35%` | `0.0856` | `0.0202` | `0.3881` | `0.0053` |
| `Unsloth UD-IQ1_S` (baseline) | `19.811` | `0.1148` `[0.1078, 0.1224]` | `6.23%` | `0.1074` | `0.0202` | `0.4814` | `0.0054` |
| `Unsloth UD-IQ2_XXS` (baseline) | `21.790` | `0.0835` `[0.0780, 0.0889]` | `5.15%` | `0.0765` | `0.0121` | `0.3483` | `0.0053` |

- `v02_sweetspot + Engram-3B` (`19.693 GiB`) beats `Unsloth UD-IQ1_S` (`19.811 GiB`) by `dKLD = -0.02102 [-0.02610, -0.01535]` (`-18.3%`) and `dFlip = -0.88pp [-1.23, -0.53]`.
- `v02_sweetspot + Engram-2.5B` (`18.501 GiB`) beats `Unsloth UD-IQ1_S` by `dKLD = -0.01920 [-0.02421, -0.01370]` (`-16.7%`) at `1.310 GiB` smaller.
- On `v02_ultra`, `Engram-2.5B` (`0.1288`) vs `Engram-3B` (`0.1307`) is tied within CI noise (`dKLD = -0.00184 [-0.00373, +0.00012]`).
- On `12` unique held-out Python problems (`6` HumanEval `test` + `6` MBPP `full/test`, `1,449` tokens), `v02_sweetspot + Engram-3B` reaches `1.9578 PPL` (`1.2452` HumanEval, `4.2129` MBPP).

## Reference Loader Usage

`squish/qwen4_loader.py` is an eager PyTorch reference loader (`~0.25 tok/s` on T4); fused Triton/CUDA kernels are planned for `v0.3`.

```python
import torch
from squish.qwen4_loader import load_squish_qwen4

model = load_squish_qwen4(
    checkpoint_dir="checkpoints/v02_sweetspot",
    engram_dir="checkpoints/engram_pack_3b",  # or checkpoints/v02_engram_pack_25b
    device="cuda",
    dtype=torch.bfloat16,
)
```
