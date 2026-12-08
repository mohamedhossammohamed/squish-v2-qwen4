# S.Q.U.I.S.H. v2: Asymmetric Compression Study on `Qwen/Qwen4-35B-A3B` (`v0.2 Beta 2`)

**Hugging Face Weights:** https://huggingface.co/aws3712/Qwen4-35B-A3B-SQUISH-v2  
**Interactive Report:** https://mohamedhossammohamed.github.io/squish-v2-qwen4/ ([Benchmarks & CIs](https://mohamedhossammohamed.github.io/squish-v2-qwen4/benchmarks.html) | [Methodology](https://mohamedhossammohamed.github.io/squish-v2-qwen4/methodology.html))

S.Q.U.I.S.H. v2 (*Sensitivity-calibrated Quantized Unitary Incoherence + Shared-subspace Hybrid*) is a mixed-precision, FWHT-preconditioned quantization and decoupled embedding pipeline evaluated on `Qwen/Qwen4-35B-A3B` (35.04B transformer backbone + 20.48B Layer-1 Per-Layer Embedding n-gram table).

In `v0.2 (Beta 2)`, `SQUISH-v2 SweetSpot + Engram-3B` (`19.693 GiB`, overall KLD `0.0938`) outperforms `Unsloth UD-IQ1_S` (`19.811 GiB`, KLD `0.1148`) on both footprint (`-0.118 GiB`) and overall KLD (`dKLD = -0.02102 [-0.02610, -0.01535]`, `-18.3%`, top-1 flip `5.35%` vs `6.23%`). Pairing `SweetSpot` with the new 2.625 BPW `Engram-2.5B` table reaches `18.501 GiB` (`0.0956 KLD`), and `Ultra + Engram-2.5B` reaches `16.361 GiB` (`0.1288 KLD`).

---

## Primary KLD Curve (`13,931` Frozen Anchor Tokens)

![S.Q.U.I.S.H. v2 (v0.2) vs v0.1 & Unsloth GGUF KLD Pareto Curve](docs/results/v02_pareto_curve.png)

| Variant / Baseline | Size (GiB) | Overall KLD `[95% CI]` | Top-1 Flip % | Reasoning | Code | Prose (WT-2) | Long-8K |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `SQUISH-v2 SweetSpot` (v0.1, No Engram) | `12.961` | `0.8669` `[0.8313, 0.9029]` | `19.01%` | `2.0466` | `0.9532` | `2.9189` | `0.0311` |
| `SQUISH-v2 Ultra (v0.2) + Engram-2.5B` | `16.361` | `0.1288` `[0.1210, 0.1378]` | `6.47%` | `0.1344` | `0.0546` | `0.5089` | `0.0079` |
| `SQUISH-v2 Ultra (v0.2) + Engram-3B` | `17.553` | `0.1307` `[0.1226, 0.1398]` | `6.47%` | `0.1402` | `0.0567` | `0.5150` | `0.0079` |
| `SQUISH-v2 SweetSpot (v0.2) + Engram-2.5B` | `18.501` | `0.0956` `[0.0889, 0.1032]` | `5.37%` | `0.0863` | `0.0207` | `0.3957` | `0.0054` |
| `SQUISH-v2 Ultra (v0.1) + Engram-3B` | `18.537` | `0.1587` `[0.1490, 0.1690]` | `7.05%` | `0.2372` | `0.0302` | `0.6491` | `0.0096` |
| `SQUISH-v2 SweetSpot (v0.2) + Engram-3B` | `19.693` | `0.0938` `[0.0872, 0.1011]` | `5.35%` | `0.0856` | `0.0202` | `0.3881` | `0.0053` |
| `Unsloth UD-IQ1_S` | `19.811` | `0.1148` `[0.1078, 0.1224]` | `6.23%` | `0.1074` | `0.0202` | `0.4814` | `0.0054` |
| `SQUISH-v2 SweetSpot (v0.1) + Engram-3B` | `20.412` | `0.1308` `[0.1223, 0.1395]` | `6.46%` | `0.1750` | `0.0191` | `0.5343` | `0.0107` |
| `Unsloth UD-IQ2_XXS` | `21.790` | `0.0835` `[0.0780, 0.0889]` | `5.15%` | `0.0765` | `0.0121` | `0.3483` | `0.0053` |
| `Unsloth UD-IQ2_M` | `24.785` | `0.0489` `[0.0456, 0.0524]` | `3.74%` | `0.0337` | `0.0074` | `0.2038` | `0.0035` |
| `Unsloth UD-IQ3_XXS` | `26.762` | `0.0387` `[0.0362, 0.0414]` | `3.12%` | `0.0270` | `0.0061` | `0.1597` | `0.0032` |
| `Unsloth UD-IQ4_XS` | `29.836` | `0.0297` `[0.0275, 0.0321]` | `2.59%` | `0.0232` | `0.0036` | `0.1213` | `0.0033` |

- Note: on `v02_ultra`, `Engram-2.5B` (`0.1288`) vs `Engram-3B` (`0.1307`) is tied within CI noise (`dKLD = -0.00184 [-0.00373, +0.00012]`).
- **Clean held-out Python code (`6` HumanEval `test` + `6` MBPP `full/test`, `1,449` tokens):** `v02_sweetspot + Engram-3B` achieves `1.9578 PPL` (`humaneval_test` `1.2452`, `mbpp_test` `4.2129`), `v02_sweetspot + Engram-2.5B` achieves `1.9811 PPL`, and `v02_ultra + Engram-3B` / `2.5B` achieve `2.1224` / `2.1412 PPL`.

Full paired confidence intervals, `v0.1` freeze logs, and secondary decode numbers are documented in [`docs/results/v02_summary.md`](docs/results/v02_summary.md) and on the [Benchmarks & CIs page](https://mohamedhossammohamed.github.io/squish-v2-qwen4/benchmarks.html).

---

## What Changed in `v0.2 (Beta 2)`

1. **Aligned `fwht_seed` Across Calibration, Quantization, and EoRA (`squish/moe_quant.py`, `scripts/stage2_v02_quantize.py`):** Fixed the `v0.1` basis mismatch where activation covariances used `seed=0` while weights and EoRA used layer-specific seeds; locking `eora_damping=1e-2` cut held-out dense projection error by ~38% in 2-layer probes.
2. **Restored QSA Layer Protection & Eliminated `st34` in `SweetSpot`:** Matched `"indexed_attention"` alongside `"full_attention"` so all 10 QSA layers receive bit-budget protection, set `q2_lm` as the `SweetSpot` floor (`0` `st34` experts), upgraded DeltaNet dense projections to `q3_lm`, and wired column Hessian diagonals into `st34` for `Ultra`.
3. **Quantized Globals (`embed_tokens` + `lm_head`) & `Engram-2.5B`:** Compressed `embed_tokens` to 4-bit `engram_4b` (`4.125 BPW`) and `lm_head` to grouped `int8_g128` (`8.125 BPW`), reclaiming ~1.17 GiB to reinvest into backbone precision while dropping `v02_sweetspot + Engram-3B` below `19.811 GiB`. Added `q25_pair` (`2.625 BPW`, `6.259 GiB`) for `v02_engram_pack_25b`.
4. **Packed `32,768`-Token Multi-Domain Calibration:** Replaced EOS-padded 256-token sequences with `16x1024 + 4x4096` packed tokens spanning `Mixture-of-Thoughts` (math, science, code), `Evol-Instruct-Code`, `FineWeb-Edu`, and `WikiText-103`.

**Reference loader scope:** `squish/qwen4_loader.py` is an eager PyTorch reference loader (`~0.25 tok/s` on T4); fused Triton/CUDA dequantize-dot kernels are next for `v0.3`.

---

## Reproducing Locally

```bash
pytest -v tests/
```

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
