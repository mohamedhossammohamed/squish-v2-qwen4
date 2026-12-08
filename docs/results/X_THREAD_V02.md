# S.Q.U.I.S.H. v2 (v0.2 Beta 2) Launch Thread

## Post 1/6
S.Q.U.I.S.H. v2 (v0.2) for Qwen4-35B-A3B is out.

At 19.693 GiB, v02_sweetspot + Engram-3B reaches 0.0938 KLD on 13,931 frozen BF16 anchor tokens (5.35% top-1 flip), beating Unsloth UD-IQ1_S (19.811 GiB, 0.1148 KLD, 6.23% flip) by 18.3% KLD while staying smaller on disk.

## Post 2/6
Three bugs drove the v0.1 gap:
1) fwht_seed mismatch between calibration (seed=0) and EoRA/weights
2) Qwen4 names QSA "indexed_attention", missing our "full_attention" check
3) 2,371 st34 experts in SweetSpot

Fixing those + EoRA damping=1e-2 cut dense error ~38%.

## Post 3/6
We also quantized embed_tokens to 4-bit (engram_4b) and lm_head to grouped int8 (~1.17 GiB reclaimed), banned st34 in SweetSpot, moved DeltaNet to q3_lm, and packed 32,768 calibration tokens (16x1024 + 4x4096) across math, science, code, and prose.

## Post 4/6
We also packed Qwen4's 20.48B Layer-1 PLE table to 2.625 BPW (Engram-Pack 2.5B, 6.259 GiB via q25_pair).

SweetSpot + Engram-2.5B drops to 18.501 GiB at 0.0956 KLD (-16.7% vs UD-IQ1_S at 1.31 GiB smaller). On Ultra, 2.5B vs 3B is tied within CI noise (0.1288 vs 0.1307).

## Post 5/6
Summary across 13,931 tokens + clean held-out code PPL (HumanEval + MBPP test, 1.9578 PPL on SweetSpot+3B):

- Ultra + Engram-2.5B: 16.361 GiB | 0.1288 KLD
- SweetSpot + Engram-2.5B: 18.501 GiB | 0.0956 KLD
- SweetSpot + Engram-3B: 19.693 GiB | 0.0938 KLD

## Post 6/6
Eager PyTorch reference loader (~0.25 tok/s on T4); Triton/CUDA kernels next.

Report: https://mohamedhossammohamed.github.io/squish-v2-qwen4/
Repo: https://github.com/mohamedhossammohamed/squish-v2-qwen4
HF: https://huggingface.co/aws3712/Qwen4-35B-A3B-SQUISH-v2
