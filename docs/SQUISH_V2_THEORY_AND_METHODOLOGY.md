# S.Q.U.I.S.H. v2: Formal Theory, Mathematical Specification & Prototype Architecture

**Target Model:** `Qwen/Qwen4-35B-A3B`  
**Scope:** Reconciling the bio-inspired principles of S.Q.U.I.S.H. v1 (`CDQ-LRR`) with 2025–2026 SOTA MoE/Hybrid-Attention quantization theory into an implementation-ready, mathematically sound sub-3-bit / 3-bit quantization framework.

---

## 1. Forensic Audit of S.Q.U.I.S.H. v1 (`CDQ-LRR`)

Inspecting [Bio-Inspired LLM Compression (1).md](file:///Users/mohammedhossam/Documents/potato%20lab/Bio-Inspired%20Compression%20Project%20%28S.Q.U.I.S.H.%29/Bio-Inspired%20LLM%20Compression%20%281%29.md) alongside December 2026 baselines exposes four concrete bottlenecks that S.Q.U.I.S.H. v2 resolves before writing code:

1. **Bit-Accounting Contradiction (6.03 BPW vs. 3.94 BPW):**
   - `CDQ-LRR` specifies a 32-element tile with fixed 5-bit indices (`5.000 BPW`), 1 FP8 scale (`0.250 BPW`), a 3-bit saliency header (`0.094 BPW`), and 1.56% BF16 outliers + 6-bit local indices (`0.344 BPW` mean, or higher worst-case). That fixed layout sums to **~5.69–6.03 BPW** gross—even ideal radix packing of 26 states ($\log_2 26 = 4.70$) yields **>5.29 BPW**. Reaching 3.94 BPW requires variable-length entropy coding, which directly contradicts fixed-latency, zero-divergence SIMT bit-shift unpacking.
2. **Uncompetitive Bit-Regime for 2026 MoE SOTA:**
   - On `Qwen4-35B-A3B`, Unsloth's `UD-IQ4_XS` (~4 BPW) already achieves near-unquantized reasoning quality, while `UD-IQ2_XXS` compresses the backbone to ~11–12 GB. A ~3.94 BPW method does not shift the Pareto frontier. S.Q.U.I.S.H. v2 targets **2.00–2.75 BPW** (ultra-compressed) and **3.25–3.50 BPW** (near-lossless) with **zero hidden bit-accounting tricks**.
3. **1D Scalar Quantization Ceiling:**
   - Any 1D scalar codebook—even a non-uniform 26-state CaMKII lattice—is bounded by the 1D Gaussian rate-distortion limit (roughly 1–1.5 dB SQNR worse than 2D/vector/trellis quantizers at the same bit-rate).
4. **Expensive Sparse Outlier Indexing:**
   - Storing 1.56% BF16 outliers with explicit coordinate indices costs ~22–24 bits per outlier (`~0.35+ BPW` for just 1.56% of weights) and introduces irregular warp-level gather/patch divergence. **Incoherence rotations + training-free eigenspace low-rank compensation** absorb outliers smoothly with dense, hardware-friendly Tensor Core operations.

---

## 2. Synthesis of 2025–2026 SOTA Principles

S.Q.U.I.S.H. v2 integrates seven verified mechanisms from contemporary literature with our bio-inspired synaptic architecture:

| SOTA Mechanism | Key Mechanism | Biological Parallel in S.Q.U.I.S.H. v2 |
| :--- | :--- | :--- |
| **SpinQuant / QuaRot / QTIP** | Orthogonal/Hadamard rotations ($W' = WH$) transform heavy-tailed weight matrices into near-i.i.d. Gaussians, suppressing outlier spikes before quantization. | **Dendritic Decorrelation:** Distributed signal whitening across a dendritic branch prior to synaptic discretization. |
| **QTIP / Lloyd-Max / 2D Codebooks** | High-dimensional / paired vector codebooks + lookup-free or tiny register-pinned tables beat 1D uniform grids near the rate-distortion bound. | **CaMKII Multi-State Quantal Lattice:** Non-uniform Gaussian-matched discrete efficacy states concentrated near zero. |
| **GEMQ / MoPEQ / MxMoE / MODE** | Global Linear Programming (LP) bit allocation across MoE experts using Hessian-trace sensitivity ($\text{Tr}(H_{l,e})$) rather than raw routing frequency alone. | **Heterosynaptic Plasticity & Synaptic Tagging:** High-curvature, high-impact pathways capture greater structural precision; cold/redundant pathways compress aggressively. |
| **EoRA / SVDQuant / MiLo** | Training-free projection of quantization error $E = W - \hat{W}$ into the input activation eigenspace via truncated SVD ($EL \approx U_r \Sigma_r V_r^T$), recovering 2-bit/3-bit reasoning loss in minutes. | **Parallel Neuromodulatory Residual Gain:** Compact dense low-rank pathway stabilizing global network dynamics without altering discrete base synapses. |
| **Gated DeltaNet Resilience (Minima / LeapQuant)** | Erase-then-write delta rule ($S_t = \text{Decay}(S_{t-1}) - \dots + \text{Write}$) bounds recurrent error to a flat plateau, while sigmoid/softplus gates dampen GEMM noise; fine-grained block scaling (16–32) handles residual outliers. | **Active Dendritic Gain Normalization:** Local astrocytic divisive normalization (`G = 32`) prevents recurrent saturation. |
| **Low-Bit N-Gram Embeddings (Chung & Du, Oct 2026)** | Codebook (Normal-Quantile / Lloyd-Max) + per-vector scale compresses massive n-gram/PLE embedding tables by 50–75% while preserving >99% validation-loss benefit. | **Neocortical Engram Compaction:** Compact long-term associative lookup storage. |

---

## 3. S.Q.U.I.S.H. v2 Architecture (The 4 Pillars)

### Pillar A: Zero-Padding Power-of-2 Dendritic Decorrelation (FWHT)

In `Qwen/Qwen4-35B-A3B`, `hidden_size = 2048 = 2^{11}` and `moe_intermediate_size = 512 = 2^9`. Every linear projection's input dimension is an exact multiple of `512` (or `2048`), eliminating zero-padding overhead.

For any weight matrix $W \in \mathbb{R}^{m \times n}$ with input dimension $n$ partitioned into blocks of size $d \in \{512, 2048\}$:
1. Apply deterministic Rademacher sign flips $s \in \{-1, +1\}^d$ (seeded per layer) and normalized Sylvester Walsh-Hadamard transform $H_d$ ($H_d^T H_d = I_d$):
   $$W' = W \, \text{diag}(s_{\text{in}}) H_d \quad \text{(optionally two-sided: } H_{d_{\text{out}}} \text{diag}(s_{\text{out}}) W \text{diag}(s_{\text{in}}) H_{d_{\text{in}}} \text{)}$$
2. **Activation Equivalence:** During inference, the same rotation is absorbed online into the activation vector $x' = H_d^T \text{diag}(s_{\text{in}}) x$ in $O(n \log d)$ register/shared-memory butterfly operations, or fused into the preceding RMSNorm/projection where linear.
3. **Effect:** Collapses extreme weight and activation outliers into isotropic $\mathcal{N}(0, \sigma^2)$ tiles, removing the need for sparse BF16 outlier routing (`LSRS` in v1).

---

### Pillar B: Hardware-Aligned Gaussian Quantal Micro-LUTs (Exact BPW)

After FWHT decorrelation, 32-weight dendritic micro-tiles $w'_g \in \mathbb{R}^{32}$ are normalized by an astrocytic divisive scale:
$$\sigma_g = \text{RMS}(w'_g) \quad \text{or} \quad \max_i |w'_{g,i}| \quad (\text{stored in FP8 E4M3} = 0.25\text{ BPW})$$
*(Alternatively, $G=64$ with FP16 scale gives the same `0.25 BPW` overhead with higher scale precision; Stage 1 micro-ablation will select between `(G=32, FP8)` and `(G=64, FP16)`.)*

To keep decompression branch-free and register-pinned (`0` shared-memory bank conflicts), S.Q.U.I.S.H. v2 defines **three exact, byte-aligned Micro-LUT quantizers** evaluated in Stage 1:

| Quantizer Mode | Lattice Geometry | LUT Size (BF16) | Index Bits / Weight | Scale Overhead | Exact Net BPW (pre-EoRA) | Target Role |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Q2-LM` (2-bit 1D)** | 4-state Gaussian Lloyd-Max ($\pm 0.453, \pm 1.510$ scaled) | 8 B (register-trivial) | 2.000 b | 0.250 b (`G=64` FP16 or `G=32` FP8) | **2.250 BPW** | Ultra-compact cold/medium experts |
| **`Q2.5-Pair` (2D Paired 5-bit)** | **32-state 2D Gaussian/CaMKII lattice** ($2$ weights $\rightarrow 1$ 5-bit index, $\log_2 32 / 2 = 2.5$ b/w) | **128 B** (32×2×2B, fits in 32-bit thread registers) | 2.500 b | 0.250 b | **2.750 BPW** | Sweet-spot MoE experts & DeltaNet |
| **`Q3-LM` (3-bit 1D)** | 8-state Gaussian Lloyd-Max | 16 B (4 registers) | 3.000 b | 0.250 b | **3.250 BPW** | Hot experts, QSA, shared experts |
| **`ST-3:4` (Sherry Sparse-Ternary, Candidate)** | 3:4 sparse ternary (4 weights in 5 bits = `1.25 b/w`) | 0 B (pure bitmask + sign) | 1.250 b | 0.125 b (`G=128` FP16) | **1.375 BPW** | Optional ultra-cold expert tier in `Ultra` |

**Why `Q2.5-Pair` (2D Paired 32-State Micro-LUT) is our Bio-Hardware Breakthrough:**
- A 2D paired codebook captures inter-weight circular symmetry (shaping gain) over $\mathcal{N}(0, I_2)$, outperforming 1D scalar quantization at the same bit-rate while keeping the entire codebook at **128 bytes** (32 FP16 pairs)—small enough to stay pinned in warp registers with deterministic 5-bit stride unpacking (zero Huffman divergence, zero bank conflicts).
- By pairing `Q2-LM` (`2.25 BPW`), `Q2.5-Pair` (`2.75 BPW`), `Q3-LM` (`3.25 BPW`), and optionally `ST-3:4` (`1.375 BPW`) across the 10,240 experts, the global allocator hits **exact target averages anywhere between `2.0` and `3.5 BPW`**.

---

### Pillar C: Heterosynaptic Global MoE Bit Allocation (LP Formulation)

`Qwen4-35B-A3B` contains `40 × 256 = 10,240` routed experts (~92% of the 35B backbone). Allocating identical bit-widths across all experts wastes capacity on rarely triggered or flat-curvature experts while starving high-impact routing paths.

1. **Calibration Telemetry (Single Streaming Pass):**
   Over $N_{\text{cal}} \in [256, 512]$ multi-domain sequences, record for every linear tensor $(l, m)$ and every routed expert $(l, e)$:
   - Activation covariance diagonal / Cholesky factor $H_{l,e} = \mathbb{E}[x'_{l,e} {x'_{l,e}}^T] + \lambda I$ (where $x'$ are FWHT-rotated inputs routed to expert $e$).
   - Empirical routing probability $\pi_{l,e}$ (fraction of tokens routed to expert $e$).
   - Measured activation-weighted quantization distortion for each candidate bit-width $b \in \mathcal{B}$:
     $$D_{l,e}(b) = \text{Tr}\!\left( (W'_{l,e} - \hat{W}'_{l,e}(b)) \, H_{l,e} \, (W'_{l,e} - \hat{W}'_{l,e}(b))^T \right)$$
   *(Note: $H_{l,e}$ already incorporates token frequency if unnormalized $\sum x x^T$, naturally weighting by traffic while preserving second-order curvature sensitivity for rare-but-sharp experts via Tikhonov damping $\lambda I$.)*

2. **Global Integer Linear Program (ILP):**
   Choose binary indicator $z_{l,e,b} \in \{0, 1\}$ for each unit $(l, e)$ and candidate bit-width $b \in \mathcal{B}$ to minimize total output distortion subject to a global parameter-byte budget $B_{\text{target}}$:
   $$\min_{z} \sum_{l,e,b} z_{l,e,b} \, D_{l,e}(b) \quad \text{s.t.} \quad \sum_b z_{l,e,b} = 1 \; \forall (l,e), \quad \sum_{l,e,b} z_{l,e,b} \cdot \text{Params}(l,e) \cdot b \le B_{\text{target}}$$
   Solved in `< 1 second` on CPU via `scipy.optimize.milp` (or greedy Lagrangian marginal-gain-per-bit $\Delta D / \Delta \text{bits}$).

3. **Architectural Tier Locks (`Qwen4-35B-A3B`):**
   - **Immutable / High-Precision Lock:** Router gates (`mlp.gate`), RMSNorm weights, `token_embd`, `lm_head`, and vision projector kept in FP8/BF16 (negligible total byte cost, prevents cascading routing collapse).
   - **QSA Full-Attention Layers (10 layers, 25% of blocks):** Floor locked at `>= 3.25–4.0 BPW` (`Q3-LM` / `Q4` + EoRA) to protect global sparse attention recall.
   - **Gated DeltaNet Layers (30 layers, 75% of blocks):** Floor at `2.75–3.25 BPW` (`Q2.5-Pair` / `Q3-LM`), exploiting DeltaNet's proven error-plateau resilience while protecting `ssm_out` and gate projections.
   - **Shared Experts:** Floor at `>= 3.25 BPW` (always active on 100% of tokens).

---

### Pillar D: Training-Free Eigenspace Low-Rank Compensation (EoRA / MiLo)

To break the accuracy collapse below 3 BPW without slow QAT/fine-tuning or sparse outlier gather divergence, S.Q.U.I.S.H. v2 compensates quantization residual $E = W' - \hat{W}' \in \mathbb{R}^{m \times n}$ analytically in the **activation eigenspace**:

1. Compute the Cholesky factor (or eigendecomposition) $H = L L^T$ of the rotated activation covariance $H = X'^T X' + \lambda I$.
2. Project the quantization error into the whitened activation space and compute a truncated rank-$r$ SVD:
   $$E L \approx U_r \Sigma_r V_r^T$$
3. Recover the low-rank factors in original rotated weight coordinates:
   $$B = U_r \Sigma_r^{1/2} \in \mathbb{R}^{m \times r}, \qquad A = \Sigma_r^{1/2} V_r^T L^{-1} \in \mathbb{R}^{r \times n}$$
4. Quantize $(B, A)$ cleanly to FP8/INT8 (with per-rank scale). During inference, the linear layer computes:
   $$y = \hat{W}' x' + B (A x')$$
   minimizing $\|(W' - (\hat{W}' + BA)) X'\|_F^2$ in closed form with **zero gradient steps**.

**Exact Rank-`r` BPW Cost:**
For a `512 × 2048` expert projection (`1,048,576` weights), storing FP8 $(B, A)$ of rank $r$ costs $r(512 + 2048) \times 8 = 20,480 r$ bits, which is **`0.0195 * r` BPW** (`+0.156 BPW` for `r=8`, `+0.313 BPW` for `r=16`).  
*Strategy:* Apply EoRA selectively (adaptive rank `r ∈ {0, 8, 16, 32}`) inside the same Global LP allocator—granting rank-16/32 compensation only to attention/DeltaNet/top-error experts where marginal $\Delta D / \Delta \text{bits}$ beats adding base weight bits!

---

## 4. Research Team Decision: Handling the 20.5B PLE ("Engram") N-Gram Table

`Qwen4-35B-A3B` stores a massive **~20.5B parameter Per-Layer N-gram Embedding (PLE / "Engram")** table (~41 GB in BF16). Leaving it uncompressed in BF16 obscures real-world deployment efficiency, while lumping it into backbone BPW skews comparisons against GGUFs that offload it.

**Finalized Architectural Decision:**
1. **Decoupled Dual-File Architecture:** Ship the compressed **35B Backbone** (`SQUISH-v2-{Ultra,SweetSpot,High}`) separately from **`Engram-Pack`**, our quantized PLE table artifact.
2. **Engram Compression Method (Grounded in Chung & Du, Oct 2026):**
   - Each 2048-d n-gram row exhibits near-Gaussian coordinates with low per-row variance drift.
   - Compress `per_layer_token_embd` using **3-bit (`Q3-NQ`, 8-state Normal-Quantile codebook)** or **4-bit (`Q4-NQ`, 16-state)** plus an FP16/FP8 per-vector scale (block/vector size 128 or 256).
   - **Footprint Reduction:** Shrinks the PLE table from **~41 GB (BF16)** down to **~8.0 GB (3-bit)** or **~10.5 GB (4-bit)**—a **74%–80% reduction** while preserving >99% of factual retrieval benefit—enabling the *entire* 57B-class system (Backbone + Engram + MTP) to fit inside **~18–22 GB total**.
3. **Evaluation Policy:** Always benchmark **Backbone-only (with FP8/offloaded PLE)** for strictly fair comparison vs. Unsloth GGUFs, AND benchmark **Backbone + `Engram-Pack`** to verify factual retention under full-system compression.

---

## 5. Prototype Format & Community Handoff Specification

To maximize **speed of publication and immediate usability** without waiting on a custom C++/`llama.cpp` fork:

1. **Hugging Face `safetensors` Packaging:**
   - Standard HF config + `quantization_config.json` recording exact per-module bit-width, codebook ID, group size, FWHT seed/block size, and EoRA rank.
   - Packed tensors stored as `uint8`/`uint32` words (`qweight`), `float8_e4m3fn`/`float16` (`scales`), and optional `eora_A` / `eora_B` (`float8_e4m3fn` + scales).
2. **Minimal Drop-In Loader (`trust_remote_code` / Python Package):**
   - **PyTorch Reference Dequantizer (<150 LOC):** Vectorized bitwise unpack + `torch.gather` on the tiny 8–128B Micro-LUT + fast PyTorch FWHT butterfly for instant verification on any GPU/CPU/MPS.
   - **Lightweight Triton Fused Kernel (<200 LOC):** Fused dequant + scale multiply directly in SRAM registers feeding `tl.dot` (plus batched MoE expert dispatch), ensuring clean single-GPU inference speed on Colab L4/A100 and consumer RTX cards.
3. **Open Porting Path:** Publish exact bit-layout diagrams and a 20-line C/CUDA unpack reference in the repo `README.md` so `llama.cpp`, `vLLM`, and `MLX` maintainers can ingest the weights directly.
