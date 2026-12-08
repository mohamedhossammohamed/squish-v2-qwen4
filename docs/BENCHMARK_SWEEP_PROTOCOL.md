# S.Q.U.I.S.H. v2 Benchmark Sweep & Unbiased Evaluation Protocol

**Objective:** Produce an unimpeachable, scientifically neutral Pareto curve comparing **S.Q.U.I.S.H. v2** against SOTA quantized baselines on `Qwen/Qwen4-35B-A3B` using a unified **Local Mac + Google Colab (`colab-mcp`)** backend (zero third-party backend setup), while keeping total Colab Pro compute within **~16–28 CU**.

---

## 1. Anti-Bias & Scientific Rigor Invariants

To guarantee the evaluation never favors S.Q.U.I.S.H. v2 over competitors (or vice versa):

1. **Zero Calibration/Eval Contamination:**
   - Calibration uses exclusively a disjoint slice of FineWeb-Edu, OpenMath/reasoning, Stack-code, and synthetic long-context sequences.
   - Evaluation runs exclusively on held-out benchmarks (`WikiText-2` test, `C4` validation, `AIME 2025/2026`, `GPQA-Diamond`, `LiveCodeBench`, `Terminal-Bench`/`BFCL`, `IFEval`/`IFBench`, `Arena-Hard-Auto`, `MMLU-Pro`, `SimpleQA`, `RULER`/`LongBench v2`). Hash-check document overlap before running.
2. **Identical Prompts, Chat Templates, Seeds & Decoding:**
   - All models (FP8/BF16 Anchor, Unsloth `UD-GGUF`, and `SQUISH-v2`) run through the **exact same OpenAI-compatible / `lm-eval-harness` evaluation driver** with greedy decoding (`temperature = 0.0`), identical system prompts, identical few-shot counts, and identical `max_new_tokens` budgets (critical for reasoning models so truncation never penalizes one backend).
3. **Honest Byte-Accurate Accounting:**
   - Report **Exact Effective BPW** computed directly from serialized disk bytes:
     $$\text{Effective BPW} = \frac{\text{Total Quantized Backbone Bytes} \times 8}{\text{Total Backbone Parameters}}$$
     This explicitly includes all scales, metadata headers, protected FP8/BF16 layers (routers, QSA, norms, LM head), and EoRA low-rank adapters—zero excluded overhead.
   - Always report **three separate footprint columns**: (a) Backbone GB, (b) PLE Engram GB, and (c) Total Disk/Memory GB.
4. **No Cherry-Picked Axes:**
   - Report all seven axes (Multi-Domain KLD/PPL, Hard Math & Science, Contamination-Free Coding & Agentic, Instruction & Blind Vibe, Broad Knowledge & PLE Factual Integrity, Long-Context DeltaNet Stability, Systems Telemetry) for every Gate-2 finalist, including any axis where S.Q.U.I.S.H. v2 regresses.

---

## 2. Sweep & Baseline Comparison Matrix

### A. Reference Anchor & SOTA Competitors

| Model Variant | Format / Source | Approx. Backbone Size | Approx. Effective BPW | Role in Comparison |
| :--- | :--- | :--- | :--- | :--- |
| **`Qwen4-35B-A3B-FP8`** | Official HF FP8 (or BF16 on A100) | ~35 GB backbone (+PLE) | 8.00 BPW (16.00 BF16) | **Gold-standard lossless anchor** (for KL-divergence & delta scoring) |
| **`Unsloth UD-IQ2_XXS`** | GGUF (`llama.cpp` Dynamic v3.1) | ~11–12 GB | ~2.0–2.2 BPW | **Primary Ultra-Low-Bit SOTA Competitor** |
| **`Unsloth UD-IQ3_XXS`** | GGUF (`llama.cpp` Dynamic v3.1) | ~15–17 GB | ~3.0–3.2 BPW | **Primary Mid-Low-Bit SOTA Competitor** |
| **`Unsloth UD-IQ4_XS`** | GGUF (`llama.cpp` Dynamic v3.1) | ~20–22 GB | ~4.25 BPW | **Near-Lossless SOTA Ceiling** |

### B. S.Q.U.I.S.H. v2 Operating Points

| Operating Point | Target Effective BPW | Target Backbone Size | Allocation Recipe Summary | Target Competitor to Beat |
| :--- | :--- | :--- | :--- | :--- |
| **`SQUISH-v2-Ultra`** | **2.00 – 2.25 BPW** | **~8.8 – 9.9 GB** | LP mix of `Q2-LM` + `ST-3:4` (or `Q2.5-Pair` hot experts) + selective `EoRA` + protected QSA/routers | Strictly beat `UD-IQ2_XXS` at equal/smaller GB |
| **`SQUISH-v2-SweetSpot`** | **2.50 – 2.75 BPW** | **~11.0 – 12.1 GB** | `Q2.5-Pair` 2D Micro-LUT backbone + `Q3-LM` hot experts/DeltaNet + `EoRA` + QSA `3.25–4b` | Match/beat `UD-IQ3_XXS` at `UD-IQ2` size |
| **`SQUISH-v2-High`** | **3.25 – 3.50 BPW** | **~14.2 – 15.3 GB** | `Q3-LM` backbone + `Q4` QSA/shared experts + adaptive `EoRA` | Match `UD-IQ4_XS` / FP8 parity at ~3.3–3.5 BPW |
| **`+ Engram-Pack (3b / 4b)`** | `3.0–4.0 BPW` on PLE | **~8.0 / 10.5 GB** *(vs. 41 GB BF16)* | Normal-Quantile 3b/4b + FP8 vector scale on 20.5B PLE table | Ablated ON vs. OFF against offloaded PLE |

*(Note: Stage 1 micro-ablations may refine exact BPW boundaries by $\pm 0.15$ BPW based on measured rate-distortion curves.)*

---

## 3. Cost-Efficient 3-Stage Evaluation Funnel

Running full multi-hour benchmarks on unvetted quant variants wastes paid Colab CUs. We enforce a strict **3-Gate Funnel**:

### Gate 1 — Fast Diagnostic & Pruning (~5–8 min per model on Colab L4)
Executed on all `SQUISH-v2` candidates and baselines to immediately prune dominated configurations:
1. **Multi-Domain Token-Level KL-Divergence ($D_{\text{KL}}(P_{\text{FP8}} \,\|\, P_{\text{quant}})$):** Computed over 128 diverse continuations spanning **reasoning traces, competitive code, and 8K–16K long-context windows** using saved top-64 logprobs from the FP8 anchor. *(2026 Unsloth findings show short WikiText-only PPL/KLD hides severe reasoning rot; multi-domain KLD + long-context catches drift early.)*
2. **Perplexity (Historical Reference):** `WikiText-2` (test split, sliding window 2048) & `C4` (validation subset, 256K tokens).
3. **40-Item Multi-Axis Fast Canary:** Stratified fixed seed across 5 domains:
   - `8` × **`AIME 2025/2026`** (hard math canary)
   - `8` × **`LiveCodeBench`** (contamination-free coding canary)
   - `8` × **`GPQA-Diamond`** (graduate science canary)
   - `8` × **`SimpleQA`** (PLE Engram factual canary)
   - `8` × **`16K RULER`** (Gated DeltaNet recurrent state canary)
- **Pruning Rule:** Any `SQUISH-v2` variant whose multi-domain KL-divergence or 40-item canary sits strictly below the baseline curve at its byte budget is dropped before Gate 2.

### Gate 2 — Full Late-2026 Multi-Axis Squad (Pareto Winners + Baselines Only)
Executed only on validated `SQUISH-v2` Pareto candidates alongside the FP8 anchor and Unsloth GGUF baselines:

| Axis | Benchmark | Split / Sample Protocol | Primary Failure Mode Detected |
| :--- | :--- | :--- | :--- |
| **Hard Math & Science (Non-Saturated)** | **`AIME 2025 + AIME 2026`** (all 60 problems) + **`GPQA-Diamond`** (all 198 questions) | 0-shot reasoning (`temperature=0.0`); directly comparable to `Qwen4-35B-A3B` **86.9%** GPQA anchor | Outlier channel distortion & multi-step reasoning collapse |
| **Contamination-Free Coding & Agentic** | **`LiveCodeBench`** (latest 2025–2026 slice, ~120 problems) + **Agentic CLI/Tool Canary** (30-task `Terminal-Bench` / `BFCL` JSON tool-call subset) | pass@1 greedy (`temperature=0.0`); directly comparable to ~**76.3%** LCB anchor | Logic rot, broken tool-call schemas, & long-dependency bug introduction |
| **Instruction Following & Blind "Vibe"** | **`IFEval` / `IFBench`** (deterministic constraints, 0 judge cost) + **30-Prompt Blind "Vibe & Nuance" Battery** (`Arena-Hard-Auto` tough prompts, multi-turn traps, tone, single-file code/UI) | Blind side-by-side scoring (automated constraint check + human/blind rubric) | Lobotomization, repetition loops, & verbosity drift missed by MCQs |
| **Rigorous Knowledge & PLE Engram** | **`MMLU-Pro`** (stratified 500q sweep / 1,400q release candidate) + **`SimpleQA`** (250q slice, `Engram-Pack` 3b/4b ON vs. OFF) | 5-shot / 0-shot exact match | MoE expert routing degradation & PLE n-gram table factual loss |
| **Hybrid Attention & Long Context** | **`RULER` / `LongBench v2`** at **16K** and **32K** tokens (multi-needle + variable tracking, 40 probes) | Fixed context depth grid | **Gated DeltaNet recurrent state smudging** & QSA sparse indexer errors |
| **Systems Telemetry** | **Size, VRAM & Speed** | Exact disk GB (Backbone / PLE / Total), effective BPW, peak VRAM (16K ctx), prefill tok/s (`L=2048`), decode tok/s (`B=1`) | Hidden metadata bloat or dequantization bottlenecks |

### Gate 3 — Publish Go/No-Go Criteria
A `SQUISH-v2` model qualifies for public Hugging Face release **only if**:
1. **Strict Pareto Dominance:** At equal or smaller measured backbone GB than a SOTA baseline (`UD-IQ2_XXS`, `UD-IQ3_XXS`, `UD-IQ4_XS`), it achieves **lower multi-domain KL-divergence AND higher macro-average across `AIME 2025/2026` + `GPQA-Diamond` + `LiveCodeBench` + `MMLU-Pro` + `16K/32K RULER`**, **AND**
2. **Zero Catastrophic Axis Collapse (Including Vibe & Agentic):** No single benchmark axis—including `IFEval`, the 30-prompt Vibe/Nuance battery, and the Agentic Tool/CLI canary—drops by >3 percentage points relative to the size-matched SOTA baseline, **AND**
3. **Bit-Exact Reproducibility:** Fresh download from the staged artifact reproduces the exact reported byte size and Gate 1 canary numbers.

---

## 4. Compute Unit (CU) Cost-Control Schedule (Colab-Only)

| Eval Phase | Hardware | Est. Runtime | Est. CU Cost | Cost Optimization Applied |
| :--- | :--- | :--- | :--- | :--- |
| **FP8 Anchor Logits & Gate 2** | Colab A100 40GB/80GB (or L4 w/ offload) | ~1.0–1.5 hrs | ~5.0 – 8.0 CU | Compute & save top-64 multi-domain anchor logprobs **once** to Drive; reuse for all KL checks |
| **Gate 1 Sweep (6 models)** | Colab L4 (24 GB) | ~45 min | ~1.5 – 2.2 CU | Batch models sequentially in one warm session with `uv` cache |
| **Gate 2 Full Suite (3 SOTA + 2–3 SQUISH)** | Colab L4 (24 GB) | ~2.5–3.5 hrs | ~4.5 – 7.5 CU | Run `lm-eval` / `LiveCodeBench` with batched inference (`batch_size=auto`) and KV-cache reuse |
| **Engram-Pack Ablation (`SimpleQA`)** | Colab L4 / Colab CPU | ~20 min | ~0.5 – 1.0 CU | Run solely on top `SweetSpot` winner |
| **Vibe Battery & Plot Synthesis** | Local Mac / Colab L4 | ~15 min | ~0.0 – 0.5 CU | Generate responses in warm L4 session; blind-grade & plot locally (`0 CU`) |
| **Total Benchmark Sweep** | **100% Local + Colab** | ~4.5 – 6.5 hrs | **~11.5 – 19.2 CU** | Leaves substantial reserve inside 60 CU/mo envelope |

---

## 5. Standardized Reporting Artifacts

Upon completing Gate 2, generate automatically into `/docs/results/` (and the HF Model Card):
1. `pareto_curve.png` — Effective BPW & Total GB vs. Macro-Average Score & Multi-Domain KL-Divergence (FP8 Anchor, Unsloth `UD-IQ2`/`IQ3`/`IQ4`, `SQUISH-v2` family).
2. `benchmark_table.md` — Complete unedited scores across all 7 axes + blind vibe transcripts + systems telemetry (no omitted failures).
3. `layer_sensitivity_audit.json` — Anonymized expert bit-allocation histogram across the 40 layers (Gated DeltaNet vs. QSA vs. Routed Experts).
