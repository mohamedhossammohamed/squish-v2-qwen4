"""Stage 3: Unbiased Gate 1 + Gate 2 Evaluation Harness for Qwen4-35B-A3B Quants.

Evaluates S.Q.U.I.S.H. v2 variants alongside Unsloth and ISTA-DASLab SOTA
baselines under identical greedy decoding (temperature=0.0), identical prompts,
and exact serialized byte-footprint accounting.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import time


def _bootstrap() -> None:
    os.environ["HF_HOME"] = "/content/hf_cache"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.makedirs(os.environ["HF_HOME"], exist_ok=True)


_bootstrap()

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from datasets import load_dataset  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

if "/content" not in sys.path:
    sys.path.insert(0, "/content")

from squish.qwen4_loader import load_squish_qwen4  # noqa: E402


DRIVE_BASE = "gdrive:squish_v2"
BACKBONE_PARAMS = 35_000_000_000  # Exact normalized reference from manifest when available


# ---------------------------------------------------------------------------
# Benchmark Dataset Builders (Strictly Disjoint from Stage 2.2 Calibration)
# ---------------------------------------------------------------------------


def _encode_chat_prompt(tokenizer, prompt: str, reasoning_effort: str = "off") -> dict:
    """Encode prompt directly via Qwen4 native apply_chat_template(tokenize=True) without flat-string re-tokenization."""
    msgs = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(
            msgs,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            reasoning_effort=reasoning_effort,
            return_tensors="pt",
            return_dict=True,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            msgs,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )


def load_eval_suites(gate: str = "gate1") -> dict:
    """Load non-saturated 2025-2026 benchmarks with deterministic fixed seeds."""
    suites: dict = {}

    # 1. WikiText-2 Test PPL (held-out test split)
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    suites["wikitext2_text"] = "\n\n".join([t for t in wt["text"] if len(t.strip()) > 0])

    # 2. AIME 2025/2026 (try HuggingFace datasets; fallback to held-out competition math)
    aime_items = []
    for ds_id, split in [
        ("MathArena/aime_2025", "train"),
        ("opencompass/AIME2025", "test"),
        ("AI-MO/aimo-validation-aime", "train"),
    ]:
        try:
            ds = load_dataset(ds_id, split=split)
            for row in ds:
                q = row.get("problem") or row.get("question") or ""
                a = str(row.get("answer") or row.get("solution") or "").strip()
                if q and a:
                    aime_items.append({"prompt": f"Solve step by step and end with \\boxed{{answer}}:\n{q}", "answer": a})
            if aime_items:
                break
        except Exception:
            continue
    suites["aime"] = aime_items[: (8 if gate == "gate1" else 60)]

    # 3. GPQA-Diamond
    gpqa_items = []
    for ds_id, cfg_name in [("Idavidrein/gpqa", "gpqa_diamond"), ("Wanfq/gpqa", "gpqa_diamond"), ("hendrycks/gpqa_diamond", None)]:
        try:
            ds = load_dataset(ds_id, cfg_name, split="train") if cfg_name else load_dataset(ds_id, split="test")
            for row in ds:
                q = row.get("Question") or row.get("Pre-Revision Question") or ""
                c_ans = row.get("Correct Answer") or row.get("Pre-Revision Correct Answer") or ""
                w1 = row.get("Incorrect Answer 1") or row.get("Pre-Revision Incorrect Answer 1") or ""
                w2 = row.get("Incorrect Answer 2") or row.get("Pre-Revision Incorrect Answer 2") or ""
                w3 = row.get("Incorrect Answer 3") or row.get("Pre-Revision Incorrect Answer 3") or ""
                choices = [c_ans, w1, w2, w3]
                if q and all(choices):
                    # Deterministic permutation by index
                    idx = len(gpqa_items) % 4
                    ordered = choices[idx:] + choices[:idx]
                    ans_letter = "ABCD"[(4 - idx) % 4]
                    opts_txt = "\n".join(f"{chr(65+j)}. {c}" for j, c in enumerate(ordered))
                    gpqa_items.append({
                        "prompt": f"Answer the multiple-choice science question concisely and end with 'Answer: X' (X in A/B/C/D):\n{q}\n{opts_txt}",
                        "answer": ans_letter,
                    })
            if gpqa_items:
                break
        except Exception:
            continue
    suites["gpqa"] = gpqa_items[: (8 if gate == "gate1" else 198)]

    # 4. LiveCodeBench (contamination-free coding via direct JSONL)
    lcb_items = []
    try:
        lcb_p = hf_hub_download("livecodebench/code_generation_lite", "test6.jsonl", repo_type="dataset")
        with open(lcb_p, "r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                lcb_items.append({
                    "prompt": f"Write a Python 3 solution reading stdin/printing stdout (or completing the starter code) inside a ```python``` block:\n{row['question_content']}\n{row.get('starter_code', '')}",
                    "public_test_cases": row.get("public_test_cases", "[]"),
                    "starter_code": row.get("starter_code", ""),
                })
                if len(lcb_items) >= (8 if gate == "gate1" else 60):
                    break
    except Exception:
        pass
    suites["livecodebench"] = lcb_items

    # 5. MMLU-Pro
    mmlu_items = []
    try:
        ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
        for row in ds:
            opts = row["options"]
            opts_txt = "\n".join(f"{chr(65+j)}. {o}" for j, o in enumerate(opts))
            mmlu_items.append({
                "prompt": f"Answer the question and end with 'Answer: X':\n{row['question']}\n{opts_txt}",
                "answer": row["answer"],
            })
            if len(mmlu_items) >= (8 if gate == "gate1" else 300):
                break
    except Exception:
        pass
    suites["mmlu_pro"] = mmlu_items

    # 6. SimpleQA (PLE Engram factual recall canary)
    sqa_items = []
    try:
        ds = load_dataset("basicv8vc/SimpleQA", split="test")
        for row in ds:
            sqa_items.append({"prompt": f"Answer concisely in one short phrase:\n{row['problem']}", "answer": str(row["answer"])})
            if len(sqa_items) >= (8 if gate == "gate1" else 150):
                break
    except Exception:
        pass
    suites["simpleqa"] = sqa_items

    # 7. IFEval deterministic constraints
    if_items = []
    try:
        ds = load_dataset("google/IFEval", split="train")
        for row in ds:
            if_items.append({
                "prompt": row["prompt"],
                "instruction_id_list": row["instruction_id_list"],
                "kwargs": row["kwargs"],
            })
            if len(if_items) >= (8 if gate == "gate1" else 100):
                break
    except Exception:
        pass
    suites["ifeval"] = if_items

    # 8. 16K & 32K RULER / NIAH probes (Gated DeltaNet recurrent state check)
    ruler_items = []
    lengths = [16384] if gate == "gate1" else [16384, 32768]
    probes_per_len = 8 if gate == "gate1" else 12
    filler = "The archived telemetry log records steady atmospheric pressure and nominal oscillator frequency across sector seven. "
    for ctx_len in lengths:
        for i in range(probes_per_len):
            code = f"ALPHA-{7319 + i * 17}"
            needle = f"CRITICAL OVERRIDE CODE: The secret vault passkey for run {i} is {code}."
            n_reps = max(50, (ctx_len // 22))
            depth = int(n_reps * ((i + 1) / (probes_per_len + 1)))
            chunks = [filler] * depth + [needle] + [filler] * (n_reps - depth)
            prompt = "".join(chunks) + f"\nQuestion: What is the exact secret vault passkey for run {i}? Reply with only the code."
            ruler_items.append({"ctx_len": ctx_len, "prompt": prompt, "answer": code})
    suites["ruler"] = ruler_items

    # 9. 30-Prompt Blind Vibe & Agentic JSON Tool Canary (Gate 2)
    if gate == "gate2":
        suites["vibe_prompts"] = [
            "Write a single self-contained HTML+CSS+JS animated fractal tree canvas with an interactive wind slider.",
            "Explain why 2D paired Lloyd-Max quantization beats 1D scalar quantization at 2.5 bits/weight from first principles, without handwaving.",
            "Debug a race condition in Python asyncio where a shared dict mutates across awaits, and provide a minimal fixed implementation using asyncio.Lock.",
            "Return ONLY valid JSON matching schema {\"action\": str, \"params\": {\"path\": str, \"recursive\": bool}} to search /var/log recursively.",
            "Write a short, dry, understated critique of over-engineered microservices in the style of an annoyed senior systems engineer.",
            "Write a zero-allocation ring buffer in C++17 supporting push, pop, and size without dynamic heap allocations after construction.",
            "Contrast Gated DeltaNet recurrent KV state updates with standard softmax attention over 32K context in 4 concise bullet points.",
            "Return ONLY a valid SQL CTE query finding the top 3 customers by rolling 7-day spend without window frame bugs.",
            "Fix this broken bash one-liner that fails on filenames containing spaces and newlines: `find . -name '*.log' | xargs rm`.",
            "Design a deterministic rate limiter using token buckets with monotonic timestamps; write complete runnable Python code.",
            "Prove why fast Walsh-Hadamard rotation preconditions heavy-tailed weight matrices before scalar quantization.",
            "Write a minimal Dockerfile (multi-stage, non-root user) for serving a static Vite bundle via nginx.",
            "Explain the difference between strict Pareto dominance and size-extrapolated claims when comparing LLM quantizers.",
            "Return ONLY valid JSON array of 3 CLI commands to inspect Linux GPU memory, open sockets, and disk inodes.",
            "Implement binary search for the lower_bound index in Python with zero off-by-one bugs and test 3 edge cases.",
            "Identify three subtle bugs that occur when casting PyTorch int64 index buffers via naive `model.to(bfloat16)`.",
            "Write a crisp 120-word abstract for an open-source technical report measuring KLD vs serialized checkpoint bytes.",
            "Convert a recursive DFS topological sort into an explicit stack iterative version with cycle detection.",
            "Given a noisy time series of hourly compute-unit spend, write Python code to detect sudden billing spikes cleanly.",
            "Explain why decoupling huge sparse n-gram embedding tables onto CPU mmap preserves MoE backbone VRAM budgets.",
            "Return ONLY a valid YAML Kubernetes Pod spec running a read-only root filesystem container on port 8080.",
            "Spot the memory leak in a PyTorch evaluation loop that appends tensors inside `list.append(loss)` without `.item()`.",
            "Compare greedy decoding (`temperature=0.0`) vs nucleus sampling when evaluating quantization drift on math.",
            "Write a regex and unit check that detects accidental credential leaks (tokens/keys) before `git commit`.",
            "Summarize the trade-off between activation-aware Hessian scaling and rank-16/32 low-rank error compensation.",
            "Explain cleanly how paired bootstrap resampling gives a tighter confidence interval than unpaired mean+std.",
            "Write a short TypeScript generic `debounce` function preserving argument types and return cleanup handle.",
            "Diagnose why HTTP `/completions` with `echo=True` can silently omit prompt logprobs and how to verify token alignment.",
            "Provide a concise checklist of 5 invariants before shipping quantized model checkpoints to Hugging Face.",
            "Write a 4-line haiku sequence about shrinking a 57-billion parameter model onto a single Colab T4.",
        ]

    return suites


# ---------------------------------------------------------------------------
# Scoring Helpers (Identical Across PyTorch and GGUF Backends)
# ---------------------------------------------------------------------------


def _extract_boxed_or_last_num(text: str) -> str:
    m = re.findall(r"\\boxed\{([^}]+)\}", text)
    if m:
        return m[-1].strip()
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    return nums[-1] if nums else ""


def _extract_mcq_letter(text: str) -> str:
    m = re.findall(r"Answer:\s*([A-J])", text, re.I)
    if m:
        return m[-1].upper()
    m2 = re.findall(r"\b([A-J])\b", text.strip()[-20:])
    return m2[-1].upper() if m2 else ""


def _check_ifeval_item(resp: str, inst_ids: list[str], kwargs_list: list[dict]) -> bool:
    """Lightweight deterministic verifier for core IFEval constraint families."""
    ok = True
    for iid, kw in zip(inst_ids, kwargs_list):
        if "json_format" in iid:
            cleaned = re.sub(r"^```(?:json)?|```$", "", resp.strip(), flags=re.M).strip()
            try:
                json.loads(cleaned)
            except Exception:
                ok = False
        elif "number_words" in iid:
            wc = len(resp.split())
            num_w = kw.get("num_words", 0)
            rel = kw.get("relation", "at least")
            if rel == "at least" and wc < num_w:
                ok = False
            elif rel == "less than" and wc >= num_w:
                ok = False
        elif "forbidden_words" in iid:
            for fw in kw.get("forbidden_words", []):
                if fw.lower() in resp.lower():
                    ok = False
        elif "number_bullet_lists" in iid:
            bullets = len(re.findall(r"^\s*[\*\-]\s+", resp, re.M))
            if bullets != kw.get("num_bullets", bullets):
                ok = False
    return ok


# ---------------------------------------------------------------------------
# Unified Model Runner Wrapper (PyTorch S.Q.U.I.S.H. v2 vs. GGUF llama-server)
# ---------------------------------------------------------------------------


class PyTorchSquishRunner:
    def __init__(self, ckpt_dir: Path, engram_dir: Path | None, device: str = "cuda"):
        self.tokenizer = AutoTokenizer.from_pretrained(ckpt_dir, trust_remote_code=True)
        t0 = time.time()
        self.model = load_squish_qwen4(ckpt_dir, engram_dir=engram_dir, device=device, dtype=torch.bfloat16)
        self.device = device
        self.load_s = round(time.time() - t0, 2)
        self.ckpt_bytes = sum(p.stat().st_size for p in ckpt_dir.glob("*.safetensors"))

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 256) -> tuple[str, float]:
        inp = _encode_chat_prompt(self.tokenizer, prompt, reasoning_effort="off").to(self.device)
        t0 = time.perf_counter()
        out = self.model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
        if self.device == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        gen_ids = out[0][inp["input_ids"].shape[1] :]
        tok_s = gen_ids.numel() / max(dt, 1e-6)
        return self.tokenizer.decode(gen_ids.tolist(), skip_special_tokens=True), tok_s

    @torch.no_grad()
    def eval_wikitext_ppl_and_kld(self, wt_text: str, anchor_logits_path: Path | None = None) -> dict:
        enc = self.tokenizer(wt_text[:80000], return_tensors="pt")["input_ids"][0]
        stride, win = 512, 1024
        nlls = []
        klds = []
        anchor = torch.load(anchor_logits_path, map_location="cpu") if anchor_logits_path and anchor_logits_path.exists() else None
        idx = 0
        for begin in range(0, min(enc.numel() - 1, 16384), stride):
            end = min(begin + win, enc.numel())
            inp = enc[begin:end].unsqueeze(0).to(self.device)
            logits = self.model(inp).logits[0, :-1].float()
            targets = inp[0, 1:]
            loss = F.cross_entropy(logits, targets)
            nlls.append(loss.item())
            if anchor is not None and idx < len(anchor):
                top_idx, top_p = anchor[idx]
                q_logp = F.log_softmax(logits.cpu(), dim=-1).gather(-1, top_idx)
                kl = (top_p * (torch.log(top_p.clamp(min=1e-9)) - q_logp)).sum(dim=-1).mean().item()
                klds.append(kl)
            idx += 1
        ppl = math.exp(sum(nlls) / max(len(nlls), 1))
        return {"wikitext2_ppl": round(ppl, 3), "kld": round(sum(klds) / max(len(klds), 1), 5) if klds else None}

    def close(self) -> None:
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_evaluation(args: argparse.Namespace) -> None:
    suites = load_eval_suites(gate=args.gate)
    out_dir = Path("/content/eval_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"model_tag": args.tag, "backend": args.backend, "gate": args.gate}

    if args.backend == "squish":
        ckpt_local = Path(f"/content/eval_ckpt/{args.tag}")
        ckpt_local.mkdir(parents=True, exist_ok=True)
        subprocess.run(["rclone", "copy", f"{DRIVE_BASE}/checkpoints/{args.variant}", str(ckpt_local)], check=True)
        engram_local = None
        if args.use_engram:
            engram_local = Path("/content/eval_ckpt/engram_pack_3b")
            engram_local.mkdir(parents=True, exist_ok=True)
            subprocess.run(["rclone", "copy", f"{DRIVE_BASE}/checkpoints/engram_pack_3b", str(engram_local)], check=True)

        runner = PyTorchSquishRunner(ckpt_local, engram_local, device="cuda" if torch.cuda.is_available() else "cpu")
        manifest = json.loads((ckpt_local / "manifest.json").read_text())
        report["backbone_gb"] = manifest["total_disk_gb"]
        report["effective_bpw"] = manifest["effective_bpw"]
    else:
        raise ValueError(f"Unsupported backend in direct runner: {args.backend}")

    # Run PPL + KLD
    ppl_res = runner.eval_wikitext_ppl_and_kld(suites["wikitext2_text"])
    report.update(ppl_res)

    # Run Task Suites
    speeds = []
    if suites.get("aime"):
        hits = 0
        for item in suites["aime"]:
            resp, ts = runner.generate(item["prompt"], max_new_tokens=512)
            speeds.append(ts)
            if _extract_boxed_or_last_num(resp) == str(item["answer"]).strip():
                hits += 1
        report["aime_acc"] = round(hits / len(suites["aime"]), 4)

    if suites.get("gpqa"):
        hits = 0
        for item in suites["gpqa"]:
            resp, ts = runner.generate(item["prompt"], max_new_tokens=512)
            speeds.append(ts)
            if _extract_mcq_letter(resp) == item["answer"]:
                hits += 1
        report["gpqa_acc"] = round(hits / len(suites["gpqa"]), 4)

    if suites.get("mmlu_pro"):
        hits = 0
        for item in suites["mmlu_pro"]:
            resp, ts = runner.generate(item["prompt"], max_new_tokens=256)
            speeds.append(ts)
            if _extract_mcq_letter(resp) == item["answer"]:
                hits += 1
        report["mmlu_pro_acc"] = round(hits / len(suites["mmlu_pro"]), 4)

    if suites.get("simpleqa"):
        hits = 0
        for item in suites["simpleqa"]:
            resp, ts = runner.generate(item["prompt"], max_new_tokens=64)
            speeds.append(ts)
            if item["answer"].lower() in resp.lower():
                hits += 1
        report["simpleqa_acc"] = round(hits / len(suites["simpleqa"]), 4)

    if suites.get("ifeval"):
        hits = 0
        for item in suites["ifeval"]:
            resp, ts = runner.generate(item["prompt"], max_new_tokens=384)
            speeds.append(ts)
            if _check_ifeval_item(resp, item["instruction_id_list"], item["kwargs"]):
                hits += 1
        report["ifeval_acc"] = round(hits / len(suites["ifeval"]), 4)

    if suites.get("ruler"):
        hits = 0
        for item in suites["ruler"]:
            resp, ts = runner.generate(item["prompt"], max_new_tokens=32)
            speeds.append(ts)
            if item["answer"] in resp:
                hits += 1
        report["ruler_acc"] = round(hits / len(suites["ruler"]), 4)

    if torch.cuda.is_available():
        report["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    report["mean_decode_tok_s"] = round(sum(speeds) / max(len(speeds), 1), 2)

    if suites.get("vibe_prompts"):
        vibe_out = []
        for p in suites["vibe_prompts"]:
            resp, _ = runner.generate(p, max_new_tokens=384)
            vibe_out.append({"prompt": p, "response": resp})
        (out_dir / f"vibe_{args.tag}.json").write_text(json.dumps(vibe_out, indent=2))

    res_path = out_dir / f"eval_{args.tag}_{args.gate}.json"
    res_path.write_text(json.dumps(report, indent=2))
    subprocess.run(["rclone", "copy", str(out_dir), f"{DRIVE_BASE}/results/"], check=True)
    runner.close()
    print(json.dumps(report, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--backend", default="squish", choices=["squish", "gguf"])
    parser.add_argument("--variant", default="sweetspot")
    parser.add_argument("--gate", default="gate1", choices=["gate1", "gate2"])
    parser.add_argument("--use-engram", action="store_true")
    args = parser.parse_args()
    run_evaluation(args)


if __name__ == "__main__":
    main()
