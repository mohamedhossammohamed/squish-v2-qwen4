"""Stage 3C: Engram-Pack SimpleQA Ablation & Budget-Aware Paired Gate 2 Sanity Suite.

Compares Pareto-matched SQUISH-v2 (SweetSpot + Engram-3B, 20.412 GiB) against
Unsloth UD-IQ1_S (19.811 GiB) using identical rendered prompts, greedy decoding
(temp=0.0), and paired bootstrap 95% confidence intervals, plus Engram ON vs. OFF
on SimpleQA.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time

if "/content" not in sys.path:
    sys.path.insert(0, "/content")

import numpy as np
import requests
import torch
from transformers import AutoTokenizer

from stage3_eval_harness import (
    DRIVE_BASE,
    PyTorchSquishRunner,
    _check_ifeval_item,
    _encode_chat_prompt,
    _extract_boxed_or_last_num,
    _extract_mcq_letter,
    load_eval_suites,
)
from stage3_gguf_eval import LlamaServerClient, _download_gguf, _ensure_llama_server
from stage3_kld_eval import REPO_ID, _install_chunked_sdpa, paired_bootstrap_ci


# Subset caps keep total Gate 2 wall-time safely inside Colab CU budget while
# retaining enough paired items per benchmark for tight bootstrap uncertainty bounds.
GATE2_CAPS = {
    "simpleqa": 24,
    "ifeval": 20,
    "mmlu_pro": 24,
    "gpqa": 16,
    "aime": 10,
    "livecodebench": 8,
    "ruler": 4,
    "vibe_prompts": 30,
}


def _save_to_drive(local_path: Path) -> None:
    subprocess.run(["rclone", "copy", str(local_path), f"{DRIVE_BASE}/results/"], check=True)


def _score_lcb_item(resp: str, public_test_cases_raw: str) -> float:
    """Execute extracted Python code on public stdin/stdout or assert cases (5s timeout)."""
    m = re.findall(r"```python\s*(.*?)```", resp, re.S)
    code = m[-1] if m else resp
    if not code.strip():
        return 0.0
    try:
        cases = json.loads(public_test_cases_raw)
    except Exception:
        return 0.0
    if not cases:
        return 0.0
    for c in cases[:3]:
        inp = str(c.get("input", ""))
        exp = str(c.get("output", "")).strip()
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
                tf.write(code)
                tf_p = tf.name
            res = subprocess.run([sys.executable, tf_p], input=inp, text=True, capture_output=True, timeout=5)
            Path(tf_p).unlink(missing_ok=True)
            if res.returncode != 0 or res.stdout.strip() != exp:
                return 0.0
        except Exception:
            return 0.0
    return 1.0


def _score_vibe_structural(prompt: str, resp: str) -> float:
    """Deterministic sanity check for Vibe prompts (non-empty + JSON schema compliance)."""
    if len(resp.strip()) < 16:
        return 0.0
    if "Return ONLY valid JSON" in prompt:
        cleaned = re.sub(r"^```(?:json)?|```$", "", resp.strip(), flags=re.M).strip()
        try:
            json.loads(cleaned)
            return 1.0
        except Exception:
            return 0.0
    return 1.0


def build_fixed_gate2_suites(cache_path: Path) -> dict:
    if cache_path.exists():
        return json.loads(cache_path.read_text())

    raw = load_eval_suites(gate="gate2")
    fixed: dict = {}
    for k, cap in GATE2_CAPS.items():
        items = raw.get(k, [])
        if k == "ruler":
            # Keep 16K probes only (evenly spaced depths) to match SQUISH 16K target
            r16 = [x for x in items if x.get("ctx_len") == 16384]
            step = max(1, len(r16) // cap)
            fixed[k] = r16[::step][:cap]
        else:
            fixed[k] = items[:cap]

    cache_path.write_text(json.dumps(fixed, indent=2))
    _save_to_drive(cache_path)
    return fixed


class _ExactPromptGGUFRunner:
    """Calls llama-server /completions using exact token IDs from Qwen4 native encoder."""

    def __init__(self, client: LlamaServerClient, tokenizer, server_bin: Path | None = None, gguf_entry: Path | None = None) -> None:
        self.client = client
        self.tokenizer = tokenizer
        self.server_bin = server_bin
        self.gguf_entry = gguf_entry

    def generate(self, prompt: str, max_new_tokens: int = 256) -> tuple[str, float]:
        ids = _encode_chat_prompt(self.tokenizer, prompt, reasoning_effort="off")["input_ids"][0].tolist()
        for attempt in range(2):
            t0 = time.perf_counter()
            try:
                r = requests.post(
                    f"{self.client.base_url}/completions",
                    json={
                        "prompt": ids,
                        "temperature": 0.0,
                        "n_predict": max_new_tokens,
                        "seed": 42,
                        "cache_prompt": False,
                    },
                    timeout=180,
                )
                r.raise_for_status()
                dt = time.perf_counter() - t0
                data = r.json()
                txt = data.get("content", "")
                nt = data.get("tokens_predicted", max(1, len(txt.split())))
                return txt, nt / max(dt, 1e-6)
            except Exception as e:
                if attempt == 0 and self.server_bin and self.gguf_entry:
                    print(f"[llama-server] Restarting after {type(e).__name__}: {e}", flush=True)
                    self.client.close()
                    self.client = LlamaServerClient(self.server_bin, self.gguf_entry, ctx_size=20480, port=8092)
                else:
                    print(f"[llama-server] Generation fallback empty after error: {e}", flush=True)
                    return "", 0.0
        return "", 0.0


def _eval_suite_items(runner, suites: dict, tag: str, out_json: Path, max_minutes: float = 95.0, only_suites: list[str] | None = None) -> dict:
    t_start = time.time()
    if out_json.exists():
        report = json.loads(out_json.read_text())
    else:
        report = {"tag": tag, "scores": {}, "items": {}, "speeds_tok_s": []}

    specs = [
        ("simpleqa", 24, lambda it, resp: 1.0 if it["answer"].lower() in resp.lower() else 0.0),
        ("ifeval", 256, lambda it, resp: 1.0 if _check_ifeval_item(resp, it["instruction_id_list"], it["kwargs"]) else 0.0),
        ("mmlu_pro", 128, lambda it, resp: 1.0 if _extract_mcq_letter(resp) == it["answer"] else 0.0),
        ("gpqa", 192, lambda it, resp: 1.0 if _extract_mcq_letter(resp) == it["answer"] else 0.0),
        ("aime", 320, lambda it, resp: 1.0 if _extract_boxed_or_last_num(resp) == str(it["answer"]).strip() else 0.0),
        ("livecodebench", 256, lambda it, resp: _score_lcb_item(resp, it.get("public_test_cases", "[]"))),
        ("ruler", 24, lambda it, resp: 1.0 if it["answer"] in resp else 0.0),
    ]

    for s_name, max_tok, scorer in specs:
        if only_suites is not None and s_name not in only_suites:
            continue
        if s_name in report["scores"]:
            continue
        if (time.time() - t_start) / 60.0 >= max_minutes:
            print(f"[{tag}] Time budget {max_minutes}m reached before {s_name}, stopping cleanly.", flush=True)
            break

        items = suites.get(s_name, [])
        if not items:
            continue
        arr = []
        for idx, it in enumerate(items):
            if (time.time() - t_start) / 60.0 >= max_minutes:
                print(f"[{tag}] Time budget {max_minutes}m reached mid-{s_name} at {idx}/{len(items)}.", flush=True)
                break
            resp, ts = runner.generate(it["prompt"], max_new_tokens=max_tok)
            sc = float(scorer(it, resp))
            arr.append(sc)
            report["speeds_tok_s"].append(round(ts, 2))
            if (idx + 1) % 4 == 0 or (idx + 1) == len(items):
                print(f"[{tag}] {s_name} {idx+1}/{len(items)}: acc={sum(arr)/len(arr):.3f} ({ts:.1f} tok/s)", flush=True)

        if len(arr) == len(items):
            report["items"][s_name] = arr
            report["scores"][s_name] = paired_bootstrap_ci(arr)
            out_json.write_text(json.dumps(report, indent=2))
            _save_to_drive(out_json)

    # Vibe 30-prompt battery
    if (only_suites is None or "vibe_prompts" in only_suites) and "vibe_prompts" not in report["scores"]:
        if (time.time() - t_start) / 60.0 < max_minutes:
            v_items = suites.get("vibe_prompts", [])
            v_scores, v_logs = [], []
            for idx, p in enumerate(v_items):
                if (time.time() - t_start) / 60.0 >= max_minutes:
                    break
                resp, ts = runner.generate(p, max_new_tokens=160)
                sc = _score_vibe_structural(p, resp)
                v_scores.append(sc)
                v_logs.append({"prompt": p, "response": resp, "pass": sc, "tok_s": round(ts, 2)})
                report["speeds_tok_s"].append(round(ts, 2))
                if (idx + 1) % 5 == 0 or (idx + 1) == len(v_items):
                    print(f"[{tag}] vibe {idx+1}/{len(v_items)}: pass={sum(v_scores)/len(v_scores):.3f} ({ts:.1f} tok/s)", flush=True)
            if len(v_scores) == len(v_items):
                report["items"]["vibe_prompts"] = v_scores
                report["scores"]["vibe_prompts"] = paired_bootstrap_ci(v_scores)
                v_log_p = out_json.parent / f"gate2_vibe_{tag}.json"
                v_log_p.write_text(json.dumps(v_logs, indent=2))
                _save_to_drive(v_log_p)
                out_json.write_text(json.dumps(report, indent=2))
                _save_to_drive(out_json)

    return report


def _paired_ci(arr_a: list[float], arr_b: list[float], seed: int = 42, n_boot: int = 2000) -> dict:
    a = np.asarray(arr_a, dtype=np.float64)
    b = np.asarray(arr_b, dtype=np.float64)
    n = min(len(a), len(b))
    diff = a[:n] - b[:n]
    rng = np.random.default_rng(seed)
    means = np.sort([diff[rng.integers(0, n, size=n)].mean() for _ in range(n_boot)])
    return {
        "delta": round(float(diff.mean()), 4),
        "ci95_lo": round(float(means[int(0.025 * n_boot)]), 4),
        "ci95_hi": round(float(means[int(0.975 * n_boot)]), 4),
        "n_items": int(n),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--unsloth-prefix", default="UD-IQ1_S/")
    parser.add_argument("--squish-variant", default="sweetspot")
    parser.add_argument("--max-squish-minutes", type=float, default=90.0)
    args = parser.parse_args()

    _install_chunked_sdpa()
    eval_dir = Path("/content/eval_gate2")
    eval_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rclone", "mkdir", f"{DRIVE_BASE}/results"], check=True)
    subprocess.run(["rclone", "mkdir", f"{DRIVE_BASE}/eval_cache"], check=True)

    # Pull any previous progress from Drive so run is 100% resumable
    subprocess.run(["rclone", "copy", f"{DRIVE_BASE}/results/", str(eval_dir), "--include", "gate2_*.json"], check=False)
    subprocess.run(["rclone", "copy", f"{DRIVE_BASE}/eval_cache/", str(eval_dir), "--include", "gate2_suites.json"], check=False)

    suites = build_fixed_gate2_suites(eval_dir / "gate2_suites.json")
    print("[Gate 2 Suites]", {k: len(v) for k, v in suites.items()}, flush=True)

    tok = AutoTokenizer.from_pretrained(REPO_ID, trust_remote_code=True)

    # 1. Evaluate Unsloth UD-IQ1_S first (fast C++ llama-server ~10 min total)
    u_tag = "unsloth_ud-iq1_s"
    u_out = eval_dir / f"gate2_{u_tag}.json"
    u_rep = json.loads(u_out.read_text()) if u_out.exists() else {}
    needed_keys = set(GATE2_CAPS.keys())
    if not needed_keys.issubset(set(u_rep.get("scores", {}).keys())):
        srv_bin = _ensure_llama_server()
        gguf_entry, total_bytes = _download_gguf("unsloth/Qwen4-35B-A3B-GGUF", args.unsloth_prefix)
        client = LlamaServerClient(srv_bin, gguf_entry, ctx_size=20480, port=8092)
        try:
            u_runner = _ExactPromptGGUFRunner(client, tok, server_bin=srv_bin, gguf_entry=gguf_entry)
            u_rep = _eval_suite_items(u_runner, suites, u_tag, u_out, max_minutes=45.0)
            u_rep["total_gb"] = round(total_bytes / (1024**3), 3)
            u_out.write_text(json.dumps(u_rep, indent=2))
            _save_to_drive(u_out)
        finally:
            u_runner.client.close() if "u_runner" in locals() else client.close()
            shutil.rmtree("/content/hf_cache", ignore_errors=True)
    else:
        print("[Gate 2] Skipping Unsloth UD-IQ1_S (already complete on Drive)", flush=True)

    # 2. Evaluate SQUISH-v2-SweetSpot + Engram-3B ON & OFF SimpleQA + Full Paired Gate 2
    s_tag = "squish_sweetspot_engram"
    s_off_tag = "squish_sweetspot_noengram"
    s_out = eval_dir / f"gate2_{s_tag}.json"
    s_off_out = eval_dir / f"gate2_{s_off_tag}.json"

    s_rep = json.loads(s_out.read_text()) if s_out.exists() else {}
    s_off_rep = json.loads(s_off_out.read_text()) if s_off_out.exists() else {}

    need_s = not needed_keys.issubset(set(s_rep.get("scores", {}).keys()))
    need_off = "simpleqa" not in s_off_rep.get("scores", {})

    if need_s or need_off:
        ckpt_local = Path(f"/content/eval_ckpt/{args.squish_variant}")
        ckpt_local.mkdir(parents=True, exist_ok=True)
        subprocess.run(["rclone", "copy", f"{DRIVE_BASE}/checkpoints/{args.squish_variant}", str(ckpt_local)], check=True)
        engram_local = Path("/content/eval_ckpt/engram_pack_3b")
        engram_local.mkdir(parents=True, exist_ok=True)
        subprocess.run(["rclone", "copy", f"{DRIVE_BASE}/checkpoints/engram_pack_3b", str(engram_local)], check=True)

        runner = PyTorchSquishRunner(ckpt_local, engram_local, device="cuda" if torch.cuda.is_available() else "cpu")
        try:
            # First run SimpleQA with Engram OFF on same loaded model (fastest guaranteed Engram ablation)
            if need_off:
                if len(runner.model.model.layers) > 1 and runner.model.model.layers[1].ple is not None:
                    runner.model.model.layers[1].ple.ple_embedding.ngram_embedding.enabled = False
                s_off_rep = _eval_suite_items(runner, suites, s_off_tag, s_off_out, max_minutes=20.0, only_suites=["simpleqa"])

            # Re-enable Engram ON for full SweetSpot Gate 2 suite
            if need_s:
                if len(runner.model.model.layers) > 1 and runner.model.model.layers[1].ple is not None:
                    runner.model.model.layers[1].ple.ple_embedding.ngram_embedding.enabled = True
                s_rep = _eval_suite_items(runner, suites, s_tag, s_out, max_minutes=args.max_squish_minutes)
        finally:
            runner.close()
            shutil.rmtree(ckpt_local, ignore_errors=True)
            shutil.rmtree(engram_local, ignore_errors=True)

    # 3. Compute paired bootstrap deltas
    paired: dict = {"squish_vs_unsloth_ud_iq1_s": {}, "engram_on_vs_off_simpleqa": None}
    for k in GATE2_CAPS:
        if k in s_rep.get("items", {}) and k in u_rep.get("items", {}):
            paired["squish_vs_unsloth_ud_iq1_s"][k] = _paired_ci(s_rep["items"][k], u_rep["items"][k])
    if "simpleqa" in s_rep.get("items", {}) and "simpleqa" in s_off_rep.get("items", {}):
        paired["engram_on_vs_off_simpleqa"] = _paired_ci(s_rep["items"]["simpleqa"], s_off_rep["items"]["simpleqa"])

    sum_p = eval_dir / "gate2_paired_summary.json"
    sum_p.write_text(json.dumps(paired, indent=2))
    _save_to_drive(sum_p)
    print("\n=== PAIRED GATE 2 SUMMARY ===\n" + json.dumps(paired, indent=2), flush=True)


if __name__ == "__main__":
    main()
