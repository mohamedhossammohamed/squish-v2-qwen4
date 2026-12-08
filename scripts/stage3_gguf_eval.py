"""Stage 3 Competitor Harness: Unbiased GGUF Evaluation (Unsloth / ISTA-DASLab)
using prebuilt llama.cpp CUDA server (`b13046`) and identical scoring logic.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request


def _bootstrap() -> None:
    os.environ["HF_HOME"] = "/content/hf_cache"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.makedirs(os.environ["HF_HOME"], exist_ok=True)


_bootstrap()

import requests  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402

if "/content" not in sys.path:
    sys.path.insert(0, "/content")

# Reuse identical benchmark loader & scorers from stage3_eval_harness
sys.path.insert(0, "/content")
from stage3_eval_harness import (  # noqa: E402
    DRIVE_BASE,
    _check_ifeval_item,
    _extract_boxed_or_last_num,
    _extract_mcq_letter,
    load_eval_suites,
)


LLAMA_BIN_DIR = Path("/content/llama_bin")


def _ensure_llama_server() -> Path:
    srv = LLAMA_BIN_DIR / "llama-server"
    if srv.exists():
        return srv

    LLAMA_BIN_DIR.mkdir(parents=True, exist_ok=True)
    tag = "b13046"
    for fname in (
        f"llama-{tag}-bin-ubuntu-cuda-12.8-x64.tar.gz",
        f"cudart-llama-{tag}-bin-ubuntu-cuda-12.8-x64.tar.gz",
    ):
        url = f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}/{fname}"
        dst = LLAMA_BIN_DIR / fname
        print(f"Downloading {fname}...", flush=True)
        urllib.request.urlretrieve(url, dst)
        with tarfile.open(dst, "r:gz") as tf:
            tf.extractall(LLAMA_BIN_DIR)
        dst.unlink(missing_ok=True)

    # Locate extracted llama-server binary (may be in subdir)
    found = list(LLAMA_BIN_DIR.rglob("llama-server"))
    if not found:
        raise FileNotFoundError("llama-server binary not found after extraction")
    return found[0]


def _download_gguf(repo_id: str, pattern_prefix: str) -> tuple[Path, int]:
    """Download single or split GGUF files matching pattern_prefix; return entry path + total bytes."""
    from huggingface_hub import HfApi

    api = HfApi()
    files = sorted(f for f in api.list_repo_files(repo_id) if f.startswith(pattern_prefix) and f.endswith(".gguf"))
    if not files:
        raise FileNotFoundError(f"No GGUF files matching {pattern_prefix!r} in {repo_id}")

    local_paths = []
    total_bytes = 0
    for f in files:
        lp = Path(hf_hub_download(repo_id=repo_id, filename=f))
        local_paths.append(lp)
        total_bytes += lp.stat().st_size
        print(f"  [GGUF-DL] {f} ({lp.stat().st_size / 1e9:.2f} GB)", flush=True)

    return local_paths[0], total_bytes


class LlamaServerClient:
    def __init__(self, server_bin: Path, gguf_path: Path, ctx_size: int = 32768, port: int = 8089, ngl_candidates: tuple[int, ...] = (999, 24, 14, 0)):
        env = dict(os.environ)
        lib_dirs = {str(server_bin.parent), str(LLAMA_BIN_DIR)}
        for so in LLAMA_BIN_DIR.rglob("*.so*"):
            lib_dirs.add(str(so.parent))
        env["LD_LIBRARY_PATH"] = ":".join(sorted(lib_dirs)) + f":{env.get('LD_LIBRARY_PATH', '')}"
        self.base_url = f"http://127.0.0.1:{port}"
        self.proc = None

        last_err = ""
        for ngl in ngl_candidates:
            cmd = [
                str(server_bin),
                "-m", str(gguf_path),
                "-ngl", str(ngl),
                "-c", str(ctx_size),
                "--port", str(port),
                "--host", "127.0.0.1",
                "-np", "1",
            ]
            print(f"[llama-server] Trying -ngl {ngl} (ctx={ctx_size})...", flush=True)
            self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True)

            deadline = time.time() + 180
            started = False
            while time.time() < deadline:
                if self.proc.poll() is not None:
                    out = self.proc.stdout.read() if self.proc.stdout else ""
                    last_err = f"-ngl {ngl} exited ({self.proc.returncode}): {out[-1500:]}"
                    print(f"[llama-server] {last_err}", flush=True)
                    break
                try:
                    r = requests.get(f"{self.base_url}/health", timeout=2)
                    if r.status_code == 200:
                        started = True
                        break
                except Exception:
                    pass
                time.sleep(2)
            if started:
                print(f"[llama-server] Healthy on -ngl {ngl}", flush=True)
                return
            if self.proc.poll() is None:
                self.close()
                last_err = f"-ngl {ngl} timed out after 180s"
        raise RuntimeError(f"llama-server failed for all ngl_candidates {ngl_candidates}: {last_err}")

    def generate(self, prompt: str, max_new_tokens: int = 256) -> tuple[str, float]:
        payload = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": max_new_tokens,
            "seed": 42,
        }
        t0 = time.perf_counter()
        r = requests.post(f"{self.base_url}/v1/chat/completions", json=payload, timeout=300)
        r.raise_for_status()
        dt = time.perf_counter() - t0
        data = r.json()
        txt = data["choices"][0]["message"]["content"]
        n_tok = data.get("usage", {}).get("completion_tokens", max(1, len(txt.split())))
        return txt, n_tok / max(dt, 1e-6)

    def eval_wikitext_ppl(self, wt_text: str) -> dict:
        # Evaluate PPL via /completions prompt_eval / logprobs on 2x1024 char slices
        chunks = [wt_text[i : i + 3000] for i in range(0, min(len(wt_text), 12000), 3000)]
        nlls = []
        for ch in chunks:
            r = requests.post(
                f"{self.base_url}/completions",
                json={"prompt": ch, "max_tokens": 1, "temperature": 0.0, "echo": True, "n_probs": 1},
                timeout=120,
            )
            r.raise_for_status()
            probs = r.json().get("completion_probabilities", [])
            for tok in probs[1:]:
                lp = tok.get("probs", [{}])[0].get("logprob")
                if lp is not None and math.isfinite(lp):
                    nlls.append(-float(lp))
        ppl = math.exp(sum(nlls) / max(len(nlls), 1)) if nlls else None
        return {"wikitext2_ppl": round(ppl, 3) if ppl else None}

    def close(self) -> None:
        self.proc.terminate()
        try:
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--gate", default="gate1", choices=["gate1", "gate2"])
    args = parser.parse_args()

    srv_bin = _ensure_llama_server()
    gguf_entry, total_bytes = _download_gguf(args.repo, args.prefix)
    suites = load_eval_suites(gate=args.gate)

    client = LlamaServerClient(srv_bin, gguf_entry, ctx_size=18432 if args.gate == "gate1" else 34816)
    report: dict = {
        "model_tag": args.tag,
        "backend": "gguf",
        "repo": args.repo,
        "prefix": args.prefix,
        "gate": args.gate,
        "total_disk_gb": round(total_bytes / (1024**3), 3),
    }

    try:
        report.update(client.eval_wikitext_ppl(suites["wikitext2_text"]))
        speeds = []

        if suites.get("aime"):
            hits = 0
            for it in suites["aime"]:
                resp, ts = client.generate(it["prompt"], max_new_tokens=512)
                speeds.append(ts)
                if _extract_boxed_or_last_num(resp) == str(it["answer"]).strip():
                    hits += 1
            report["aime_acc"] = round(hits / len(suites["aime"]), 4)

        if suites.get("gpqa"):
            hits = 0
            for it in suites["gpqa"]:
                resp, ts = client.generate(it["prompt"], max_new_tokens=512)
                speeds.append(ts)
                if _extract_mcq_letter(resp) == it["answer"]:
                    hits += 1
            report["gpqa_acc"] = round(hits / len(suites["gpqa"]), 4)

        if suites.get("mmlu_pro"):
            hits = 0
            for it in suites["mmlu_pro"]:
                resp, ts = client.generate(it["prompt"], max_new_tokens=256)
                speeds.append(ts)
                if _extract_mcq_letter(resp) == it["answer"]:
                    hits += 1
            report["mmlu_pro_acc"] = round(hits / len(suites["mmlu_pro"]), 4)

        if suites.get("simpleqa"):
            hits = 0
            for it in suites["simpleqa"]:
                resp, ts = client.generate(it["prompt"], max_new_tokens=64)
                speeds.append(ts)
                if it["answer"].lower() in resp.lower():
                    hits += 1
            report["simpleqa_acc"] = round(hits / len(suites["simpleqa"]), 4)

        if suites.get("ifeval"):
            hits = 0
            for it in suites["ifeval"]:
                resp, ts = client.generate(it["prompt"], max_new_tokens=384)
                speeds.append(ts)
                if _check_ifeval_item(resp, it["instruction_id_list"], it["kwargs"]):
                    hits += 1
            report["ifeval_acc"] = round(hits / len(suites["ifeval"]), 4)

        if suites.get("ruler"):
            hits = 0
            for it in suites["ruler"]:
                resp, ts = client.generate(it["prompt"], max_new_tokens=32)
                speeds.append(ts)
                if it["answer"] in resp:
                    hits += 1
            report["ruler_acc"] = round(hits / len(suites["ruler"]), 4)

        report["mean_decode_tok_s"] = round(sum(speeds) / max(len(speeds), 1), 2)
    finally:
        client.close()
        shutil.rmtree("/content/hf_cache", ignore_errors=True)

    out_dir = Path("/content/eval_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    res_p = out_dir / f"eval_{args.tag}_{args.gate}.json"
    res_p.write_text(json.dumps(report, indent=2))
    subprocess.run(["rclone", "copy", str(res_p), f"{DRIVE_BASE}/results/"], check=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
