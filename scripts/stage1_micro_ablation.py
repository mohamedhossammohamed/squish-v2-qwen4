"""Stage 1: Streaming 4-Layer Micro-Ablation on Qwen/Qwen4-35B-A3B (Colab L4)."""

from __future__ import annotations

from collections import defaultdict
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time


def _ensure_deps() -> None:
    if os.path.exists("/content/squish_pkg.tar.gz") and not os.path.exists("/content/squish/__init__.py"):
        with tarfile.open("/content/squish_pkg.tar.gz", "r:gz") as tf:
            tf.extractall("/content")
    os.environ["HF_HOME"] = "/content/hf_cache"
    os.makedirs(os.environ["HF_HOME"], exist_ok=True)
    if os.path.exists("/content/drive/MyDrive"):
        os.environ["UV_CACHE_DIR"] = "/content/drive/MyDrive/colab_uv_cache"
    else:
        os.environ["UV_CACHE_DIR"] = "/content/uv_cache"
    os.makedirs(os.environ["UV_CACHE_DIR"], exist_ok=True)

    missing = []
    for pkg in ("huggingface_hub", "safetensors", "scipy"):
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"Installing missing packages via uv: {missing}", flush=True)
        if shutil.which("uv") is None:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
        subprocess.run(
            ["uv", "pip", "install", "-q", "--system", *missing],
            check=True,
        )


_ensure_deps()

import torch  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from safetensors import safe_open  # noqa: E402

if "/content" not in sys.path:
    sys.path.insert(0, "/content")

from squish import (  # noqa: E402
    compute_eora,
    dequantize_tensor,
    quantize_tensor,
    rotate_activation_in,
    rotate_weight_in,
)


def _setup_device() -> str:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"GPU: {name} | VRAM: {vram_gb:.1f} GB", flush=True)
        subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free,utilization.gpu",
                "--format=csv,noheader",
            ],
            check=False,
        )
        return "cuda"
    print("WARNING: CUDA not available, using CPU.", flush=True)
    return "cpu"


def _fetch_repo_metadata() -> tuple[str, dict, dict[str, str]]:
    for repo in ("Qwen/Qwen4-35B-A3B", "Qwen/Qwen4-35B-A3B-FP8"):
        try:
            cfg_p = hf_hub_download(repo_id=repo, filename="config.json")
            idx_p = hf_hub_download(repo_id=repo, filename="model.safetensors.index.json")
            cfg = json.loads(Path(cfg_p).read_text())
            idx = json.loads(Path(idx_p).read_text())
            return repo, cfg, idx["weight_map"]
        except Exception as exc:
            print(f"Metadata skip {repo}: {exc}", flush=True)
    raise RuntimeError("Could not fetch config.json and model.safetensors.index.json")


def _summarize_architecture(repo_id: str, cfg: dict, weight_map: dict[str, str]) -> int:
    text_cfg = cfg.get("text_config", cfg)
    num_layers = int(text_cfg.get("num_hidden_layers", 40))
    print(f"\nActive Repo: {repo_id}", flush=True)
    print(
        f"Layers: {num_layers} | Hidden: {text_cfg.get('hidden_size')} | "
        f"Experts: {text_cfg.get('num_experts')} | Expert Interm: {text_cfg.get('moe_intermediate_size')}",
        flush=True,
    )
    print(f"Total keys: {len(weight_map)} | Total shards: {len(set(weight_map.values()))}", flush=True)

    cats: dict[str, int] = defaultdict(int)
    for k in weight_map:
        if "per_layer" in k or "engram" in k or "ple" in k:
            cats["PLE/Engram"] += 1
        elif "mtp" in k:
            cats["MTP"] += 1
        elif "visual" in k or "vision" in k:
            cats["Vision"] += 1
        elif "experts" in k:
            cats["MoE_Experts"] += 1
        elif "linear_attn" in k or "deltanet" in k or "ssm" in k:
            cats["Gated_DeltaNet"] += 1
        elif "self_attn" in k:
            cats["QSA_FullAttn"] += 1
        else:
            cats["Other/Norm/Shared"] += 1
    print("Key breakdown:", dict(cats), flush=True)
    return num_layers


def _select_targets(weight_map: dict[str, str], num_layers: int) -> dict[str, tuple[str, str]]:
    def pick(pred) -> tuple[str | None, str | None]:
        for k in sorted(weight_map.keys()):
            if pred(k):
                return k, weight_map[k]
        return None, None

    deep_idx = max(num_layers - 5, 10)
    targets = {
        "Gated_DeltaNet": pick(
            lambda k: k.endswith(".weight")
            and ("linear_attn" in k or "deltanet" in k or "ssm" in k)
            and ("out_proj" in k or "in_proj" in k)
            and ("norm" not in k and "conv" not in k)
        ),
        "QSA_FullAttn": pick(
            lambda k: k.endswith(".weight")
            and "self_attn" in k
            and ("o_proj" in k or "q_proj" in k)
            and "norm" not in k
        ),
        "MoE_Early": pick(
            lambda k: "layers.0." in k
            and "experts." in k
            and (k.endswith("down_proj") or k.endswith("gate_up_proj") or "down_proj.weight" in k)
        ),
        "MoE_Deep": pick(
            lambda k: f"layers.{deep_idx}." in k
            and "experts." in k
            and (k.endswith("gate_up_proj") or k.endswith("down_proj") or "gate_up_proj.weight" in k)
        ),
    }

    if targets["MoE_Early"][0] is None:
        targets["MoE_Early"] = pick(
            lambda k: "experts" in k and ("down_proj" in k or "gate_up_proj" in k)
        )
    if targets["MoE_Deep"][0] is None:
        for k in reversed(sorted(weight_map.keys())):
            if "experts" in k and ("down_proj" in k or "gate_up_proj" in k):
                targets["MoE_Deep"] = (k, weight_map[k])
                break

    only_prefix = os.environ.get("SQUISH_STAGE1_ONLY", "")
    if only_prefix:
        targets = {k: v for k, v in targets.items() if only_prefix in k}

    print("\nSelected representative targets:", flush=True)
    for label, (k, shard) in targets.items():
        print(f"  {label:15s} -> {k} ({shard})", flush=True)
    return {k: v for k, v in targets.items() if v[0] is not None}


def _load_2d_tensor(repo_id: str, key: str, shard_name: str, weight_map: dict[str, str]) -> torch.Tensor:
    shard_path = hf_hub_download(repo_id=repo_id, filename=shard_name)
    with safe_open(shard_path, framework="pt", device="cpu") as f:
        raw = f.get_tensor(key)

    # Handle FP8 checkpoints cleanly if fallback repo was used
    if raw.dtype == getattr(torch, "float8_e4m3fn", None):
        scale_key = key + "_scale_inv"
        if scale_key not in weight_map:
            scale_key = key.replace(".weight", ".weight_scale_inv")
        t = raw.float()
        if scale_key in weight_map:
            s_path = hf_hub_download(repo_id=repo_id, filename=weight_map[scale_key])
            with safe_open(s_path, framework="pt", device="cpu") as sf:
                s_inv = sf.get_tensor(scale_key).float()
            if s_inv.ndim == t.ndim and s_inv.shape != t.shape:
                for d in range(t.ndim):
                    rep = t.shape[d] // s_inv.shape[d]
                    if rep > 1:
                        s_inv = s_inv.repeat_interleave(rep, dim=d)
                s_inv = s_inv[: t.shape[0], : t.shape[1]] if t.ndim == 2 else s_inv
            t = t * s_inv
    else:
        t = raw.float()

    if t.ndim == 3:
        t = t[0]
    if t.ndim != 2:
        raise ValueError(f"Expected 2D/3D weight for {key}, got {tuple(raw.shape)}")
    return t.contiguous()


def _largest_pow2_divisor(n: int, cap: int = 512) -> int:
    b = cap
    while b >= 64:
        if n % b == 0:
            return b
        b //= 2
    return 0


def _make_anisotropic_activations(in_dim: int, n_tok: int, device: str) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(42)
    x_raw = torch.randn((n_tok, in_dim), generator=g, dtype=torch.float32)
    spec = 1.0 / (torch.arange(1, in_dim + 1, dtype=torch.float32) ** 0.45)
    return (x_raw * spec).to(device)


def main() -> None:
    t0 = time.time()
    device = _setup_device()
    repo_id, cfg, weight_map = _fetch_repo_metadata()
    num_layers = _summarize_architecture(repo_id, cfg, weight_map)
    targets = _select_targets(weight_map, num_layers)

    modes = ["st34", "q2_lm", "q25_pair", "q3_lm"]
    eora_ranks = [0, 8, 16]
    results = []

    for label, (key, shard_name) in targets.items():
        W = _load_2d_tensor(repo_id, key, shard_name, weight_map).to(device)
        m, n = W.shape
        if (m * n) % 128 != 0:
            print(f"Skipping {label} ({m}x{n}): numel not divisible by 128", flush=True)
            continue

        block_sz = _largest_pow2_divisor(n, cap=512)
        n_tok = max(512, min(1024, n))
        X = _make_anisotropic_activations(n, n_tok=n_tok, device=device)
        Y_ref = X @ W.T
        y_norm = Y_ref.norm().clamp(min=1e-8)

        print(f"\n=== {label} | {key} | shape=({m}, {n}) | FWHT={block_sz} ===", flush=True)
        fwht_opts = [False, True] if block_sz > 0 else [False]

        for use_fwht in fwht_opts:
            if use_fwht:
                W_eff = rotate_weight_in(W, block_size=block_sz, seed=7)
                X_eff = rotate_activation_in(X, block_size=block_sz, seed=7)
            else:
                W_eff, X_eff = W, X

            H_eff = (X_eff.T @ X_eff) / float(X_eff.shape[0])
            h_diag = torch.diag(H_eff)

            for mode in modes:
                if device == "cuda":
                    torch.cuda.synchronize()
                tq0 = time.perf_counter()
                qt = quantize_tensor(W_eff, mode=mode, h_diag=h_diag if mode == "st34" else None)
                W_hat = dequantize_tensor(qt)
                if device == "cuda":
                    torch.cuda.synchronize()
                quant_ms = (time.perf_counter() - tq0) * 1000.0
                base_bpw = qt.effective_bpw()

                for r in eora_ranks:
                    if r == 0:
                        W_rec = W_hat
                        tot_bpw = base_bpw
                    else:
                        eora = compute_eora(W_eff, W_hat, H_rot=H_eff, rank=r)
                        W_rec = W_hat + eora.reconstruct()
                        tot_bpw = base_bpw + eora.extra_bpw(m * n)

                    rel_out_err = ((X_eff @ (W_eff - W_rec).T).norm() / y_norm).item()
                    rel_w_err = ((W_eff - W_rec).norm() / W_eff.norm().clamp(min=1e-8)).item()
                    row = {
                        "layer": label,
                        "key": key,
                        "shape": [m, n],
                        "fwht": use_fwht,
                        "mode": mode,
                        "eora_rank": r,
                        "bpw": round(tot_bpw, 4),
                        "rel_out_err": round(rel_out_err, 5),
                        "rel_w_err": round(rel_w_err, 5),
                        "quant_ms": round(quant_ms, 2),
                    }
                    results.append(row)
                    print(
                        f"  fwht={str(use_fwht):5s} | {mode:8s} | r={r:2d} | "
                        f"bpw={tot_bpw:.3f} | out_err={rel_out_err:.4f} | w_err={rel_w_err:.4f}",
                        flush=True,
                    )

        del W, X, Y_ref
        if device == "cuda":
            torch.cuda.empty_cache()

    payload = {
        "repo_id": repo_id,
        "elapsed_s": round(time.time() - t0, 2),
        "results": results,
    }
    out_local = Path("/content/stage1_ablation_results.json")
    out_local.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {len(results)} rows -> {out_local} in {payload['elapsed_s']}s", flush=True)

    if os.path.exists("/content/drive/MyDrive"):
        drive_out = Path("/content/drive/MyDrive/squish_v2/results/stage1_ablation_results.json")
        drive_out.parent.mkdir(parents=True, exist_ok=True)
        drive_out.write_text(out_local.read_text())
        print(f"Mirrored -> {drive_out}", flush=True)

    shutil.rmtree("/content/hf_cache", ignore_errors=True)
    print("Cleared /content/hf_cache.", flush=True)


if __name__ == "__main__":
    main()
