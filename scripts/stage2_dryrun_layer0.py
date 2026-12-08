"""Stage 2.1 End-to-End Dry Run: Quantize Layer 0 of Qwen/Qwen4-35B-A3B & Persist to Google Drive."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time


def _bootstrap() -> None:
    if os.path.exists("/content/squish_pkg.tar.gz") and not os.path.exists("/content/squish/__init__.py"):
        with tarfile.open("/content/squish_pkg.tar.gz", "r:gz") as tf:
            tf.extractall("/content")

    os.environ["HF_HOME"] = "/content/hf_cache"
    os.makedirs(os.environ["HF_HOME"], exist_ok=True)
    os.environ["UV_CACHE_DIR"] = "/content/uv_cache"
    os.makedirs(os.environ["UV_CACHE_DIR"], exist_ok=True)

    missing = []
    for pkg in ("huggingface_hub", "safetensors", "scipy"):
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        if shutil.which("uv") is None:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
        subprocess.run(["uv", "pip", "install", "-q", "--system", *missing], check=True)

    if os.path.exists("/content/rclone.conf"):
        rc_dst = Path("/root/.config/rclone/rclone.conf")
        rc_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move("/content/rclone.conf", rc_dst)
        os.chmod(rc_dst, 0o600)

    if shutil.which("rclone") is None:
        print("Installing rclone...", flush=True)
        subprocess.run(
            "curl -fsSL https://rclone.org/install.sh | bash",
            shell=True,
            check=True,
        )


_bootstrap()

import torch  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from safetensors import safe_open  # noqa: E402

if "/content" not in sys.path:
    sys.path.insert(0, "/content")

from squish import (  # noqa: E402
    AllocationUnit,
    SquishLinear,
    load_safetensors,
    measure_safetensors_bpw,
    save_safetensors,
    solve_global_allocation,
)
from squish.moe_quant import classify_qwen4_key, quantize_fused_moe_tensor  # noqa: E402


def _largest_pow2_divisor(n: int, cap: int = 512) -> int:
    b = cap
    while b >= 64:
        if n % b == 0:
            return b
        b //= 2
    return 0


def _probe_transformers_qwen4() -> dict:
    info = {}
    try:
        import transformers

        info["transformers_version"] = transformers.__version__
        info["has_qwen4_cls"] = hasattr(transformers, "Qwen4MoeForConditionalGeneration")
    except Exception as exc:
        info["transformers_error"] = str(exc)
    return info


def main() -> None:
    t_total = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB", flush=True)

    # Verify rclone Google Drive access immediately (fail-fast before downloading shards)
    rclone_check = subprocess.run(["rclone", "lsd", "gdrive:"], capture_output=True, text=True)
    if rclone_check.returncode != 0:
        raise RuntimeError(f"rclone gdrive: auth check failed:\n{rclone_check.stderr}")
    print("rclone gdrive: verified.", flush=True)

    tf_probe = _probe_transformers_qwen4()
    print("Transformers probe:", tf_probe, flush=True)

    repo_id = "Qwen/Qwen4-35B-A3B"
    idx_path = hf_hub_download(repo_id=repo_id, filename="model.safetensors.index.json")
    wm = json.loads(Path(idx_path).read_text())["weight_map"]

    layer0_keys = sorted(k for k in wm if k.startswith("model.language_model.layers.0."))
    shards_needed = sorted({wm[k] for k in layer0_keys})
    print(f"Layer 0 keys: {len(layer0_keys)} across {len(shards_needed)} shards: {shards_needed}", flush=True)

    # Download only Layer 0 shards to local NVMe /content/hf_cache
    shard_paths = {}
    for sh in shards_needed:
        t_dl = time.time()
        shard_paths[sh] = hf_hub_download(repo_id=repo_id, filename=sh)
        print(f"  Downloaded {sh} in {time.time() - t_dl:.1f}s", flush=True)

    # Load Layer 0 tensors from shards
    l0_tensors: dict[str, torch.Tensor] = {}
    for k in layer0_keys:
        with safe_open(shard_paths[wm[k]], framework="pt", device="cpu") as f:
            l0_tensors[k] = f.get_tensor(k)

    # Solve Layer 0 Heterosynaptic LP Allocation for target ~2.65 BPW (SweetSpot dry-run)
    # Using synthetic proxy Zipfian curvature for Stage 2.1 dry-run (real H_rot collected in Stage 2.2)
    lp_units: list[AllocationUnit] = []
    mode_bpw = {"st34": 1.375, "q2_lm": 2.25, "q25_pair": 2.75, "q3_lm": 3.25}
    mode_err = {"st34": 0.28, "q2_lm": 0.11, "q25_pair": 0.055, "q3_lm": 0.032}

    num_experts = 256
    for e in range(num_experts):
        imp = 1.0 / ((e + 1) ** 0.75)
        e_params = int(l0_tensors["model.language_model.layers.0.mlp.experts.gate_up_proj"][e].numel()) + int(
            l0_tensors["model.language_model.layers.0.mlp.experts.down_proj"][e].numel()
        )
        lp_units.append(
            AllocationUnit(
                name=f"expert.{e}",
                num_params=e_params,
                distortions={m: imp * err for m, err in mode_err.items()},
                costs_bits={m: b * e_params for m, b in mode_bpw.items()},
            )
        )
    alloc = solve_global_allocation(lp_units, target_avg_bpw=2.65)
    expert_modes = [alloc.chosen_modes[f"expert.{e}"] for e in range(num_experts)]
    print(f"LP Layer 0 MoE allocation -> {alloc.mode_counts} (target 2.65, LP={alloc.achieved_bpw:.4f})", flush=True)

    # Quantize Layer 0 on GPU
    t_quant = time.time()
    out_tensors: dict[str, torch.Tensor] = {}
    out_meta: dict[str, str] = {}
    total_layer0_params = 0
    moe_stats = {}

    for k, raw in l0_tensors.items():
        tier = classify_qwen4_key(k)
        total_layer0_params += int(raw.numel())
        if tier == "moe_expert":
            t_m, m_m, stats = quantize_fused_moe_tensor(
                raw,
                expert_modes=expert_modes,
                prefix=k,
                fwht_block_size=512,
                fwht_seed=0,
                device=device,
                expert_batch_size=16,
            )
            out_tensors.update(t_m)
            out_meta.update(m_m)
            moe_stats[k] = stats
            print(f"  Quantized MoE {k}: {stats['effective_bpw']:.4f} BPW", flush=True)
        elif tier in ("deltanet", "qsa", "shared_expert") and raw.ndim == 2 and min(raw.shape) >= 256:
            mode = "q3_lm" if tier in ("qsa", "shared_expert") else "q25_pair"
            blk = _largest_pow2_divisor(raw.shape[-1], cap=512)
            sq = SquishLinear.from_linear(
                raw.to(device),
                mode=mode,
                fwht_block_size=blk,
                fwht_seed=0,
            )
            t_s, m_s = sq.to_state_tensors(k)
            out_tensors.update({tk: tv.cpu() for tk, tv in t_s.items()})
            out_meta.update(m_s)
        else:
            out_tensors[k] = raw.cpu()

    if device == "cuda":
        torch.cuda.synchronize()
        subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,utilization.gpu", "--format=csv,noheader"],
            check=False,
        )
    quant_elapsed = time.time() - t_quant

    out_dir = Path("/content/out")
    out_dir.mkdir(parents=True, exist_ok=True)
    st_path = out_dir / "layer_00.safetensors"
    save_safetensors(out_tensors, st_path, metadata=out_meta)
    disk_bytes = st_path.stat().st_size
    disk_bpw = measure_safetensors_bpw(st_path, total_layer0_params)

    # Round-trip reload verification
    rt_tensors, rt_meta = load_safetensors(st_path)
    assert len(rt_tensors) == len(out_tensors)
    assert len(rt_meta) == len(out_meta)

    # Upload to Google Drive via rclone & verify remote size
    t_up = time.time()
    subprocess.run(["rclone", "mkdir", "gdrive:squish_v2/dryrun"], check=True)
    subprocess.run(["rclone", "copy", str(st_path), "gdrive:squish_v2/dryrun/", "--progress"], check=True)
    up_elapsed = time.time() - t_up

    report = {
        "repo_id": repo_id,
        "transformers_probe": tf_probe,
        "layer0_total_params": total_layer0_params,
        "layer0_disk_bytes": disk_bytes,
        "layer0_disk_mb": round(disk_bytes / (1024 * 1024), 2),
        "layer0_effective_bpw": round(disk_bpw, 4),
        "moe_allocation_counts": alloc.mode_counts,
        "moe_stats": moe_stats,
        "quant_seconds": round(quant_elapsed, 2),
        "projected_40_layers_quant_min": round((quant_elapsed * 40.0) / 60.0, 2),
        "rclone_upload_seconds": round(up_elapsed, 2),
        "rclone_upload_mbps": round((disk_bytes / (1024 * 1024)) / max(up_elapsed, 1e-3), 2),
        "total_wall_seconds": round(time.time() - t_total, 2),
    }

    rep_path = out_dir / "stage2_dryrun_report.json"
    rep_path.write_text(json.dumps(report, indent=2))
    subprocess.run(["rclone", "copy", str(rep_path), "gdrive:squish_v2/dryrun/"], check=True)
    ls_out = subprocess.run(["rclone", "ls", "gdrive:squish_v2/dryrun/"], capture_output=True, text=True, check=True)
    print("Remote gdrive:squish_v2/dryrun/:\n" + ls_out.stdout, flush=True)
    shutil.copy2(rep_path, "/content/stage2_dryrun_report.json")

    shutil.rmtree("/content/hf_cache", ignore_errors=True)
    shutil.rmtree("/content/out", ignore_errors=True)
    print("Dry-run report:\n" + json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
