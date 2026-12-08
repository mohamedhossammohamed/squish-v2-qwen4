"""S.Q.U.I.S.H. v2 (v0.2 / Beta 2) Streaming Calibration & Quantization Pipeline.

Supports:
  --mode dryrun : Gate 1 (Layer 0 DeltaNet + Layer 3 QSA): builds/caches 32,768-tok packed
                  calibration corpus, verifies 4K VRAM safety with chunked SDPA, and
                  benchmarks EoRA damping (1e-2 vs 1e-3 vs 1e-4) on held-out activations.
  --mode full   : Gate 2 (Layers 0..39): streams Qwen/Qwen4-35B-A3B into v02_sweetspot,
                  v02_ultra, and v02_engram_pack_25b on Google Drive via rclone.
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import gc
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def _bootstrap() -> None:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["HF_HOME"] = "/content/hf_cache"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.makedirs(os.environ["HF_HOME"], exist_ok=True)


_bootstrap()

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from safetensors import safe_open  # noqa: E402
from transformers import AutoConfig, AutoTokenizer  # noqa: E402
from transformers.masking_utils import (  # noqa: E402
    create_compression_mask,
    create_recurrent_attention_mask,
)
from transformers.models.qwen4_moe.modeling_qwen4_moe import (  # noqa: E402
    Qwen4MoeTextDecoderLayer,
    Qwen4MoeTextNGramEmbedding,
    Qwen4MoeTextRotaryEmbedding,
)

if "/content" not in sys.path:
    sys.path.insert(0, "/content")

from squish import (  # noqa: E402
    AllocationUnit,
    SquishLinear,
    compute_eora,
    dequantize_tensor,
    quantize_tensor,
    rotate_activation_in,
    rotate_weight_in,
    save_safetensors,
    solve_global_allocation,
)
from squish.moe_quant import (  # noqa: E402
    classify_qwen4_key,
    fwht_seed_for_projection,
    is_qsa_layer_type,
    quantize_fused_moe_tensor,
)


REPO_ID = "Qwen/Qwen4-35B-A3B"
DRIVE_BASE = "gdrive:squish_v2"
CKPT_BASE = f"{DRIVE_BASE}/checkpoints"
CAL_REMOTE = f"{DRIVE_BASE}/cal_stats_v02"

VARIANTS = {
    "v02_sweetspot": {
        "target_moe_bpw": 2.72,
        "allow_st34": False,
        "qsa_mode": "q3_lm",
        "delta_mode": "q3_lm",
        "shared_mode": "q3_lm",
        "eora_rank": 8,
    },
    "v02_ultra": {
        "target_moe_bpw": 2.15,
        "allow_st34": True,
        "qsa_mode": "q3_lm",
        "delta_mode": "q3_lm",
        "shared_mode": "q3_lm",
        "eora_rank": 8,
    },
}

_ORIG_SDPA = F.scaled_dot_product_attention
_CHUNKED_SDPA_INSTALLED = False


def _install_chunked_sdpa(q_chunk: int = 512) -> None:
    """Prevent 4+ GiB O(L^2) attention materialization on T4/L4 at 2K-4K seq_len."""
    global _CHUNKED_SDPA_INSTALLED
    if _CHUNKED_SDPA_INSTALLED:
        return

    def _chunked_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs):
        L_q, L_k = query.shape[-2], key.shape[-2]
        if torch.is_grad_enabled() or L_q <= q_chunk or L_k <= q_chunk:
            return _ORIG_SDPA(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kwargs)
        chunks = []
        for t0 in range(0, L_q, q_chunk):
            t1 = min(t0 + q_chunk, L_q)
            q_c = query[:, :, t0:t1, :]
            if attn_mask is not None:
                m_c = attn_mask[..., t0:t1, :] if attn_mask.shape[-2] > 1 else attn_mask
                chunks.append(_ORIG_SDPA(q_c, key, value, attn_mask=m_c, dropout_p=dropout_p, is_causal=is_causal, **kwargs))
            elif is_causal and L_q == L_k:
                k_c = key[:, :, :t1, :]
                v_c = value[:, :, :t1, :]
                q_pos = torch.arange(t0, t1, device=query.device)[:, None]
                k_pos = torch.arange(t1, device=query.device)[None, :]
                m_c = (q_pos >= k_pos).unsqueeze(0).unsqueeze(0)
                chunks.append(_ORIG_SDPA(q_c, k_c, v_c, attn_mask=m_c, dropout_p=dropout_p, is_causal=False, **kwargs))
            else:
                chunks.append(_ORIG_SDPA(q_c, key, value, attn_mask=None, dropout_p=dropout_p, is_causal=False, **kwargs))
        return torch.cat(chunks, dim=-2)

    F.scaled_dot_product_attention = _chunked_sdpa
    _CHUNKED_SDPA_INSTALLED = True


RCLONE_FLAGS = ["--retries", "5", "--low-level-retries", "10", "--timeout", "60s", "--contimeout", "30s"]


def _rclone_lsf(remote_dir: str) -> set[str]:
    res = subprocess.run(["rclone", "lsf", *RCLONE_FLAGS, remote_dir], capture_output=True, text=True)
    if res.returncode != 0:
        return set()
    return {line.strip().rstrip("/") for line in res.stdout.splitlines() if line.strip()}


def _upload_and_cleanup(local_path: Path, remote_dir: str) -> tuple[str, int]:
    subprocess.run(["rclone", "mkdir", *RCLONE_FLAGS, remote_dir], check=True)
    subprocess.run(["rclone", "copy", *RCLONE_FLAGS, str(local_path), remote_dir], check=True)
    nbytes = local_path.stat().st_size
    local_path.unlink(missing_ok=True)
    return local_path.name, nbytes


def _largest_pow2_divisor(n: int, cap: int = 512) -> int:
    b = cap
    while b >= 64:
        if n % b == 0:
            return b
        b //= 2
    return 0


def _pack_stream_to_chunks(
    texts_iter,
    tokenizer,
    n_seqs: int,
    seq_len: int,
    source_name: str,
) -> torch.Tensor:
    """Contiguously pack tokenized documents into (n_seqs, seq_len) with ZERO EOS padding."""
    needed = n_seqs * seq_len
    sep_ids = tokenizer.encode("\n\n", add_special_tokens=False)
    buf: list[int] = []
    seen_hashes: set[int] = set()

    for txt in texts_iter:
        if not txt or len(txt.strip()) < 80:
            continue
        h = hash(txt[:256])
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        ids = tokenizer.encode(txt, add_special_tokens=False)
        if not ids:
            continue
        if buf:
            buf.extend(sep_ids)
        buf.extend(ids)
        if len(buf) >= needed:
            break

    if len(buf) < needed:
        raise RuntimeError(
            f"Calibration stream {source_name!r} exhausted early: got {len(buf)} tokens, needed {needed}. "
            "Silent fallbacks are prohibited."
        )
    arr = torch.tensor(buf[:needed], dtype=torch.long).reshape(n_seqs, seq_len)
    return arr


def _format_mot_messages(row: dict) -> str:
    msgs = row.get("messages") or []
    parts = []
    for m in msgs:
        role = m.get("role", "user")
        content = (m.get("content") or "").strip()
        if content:
            parts.append(f"{role.capitalize()}: {content}")
    return "\n\n".join(parts)


def _build_v02_calibration_buckets(tokenizer) -> list[dict]:
    """Build 32,768 packed calibration tokens (16x1024 + 4x4096) with ZERO padding & ZERO synthetic filler."""
    from datasets import load_dataset

    print("=== Building v0.2 32,768-token Packed Calibration Corpus (Ungated, Zero Padding) ===", flush=True)

    # 1. Reasoning Math CoT (3 x 1024)
    ds_math = load_dataset("open-r1/Mixture-of-Thoughts", "math", split="train", streaming=True)
    t_math = _pack_stream_to_chunks((_format_mot_messages(r) for r in ds_math), tokenizer, 3, 1024, "MoT/math")

    # 2. Reasoning Science CoT (3 x 1024)
    ds_sci = load_dataset("open-r1/Mixture-of-Thoughts", "science", split="train", streaming=True)
    t_sci = _pack_stream_to_chunks((_format_mot_messages(r) for r in ds_sci), tokenizer, 3, 1024, "MoT/science")

    # 3. Code CoT (3 x 1024)
    ds_code_mot = load_dataset("open-r1/Mixture-of-Thoughts", "code", split="train", streaming=True)
    t_code1 = _pack_stream_to_chunks((_format_mot_messages(r) for r in ds_code_mot), tokenizer, 3, 1024, "MoT/code")

    # 4. Multi-step Code Evol-Instruct (3 x 1024)
    ds_evol = load_dataset("nickrosh/Evol-Instruct-Code-80k-v1", split="train", streaming=True)
    t_code2 = _pack_stream_to_chunks(
        (f"Instruction: {r['instruction']}\n\nSolution:\n{r['output']}" for r in ds_evol),
        tokenizer,
        3,
        1024,
        "Evol-Instruct-Code",
    )

    # 5. General Prose FineWeb-Edu (4 x 1024)
    ds_fw_short = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    t_prose = _pack_stream_to_chunks(
        (r.get("text", "") for r in ds_fw_short if len(r.get("text", "")) > 800),
        tokenizer,
        4,
        1024,
        "FineWeb-Edu/1K",
    )

    bucket_1k = torch.cat([t_math, t_sci, t_code1, t_code2, t_prose], dim=0)  # (16, 1024)

    # 6. Real Long-Context 4K: FineWeb-Edu long docs (2 x 4096) + contiguous WikiText-103 (2 x 4096)
    ds_fw_long = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    t_long_fw = _pack_stream_to_chunks(
        (r.get("text", "") for r in ds_fw_long if len(r.get("text", "")) > 10000),
        tokenizer,
        2,
        4096,
        "FineWeb-Edu/4K",
    )

    ds_wt = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
    t_long_wt = _pack_stream_to_chunks(
        (r.get("text", "").strip() for r in ds_wt if len(r.get("text", "").strip()) > 200),
        tokenizer,
        2,
        4096,
        "WikiText-103/4K",
    )

    bucket_4k = torch.cat([t_long_fw, t_long_wt], dim=0)  # (4, 4096)

    eos_id = tokenizer.eos_token_id
    buckets = [
        {"name": "pack_1k", "seq_len": 1024, "mb": 2, "input_ids": bucket_1k},
        {"name": "pack_4k", "seq_len": 4096, "mb": 1, "input_ids": bucket_4k},
    ]
    total_toks = sum(int(b["input_ids"].numel()) for b in buckets)
    assert total_toks == 32768, f"Expected 32768 calibration tokens, got {total_toks}"
    if eos_id is not None:
        eos_frac = sum(int((b["input_ids"] == eos_id).sum().item()) for b in buckets) / total_toks
        assert eos_frac < 0.01, f"Unexpected EOS padding detected: {eos_frac:.4f}"
    print(f"Packed calibration ready: {total_toks} tokens (16x1024 + 4x4096), zero padding.", flush=True)
    return buckets


def _download_shard(shard_name: str, cache_paths: dict[str, Path]) -> Path:
    if shard_name not in cache_paths or not cache_paths[shard_name].exists():
        t0 = time.time()
        p = Path(hf_hub_download(repo_id=REPO_ID, filename=shard_name))
        cache_paths[shard_name] = p
        print(f"  [DL] {shard_name} ({time.time() - t0:.1f}s)", flush=True)
    return cache_paths[shard_name]


def _drop_shard_if_done(
    shard_name: str,
    pending_refs: dict[str, int],
    cache_paths: dict[str, Path],
    keep_shards: set[str],
) -> None:
    if shard_name in keep_shards:
        return
    pending_refs[shard_name] -= 1
    if pending_refs[shard_name] <= 0 and shard_name in cache_paths:
        p = cache_paths.pop(shard_name)
        try:
            real_p = p.resolve()
            p.unlink(missing_ok=True)
            if real_p != p and real_p.exists():
                real_p.unlink(missing_ok=True)
            print(f"  [DEL] Freed raw shard {shard_name}", flush=True)
        except Exception:
            pass


def _process_ple_and_engram_25b(
    text_cfg,
    wm: dict[str, str],
    buckets: list[dict],
    cache_paths: dict[str, Path],
    pending_refs: dict[str, int],
    keep_shards: set[str],
    device: str,
    pool: ThreadPoolExecutor,
    upload_futures: list[Future],
    quantize_engram_25b: bool = True,
) -> tuple[list[torch.Tensor], dict]:
    """Stream PLE shards 00001..00011 once: gather calibration rows + pack Engram-2.5B (2.625 BPW)."""
    print("\n=== Phase 2A: Streaming PLE Shards -> Exact Calibration Lookup + Engram-2.5B ===", flush=True)
    with torch.device("meta"):
        ple_mod = Qwen4MoeTextNGramEmbedding(text_cfg, text_cfg.hidden_size, layer_idx=1, ple_layer_index=0)
    ple_mod.ngram_embedding = None
    ple_mod.register_buffer("layer_multipliers", torch.empty(ple_mod.ngram_size, dtype=torch.long))
    ple_mod.register_buffer("ngram_heads_vocab_sizes", torch.tensor(ple_mod.head_vocab_sizes, dtype=torch.long))
    ple_mod.register_buffer("ngram_heads_offsets", torch.tensor(ple_mod.head_offsets, dtype=torch.long))

    mult_key = "model.language_model.layers.1.ple.ple_embedding.layer_multipliers"
    if mult_key in wm:
        sp = _download_shard(wm[mult_key], cache_paths)
        with safe_open(sp, framework="pt", device="cpu") as f:
            ple_mod.layer_multipliers.copy_(f.get_tensor(mult_key).long())

    bucket_ngrams: list[torch.Tensor] = []
    with torch.no_grad():
        for b in buckets:
            ids_l = b["input_ids"].long()
            prev_ctx = ids_l.new_full((ids_l.shape[0], ple_mod.context_len), ple_mod.eos_token_id)
            token_history = torch.cat([prev_ctx, ids_l], dim=-1)
            shifted = [ple_mod._shift_right_ignore_eos(token_history, s) for s in range(ple_mod.ngram_size)]
            blocks = []
            for ngram in range(2, ple_mod.ngram_size + 1):
                start_idx = (ngram - 2) * ple_mod.heads_per_ngram
                end_idx = start_idx + ple_mod.heads_per_ngram
                mixed = shifted[0] * ple_mod.layer_multipliers[0]
                for pos in range(1, ngram):
                    mixed = torch.bitwise_xor(mixed, shifted[pos] * ple_mod.layer_multipliers[pos])
                h_sizes = ple_mod.ngram_heads_vocab_sizes[start_idx:end_idx]
                h_offs = ple_mod.ngram_heads_offsets[start_idx:end_idx]
                n_ids = torch.remainder(mixed.unsqueeze(-1), h_sizes.view(1, 1, -1))
                blocks.append(n_ids + h_offs.view(1, 1, -1))
            bucket_ngrams.append(torch.cat(blocks, dim=-1)[:, -ids_l.shape[1] :])  # (B, L, 16)

    flat_all = torch.cat([ng.reshape(-1) for ng in bucket_ngrams], dim=0)
    cal_ple_flat = torch.empty((flat_all.numel(), 128), dtype=torch.bfloat16)

    ple_keys = sorted(
        [k for k in wm if "ngram_embedding.shard_" in k],
        key=lambda k: int(k.split("shard_")[1].split(".")[0]),
    )
    rows_per_shard = 1250028
    remote_engram_25b = f"{CKPT_BASE}/v02_engram_pack_25b"
    existing_25b = _rclone_lsf(remote_engram_25b) if quantize_engram_25b else set()
    engram_params = 0
    engram_bytes = 0
    out_dir = Path("/content/out/v02_engram_pack_25b")
    out_dir.mkdir(parents=True, exist_ok=True)

    by_file: dict[str, list[str]] = {}
    for k in ple_keys:
        by_file.setdefault(wm[k], []).append(k)

    for sh_file in sorted(by_file.keys()):
        sp = _download_shard(sh_file, cache_paths)
        bundle_tensors: dict[str, torch.Tensor] = {}
        bundle_meta: dict[str, str] = {}
        sh_idx_tag = sh_file.split("-")[1]
        out_name = f"engram_25b_{sh_idx_tag}.safetensors"

        with safe_open(sp, framework="pt", device="cpu") as f:
            for k in by_file[sh_file]:
                s_idx = int(k.split("shard_")[1].split(".")[0])
                lo = s_idx * rows_per_shard
                hi = lo + rows_per_shard
                mask = (flat_all >= lo) & (flat_all < hi)
                w_cpu = f.get_tensor(k)
                if mask.any():
                    cal_ple_flat[mask] = w_cpu[(flat_all[mask] - lo).long()]

                if quantize_engram_25b and out_name not in existing_25b:
                    engram_params += int(w_cpu.numel())
                    # Quantize in chunks on GPU to keep VRAM bounded (<1.5 GB)
                    n_rows = w_cpu.shape[0]
                    qw_chunks, sc_chunks = [], []
                    chunk_rows = 262144
                    for r0 in range(0, n_rows, chunk_rows):
                        r1 = min(r0 + chunk_rows, n_rows)
                        qt_c = quantize_tensor(w_cpu[r0:r1].to(device), mode="q25_pair", group_size=128)
                        qw_chunks.append(qt_c.qweight.cpu())
                        sc_chunks.append(qt_c.scales.cpu())
                    bundle_tensors[f"{k}.qweight"] = torch.cat(qw_chunks, dim=0)
                    bundle_tensors[f"{k}.scales"] = torch.cat(sc_chunks, dim=0)
                    bundle_meta[f"{k}.config"] = json.dumps({"mode": "q25_pair", "shape": list(w_cpu.shape), "group_size": 128})
                del w_cpu

        if quantize_engram_25b and bundle_tensors and out_name not in existing_25b:
            out_p = out_dir / out_name
            save_safetensors(bundle_tensors, out_p, metadata=bundle_meta)
            engram_bytes += out_p.stat().st_size
            upload_futures.append(pool.submit(_upload_and_cleanup, out_p, remote_engram_25b))
            while len([f for f in upload_futures if not f.done()]) >= 2:
                time.sleep(0.5)
            print(f"  [ENGRAM-2.5B] Queued {out_name}", flush=True)

        _drop_shard_if_done(sh_file, pending_refs, cache_paths, keep_shards)

    bucket_ple_embeds: list[torch.Tensor] = []
    off = 0
    for ng in bucket_ngrams:
        B, L, H_ng = ng.shape
        cnt = B * L * H_ng
        bucket_ple_embeds.append(cal_ple_flat[off : off + cnt].reshape(B, L, H_ng * 128).clone())
        off += cnt
    del cal_ple_flat

    # Wait for any Engram-2.5B background uploads before proceeding
    for fut in list(upload_futures):
        fut.result()
    upload_futures.clear()

    engram_stats = {
        "engram_25b_params": engram_params,
        "engram_25b_bytes": engram_bytes,
        "engram_25b_bpw": round((engram_bytes * 8.0 / engram_params), 4) if engram_params else 2.625,
    }
    print(f"PLE v0.2 calibration tensors ready | Engram-2.5B stats: {engram_stats}", flush=True)
    return bucket_ple_embeds, engram_stats


def _materialize_decoder_layer(
    text_cfg,
    layer_idx: int,
    layer_keys: list[str],
    wm: dict[str, str],
    cache_paths: dict[str, Path],
    device: str,
) -> tuple[Qwen4MoeTextDecoderLayer, dict[str, torch.Tensor]]:
    with torch.device("meta"):
        layer = Qwen4MoeTextDecoderLayer(text_cfg, layer_idx)
    if layer.ple is not None:
        layer.ple.ple_embedding.ngram_embedding = torch.nn.Identity()
    layer.to_empty(device=device)
    layer.to(dtype=torch.bfloat16)

    prefix = f"model.language_model.layers.{layer_idx}."
    raw_state: dict[str, torch.Tensor] = {}
    by_shard: dict[str, list[str]] = {}
    for k in layer_keys:
        if "ngram_embedding.shard_" in k:
            continue
        by_shard.setdefault(wm[k], []).append(k)

    for sh, keys in by_shard.items():
        sp = _download_shard(sh, cache_paths)
        with safe_open(sp, framework="pt", device="cpu") as f:
            for k in keys:
                raw_state[k] = f.get_tensor(k)

    sd = {}
    for k, v in raw_state.items():
        sub = k[len(prefix) :]
        keep_fp32 = ("A_log" in sub) or ("dt_bias" in sub) or ("layer_multipliers" in sub)
        sd[sub] = v.to(device=device, dtype=torch.float32 if keep_fp32 else torch.bfloat16)

    if layer.ple is not None:
        pe = layer.ple.ple_embedding
        pe.ngram_heads_vocab_sizes.copy_(torch.tensor(pe.head_vocab_sizes, dtype=torch.long, device=device))
        pe.ngram_heads_offsets.copy_(torch.tensor(pe.head_offsets, dtype=torch.long, device=device))

    layer.load_state_dict(sd, strict=False, assign=True)
    layer.eval()
    return layer, raw_state


def _calibrate_layer_buckets(
    layer: Qwen4MoeTextDecoderLayer,
    layer_idx: int,
    bucket_states: list[torch.Tensor],
    buckets: list[dict],
    rotary: Qwen4MoeTextRotaryEmbedding,
    text_cfg,
    bucket_ple_embeds: list[torch.Tensor] | None,
    device: str,
    collect_val_split: bool = False,
) -> tuple[list[torch.Tensor], dict]:
    """Run all calibration buckets through `layer` with ALIGNED fwht_seed for H_rot."""
    num_experts = layer.mlp.experts.num_experts
    seed_dense = fwht_seed_for_projection(layer_idx, "dense")
    seed_gu = fwht_seed_for_projection(layer_idx, "moe_gate_up")
    seed_dn = fwht_seed_for_projection(layer_idx, "moe_down")

    expert_counts = torch.zeros(num_experts, dtype=torch.float32, device=device)
    proj_cov: dict[str, torch.Tensor] = {}
    proj_tokens: dict[str, int] = {}
    val_proj_cov: dict[str, torch.Tensor] = {}
    val_proj_tokens: dict[str, int] = {}

    is_val_flag = [False]

    def _make_cov_hook(name: str, blk_sz: int):
        def _hook(_mod, inp, _out):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
            x_rot = rotate_activation_in(x, block_size=blk_sz, seed=seed_dense) if blk_sz > 0 else x
            cov = x_rot.T @ x_rot
            if collect_val_split and is_val_flag[0]:
                val_proj_cov[name] = val_proj_cov[name] + cov if name in val_proj_cov else cov
                val_proj_tokens[name] = val_proj_tokens.get(name, 0) + x.shape[0]
            else:
                proj_cov[name] = proj_cov[name] + cov if name in proj_cov else cov
                proj_tokens[name] = proj_tokens.get(name, 0) + x.shape[0]
        return _hook

    hooks = []
    if layer.layer_type == "linear_attention":
        for pname in ("in_proj_qkv", "in_proj_z", "out_proj"):
            mod = getattr(layer.linear_attn, pname)
            hooks.append(mod.register_forward_hook(_make_cov_hook(f"linear_attn.{pname}.weight", _largest_pow2_divisor(mod.in_features))))
    else:
        for pname in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(layer.self_attn, pname)
            hooks.append(mod.register_forward_hook(_make_cov_hook(f"self_attn.{pname}.weight", _largest_pow2_divisor(mod.in_features))))

    for pname in ("gate_proj", "up_proj", "down_proj"):
        mod = getattr(layer.mlp.shared_expert, pname)
        hooks.append(mod.register_forward_hook(_make_cov_hook(f"mlp.shared_expert.{pname}.weight", _largest_pow2_divisor(mod.in_features))))

    in_dim_gu = layer.mlp.experts.hidden_dim
    in_dim_dn = layer.mlp.experts.intermediate_dim
    blk_gu = _largest_pow2_divisor(in_dim_gu)
    blk_dn = _largest_pow2_divisor(in_dim_dn)

    h_diag_gu = torch.zeros((num_experts, in_dim_gu), dtype=torch.float32, device=device)
    h_diag_dn = torch.zeros((num_experts, in_dim_dn), dtype=torch.float32, device=device)
    h_full_dn = torch.zeros((num_experts, in_dim_dn, in_dim_dn), dtype=torch.float32, device=device)
    val_h_full_dn = torch.zeros((num_experts, in_dim_dn, in_dim_dn), dtype=torch.float32, device=device) if collect_val_split else None
    val_exp_counts = torch.zeros(num_experts, dtype=torch.float32, device=device) if collect_val_split else None

    orig_experts_fwd = layer.mlp.experts.forward

    def _patched_experts_fwd(hs_flat: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
            for e_t in expert_hit:
                e_id = int(e_t[0].item())
                if e_id >= num_experts:
                    continue
                _, tok_idx = torch.where(expert_mask[e_id])
                x_e = hs_flat[tok_idx].float()
                gate, up = F.linear(hs_flat[tok_idx], layer.mlp.experts.gate_up_proj[e_id]).chunk(2, dim=-1)
                interm = (layer.mlp.experts.act_fn(gate) * up).float()
                interm_rot = rotate_activation_in(interm, block_size=blk_dn, seed=seed_dn)

                if collect_val_split and is_val_flag[0]:
                    val_exp_counts[e_id] += tok_idx.numel()
                    val_h_full_dn[e_id] += interm_rot.T @ interm_rot
                else:
                    expert_counts[e_id] += tok_idx.numel()
                    x_e_rot = rotate_activation_in(x_e, block_size=blk_gu, seed=seed_gu)
                    h_diag_gu[e_id] += (x_e_rot * x_e_rot).sum(dim=0)
                    h_diag_dn[e_id] += (interm_rot * interm_rot).sum(dim=0)
                    h_full_dn[e_id] += interm_rot.T @ interm_rot
        return orig_experts_fwd(hs_flat, top_k_index, top_k_weights)

    layer.mlp.experts.forward = _patched_experts_fwd

    mb_ple_holder = [None]
    if layer.ple is not None and bucket_ple_embeds is not None:
        layer.ple.ple_embedding.forward = lambda *_a, **_kw: mb_ple_holder[0]

    next_bucket_states: list[torch.Tensor] = []
    with torch.no_grad():
        for b_idx, (b_cfg, hs_all) in enumerate(zip(buckets, bucket_states)):
            n_seqs = hs_all.shape[0]
            L = hs_all.shape[1]
            mb = int(b_cfg["mb"])
            ids_all = b_cfg["input_ids"]
            pos_ids_base = torch.arange(L, device=device).view(1, 1, -1)

            chunks = []
            for s0 in range(0, n_seqs, mb):
                s1 = min(s0 + mb, n_seqs)
                # Last 25% of sequences in each bucket act as held-out val when collect_val_split=True
                is_val_flag[0] = bool(collect_val_split and (s0 >= int(0.75 * n_seqs)))
                hs_mb = hs_all[s0:s1].to(device=device, dtype=torch.bfloat16)
                pos_ids = pos_ids_base.expand(3, s1 - s0, -1)
                pe_mb = rotary(hs_mb[:, :, : text_cfg.hidden_size], pos_ids)
                mk_kw = {
                    "config": text_cfg,
                    "inputs_embeds": hs_mb[:, :, : text_cfg.hidden_size],
                    "attention_mask": None,
                    "cache": None,
                }
                am_mb = create_compression_mask(**mk_kw)
                cm_mb = create_recurrent_attention_mask(**mk_kw)
                if layer.ple is not None and bucket_ple_embeds is not None:
                    mb_ple_holder[0] = bucket_ple_embeds[b_idx][s0:s1].to(device=device, dtype=torch.bfloat16)
                out_mb = layer(
                    hs_mb,
                    position_embeddings=pe_mb,
                    attention_mask=am_mb,
                    conv_mask=cm_mb,
                    cache=None,
                    ple_input_ids=ids_all[s0:s1].to(device),
                )
                chunks.append(out_mb.cpu())
                del hs_mb, pe_mb, am_mb, cm_mb, out_mb
            next_bucket_states.append(torch.cat(chunks, dim=0))

    for hk in hooks:
        hk.remove()
    layer.mlp.experts.forward = orig_experts_fwd

    for name in list(proj_cov.keys()):
        proj_cov[name] = proj_cov[name] / max(proj_tokens[name], 1)
    for name in list(val_proj_cov.keys()):
        val_proj_cov[name] = val_proj_cov[name] / max(val_proj_tokens[name], 1)

    for e_id in range(num_experts):
        c = max(float(expert_counts[e_id].item()), 1.0)
        h_diag_gu[e_id] /= c
        h_diag_dn[e_id] /= c
        h_full_dn[e_id] /= c
        if collect_val_split:
            vc = max(float(val_exp_counts[e_id].item()), 1.0)
            val_h_full_dn[e_id] /= vc

    stats = {
        "proj_cov": proj_cov,
        "expert_counts": expert_counts.cpu(),
        "h_diag_gu": h_diag_gu.cpu(),
        "h_diag_dn": h_diag_dn.cpu(),
        "h_full_dn": h_full_dn.cpu(),
        "val_proj_cov": val_proj_cov if collect_val_split else None,
        "val_h_full_dn": val_h_full_dn.cpu() if collect_val_split else None,
        "val_exp_counts": val_exp_counts.cpu() if collect_val_split else None,
    }
    return next_bucket_states, stats


def _benchmark_eora_damping_on_layer(
    layer_idx: int,
    layer_type: str,
    raw_state: dict[str, torch.Tensor],
    cal_stats: dict,
    device: str,
) -> dict:
    """Gate 1: Compare EoRA damping in (1e-2, 1e-3, 1e-4) vs rank=0 on held-out val covariance."""
    prefix = f"model.language_model.layers.{layer_idx}."
    seed_dense = fwht_seed_for_projection(layer_idx, "dense")
    seed_dn = fwht_seed_for_projection(layer_idx, "moe_down")

    results: dict = {"layer": layer_idx, "layer_type": layer_type, "is_qsa": is_qsa_layer_type(layer_type), "probes": []}

    # 1. Dense output projection (out_proj for DeltaNet, o_proj for QSA)
    dense_sub = "linear_attn.out_proj.weight" if layer_type == "linear_attention" else "self_attn.o_proj.weight"
    if dense_sub in cal_stats["proj_cov"] and dense_sub in cal_stats["val_proj_cov"]:
        w = raw_state[prefix + dense_sub].to(device=device, dtype=torch.float32)
        blk = _largest_pow2_divisor(w.shape[-1], cap=512)
        w_rot = rotate_weight_in(w, block_size=blk, seed=seed_dense) if blk > 0 else w
        w_hat = dequantize_tensor(quantize_tensor(w_rot, mode="q3_lm"))
        H_tr = cal_stats["proj_cov"][dense_sub].to(device)
        H_va = cal_stats["val_proj_cov"][dense_sub].to(device)

        ref_e = torch.trace(w_rot @ H_va @ w_rot.T).clamp(min=1e-12).item()
        base_err = math.sqrt(max(0.0, torch.trace((w_rot - w_hat) @ H_va @ (w_rot - w_hat).T).item()) / ref_e)
        row = {"name": dense_sub, "base_val_rel_err": round(base_err, 5), "by_damping": {}}
        for damp in (1e-2, 1e-3, 1e-4):
            eora = compute_eora(w_rot, w_hat, H_rot=H_tr, rank=8, damping=damp)
            diff = w_rot - (w_hat + eora.reconstruct())
            v_err = math.sqrt(max(0.0, torch.trace(diff @ H_va @ diff.T).item()) / ref_e)
            row["by_damping"][f"{damp:.0e}"] = round(v_err, 5)
        results["probes"].append(row)

    # 2. Top-4 MoE down_proj experts by held-out traffic
    dn_w = raw_state[prefix + "mlp.experts.down_proj"]
    val_cnt = cal_stats["val_exp_counts"]
    top_e = torch.topk(val_cnt, k=4).indices.tolist()
    for e_id in top_e:
        w = dn_w[e_id].to(device=device, dtype=torch.float32)
        w_rot = rotate_weight_in(w, block_size=512, seed=seed_dn)
        w_hat = dequantize_tensor(quantize_tensor(w_rot, mode="q3_lm"))
        H_tr = cal_stats["h_full_dn"][e_id].to(device)
        H_va = cal_stats["val_h_full_dn"][e_id].to(device)
        ref_e = torch.trace(w_rot @ H_va @ w_rot.T).clamp(min=1e-12).item()
        base_err = math.sqrt(max(0.0, torch.trace((w_rot - w_hat) @ H_va @ (w_rot - w_hat).T).item()) / ref_e)
        row = {"name": f"moe_down.e{e_id}", "val_tokens": int(val_cnt[e_id].item()), "base_val_rel_err": round(base_err, 5), "by_damping": {}}
        for damp in (1e-2, 1e-3, 1e-4):
            eora = compute_eora(w_rot, w_hat, H_rot=H_tr, rank=8, damping=damp)
            diff = w_rot - (w_hat + eora.reconstruct())
            v_err = math.sqrt(max(0.0, torch.trace(diff @ H_va @ diff.T).item()) / ref_e)
            row["by_damping"][f"{damp:.0e}"] = round(v_err, 5)
        results["probes"].append(row)

    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["dryrun", "full"], default="full")
    parser.add_argument("--eora-damping", type=float, default=1e-2)
    args = parser.parse_args()

    t_start = time.time()
    _install_chunked_sdpa(q_chunk=512)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB", flush=True)

    if subprocess.run(["rclone", "lsd", "gdrive:"], capture_output=True).returncode != 0:
        raise RuntimeError("rclone gdrive: authentication failed.")

    cfg = AutoConfig.from_pretrained(REPO_ID, trust_remote_code=True)
    text_cfg = cfg.text_config
    if getattr(text_cfg, "_attn_implementation", None) is None:
        text_cfg._attn_implementation = "sdpa"
    tokenizer = AutoTokenizer.from_pretrained(REPO_ID, trust_remote_code=True)
    idx_path = Path(hf_hub_download(repo_id=REPO_ID, filename="model.safetensors.index.json"))
    wm: dict[str, str] = json.loads(idx_path.read_text())["weight_map"]

    keep_shards = {"model-00031-of-00033.safetensors", "model-00032-of-00033.safetensors", "model-00033-of-00033.safetensors"}
    shard_groups: dict[str, set[str]] = {}
    for k, sh in wm.items():
        if "ngram_embedding.shard_" in k:
            shard_groups.setdefault(sh, set()).add("ple")
        elif k.startswith("model.language_model.layers."):
            shard_groups.setdefault(sh, set()).add(f"layer.{int(k.split('.')[3])}")
    pending_refs = {sh: len(tags) for sh, tags in shard_groups.items()}
    cache_paths: dict[str, Path] = {}

    pool = ThreadPoolExecutor(max_workers=2)
    upload_futures: list[Future] = []

    buckets_p = Path("/content/cal_v02_buckets.pt")
    ple_p = Path("/content/cal_v02_ple_embeds.pt")
    existing_cal = _rclone_lsf(CAL_REMOTE)
    existing_25b = _rclone_lsf(f"{CKPT_BASE}/v02_engram_pack_25b")
    need_engram_25b = len(existing_25b) < 11

    if "cal_v02_buckets.pt" in existing_cal and "cal_v02_ple_embeds.pt" in existing_cal and not need_engram_25b:
        print("Restoring cached v0.2 calibration buckets + PLE embeds from Drive...", flush=True)
        subprocess.run(["rclone", "copy", *RCLONE_FLAGS, f"{CAL_REMOTE}/cal_v02_buckets.pt", "/content/"], check=True)
        subprocess.run(["rclone", "copy", *RCLONE_FLAGS, f"{CAL_REMOTE}/cal_v02_ple_embeds.pt", "/content/"], check=True)
        buckets = torch.load(buckets_p, map_location="cpu")
        bucket_ple_embeds = torch.load(ple_p, map_location="cpu")
        engram_stats = {"engram_25b_params": 20480458752, "engram_25b_bpw": 2.625, "resumed": True}
    else:
        if "cal_v02_buckets.pt" in existing_cal:
            print("Restoring cached cal_v02_buckets.pt from Drive...", flush=True)
            subprocess.run(["rclone", "copy", *RCLONE_FLAGS, f"{CAL_REMOTE}/cal_v02_buckets.pt", "/content/"], check=True)
            buckets = torch.load(buckets_p, map_location="cpu")
        else:
            buckets = _build_v02_calibration_buckets(tokenizer)
            torch.save(buckets, buckets_p)
            subprocess.run(["rclone", "mkdir", *RCLONE_FLAGS, CAL_REMOTE], check=True)
            subprocess.run(["rclone", "copy", *RCLONE_FLAGS, str(buckets_p), CAL_REMOTE], check=True)

        bucket_ple_embeds, engram_stats = _process_ple_and_engram_25b(
            text_cfg,
            wm,
            buckets,
            cache_paths,
            pending_refs,
            keep_shards,
            device,
            pool,
            upload_futures,
            quantize_engram_25b=True,
        )
        print("Saving & uploading cal_v02_ple_embeds.pt to Drive...", flush=True)
        torch.save(bucket_ple_embeds, ple_p)
        subprocess.run(["rclone", "copy", *RCLONE_FLAGS, str(ple_p), CAL_REMOTE], check=True)
        print(f"Uploaded cal_v02_ple_embeds.pt ({ple_p.stat().st_size / (1024**2):.1f} MiB).", flush=True)

    for sh in sorted(keep_shards):
        _download_shard(sh, cache_paths)

    emb_key = "model.language_model.embed_tokens.weight"
    with safe_open(cache_paths[wm[emb_key]], framework="pt", device="cpu") as f:
        emb_w = f.get_tensor(emb_key).to(dtype=torch.bfloat16)
    bucket_states = [
        F.embedding(b["input_ids"], emb_w).repeat(1, 1, text_cfg.hc_count)
        for b in buckets
    ]
    del emb_w

    rotary = Qwen4MoeTextRotaryEmbedding(config=text_cfg).to(device)
    num_layers = int(text_cfg.num_hidden_layers)

    # ---- GATE 1 DRYRUN MODE (Layers 0..3, probing Layer 0 DeltaNet + Layer 3 QSA) ----
    if args.mode == "dryrun":
        dryrun_probes = []
        peak_vram_gb = 0.0
        for layer_idx in range(4):
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            layer_prefix = f"model.language_model.layers.{layer_idx}."
            layer_keys = sorted(k for k in wm if k.startswith(layer_prefix))
            layer_shards = sorted({wm[k] for k in layer_keys if "ngram_embedding.shard_" not in k})
            layer_mod, raw_state = _materialize_decoder_layer(text_cfg, layer_idx, layer_keys, wm, cache_paths, device)
            probe_this = layer_idx in (0, 3)
            bucket_states, cal_stats = _calibrate_layer_buckets(
                layer_mod,
                layer_idx,
                bucket_states,
                buckets,
                rotary,
                text_cfg,
                bucket_ple_embeds if layer_idx == 1 else None,
                device,
                collect_val_split=probe_this,
            )
            if device == "cuda":
                pk = torch.cuda.max_memory_allocated() / (1024**3)
                peak_vram_gb = max(peak_vram_gb, pk)
                print(f"[DryRun L{layer_idx:02d}] {text_cfg.layer_types[layer_idx]:17s} | peak VRAM={pk:.2f} GiB", flush=True)
            del layer_mod
            if device == "cuda":
                torch.cuda.empty_cache()

            if probe_this:
                rep = _benchmark_eora_damping_on_layer(
                    layer_idx, text_cfg.layer_types[layer_idx], raw_state, cal_stats, device
                )
                dryrun_probes.append(rep)
                print(json.dumps(rep, indent=2), flush=True)

            del raw_state, cal_stats
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
            for sh in layer_shards:
                _drop_shard_if_done(sh, pending_refs, cache_paths, keep_shards)

        out_rep = {
            "elapsed_s": round(time.time() - t_start, 2),
            "peak_vram_gb": round(peak_vram_gb, 3),
            "cal_tokens": sum(int(b["input_ids"].numel()) for b in buckets),
            "probes": dryrun_probes,
        }
        rep_p = Path("/content/v02_dryrun_report.json")
        rep_p.write_text(json.dumps(out_rep, indent=2))
        subprocess.run(["rclone", "mkdir", f"{DRIVE_BASE}/results"], check=True)
        subprocess.run(["rclone", "copy", str(rep_p), f"{DRIVE_BASE}/results"], check=True)
        print("Gate 1 DryRun complete & uploaded to Drive.", flush=True)
        return

    # ---- GATE 2 FULL 40-LAYER STREAMING QUANTIZATION ----
    variant_bytes = {v: 0 for v in VARIANTS}
    variant_params = {v: 0 for v in VARIANTS}
    layer_audit = []
    existing_remote = {v: _rclone_lsf(f"{CKPT_BASE}/{v}") for v in VARIANTS}
    eora_damping = float(args.eora_damping)
    print(f"=== Gate 2 Full 40-Layer Quantization (eora_damping={eora_damping:.0e}) ===", flush=True)

    for layer_idx in range(num_layers):
        t_l = time.time()
        layer_prefix = f"model.language_model.layers.{layer_idx}."
        layer_keys = sorted(k for k in wm if k.startswith(layer_prefix))
        layer_shards = sorted({wm[k] for k in layer_keys if "ngram_embedding.shard_" not in k})

        layer_mod, raw_state = _materialize_decoder_layer(text_cfg, layer_idx, layer_keys, wm, cache_paths, device)
        bucket_states, cal_stats = _calibrate_layer_buckets(
            layer_mod,
            layer_idx,
            bucket_states,
            buckets,
            rotary,
            text_cfg,
            bucket_ple_embeds if layer_idx == 1 else None,
            device,
            collect_val_split=False,
        )
        del layer_mod
        if device == "cuda":
            torch.cuda.empty_cache()
        if layer_idx == 1:
            bucket_ple_embeds = None

        counts = cal_stats["expert_counts"]
        h_diag_gu = cal_stats["h_diag_gu"]
        h_diag_dn = cal_stats["h_diag_dn"]
        h_full_dn = cal_stats["h_full_dn"]
        proj_cov = cal_stats["proj_cov"]

        seed_dense = fwht_seed_for_projection(layer_idx, "dense")
        seed_gu = fwht_seed_for_projection(layer_idx, "moe_gate_up")
        seed_dn = fwht_seed_for_projection(layer_idx, "moe_down")

        is_boundary = layer_idx in (0, 1, num_layers - 2, num_layers - 1)
        is_qsa = is_qsa_layer_type(text_cfg.layer_types[layer_idx])
        layer_shift = 0.15 if is_boundary else (0.10 if is_qsa else -0.05)

        gu_key = f"{layer_prefix}mlp.experts.gate_up_proj"
        dn_key = f"{layer_prefix}mlp.experts.down_proj"
        gu_w = raw_state[gu_key]
        dn_w = raw_state[dn_key]

        # Rotate gu_w / dn_w with MATCHING seeds before computing Hessian-weighted expert importance
        e_imp = []
        for e in range(text_cfg.num_experts):
            traffic = float(counts[e].item()) + 1.0
            gu_rot = rotate_weight_in(gu_w[e].to(device=device, dtype=torch.float32), block_size=512, seed=seed_gu)
            dn_rot = rotate_weight_in(dn_w[e].to(device=device, dtype=torch.float32), block_size=512, seed=seed_dn)
            curv_gu = float((gu_rot.pow(2) * h_diag_gu[e].to(device).unsqueeze(0)).mean().item())
            curv_dn = float((dn_rot.pow(2) * h_diag_dn[e].to(device).unsqueeze(0)).mean().item())
            e_imp.append(traffic * (curv_gu + curv_dn))

        mode_bpw_all = {"st34": 1.375, "q2_lm": 2.25, "q25_pair": 2.75, "q3_lm": 3.25}
        mode_err_all = {"st34": 0.28, "q2_lm": 0.11, "q25_pair": 0.055, "q3_lm": 0.032}

        top16_e = sorted(range(text_cfg.num_experts), key=lambda idx: e_imp[idx], reverse=True)[:16]
        eora_ranks_dn = {e: 8 for e in top16_e}
        h_rot_dn_dict = {e: h_full_dn[e].to(device) for e in top16_e}

        for v_name, v_cfg in VARIANTS.items():
            allowed = list(mode_bpw_all.keys()) if v_cfg["allow_st34"] else ["q2_lm", "q25_pair", "q3_lm"]
            lp_units = []
            for e in range(text_cfg.num_experts):
                ep = int(gu_w[e].numel() + dn_w[e].numel())
                lp_units.append(
                    AllocationUnit(
                        name=f"e.{e}",
                        num_params=ep,
                        distortions={m: e_imp[e] * mode_err_all[m] for m in allowed},
                        costs_bits={m: mode_bpw_all[m] * ep for m in allowed},
                    )
                )
            floor_bpw = 1.65 if v_cfg["allow_st34"] else 2.25
            target_bpw = max(floor_bpw, min(3.25, v_cfg["target_moe_bpw"] + layer_shift))
            alloc = solve_global_allocation(lp_units, target_avg_bpw=target_bpw)
            exp_modes = [alloc.chosen_modes[f"e.{e}"] for e in range(text_cfg.num_experts)]

            if v_name == "v02_sweetspot":
                assert alloc.mode_counts.get("st34", 0) == 0, "Invariant violated: st34 found in v02_sweetspot!"

            out_name = f"layer_{layer_idx:02d}.safetensors"
            if out_name in existing_remote[v_name]:
                continue

            out_t: dict[str, torch.Tensor] = {}
            out_m: dict[str, str] = {}
            l_params = 0

            for k, raw in raw_state.items():
                if "ngram_embedding.shard_" in k:
                    continue
                l_params += int(raw.numel())
                tier = classify_qwen4_key(k)
                sub_k = k[len(layer_prefix) :]

                if tier == "moe_expert":
                    is_dn = k.endswith("down_proj")
                    t_m, m_m, _ = quantize_fused_moe_tensor(
                        raw,
                        expert_modes=exp_modes,
                        prefix=k,
                        fwht_block_size=512,
                        fwht_seed=seed_dn if is_dn else seed_gu,
                        H_rot_per_expert=h_rot_dn_dict if is_dn else None,
                        h_diag_per_expert=h_diag_dn if is_dn else h_diag_gu,
                        eora_ranks=eora_ranks_dn if is_dn else None,
                        eora_damping=eora_damping,
                        device=device,
                        expert_batch_size=16,
                    )
                    out_t.update(t_m)
                    out_m.update(m_m)
                elif tier in ("qsa", "deltanet", "shared_expert") and raw.ndim == 2 and min(raw.shape) >= 256:
                    m_key = v_cfg["qsa_mode"] if tier == "qsa" else (v_cfg["shared_mode"] if tier == "shared_expert" else v_cfg["delta_mode"])
                    blk = _largest_pow2_divisor(raw.shape[-1], cap=512)
                    H_cov = proj_cov.get(sub_k)
                    r_use = v_cfg["eora_rank"] if H_cov is not None else 0
                    sq = SquishLinear.from_linear(
                        raw.to(device),
                        mode=m_key,
                        H_rot=H_cov.to(device) if H_cov is not None else None,
                        eora_rank=r_use,
                        eora_damping=eora_damping,
                        fwht_block_size=blk,
                        fwht_seed=seed_dense,
                    )
                    t_s, m_s = sq.to_state_tensors(k)
                    out_t.update({tk: tv.cpu() for tk, tv in t_s.items()})
                    out_m.update(m_s)
                else:
                    out_t[k] = raw.cpu()

            out_dir = Path(f"/content/out/{v_name}")
            out_dir.mkdir(parents=True, exist_ok=True)
            st_p = out_dir / out_name
            save_safetensors(out_t, st_p, metadata=out_m)
            sz = st_p.stat().st_size
            variant_bytes[v_name] += sz
            variant_params[v_name] += l_params
            upload_futures.append(pool.submit(_upload_and_cleanup, st_p, f"{CKPT_BASE}/{v_name}"))
            while len([f for f in upload_futures if not f.done()]) >= 2:
                time.sleep(0.5)

            if v_name == "v02_sweetspot":
                layer_audit.append({
                    "layer": layer_idx,
                    "type": text_cfg.layer_types[layer_idx],
                    "is_qsa": is_qsa,
                    "target_moe_bpw": round(target_bpw, 3),
                    "mode_counts": alloc.mode_counts,
                    "layer_mb": round(sz / (1024 * 1024), 2),
                    "layer_bpw": round((sz * 8.0) / max(l_params, 1), 4),
                })

        del raw_state, cal_stats, h_full_dn
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        for sh in layer_shards:
            _drop_shard_if_done(sh, pending_refs, cache_paths, keep_shards)

        print(
            f"[v0.2 Layer {layer_idx:02d}/{num_layers-1}] {text_cfg.layer_types[layer_idx]:17s} (QSA={is_qsa}) | "
            f"{time.time()-t_l:.1f}s | SweetSpot={layer_audit[-1]['layer_bpw'] if layer_audit else 'cached'} BPW",
            flush=True,
        )

    # Quantized global tensors: embed_tokens @ engram_4b (4.125 BPW) + lm_head @ int8_g128 (8.125 BPW)
    global_keys = [
        k for k in wm
        if (k.startswith("model.language_model.") and not k.startswith("model.language_model.layers.")) or k == "lm_head.weight"
    ]
    global_t: dict[str, torch.Tensor] = {}
    global_m: dict[str, str] = {"format": "squish_v02_globals"}
    global_params = 0

    for k in global_keys:
        with safe_open(cache_paths[wm[k]], framework="pt", device="cpu") as f:
            t = f.get_tensor(k)
        global_params += int(t.numel())
        if k == "model.language_model.embed_tokens.weight":
            qt = quantize_tensor(t.to(device), mode="engram_4b", group_size=128)
            global_t[f"{k}.qweight"] = qt.qweight.cpu()
            global_t[f"{k}.scales"] = qt.scales.cpu()
            global_m[f"{k}.config"] = json.dumps({"mode": "engram_4b", "shape": list(t.shape), "group_size": 128})
            del qt
        elif k == "lm_head.weight":
            qt = quantize_tensor(t.to(device), mode="int8_g128", group_size=128)
            global_t[f"{k}.qweight"] = qt.qweight.cpu()
            global_t[f"{k}.scales"] = qt.scales.cpu()
            global_m[f"{k}.config"] = json.dumps({"mode": "int8_g128", "shape": list(t.shape), "group_size": 128})
            del qt
        else:
            global_t[k] = t.cpu()
        del t
        if device == "cuda":
            torch.cuda.empty_cache()

    cfg_path = hf_hub_download(repo_id=REPO_ID, filename="config.json")
    tok_files = [
        "tokenizer_config.json",
        "tokenization_qwen4.py",
        "encoding_qwen4.py",
        "tiktoken.model",
        "qwen4_detector.py",
        "generation_config.json",
    ]
    aux_paths = [Path(cfg_path)]
    for tf in tok_files:
        try:
            aux_paths.append(Path(hf_hub_download(repo_id=REPO_ID, filename=tf)))
        except Exception:
            pass

    for v_name, v_cfg in VARIANTS.items():
        g_dir = Path(f"/content/out/{v_name}")
        g_dir.mkdir(parents=True, exist_ok=True)
        g_p = g_dir / "globals.safetensors"
        save_safetensors(global_t, g_p, metadata={**global_m, "variant": v_name})
        g_sz = g_p.stat().st_size
        variant_bytes[v_name] += g_sz
        variant_params[v_name] += global_params
        upload_futures.append(pool.submit(_upload_and_cleanup, g_p, f"{CKPT_BASE}/{v_name}"))

        # Note: if resumed from partial layers, compute exact total bytes from Drive after uploads finish
        for ap in aux_paths:
            cp = g_dir / ap.name
            shutil.copy2(ap, cp)
            upload_futures.append(pool.submit(_upload_and_cleanup, cp, f"{CKPT_BASE}/{v_name}"))

    for fut in upload_futures:
        fut.result()
    pool.shutdown(wait=True)

    # Measure exact serialized bytes on Drive for each variant (exact even on resume!)
    exact_variants: dict[str, dict] = {}
    for v_name, v_cfg in VARIANTS.items():
        res_sz = subprocess.run(["rclone", "size", "--json", f"{CKPT_BASE}/{v_name}"], capture_output=True, text=True, check=True)
        # Filter strictly .safetensors bytes for fair manifest comparison
        res_ls = subprocess.run(["rclone", "lsjson", f"{CKPT_BASE}/{v_name}"], capture_output=True, text=True, check=True)
        st_bytes = sum(int(item["Size"]) for item in json.loads(res_ls.stdout) if item["Name"].endswith(".safetensors"))
        tot_params = 35037607075
        manifest = {
            "repo_id": REPO_ID,
            "variant": v_name,
            "version": "v0.2",
            "config": {**v_cfg, "eora_damping": eora_damping},
            "total_backbone_params": tot_params,
            "total_disk_bytes": st_bytes,
            "total_disk_gb": round(st_bytes / (1024**3), 3),
            "effective_bpw": round((st_bytes * 8.0) / tot_params, 4),
            "engram_stats": engram_stats,
        }
        m_p = Path(f"/content/out/{v_name}/manifest.json")
        m_p.parent.mkdir(parents=True, exist_ok=True)
        m_p.write_text(json.dumps(manifest, indent=2))
        subprocess.run(["rclone", "copy", str(m_p), f"{CKPT_BASE}/{v_name}"], check=True)
        exact_variants[v_name] = {
            "params": tot_params,
            "bytes": st_bytes,
            "gb": manifest["total_disk_gb"],
            "bpw": manifest["effective_bpw"],
        }

    # Exact Engram-2.5B bytes
    res_e25 = subprocess.run(["rclone", "lsjson", f"{CKPT_BASE}/v02_engram_pack_25b"], capture_output=True, text=True, check=True)
    e25_bytes = sum(int(item["Size"]) for item in json.loads(res_e25.stdout) if item["Name"].endswith(".safetensors"))
    engram_stats["engram_25b_bytes"] = e25_bytes
    engram_stats["engram_25b_gb"] = round(e25_bytes / (1024**3), 3)

    audit_payload = {
        "version": "v0.2",
        "elapsed_s": round(time.time() - t_start, 2),
        "eora_damping": eora_damping,
        "variants": exact_variants,
        "engram_stats": engram_stats,
        "layer_audit": layer_audit,
    }
    audit_p = Path("/content/v02_stage2_audit.json")
    audit_p.write_text(json.dumps(audit_payload, indent=2))
    subprocess.run(["rclone", "mkdir", f"{DRIVE_BASE}/results"], check=True)
    subprocess.run(["rclone", "copy", str(audit_p), f"{DRIVE_BASE}/results"], check=True)
    print(f"=== v0.2 Stage 2 COMPLETE in {time.time()-t_start:.1f}s ===", flush=True)
    print(json.dumps(exact_variants, indent=2), flush=True)
    print(f"SweetSpot + Engram-3B (7.451 GiB) = {exact_variants['v02_sweetspot']['gb'] + 7.451:.3f} GiB (Gate < 19.811 GiB)", flush=True)


if __name__ == "__main__":
    main()
