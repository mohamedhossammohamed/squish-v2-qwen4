"""Stage 2.2: Resumable Single-Pass Streaming Calibration & Dual-Regime Quantization
for Qwen/Qwen4-35B-A3B on Colab (L4/T4) -> Google Drive via rclone.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import gc
import json
import os
from pathlib import Path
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
    dequantize_tensor,
    quantize_tensor,
    rotate_activation_in,
    rotate_weight_in,
    save_safetensors,
    solve_global_allocation,
)
from squish.moe_quant import classify_qwen4_key, quantize_fused_moe_tensor  # noqa: E402


REPO_ID = "Qwen/Qwen4-35B-A3B"
DRIVE_BASE = "gdrive:squish_v2/checkpoints"
VARIANTS = {
    "sweetspot": {"target_moe_bpw": 2.65, "qsa_mode": "q3_lm", "delta_mode": "q25_pair", "shared_mode": "q3_lm", "eora_rank": 8},
    "ultra": {"target_moe_bpw": 2.15, "qsa_mode": "q3_lm", "delta_mode": "q25_pair", "shared_mode": "q3_lm", "eora_rank": 8},
}


def _rclone_lsf(remote_dir: str) -> set[str]:
    res = subprocess.run(["rclone", "lsf", remote_dir], capture_output=True, text=True)
    if res.returncode != 0:
        return set()
    return {line.strip().rstrip("/") for line in res.stdout.splitlines() if line.strip()}


def _upload_and_cleanup(local_path: Path, remote_dir: str) -> tuple[str, int]:
    subprocess.run(["rclone", "mkdir", remote_dir], check=True)
    subprocess.run(["rclone", "copy", str(local_path), remote_dir], check=True)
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


def _build_calibration_tokens(tokenizer, n_seqs: int = 32, seq_len: int = 256) -> torch.Tensor:
    """Build disjoint multi-domain calibration sequences (prose + math + code + reasoning)."""
    texts: list[str] = []
    try:
        from datasets import load_dataset

        # 1. General prose (wikitext-103 train, disjoint from test)
        ds_wt = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
        for row in ds_wt:
            t = row.get("text", "").strip()
            if len(t) > 300:
                texts.append(t)
            if len(texts) >= 12:
                break

        # 2. Math reasoning (gsm8k train, disjoint from AIME 2025/2026)
        ds_math = load_dataset("openai/gsm8k", "main", split="train", streaming=True)
        for row in ds_math:
            texts.append(f"Question: {row['question']}\nSolution: {row['answer']}")
            if len(texts) >= 22:
                break

        # 3. Code (mbpp train, disjoint from LiveCodeBench)
        ds_code = load_dataset("google-research-datasets/mbpp", split="train", streaming=True)
        for row in ds_code:
            texts.append(f"# {row['text']}\n{row['code']}")
            if len(texts) >= n_seqs:
                break
    except Exception as exc:
        print(f"Dataset stream fallback triggered ({exc}); supplementing synthetic domain corpus.", flush=True)

    fallback_bank = [
        "Let p be a prime and consider the modular recurrence a_{n+1} = (a_n^2 + c) mod p. Prove convergence of orbits.",
        "def binary_search_rotated(nums: list[int], target: int) -> int:\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if nums[mid] == target: return mid\n        if nums[lo] <= nums[mid]:\n            if nums[lo] <= target < nums[mid]: hi = mid - 1\n            else: lo = mid + 1\n        else:\n            if nums[mid] < target <= nums[hi]: lo = mid + 1\n            else: hi = mid - 1\n    return -1",
        "In mammalian hippocampal CA1 pyramidal neurons, synaptic efficacy occupies ~26 discrete quantal states driven by CaMKII dodecameric autophosphorylation and astrocytic divisive gain control.",
        "System Prompt: Verify invariant properties across memory-mapped safetensors shards, checking 128-byte alignment and floating-point dynamic range.",
    ]
    while len(texts) < n_seqs:
        texts.append(fallback_bank[len(texts) % len(fallback_bank)] * 4)

    all_ids: list[torch.Tensor] = []
    for txt in texts[:n_seqs]:
        ids = tokenizer(txt, return_tensors="pt", truncation=True, max_length=seq_len)["input_ids"][0]
        if ids.numel() < seq_len:
            pad_id = tokenizer.eos_token_id or 0
            ids = torch.nn.functional.pad(ids, (0, seq_len - ids.numel()), value=pad_id)
        all_ids.append(ids[:seq_len])
    return torch.stack(all_ids, dim=0)  # (n_seqs, seq_len)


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


def _process_ple_and_engram(
    text_cfg,
    wm: dict[str, str],
    input_ids: torch.Tensor,
    cache_paths: dict[str, Path],
    pending_refs: dict[str, int],
    keep_shards: set[str],
    device: str,
    pool: ThreadPoolExecutor,
    upload_futures: list[Future],
    quantize_engram: bool = True,
) -> tuple[torch.Tensor, dict]:
    """Stream PLE shards 00001..00011 once: gather calibration rows + pack Engram-3B."""
    print("\n=== Phase 2.2A: Streaming PLE Shards -> Exact Calibration Lookup + Engram-Pack (3.125 BPW) ===", flush=True)
    with torch.device("meta"):
        ple_mod = Qwen4MoeTextNGramEmbedding(text_cfg, text_cfg.hidden_size, layer_idx=1, ple_layer_index=0)
    # Remove 81.9 GB meta embedding BEFORE materializing tiny 1D hash buffers on CPU (<1 KB)
    ple_mod.ngram_embedding = None
    ple_mod.register_buffer("layer_multipliers", torch.empty(ple_mod.ngram_size, dtype=torch.long))
    ple_mod.register_buffer("ngram_heads_vocab_sizes", torch.tensor(ple_mod.head_vocab_sizes, dtype=torch.long))
    ple_mod.register_buffer("ngram_heads_offsets", torch.tensor(ple_mod.head_offsets, dtype=torch.long))

    # Load exact layer_multipliers from checkpoint
    mult_key = "model.language_model.layers.1.ple.ple_embedding.layer_multipliers"
    if mult_key in wm:
        sp = _download_shard(wm[mult_key], cache_paths)
        with safe_open(sp, framework="pt", device="cpu") as f:
            ple_mod.layer_multipliers.copy_(f.get_tensor(mult_key).long())

    with torch.no_grad():
        # Compute ngram_ids identically to Qwen4MoeTextNGramEmbedding.forward
        ids_l = input_ids.long()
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
        ngram_ids = torch.cat(blocks, dim=-1)[:, -ids_l.shape[1] :]  # (B, L, 16)

    ple_keys = sorted(
        [k for k in wm if "ngram_embedding.shard_" in k],
        key=lambda k: int(k.split("shard_")[1].split(".")[0]),
    )
    rows_per_shard = 1250028
    B, L, H_ng = ngram_ids.shape
    flat_ids = ngram_ids.reshape(-1)
    cal_ple_out = torch.empty((flat_ids.numel(), 128), dtype=torch.bfloat16)

    remote_engram_dir = f"{DRIVE_BASE}/engram_pack_3b"
    existing_engram = _rclone_lsf(remote_engram_dir) if quantize_engram else set()
    engram_total_params = 0
    engram_total_bytes = 0
    out_dir = Path("/content/out/engram_pack_3b")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Group PLE keys by shard file so each file is downloaded once
    by_file: dict[str, list[str]] = {}
    for k in ple_keys:
        by_file.setdefault(wm[k], []).append(k)

    for sh_file in sorted(by_file.keys()):
        sp = _download_shard(sh_file, cache_paths)
        bundle_tensors: dict[str, torch.Tensor] = {}
        bundle_meta: dict[str, str] = {}
        sh_idx_tag = sh_file.split("-")[1]  # e.g. '00001'
        out_name = f"engram_3b_{sh_idx_tag}.safetensors"

        with safe_open(sp, framework="pt", device="cpu") as f:
            for k in by_file[sh_file]:
                s_idx = int(k.split("shard_")[1].split(".")[0])
                lo = s_idx * rows_per_shard
                hi = lo + rows_per_shard
                mask = (flat_ids >= lo) & (flat_ids < hi)
                w_cpu = f.get_tensor(k)  # [1250028, 128] BF16
                if mask.any():
                    local_rows = (flat_ids[mask] - lo).long()
                    cal_ple_out[mask] = w_cpu[local_rows]

                if quantize_engram and out_name not in existing_engram:
                    engram_total_params += int(w_cpu.numel())
                    qt = quantize_tensor(w_cpu.to(device), mode="engram_3b", group_size=128)
                    bundle_tensors[f"{k}.qweight"] = qt.qweight.cpu()
                    bundle_tensors[f"{k}.scales"] = qt.scales.cpu()
                    bundle_meta[f"{k}.config"] = json.dumps({"mode": "engram_3b", "shape": list(w_cpu.shape), "group_size": 128})
                del w_cpu

        if quantize_engram and bundle_tensors and out_name not in existing_engram:
            out_p = out_dir / out_name
            save_safetensors(bundle_tensors, out_p, metadata=bundle_meta)
            engram_total_bytes += out_p.stat().st_size
            upload_futures.append(pool.submit(_upload_and_cleanup, out_p, remote_engram_dir))
            print(f"  [ENGRAM-3B] Queued {out_name}", flush=True)

        _drop_shard_if_done(sh_file, pending_refs, cache_paths, keep_shards)

    cal_ple_embeds = cal_ple_out.reshape(B, L, H_ng * 128)
    engram_stats = {
        "engram_params": engram_total_params,
        "engram_bytes": engram_total_bytes,
        "engram_bpw": round((engram_total_bytes * 8.0 / engram_total_params), 4) if engram_total_params else 0.0,
    }
    print(f"PLE calibration tensor ready: {tuple(cal_ple_embeds.shape)} | Engram stats: {engram_stats}", flush=True)
    return cal_ple_embeds, engram_stats


def _materialize_decoder_layer(
    text_cfg,
    layer_idx: int,
    layer_keys: list[str],
    wm: dict[str, str],
    cache_paths: dict[str, Path],
    device: str,
    cal_ple_embeds: torch.Tensor | None,
) -> tuple[Qwen4MoeTextDecoderLayer, dict[str, torch.Tensor]]:
    """Instantiate one Qwen4MoeTextDecoderLayer and load its BF16 tensors."""
    with torch.device("meta"):
        layer = Qwen4MoeTextDecoderLayer(text_cfg, layer_idx)
    # Neutralize 81.9 GB ngram_embedding BEFORE to_empty() so Layer 1 never OOMs GPU
    if layer.ple is not None:
        layer.ple.ple_embedding.ngram_embedding = torch.nn.Identity()
    # Materialize remaining non-checkpoint buffers (e.g. causal masks / ple buffers) on device in bfloat16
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
        # Keep only SSM time-decay / PLE multiplier params in float32; cast all Linear/Norm weights to bfloat16
        keep_fp32 = ("A_log" in sub) or ("dt_bias" in sub) or ("layer_multipliers" in sub)
        target_dtype = torch.float32 if keep_fp32 else torch.bfloat16
        sd[sub] = v.to(device=device, dtype=target_dtype)

    if layer.ple is not None:
        # Re-init PLE hash buffers on device and replace lookup with pre-gathered slice
        pe = layer.ple.ple_embedding
        pe.ngram_heads_vocab_sizes.copy_(torch.tensor(pe.head_vocab_sizes, dtype=torch.long, device=device))
        pe.ngram_heads_offsets.copy_(torch.tensor(pe.head_offsets, dtype=torch.long, device=device))

    missing, unexpected = layer.load_state_dict(sd, strict=False, assign=True)
    # Filter expected missing ngram_embedding.weight (handled via pre-gathered slice)
    real_missing = [m for m in missing if "ngram_embedding.weight" not in m]
    if real_missing:
        print(f"  [WARN] Layer {layer_idx} missing keys: {real_missing[:5]}", flush=True)
    layer.eval()
    return layer, raw_state


def _calibrate_layer_and_collect_stats(
    layer: Qwen4MoeTextDecoderLayer,
    layer_idx: int,
    hidden_states: torch.Tensor,
    pos_emb: tuple[torch.Tensor, torch.Tensor],
    attn_mask: torch.Tensor | None,
    conv_mask: torch.Tensor | None,
    input_ids: torch.Tensor,
    cal_ple_embeds: torch.Tensor | None,
    device: str,
) -> tuple[torch.Tensor, dict]:
    """Run calibration micro-batches through `layer` and capture H_rot + routing frequencies."""
    n_seqs = hidden_states.shape[0]
    mb = 8
    num_experts = layer.mlp.experts.num_experts
    expert_counts = torch.zeros(num_experts, dtype=torch.float32, device=device)

    # First quick router pass on layer input after attn+mlp_hc? Wait: capture inside hooks in 1 forward pass!
    proj_cov: dict[str, torch.Tensor] = {}
    proj_tokens: dict[str, int] = {}

    def _make_cov_hook(name: str, blk_sz: int):
        def _hook(_mod, inp, _out):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
            x_rot = rotate_activation_in(x, block_size=blk_sz, seed=0) if blk_sz > 0 else x
            cov = x_rot.T @ x_rot
            if name not in proj_cov:
                proj_cov[name] = cov
                proj_tokens[name] = x.shape[0]
            else:
                proj_cov[name] = proj_cov[name] + cov
                proj_tokens[name] += x.shape[0]
        return _hook

    hooks = []
    # Attach hooks to QSA / DeltaNet / Shared Expert linear layers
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

    # Hook MoE experts input & routing
    in_dim_gu = layer.mlp.experts.hidden_dim
    in_dim_dn = layer.mlp.experts.intermediate_dim
    h_diag_gu = torch.zeros((num_experts, in_dim_gu), dtype=torch.float32, device=device)
    h_diag_dn = torch.zeros((num_experts, in_dim_dn), dtype=torch.float32, device=device)
    # Track full H_rot for down_proj (512x512 = 1MB each, 256MB total) + buffer top-24 gate_up later
    h_full_dn = torch.zeros((num_experts, in_dim_dn, in_dim_dn), dtype=torch.float32, device=device)

    orig_experts_fwd = layer.mlp.experts.forward

    def _patched_experts_fwd(hs_flat: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
            for e_t in expert_hit:
                e_id = int(e_t[0].item())
                if e_id >= num_experts:
                    continue
                _, tok_idx = torch.where(expert_mask[e_id])
                expert_counts[e_id] += tok_idx.numel()
                x_e = hs_flat[tok_idx].float()
                x_e_rot = rotate_activation_in(x_e, block_size=_largest_pow2_divisor(in_dim_gu), seed=0)
                h_diag_gu[e_id] += (x_e_rot * x_e_rot).sum(dim=0)

                # Compute intermediate activations for down_proj H_rot
                gate, up = torch.nn.functional.linear(hs_flat[tok_idx], layer.mlp.experts.gate_up_proj[e_id]).chunk(2, dim=-1)
                interm = (layer.mlp.experts.act_fn(gate) * up).float()
                interm_rot = rotate_activation_in(interm, block_size=_largest_pow2_divisor(in_dim_dn), seed=0)
                h_diag_dn[e_id] += (interm_rot * interm_rot).sum(dim=0)
                h_full_dn[e_id] += interm_rot.T @ interm_rot
        return orig_experts_fwd(hs_flat, top_k_index, top_k_weights)

    layer.mlp.experts.forward = _patched_experts_fwd

    # Patch PLE embedding lookup on layer 1 if active
    if layer.ple is not None and cal_ple_embeds is not None:
        mb_slice_holder = [0, 0]

        def _patched_ple_emb(ids_in, cache=None, **kwargs):
            s0, s1 = mb_slice_holder
            return cal_ple_embeds[s0:s1].to(device=ids_in.device, dtype=torch.bfloat16)

        layer.ple.ple_embedding.forward = _patched_ple_emb

    next_hidden_chunks = []
    with torch.no_grad():
        for s0 in range(0, n_seqs, mb):
            s1 = min(s0 + mb, n_seqs)
            if layer.ple is not None and cal_ple_embeds is not None:
                mb_slice_holder[0], mb_slice_holder[1] = s0, s1
            hs_mb = hidden_states[s0:s1].to(device=device, dtype=torch.bfloat16)
            pe_mb = (pos_emb[0][s0:s1].to(device), pos_emb[1][s0:s1].to(device))
            am_mb = attn_mask[s0:s1].to(device) if attn_mask is not None else None
            cm_mb = conv_mask[s0:s1].to(device) if conv_mask is not None else None
            ids_mb = input_ids[s0:s1].to(device)
            out_mb = layer(
                hs_mb,
                position_embeddings=pe_mb,
                attention_mask=am_mb,
                conv_mask=cm_mb,
                cache=None,
                ple_input_ids=ids_mb,
            )
            next_hidden_chunks.append(out_mb.cpu())

    for hk in hooks:
        hk.remove()
    layer.mlp.experts.forward = orig_experts_fwd

    # Normalize covariances
    for name in list(proj_cov.keys()):
        proj_cov[name] = proj_cov[name] / max(proj_tokens[name], 1)

    for e_id in range(num_experts):
        c = max(float(expert_counts[e_id].item()), 1.0)
        h_diag_gu[e_id] /= c
        h_diag_dn[e_id] /= c
        h_full_dn[e_id] /= c

    stats = {
        "proj_cov": proj_cov,
        "expert_counts": expert_counts.cpu(),
        "h_diag_gu": h_diag_gu.cpu(),
        "h_diag_dn": h_diag_dn.cpu(),
        "h_full_dn": h_full_dn.cpu(),
    }
    return torch.cat(next_hidden_chunks, dim=0), stats


def main() -> None:
    t_start = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB", flush=True)

    if subprocess.run(["rclone", "lsd", "gdrive:"], capture_output=True).returncode != 0:
        raise RuntimeError("rclone gdrive: authentication failed.")

    cfg = AutoConfig.from_pretrained(REPO_ID, trust_remote_code=True)
    text_cfg = cfg.text_config
    tokenizer = AutoTokenizer.from_pretrained(REPO_ID, trust_remote_code=True)
    idx_path = Path(hf_hub_download(repo_id=REPO_ID, filename="model.safetensors.index.json"))
    wm: dict[str, str] = json.loads(idx_path.read_text())["weight_map"]

    # Reference counts per shard to safely delete raw BF16 shards once consumed
    keep_shards = {"model-00031-of-00033.safetensors", "model-00032-of-00033.safetensors", "model-00033-of-00033.safetensors"}
    shard_groups: dict[str, set[str]] = {}
    for k, sh in wm.items():
        if "ngram_embedding.shard_" in k:
            shard_groups.setdefault(sh, set()).add("ple")
        elif k.startswith("model.language_model.layers."):
            lid = int(k.split(".")[3])
            shard_groups.setdefault(sh, set()).add(f"layer.{lid}")
    pending_refs = {sh: len(tags) for sh, tags in shard_groups.items()}
    cache_paths: dict[str, Path] = {}

    pool = ThreadPoolExecutor(max_workers=2)
    upload_futures: list[Future] = []

    input_ids_p = Path("/content/cal_input_ids.pt")
    ple_embeds_p = Path("/content/cal_ple_embeds.pt")
    cal_remote = "gdrive:squish_v2/cal_stats"
    existing_cal = _rclone_lsf(cal_remote)
    if "cal_input_ids.pt" in existing_cal and "cal_ple_embeds.pt" in existing_cal:
        print("Restoring cached calibration input_ids + cal_ple_embeds from Drive...", flush=True)
        subprocess.run(["rclone", "copy", f"{cal_remote}/cal_input_ids.pt", "/content/"], check=True)
        subprocess.run(["rclone", "copy", f"{cal_remote}/cal_ple_embeds.pt", "/content/"], check=True)
        input_ids = torch.load(input_ids_p, map_location="cpu")
        cal_ple_embeds = torch.load(ple_embeds_p, map_location="cpu")
        engram_stats = {"engram_params": 20480458752, "engram_bytes": 0, "engram_bpw": 3.125, "resumed": True}
    else:
        input_ids = _build_calibration_tokens(tokenizer, n_seqs=32, seq_len=256)
        cal_ple_embeds, engram_stats = _process_ple_and_engram(
            text_cfg, wm, input_ids, cache_paths, pending_refs, keep_shards, device, pool, upload_futures, quantize_engram=True
        )
        torch.save(input_ids, input_ids_p)
        torch.save(cal_ple_embeds, ple_embeds_p)
        subprocess.run(["rclone", "mkdir", cal_remote], check=True)
        subprocess.run(["rclone", "copy", str(input_ids_p), cal_remote], check=True)
        subprocess.run(["rclone", "copy", str(ple_embeds_p), cal_remote], check=True)

    # Download core global shards (31, 32, 33)
    for sh in sorted(keep_shards):
        _download_shard(sh, cache_paths)

    # Embed calibration tokens & compute RoPE + masks
    emb_key = "model.language_model.embed_tokens.weight"
    with safe_open(cache_paths[wm[emb_key]], framework="pt", device="cpu") as f:
        emb_w = f.get_tensor(emb_key).to(dtype=torch.bfloat16)
    hidden_states = torch.nn.functional.embedding(input_ids, emb_w)
    del emb_w

    rotary = Qwen4MoeTextRotaryEmbedding(config=text_cfg).to(device)
    pos_ids = torch.arange(input_ids.shape[1], device=device).view(1, 1, -1).expand(3, input_ids.shape[0], -1)
    with torch.no_grad():
        pos_emb = rotary(hidden_states[:1].to(device), pos_ids)
        pos_emb = (pos_emb[0].cpu(), pos_emb[1].cpu())

    # Causal masks (all valid tokens, causal lower-triangular)
    mask_kwargs = {
        "config": text_cfg,
        "inputs_embeds": hidden_states,
        "attention_mask": None,
        "cache": None,
    }
    attn_mask = create_compression_mask(**mask_kwargs)
    conv_mask = create_recurrent_attention_mask(**mask_kwargs)
    hidden_states = hidden_states.repeat(1, 1, text_cfg.hc_count)  # (B, L, 4*2048)

    # Audit & telemetry accumulators per variant
    variant_bytes = {v: 0 for v in VARIANTS}
    variant_params = {v: 0 for v in VARIANTS}
    layer_audit = []
    existing_remote = {v: _rclone_lsf(f"{DRIVE_BASE}/{v}") for v in VARIANTS}

    num_layers = int(text_cfg.num_hidden_layers)
    for layer_idx in range(num_layers):
        t_l = time.time()
        layer_prefix = f"model.language_model.layers.{layer_idx}."
        layer_keys = sorted(k for k in wm if k.startswith(layer_prefix))
        layer_shards = sorted({wm[k] for k in layer_keys if "ngram_embedding.shard_" not in k})

        layer_mod, raw_state = _materialize_decoder_layer(
            text_cfg, layer_idx, layer_keys, wm, cache_paths, device, cal_ple_embeds if layer_idx == 1 else None
        )
        hidden_states, cal_stats = _calibrate_layer_and_collect_stats(
            layer_mod,
            layer_idx,
            hidden_states,
            pos_emb,
            attn_mask,
            conv_mask,
            input_ids,
            cal_ple_embeds if layer_idx == 1 else None,
            device,
        )
        del layer_mod
        if device == "cuda":
            torch.cuda.empty_cache()

        # Release PLE calibration slice immediately after Layer 1
        if layer_idx == 1:
            cal_ple_embeds = None

        counts = cal_stats["expert_counts"]  # (256,)
        h_diag_gu = cal_stats["h_diag_gu"]
        h_diag_dn = cal_stats["h_diag_dn"]
        h_full_dn = cal_stats["h_full_dn"]
        proj_cov = cal_stats["proj_cov"]

        # Layer-adaptive bit shift: protect boundary & QSA layers (+0.15), tighten mid linear layers
        is_boundary = layer_idx in (0, 1, num_layers - 2, num_layers - 1)
        is_qsa = text_cfg.layer_types[layer_idx] == "full_attention"
        layer_shift = 0.15 if is_boundary else (0.10 if is_qsa else -0.05)

        gu_key = f"{layer_prefix}mlp.experts.gate_up_proj"
        dn_key = f"{layer_prefix}mlp.experts.down_proj"
        gu_w = raw_state[gu_key]
        dn_w = raw_state[dn_key]

        # Precompute per-expert Hessian-weighted importance scores
        # Importance = (traffic_weight) * (Tr(H_diag * W^2))
        e_imp = []
        for e in range(text_cfg.num_experts):
            traffic = float(counts[e].item()) + 1.0  # Laplace smoothed so cold experts keep floor
            curv_gu = float((gu_w[e].float().pow(2) * h_diag_gu[e].unsqueeze(0)).mean().item())
            curv_dn = float((dn_w[e].float().pow(2) * h_diag_dn[e].unsqueeze(0)).mean().item())
            e_imp.append(traffic * (curv_gu + curv_dn))

        mode_bpw = {"st34": 1.375, "q2_lm": 2.25, "q25_pair": 2.75, "q3_lm": 3.25}
        mode_err = {"st34": 0.28, "q2_lm": 0.11, "q25_pair": 0.055, "q3_lm": 0.032}
        lp_units = []
        for e in range(text_cfg.num_experts):
            ep = int(gu_w[e].numel() + dn_w[e].numel())
            lp_units.append(
                AllocationUnit(
                    name=f"e.{e}",
                    num_params=ep,
                    distortions={m: e_imp[e] * err for m, err in mode_err.items()},
                    costs_bits={m: b * ep for m, b in mode_bpw.items()},
                )
            )

        # Top-16 highest-importance experts receive down_proj EoRA r=8
        top16_e = sorted(range(text_cfg.num_experts), key=lambda idx: e_imp[idx], reverse=True)[:16]
        eora_ranks_dn = {e: 8 for e in top16_e}
        h_rot_dn_dict = {e: h_full_dn[e].to(device) for e in top16_e}

        for v_name, v_cfg in VARIANTS.items():
            target_bpw = max(1.65, min(3.25, v_cfg["target_moe_bpw"] + layer_shift))
            alloc = solve_global_allocation(lp_units, target_avg_bpw=target_bpw)
            exp_modes = [alloc.chosen_modes[f"e.{e}"] for e in range(text_cfg.num_experts)]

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
                        fwht_seed=layer_idx * 100 + (1 if is_dn else 0),
                        H_rot_per_expert=h_rot_dn_dict if is_dn else None,
                        eora_ranks=eora_ranks_dn if is_dn else None,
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
                        fwht_block_size=blk,
                        fwht_seed=layer_idx * 100,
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
            upload_futures.append(pool.submit(_upload_and_cleanup, st_p, f"{DRIVE_BASE}/{v_name}"))
            # Backpressure: keep at most 2 in-flight uploads so T4 RAM/NVMe stay lean
            while len([f for f in upload_futures if not f.done()]) >= 2:
                time.sleep(0.5)

            if v_name == "sweetspot":
                layer_audit.append({
                    "layer": layer_idx,
                    "type": text_cfg.layer_types[layer_idx],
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
            f"[Layer {layer_idx:02d}/{num_layers-1}] {text_cfg.layer_types[layer_idx]:16s} | "
            f"{time.time()-t_l:.1f}s | SweetSpot={layer_audit[-1]['layer_bpw'] if layer_audit else 'cached'} BPW",
            flush=True,
        )

    # Save global non-layer tensors (embed_tokens, norm, hyper_connection_mixer, lm_head)
    global_keys = [
        k for k in wm
        if (k.startswith("model.language_model.") and not k.startswith("model.language_model.layers.")) or k == "lm_head.weight"
    ]
    global_t: dict[str, torch.Tensor] = {}
    global_params = 0
    for k in global_keys:
        with safe_open(cache_paths[wm[k]], framework="pt", device="cpu") as f:
            t = f.get_tensor(k)
            global_t[k] = t
            global_params += int(t.numel())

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
        save_safetensors(global_t, g_p, metadata={"variant": v_name})
        variant_bytes[v_name] += g_p.stat().st_size
        variant_params[v_name] += global_params
        upload_futures.append(pool.submit(_upload_and_cleanup, g_p, f"{DRIVE_BASE}/{v_name}"))

        manifest = {
            "repo_id": REPO_ID,
            "variant": v_name,
            "config": v_cfg,
            "total_backbone_params": variant_params[v_name],
            "total_disk_bytes": variant_bytes[v_name],
            "total_disk_gb": round(variant_bytes[v_name] / (1024**3), 3),
            "effective_bpw": round((variant_bytes[v_name] * 8.0) / max(variant_params[v_name], 1), 4),
            "engram_stats": engram_stats,
        }
        m_p = g_dir / "manifest.json"
        m_p.write_text(json.dumps(manifest, indent=2))
        upload_futures.append(pool.submit(_upload_and_cleanup, m_p, f"{DRIVE_BASE}/{v_name}"))
        for ap in aux_paths:
            cp = g_dir / ap.name
            shutil.copy2(ap, cp)
            upload_futures.append(pool.submit(_upload_and_cleanup, cp, f"{DRIVE_BASE}/{v_name}"))

    # Save audit + wait for all background rclone uploads
    audit_p = Path("/content/stage2_full_audit.json")
    audit_payload = {
        "elapsed_s": round(time.time() - t_start, 2),
        "variants": {
            v: {
                "params": variant_params[v],
                "bytes": variant_bytes[v],
                "gb": round(variant_bytes[v] / (1024**3), 3),
                "bpw": round((variant_bytes[v] * 8.0) / max(variant_params[v], 1), 4),
            }
            for v in VARIANTS
        },
        "engram_stats": engram_stats,
        "layer_audit": layer_audit,
    }
    audit_p.write_text(json.dumps(audit_payload, indent=2))
    subprocess.run(["rclone", "copy", str(audit_p), "gdrive:squish_v2/results/"], check=True)

    print(f"Waiting for {len(upload_futures)} background rclone uploads...", flush=True)
    for fut in upload_futures:
        fut.result()
    pool.shutdown(wait=True)

    shutil.rmtree("/content/hf_cache", ignore_errors=True)
    shutil.rmtree("/content/out", ignore_errors=True)
    print(f"Stage 2.2 COMPLETE in {time.time() - t_start:.1f}s!", flush=True)
    print(json.dumps(audit_payload["variants"], indent=2), flush=True)


if __name__ == "__main__":
    main()
