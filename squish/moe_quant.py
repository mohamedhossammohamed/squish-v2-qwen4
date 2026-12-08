"""Qwen4-35B-A3B tensor classification and batched 3D MoE quantization."""

from __future__ import annotations

import json
import torch

from .eora import compute_eora
from .hadamard import rotate_weight_in
from .quantizers import DEFAULT_GROUP_SIZE, QuantizedTensor, dequantize_tensor, quantize_tensor


def is_qsa_layer_type(layer_type: str) -> bool:
    """Return True for full / indexed quadratic self-attention (QSA) decoder layers."""
    return str(layer_type) in ("indexed_attention", "full_attention")


def fwht_seed_for_projection(layer_idx: int, proj_kind: str) -> int:
    """Single source of truth for FWHT Rademacher sign seeds across calibration & quantization.

    proj_kind:
      - "dense" (QSA / DeltaNet / Shared Expert linear layers): layer_idx * 100
      - "moe_gate_up": layer_idx * 100
      - "moe_down": layer_idx * 100 + 1
    """
    base = int(layer_idx) * 100
    if proj_kind == "moe_down":
        return base + 1
    if proj_kind in ("dense", "moe_gate_up"):
        return base
    raise ValueError(f"Unknown proj_kind for FWHT seed: {proj_kind!r}")


def classify_qwen4_key(key: str) -> str:
    """Classify any Qwen4-35B-A3B state_dict tensor key into its quantization tier."""
    if "mtp." in key or "visual" in key or "vision" in key:
        return "protected"
    if "ple_embedding" in key or "per_layer_token_embd" in key or "engram" in key:
        if key.endswith(".weight") or "table" in key or "embedding" in key:
            if "layer_multipliers" not in key:
                return "ple_engram"
        return "protected"
    if ".ple." in key:
        return "protected"
    if "hyper_connection" in key or "norm" in key or "indexer" in key:
        return "protected"
    if "mlp.gate.weight" in key or "shared_expert_gate" in key:
        return "protected"
    if "embed_tokens" in key or "lm_head" in key:
        return "protected"
    if "mlp.experts." in key and ("down_proj" in key or "gate_up_proj" in key):
        return "moe_expert"
    if "shared_expert." in key and key.endswith(".weight"):
        return "shared_expert"
    if "self_attn." in key and key.endswith(".weight"):
        if any(p in key for p in ("q_proj", "k_proj", "v_proj", "o_proj")):
            return "qsa"
        return "protected"
    if "linear_attn." in key and key.endswith(".weight"):
        if any(p in key for p in ("in_proj_qkv", "in_proj_z", "out_proj")):
            return "deltanet"
        return "protected"
    return "protected"


def quantize_fused_moe_tensor(
    W_3d: torch.Tensor,
    expert_modes: list[str],
    prefix: str,
    fwht_block_size: int = 512,
    fwht_seed: int = 0,
    H_rot_per_expert: dict[int, torch.Tensor] | None = None,
    h_diag_per_expert: torch.Tensor | dict[int, torch.Tensor] | None = None,
    eora_ranks: dict[int, int] | None = None,
    eora_damping: float = 1e-4,
    device: str | torch.device | None = None,
    expert_batch_size: int = 16,
) -> tuple[dict[str, torch.Tensor], dict[str, str], dict]:
    """Quantize a fused 3D MoE tensor [E, out, in] batched by mode in bounded VRAM.

    Streams mini-batches of `expert_batch_size` experts onto `device`, keeping peak
    GPU memory below ~0.5 GB even for 256-expert Qwen4 layers.
    """
    if W_3d.ndim != 3:
        raise ValueError(f"Expected 3D MoE tensor [E, out, in], got {tuple(W_3d.shape)}")
    num_experts, out_dim, in_dim = W_3d.shape
    if len(expert_modes) != num_experts:
        raise ValueError(f"Expected {num_experts} expert_modes, got {len(expert_modes)}")

    target_dev = torch.device(device) if device is not None else W_3d.device
    block_sz = fwht_block_size if (fwht_block_size > 0 and in_dim % fwht_block_size == 0) else 0

    tensors: dict[str, torch.Tensor] = {}
    mode_groups: dict[str, list[int]] = {}
    for idx, m in enumerate(expert_modes):
        mode_groups.setdefault(m, []).append(idx)

    total_bytes = 0
    total_params = int(W_3d.numel())
    eora_count = 0

    for mode, indices in mode_groups.items():
        gs = DEFAULT_GROUP_SIZE[mode]
        if (out_dim * in_dim) % gs != 0:
            raise ValueError(f"Expert matrix ({out_dim}x{in_dim}) not divisible by group_size={gs}")

        qw_chunks: list[torch.Tensor] = []
        sc_chunks: list[torch.Tensor] = []

        for start in range(0, len(indices), expert_batch_size):
            batch_ids = indices[start : start + expert_batch_size]
            sub_w = W_3d[batch_ids].to(device=target_dev, dtype=torch.float32)
            if block_sz > 0:
                sub_w = rotate_weight_in(sub_w, block_size=block_sz, seed=fwht_seed)

            batch_h_diag = None
            if mode == "st34" and h_diag_per_expert is not None:
                if isinstance(h_diag_per_expert, torch.Tensor):
                    batch_h_diag = h_diag_per_expert[batch_ids].to(device=target_dev, dtype=torch.float32)
                elif all(eid in h_diag_per_expert for eid in batch_ids):
                    batch_h_diag = torch.stack(
                        [h_diag_per_expert[eid].to(device=target_dev, dtype=torch.float32) for eid in batch_ids],
                        dim=0,
                    )

            qt = quantize_tensor(sub_w, mode=mode, group_size=gs, h_diag=batch_h_diag)
            k_cnt = len(batch_ids)
            qw_chunks.append(qt.qweight.reshape(k_cnt, -1).cpu())
            sc_chunks.append(qt.scales.reshape(k_cnt, -1).cpu())

            if eora_ranks and H_rot_per_expert and min(out_dim, in_dim) >= 256:
                w_hat_sub = dequantize_tensor(qt)
                for local_pos, exp_id in enumerate(batch_ids):
                    r = int(eora_ranks.get(exp_id, 0))
                    if r > 0 and exp_id in H_rot_per_expert:
                        eora = compute_eora(
                            sub_w[local_pos],
                            w_hat_sub[local_pos],
                            H_rot=H_rot_per_expert[exp_id],
                            rank=r,
                            damping=eora_damping,
                        )
                        tensors[f"{prefix}.eora.{exp_id}.B_q"] = eora.B_q.cpu()
                        tensors[f"{prefix}.eora.{exp_id}.B_scale"] = eora.B_scale.cpu()
                        tensors[f"{prefix}.eora.{exp_id}.A_q"] = eora.A_q.cpu()
                        tensors[f"{prefix}.eora.{exp_id}.A_scale"] = eora.A_scale.cpu()
                        total_bytes += eora.actual_bytes()
                        eora_count += 1

        qw_2d = torch.cat(qw_chunks, dim=0)
        sc_2d = torch.cat(sc_chunks, dim=0)
        idx_t = torch.tensor(indices, dtype=torch.int32)

        tensors[f"{prefix}.mode_{mode}.expert_indices"] = idx_t
        tensors[f"{prefix}.mode_{mode}.qweight"] = qw_2d
        tensors[f"{prefix}.mode_{mode}.scales"] = sc_2d
        total_bytes += (
            idx_t.numel() * idx_t.element_size()
            + qw_2d.numel() * qw_2d.element_size()
            + sc_2d.numel() * sc_2d.element_size()
        )

    cfg = {
        "shape": [num_experts, out_dim, in_dim],
        "fwht_block_size": block_sz,
        "fwht_seed": fwht_seed,
        "mode_counts": {m: len(v) for m, v in mode_groups.items()},
        "eora_experts": eora_count,
    }
    stats = {
        "num_params": total_params,
        "total_bytes": total_bytes,
        "effective_bpw": (total_bytes * 8.0) / float(total_params),
        "mode_counts": cfg["mode_counts"],
        "eora_experts": eora_count,
    }
    return tensors, {f"{prefix}.config": json.dumps(cfg)}, stats


def dequantize_fused_moe_expert(
    tensors: dict[str, torch.Tensor],
    meta: dict[str, str],
    prefix: str,
    expert_id: int,
) -> torch.Tensor:
    """Reconstruct a single expert weight [out, in] (in rotated basis) for verification."""
    cfg = json.loads(meta[f"{prefix}.config"])
    _, out_dim, in_dim = cfg["shape"]
    for mode in cfg["mode_counts"]:
        idx_t = tensors[f"{prefix}.mode_{mode}.expert_indices"]
        matches = (idx_t == expert_id).nonzero(as_tuple=True)[0]
        if len(matches) > 0:
            pos = int(matches[0].item())
            qt = QuantizedTensor(
                mode=mode,
                shape=(out_dim, in_dim),
                group_size=DEFAULT_GROUP_SIZE[mode],
                qweight=tensors[f"{prefix}.mode_{mode}.qweight"][pos],
                scales=tensors[f"{prefix}.mode_{mode}.scales"][pos],
            )
            w_hat = dequantize_tensor(qt)
            b_key = f"{prefix}.eora.{expert_id}.B_q"
            if b_key in tensors:
                B = tensors[b_key].float() * tensors[f"{prefix}.eora.{expert_id}.B_scale"].float().unsqueeze(0)
                A = tensors[f"{prefix}.eora.{expert_id}.A_q"].float() * tensors[f"{prefix}.eora.{expert_id}.A_scale"].float().unsqueeze(1)
                w_hat = w_hat + (B @ A)
            return w_hat
    raise KeyError(f"Expert {expert_id} not found under {prefix}")
