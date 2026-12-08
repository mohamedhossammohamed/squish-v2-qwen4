"""Exact byte-aligned bit-packers, quantizers, and dequantizers."""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch

from .codebooks import get_codebook

DEFAULT_GROUP_SIZE = {
    "q2_lm": 64,
    "q25_pair": 64,
    "q3_lm": 64,
    "st34": 128,
    "engram_3b": 128,
    "engram_4b": 128,
    "int8_g128": 128,
}


@dataclass
class QuantizedTensor:
    """Packed low-bit tensor with honest byte-level accounting."""

    mode: str
    shape: tuple[int, ...]
    group_size: int
    qweight: torch.Tensor  # uint8 packed bitstream
    scales: torch.Tensor   # float16 group scales

    def num_params(self) -> int:
        return math.prod(self.shape)

    def actual_bytes(self) -> int:
        return (
            self.qweight.numel() * self.qweight.element_size()
            + self.scales.numel() * self.scales.element_size()
        )

    def effective_bpw(self) -> float:
        return (self.actual_bytes() * 8.0) / float(self.num_params())


# ---------------------------------------------------------------------------
# Low-level vectorized bit-packing primitives (order-preserving, deterministic)
# ---------------------------------------------------------------------------


def _pack_2bit(idx: torch.Tensor) -> torch.Tensor:
    """Pack uint8 indices in [0, 3] (4 per byte)."""
    x = idx.reshape(-1, 4).to(torch.uint8)
    return x[:, 0] | (x[:, 1] << 2) | (x[:, 2] << 4) | (x[:, 3] << 6)


def _unpack_2bit(packed: torch.Tensor, numel: int) -> torch.Tensor:
    p = packed.reshape(-1)
    out = torch.stack(
        (p & 0x03, (p >> 2) & 0x03, (p >> 4) & 0x03, (p >> 6) & 0x03),
        dim=-1,
    )
    return out.reshape(-1)[:numel]


def _pack_3bit(idx: torch.Tensor) -> torch.Tensor:
    """Pack uint8 indices in [0, 7] (8 indices -> 24 bits -> 3 bytes)."""
    x = idx.reshape(-1, 8).to(torch.int32)
    packed24 = torch.zeros(x.shape[0], dtype=torch.int32, device=x.device)
    for k in range(8):
        packed24 = packed24 | (x[:, k] << (3 * k))
    b0 = (packed24 & 0xFF).to(torch.uint8)
    b1 = ((packed24 >> 8) & 0xFF).to(torch.uint8)
    b2 = ((packed24 >> 16) & 0xFF).to(torch.uint8)
    return torch.stack((b0, b1, b2), dim=-1).reshape(-1)


def _unpack_3bit(packed: torch.Tensor, numel: int) -> torch.Tensor:
    b = packed.reshape(-1, 3).to(torch.int32)
    packed24 = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
    cols = [(packed24 >> (3 * k)) & 0x07 for k in range(8)]
    return torch.stack(cols, dim=-1).to(torch.uint8).reshape(-1)[:numel]


def _pack_4bit(idx: torch.Tensor) -> torch.Tensor:
    """Pack uint8 indices in [0, 15] (2 per byte)."""
    x = idx.reshape(-1, 2).to(torch.uint8)
    return x[:, 0] | (x[:, 1] << 4)


def _unpack_4bit(packed: torch.Tensor, numel: int) -> torch.Tensor:
    p = packed.reshape(-1)
    return torch.stack((p & 0x0F, (p >> 4) & 0x0F), dim=-1).reshape(-1)[:numel]


def _pack_5bit(idx: torch.Tensor) -> torch.Tensor:
    """Pack uint8 indices in [0, 31] (8 indices -> 40 bits -> 5 bytes)."""
    x = idx.reshape(-1, 8).to(torch.int64)
    packed40 = torch.zeros(x.shape[0], dtype=torch.int64, device=x.device)
    for k in range(8):
        packed40 = packed40 | (x[:, k] << (5 * k))
    cols = [((packed40 >> (8 * j)) & 0xFF).to(torch.uint8) for j in range(5)]
    return torch.stack(cols, dim=-1).reshape(-1)


def _unpack_5bit(packed: torch.Tensor, num_indices: int) -> torch.Tensor:
    b = packed.reshape(-1, 5).to(torch.int64)
    packed40 = torch.zeros(b.shape[0], dtype=torch.int64, device=b.device)
    for j in range(5):
        packed40 = packed40 | (b[:, j] << (8 * j))
    cols = [(packed40 >> (5 * k)) & 0x1F for k in range(8)]
    return torch.stack(cols, dim=-1).to(torch.uint8).reshape(-1)[:num_indices]


# ---------------------------------------------------------------------------
# Quantizers & Dequantizers
# ---------------------------------------------------------------------------


def _ls_scale_refine(
    w_groups: torch.Tensor, q_vals: torch.Tensor, fallback_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """One-step closed-form least-squares scale refinement quantized to float16."""
    denom = (q_vals * q_vals).sum(dim=-1)
    numer = (w_groups * q_vals).sum(dim=-1)
    safe = denom > 1e-12
    refined = torch.where(safe, numer / denom.clamp(min=1e-12), fallback_scale)
    scales_fp16 = refined.clamp(min=1e-7).to(torch.float16)
    return scales_fp16, scales_fp16.float()


def _nearest_1d_chunked(normed: torch.Tensor, cb: torch.Tensor, chunk_rows: int = 8192) -> torch.Tensor:
    """Memory-bounded nearest-centroid index assignment for (N_groups, G) tensors."""
    n_rows = normed.shape[0]
    if n_rows <= chunk_rows:
        return torch.argmin((normed.unsqueeze(-1) - cb).abs(), dim=-1)
    out = torch.empty(normed.shape, dtype=torch.int64, device=normed.device)
    for start in range(0, n_rows, chunk_rows):
        end = min(start + chunk_rows, n_rows)
        out[start:end] = torch.argmin((normed[start:end].unsqueeze(-1) - cb).abs(), dim=-1)
    return out


def _quantize_1d_lut(
    w: torch.Tensor, mode: str, group_size: int
) -> QuantizedTensor:
    flat = w.float().reshape(-1, group_size)
    rms = torch.sqrt((flat * flat).mean(dim=-1).clamp(min=1e-12))
    scales_init = rms.to(torch.float16).float().clamp(min=1e-7)

    cb = get_codebook(mode, device=w.device, dtype=torch.float32)  # (K,)
    normed = flat / scales_init.unsqueeze(-1)
    idx = _nearest_1d_chunked(normed, cb)
    q_vals = cb[idx]

    # Single LS refinement + re-assignment pass
    scales_fp16, scales_f = _ls_scale_refine(flat, q_vals, scales_init)
    normed = flat / scales_f.unsqueeze(-1)
    idx = _nearest_1d_chunked(normed, cb).to(torch.uint8)

    flat_idx = idx.reshape(-1)
    if mode == "q2_lm":
        qweight = _pack_2bit(flat_idx)
    elif mode in ("q3_lm", "engram_3b"):
        qweight = _pack_3bit(flat_idx)
    elif mode in ("q4_nq", "engram_4b"):
        qweight = _pack_4bit(flat_idx)
    else:
        raise ValueError(f"Unsupported 1D LUT mode: {mode}")

    return QuantizedTensor(
        mode=mode,
        shape=tuple(w.shape),
        group_size=group_size,
        qweight=qweight,
        scales=scales_fp16.reshape(-1),
    )


def _dequantize_1d_lut(qt: QuantizedTensor) -> torch.Tensor:
    numel = qt.num_params()
    if qt.mode == "q2_lm":
        idx = _unpack_2bit(qt.qweight, numel)
    elif qt.mode in ("q3_lm", "engram_3b"):
        idx = _unpack_3bit(qt.qweight, numel)
    elif qt.mode in ("q4_nq", "engram_4b"):
        idx = _unpack_4bit(qt.qweight, numel)
    else:
        raise ValueError(f"Unsupported 1D LUT mode: {qt.mode}")

    cb = get_codebook(qt.mode, device=qt.qweight.device, dtype=torch.float32)
    vals = cb[idx.long()].reshape(-1, qt.group_size)
    out = vals * qt.scales.float().unsqueeze(-1)
    return out.reshape(qt.shape)


def _quantize_q25_pair(w: torch.Tensor, group_size: int) -> QuantizedTensor:
    if group_size % 16 != 0:
        raise ValueError(f"q25_pair requires group_size % 16 == 0, got {group_size}")
    flat = w.float().reshape(-1, group_size)
    rms = torch.sqrt((flat * flat).mean(dim=-1).clamp(min=1e-12))
    scales_init = rms.to(torch.float16).float().clamp(min=1e-7)

    cb = get_codebook("q25_pair", device=w.device, dtype=torch.float32)  # (32, 2)

    def _assign(s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pairs = (flat / s.unsqueeze(-1)).reshape(-1, 2)  # (N_pairs, 2)
        n_pairs = pairs.shape[0]
        chunk_pairs = 524288  # <= 67 MB temp tensor for 32 centroids
        if n_pairs <= chunk_pairs:
            p_idx = torch.argmin(torch.cdist(pairs, cb, p=2.0), dim=-1)
        else:
            p_idx = torch.empty(n_pairs, dtype=torch.int64, device=pairs.device)
            for start in range(0, n_pairs, chunk_pairs):
                end = min(start + chunk_pairs, n_pairs)
                p_idx[start:end] = torch.argmin(torch.cdist(pairs[start:end], cb, p=2.0), dim=-1)
        q_vals = cb[p_idx].reshape(flat.shape)
        return p_idx, q_vals

    _, q_vals = _assign(scales_init)
    scales_fp16, scales_f = _ls_scale_refine(flat, q_vals, scales_init)
    p_idx, _ = _assign(scales_f)

    qweight = _pack_5bit(p_idx.to(torch.uint8))
    return QuantizedTensor(
        mode="q25_pair",
        shape=tuple(w.shape),
        group_size=group_size,
        qweight=qweight,
        scales=scales_fp16.reshape(-1),
    )


def _dequantize_q25_pair(qt: QuantizedTensor) -> torch.Tensor:
    num_pairs = qt.num_params() // 2
    p_idx = _unpack_5bit(qt.qweight, num_pairs)
    cb = get_codebook("q25_pair", device=qt.qweight.device, dtype=torch.float32)
    vals = cb[p_idx.long()].reshape(-1, qt.group_size)
    out = vals * qt.scales.float().unsqueeze(-1)
    return out.reshape(qt.shape)


def _quantize_st34(
    w: torch.Tensor,
    group_size: int,
    h_diag: torch.Tensor | None = None,
) -> QuantizedTensor:
    """Sherry 3:4 Sparse-Ternary: >=1 zero per 4-tuple, 5 bits/4 weights + FP16 scale."""
    if group_size % 32 != 0:
        raise ValueError(f"st34 requires group_size % 32 == 0, got {group_size}")
    flat = w.float().reshape(-1, group_size)

    init_scale = flat.abs().mean(dim=-1).clamp(min=1e-7)  # (N_groups,)

    if h_diag is not None:
        if h_diag.shape[-1] != w.shape[-1]:
            raise ValueError("h_diag last dim must match weight input dim")
        # Broadcast column Hessian diagonal over output rows (supports 2D [out, in] and 3D [B, out, in])
        if w.ndim == 3 and h_diag.ndim == 2:
            if h_diag.shape[0] != w.shape[0]:
                raise ValueError("3D batched st34 requires h_diag.shape[0] == w.shape[0]")
            h_expanded = h_diag.float().unsqueeze(1).expand_as(w).reshape(-1, group_size)
        else:
            h_expanded = h_diag.float().reshape(*([1] * (w.ndim - 1)), -1).expand_as(w).reshape(-1, group_size)
        # Exact ternary Hessian delta cost of zeroing w_j vs quantizing it to sign(w_j) * s:
        #   err(zero) - err(±s) = h_j * (w_j^2 - (|w_j| - s)^2)
        s_exp = init_scale.unsqueeze(-1)
        delta_cost = h_expanded * (flat * flat - (flat.abs() - s_exp).pow(2))
    else:
        h_expanded = None
        delta_cost = flat.abs()

    # Reshape into 4-tuples: (num_groups, group_size // 4, 4)
    tuples_w = flat.reshape(-1, 4)
    tuples_cost = delta_cost.reshape(-1, 4)
    zero_pos = torch.argmin(tuples_cost, dim=-1)  # (N_tuples,) in {0, 1, 2, 3}

    # Gather the 3 remaining active positions per 4-tuple
    all_pos = torch.arange(4, device=w.device).unsqueeze(0).expand(tuples_w.shape[0], 4)
    keep_mask = all_pos != zero_pos.unsqueeze(-1)
    rem_w = tuples_w[keep_mask].reshape(-1, 3)  # (N_tuples, 3)
    sign_bits = (rem_w >= 0.0).to(torch.uint8)   # 1 -> +1, 0 -> -1

    # Reconstruct ternary {-1, 0, +1} to compute optimal (Hessian-weighted) LS group scale
    tern = torch.zeros_like(tuples_w)
    tern[keep_mask] = torch.where(sign_bits.reshape(-1) > 0, 1.0, -1.0)
    tern_groups = tern.reshape(-1, group_size)
    if h_expanded is not None:
        denom = (h_expanded * tern_groups * tern_groups).sum(dim=-1)
        numer = (h_expanded * flat * tern_groups).sum(dim=-1)
        safe = denom > 1e-12
        refined = torch.where(safe, numer / denom.clamp(min=1e-12), init_scale)
        scales_fp16 = refined.clamp(min=1e-7).to(torch.float16)
    else:
        scales_fp16, _ = _ls_scale_refine(flat, tern_groups, init_scale)

    # Pack 5-bit code per 4-tuple: bits[1:0]=zero_pos, bit[2]=s0, bit[3]=s1, bit[4]=s2
    codes = (
        zero_pos.to(torch.uint8)
        | (sign_bits[:, 0] << 2)
        | (sign_bits[:, 1] << 3)
        | (sign_bits[:, 2] << 4)
    )
    qweight = _pack_5bit(codes)
    return QuantizedTensor(
        mode="st34",
        shape=tuple(w.shape),
        group_size=group_size,
        qweight=qweight,
        scales=scales_fp16.reshape(-1),
    )


def _dequantize_st34(qt: QuantizedTensor) -> torch.Tensor:
    num_tuples = qt.num_params() // 4
    codes = _unpack_5bit(qt.qweight, num_tuples)
    zero_pos = (codes & 0x03).long()
    s0 = torch.where(((codes >> 2) & 0x01) > 0, 1.0, -1.0)
    s1 = torch.where(((codes >> 3) & 0x01) > 0, 1.0, -1.0)
    s2 = torch.where(((codes >> 4) & 0x01) > 0, 1.0, -1.0)
    rem_signs = torch.stack((s0, s1, s2), dim=-1)  # (N_tuples, 3)

    tern = torch.zeros((num_tuples, 4), dtype=torch.float32, device=qt.qweight.device)
    all_pos = torch.arange(4, device=qt.qweight.device).unsqueeze(0).expand(num_tuples, 4)
    keep_mask = all_pos != zero_pos.unsqueeze(-1)
    tern[keep_mask] = rem_signs.reshape(-1)

    out = tern.reshape(-1, qt.group_size) * qt.scales.float().unsqueeze(-1)
    return out.reshape(qt.shape)


def _quantize_int8_grouped(w: torch.Tensor, group_size: int) -> QuantizedTensor:
    """Symmetric per-group INT8 quantization with FP16 scales (8.125 BPW at gs=128)."""
    flat = w.float().reshape(-1, group_size)
    amax = flat.abs().amax(dim=-1).clamp(min=1e-8)
    scales_fp16 = (amax / 127.0).clamp(min=1e-7).to(torch.float16)
    q = torch.clamp(torch.round(flat / scales_fp16.float().unsqueeze(-1)), -127, 127).to(torch.int8)
    return QuantizedTensor(
        mode="int8_g128",
        shape=tuple(w.shape),
        group_size=group_size,
        qweight=q.reshape(w.shape),
        scales=scales_fp16.reshape(-1),
    )


def _dequantize_int8_grouped(qt: QuantizedTensor) -> torch.Tensor:
    flat = qt.qweight.float().reshape(-1, qt.group_size)
    out = flat * qt.scales.float().unsqueeze(-1)
    return out.reshape(qt.shape)


def quantize_tensor(
    weight: torch.Tensor,
    mode: str,
    group_size: int | None = None,
    h_diag: torch.Tensor | None = None,
) -> QuantizedTensor:
    """Quantize a weight tensor into a packed QuantizedTensor."""
    if mode not in DEFAULT_GROUP_SIZE:
        raise ValueError(f"Unsupported quantizer mode: {mode}")
    gs = DEFAULT_GROUP_SIZE[mode] if group_size is None else group_size
    if weight.numel() % gs != 0:
        raise ValueError(f"Tensor numel ({weight.numel()}) must be divisible by group_size ({gs})")

    if mode == "q25_pair":
        return _quantize_q25_pair(weight, gs)
    if mode == "st34":
        return _quantize_st34(weight, gs, h_diag=h_diag)
    if mode == "int8_g128":
        return _quantize_int8_grouped(weight, gs)
    return _quantize_1d_lut(weight, mode, gs)


def dequantize_tensor(qt: QuantizedTensor) -> torch.Tensor:
    """Reconstruct float32 tensor from a packed QuantizedTensor."""
    if qt.mode == "q25_pair":
        return _dequantize_q25_pair(qt)
    if qt.mode == "st34":
        return _dequantize_st34(qt)
    if qt.mode == "int8_g128":
        return _dequantize_int8_grouped(qt)
    return _dequantize_1d_lut(qt)
