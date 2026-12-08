"""Zero-padding power-of-2 Sylvester Fast Walsh-Hadamard Transform (FWHT)."""

from __future__ import annotations

import math
import torch


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def rademacher_signs(
    dim: int,
    seed: int,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Generate a deterministic {-1, +1} Rademacher sign vector of length `dim`."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    bits = torch.randint(0, 2, (dim,), generator=gen, dtype=torch.int8)
    signs = (bits.to(dtype) * 2.0) - 1.0
    if device is not None:
        signs = signs.to(device=device)
    return signs


def fwht_block(x: torch.Tensor, block_size: int = 512) -> torch.Tensor:
    """Apply orthonormal block-diagonal Sylvester WHT along the last dimension.

    Requires `block_size` to be a power of 2 dividing `x.shape[-1]` (zero-padding).
    Since the normalized Sylvester Hadamard matrix H_d is symmetric and orthogonal
    (H_d^T = H_d, H_d^2 = I_d), this transform is its own inverse.
    """
    if not _is_power_of_two(block_size):
        raise ValueError(f"block_size must be a power of 2, got {block_size}")
    in_dim = x.shape[-1]
    if in_dim % block_size != 0:
        raise ValueError(
            f"Last dimension ({in_dim}) must be divisible by block_size ({block_size})"
        )

    orig_shape = x.shape
    orig_dtype = x.dtype
    y = x.float().reshape(-1, block_size)

    h = 1
    while h < block_size:
        y = y.reshape(-1, block_size // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(-1, block_size)
        h *= 2

    y = y * (1.0 / math.sqrt(block_size))
    return y.reshape(orig_shape).to(orig_dtype)


def rotate_weight_in(
    weight: torch.Tensor,
    block_size: int = 512,
    seed: int = 0,
) -> torch.Tensor:
    """Rotate weight matrix along its input dimension: W' = W @ diag(s) @ H_d."""
    signs = rademacher_signs(
        weight.shape[-1], seed=seed, device=weight.device, dtype=torch.float32
    )
    return fwht_block(weight.float() * signs, block_size=block_size).to(weight.dtype)


def rotate_activation_in(
    x: torch.Tensor,
    block_size: int = 512,
    seed: int = 0,
) -> torch.Tensor:
    """Rotate activations along the last dimension: x' = H_d @ diag(s) @ x.

    Satisfies W' @ x'^T == W @ x^T because (W D H_d)(H_d D x) = W D^2 x = W x.
    """
    signs = rademacher_signs(
        x.shape[-1], seed=seed, device=x.device, dtype=torch.float32
    )
    return fwht_block(x.float() * signs, block_size=block_size).to(x.dtype)
