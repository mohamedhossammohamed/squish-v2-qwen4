"""Optimal Gaussian / CaMKII-informed Micro-LUT codebooks."""

from __future__ import annotations

from functools import lru_cache
import math
import torch

# Exact 1D Gaussian N(0, 1) Lloyd-Max centroids (Max, 1960)
CODEBOOK_Q2_LM = torch.tensor(
    [-1.5104176, -0.4527800, 0.4527800, 1.5104176],
    dtype=torch.float32,
)

CODEBOOK_Q3_LM = torch.tensor(
    [
        -2.1519457,
        -1.3439093,
        -0.7560052,
        -0.2450942,
        0.2450942,
        0.7560052,
        1.3439093,
        2.1519457,
    ],
    dtype=torch.float32,
)

# 16-level 1D Gaussian N(0, 1) Lloyd-Max centroids (Max, 1960)
CODEBOOK_Q4_NQ = torch.tensor(
    [
        -2.7326,
        -2.0690,
        -1.6180,
        -1.2562,
        -0.9423,
        -0.6568,
        -0.3880,
        -0.1284,
        0.1284,
        0.3880,
        0.6568,
        0.9423,
        1.2562,
        1.6180,
        2.0690,
        2.7326,
    ],
    dtype=torch.float32,
)


@lru_cache(maxsize=1)
def get_q25_pair_codebook() -> torch.Tensor:
    """Return a deterministic 32-state 2D Gaussian codebook of shape (32, 2).

    Total size is 32 * 2 * 2B = 128 bytes in FP16/BF16 (register-pinned LUT).
    Uses deterministic scrambled-free Sobol 2D samples mapped through inverse
    normal CDF, initialized with 3 concentric rings (6 + 12 + 14 = 32) and
    refined via 50 vectorized Lloyd-Max k-means iterations.
    """
    sobol = torch.quasirandom.SobolEngine(dimension=2, scramble=False)
    u = sobol.draw(16384).clamp(1e-5, 1.0 - 1e-5)
    samples = math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0)  # (16384, 2) ~ N(0, I_2)

    # Concentric ring initialization: 6 inner, 12 middle, 14 outer = 32 centroids
    rings = [(6, 0.55, 0.0), (12, 1.35, math.pi / 12.0), (14, 2.30, math.pi / 14.0)]
    init_pts = []
    for count, radius, phase in rings:
        angles = torch.linspace(0.0, 2.0 * math.pi, count + 1)[:-1] + phase
        pts = torch.stack((radius * torch.cos(angles), radius * torch.sin(angles)), dim=-1)
        init_pts.append(pts)
    centroids = torch.cat(init_pts, dim=0)  # (32, 2)

    for _ in range(50):
        # Assign each 2D sample to nearest centroid
        dists = torch.cdist(samples, centroids, p=2.0)  # (N, 32)
        assign = torch.argmin(dists, dim=1)
        counts = torch.bincount(assign, minlength=32).clamp(min=1).unsqueeze(-1).float()
        sums = torch.zeros_like(centroids)
        sums.index_add_(0, assign, samples)
        centroids = sums / counts

    # Sort deterministically by (radius, angle) for canonical index order
    r2 = (centroids ** 2).sum(dim=-1)
    order = torch.argsort(r2)
    return centroids[order].contiguous()


def get_codebook(
    mode: str,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Fetch codebook tensor for a given quantizer mode on the target device/dtype."""
    if mode == "q2_lm":
        cb = CODEBOOK_Q2_LM
    elif mode == "q25_pair":
        cb = get_q25_pair_codebook()
    elif mode == "q3_lm":
        cb = CODEBOOK_Q3_LM
    elif mode in ("q4_nq", "engram_4b"):
        cb = CODEBOOK_Q4_NQ
    elif mode == "engram_3b":
        cb = CODEBOOK_Q3_LM
    else:
        raise ValueError(f"Unknown codebook mode: {mode}")
    return cb.to(device=device, dtype=dtype)
