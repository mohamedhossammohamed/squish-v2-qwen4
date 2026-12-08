"""Training-Free Eigenspace Low-Rank Compensation (EoRA / MiLo)."""

from __future__ import annotations

from dataclasses import dataclass
import torch


@dataclass
class EoRAFactors:
    """INT8-quantized low-rank residual factors B (out, r) and A (r, in)."""

    B_q: torch.Tensor       # int8 (out_features, rank)
    B_scale: torch.Tensor   # float16 (rank,)
    A_q: torch.Tensor       # int8 (rank, in_features)
    A_scale: torch.Tensor   # float16 (rank,)

    @property
    def rank(self) -> int:
        return int(self.B_q.shape[1])

    def actual_bytes(self) -> int:
        return (
            self.B_q.numel() * self.B_q.element_size()
            + self.B_scale.numel() * self.B_scale.element_size()
            + self.A_q.numel() * self.A_q.element_size()
            + self.A_scale.numel() * self.A_scale.element_size()
        )

    def extra_bpw(self, num_base_params: int) -> float:
        return (self.actual_bytes() * 8.0) / float(num_base_params)

    def reconstruct(self) -> torch.Tensor:
        """Reconstruct float32 residual matrix B @ A."""
        B = self.B_q.float() * self.B_scale.float().unsqueeze(0)
        A = self.A_q.float() * self.A_scale.float().unsqueeze(1)
        return B @ A

    def apply(self, x_rot: torch.Tensor) -> torch.Tensor:
        """Compute (x_rot @ A^T) @ B^T without materializing full B @ A."""
        B = self.B_q.to(x_rot.dtype) * self.B_scale.to(x_rot.dtype).unsqueeze(0)
        A = self.A_q.to(x_rot.dtype) * self.A_scale.to(x_rot.dtype).unsqueeze(1)
        return (x_rot @ A.T) @ B.T


def _quantize_int8_per_channel(t: torch.Tensor, dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-channel INT8 quantization along `dim` (kept unreduced)."""
    reduce_dims = [i for i in range(t.ndim) if i != dim]
    amax = t.abs().amax(dim=reduce_dims).clamp(min=1e-8)
    scale_f16 = (amax / 127.0).clamp(min=1e-7).to(torch.float16)
    scale_view_shape = [t.shape[i] if i == dim else 1 for i in range(t.ndim)]
    scale_b = scale_f16.float().reshape(scale_view_shape)
    q = torch.clamp(torch.round(t / scale_b), -127, 127).to(torch.int8)
    return q, scale_f16.reshape(-1)


def _safe_cholesky(H: torch.Tensor, base_damping: float) -> torch.Tensor:
    """Compute lower-triangular Cholesky factor L of H + lambda * I safely."""
    n = H.shape[0]
    H_sym = 0.5 * (H.float() + H.float().T)
    diag_mean = torch.diag(H_sym).mean().clamp(min=1e-8)
    eye = torch.eye(n, device=H.device, dtype=torch.float32)

    damp = max(base_damping, 1e-8)
    for _ in range(8):
        L, info = torch.linalg.cholesky_ex(H_sym + (damp * diag_mean) * eye)
        if int(info.item()) == 0:
            return L
        damp *= 10.0

    # Fallback via clamped eigendecomposition if numerically indefinite
    eigvals, eigvecs = torch.linalg.eigh(H_sym)
    eigvals = eigvals.clamp(min=1e-6 * diag_mean)
    H_pd = (eigvecs * eigvals) @ eigvecs.T
    return torch.linalg.cholesky(H_pd + (1e-6 * diag_mean) * eye)


def compute_eora(
    W_rot: torch.Tensor,
    W_hat_rot: torch.Tensor,
    H_rot: torch.Tensor,
    rank: int,
    damping: float = 1e-4,
) -> EoRAFactors:
    """Compute analytical EoRA factors compensating quantization error in activation eigenspace.

    Minimizes ||(W_rot - (W_hat_rot + B @ A)) @ L||_F^2 where H_rot = L @ L^T.
    """
    m, n = W_rot.shape
    r = min(int(rank), m, n)
    if r <= 0:
        raise ValueError(f"rank must be positive, got {rank}")

    E = (W_rot.float() - W_hat_rot.float())
    L = _safe_cholesky(H_rot.to(W_rot.device), base_damping=damping)

    # Project residual into whitened activation eigenspace: EL = E @ L
    EL = E @ L
    U, S, Vh = torch.linalg.svd(EL, full_matrices=False)

    sqrt_S = torch.sqrt(S[:r].clamp(min=0.0))
    B = U[:, :r] * sqrt_S.unsqueeze(0)          # (m, r)
    AV_T = Vh[:r, :] * sqrt_S.unsqueeze(1)      # (r, n) = A @ L

    # Recover A = (A @ L) @ L^{-1} via L^T @ A^T = (A @ L)^T
    A_T = torch.linalg.solve_triangular(L.T, AV_T.T, upper=True)
    A = A_T.T                                   # (r, n)

    B_q, B_scale = _quantize_int8_per_channel(B, dim=1)
    A_q, A_scale = _quantize_int8_per_channel(A, dim=0)
    return EoRAFactors(B_q=B_q, B_scale=B_scale, A_q=A_q, A_scale=A_scale)
