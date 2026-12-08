"""Drop-in PyTorch prototype linear layer for S.Q.U.I.S.H. v2 inference."""

from __future__ import annotations

import json
import torch
import torch.nn as nn
import torch.nn.functional as F

from .eora import EoRAFactors, compute_eora
from .hadamard import rotate_activation_in, rotate_weight_in
from .quantizers import QuantizedTensor, dequantize_tensor, quantize_tensor


class SquishLinear(nn.Module):
    """Quantized linear layer with FWHT decorrelation and optional EoRA compensation."""

    def __init__(
        self,
        qt: QuantizedTensor,
        eora: EoRAFactors | None = None,
        bias: torch.Tensor | None = None,
        fwht_block_size: int = 512,
        fwht_seed: int = 0,
    ) -> None:
        super().__init__()
        self.mode = qt.mode
        self.weight_shape = qt.shape
        self.group_size = qt.group_size
        self.fwht_block_size = int(fwht_block_size)
        self.fwht_seed = int(fwht_seed)

        self.register_buffer("qweight", qt.qweight)
        self.register_buffer("scales", qt.scales)

        if eora is not None:
            self.register_buffer("eora_B_q", eora.B_q)
            self.register_buffer("eora_B_scale", eora.B_scale)
            self.register_buffer("eora_A_q", eora.A_q)
            self.register_buffer("eora_A_scale", eora.A_scale)
        else:
            self.register_buffer("eora_B_q", None)
            self.register_buffer("eora_B_scale", None)
            self.register_buffer("eora_A_q", None)
            self.register_buffer("eora_A_scale", None)

        if bias is not None:
            self.register_buffer("bias", bias)
        else:
            self.register_buffer("bias", None)

    @property
    def quantized_tensor(self) -> QuantizedTensor:
        return QuantizedTensor(
            mode=self.mode,
            shape=self.weight_shape,
            group_size=self.group_size,
            qweight=self.qweight,
            scales=self.scales,
        )

    @property
    def eora_factors(self) -> EoRAFactors | None:
        if self.eora_B_q is None:
            return None
        return EoRAFactors(
            B_q=self.eora_B_q,
            B_scale=self.eora_B_scale,
            A_q=self.eora_A_q,
            A_scale=self.eora_A_scale,
        )

    def actual_bytes(self) -> int:
        total = self.quantized_tensor.actual_bytes()
        if self.eora_factors is not None:
            total += self.eora_factors.actual_bytes()
        if self.bias is not None:
            total += self.bias.numel() * self.bias.element_size()
        return total

    def effective_bpw(self) -> float:
        return (self.actual_bytes() * 8.0) / float(self.quantized_tensor.num_params())

    @classmethod
    def from_linear(
        cls,
        weight: torch.Tensor,
        mode: str,
        bias: torch.Tensor | None = None,
        H_rot: torch.Tensor | None = None,
        eora_rank: int = 0,
        eora_damping: float = 1e-4,
        fwht_block_size: int = 512,
        fwht_seed: int = 0,
        group_size: int | None = None,
    ) -> "SquishLinear":
        """Quantize a dense weight matrix into a SquishLinear prototype module."""
        if fwht_block_size > 0:
            w_rot = rotate_weight_in(weight, block_size=fwht_block_size, seed=fwht_seed)
        else:
            w_rot = weight

        h_diag = torch.diag(H_rot) if H_rot is not None else None
        qt = quantize_tensor(w_rot, mode=mode, group_size=group_size, h_diag=h_diag)

        eora = None
        if eora_rank > 0:
            if H_rot is None:
                raise ValueError("H_rot is required when eora_rank > 0")
            w_hat_rot = dequantize_tensor(qt)
            eora = compute_eora(w_rot, w_hat_rot, H_rot=H_rot, rank=eora_rank, damping=eora_damping)

        return cls(
            qt=qt,
            eora=eora,
            bias=bias,
            fwht_block_size=fwht_block_size,
            fwht_seed=fwht_seed,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fwht_block_size > 0:
            x_rot = rotate_activation_in(
                x, block_size=self.fwht_block_size, seed=self.fwht_seed
            )
        else:
            x_rot = x

        w_hat = dequantize_tensor(self.quantized_tensor).to(x_rot.dtype)
        out = F.linear(x_rot, w_hat, self.bias.to(x_rot.dtype) if self.bias is not None else None)

        eora = self.eora_factors
        if eora is not None:
            out = out + eora.apply(x_rot)
        return out

    def to_state_tensors(self, prefix: str) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
        """Export packed buffers and metadata string for Safetensors serialization."""
        tensors: dict[str, torch.Tensor] = {
            f"{prefix}.qweight": self.qweight,
            f"{prefix}.scales": self.scales,
        }
        if self.eora_B_q is not None:
            tensors[f"{prefix}.eora_B_q"] = self.eora_B_q
            tensors[f"{prefix}.eora_B_scale"] = self.eora_B_scale
            tensors[f"{prefix}.eora_A_q"] = self.eora_A_q
            tensors[f"{prefix}.eora_A_scale"] = self.eora_A_scale
        if self.bias is not None:
            tensors[f"{prefix}.bias"] = self.bias

        cfg = {
            "mode": self.mode,
            "shape": list(self.weight_shape),
            "group_size": self.group_size,
            "fwht_block_size": self.fwht_block_size,
            "fwht_seed": self.fwht_seed,
            "has_eora": self.eora_B_q is not None,
        }
        return tensors, {f"{prefix}.config": json.dumps(cfg)}

    @classmethod
    def from_state_tensors(
        cls,
        prefix: str,
        tensors: dict[str, torch.Tensor],
        metadata: dict[str, str],
    ) -> "SquishLinear":
        """Reconstruct SquishLinear from loaded Safetensors state dict & metadata."""
        cfg = json.loads(metadata[f"{prefix}.config"])
        qt = QuantizedTensor(
            mode=cfg["mode"],
            shape=tuple(cfg["shape"]),
            group_size=int(cfg["group_size"]),
            qweight=tensors[f"{prefix}.qweight"],
            scales=tensors[f"{prefix}.scales"],
        )
        eora = None
        if cfg.get("has_eora", False):
            eora = EoRAFactors(
                B_q=tensors[f"{prefix}.eora_B_q"],
                B_scale=tensors[f"{prefix}.eora_B_scale"],
                A_q=tensors[f"{prefix}.eora_A_q"],
                A_scale=tensors[f"{prefix}.eora_A_scale"],
            )
        bias = tensors.get(f"{prefix}.bias")
        return cls(
            qt=qt,
            eora=eora,
            bias=bias,
            fwht_block_size=int(cfg["fwht_block_size"]),
            fwht_seed=int(cfg["fwht_seed"]),
        )
