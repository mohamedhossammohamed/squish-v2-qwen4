"""S.Q.U.I.S.H. v2: Synaptic-Dendritic Quantization & Heterosynaptic Compression."""

__version__ = "2.0.0"

from .allocator import AllocationResult, AllocationUnit, solve_global_allocation
from .codebooks import (
    CODEBOOK_Q2_LM,
    CODEBOOK_Q3_LM,
    CODEBOOK_Q4_NQ,
    get_codebook,
    get_q25_pair_codebook,
)
from .eora import EoRAFactors, compute_eora
from .hadamard import fwht_block, rademacher_signs, rotate_activation_in, rotate_weight_in
from .linear import SquishLinear
from .quantizers import QuantizedTensor, dequantize_tensor, quantize_tensor
from .serialization import load_safetensors, measure_safetensors_bpw, save_safetensors

__all__ = [
    "__version__",
    "AllocationResult",
    "AllocationUnit",
    "solve_global_allocation",
    "CODEBOOK_Q2_LM",
    "CODEBOOK_Q3_LM",
    "CODEBOOK_Q4_NQ",
    "get_codebook",
    "get_q25_pair_codebook",
    "EoRAFactors",
    "compute_eora",
    "fwht_block",
    "rademacher_signs",
    "rotate_activation_in",
    "rotate_weight_in",
    "SquishLinear",
    "QuantizedTensor",
    "dequantize_tensor",
    "quantize_tensor",
    "load_safetensors",
    "measure_safetensors_bpw",
    "save_safetensors",
]
