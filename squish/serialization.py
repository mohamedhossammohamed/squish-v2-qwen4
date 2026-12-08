"""Safetensors v1 I/O (native safetensors if installed, else pure-Python fallback)."""

from __future__ import annotations

import json
from pathlib import Path
import struct
from typing import Any
import torch

try:
    from safetensors.torch import (
        load_file as _st_load_file,
        save_file as _st_save_file,
    )

    _HAS_SAFETENSORS = True
except ImportError:
    _HAS_SAFETENSORS = False

_TORCH_TO_ST_DTYPE = {
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.uint8: "U8",
    torch.int8: "I8",
    torch.int16: "I16",
    torch.int32: "I32",
    torch.int64: "I64",
    torch.bool: "BOOL",
}

_ST_TO_TORCH_DTYPE = {v: k for k, v in _TORCH_TO_ST_DTYPE.items()}


def save_safetensors(
    tensors: dict[str, torch.Tensor],
    path: str | Path,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Save a tensor dictionary to standard Safetensors v1 binary format."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean_meta = {str(k): str(v) for k, v in (metadata or {}).items()}

    if _HAS_SAFETENSORS:
        cpu_tensors = {k: v.detach().contiguous().cpu() for k, v in tensors.items()}
        _st_save_file(cpu_tensors, str(out_path), metadata=clean_meta or None)
        return out_path

    header: dict[str, Any] = {}
    if clean_meta:
        header["__metadata__"] = clean_meta

    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        t = tensors[name].detach().contiguous().cpu()
        if t.dtype not in _TORCH_TO_ST_DTYPE:
            raise TypeError(f"Unsupported dtype for safetensors: {t.dtype}")
        raw = t.view(torch.uint8).numpy().tobytes()
        nbytes = len(raw)
        header[name] = {
            "dtype": _TORCH_TO_ST_DTYPE[t.dtype],
            "shape": list(t.shape),
            "data_offsets": [offset, offset + nbytes],
        }
        chunks.append(raw)
        offset += nbytes

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad

    with out_path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)
    return out_path


def load_safetensors(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Load tensors and metadata from a Safetensors v1 file."""
    in_path = Path(path)
    if _HAS_SAFETENSORS:
        from safetensors import safe_open

        tensors = _st_load_file(str(in_path), device=str(device))
        with safe_open(str(in_path), framework="pt", device=str(device)) as f:
            meta = dict(f.metadata() or {})
        return tensors, meta

    data = in_path.read_bytes()
    header_len = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8 : 8 + header_len].decode("utf-8"))
    meta = dict(header.pop("__metadata__", {}))
    payload = memoryview(data)[8 + header_len :]

    tensors: dict[str, torch.Tensor] = {}
    for name, info in header.items():
        dtype = _ST_TO_TORCH_DTYPE[info["dtype"]]
        shape = tuple(info["shape"])
        start, end = info["data_offsets"]
        if end == start:
            t = torch.empty(shape, dtype=dtype)
        else:
            t = torch.frombuffer(bytearray(payload[start:end]), dtype=dtype).reshape(shape).clone()
        tensors[name] = t.to(device=device)
    return tensors, meta


def measure_safetensors_bpw(path: str | Path, num_params: int) -> float:
    """Compute exact effective BPW from serialized file size on disk."""
    nbytes = Path(path).stat().st_size
    return (nbytes * 8.0) / float(num_params)
