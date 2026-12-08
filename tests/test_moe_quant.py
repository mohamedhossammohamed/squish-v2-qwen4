"""Stage 0/2 local unit tests for Qwen4 key classifier and 3D MoE quantizer."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from squish.hadamard import rotate_activation_in  # noqa: E402
from squish.moe_quant import (  # noqa: E402
    classify_qwen4_key,
    dequantize_fused_moe_expert,
    quantize_fused_moe_tensor,
)
from squish.serialization import load_safetensors, measure_safetensors_bpw, save_safetensors  # noqa: E402


def test_qwen4_key_classification() -> None:
    assert classify_qwen4_key("model.language_model.layers.0.mlp.experts.down_proj") == "moe_expert"
    assert classify_qwen4_key("model.language_model.layers.0.mlp.experts.gate_up_proj") == "moe_expert"
    assert classify_qwen4_key("model.language_model.layers.3.self_attn.o_proj.weight") == "qsa"
    assert classify_qwen4_key("model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight") == "protected"
    assert classify_qwen4_key("model.language_model.layers.0.linear_attn.out_proj.weight") == "deltanet"
    assert classify_qwen4_key("model.language_model.layers.0.linear_attn.in_proj_a.weight") == "protected"
    assert classify_qwen4_key("model.language_model.layers.0.mlp.gate.weight") == "protected"
    assert classify_qwen4_key("model.language_model.layers.0.mlp.shared_expert.down_proj.weight") == "shared_expert"
    assert classify_qwen4_key("model.language_model.layers.1.ple.ple_embedding.weight") == "ple_engram"
    assert classify_qwen4_key("model.language_model.layers.1.ple.conv1d.weight") == "protected"
    assert classify_qwen4_key("mtp.layers.0.mlp.experts.down_proj") == "protected"


def test_quantize_fused_moe_tensor_roundtrip_and_bpw(tmp_path: Path) -> None:
    torch.manual_seed(55)
    E, out_dim, in_dim = 8, 256, 512
    W_3d = torch.randn(E, out_dim, in_dim) * 0.04
    modes = ["st34", "q2_lm", "q2_lm", "q25_pair", "q25_pair", "q25_pair", "q3_lm", "q3_lm"]

    X = torch.randn(128, in_dim)
    X_rot = rotate_activation_in(X, block_size=512, seed=11)
    H_rot = (X_rot.T @ X_rot) / X_rot.shape[0] + 1e-2 * torch.eye(in_dim)

    tensors, meta, stats = quantize_fused_moe_tensor(
        W_3d,
        expert_modes=modes,
        prefix="l0.experts.down",
        fwht_block_size=512,
        fwht_seed=11,
        H_rot_per_expert={6: H_rot},
        eora_ranks={6: 8},
    )
    assert stats["eora_experts"] == 1
    assert 2.3 < stats["effective_bpw"] < 2.8

    st_path = save_safetensors(tensors, tmp_path / "moe_test.safetensors", metadata=meta)
    loaded_t, loaded_m = load_safetensors(st_path)

    # Verify individual expert reconstruction + forward parity
    w_exp6 = dequantize_fused_moe_expert(loaded_t, loaded_m, "l0.experts.down", expert_id=6)
    y_ref = X[:8] @ W_3d[6].T
    y_got = X_rot[:8] @ w_exp6.T
    rel_err = (y_ref - y_got).norm() / y_ref.norm()
    assert rel_err < 0.25

    disk_bpw = measure_safetensors_bpw(st_path, E * out_dim * in_dim)
    assert math.isclose(disk_bpw, stats["effective_bpw"], abs_tol=0.05)
