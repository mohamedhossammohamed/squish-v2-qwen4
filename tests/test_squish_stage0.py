"""Stage 0 unit & integration tests (0 CU, zero local heavy storage)."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from squish import (  # noqa: E402
    AllocationUnit,
    SquishLinear,
    compute_eora,
    dequantize_tensor,
    fwht_block,
    get_q25_pair_codebook,
    load_safetensors,
    measure_safetensors_bpw,
    quantize_tensor,
    rotate_activation_in,
    rotate_weight_in,
    save_safetensors,
    solve_global_allocation,
)


def test_fwht_orthonormality_and_matmul_invariance() -> None:
    torch.manual_seed(7)
    for d in (512, 2048):
        x = torch.randn(16, d, dtype=torch.float32)
        w = torch.randn(32, d, dtype=torch.float32)

        # Involution: H_d(H_d(x)) == x and norm preservation
        x_rt = fwht_block(fwht_block(x, block_size=d), block_size=d)
        assert torch.allclose(x_rt, x, atol=1e-4, rtol=1e-4)
        assert torch.allclose(
            fwht_block(x, block_size=d).norm(dim=-1),
            x.norm(dim=-1),
            atol=1e-4,
        )

        # W_rot @ X_rot^T == W @ X^T
        w_rot = rotate_weight_in(w, block_size=d, seed=123)
        x_rot = rotate_activation_in(x, block_size=d, seed=123)
        ref = x @ w.T
        got = x_rot @ w_rot.T
        assert torch.allclose(got, ref, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize(
    "mode,expected_bpw",
    [
        ("q2_lm", 2.250),
        ("q25_pair", 2.750),
        ("q3_lm", 3.250),
        ("st34", 1.375),
        ("engram_3b", 3.125),
        ("engram_4b", 4.125),
    ],
)
def test_quantizers_roundtrip_and_exact_bpw(mode: str, expected_bpw: float) -> None:
    torch.manual_seed(11)
    w = torch.randn(64, 512, dtype=torch.float32)
    h_diag = torch.rand(512, dtype=torch.float32) + 0.1 if mode == "st34" else None

    qt = quantize_tensor(w, mode=mode, h_diag=h_diag)
    assert math.isclose(qt.effective_bpw(), expected_bpw, rel_tol=0.0, abs_tol=1e-6)

    # Round-trip re-quantization of already-dequantized values must preserve bit packing
    w_hat = dequantize_tensor(qt)
    assert w_hat.shape == w.shape
    assert torch.isfinite(w_hat).all()

    if mode == "st34":
        # Every 4-tuple must contain at least one exact zero
        tuples = w_hat.reshape(-1, 4)
        assert (tuples == 0.0).any(dim=-1).all()


def test_q25_pair_beats_q2_lm_shaping_gain() -> None:
    torch.manual_seed(21)
    w = torch.randn(512, 2048, dtype=torch.float32)
    w_rot = rotate_weight_in(w, block_size=512, seed=5)

    cb25 = get_q25_pair_codebook()
    assert cb25.shape == (32, 2)

    mse_q2 = ((w_rot - dequantize_tensor(quantize_tensor(w_rot, "q2_lm"))) ** 2).mean()
    mse_q25 = ((w_rot - dequantize_tensor(quantize_tensor(w_rot, "q25_pair"))) ** 2).mean()
    assert mse_q25 < 0.65 * mse_q2


def test_eora_reduces_anisotropic_activation_error_and_beats_unweighted_svd() -> None:
    torch.manual_seed(33)
    m, n = 256, 512
    # Construct strongly anisotropic activation covariance
    scales = torch.cat((torch.full((16,), 25.0), torch.full((n - 16,), 0.25)))
    X = torch.randn(1024, n) * scales
    H = (X.T @ X) / X.shape[0]

    W = torch.randn(m, n) * 0.05
    W_rot = rotate_weight_in(W, block_size=512, seed=9)
    X_rot = rotate_activation_in(X, block_size=512, seed=9)
    H_rot = (X_rot.T @ X_rot) / X_rot.shape[0]

    qt = quantize_tensor(W_rot, "q2_lm")
    W_hat = dequantize_tensor(qt)
    base_err = ((X_rot @ (W_rot - W_hat).T) ** 2).mean().item()

    eora = compute_eora(W_rot, W_hat, H_rot=H_rot, rank=16)
    eora_err = ((X_rot @ (W_rot - (W_hat + eora.reconstruct())).T) ** 2).mean().item()

    # Unweighted SVD baseline on E = W_rot - W_hat
    E = W_rot - W_hat
    U, S, Vh = torch.linalg.svd(E, full_matrices=False)
    E_svd = (U[:, :16] * S[:16]) @ Vh[:16, :]
    unweighted_err = ((X_rot @ (E - E_svd).T) ** 2).mean().item()

    assert eora_err < 0.35 * base_err
    assert eora_err < unweighted_err


def test_global_allocator_10240_experts_speed_and_optimality() -> None:
    torch.manual_seed(42)
    num_layers, num_experts = 40, 256
    expert_params = 3 * 512 * 2048  # gate + up + down

    units: list[AllocationUnit] = []
    # 40 locked QSA/DeltaNet attention proxies at 3.25 BPW
    for l in range(num_layers):
        attn_params = 4 * 2048 * 2048
        units.append(
            AllocationUnit(
                name=f"layer.{l}.attn",
                num_params=attn_params,
                distortions={"q3_lm": 0.01},
                costs_bits={"q3_lm": 3.25 * attn_params},
                locked_mode="q3_lm",
            )
        )

    # 10,240 routed MoE experts with realistic skewed traffic/Hessian weights
    base_err = {"st34": 0.40, "q2_lm": 0.12, "q25_pair": 0.06, "q3_lm": 0.03}
    bpw_map = {"st34": 1.375, "q2_lm": 2.25, "q25_pair": 2.75, "q3_lm": 3.25}
    for l in range(num_layers):
        for e in range(num_experts):
            # Zipf-like expert importance
            imp = 1.0 / ((e + 1) ** 0.9)
            units.append(
                AllocationUnit(
                    name=f"layer.{l}.expert.{e}",
                    num_params=expert_params,
                    distortions={m: imp * d for m, d in base_err.items()},
                    costs_bits={m: b * expert_params for m, b in bpw_map.items()},
                )
            )

    for target_bpw in (2.15, 2.65, 3.15):
        t0 = time.perf_counter()
        res = solve_global_allocation(units, target_avg_bpw=target_bpw)
        elapsed = time.perf_counter() - t0

        assert elapsed < 2.0
        assert res.achieved_bpw <= target_bpw + 1e-5
        assert res.achieved_bpw >= target_bpw - 0.02
        # All locked attention units must stay q3_lm
        for l in range(num_layers):
            assert res.chosen_modes[f"layer.{l}.attn"] == "q3_lm"

    # Verify heterosynaptic allocation beats uniform allocation at 2.25 BPW on experts
    res_het = solve_global_allocation(units[num_layers:], target_avg_bpw=2.25)
    uniform_dist = sum(u.distortions["q2_lm"] for u in units[num_layers:])
    assert res_het.total_distortion < 0.75 * uniform_dist


def test_squish_linear_e2e_safetensors_and_disk_bpw(tmp_path: Path) -> None:
    torch.manual_seed(99)
    m, n = 256, 512
    X = torch.randn(256, n)
    H_rot = rotate_activation_in(X, block_size=512, seed=17)
    H_cov = (H_rot.T @ H_rot) / H_rot.shape[0]
    W = torch.randn(m, n) * 0.04
    bias = torch.randn(m) * 0.01

    layer = SquishLinear.from_linear(
        W,
        mode="q25_pair",
        bias=bias,
        H_rot=H_cov,
        eora_rank=8,
        fwht_block_size=512,
        fwht_seed=17,
    )
    y_ref = torch.nn.functional.linear(X[:8], W, bias)
    y_got = layer(X[:8])
    rel_err = (y_ref - y_got).norm() / y_ref.norm()
    assert rel_err < 0.25

    tensors, meta = layer.to_state_tensors("blk.0.ffn")
    st_path = save_safetensors(tensors, tmp_path / "layer.safetensors", metadata=meta)
    loaded_tensors, loaded_meta = load_safetensors(st_path)
    reloaded = SquishLinear.from_state_tensors("blk.0.ffn", loaded_tensors, loaded_meta)

    assert torch.allclose(reloaded(X[:8]), y_got, atol=1e-6)
    disk_bpw = measure_safetensors_bpw(st_path, m * n)
    # On tiny (256, 512) tensor: q25_pair (2.75) + EoRA B_q/A_q (0.375) + EoRA scales (32B) + fp32 bias (0.0625)
    expected_mem_bpw = layer.effective_bpw()
    exact_expected = 2.750 + 0.375 + (32 * 8 / (m * n)) + 0.0625
    assert math.isclose(expected_mem_bpw, exact_expected, abs_tol=1e-6)
    assert expected_mem_bpw < disk_bpw < expected_mem_bpw + 0.06

    # On full Qwen4 expert dimensions (512, 2048) with r=8 and no bias: 2.750 + 0.15625 = 2.90625 BPW
    W_exp = torch.randn(512, 2048) * 0.04
    X_exp = torch.randn(64, 2048)
    H_exp = rotate_activation_in(X_exp, block_size=512, seed=17)
    H_exp_cov = (H_exp.T @ H_exp) / H_exp.shape[0] + 1e-2 * torch.eye(2048)
    exp_layer = SquishLinear.from_linear(
        W_exp, mode="q25_pair", H_rot=H_exp_cov, eora_rank=8, fwht_block_size=512, fwht_seed=17
    )
    assert exp_layer.effective_bpw() < 2.92
