"""Gate 0 regression & unit tests for S.Q.U.I.S.H. v2 (v0.2 / Beta 2) fixes."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from squish.eora import compute_eora  # noqa: E402
from squish.hadamard import rotate_activation_in, rotate_weight_in  # noqa: E402
from squish.linear import SquishLinear  # noqa: E402
from squish.moe_quant import (  # noqa: E402
    fwht_seed_for_projection,
    is_qsa_layer_type,
    quantize_fused_moe_tensor,
)
from squish.quantizers import (  # noqa: E402
    QuantizedTensor,
    dequantize_tensor,
    quantize_tensor,
)
from squish.qwen4_loader import (  # noqa: E402
    SquishEngramEmbedding,
    _CPUQuantEmbedWrapper,
    _QuantLMHeadWrapper,
)
from squish.serialization import save_safetensors  # noqa: E402


def test_is_qsa_layer_type_covers_indexed_and_full_attention() -> None:
    assert is_qsa_layer_type("indexed_attention") is True
    assert is_qsa_layer_type("full_attention") is True
    assert is_qsa_layer_type("linear_attention") is False


def test_fwht_seed_single_source_of_truth_and_eora_basis_alignment() -> None:
    assert fwht_seed_for_projection(0, "dense") == 0
    assert fwht_seed_for_projection(3, "dense") == 300
    assert fwht_seed_for_projection(3, "moe_gate_up") == 300
    assert fwht_seed_for_projection(3, "moe_down") == 301

    torch.manual_seed(0)
    N, D_in, D_out = 1024, 512, 256
    eig = torch.logspace(2, -2, D_in)
    U_act = torch.linalg.qr(torch.randn(D_in, D_in))[0]
    X = (torch.randn(N, D_in) * eig.sqrt()) @ U_act.T
    W = torch.randn(D_out, D_in) * 0.05
    Y_true = X @ W.T

    seed_dn = fwht_seed_for_projection(3, "moe_down")
    X_rot_match = rotate_activation_in(X, block_size=512, seed=seed_dn)
    H_rot_match = (X_rot_match.T @ X_rot_match) / N
    X_rot_zero = rotate_activation_in(X, block_size=512, seed=0)
    H_rot_zero = (X_rot_zero.T @ X_rot_zero) / N

    W_rot = rotate_weight_in(W, block_size=512, seed=seed_dn)
    W_hat = dequantize_tensor(quantize_tensor(W_rot, "q25_pair"))

    eora_match = compute_eora(W_rot, W_hat, H_rot=H_rot_match, rank=8, damping=1e-2)
    eora_mismatch = compute_eora(W_rot, W_hat, H_rot=H_rot_zero, rank=8, damping=1e-2)

    err_match = (X_rot_match @ (W_rot - (W_hat + eora_match.reconstruct())).T).norm() / Y_true.norm()
    err_mismatch = (X_rot_match @ (W_rot - (W_hat + eora_mismatch.reconstruct())).T).norm() / Y_true.norm()
    assert err_match < err_mismatch * 0.96


def test_st34_h_diag_forwarded_in_quantize_fused_moe_tensor() -> None:
    torch.manual_seed(17)
    E, out_dim, in_dim = 4, 128, 512
    W_3d = torch.randn(E, out_dim, in_dim) * 0.05
    # Strongly anisotropic within each 4-tuple so Hessian weighting changes zero_pos selection
    h_diag = torch.ones(E, in_dim)
    h_diag[:, 0::4] = 1000.0
    h_diag[:, 1::4] = 100.0

    modes = ["st34"] * E
    t_no_h, m_no_h, _ = quantize_fused_moe_tensor(
        W_3d, expert_modes=modes, prefix="moe", fwht_block_size=0, fwht_seed=0, h_diag_per_expert=None
    )
    t_with_h, m_with_h, _ = quantize_fused_moe_tensor(
        W_3d, expert_modes=modes, prefix="moe", fwht_block_size=0, fwht_seed=0, h_diag_per_expert=h_diag
    )

    assert not torch.equal(t_no_h["moe.mode_st34.qweight"], t_with_h["moe.mode_st34.qweight"])

    # Weighted Hessian distortion Tr((W - W_hat) diag(h) (W - W_hat)^T) must drop with h_diag
    err_no_h = 0.0
    err_with_h = 0.0
    for e in range(E):
        qt0 = QuantizedTensor(
            mode="st34", shape=(out_dim, in_dim), group_size=128,
            qweight=t_no_h["moe.mode_st34.qweight"][e], scales=t_no_h["moe.mode_st34.scales"][e],
        )
        qt1 = QuantizedTensor(
            mode="st34", shape=(out_dim, in_dim), group_size=128,
            qweight=t_with_h["moe.mode_st34.qweight"][e], scales=t_with_h["moe.mode_st34.scales"][e],
        )
        w0 = dequantize_tensor(qt0)
        w1 = dequantize_tensor(qt1)
        err_no_h += (((W_3d[e] - w0) ** 2) * h_diag[e].unsqueeze(0)).mean().item()
        err_with_h += (((W_3d[e] - w1) ** 2) * h_diag[e].unsqueeze(0)).mean().item()
    assert err_with_h < err_no_h


def test_int8_g128_and_quantized_embed_lmhead_wrappers() -> None:
    torch.manual_seed(23)
    vocab, hidden = 256, 512

    # 1. int8_g128 round-trip & exact 8.125 BPW
    w_lm = torch.randn(vocab, hidden) * 0.04
    qt_lm = quantize_tensor(w_lm, mode="int8_g128", group_size=128)
    assert math.isclose(qt_lm.effective_bpw(), 8.125, abs_tol=1e-6)
    w_lm_hat = dequantize_tensor(qt_lm)
    assert (w_lm - w_lm_hat).norm() / w_lm.norm() < 0.01

    lm_wrap = _QuantLMHeadWrapper(
        qweight=qt_lm.qweight,
        scales=qt_lm.scales,
        vocab_size=vocab,
        hidden_size=hidden,
        group_size=128,
        target_dtype=torch.float32,
        keep_on_cpu=True,
        vocab_chunk=64,
    )
    hs = torch.randn(2, 8, hidden, dtype=torch.float32)
    y_ref = F.linear(hs, w_lm_hat)
    y_got = lm_wrap(hs)
    assert torch.allclose(y_got, y_ref, atol=1e-4, rtol=1e-4)

    # 2. engram_4b embed_tokens wrapper round-trip
    w_emb = torch.randn(vocab, hidden) * 0.04
    qt_emb = quantize_tensor(w_emb, mode="engram_4b", group_size=128)
    assert math.isclose(qt_emb.effective_bpw(), 4.125, abs_tol=1e-6)
    w_emb_hat = dequantize_tensor(qt_emb)

    emb_wrap = _CPUQuantEmbedWrapper(
        qweight=qt_emb.qweight,
        scales=qt_emb.scales,
        vocab_size=vocab,
        hidden_size=hidden,
        group_size=128,
        target_dtype=torch.float32,
    )
    ids = torch.tensor([[0, 7, 128, 255], [3, 42, 99, 200]], dtype=torch.long)
    e_ref = F.embedding(ids, w_emb_hat)
    e_got = emb_wrap(ids)
    assert torch.allclose(e_got, e_ref, atol=1e-5, rtol=1e-5)


def test_engram_3b_and_25b_lazy_lookup_and_in_memory_swap(tmp_path: Path) -> None:
    torch.manual_seed(31)
    rows_per_shard, dim = 32, 128
    w = torch.randn(rows_per_shard, dim) * 0.05

    # Build synthetic engram_3b and engram_25b directories
    dir_3b = tmp_path / "engram_3b"
    dir_25b = tmp_path / "engram_25b"
    dir_3b.mkdir()
    dir_25b.mkdir()

    qt3 = quantize_tensor(w, mode="engram_3b", group_size=128)
    qt25 = quantize_tensor(w, mode="q25_pair", group_size=128)
    assert math.isclose(qt3.effective_bpw(), 3.125, abs_tol=1e-6)
    assert math.isclose(qt25.effective_bpw(), 2.625, abs_tol=1e-6)

    key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    save_safetensors(
        {f"{key}.qweight": qt3.qweight, f"{key}.scales": qt3.scales},
        dir_3b / "engram_3b_00001.safetensors",
        metadata={f"{key}.config": json.dumps({"mode": "engram_3b", "shape": [rows_per_shard, dim], "group_size": 128})},
    )
    save_safetensors(
        {f"{key}.qweight": qt25.qweight, f"{key}.scales": qt25.scales},
        dir_25b / "engram_25b_00001.safetensors",
        metadata={f"{key}.config": json.dumps({"mode": "q25_pair", "shape": [rows_per_shard, dim], "group_size": 128})},
    )

    ids = torch.tensor([[0, 5, 19, 31]], dtype=torch.long)
    mod = SquishEngramEmbedding(dir_3b, rows_per_shard=rows_per_shard, dim=dim)
    assert mod.engram_mode == "engram_3b"
    out3 = mod(ids).float()
    ref3 = dequantize_tensor(qt3)[ids].to(torch.bfloat16).float()
    assert torch.allclose(out3, ref3, atol=1e-4, rtol=1e-4)

    # In-memory swap to 2.5-bit Engram
    mod.load_engram_dir(dir_25b)
    assert mod.engram_mode == "q25_pair"
    out25 = mod(ids).float()
    ref25 = dequantize_tensor(qt25)[ids].to(torch.bfloat16).float()
    assert torch.allclose(out25, ref25, atol=1e-4, rtol=1e-4)

    # In-memory disable
    mod.load_engram_dir(None)
    assert mod.enabled is False
    assert torch.all(mod(ids) == 0)


def test_eora_damping_forwarding_in_squish_linear() -> None:
    torch.manual_seed(41)
    W = torch.randn(128, 512) * 0.04
    X = torch.randn(256, 512)
    X_rot = rotate_activation_in(X, block_size=512, seed=7)
    H_rot = (X_rot.T @ X_rot) / X_rot.shape[0]

    sq_d2 = SquishLinear.from_linear(W, mode="q3_lm", H_rot=H_rot, eora_rank=8, eora_damping=1e-2, fwht_seed=7)
    sq_d4 = SquishLinear.from_linear(W, mode="q3_lm", H_rot=H_rot, eora_rank=8, eora_damping=1e-4, fwht_seed=7)
    assert sq_d2.eora_factors is not None and sq_d4.eora_factors is not None
    # Higher damping should produce distinct, better-regularized factors
    assert not torch.equal(sq_d2.eora_A_q, sq_d4.eora_A_q)
