"""Drop-in Hugging Face PyTorch loader for S.Q.U.I.S.H. v2 Qwen4-35B-A3B checkpoints."""

from __future__ import annotations

import json
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

from .eora import EoRAFactors
from .hadamard import rotate_activation_in
from .linear import SquishLinear
from .quantizers import DEFAULT_GROUP_SIZE, QuantizedTensor, dequantize_tensor
from .serialization import load_safetensors


class SquishQwen4Experts(nn.Module):
    """Drop-in replacement for Qwen4MoeTextExperts storing packed low-bit experts."""

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        act_fn: nn.Module,
        gu_tensors: dict[str, torch.Tensor],
        gu_meta: dict[str, str],
        gu_prefix: str,
        dn_tensors: dict[str, torch.Tensor],
        dn_meta: dict[str, str],
        dn_prefix: str,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.act_fn = act_fn

        self._init_proj("gu", gu_tensors, json.loads(gu_meta[f"{gu_prefix}.config"]), gu_prefix)
        self._init_proj("dn", dn_tensors, json.loads(dn_meta[f"{dn_prefix}.config"]), dn_prefix)

    def _init_proj(
        self,
        tag: str,
        tensors: dict[str, torch.Tensor],
        cfg: dict,
        prefix: str,
    ) -> None:
        setattr(self, f"{tag}_shape", tuple(cfg["shape"][1:]))  # (out, in)
        setattr(self, f"{tag}_fwht", int(cfg["fwht_block_size"]))
        setattr(self, f"{tag}_seed", int(cfg["fwht_seed"]))
        modes = list(cfg["mode_counts"].keys())
        setattr(self, f"{tag}_modes", modes)

        # Build fast O(1) lookup arrays: expert_id -> (mode_idx, row_offset)
        mode_of_exp = torch.full((self.num_experts,), -1, dtype=torch.long)
        pos_of_exp = torch.zeros((self.num_experts,), dtype=torch.long)

        for m_idx, mode in enumerate(modes):
            idx_t = tensors[f"{prefix}.mode_{mode}.expert_indices"]
            qw = tensors[f"{prefix}.mode_{mode}.qweight"]
            sc = tensors[f"{prefix}.mode_{mode}.scales"]
            self.register_buffer(f"{tag}_qw_{mode}", qw)
            self.register_buffer(f"{tag}_sc_{mode}", sc)
            for row_pos, exp_id in enumerate(idx_t.tolist()):
                mode_of_exp[exp_id] = m_idx
                pos_of_exp[exp_id] = row_pos

        self.register_buffer(f"{tag}_mode_of_exp", mode_of_exp)
        self.register_buffer(f"{tag}_pos_of_exp", pos_of_exp)

        # Register optional EoRA buffers per compensated expert
        eora_ids: set[int] = set()
        for e_id in range(self.num_experts):
            bk = f"{prefix}.eora.{e_id}.B_q"
            if bk in tensors:
                eora_ids.add(e_id)
                self.register_buffer(f"{tag}_eora_Bq_{e_id}", tensors[bk])
                self.register_buffer(f"{tag}_eora_Bs_{e_id}", tensors[f"{prefix}.eora.{e_id}.B_scale"])
                self.register_buffer(f"{tag}_eora_Aq_{e_id}", tensors[f"{prefix}.eora.{e_id}.A_q"])
                self.register_buffer(f"{tag}_eora_As_{e_id}", tensors[f"{prefix}.eora.{e_id}.A_scale"])
        setattr(self, f"{tag}_eora_ids", eora_ids)

    def _expert_linear(self, tag: str, x: torch.Tensor, exp_id: int) -> torch.Tensor:
        fwht = getattr(self, f"{tag}_fwht")
        seed = getattr(self, f"{tag}_seed")
        x_eff = rotate_activation_in(x, block_size=fwht, seed=seed) if fwht > 0 else x

        m_idx = int(getattr(self, f"{tag}_mode_of_exp")[exp_id].item())
        row_pos = int(getattr(self, f"{tag}_pos_of_exp")[exp_id].item())
        mode = getattr(self, f"{tag}_modes")[m_idx]

        qw = getattr(self, f"{tag}_qw_{mode}")[row_pos]
        sc = getattr(self, f"{tag}_sc_{mode}")[row_pos]
        qt = QuantizedTensor(
            mode=mode,
            shape=getattr(self, f"{tag}_shape"),
            group_size=DEFAULT_GROUP_SIZE[mode],
            qweight=qw,
            scales=sc,
        )
        w_hat = dequantize_tensor(qt).to(x_eff.dtype)
        out = F.linear(x_eff, w_hat)

        if exp_id in getattr(self, f"{tag}_eora_ids"):
            eora = EoRAFactors(
                B_q=getattr(self, f"{tag}_eora_Bq_{exp_id}"),
                B_scale=getattr(self, f"{tag}_eora_Bs_{exp_id}"),
                A_q=getattr(self, f"{tag}_eora_Aq_{exp_id}"),
                A_scale=getattr(self, f"{tag}_eora_As_{exp_id}"),
            )
            out = out + eora.apply(x_eff)
        return out

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx_t in expert_hit:
            exp_id = int(expert_idx_t[0].item())
            if exp_id >= self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[exp_id])
            current_state = hidden_states[token_idx]
            gate, up = self._expert_linear("gu", current_state, exp_id).chunk(2, dim=-1)
            interm = self.act_fn(gate) * up
            out = self._expert_linear("dn", interm, exp_id)
            out = out * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, out.to(final_hidden_states.dtype))

        return final_hidden_states


class SquishEngramEmbedding(nn.Module):
    """Zero-RAM-bloat quantized PLE n-gram lookup via lazy safetensors get_slice (3.125 BPW)."""

    def __init__(self, engram_dir: Path | None, rows_per_shard: int = 1250028, dim: int = 128) -> None:
        super().__init__()
        self.rows_per_shard = rows_per_shard
        self.dim = dim
        self.enabled = engram_dir is not None and Path(engram_dir).exists()
        self.shard_map: dict[int, tuple[Path, str]] = {}
        self.dummy = nn.Parameter(torch.empty(0), requires_grad=False)

        if self.enabled:
            from safetensors import safe_open
            from .codebooks import get_codebook

            self.cb = get_codebook("engram_3b", device="cpu", dtype=torch.float32)
            for p in sorted(Path(engram_dir).glob("engram_3b_*.safetensors")):
                with safe_open(p, framework="pt", device="cpu") as f:
                    for k in f.keys():
                        if k.endswith(".qweight"):
                            base = k[: -len(".qweight")]
                            s_idx = int(base.split("shard_")[1].split(".")[0])
                            self.shard_map[s_idx] = (p, base)

    @property
    def weight(self):
        return self.dummy

    def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        if not self.enabled or not self.shard_map:
            return torch.zeros((*ngram_ids.shape, self.dim), dtype=torch.bfloat16, device=ngram_ids.device)

        from safetensors import safe_open

        flat = ngram_ids.reshape(-1).cpu()
        out = torch.zeros((flat.numel(), self.dim), dtype=torch.float32)
        shard_ids = flat // self.rows_per_shard
        local_rows = flat % self.rows_per_shard

        # Group by file path so each safetensors file opens at most once per forward
        by_file: dict[Path, list[tuple[int, torch.Tensor, torch.Tensor]]] = {}
        for s_idx in shard_ids.unique().tolist():
            if s_idx not in self.shard_map:
                continue
            p, base = self.shard_map[s_idx]
            mask = shard_ids == s_idx
            by_file.setdefault(p, []).append((base, mask, local_rows[mask]))

        for p, items in by_file.items():
            with safe_open(p, framework="pt", device="cpu") as f:
                for base, mask, rows in items:
                    qw_slice = f.get_slice(f"{base}.qweight")
                    sc_slice = f.get_slice(f"{base}.scales")
                    # qweight is flat packed 1D bytes (rows_per_shard * 48 bytes total); index per row
                    qw_1d = qw_slice[:]
                    sc_1d = sc_slice[:]
                    qw_rows = qw_1d.reshape(self.rows_per_shard, 48)[rows]
                    sc_rows = sc_1d.reshape(self.rows_per_shard)[rows].float().unsqueeze(-1)

                    b = qw_rows.reshape(-1, 3).to(torch.int32)
                    p24 = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
                    idx = torch.stack([(p24 >> (3 * k)) & 0x07 for k in range(8)], dim=-1).reshape(-1, self.dim)
                    out[mask] = self.cb[idx.long()] * sc_rows

        return out.reshape(*ngram_ids.shape, self.dim).to(device=ngram_ids.device, dtype=torch.bfloat16)


class _CPULMHeadWrapper(nn.Module):
    """Keep 1.02 GB lm_head on CPU RAM on <18GB GPUs and run on caller device per chunk."""

    def __init__(self, weight_cpu: torch.Tensor, target_dtype: torch.dtype) -> None:
        super().__init__()
        self.register_buffer("weight_cpu", weight_cpu.to(device="cpu", dtype=target_dtype))

    @property
    def weight(self) -> torch.Tensor:
        return self.weight_cpu

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        w = self.weight_cpu.to(device=hidden_states.device)
        out = F.linear(hidden_states, w)
        del w
        return out


class _CPUEmbedWrapper(nn.Module):
    """Keep 1.02 GB embed_tokens on CPU RAM and transfer only [B, L, D] activations to GPU."""

    def __init__(self, weight_cpu: torch.Tensor, target_dtype: torch.dtype) -> None:
        super().__init__()
        self.register_buffer("weight_cpu", weight_cpu.to(device="cpu", dtype=target_dtype))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_ids.cpu(), self.weight_cpu).to(device=input_ids.device)


def load_squish_qwen4(
    checkpoint_dir: str | Path,
    engram_dir: str | Path | None = None,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    offload_embeds: bool = True,
):
    """Assemble a runnable Qwen4MoeForCausalLM from S.Q.U.I.S.H. v2 Safetensors shards."""
    from transformers import AutoConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

    ckpt = Path(checkpoint_dir)
    cfg = AutoConfig.from_pretrained(ckpt, trust_remote_code=True)
    text_cfg = cfg.text_config
    if getattr(text_cfg, "_attn_implementation", None) is None:
        text_cfg._attn_implementation = "sdpa"

    with torch.device("meta"):
        model = Qwen4MoeForCausalLM(text_cfg)

    # Replace Layer 1 PLE embedding BEFORE materializing to avoid 41GB meta allocation
    if len(model.model.layers) > 1 and model.model.layers[1].ple is not None:
        model.model.layers[1].ple.ple_embedding.ngram_embedding = SquishEngramEmbedding(
            Path(engram_dir) if engram_dir else None
        )

    # Load global tensors
    glob_t, _ = load_safetensors(ckpt / "globals.safetensors", device="cpu")
    emb_w = glob_t["model.language_model.embed_tokens.weight"]
    if offload_embeds:
        model.model.embed_tokens = _CPUEmbedWrapper(emb_w, target_dtype=dtype)
    else:
        model.model.embed_tokens = nn.Embedding.from_pretrained(
            emb_w.to(device=device, dtype=dtype),
            freeze=True,
            padding_idx=text_cfg.pad_token_id,
        )
    low_vram = (
        offload_embeds
        and str(device).startswith("cuda")
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).total_memory < 18 * (1024**3)
    )
    if low_vram:
        model.lm_head = _CPULMHeadWrapper(glob_t["lm_head.weight"], target_dtype=dtype)
    else:
        model.lm_head = nn.Linear(text_cfg.hidden_size, text_cfg.vocab_size, bias=False, device=device, dtype=dtype)
        model.lm_head.weight = nn.Parameter(glob_t["lm_head.weight"].to(device=device, dtype=dtype), requires_grad=False)

    # Load hyper_connection_mixer + rotary_emb
    model.model.rotary_emb.to_empty(device=device)
    model.model.rotary_emb.__init__(config=text_cfg)
    model.model.rotary_emb.to(device=device)

    hcm = model.model.hyper_connection_mixer
    hcm.to_empty(device=device)
    hcm.to(dtype=dtype)
    hcm_prefix = "model.language_model.hyper_connection_mixer."
    hcm_sd = {
        k[len(hcm_prefix) :]: v.to(device=device, dtype=(v.dtype if not v.is_floating_point() else dtype))
        for k, v in glob_t.items()
        if k.startswith(hcm_prefix)
    }
    hcm.load_state_dict(hcm_sd, strict=True, assign=True)
    del glob_t

    # Load each quantized layer
    for layer_idx in range(text_cfg.num_hidden_layers):
        l_t, l_m = load_safetensors(ckpt / f"layer_{layer_idx:02d}.safetensors", device="cpu")
        layer = model.model.layers[layer_idx]
        l_prefix = f"model.language_model.layers.{layer_idx}."

        # 1. Replace quantized SquishLinear submodules
        quant_prefixes = sorted({mk[: -len(".config")] for mk in l_m if mk.endswith(".config") and not mk.startswith(f"{l_prefix}mlp.experts.")})
        for qp in quant_prefixes:
            sub_path = qp[len(l_prefix) :]
            mod_path = sub_path[: -len(".weight")] if sub_path.endswith(".weight") else sub_path
            sq = SquishLinear.from_state_tensors(qp, l_t, l_m).to(device)
            parts = mod_path.split(".")
            parent = layer
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], sq)

        # 2. Replace MoE experts with SquishQwen4Experts
        gu_p = f"{l_prefix}mlp.experts.gate_up_proj"
        dn_p = f"{l_prefix}mlp.experts.down_proj"
        sq_exp = SquishQwen4Experts(
            num_experts=text_cfg.num_experts,
            hidden_dim=text_cfg.hidden_size,
            intermediate_dim=text_cfg.moe_intermediate_size,
            act_fn=layer.mlp.experts.act_fn,
            gu_tensors=l_t,
            gu_meta=l_m,
            gu_prefix=gu_p,
            dn_tensors=l_t,
            dn_meta=l_m,
            dn_prefix=dn_p,
        ).to(device)
        layer.mlp.experts = sq_exp

        # 3. Load remaining protected BF16/FP32 tensors on the layer
        layer_sd = {}
        for k, v in l_t.items():
            if not k.startswith(l_prefix):
                continue
            sub_k = k[len(l_prefix) :]
            # Skip already-mounted quantized submodules & experts
            if any(k.startswith(qp + ".") for qp in quant_prefixes) or "mlp.experts." in sub_k:
                continue
            if not v.is_floating_point():
                target_dt = v.dtype
            elif ("A_log" in sub_k) or ("dt_bias" in sub_k):
                target_dt = torch.float32
            else:
                target_dt = dtype
            layer_sd[sub_k] = v.to(device=device, dtype=target_dt)

        # Materialize remaining meta params/buffers on layer without casting SquishLinear/Experts scales
        for name, buf in list(layer.named_buffers()):
            if buf.device.type == "meta":
                parts = name.split(".")
                obj = layer
                for p in parts[:-1]:
                    obj = getattr(obj, p)
                buf_dt = torch.float32 if (not buf.is_floating_point() or buf.dtype == torch.float32) else dtype
                if not buf.is_floating_point():
                    buf_dt = buf.dtype
                obj.register_buffer(parts[-1], torch.empty(buf.shape, dtype=buf_dt, device=device))
        for name, param in list(layer.named_parameters()):
            if param.device.type == "meta":
                parts = name.split(".")
                obj = layer
                for p in parts[:-1]:
                    obj = getattr(obj, p)
                setattr(obj, parts[-1], nn.Parameter(torch.empty(param.shape, dtype=dtype, device=device), requires_grad=False))

        if layer.ple is not None:
            pe = layer.ple.ple_embedding
            pe.ngram_heads_vocab_sizes.copy_(torch.tensor(pe.head_vocab_sizes, dtype=torch.long, device=device))
            pe.ngram_heads_offsets.copy_(torch.tensor(pe.head_offsets, dtype=torch.long, device=device))

        layer.load_state_dict(layer_sd, strict=False, assign=True)
        del l_t, l_m

    model.eval()
    return model
