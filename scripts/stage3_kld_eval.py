"""Stage 3 Primary Gate: Multi-Domain KLD & Top-1 Token-Flip Rate with Paired Bootstrap 95% CIs.

Supports:
  --mode anchor  : Streams official Qwen/Qwen4-35B-A3B BF16 layer-by-layer to save top-64 logprobs.
  --mode squish  : Evaluates SQUISH-v2 checkpoints (with/without Engram-Pack) on exact same texts.
  --mode gguf    : Evaluates Unsloth GGUF size-curve baselines via llama-server (n_probs=128, echo=True).
  --mode compare : Aggregates all KLD/flip results, computes paired bootstrap 95% CIs, and plots KLD-vs-GB.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request


def _bootstrap() -> None:
    os.environ["HF_HOME"] = "/content/hf_cache"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.makedirs(os.environ["HF_HOME"], exist_ok=True)


_bootstrap()

import numpy as np  # noqa: E402
import requests  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

if "/content" not in sys.path:
    sys.path.insert(0, "/content")


REPO_ID = "Qwen/Qwen4-35B-A3B"
DRIVE_BASE = "gdrive:squish_v2"


# ---------------------------------------------------------------------------
# Disjoint Multi-Domain KLD Corpus (Reasoning, Code, Prose, 8K Long-Context)
# ---------------------------------------------------------------------------


def build_or_load_kld_corpus(tokenizer, out_path: Path) -> list[dict]:
    """Create or load fixed disjoint multi-domain texts (~14K tokens total)."""
    if out_path.exists():
        return torch.load(out_path, map_location="cpu")

    from datasets import load_dataset

    docs: list[dict] = []

    # 1. Reasoning traces (4 sequences x ~512 tokens)
    reasoning_texts = [
        "Problem: Find all positive integers n such that n^3 + 3n + 14 is divisible by n + 2.\n"
        "Solution: Using polynomial division, let n + 2 = d, so n = d - 2. "
        "Substituting yields (d - 2)^3 + 3(d - 2) + 14 = d^3 - 6d^2 + 12d - 8 + 3d - 6 + 14 = d^3 - 6d^2 + 15d. "
        "Wait—check the constant term: -8 - 6 + 14 = 0! Therefore n^3 + 3n + 14 is ALWAYS divisible by n + 2 for every integer n!",
        "Problem: Evaluate the expected number of coin flips until two consecutive heads appear.\n"
        "Solution: Let E be the expected flips from start, and E_H be the expected remaining flips given the last flip was H. "
        "From start: E = 1 + 0.5*E_H + 0.5*E. From H: E_H = 1 + 0.5*0 + 0.5*E. "
        "Solving: 0.5*E = 1 + 0.5*(1 + 0.5*E) => 0.25*E = 1.5 => E = 6.",
    ]
    try:
        ds_gpqa = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train")
        for r in ds_gpqa:
            if r.get("Explanation"):
                reasoning_texts.append(f"Question: {r['Question']}\nReasoning: {r['Explanation']}")
            if len(reasoning_texts) >= 6:
                break
    except Exception:
        pass
    for i, txt in enumerate(reasoning_texts[:6]):
        ids = tokenizer(txt, return_tensors="pt", truncation=True, max_length=512)["input_ids"][0]
        docs.append({"domain": "reasoning", "doc_id": f"reason_{i}", "text": txt, "input_ids": ids})

    # 2. Code (6 sequences x ~512 tokens)
    code_texts = [
        "def dijkstra(adj: dict[int, list[tuple[int, int]]], src: int) -> dict[int, int]:\n"
        "    import heapq\n"
        "    dist = {src: 0}\n"
        "    pq = [(0, src)]\n"
        "    while pq:\n"
        "        d, u = heapq.heappop(pq)\n"
        "        if d > dist.get(u, 10**18):\n"
        "            continue\n"
        "        for v, w in adj.get(u, []):\n"
        "            nd = d + w\n"
        "            if nd < dist.get(v, 10**18):\n"
        "                dist[v] = nd\n"
        "                heapq.heappush(pq, (nd, v))\n"
        "    return dist\n",
    ]
    try:
        ds_lcb = load_dataset("livecodebench/code_generation_lite", version_tag="release_v5", split="test")
        for r in ds_lcb:
            code_texts.append(f"# {r['question_title']}\n{r['question_content'][:1200]}\n{r.get('starter_code', '')}")
            if len(code_texts) >= 6:
                break
    except Exception:
        pass
    while len(code_texts) < 6:
        code_texts.append(code_texts[0] * 3)
    for i, txt in enumerate(code_texts[:6]):
        ids = tokenizer(txt, return_tensors="pt", truncation=True, max_length=512)["input_ids"][0]
        docs.append({"domain": "code", "doc_id": f"code_{i}", "text": txt, "input_ids": ids})

    # 3. Prose (WikiText-2 held-out test, 6 sequences x 512 tokens)
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_blob = "\n\n".join([t for t in wt["text"] if len(t.strip()) > 40])
    wt_ids = tokenizer(wt_blob[:40000], return_tensors="pt")["input_ids"][0]
    for i in range(6):
        sl = wt_ids[i * 512 : (i + 1) * 512]
        if sl.numel() >= 128:
            docs.append({"domain": "prose", "doc_id": f"prose_{i}", "text": tokenizer.decode(sl.tolist()), "input_ids": sl})

    # 4. Long Context (8,192 tokens -> Gated DeltaNet + QSA stability check)
    filler = (
        "Telemetry cycle log: channel stability nominal, residual norm variance bounded below 1e-4 across "
        "recurrent state checkpoints. Calibration key segment verified. "
    )
    needle = "PRIORITY ANCHOR KEY: Sector-9 override code is KILO-8492-OMEGA. "
    long_txt = (filler * 160) + needle + (filler * 160) + "\nRepeat the exact Sector-9 override code:"
    long_ids = tokenizer(long_txt, return_tensors="pt", truncation=True, max_length=8192)["input_ids"][0]
    docs.append({"domain": "long_8k", "doc_id": "long_0", "text": tokenizer.decode(long_ids.tolist()), "input_ids": long_ids})

    torch.save(docs, out_path)
    return docs


# ---------------------------------------------------------------------------
# Bootstrap Statistics
# ---------------------------------------------------------------------------


def paired_bootstrap_ci(
    vals_a: list[float],
    vals_b: list[float] | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Compute mean and 95% bootstrap CI (for vals_a, or paired difference vals_a - vals_b)."""
    rng = random.Random(seed)
    n = len(vals_a)
    arr_a = np.asarray(vals_a, dtype=np.float64)
    arr_b = np.asarray(vals_b, dtype=np.float64) if vals_b is not None else None
    diffs = arr_a if arr_b is None else (arr_a - arr_b)

    means = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        means.append(float(diffs[idxs].mean()))
    means.sort()
    return {
        "mean": round(float(diffs.mean()), 6),
        "ci95_lo": round(means[int(0.025 * n_boot)], 6),
        "ci95_hi": round(means[int(0.975 * n_boot)], 6),
        "n_tokens": n,
    }


def _compute_token_kld_and_flip(
    anchor_top_idx: torch.Tensor,
    anchor_top_logp: torch.Tensor,
    cand_logprobs_full: torch.Tensor,
) -> tuple[list[float], list[float]]:
    """Compute per-token KL(P_anchor_top64 || P_cand) and top-1 flip indicator."""
    p_a = torch.exp(anchor_top_logp.float())
    p_a = p_a / p_a.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    log_p_a = torch.log(p_a.clamp(min=1e-12))

    q_logp_at_a = cand_logprobs_full.float().gather(-1, anchor_top_idx.long())
    kld_per_tok = (p_a * (log_p_a - q_logp_at_a)).sum(dim=-1).clamp(min=0.0)

    a_top1 = anchor_top_idx[:, 0]
    q_top1 = cand_logprobs_full.argmax(dim=-1)
    flips = (a_top1 != q_top1).float()
    return kld_per_tok.tolist(), flips.tolist()


# ---------------------------------------------------------------------------
# Anchor Streaming Runner (Exact BF16 Reference)
# ---------------------------------------------------------------------------


def run_anchor_bf16(docs: list[dict], out_pt: Path, device: str = "cuda") -> None:
    """Stream official Qwen/Qwen4-35B-A3B BF16 layer-by-layer to save exact top-64 logprobs."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextDecoderLayer,
        Qwen4MoeTextGatedResidual,
        Qwen4MoeTextNGramEmbedding,
        Qwen4MoeTextRotaryEmbedding,
    )

    cfg = AutoConfig.from_pretrained(REPO_ID, trust_remote_code=True)
    text_cfg = cfg.text_config
    if getattr(text_cfg, "_attn_implementation", None) is None:
        text_cfg._attn_implementation = "sdpa"
    wm = json.loads(Path(hf_hub_download(REPO_ID, "model.safetensors.index.json")).read_text())["weight_map"]

    keep_shards = {"model-00031-of-00033.safetensors", "model-00032-of-00033.safetensors", "model-00033-of-00033.safetensors"}
    shard_groups: dict[str, set[str]] = {}
    for k, sh in wm.items():
        if "ngram_embedding.shard_" in k:
            shard_groups.setdefault(sh, set()).add("ple")
        elif k.startswith("model.language_model.layers."):
            shard_groups.setdefault(sh, set()).add(f"layer.{int(k.split('.')[3])}")
    pending_refs = {sh: len(tags) for sh, tags in shard_groups.items()}
    cache_paths: dict[str, Path] = {}

    def _dl(sh: str) -> Path:
        if sh not in cache_paths or not cache_paths[sh].exists():
            cache_paths[sh] = Path(hf_hub_download(REPO_ID, sh))
        return cache_paths[sh]

    def _drop(sh: str) -> None:
        if sh in keep_shards:
            return
        pending_refs[sh] -= 1
        if pending_refs[sh] <= 0 and sh in cache_paths:
            p = cache_paths.pop(sh)
            rp = p.resolve()
            p.unlink(missing_ok=True)
            if rp != p and rp.exists():
                rp.unlink(missing_ok=True)

    # Pre-gather exact PLE rows for all docs across shards 00001..00011
    with torch.device("meta"):
        ple_mod = Qwen4MoeTextNGramEmbedding(text_cfg, text_cfg.hidden_size, layer_idx=1, ple_layer_index=0)
    ple_mod.ngram_embedding = None
    ple_mod.register_buffer("layer_multipliers", torch.empty(ple_mod.ngram_size, dtype=torch.long))
    ple_mod.register_buffer("ngram_heads_vocab_sizes", torch.tensor(ple_mod.head_vocab_sizes, dtype=torch.long))
    ple_mod.register_buffer("ngram_heads_offsets", torch.tensor(ple_mod.head_offsets, dtype=torch.long))
    mk = "model.language_model.layers.1.ple.ple_embedding.layer_multipliers"
    with safe_open(_dl(wm[mk]), framework="pt", device="cpu") as f:
        ple_mod.layer_multipliers.copy_(f.get_tensor(mk).long())

    doc_ngram_ids = []
    with torch.no_grad():
        for d in docs:
            ids_l = d["input_ids"].unsqueeze(0).long()
            prev_ctx = ids_l.new_full((1, ple_mod.context_len), ple_mod.eos_token_id)
            tok_hist = torch.cat([prev_ctx, ids_l], dim=-1)
            shifted = [ple_mod._shift_right_ignore_eos(tok_hist, s) for s in range(ple_mod.ngram_size)]
            blocks = []
            for ng in range(2, ple_mod.ngram_size + 1):
                s_i = (ng - 2) * ple_mod.heads_per_ngram
                e_i = s_i + ple_mod.heads_per_ngram
                mx = shifted[0] * ple_mod.layer_multipliers[0]
                for pos in range(1, ng):
                    mx = torch.bitwise_xor(mx, shifted[pos] * ple_mod.layer_multipliers[pos])
                n_ids = torch.remainder(mx.unsqueeze(-1), ple_mod.ngram_heads_vocab_sizes[s_i:e_i].view(1, 1, -1))
                blocks.append(n_ids + ple_mod.ngram_heads_offsets[s_i:e_i].view(1, 1, -1))
            doc_ngram_ids.append(torch.cat(blocks, dim=-1)[:, -ids_l.shape[1] :].reshape(-1))

    all_flat = torch.cat(doc_ngram_ids, dim=0)
    all_ple_rows = torch.empty((all_flat.numel(), 128), dtype=torch.bfloat16)
    ple_keys = sorted([k for k in wm if "ngram_embedding.shard_" in k], key=lambda k: int(k.split("shard_")[1].split(".")[0]))
    by_file: dict[str, list[str]] = {}
    for k in ple_keys:
        by_file.setdefault(wm[k], []).append(k)
    for sh in sorted(by_file.keys()):
        with safe_open(_dl(sh), framework="pt", device="cpu") as f:
            for k in by_file[sh]:
                s_idx = int(k.split("shard_")[1].split(".")[0])
                lo = s_idx * 1250028
                hi = lo + 1250028
                mask = (all_flat >= lo) & (all_flat < hi)
                if mask.any():
                    w_cpu = f.get_tensor(k)
                    all_ple_rows[mask] = w_cpu[(all_flat[mask] - lo).long()]
                    del w_cpu
        _drop(sh)

    doc_ple_embeds = []
    off = 0
    for d, n_ids in zip(docs, doc_ngram_ids):
        cnt = n_ids.numel()
        L = d["input_ids"].numel()
        doc_ple_embeds.append(all_ple_rows[off : off + cnt].reshape(1, L, 2048))
        off += cnt
    del all_ple_rows

    for sh in sorted(keep_shards):
        _dl(sh)

    # Embed all docs
    emb_k = "model.language_model.embed_tokens.weight"
    with safe_open(cache_paths[wm[emb_k]], framework="pt", device="cpu") as f:
        emb_w = f.get_tensor(emb_k).to(torch.bfloat16)
    doc_states = [F.embedding(d["input_ids"].unsqueeze(0), emb_w).repeat(1, 1, text_cfg.hc_count) for d in docs]
    del emb_w

    rotary = Qwen4MoeTextRotaryEmbedding(config=text_cfg).to(device)
    for l_idx in range(int(text_cfg.num_hidden_layers)):
        with torch.device("meta"):
            layer = Qwen4MoeTextDecoderLayer(text_cfg, l_idx)
        if layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding = torch.nn.Identity()
        layer.to_empty(device=device)
        layer.to(dtype=torch.bfloat16)

        lp = f"model.language_model.layers.{l_idx}."
        l_keys = [k for k in wm if k.startswith(lp) and "ngram_embedding.shard_" not in k]
        sd = {}
        l_shards = sorted({wm[k] for k in l_keys})
        for sh in l_shards:
            with safe_open(_dl(sh), framework="pt", device="cpu") as f:
                for k in l_keys:
                    if wm[k] == sh:
                        sub = k[len(lp) :]
                        keep_fp32 = ("A_log" in sub) or ("dt_bias" in sub) or ("layer_multipliers" in sub)
                        sd[sub] = f.get_tensor(k).to(device=device, dtype=torch.float32 if keep_fp32 else torch.bfloat16)
        if layer.ple is not None:
            pe = layer.ple.ple_embedding
            pe.ngram_heads_vocab_sizes.copy_(torch.tensor(pe.head_vocab_sizes, dtype=torch.long, device=device))
            pe.ngram_heads_offsets.copy_(torch.tensor(pe.head_offsets, dtype=torch.long, device=device))
            holder = [None]
            pe.forward = lambda *_a, **_kw: holder[0]
        layer.load_state_dict(sd, strict=False, assign=True)
        layer.eval()

        with torch.no_grad():
            for di, d in enumerate(docs):
                hs = doc_states[di].to(device=device, dtype=torch.bfloat16)
                L = hs.shape[1]
                pos_ids = torch.arange(L, device=device).view(1, 1, -1).expand(3, 1, -1)
                pe_emb = rotary(hs, pos_ids)
                mk_kw = {"config": text_cfg, "inputs_embeds": hs[:, :, : text_cfg.hidden_size], "attention_mask": None, "cache": None}
                am = create_compression_mask(**mk_kw)
                cm = create_recurrent_attention_mask(**mk_kw)
                if layer.ple is not None:
                    holder[0] = doc_ple_embeds[di].to(device=device, dtype=torch.bfloat16)
                out = layer(hs, position_embeddings=pe_emb, attention_mask=am, conv_mask=cm, cache=None, ple_input_ids=d["input_ids"].unsqueeze(0).to(device))
                doc_states[di] = out.cpu()
        del layer, sd
        if device == "cuda":
            torch.cuda.empty_cache()
        for sh in l_shards:
            _drop(sh)
        print(f"[Anchor BF16] Layer {l_idx:02d}/39 complete", flush=True)

    # Final hyper_connection_mixer + lm_head -> save top-64 logprobs per doc
    with torch.device("meta"):
        hcm = Qwen4MoeTextGatedResidual(text_cfg, use_combine=False)
    hcm.to_empty(device=device)
    hcm.to(dtype=torch.bfloat16)
    hp = "model.language_model.hyper_connection_mixer."
    hcm_sd = {}
    for k in wm:
        if k.startswith(hp):
            with safe_open(_dl(wm[k]), framework="pt", device="cpu") as f:
                hcm_sd[k[len(hp) :]] = f.get_tensor(k).to(device=device, dtype=torch.bfloat16)
    hcm.load_state_dict(hcm_sd, strict=True, assign=True)

    with safe_open(_dl(wm["lm_head.weight"]), framework="pt", device="cpu") as f:
        lm_w = f.get_tensor("lm_head.weight").to(device=device, dtype=torch.bfloat16)

    anchor_records = []
    with torch.no_grad():
        for di, d in enumerate(docs):
            hs = hcm(doc_states[di].to(device=device, dtype=torch.bfloat16))[:, :-1]
            # Chunk lm_head along sequence dim (512 tokens) to avoid 8GB logits OOM on 8K context
            top_i_chunks, top_v_chunks = [], []
            for t0 in range(0, hs.shape[1], 512):
                logits_c = F.linear(hs[:, t0 : t0 + 512], lm_w).float().squeeze(0)
                logp_c = F.log_softmax(logits_c, dim=-1)
                tv, ti = torch.topk(logp_c, k=64, dim=-1)
                top_i_chunks.append(ti.cpu().to(torch.int32))
                top_v_chunks.append(tv.cpu().to(torch.float16))
            top_i = torch.cat(top_i_chunks, dim=0)
            top_v = torch.cat(top_v_chunks, dim=0)
            anchor_records.append({
                "doc_id": d["doc_id"],
                "domain": d["domain"],
                "top_idx": top_i,
                "top_logp": top_v,
            })
            print(f"[Anchor BF16] Saved logits {d['doc_id']} ({tuple(top_i.shape)})", flush=True)

    torch.save(anchor_records, out_pt)
    shutil.rmtree("/content/hf_cache", ignore_errors=True)


_ORIG_SDPA = F.scaled_dot_product_attention
_CHUNKED_SDPA_INSTALLED = False


def _install_chunked_sdpa(q_chunk: int = 512) -> None:
    """Prevent 4 GiB O(L^2) attention materialization on pre-Ampere GPUs (T4 BF16)."""
    global _CHUNKED_SDPA_INSTALLED
    if _CHUNKED_SDPA_INSTALLED:
        return

    def _chunked_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs):
        L_q, L_k = query.shape[-2], key.shape[-2]
        if torch.is_grad_enabled() or L_q <= q_chunk or L_k <= q_chunk:
            return _ORIG_SDPA(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kwargs)
        chunks = []
        for t0 in range(0, L_q, q_chunk):
            t1 = min(t0 + q_chunk, L_q)
            q_c = query[:, :, t0:t1, :]
            if attn_mask is not None:
                m_c = attn_mask[..., t0:t1, :] if attn_mask.shape[-2] > 1 else attn_mask
                chunks.append(_ORIG_SDPA(q_c, key, value, attn_mask=m_c, dropout_p=dropout_p, is_causal=is_causal, **kwargs))
            elif is_causal and L_q == L_k:
                k_c = key[:, :, :t1, :]
                v_c = value[:, :, :t1, :]
                q_pos = torch.arange(t0, t1, device=query.device)[:, None]
                k_pos = torch.arange(t1, device=query.device)[None, :]
                m_c = (q_pos >= k_pos).unsqueeze(0).unsqueeze(0)
                chunks.append(_ORIG_SDPA(q_c, k_c, v_c, attn_mask=m_c, dropout_p=dropout_p, is_causal=False, **kwargs))
            else:
                chunks.append(_ORIG_SDPA(q_c, key, value, attn_mask=None, dropout_p=dropout_p, is_causal=False, **kwargs))
        return torch.cat(chunks, dim=-2)

    F.scaled_dot_product_attention = _chunked_sdpa
    _CHUNKED_SDPA_INSTALLED = True


def _eval_squish_model(model, tag: str, variant: str, use_engram: bool, manifest: dict, engram_bytes: int, docs: list[dict], anchor_records: list[dict], device: str) -> dict:
    by_domain_kld: dict[str, list[float]] = {}
    by_domain_flip: dict[str, list[float]] = {}
    all_kld: list[float] = []
    all_flip: list[float] = []

    with torch.no_grad():
        for d, anc in zip(docs, anchor_records):
            inp = d["input_ids"].unsqueeze(0).to(device)
            hs = model.model(inp, use_cache=False).last_hidden_state[:, :-1]
            klds, flips = [], []
            for t0 in range(0, hs.shape[1], 512):
                t1 = min(t0 + 512, hs.shape[1])
                logits_c = model.lm_head(hs[:, t0:t1]).float().squeeze(0)
                logp_c = F.log_softmax(logits_c, dim=-1).cpu()
                ck, cf = _compute_token_kld_and_flip(anc["top_idx"][t0:t1], anc["top_logp"][t0:t1], logp_c)
                klds.extend(ck)
                flips.extend(cf)
            by_domain_kld.setdefault(d["domain"], []).extend(klds)
            by_domain_flip.setdefault(d["domain"], []).extend(flips)
            all_kld.extend(klds)
            all_flip.extend(flips)
            print(f"[{tag}] {d['doc_id']} ({len(klds)} tok): KLD={sum(klds)/max(len(klds),1):.4f}", flush=True)

    return {
        "tag": tag,
        "backend": "squish",
        "variant": variant,
        "use_engram": use_engram,
        "backbone_gb": manifest["total_disk_gb"],
        "engram_gb": round(engram_bytes / (1024**3), 3),
        "effective_bpw": manifest["effective_bpw"],
        "total_gb": round((manifest["total_disk_bytes"] + engram_bytes) / (1024**3), 3),
        "kld_overall": paired_bootstrap_ci(all_kld),
        "flip_overall": paired_bootstrap_ci(all_flip),
        "kld_by_domain": {dom: paired_bootstrap_ci(v) for dom, v in by_domain_kld.items()},
        "flip_by_domain": {dom: paired_bootstrap_ci(v) for dom, v in by_domain_flip.items()},
        "raw_token_klds": all_kld,
        "raw_token_flips": all_flip,
    }


def run_squish_kld(args: argparse.Namespace, docs: list[dict], anchor_records: list[dict]) -> dict:
    from squish.qwen4_loader import load_squish_qwen4

    _install_chunked_sdpa()
    ckpt_local = Path(f"/content/eval_ckpt/{args.tag}")
    ckpt_local.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rclone", "copy", f"{DRIVE_BASE}/checkpoints/{args.variant}", str(ckpt_local)], check=True)
    engram_local = None
    engram_bytes = 0
    if args.use_engram:
        engram_local = Path("/content/eval_ckpt/engram_pack_3b")
        engram_local.mkdir(parents=True, exist_ok=True)
        subprocess.run(["rclone", "copy", f"{DRIVE_BASE}/checkpoints/engram_pack_3b", str(engram_local)], check=True)
        engram_bytes = sum(p.stat().st_size for p in engram_local.glob("*.safetensors"))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_squish_qwen4(ckpt_local, engram_dir=engram_local, device=device, dtype=torch.bfloat16)
    manifest = json.loads((ckpt_local / "manifest.json").read_text())
    res = _eval_squish_model(model, args.tag, args.variant, args.use_engram, manifest, engram_bytes, docs, anchor_records, device)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def _ensure_gguf_kld_bin(bin_dir: Path) -> Path:
    """Download b13046 headers and compile gguf_kld_runner against prebuilt libllama/libggml."""
    runner_bin = Path("/content/gguf_kld_runner")
    if runner_bin.exists():
        return runner_bin

    inc_dir = Path("/content/llama_inc")
    inc_dir.mkdir(parents=True, exist_ok=True)
    headers = {
        "llama.h": "https://raw.githubusercontent.com/ggml-org/llama.cpp/b13046/include/llama.h",
        "ggml.h": "https://raw.githubusercontent.com/ggml-org/llama.cpp/b13046/ggml/include/ggml.h",
        "ggml-alloc.h": "https://raw.githubusercontent.com/ggml-org/llama.cpp/b13046/ggml/include/ggml-alloc.h",
        "ggml-backend.h": "https://raw.githubusercontent.com/ggml-org/llama.cpp/b13046/ggml/include/ggml-backend.h",
        "ggml-cpu.h": "https://raw.githubusercontent.com/ggml-org/llama.cpp/b13046/ggml/include/ggml-cpu.h",
        "ggml-opt.h": "https://raw.githubusercontent.com/ggml-org/llama.cpp/b13046/ggml/include/ggml-opt.h",
        "gguf.h": "https://raw.githubusercontent.com/ggml-org/llama.cpp/b13046/ggml/include/gguf.h",
    }
    for fname, url in headers.items():
        dst = inc_dir / fname
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)

    llama_so = sorted(bin_dir.glob("libllama.so*"), key=lambda p: len(p.name))[0]
    ggml_so = sorted(bin_dir.glob("libggml.so*"), key=lambda p: len(p.name))[0]
    if shutil.which("g++") is None:
        subprocess.run(["apt-get", "update", "-qq"], check=True)
        subprocess.run(["apt-get", "install", "-y", "-qq", "g++"], check=True)
    cmd = [
        "g++", "-O3", "-std=c++17",
        "/content/gguf_kld_runner.cpp",
        f"-I{inc_dir}",
        str(llama_so), str(ggml_so),
        f"-Wl,-rpath,{bin_dir}",
        "-o", str(runner_bin),
    ]
    print("[Compile gguf_kld_runner]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    return runner_bin


def run_gguf_kld(args: argparse.Namespace, docs: list[dict], anchor_records: list[dict]) -> dict:
    """Evaluate a GGUF baseline across all 13,931 prompt tokens using direct libllama C++ logits."""
    import struct
    from stage3_gguf_eval import LLAMA_BIN_DIR, _download_gguf, _ensure_llama_server

    srv_bin = _ensure_llama_server()
    runner_bin = _ensure_gguf_kld_bin(srv_bin.parent)
    gguf_entry, total_bytes = _download_gguf(args.repo, args.prefix)

    eval_dir = Path("/content/eval_kld")
    in_bin = eval_dir / "gguf_in.bin"
    out_bin = eval_dir / "gguf_out.bin"
    if not in_bin.exists():
        with in_bin.open("wb") as f:
            f.write(struct.pack("<i", len(docs)))
            for d, anc in zip(docs, anchor_records):
                ids = d["input_ids"].to(torch.int32).cpu().numpy()
                a_idx = anc["top_idx"].to(torch.int32).cpu().numpy()
                a_lp = anc["top_logp"].to(torch.float32).cpu().numpy()
                L = int(ids.shape[0])
                assert a_idx.shape == (L - 1, 64), f"Unexpected anchor shape {a_idx.shape} vs L={L}"
                f.write(struct.pack("<i", L))
                f.write(ids.tobytes())
                f.write(a_idx.tobytes())
                f.write(a_lp.tobytes())

    by_domain_kld: dict[str, list[float]] = {}
    by_domain_flip: dict[str, list[float]] = {}
    all_kld: list[float] = []
    all_flip: list[float] = []

    env = dict(os.environ)
    lib_dirs = {str(srv_bin.parent), str(LLAMA_BIN_DIR)}
    for so in LLAMA_BIN_DIR.rglob("*.so*"):
        lib_dirs.add(str(so.parent))
    env["LD_LIBRARY_PATH"] = ":".join(sorted(lib_dirs)) + f":{env.get('LD_LIBRARY_PATH', '')}"

    try:
        out_bin.unlink(missing_ok=True)
        subprocess.run(
            [str(runner_bin), str(gguf_entry), str(srv_bin.parent), str(in_bin), str(out_bin), "10240"],
            env=env,
            check=True,
        )
        raw = np.fromfile(out_bin, dtype=np.float32).reshape(-1, 2)
        expected_tok = sum(anc["top_idx"].shape[0] for anc in anchor_records)
        if raw.shape[0] != expected_tok:
            raise RuntimeError(f"Token count mismatch: got {raw.shape[0]} vs expected {expected_tok}")

        off = 0
        for d, anc in zip(docs, anchor_records):
            nt = int(anc["top_idx"].shape[0])
            chunk = raw[off : off + nt]
            off += nt
            dk = chunk[:, 0].tolist()
            df = chunk[:, 1].tolist()
            by_domain_kld.setdefault(d["domain"], []).extend(dk)
            by_domain_flip.setdefault(d["domain"], []).extend(df)
            all_kld.extend(dk)
            all_flip.extend(df)
            print(f"[{args.tag}] {d['doc_id']} ({nt} tok): KLD={sum(dk)/nt:.4f}", flush=True)
    finally:
        out_bin.unlink(missing_ok=True)
        shutil.rmtree("/content/hf_cache", ignore_errors=True)

    return {
        "tag": args.tag,
        "backend": "gguf",
        "repo": args.repo,
        "prefix": args.prefix,
        "total_gb": round(total_bytes / (1024**3), 3),
        "kld_overall": paired_bootstrap_ci(all_kld),
        "flip_overall": paired_bootstrap_ci(all_flip),
        "kld_by_domain": {dom: paired_bootstrap_ci(v) for dom, v in by_domain_kld.items()},
        "flip_by_domain": {dom: paired_bootstrap_ci(v) for dom, v in by_domain_flip.items()},
        "raw_token_klds": all_kld,
        "raw_token_flips": all_flip,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["anchor", "squish", "gguf", "suite_squish", "suite_gguf"])
    parser.add_argument("--tag", default="anchor_bf16")
    parser.add_argument("--variant", default="sweetspot")
    parser.add_argument("--repo", default="unsloth/Qwen4-35B-A3B-GGUF")
    parser.add_argument("--prefix", default="UD-IQ2_XXS/")
    parser.add_argument("--use-engram", action="store_true")
    parser.add_argument("--prefixes", nargs="+", default=["UD-IQ1_S", "UD-IQ2_XXS", "UD-IQ2_M", "UD-IQ3_XXS", "UD-IQ4_XS"])
    args = parser.parse_args()

    from transformers import AutoTokenizer

    eval_dir = Path("/content/eval_kld")
    eval_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rclone", "mkdir", f"{DRIVE_BASE}/eval_cache"], check=True)
    subprocess.run(["rclone", "mkdir", f"{DRIVE_BASE}/results"], check=True)

    # Sync cached corpus & anchor if present
    subprocess.run(["rclone", "copy", f"{DRIVE_BASE}/eval_cache/", str(eval_dir)], check=False)
    tok = AutoTokenizer.from_pretrained(REPO_ID, trust_remote_code=True)
    corpus_p = eval_dir / "kld_corpus.pt"
    docs = build_or_load_kld_corpus(tok, corpus_p)
    subprocess.run(["rclone", "copy", str(corpus_p), f"{DRIVE_BASE}/eval_cache/"], check=True)

    anchor_p = eval_dir / "anchor_top64.pt"
    if args.mode in ("anchor", "suite_squish"):
        if not anchor_p.exists():
            run_anchor_bf16(docs, anchor_p, device="cuda" if torch.cuda.is_available() else "cpu")
            subprocess.run(["rclone", "copy", str(anchor_p), f"{DRIVE_BASE}/eval_cache/"], check=True)
        print("Anchor top-64 logprobs cached on Drive.", flush=True)
        if args.mode == "anchor":
            return

    anchor_records = torch.load(anchor_p, map_location="cpu")

    if args.mode == "suite_squish":
        # Run all 3 SQUISH KLD passes in one warm session, sharing sweetspot weights for ENGRAM ON/OFF
        from squish.qwen4_loader import load_squish_qwen4

        _install_chunked_sdpa()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        engram_local = Path("/content/eval_ckpt/engram_pack_3b")
        engram_local.mkdir(parents=True, exist_ok=True)
        subprocess.run(["rclone", "copy", f"{DRIVE_BASE}/checkpoints/engram_pack_3b", str(engram_local)], check=True)
        engram_bytes = sum(p.stat().st_size for p in engram_local.glob("*.safetensors"))

        def _save_res(res: dict) -> None:
            tag = res["tag"]
            out_p = eval_dir / f"kld_{tag}.json"
            out_p.write_text(json.dumps(res, indent=2))
            subprocess.run(["rclone", "copy", str(out_p), f"{DRIVE_BASE}/results/"], check=True)
            summary = {k: v for k, v in res.items() if not k.startswith("raw_")}
            print(f"\n=== {tag} ===\n" + json.dumps(summary, indent=2), flush=True)

        def _already_done(tag: str) -> bool:
            chk = subprocess.run(["rclone", "lsf", f"{DRIVE_BASE}/results/kld_{tag}.json"], capture_output=True, text=True)
            return chk.returncode == 0 and f"kld_{tag}.json" in chk.stdout

        # 1. Ultra + Engram
        if not _already_done("squish_ultra_engram"):
            res_u = run_squish_kld(argparse.Namespace(tag="squish_ultra_engram", variant="ultra", use_engram=True), docs, anchor_records)
            _save_res(res_u)
            shutil.rmtree("/content/eval_ckpt/squish_ultra_engram", ignore_errors=True)
        else:
            print("Skipping squish_ultra_engram (already on Drive)", flush=True)

        # 2 & 3. SweetSpot + Engram, then toggle Engram OFF in-memory without reloading 13 GB
        need_on = not _already_done("squish_sweetspot_engram")
        need_off = not _already_done("squish_sweetspot_noengram")
        if need_on or need_off:
            ss_dir = Path("/content/eval_ckpt/sweetspot")
            ss_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(["rclone", "copy", f"{DRIVE_BASE}/checkpoints/sweetspot", str(ss_dir)], check=True)
            ss_manifest = json.loads((ss_dir / "manifest.json").read_text())
            model_ss = load_squish_qwen4(ss_dir, engram_dir=engram_local, device=device, dtype=torch.bfloat16)

            if need_on:
                res_ss_on = _eval_squish_model(model_ss, "squish_sweetspot_engram", "sweetspot", True, ss_manifest, engram_bytes, docs, anchor_records, device)
                _save_res(res_ss_on)

            if need_off:
                if len(model_ss.model.layers) > 1 and model_ss.model.layers[1].ple is not None:
                    model_ss.model.layers[1].ple.ple_embedding.ngram_embedding.enabled = False
                res_ss_off = _eval_squish_model(model_ss, "squish_sweetspot_noengram", "sweetspot", False, ss_manifest, 0, docs, anchor_records, device)
                _save_res(res_ss_off)

            del model_ss
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            shutil.rmtree(ss_dir, ignore_errors=True)
        return

    if args.mode == "suite_gguf":
        for name in args.prefixes:
            tag = f"unsloth_{name.lower()}"
            chk = subprocess.run(["rclone", "lsf", f"{DRIVE_BASE}/results/kld_{tag}.json"], capture_output=True, text=True)
            if chk.returncode == 0 and f"kld_{tag}.json" in chk.stdout:
                print(f"Skipping {tag} (already on Drive)", flush=True)
                continue
            sub_args = argparse.Namespace(tag=tag, repo=args.repo, prefix=f"{name}/")
            res = run_gguf_kld(sub_args, docs, anchor_records)
            out_p = eval_dir / f"kld_{tag}.json"
            out_p.write_text(json.dumps(res, indent=2))
            subprocess.run(["rclone", "copy", str(out_p), f"{DRIVE_BASE}/results/"], check=True)
            summary = {k: v for k, v in res.items() if not k.startswith("raw_")}
            print(f"\n=== {tag} ===\n" + json.dumps(summary, indent=2), flush=True)
        return

    res = run_squish_kld(args, docs, anchor_records) if args.mode == "squish" else run_gguf_kld(args, docs, anchor_records)
    out_p = eval_dir / f"kld_{args.tag}.json"
    out_p.write_text(json.dumps(res, indent=2))
    subprocess.run(["rclone", "copy", str(out_p), f"{DRIVE_BASE}/results/"], check=True)
    summary = {k: v for k, v in res.items() if not k.startswith("raw_")}
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
