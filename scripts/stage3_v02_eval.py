"""S.Q.U.I.S.H. v2 (v0.2 / Beta 2) Stage 3 KLD & Clean Held-Out Code Evaluation Suite.

Runs in a single warm Colab VM:
  1. Primary Gate: Evaluates v02_sweetspot (+Engram-3B, +Engram-2.5B via in-memory swap)
     and v02_ultra (+Engram-3B, +Engram-2.5B via in-memory swap) on the EXACT frozen
     v0.1 13,931-token BF16 anchor (`kld_corpus.pt` + `anchor_top64.pt`).
  2. Clean Secondary Code Gate: Evaluates non-duplicated held-out Python code NLL/PPL
     on `openai/openai_humaneval` (test) + `google-research-datasets/mbpp` (full/test)
     with hard assertions against silent fallbacks or repeated templates.
"""

from __future__ import annotations

import gc
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def _bootstrap() -> None:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["HF_HOME"] = "/content/hf_cache"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.makedirs(os.environ["HF_HOME"], exist_ok=True)


_bootstrap()

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

if "/content" not in sys.path:
    sys.path.insert(0, "/content")

from scripts.stage3_kld_eval import (  # noqa: E402
    _compute_token_kld_and_flip,
    _install_chunked_sdpa,
    paired_bootstrap_ci,
)
from squish import quantize_tensor, save_safetensors  # noqa: E402
from squish.qwen4_loader import load_squish_qwen4  # noqa: E402

REPO_ID = "Qwen/Qwen4-35B-A3B"
DRIVE_BASE = "gdrive:squish_v2"
CKPT_BASE = f"{DRIVE_BASE}/checkpoints"
RCLONE_FLAGS = ["--retries", "5", "--low-level-retries", "10", "--timeout", "60s", "--contimeout", "30s"]


def _rclone_lsf(remote_dir: str) -> set[str]:
    res = subprocess.run(["rclone", "lsf", *RCLONE_FLAGS, remote_dir], capture_output=True, text=True)
    if res.returncode != 0:
        return set()
    return {line.strip().rstrip("/") for line in res.stdout.splitlines() if line.strip()}


def _ensure_v02_globals_and_manifests(device: str) -> None:
    """Finalize quantized globals.safetensors (embed_tokens engram_4b + lm_head int8_g128) & manifests if missing."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    need_variants = []
    for v_name in ("v02_sweetspot", "v02_ultra"):
        files = _rclone_lsf(f"{CKPT_BASE}/{v_name}")
        if "globals.safetensors" not in files or "manifest.json" not in files:
            need_variants.append(v_name)
    if not need_variants:
        print("[Globals] v02_sweetspot and v02_ultra globals & manifests already present on Drive.", flush=True)
        return

    print(f"[Globals] Finalizing quantized globals & manifests for {need_variants}...", flush=True)
    idx_path = Path(hf_hub_download(repo_id=REPO_ID, filename="model.safetensors.index.json"))
    wm: dict[str, str] = json.loads(idx_path.read_text())["weight_map"]
    global_keys = [
        k for k in wm
        if (k.startswith("model.language_model.") and not k.startswith("model.language_model.layers.")) or k == "lm_head.weight"
    ]
    need_shards = sorted({wm[k] for k in global_keys})
    shard_paths = {sh: Path(hf_hub_download(repo_id=REPO_ID, filename=sh)) for sh in need_shards}

    global_t: dict[str, torch.Tensor] = {}
    global_m: dict[str, str] = {"format": "squish_v02_globals"}
    for k in global_keys:
        with safe_open(shard_paths[wm[k]], framework="pt", device="cpu") as f:
            t = f.get_tensor(k)
        if k in ("model.language_model.embed_tokens.weight", "lm_head.weight"):
            mode = "engram_4b" if k.endswith("embed_tokens.weight") else "int8_g128"
            qw_chunks, sc_chunks = [], []
            chunk_rows = 32768
            for r0 in range(0, t.shape[0], chunk_rows):
                r1 = min(r0 + chunk_rows, t.shape[0])
                qt_c = quantize_tensor(t[r0:r1].to(device), mode=mode, group_size=128)
                qw_chunks.append(qt_c.qweight.cpu())
                sc_chunks.append(qt_c.scales.cpu())
                del qt_c
                if device == "cuda":
                    torch.cuda.empty_cache()
            global_t[f"{k}.qweight"] = torch.cat(qw_chunks, dim=0)
            global_t[f"{k}.scales"] = torch.cat(sc_chunks, dim=0)
            global_m[f"{k}.config"] = json.dumps({"mode": mode, "shape": list(t.shape), "group_size": 128})
            del qw_chunks, sc_chunks
        else:
            global_t[k] = t.cpu()
        del t
        if device == "cuda":
            torch.cuda.empty_cache()

    aux_files = [
        "config.json",
        "tokenizer_config.json",
        "tokenization_qwen4.py",
        "encoding_qwen4.py",
        "tiktoken.model",
        "qwen4_detector.py",
        "generation_config.json",
    ]
    aux_paths = []
    for af in aux_files:
        try:
            aux_paths.append(Path(hf_hub_download(repo_id=REPO_ID, filename=af)))
        except Exception:
            pass

    exact_variants: dict[str, dict] = {}
    for v_name in need_variants:
        g_dir = Path(f"/content/out_globals/{v_name}")
        g_dir.mkdir(parents=True, exist_ok=True)
        g_p = g_dir / "globals.safetensors"
        save_safetensors(global_t, g_p, metadata={**global_m, "variant": v_name})
        subprocess.run(["rclone", "copy", *RCLONE_FLAGS, str(g_p), f"{CKPT_BASE}/{v_name}"], check=True)
        for ap in aux_paths:
            cp = g_dir / ap.name
            shutil.copy2(ap, cp)
            subprocess.run(["rclone", "copy", *RCLONE_FLAGS, str(cp), f"{CKPT_BASE}/{v_name}"], check=True)

        res_ls = subprocess.run(["rclone", "lsjson", *RCLONE_FLAGS, f"{CKPT_BASE}/{v_name}"], capture_output=True, text=True, check=True)
        st_bytes = sum(int(item["Size"]) for item in json.loads(res_ls.stdout) if item["Name"].endswith(".safetensors"))
        tot_params = 35037607075
        manifest = {
            "repo_id": REPO_ID,
            "variant": v_name,
            "version": "v0.2",
            "total_backbone_params": tot_params,
            "total_disk_bytes": st_bytes,
            "total_disk_gb": round(st_bytes / (1024**3), 3),
            "effective_bpw": round((st_bytes * 8.0) / tot_params, 4),
        }
        m_p = g_dir / "manifest.json"
        m_p.write_text(json.dumps(manifest, indent=2))
        subprocess.run(["rclone", "copy", *RCLONE_FLAGS, str(m_p), f"{CKPT_BASE}/{v_name}"], check=True)
        exact_variants[v_name] = {
            "params": tot_params,
            "bytes": st_bytes,
            "gb": manifest["total_disk_gb"],
            "bpw": manifest["effective_bpw"],
        }
        print(f"[Globals] {v_name}: {st_bytes:,} bytes ({manifest['total_disk_gb']:.3f} GiB, {manifest['effective_bpw']} BPW)", flush=True)

    # Verify Size Gate (< 19.811 GiB for v02_sweetspot + Engram-3B)
    res_e3 = subprocess.run(["rclone", "lsjson", *RCLONE_FLAGS, f"{CKPT_BASE}/engram_pack_3b"], capture_output=True, text=True, check=True)
    e3_bytes = sum(int(item["Size"]) for item in json.loads(res_e3.stdout) if item["Name"].endswith(".safetensors"))
    res_e25 = subprocess.run(["rclone", "lsjson", *RCLONE_FLAGS, f"{CKPT_BASE}/v02_engram_pack_25b"], capture_output=True, text=True, check=True)
    e25_bytes = sum(int(item["Size"]) for item in json.loads(res_e25.stdout) if item["Name"].endswith(".safetensors"))
    ss_tot_gib = (exact_variants["v02_sweetspot"]["bytes"] + e3_bytes) / (1024**3)
    print(f"[Size Gate] v02_sweetspot + Engram-3B = {ss_tot_gib:.4f} GiB (must be < 19.811 GiB)", flush=True)
    assert ss_tot_gib < 19.811, f"Size Gate FAILED: {ss_tot_gib:.4f} GiB >= 19.811 GiB!"

    audit_p = Path("/content/v02_stage2_audit.json")
    audit_p.write_text(json.dumps({
        "version": "v0.2",
        "variants": exact_variants,
        "engram_3b_bytes": e3_bytes,
        "engram_3b_gb": round(e3_bytes / (1024**3), 3),
        "engram_25b_bytes": e25_bytes,
        "engram_25b_gb": round(e25_bytes / (1024**3), 3),
        "sweetspot_plus_engram3b_gb": round(ss_tot_gib, 4),
    }, indent=2))
    subprocess.run(["rclone", "mkdir", *RCLONE_FLAGS, f"{DRIVE_BASE}/results"], check=True)
    subprocess.run(["rclone", "copy", *RCLONE_FLAGS, str(audit_p), f"{DRIVE_BASE}/results"], check=True)
    shutil.rmtree("/content/hf_cache", ignore_errors=True)
    shutil.rmtree("/content/out_globals", ignore_errors=True)
    os.makedirs("/content/hf_cache", exist_ok=True)
    del global_t
    gc.collect()


def build_clean_code_corpus(tokenizer, out_path: Path) -> list[dict]:
    """Build 12 unique, non-duplicated held-out Python code docs (6 HumanEval + 6 MBPP test)."""
    if out_path.exists():
        docs = torch.load(out_path, map_location="cpu")
        assert len(docs) == 12
        return docs

    from datasets import load_dataset

    docs: list[dict] = []
    seen_texts: set[str] = set()

    ds_he = load_dataset("openai/openai_humaneval", split="test")
    he_cnt = 0
    for r in ds_he:
        txt = (r["prompt"] + r["canonical_solution"]).strip()
        if len(txt) < 120 or txt in seen_texts:
            continue
        seen_texts.add(txt)
        ids = tokenizer(txt, return_tensors="pt", truncation=True, max_length=512)["input_ids"][0]
        if ids.numel() < 40:
            continue
        docs.append({"domain": "humaneval_test", "doc_id": f"he_{he_cnt}", "text": txt, "input_ids": ids})
        he_cnt += 1
        if he_cnt >= 6:
            break
    assert he_cnt == 6, f"HumanEval test stream failed: got {he_cnt}/6 unique docs (no silent fallback allowed)."

    ds_mbpp = load_dataset("google-research-datasets/mbpp", "full", split="test")
    mbpp_cnt = 0
    for r in ds_mbpp:
        txt = f"# {r['text'].strip()}\n{r['code'].strip()}"
        if len(txt) < 120 or txt in seen_texts:
            continue
        seen_texts.add(txt)
        ids = tokenizer(txt, return_tensors="pt", truncation=True, max_length=512)["input_ids"][0]
        if ids.numel() < 40:
            continue
        docs.append({"domain": "mbpp_test", "doc_id": f"mbpp_{mbpp_cnt}", "text": txt, "input_ids": ids})
        mbpp_cnt += 1
        if mbpp_cnt >= 6:
            break
    assert mbpp_cnt == 6, f"MBPP full/test stream failed: got {mbpp_cnt}/6 unique docs (no silent fallback allowed)."
    assert len({d["text"] for d in docs}) == 12, "Duplicate code templates detected!"

    torch.save(docs, out_path)
    return docs


def _eval_kld_and_clean_code(
    model,
    tag: str,
    variant: str,
    engram_tag: str,
    manifest: dict,
    engram_bytes: int,
    docs: list[dict],
    anchor_records: list[dict],
    clean_code_docs: list[dict],
    device: str,
) -> dict:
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
            del hs
            if device == "cuda" and d["input_ids"].numel() >= 2048:
                torch.cuda.empty_cache()

        # Clean held-out code NLL/PPL (HumanEval test + MBPP full/test)
        code_nlls_by_dom: dict[str, list[float]] = {}
        all_code_nll: list[float] = []
        for cd in clean_code_docs:
            ids = cd["input_ids"].unsqueeze(0).to(device)
            hs = model.model(ids, use_cache=False).last_hidden_state[:, :-1]
            targets = ids[0, 1:].long()
            for t0 in range(0, hs.shape[1], 256):
                t1 = min(t0 + 256, hs.shape[1])
                logits_c = model.lm_head(hs[:, t0:t1]).float().squeeze(0)
                nll = F.cross_entropy(logits_c, targets[t0:t1], reduction="none").cpu().tolist()
                code_nlls_by_dom.setdefault(cd["domain"], []).extend(nll)
                all_code_nll.extend(nll)
            del hs

    mean_nll = float(np.mean(all_code_nll))
    return {
        "tag": tag,
        "version": "v0.2",
        "backend": "squish",
        "variant": variant,
        "engram_tag": engram_tag,
        "backbone_gb": manifest["total_disk_gb"],
        "engram_gb": round(engram_bytes / (1024**3), 3),
        "effective_bpw": manifest["effective_bpw"],
        "total_gb": round((manifest["total_disk_bytes"] + engram_bytes) / (1024**3), 3),
        "kld_overall": paired_bootstrap_ci(all_kld),
        "flip_overall": paired_bootstrap_ci(all_flip),
        "kld_by_domain": {dom: paired_bootstrap_ci(v) for dom, v in by_domain_kld.items()},
        "flip_by_domain": {dom: paired_bootstrap_ci(v) for dom, v in by_domain_flip.items()},
        "clean_code_nll": paired_bootstrap_ci(all_code_nll),
        "clean_code_ppl": round(math.exp(mean_nll), 4),
        "clean_code_by_domain": {
            dom: {"nll": paired_bootstrap_ci(v), "ppl": round(math.exp(float(np.mean(v))), 4)}
            for dom, v in code_nlls_by_dom.items()
        },
        "raw_token_klds": all_kld,
        "raw_token_flips": all_flip,
        "raw_clean_code_nlls": all_code_nll,
    }


def main() -> None:
    t0 = time.time()
    _install_chunked_sdpa(q_chunk=512)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB", flush=True)

    _ensure_v02_globals_and_manifests(device)

    from transformers import AutoTokenizer

    eval_dir = Path("/content/eval_kld")
    eval_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rclone", "copy", *RCLONE_FLAGS, f"{DRIVE_BASE}/eval_cache/", str(eval_dir)], check=True)

    corpus_p = eval_dir / "kld_corpus.pt"
    anchor_p = eval_dir / "anchor_top64.pt"
    assert corpus_p.exists() and anchor_p.exists(), "Frozen v0.1 kld_corpus.pt and anchor_top64.pt must exist on Drive!"
    docs = torch.load(corpus_p, map_location="cpu")
    anchor_records = torch.load(anchor_p, map_location="cpu")
    print(f"Loaded frozen v0.1 anchor ({sum(int(a['top_idx'].shape[0]) for a in anchor_records)} tokens).", flush=True)

    tok = AutoTokenizer.from_pretrained(REPO_ID, trust_remote_code=True)
    clean_code_p = eval_dir / "v02_clean_code_corpus.pt"
    clean_code_docs = build_clean_code_corpus(tok, clean_code_p)
    subprocess.run(["rclone", "copy", *RCLONE_FLAGS, str(clean_code_p), f"{DRIVE_BASE}/eval_cache/"], check=True)
    print(f"Clean held-out code corpus ready: {len(clean_code_docs)} unique docs, {sum(int(d['input_ids'].numel()-1) for d in clean_code_docs)} tokens.", flush=True)

    # Sync both Engram packs once
    e3_dir = Path("/content/eval_ckpt/engram_pack_3b")
    e25_dir = Path("/content/eval_ckpt/v02_engram_pack_25b")
    e3_dir.mkdir(parents=True, exist_ok=True)
    e25_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rclone", "copy", *RCLONE_FLAGS, f"{DRIVE_BASE}/checkpoints/engram_pack_3b", str(e3_dir)], check=True)
    subprocess.run(["rclone", "copy", *RCLONE_FLAGS, f"{DRIVE_BASE}/checkpoints/v02_engram_pack_25b", str(e25_dir)], check=True)
    e3_bytes = sum(p.stat().st_size for p in e3_dir.glob("*.safetensors"))
    e25_bytes = sum(p.stat().st_size for p in e25_dir.glob("*.safetensors"))

    existing_res = _rclone_lsf(f"{DRIVE_BASE}/results")
    plan = [
        ("v02_sweetspot", [
            ("v02_sweetspot_engram3b", "engram_3b", e3_dir, e3_bytes),
            ("v02_sweetspot_engram25b", "engram_25b", e25_dir, e25_bytes),
        ]),
        ("v02_ultra", [
            ("v02_ultra_engram3b", "engram_3b", e3_dir, e3_bytes),
            ("v02_ultra_engram25b", "engram_25b", e25_dir, e25_bytes),
        ]),
    ]

    for variant, configs in plan:
        pending = [c for c in configs if f"kld_{c[0]}.json" not in existing_res]
        if not pending:
            print(f"[SKIP] All configs for {variant} already uploaded.", flush=True)
            continue

        ckpt_local = Path(f"/content/eval_ckpt/{variant}")
        ckpt_local.mkdir(parents=True, exist_ok=True)
        subprocess.run(["rclone", "copy", *RCLONE_FLAGS, f"{DRIVE_BASE}/checkpoints/{variant}", str(ckpt_local)], check=True)
        manifest = json.loads((ckpt_local / "manifest.json").read_text())

        first_edir = pending[0][2]
        print(f"\n=== Loading {variant} ({manifest['total_disk_gb']} GiB backbone) ===", flush=True)
        model = load_squish_qwen4(ckpt_local, engram_dir=first_edir, device=device, dtype=torch.bfloat16)

        for tag, etag, edir, ebytes in pending:
            # In-memory Engram swap (zero backbone reload!)
            model.model.layers[1].ple.ple_embedding.ngram_embedding.load_engram_dir(edir)
            res = _eval_kld_and_clean_code(
                model, tag, variant, etag, manifest, ebytes, docs, anchor_records, clean_code_docs, device
            )
            out_p = Path(f"/content/kld_{tag}.json")
            out_p.write_text(json.dumps(res, indent=2))
            subprocess.run(["rclone", "copy", *RCLONE_FLAGS, str(out_p), f"{DRIVE_BASE}/results"], check=True)
            print(
                f"[DONE] {tag} | Size={res['total_gb']} GiB | "
                f"KLD={res['kld_overall']['mean']:.4f} | Flip={res['flip_overall']['mean']*100:.2f}% | "
                f"CleanCode PPL={res['clean_code_ppl']:.4f}",
                flush=True,
            )

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        subprocess.run(["rm", "-rf", str(ckpt_local)], check=False)

    print(f"\n=== Stage 3 v0.2 Evaluation Suite COMPLETE in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
