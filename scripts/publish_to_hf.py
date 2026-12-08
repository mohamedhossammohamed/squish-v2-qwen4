"""Stage or publish the S.Q.U.I.S.H. v2 Qwen4-35B-A3B release candidate to Hugging Face Hub.

Reads HF token strictly from environment (`HF_TOKEN`) or `~/.cache/huggingface/token`,
stages weights + Engram-Pack + loader in a temporary directory, runs pre-upload secret checks,
and pushes to `<hf_username>/Qwen4-35B-A3B-SQUISH-v2` via `upload_folder`.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


SECRET_PATTERNS = [re.compile(r"hf_[A-Za-z0-9]{10,}"), re.compile(r"gho_[A-Za-z0-9]{10,}")]


def _check_secrets(stage_dir: Path) -> None:
    for p in stage_dir.rglob("*"):
        if not p.is_file() or p.suffix in {".safetensors", ".png", ".model", ".bin", ".pt"}:
            continue
        txt = p.read_text(errors="ignore")
        for pat in SECRET_PATTERNS:
            if pat.search(txt):
                raise RuntimeError(f"Blocked upload due to credential pattern match in {p}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-name", default="Qwen4-35B-A3B-SQUISH-v2")
    parser.add_argument("--drive-base", default="gdrive:squish_v2")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    from huggingface_hub import HfApi

    api = HfApi()
    user = api.whoami()["name"]
    repo_id = f"{user}/{args.repo_name}"
    print(f"Authenticated HF user: {user} -> target repo: {repo_id}", flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        subprocess.run(["rclone", "copy", f"{args.drive_base}/release_candidate/", str(stage)], check=True)
        for sub in ["checkpoints/sweetspot", "checkpoints/ultra", "checkpoints/engram_pack_3b"]:
            dst = stage / sub
            dst.mkdir(parents=True, exist_ok=True)
            subprocess.run(["rclone", "copy", f"{args.drive_base}/{sub}", str(dst)], check=True)

        _check_secrets(stage)
        api.create_repo(repo_id=repo_id, repo_type="model", private=args.private, exist_ok=True)
        api.upload_folder(repo_id=repo_id, folder_path=str(stage), repo_type="model", commit_message="Publish S.Q.U.I.S.H. v2 prototype and empirical benchmarks")
        print(f"Published: https://huggingface.co/{repo_id}", flush=True)


if __name__ == "__main__":
    main()
