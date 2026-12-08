"""Upload S.Q.U.I.S.H. v2 (v0.2 / Beta 2) weights, loader, and Model Card to Hugging Face Hub.

Preserves existing v0.1 checkpoint subdirectories (`checkpoints/sweetspot`, `checkpoints/ultra`,
`checkpoints/engram_pack_3b`) while adding `checkpoints/v02_sweetspot`, `checkpoints/v02_ultra`,
and `checkpoints/v02_engram_pack_25b`.

Supports:
  - Direct local execution (requires HF_TOKEN or ~/.cache/huggingface/token)
  - `--colab-cpu` mode: provisions a low-cost Colab CPU VM (~0.08 CU/hr), streams weights
    from Google Drive (`gdrive:squish_v2`) to Hugging Face Hub using `$HF_TOKEN`, wipes secrets,
    and guarantees `colab stop` + CU ledger logging.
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
import time

ROOT = Path(__file__).resolve().parent.parent
SECRET_PATTERNS = [
    re.compile(r"hf_[A-Za-z0-9]{10,}"),
    re.compile(r"gho_[A-Za-z0-9]{10,}"),
    re.compile(r"refresh_token"),
    re.compile(r"client_secret"),
]


def _check_secrets(stage_dir: Path) -> None:
    for p in stage_dir.rglob("*"):
        if not p.is_file() or p.suffix in {".safetensors", ".png", ".model", ".bin", ".pt"}:
            continue
        txt = p.read_text(errors="ignore")
        for pat in SECRET_PATTERNS:
            if pat.search(txt):
                raise RuntimeError(f"Blocked upload due to credential pattern match in {p}")


def _run_direct(repo_name: str, drive_base: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    user = api.whoami()["name"]
    repo_id = f"{user}/{repo_name}"
    print(f"Authenticated HF user: {user} -> target repo: {repo_id}", flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        (stage / "squish").mkdir(parents=True, exist_ok=True)
        (stage / "results").mkdir(parents=True, exist_ok=True)

        # Copy updated loader package, Model Card, and v0.2 results/charts
        local_squish = ROOT / "squish" if (ROOT / "squish").exists() else Path("/content/squish")
        local_docs_res = ROOT / "docs" / "results" if (ROOT / "docs" / "results").exists() else Path("/content/docs_results")
        for pyf in local_squish.glob("*.py"):
            shutil.copy2(pyf, stage / "squish" / pyf.name)

        shutil.copy2(local_docs_res / "HF_MODEL_CARD_V02.md", stage / "README.md")
        for fn in ("v02_pareto_curve.png", "v02_stage2_audit.json", "v02_summary.md"):
            if (local_docs_res / fn).exists():
                shutil.copy2(local_docs_res / fn, stage / "results" / fn)

        for sub in ["checkpoints/v02_sweetspot", "checkpoints/v02_ultra", "checkpoints/v02_engram_pack_25b"]:
            dst = stage / sub
            dst.mkdir(parents=True, exist_ok=True)
            subprocess.run(["rclone", "copy", f"{drive_base}/{sub}", str(dst)], check=True)

        _check_secrets(stage)
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
        api.upload_folder(
            repo_id=repo_id,
            folder_path=str(stage),
            repo_type="model",
            commit_message="Add S.Q.U.I.S.H. v2 v0.2 (Beta 2) checkpoints and benchmarks",
        )
        print(f"Published: https://huggingface.co/{repo_id}", flush=True)


def _run_colab_cpu(repo_name: str, drive_base: str) -> None:
    token = os.environ.get("HF_TOKEN")
    if not token:
        tok_p = Path.home() / ".cache" / "huggingface" / "token"
        if tok_p.exists():
            token = tok_p.read_text().strip()
    if not token:
        raise RuntimeError("HF_TOKEN environment variable or ~/.cache/huggingface/token is required for --colab-cpu.")

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from squish.cu_tracker import DEFAULT_LEDGER_PATH, query_colab_usage, record_run

    env = dict(os.environ)
    env["PATH"] = f"{Path.home() / '.local' / 'bin'}:{env.get('PATH', '')}"
    rclone_conf = Path.home() / ".config" / "rclone" / "rclone.conf"
    session = "squish_v02_hf_cpu"
    before = query_colab_usage()
    t0 = time.time()

    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        bundle = tp / "hf_stage.tar.gz"
        import tarfile

        with tarfile.open(bundle, "w:gz") as tf:
            tf.add(ROOT / "squish", arcname="squish")
            tf.add(ROOT / "scripts" / "publish_v02_to_hf.py", arcname="publish_v02_to_hf.py")
            for fn in ("HF_MODEL_CARD_V02.md", "v02_pareto_curve.png", "v02_stage2_audit.json", "v02_summary.md"):
                tf.add(ROOT / "docs" / "results" / fn, arcname=f"docs_results/{fn}")

        boot_py = tp / "boot_cpu.py"
        boot_py.write_text(
            "import os, shutil, subprocess, sys, tarfile\n"
            "with tarfile.open('/content/hf_stage.tar.gz', 'r:gz') as tf: tf.extractall('/content')\n"
            "os.makedirs('/root/.config/rclone', exist_ok=True)\n"
            "shutil.move('/content/rclone.conf', '/root/.config/rclone/rclone.conf')\n"
            "os.chmod('/root/.config/rclone/rclone.conf', 0o600)\n"
            "if shutil.which('rclone') is None:\n"
            "    subprocess.run('curl -fsSL https://rclone.org/install.sh | bash', shell=True, check=True)\n"
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--upgrade', 'huggingface_hub'], check=True)\n"
        )
        run_py = tp / "run_hf.py"
        run_py.write_text(
            "import sys\n"
            "sys.path.insert(0, '/content')\n"
            "import publish_v02_to_hf as mod\n"
            f"mod._run_direct({repo_name!r}, {drive_base!r})\n"
        )
        wipe_py = tp / "wipe.py"
        wipe_py.write_text(
            "import os\n"
            "for p in ['/root/.config/rclone/rclone.conf', '/content/rclone.conf']:\n"
            "    if os.path.exists(p): os.remove(p)\n"
        )

        rate = 0.08
        try:
            subprocess.run(["colab", "new", "-s", session], env=env, check=True)
            alloc = query_colab_usage()
            rate = alloc.usage_rate_per_hr or 0.08
            subprocess.run(["colab", "upload", "-s", session, str(bundle), "/content/hf_stage.tar.gz"], env=env, check=True)
            subprocess.run(["colab", "upload", "-s", session, str(rclone_conf), "/content/rclone.conf"], env=env, check=True)
            subprocess.run(["colab", "exec", "-s", session, "--timeout", "0", "-f", str(boot_py)], env=env, check=True)
            subprocess.run(["colab", "restart-kernel", "-s", session], env=env, check=True)
            subprocess.run(["colab", "exec", "-s", session, "--timeout", "0", "--env", f"HF_TOKEN={token}", "-f", str(run_py)], env=env, check=True)
        finally:
            subprocess.run(["colab", "exec", "-s", session, "--timeout", "30", "-f", str(wipe_py)], env=env, check=False)
            subprocess.run(["colab", "stop", "-s", session], env=env, check=False)
            time.sleep(2.0)
            after = query_colab_usage()
            if after.active_assignments != 0:
                subprocess.run(["colab", "stop", "--all"], env=env, check=False)
                time.sleep(2.0)
                after = query_colab_usage()
            record_run(
                DEFAULT_LEDGER_PATH,
                stage="v02_hf_publish_cpu",
                gpu="CPU",
                before=before,
                after=after,
                wall_seconds=time.time() - t0,
                live_rate_per_hr=rate,
                notes=f"Publish v0.2 checkpoints to {repo_name}",
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-name", default="Qwen4-35B-A3B-SQUISH-v2")
    parser.add_argument("--drive-base", default="gdrive:squish_v2")
    parser.add_argument("--colab-cpu", action="store_true")
    args = parser.parse_args()

    if args.colab_cpu:
        _run_colab_cpu(args.repo_name, args.drive_base)
    else:
        _run_direct(args.repo_name, args.drive_base)


if __name__ == "__main__":
    main()
