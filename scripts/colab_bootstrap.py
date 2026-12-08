"""One-shot Colab VM dependency & archive bootstrap (run before `colab restart-kernel`)."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile


def main() -> None:
    if os.path.exists("/content/squish_pkg.tar.gz"):
        with tarfile.open("/content/squish_pkg.tar.gz", "r:gz") as tf:
            tf.extractall("/content")

    if os.path.exists("/content/rclone.conf"):
        rc_dst = Path("/root/.config/rclone/rclone.conf")
        rc_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move("/content/rclone.conf", rc_dst)
        os.chmod(rc_dst, 0o600)

    os.environ["UV_CACHE_DIR"] = "/content/uv_cache"
    os.makedirs(os.environ["UV_CACHE_DIR"], exist_ok=True)

    if shutil.which("uv") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)

    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "-q",
            "--system",
            "--upgrade",
            "git+https://github.com/huggingface/transformers.git",
            "huggingface_hub",
            "safetensors",
            "scipy",
            "datasets",
            "requests",
            "tiktoken",
            "sentencepiece",
            "protobuf",
            "blobfile",
            "xgrammar",
        ],
        check=True,
    )

    if shutil.which("rclone") is None:
        subprocess.run("curl -fsSL https://rclone.org/install.sh | bash", shell=True, check=True)

    res = subprocess.run(
        [
            sys.executable,
            "-c",
            "import transformers, huggingface_hub, tiktoken; "
            "assert hasattr(transformers, 'Qwen4MoeForConditionalGeneration'); "
            "tok = transformers.AutoTokenizer.from_pretrained('Qwen/Qwen4-35B-A3B', trust_remote_code=True); "
            "print('Bootstrap OK:', transformers.__version__, len(tok))",
        ],
        capture_output=True,
        text=True,
    )
    print(res.stdout, flush=True)
    if res.returncode != 0:
        print(res.stderr, file=sys.stderr, flush=True)
        raise RuntimeError(f"Bootstrap verification failed with code {res.returncode}")


if __name__ == "__main__":
    main()
