"""Host-side Colab controller for S.Q.U.I.S.H. v2 (v0.2) with guaranteed teardown & dual CU accounting."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from squish.cu_tracker import (  # noqa: E402
    DEFAULT_LEDGER_PATH,
    load_ledger,
    query_colab_usage,
    record_run,
)

V02_START_BALANCE_CU = 184.85
V02_HARD_CAP_CU = 30.0
V02_PREFLIGHT_BUFFER_CU = 2.0


def _colab_env() -> dict[str, str]:
    env = dict(os.environ)
    local_bin = str(Path.home() / ".local" / "bin")
    if local_bin not in env.get("PATH", ""):
        env["PATH"] = f"{local_bin}:{env.get('PATH', '')}"
    return env


def _run_with_retry(
    cmd: list[str], env: dict[str, str], retries: int = 4, delay: float = 5.0
) -> None:
    """Retry a Colab CLI command with exponential backoff on transient DNS/SSL errors."""
    for attempt in range(retries):
        try:
            subprocess.run(cmd, env=env, check=True)
            return
        except subprocess.CalledProcessError:
            if attempt + 1 >= retries:
                raise
            wait_s = delay * (2 ** attempt)
            print(f"[Retry] Command failed ({cmd[0]} {cmd[1]}); retrying in {wait_s:.0f}s...", flush=True)
            time.sleep(wait_s)


def _query_usage_with_retry(retries: int = 3, delay: float = 5.0):
    for attempt in range(retries):
        try:
            return query_colab_usage()
        except Exception:
            if attempt + 1 >= retries:
                raise
            time.sleep(delay)


def _check_v02_budget_gate() -> float:
    snap = query_colab_usage()
    if snap.active_assignments > 0:
        raise RuntimeError(f"Refusing to launch: {snap.active_assignments} active Colab assignments detected!")
    rows = [r for r in load_ledger(DEFAULT_LEDGER_PATH) if str(r.get("stage", "")).startswith("v02_")]
    est_sum = sum(float(r.get("estimated_cu", 0.0)) for r in rows)
    api_spent = max(0.0, V02_START_BALANCE_CU - snap.balance_cu)
    spent = max(api_spent, est_sum)
    limit = V02_HARD_CAP_CU - V02_PREFLIGHT_BUFFER_CU
    print(
        f"[Budget Gate] balance={snap.balance_cu:.2f} CU | v0.2 api_spent={api_spent:.2f} CU | "
        f"v0.2 est_sum={est_sum:.2f} CU | limit={limit:.2f} CU",
        flush=True,
    )
    if spent >= limit:
        raise RuntimeError(f"Pre-flight CU budget gate tripped: {spent:.2f} >= {limit:.2f} CU")
    return snap.balance_cu


def _pack_code_tarball(dst: Path) -> Path:
    def _filter(ti: tarfile.TarInfo):
        if "__pycache__" in ti.name or ti.name.endswith(".pyc"):
            return None
        return ti

    with tarfile.open(dst, "w:gz") as tf:
        tf.add(ROOT / "squish", arcname="squish", filter=_filter)
        tf.add(ROOT / "scripts", arcname="scripts", filter=_filter)
    return dst


def _allocate_vm(session: str, prefer_high_mem: bool, env: dict[str, str], rounds: int = 3) -> str:
    cascade = [
        ("L4", ["colab", "new", "-s", session, "--gpu", "L4"]),
        ("T4-highmem", ["colab", "new", "-s", session, "--gpu", "T4", "--high-mem"]),
        ("T4", ["colab", "new", "-s", session, "--gpu", "T4"]),
    ]
    if not prefer_high_mem:
        cascade = [cascade[0], cascade[2], cascade[1]]

    last_err = ""
    for rnd in range(rounds):
        for gpu_label, cmd in cascade:
            print(f"[Alloc round {rnd + 1}/{rounds}] Trying {gpu_label}: {' '.join(cmd)}", flush=True)
            res = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if res.returncode == 0:
                print(f"[Alloc] Acquired {gpu_label} ({session})", flush=True)
                return gpu_label
            last_err = res.stderr or res.stdout
            print(f"[Alloc] {gpu_label} unavailable: {last_err.strip()[:200]}", flush=True)
            # Clean up any server-side session that succeeded despite a client timeout
            subprocess.run(["colab", "stop", "-s", session], env=env, capture_output=True, text=True)
        if rnd + 1 < rounds:
            print("[Alloc] Waiting 15s before next allocation round...", flush=True)
            time.sleep(15.0)
    raise RuntimeError(f"All GPU allocations failed: {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, help="Ledger stage tag (must start with v02_)")
    parser.add_argument("--session", required=True, help="Colab session name")
    parser.add_argument("--module", required=True, help="Python module to invoke (e.g. scripts.stage2_v02_quantize)")
    parser.add_argument("--module-args", default="", help="Space-separated args passed as sys.argv to module.main()")
    parser.add_argument("--high-mem", action="store_true", help="Prefer T4 --high-mem over standard T4 if L4 unavailable")
    parser.add_argument("--download-results", nargs="*", default=[], help="Drive result filenames to pull to docs/results/")
    args = parser.parse_args()

    if not args.stage.startswith("v02_"):
        raise ValueError("--stage must start with 'v02_' for v0.2 budget tracking")

    env = _colab_env()
    _check_v02_budget_gate()
    before_snap = query_colab_usage()

    rclone_conf = Path.home() / ".config" / "rclone" / "rclone.conf"
    if not rclone_conf.exists():
        raise FileNotFoundError(f"Missing rclone.conf at {rclone_conf}")

    gpu_label = "unknown"
    live_rate = 0.0
    t_start = time.time()

    with tempfile.TemporaryDirectory() as tmpd:
        tmp_path = Path(tmpd)
        pkg_tar = _pack_code_tarball(tmp_path / "squish_pkg.tar.gz")
        runner_py = tmp_path / "run_entry.py"
        mod_args = shlex.split(args.module_args) if args.module_args else []
        runner_py.write_text(
            "import sys\n"
            "if '/content' not in sys.path:\n"
            "    sys.path.insert(0, '/content')\n"
            f"sys.argv = [{args.module!r}] + {mod_args!r}\n"
            f"import {args.module} as target_mod\n"
            "target_mod.main()\n"
        )
        wipe_py = tmp_path / "wipe_secrets.py"
        wipe_py.write_text(
            "import os, shutil\n"
            "for p in ['/root/.config/rclone/rclone.conf', '/content/rclone.conf']:\n"
            "    if os.path.exists(p): os.remove(p)\n"
            "print('Secrets wiped.')\n"
        )

        try:
            gpu_label = _allocate_vm(args.session, prefer_high_mem=args.high_mem, env=env)
            alloc_snap = query_colab_usage()
            live_rate = alloc_snap.usage_rate_per_hr
            print(f"[Telemetry] Live rate={live_rate:.2f} CU/hr | Active={alloc_snap.active_assignments}", flush=True)

            # Upload tarball + rclone.conf
            _run_with_retry(["colab", "upload", "-s", args.session, str(pkg_tar), "/content/squish_pkg.tar.gz"], env=env)
            _run_with_retry(["colab", "upload", "-s", args.session, str(rclone_conf), "/content/rclone.conf"], env=env)

            # Bootstrap dependencies + restart kernel
            print("[Bootstrap] Installing dependencies & verifying Qwen4...", flush=True)
            subprocess.run(
                ["colab", "exec", "-s", args.session, "--timeout", "0", "-f", str(ROOT / "scripts" / "colab_bootstrap.py")],
                env=env,
                check=True,
            )
            print("[Bootstrap] Restarting kernel...", flush=True)
            _run_with_retry(["colab", "restart-kernel", "-s", args.session], env=env)

            # Execute main workload directly via -f
            print(f"[Run] Executing {args.module} {args.module_args}...", flush=True)
            subprocess.run(
                ["colab", "exec", "-s", args.session, "--timeout", "0", "-f", str(runner_py)],
                env=env,
                check=True,
            )
        finally:
            try:
                subprocess.run(
                    ["colab", "exec", "-s", args.session, "--timeout", "30", "-f", str(wipe_py)],
                    env=env,
                    check=False,
                )
            except Exception:
                pass
            print(f"[Teardown] Stopping {args.session}...", flush=True)
            res_stop = subprocess.run(["colab", "stop", "-s", args.session], env=env, check=False)
            if res_stop.returncode != 0:
                subprocess.run(["colab", "stop", "--all"], env=env, check=False)
            time.sleep(2.0)
            after_snap = _query_usage_with_retry()
            if after_snap.active_assignments != 0:
                print("[WARN] Active assignments > 0 after stop! Running colab stop --all...", flush=True)
                subprocess.run(["colab", "stop", "--all"], env=env, check=False)
                time.sleep(3.0)
                after_snap = _query_usage_with_retry()
            wall_s = time.time() - t_start
            entry = record_run(
                DEFAULT_LEDGER_PATH,
                stage=args.stage,
                gpu=gpu_label,
                before=before_snap,
                after=after_snap,
                wall_seconds=wall_s,
                live_rate_per_hr=live_rate,
                notes=f"{args.module} {args.module_args}",
            )
            print(f"[CU Ledger] Recorded: {json.dumps({k: entry[k] for k in ('stage','gpu','wall_seconds','api_delta_cu','estimated_cu','balance_after_cu','active_assignments_after')})}", flush=True)

    # Pull any requested small JSON result files from Drive to local docs/results/
    if args.download_results:
        out_dir = ROOT / "docs" / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        for fname in args.download_results:
            subprocess.run(["rclone", "copy", f"gdrive:squish_v2/results/{fname}", str(out_dir)], check=True)
            print(f"[Sync] Pulled docs/results/{fname}", flush=True)


if __name__ == "__main__":
    main()
