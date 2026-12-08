"""Rigorous Colab Compute Unit (CU) telemetry tracker backed by `colab usage`."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys

DEFAULT_LEDGER_PATH = (
    Path(__file__).resolve().parent.parent / "docs" / "results" / "cu_ledger.jsonl"
)

_BALANCE_RE = re.compile(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", re.I)
_RATE_RE = re.compile(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)\s*/hr", re.I)
_ASSIGN_RE = re.compile(r"Active assignments:\s*([0-9]+)", re.I)


@dataclass
class ColabUsageSnapshot:
    """Point-in-time snapshot parsed directly from `colab usage`."""

    timestamp_utc: str
    balance_cu: float
    usage_rate_per_hr: float
    active_assignments: int


def parse_colab_usage(raw_text: str, timestamp_utc: str | None = None) -> ColabUsageSnapshot:
    """Parse stdout from `colab usage` into a ColabUsageSnapshot."""
    m_bal = _BALANCE_RE.search(raw_text)
    m_rate = _RATE_RE.search(raw_text)
    m_assign = _ASSIGN_RE.search(raw_text)
    if not (m_bal and m_rate and m_assign):
        raise ValueError(f"Unexpected `colab usage` output format:\n{raw_text}")

    ts = timestamp_utc or datetime.now(timezone.utc).isoformat(timespec="seconds")
    return ColabUsageSnapshot(
        timestamp_utc=ts,
        balance_cu=float(m_bal.group(1)),
        usage_rate_per_hr=float(m_rate.group(1)),
        active_assignments=int(m_assign.group(1)),
    )


def query_colab_usage(timeout_s: float = 15.0) -> ColabUsageSnapshot:
    """Query Google Colab's live usage endpoint via `colab usage`."""
    env = dict(os.environ)
    local_bin = str(Path.home() / ".local" / "bin")
    if local_bin not in env.get("PATH", ""):
        env["PATH"] = f"{local_bin}:{env.get('PATH', '')}"

    res = subprocess.run(
        ["colab", "usage"],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        env=env,
        check=True,
    )
    return parse_colab_usage(res.stdout)


def record_run(
    ledger_path: str | Path,
    stage: str,
    gpu: str,
    before: ColabUsageSnapshot,
    after: ColabUsageSnapshot,
    wall_seconds: float,
    live_rate_per_hr: float | None = None,
    notes: str = "",
) -> dict:
    """Append a verified CU run entry to the JSONL ledger."""
    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    api_delta_cu = round(max(0.0, before.balance_cu - after.balance_cu), 4)
    rate_used = (
        float(live_rate_per_hr)
        if live_rate_per_hr is not None
        else max(before.usage_rate_per_hr, after.usage_rate_per_hr)
    )
    est_cu = round((rate_used * max(0.0, float(wall_seconds))) / 3600.0, 4)

    entry = {
        "stage": stage,
        "gpu": gpu,
        "started_utc": before.timestamp_utc,
        "ended_utc": after.timestamp_utc,
        "wall_seconds": round(float(wall_seconds), 2),
        "balance_before_cu": before.balance_cu,
        "balance_after_cu": after.balance_cu,
        "api_delta_cu": api_delta_cu,
        "live_rate_per_hr": rate_used,
        "estimated_cu": est_cu,
        "active_assignments_after": after.active_assignments,
        "leak_warning": after.active_assignments > 0,
        "notes": notes,
        "before_raw": asdict(before),
        "after_raw": asdict(after),
    }

    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def load_ledger(ledger_path: str | Path = DEFAULT_LEDGER_PATH) -> list[dict]:
    """Load all recorded CU entries from JSONL."""
    path = Path(ledger_path)
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def format_ledger_summary(
    ledger_path: str | Path = DEFAULT_LEDGER_PATH,
    monthly_cap_cu: float = 60.0,
) -> str:
    """Render a concise Markdown CU accounting table + budget headroom."""
    rows = load_ledger(ledger_path)
    if not rows:
        return "No Colab runs logged yet."

    lines = [
        "| Stage | GPU | Wall (s) | Rate (/hr) | API Delta (CU) | Est. (CU) | Balance After | Leak? |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    tot_api = 0.0
    tot_est = 0.0
    for r in rows:
        tot_api += float(r["api_delta_cu"])
        tot_est += float(r["estimated_cu"])
        leak = f"YES ({r['active_assignments_after']})" if r.get("leak_warning") else "0"
        lines.append(
            f"| {r['stage']} | {r['gpu']} | {r['wall_seconds']:.1f} | "
            f"{r['live_rate_per_hr']:.2f} | {r['api_delta_cu']:.4f} | "
            f"{r['estimated_cu']:.4f} | {r['balance_after_cu']:.2f} | {leak} |"
        )

    latest_bal = rows[-1]["balance_after_cu"]
    headroom = monthly_cap_cu - max(tot_api, tot_est)
    lines.append("")
    lines.append(
        f"**Totals:** API-verified = `{tot_api:.4f} CU` | Rate-estimated = `{tot_est:.4f} CU` | "
        f"Latest balance = `{latest_bal:.2f} CU` | Headroom vs {monthly_cap_cu:.0f} CU cap = `{headroom:.2f} CU`"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    cmd = args[0] if args else "snapshot"
    if cmd == "snapshot":
        snap = query_colab_usage()
        print(json.dumps(asdict(snap), indent=2))
        return 0
    if cmd == "summary":
        path = Path(args[1]) if len(args) > 1 else DEFAULT_LEDGER_PATH
        print(format_ledger_summary(path))
        return 0
    print("Usage: python3 -m squish.cu_tracker [snapshot | summary [ledger_path]]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
