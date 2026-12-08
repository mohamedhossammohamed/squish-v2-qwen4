"""Unit tests for Colab Compute Unit (CU) telemetry tracker."""

from __future__ import annotations

import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from squish.cu_tracker import (  # noqa: E402
    ColabUsageSnapshot,
    format_ledger_summary,
    load_ledger,
    parse_colab_usage,
    record_run,
)


def test_parse_colab_usage() -> None:
    sample = (
        "Current balance: 198.42 compute units\n"
        "Usage rate: 2.15/hr\n"
        "Active assignments: 1\n"
    )
    snap = parse_colab_usage(sample, timestamp_utc="2026-12-07T18:50:00+00:00")
    assert math.isclose(snap.balance_cu, 198.42)
    assert math.isclose(snap.usage_rate_per_hr, 2.15)
    assert snap.active_assignments == 1


def test_record_run_dual_accounting_and_leak_detection(tmp_path: Path) -> None:
    ledger = tmp_path / "cu_ledger.jsonl"
    before = ColabUsageSnapshot("2026-12-07T18:40:00+00:00", 200.00, 0.0, 0)
    after_ok = ColabUsageSnapshot("2026-12-07T18:43:00+00:00", 199.90, 0.0, 0)

    e1 = record_run(
        ledger,
        stage="stage1_l4",
        gpu="L4",
        before=before,
        after=after_ok,
        wall_seconds=180.0,
        live_rate_per_hr=2.10,
        notes="4-layer micro-ablation",
    )
    assert math.isclose(e1["api_delta_cu"], 0.10, abs_tol=1e-4)
    assert math.isclose(e1["estimated_cu"], 0.105, abs_tol=1e-4)
    assert e1["leak_warning"] is False

    # Verify leak warning triggers when active_assignments > 0
    after_leak = ColabUsageSnapshot("2026-12-07T18:45:00+00:00", 199.85, 2.10, 1)
    e2 = record_run(
        ledger,
        stage="stage2_test",
        gpu="L4",
        before=after_ok,
        after=after_leak,
        wall_seconds=120.0,
    )
    assert e2["leak_warning"] is True

    rows = load_ledger(ledger)
    assert len(rows) == 2

    summary = format_ledger_summary(ledger, monthly_cap_cu=60.0)
    assert "stage1_l4" in summary
    assert "YES (1)" in summary
    assert "199.85" in summary
