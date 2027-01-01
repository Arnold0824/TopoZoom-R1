"""End-to-end test invoking scripts/run_synthetic_smoke.py --synthetic."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_run_synthetic_smoke_cli() -> None:
    script = REPO_ROOT / "scripts" / "run_synthetic_smoke.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--synthetic", "--seed", "20261227"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["status"] == "PASS"
    assert payload["topocanvas"]["hf_ratio"] > 1.5
    assert payload["ceg_grpo"]["reward_genuine"] > payload["ceg_grpo"]["reward_direct"]
    assert payload["selective_risk"]["sgr_oos_risk_pct"] <= 15.0
    assert payload["selective_risk"]["crc_ucb_risk_pct"] <= 5.0
