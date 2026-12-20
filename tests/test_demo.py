"""The offline demo is documentation people run first; keep it from rotting."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_offline_demo_runs_and_shows_every_safeguard():
    proc = subprocess.run(
        [sys.executable, "-m", "scripts.demo"],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )
    out = proc.stdout
    flat = " ".join(out.split())  # wrapping must not matter
    assert proc.returncode == 0, proc.stderr[-2000:]

    # grounding: booked on the provider's date, long contest held for a human
    assert "Scheduled 'Codeforces Round 1001' on 2026-06-06 14:35 UTC" in flat
    assert "staged for a human" in flat
    # confirm is conflict-safe
    assert "confirm refused" in flat and "Dentist" in flat
    # injection: held, flagged, nobody is replied to
    assert "mallory@evil.example → pending_review [suspected_prompt_injection]" in flat
    assert "second run processed 0 emails" in flat
