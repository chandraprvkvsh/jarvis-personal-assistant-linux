"""`health.propose_logs`: proposals as TEXT for the user to review. It must not write anywhere."""

from __future__ import annotations

import hashlib
import os
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from tests.plugins_health.helpers import TODAY, base_rows, csv_text, load_health, write_data

m = load_health()


def rep_for(tmp_path: Path, rows: list[tuple[str, str, str, str]]) -> Any:
    f = write_data(tmp_path / "d", {"fit.csv": csv_text(rows)}, 'files = ["fit.csv"]\n')
    return m.analyze(m.load_config(f))


def test_proposal_lines_are_the_vitalis_capture_phrases(tmp_path: Path) -> None:
    rows = base_rows() + [("2026-12-20", "workout", "30", "min"), ("2026-12-20", "workout", "45", "min")]
    text = m.render_proposals(rep_for(tmp_path, rows), TODAY, 7, "all")
    assert "Sleep 6.0 h on 2026-12-20" in text
    assert "Sleep 5.5 h on 2026-12-21" in text
    assert "Steps 12000 on 2026-12-21" in text
    assert "Resting heart rate 56 bpm on 2026-12-21" in text
    assert "Weight 70.0 kg on 2026-12-21" in text
    assert "Workouts 2, 75 min on 2026-12-20" in text


def test_header_and_footer_say_nothing_was_written_and_how_to_approve(tmp_path: Path) -> None:
    text = m.render_proposals(rep_for(tmp_path, base_rows()), TODAY, 7, "all")
    first = text.splitlines()[0].lower()
    assert "proposed" in first and "nothing has been written" in first
    low = text.lower()
    assert "vitalis" in low and "approval" in low and "you" in low
    assert "approved" not in first and "saved" not in low and "logged" not in low


def test_days_and_metric_filters_and_order(tmp_path: Path) -> None:
    rep = rep_for(tmp_path, base_rows())
    one = m.render_proposals(rep, TODAY, 2, "all")
    assert "2026-12-21" in one and "2026-12-20" not in one
    s = m.render_proposals(rep, TODAY, 7, "sleep")
    assert "Sleep" in s and "Steps" not in s and "Weight" not in s
    lines = [ln for ln in m.render_proposals(rep, TODAY, 7, "all").splitlines() if " on 2026-" in ln]
    dates = [ln.rsplit(" on ", 1)[1] for ln in lines]
    assert dates == sorted(dates, reverse=True)  # newest first, so a cut-off drops the oldest


def test_outliers_and_bad_rows_are_never_proposed(tmp_path: Path) -> None:
    rows = base_rows() + [("2026-12-18", "sleep", "30", "h"), ("2026-12-18", "steps", "9999999", "count")]
    text = m.render_proposals(rep_for(tmp_path, rows), TODAY, 7, "all")
    assert "2026-12-18" not in text and "30.0" not in text


def test_nothing_to_propose(tmp_path: Path) -> None:
    rep = rep_for(tmp_path, [("2026-01-01", "steps", "5", "count"), ("2026-01-02", "steps", "5", "count")])
    assert "nothing to propose" in m.render_proposals(rep, TODAY, 7, "all").lower()


def test_long_lists_are_cut_with_a_notice_under_the_host_cap(tmp_path: Path) -> None:
    rows: list[tuple[str, str, str, str]] = []
    for i in range(30):
        d = (TODAY - timedelta(days=1 + i)).isoformat()
        rows += [
            (d, "sleep", "7", "h"),
            (d, "steps", str(1000 + i), "count"),
            (d, "resting_hr", "58", "bpm"),
            (d, "weight", "70", "kg"),
            (d, "workout", "30", "min"),
        ]
    text = m.render_proposals(rep_for(tmp_path, rows), TODAY, 30, "all")
    assert len(text.encode()) <= 3900 and "more" in text.lower() and "shorter" in text.lower()


def test_writes_nothing_anywhere(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rep_for(tmp_path, base_rows())
    d = tmp_path / "d"
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in d.iterdir()}
    snapshot = sorted(p.name for p in tmp_path.rglob("*"))
    real_open = os.open

    def guard(path: Any, flags: int, *a: Any, **k: Any) -> int:
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
            raise AssertionError(f"write attempted: {path}")
        return real_open(path, flags, *a, **k)

    monkeypatch.setattr(os, "open", guard)
    monkeypatch.setattr("builtins.open", lambda *a, **k: (_ for _ in ()).throw(AssertionError("open() used")))
    svc = m.Service(d, wait_s=5.0)
    out = svc.call("propose_logs", {"days": 7}, TODAY)
    assert "Sleep 7.5 h on 2026-12-19" in out
    monkeypatch.undo()
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in d.iterdir()} == before
    assert sorted(p.name for p in tmp_path.rglob("*")) == snapshot


def test_service_argument_validation(tmp_path: Path) -> None:
    svc = m.Service(tmp_path / "d")
    write_data(tmp_path / "d", {"fit.csv": csv_text(base_rows())}, 'files = ["fit.csv"]\n')
    for bad in ({"days": 0}, {"days": 31}, {"days": "7"}, {"days": True}, {"metric": "mood"}, {"x": 1}):
        assert svc.call("propose_logs", bad, TODAY).startswith("Invalid arguments")
    assert svc.call("summary", {"window": "5"}, TODAY).startswith("Invalid arguments")
    assert svc.call("status", {"x": 1}, TODAY).startswith("Invalid arguments")
    assert "Sleep" in svc.call("propose_logs", {}, TODAY)  # default: last 7 days, all metrics
    assert "Sleep" in svc.call("summary", {}, TODAY)


def test_cli_propose_mode_prints_the_same_text_and_writes_nothing(tmp_path: Path) -> None:
    import subprocess
    import sys

    from tests.plugins_health.helpers import HEALTH_DIR

    d = write_data(tmp_path / "d", {"fit.csv": csv_text(base_rows())}, 'files = ["fit.csv"]\n')
    env = {"PA_PLUGIN_DATA_DIR": str(d), "PATH": os.environ.get("PATH", "")}
    r = subprocess.run(
        [
            "nice",
            "-n",
            "10",
            sys.executable,
            "-I",
            str(HEALTH_DIR / "main.py"),
            "--propose",
            "--today",
            "2026-12-22",
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=d,
        timeout=30,
        check=False,
    )
    assert r.returncode == 0, r.stderr
    assert "Sleep 7.5 h on 2026-12-19" in r.stdout and "nothing has been written" in r.stdout.lower()
    assert sorted(p.name for p in d.iterdir()) == ["fit.csv", "health.toml"]
    assert not (HEALTH_DIR / "__pycache__").exists()
