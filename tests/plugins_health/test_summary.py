"""`health.summary` and the context-pack items: numbers, windows, trend wording, no advice, no diagnosis, no target."""

from __future__ import annotations

import re
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest
from tests.plugins_health.helpers import TODAY, base_rows, csv_text, load_health, write_data
from tests.plugins_health.test_apple_fixtures import iphone_week, long_export

m = load_health()

BANNED = re.compile(
    r"(?i)\b(should|recommend\w*|target|goal|healthy|unhealthy|normal|abnormal|diagnos\w*|doctor|physician|advice|"
    r"advise|risk|disease|deficit|insomnia|apnea|tachycardia|bradycardia|too (?:little|much|low|high)|good|bad|poor|"
    r"great|excellent|improv\w*|worsen\w*|concern\w*|worry|worried|must|need to|aim|ideal|optimal)\b"
)


def run_csv(tmp_path: Path, rows: list[tuple[str, str, str, str]]) -> Any:
    f = write_data(tmp_path / "d", {"fit.csv": csv_text(rows)}, 'files = ["fit.csv"]\n')
    return m.analyze(m.load_config(f))


def series(
    metric: str, values: list[float], unit: str, end: date = TODAY - timedelta(days=1)
) -> list[tuple[str, str, str, str]]:
    n = len(values)
    return [
        ((end - timedelta(days=n - 1 - i)).isoformat(), metric, str(v), unit) for i, v in enumerate(values)
    ]


def test_exact_numbers_in_the_seven_day_window(tmp_path: Path) -> None:
    rep = run_csv(tmp_path, series("sleep", [7, 7, 7, 6, 6, 6], "h"))  # 12-16..12-21
    text = m.render_summary(rep, TODAY, "7")
    assert "avg 6.5" in text and "min 6.0" in text and "max 7.0" in text
    assert "6 of 7 days" in text
    assert "lower" in text  # earlier part of the window averaged more than the recent part


def test_trend_up_down_flat_and_not_enough_days(tmp_path: Path) -> None:
    up = m.render_summary(
        run_csv(tmp_path, series("steps", [1000, 1000, 1000, 5000, 5000, 5000], "count")), TODAY, "7"
    )
    assert "higher" in up
    flat = m.render_summary(run_csv(tmp_path, series("sleep", [7, 8, 7, 8, 7, 8], "h")), TODAY, "7")
    assert "no clear change" in flat
    few = m.render_summary(run_csv(tmp_path, series("sleep", [7, 6], "h")), TODAY, "7")
    assert "not enough days" in few.lower()


def test_trend_always_carries_a_plain_uncertainty_note(tmp_path: Path) -> None:
    text = m.render_summary(run_csv(tmp_path, series("sleep", [7, 7, 7, 6, 6, 6], "h")), TODAY, "all")
    assert re.search(r"rough|uncertain|can change|few days", text, re.I)
    assert "diagnos" not in text.lower()


def test_windows_7_14_30_days_with_data(tmp_path: Path) -> None:
    rep = m.analyze(m.load_config(write_data(tmp_path / "d", {"export.xml": long_export()})))
    text = m.render_summary(rep, TODAY, "all")
    for w in ("7 days", "14 days", "30 days"):
        assert w in text
    assert "6 of 7 days" in text and "13 of 14 days" in text and "29 of 30 days" in text
    only7 = m.render_summary(rep, TODAY, "7")
    assert "14 days" not in only7 and "30 days" not in only7


def test_data_outside_the_window_is_not_used_and_stale_data_is_said(tmp_path: Path) -> None:
    rep = run_csv(tmp_path, series("sleep", [7, 7, 7], "h", end=TODAY - timedelta(days=12)))
    t7 = m.render_summary(rep, TODAY, "7")
    assert "0 of 7 days" in t7 and "avg" not in t7
    assert "latest data" in t7.lower() and "12" in t7  # said plainly, no invented numbers
    t14 = m.render_summary(rep, TODAY, "14")
    assert "2 of 14 days" in t14


def test_metrics_without_data_are_left_out_not_zeroed(tmp_path: Path) -> None:
    text = m.render_summary(run_csv(tmp_path, series("steps", [1000, 2000, 3000], "count")), TODAY, "all")
    assert "Steps" in text and "Sleep" not in text and "Weight" not in text


def test_outliers_are_flagged_in_the_summary(tmp_path: Path) -> None:
    rows = series("sleep", [7, 7, 7, 7, 7, 7], "h") + [
        ("2026-12-15", "sleep", "30", "h"),
        ("2026-12-14", "resting_hr", "300", "bpm"),
    ]
    rep = run_csv(tmp_path, rows)
    assert rep.outliers == {"sleep": 1, "resting_hr": 1}
    text = m.render_summary(rep, TODAY, "all")
    assert "2 values excluded as implausible" in text


def test_no_data_at_all_says_so(tmp_path: Path) -> None:
    with pytest.raises(m.Refusal) as e:  # nothing this plug-in reads: a refusal, not an empty success
        run_csv(tmp_path, [("2026-12-20", "blood_glucose", "5", "mmol")])
    assert "no rows" in str(e.value).lower()


@pytest.mark.parametrize("which", ["csv", "iphone", "long"])
def test_wording_has_no_advice_diagnosis_target_or_judgement(tmp_path: Path, which: str) -> None:
    if which == "csv":
        rep = run_csv(tmp_path, base_rows())
    else:
        xml = iphone_week() if which == "iphone" else long_export()
        rep = m.analyze(m.load_config(write_data(tmp_path / "d", {"export.xml": xml})))
    texts = [m.render_summary(rep, TODAY, w) for w in ("all", "7", "14", "30")]
    texts += [m.render_status(rep), m.render_proposals(rep, TODAY, 7, "all")]
    texts += [i["text"] for i in m.source_items(rep, TODAY)]
    for t in texts:
        assert not BANNED.search(t), BANNED.search(t)


def test_summary_fits_the_host_cap(tmp_path: Path) -> None:
    rep = m.analyze(m.load_config(write_data(tmp_path / "d", {"export.xml": long_export()})))
    assert len(m.render_summary(rep, TODAY, "all").encode()) <= 3900


def test_source_items_one_per_metric_family_numbers_only(tmp_path: Path) -> None:
    rep = m.analyze(m.load_config(write_data(tmp_path / "d", {"export.xml": iphone_week()})))
    items = m.source_items(rep, TODAY)
    assert [i["id"] for i in items] == ["sleep", "heart", "activity", "weight"]
    assert all(len(i["text"]) <= 500 and set(i) == {"id", "text"} for i in items)
    sleep = items[0]["text"]
    assert "6.6" in sleep and "hours" in sleep
    assert "8083" in items[2]["text"] and "workouts" in items[2]["text"]
    assert "58.7" in items[1]["text"]
    for i in items:
        assert not BANNED.search(i["text"])


def test_source_items_only_for_families_with_data_and_none_when_empty(tmp_path: Path) -> None:
    rep = run_csv(tmp_path, series("steps", [1000, 2000, 3000], "count"))
    assert [i["id"] for i in m.source_items(rep, TODAY)] == ["activity"]
    rep2 = run_csv(
        tmp_path, [("2026-01-01", "steps", "5", "count")] * 1 + [("2026-01-02", "steps", "6", "count")] * 1
    )
    assert (
        m.source_items(rep2, TODAY) == []
    )  # nothing in the last 30 days: no context line rather than stale numbers
