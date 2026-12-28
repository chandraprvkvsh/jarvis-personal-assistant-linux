"""Five realistic SYNTHETIC Apple Health exports (generated here, never real data) with hand-computed expectations."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest
from tests.plugins_health.helpers import (
    ASLEEP,
    CANARY,
    MASS,
    RHR,
    SLEEP,
    STEPS,
    TODAY,
    apple,
    load_health,
    night_records,
    rec,
    ts,
    workout,
    write_data,
)

m = load_health()


def D(day: int, month: int = 12) -> date:
    return date(2026, month, day)


def run(tmp_path: Path, xml: bytes, toml: str | None = None) -> Any:
    f = write_data(tmp_path / "d", {"export.xml": xml}, toml)
    return m.analyze(m.load_config(f))


def steps_day(d: date, total: int, source: str) -> list[str]:
    a, b = total // 2, total // 4
    parts = [a, b, total - a - b]
    return [
        rec(STEPS, ts(d, h), ts(d, h + 1), str(p), "count", source=source)
        for h, p in zip((8, 12, 18), parts, strict=True)
    ]


# --------------------------------------------------------------------------- 1: iPhone + Watch week
def iphone_week() -> bytes:
    recs: list[str] = []
    asleep = {16: 420, 17: 390, 18: 330, 19: 480, 20: 330, 21: 420}
    for day, mins in asleep.items():
        recs += night_records(D(day), mins)
    iphone = {16: 8000, 17: 6000, 18: 12000, 19: 7000, 20: 5000, 21: 9000}
    watch = {16: 7000, 17: 6500, 18: 11000, 19: 7500, 20: 4000, 21: 9500}
    for day in iphone:
        recs += steps_day(D(day), iphone[day], "Phone") + steps_day(D(day), watch[day], "Watch")
    hr = {16: 58, 17: 60, 18: 57, 19: 59, 20: 61, 21: 56}
    for day, v in hr.items():
        recs.append(rec(RHR, ts(D(day), 6), ts(D(day), 6, 1), str(v), "count/min"))
    recs.append(recs[-5])  # an exact duplicate of the 17th's resting rate record
    recs.append(rec(RHR, ts(D(18), 6, 5), ts(D(18), 6, 6), "59", "count/min", source="Watch"))
    recs.append(rec(MASS, ts(D(16), 7), ts(D(16), 7), "176.3698", "lb"))
    recs.append(rec(MASS, ts(D(21), 7), ts(D(21), 7), "154.3236", "lb"))
    wos = [
        workout("HKWorkoutActivityTypeRunning", ts(D(17), 7), ts(D(17), 7, 30), "30", source="Watch"),
        workout("HKWorkoutActivityTypeRunning", ts(D(17), 7), ts(D(17), 7, 30), "30", source="Phone"),
        workout("HKWorkoutActivityTypeCycling", ts(D(19), 18), ts(D(19), 18, 45), "45"),
        workout("HKWorkoutActivityTypeWalking", ts(D(19), 19, 30), ts(D(19), 19, 50), "20"),
        workout("HKWorkoutActivityTypeYoga", ts(D(21), 7), ts(D(21), 8), "3600", unit="sec"),
    ]
    return apple(recs, wos)


def test_fixture1_iphone_and_watch_week(tmp_path: Path) -> None:
    rep = run(tmp_path, iphone_week())
    d = rep.days
    # overlapping stages and a second source collapse to the union: 7.0, 6.5, 5.5, 8.0, 5.5, 7.0 h by WAKE date
    assert d["sleep"] == {D(16): 7.0, D(17): 6.5, D(18): 5.5, D(19): 8.0, D(20): 5.5, D(21): 7.0}
    # steps: the higher of the two overlapping sources per day, never the sum
    assert d["steps"] == {D(16): 8000, D(17): 6500, D(18): 12000, D(19): 7500, D(20): 5000, D(21): 9500}
    assert (
        d["resting_hr"][D(18)] == 58.0 and d["resting_hr"][D(17)] == 60.0
    )  # mean of two sources; dup dropped
    assert rep.duplicates >= 1
    assert d["weight"][D(16)] == pytest.approx(80.0, abs=0.001) and d["weight"][D(21)] == pytest.approx(
        70.0, abs=0.001
    )
    assert d["workout_count"] == {D(17): 1, D(19): 2, D(21): 1}  # the Watch+Phone run is ONE workout
    assert d["workout_minutes"] == {D(17): 30.0, D(19): 65.0, D(21): 60.0}
    assert rep.error_count == 0 and rep.outliers == {}
    assert rep.first_date == D(16) and rep.last_date == D(21)


def test_fixture1_summary_numbers(tmp_path: Path) -> None:
    rep = run(tmp_path, iphone_week())
    text = m.render_summary(rep, TODAY, "7")
    assert "6.6" in text and "5.5" in text and "8.0" in text  # sleep avg 39.5/6, min, max
    assert "8083" in text  # steps avg 48500/6
    assert "58.7" in text  # resting rate avg 352/6
    assert "6 of 7 days" in text
    assert "4 workouts" in text and "155" in text
    assert "75.0" in text  # weight


# --------------------------------------------------------------------------- 2: three sources + exact duplicates
def test_fixture2_many_sources_and_exact_duplicates(tmp_path: Path) -> None:
    d = D(20)
    a = steps_day(d, 3000, "A")
    recs = a + [a[0], a[0]] + steps_day(d, 4000, "B") + steps_day(d, 3500, "C")
    recs += [rec(STEPS, ts(D(21), 9), ts(D(21), 10), "2000", "count", source="A")]
    rep = run(tmp_path, apple(recs))
    assert rep.days["steps"] == {D(20): 4000.0, D(21): 2000.0}
    assert rep.duplicates == 2
    assert rep.overlap_days == 1  # one day where several sources overlapped (highest used)


# --------------------------------------------------------------------------- 3: DST nights
def dst_export() -> bytes:
    recs = [
        # spring forward 2026-03-08 (US): 22:00 EST to 07:00 EDT is 8 elapsed hours
        rec(SLEEP, "2026-03-07 22:00:00 -0500", "2026-03-08 07:00:00 -0400", ASLEEP["core"]),
        # fall back 22:00 EDT to 07:00 EST is 10 elapsed hours
        rec(SLEEP, "2026-10-31 22:00:00 -0400", "2026-11-01 07:00:00 -0500", ASLEEP["core"]),
        rec(SLEEP, "2026-11-02 23:00:00 -0500", "2026-11-03 06:00:00 -0500", ASLEEP["core"]),
        # exported in UTC: wakes 2026-03-14 04:30Z = 2026-03-14 00:30 EDT -> wake date 14th in New York
        rec(SLEEP, "2026-03-13 20:30:00 +0000", "2026-03-14 04:30:00 +0000", ASLEEP["core"]),
        # UTC-recorded wake at 2026-11-08 03:00Z = 2026-11-07 22:00 EST: wake date is the 7th in New York
        rec(SLEEP, "2026-11-07 20:00:00 +0000", "2026-11-08 03:00:00 +0000", ASLEEP["core"]),
        # 03:30Z on Nov 1 is 23:30 EDT on Oct 31
        rec(STEPS, "2026-11-01 03:30:00 +0000", "2026-11-01 03:40:00 +0000", "500", "count"),
    ]
    return apple(recs)


def test_fixture3_dst_with_each_records_own_offset(tmp_path: Path) -> None:
    rep = run(tmp_path, dst_export())
    s = rep.days["sleep"]
    assert s[date(2026, 3, 8)] == 8.0
    assert s[date(2026, 11, 1)] == 10.0
    assert s[date(2026, 11, 3)] == 7.0
    assert s[date(2026, 3, 14)] == 8.0 and s[date(2026, 11, 8)] == 7.0  # offset +0000: bucketed as recorded
    assert rep.days["steps"] == {date(2026, 11, 1): 500.0}


def test_fixture3_dst_with_a_configured_timezone(tmp_path: Path) -> None:
    rep = run(tmp_path, dst_export(), 'timezone = "America/New_York"\n')
    s = rep.days["sleep"]
    assert s[date(2026, 3, 8)] == 8.0 and s[date(2026, 11, 1)] == 10.0 and s[date(2026, 11, 3)] == 7.0
    assert s[date(2026, 3, 14)] == 8.0  # 00:30 EDT on the 14th
    assert s[date(2026, 11, 7)] == 7.0 and date(2026, 11, 8) not in s  # 22:00 EST on the 7th, not UTC's 8th
    assert rep.days["steps"] == {date(2026, 10, 31): 500.0}


def test_fixture3_wall_clock_midnight_gap_night_is_one_session(tmp_path: Path) -> None:
    recs = [
        rec(SLEEP, "2026-12-19 23:00:00 -0800", "2026-12-20 02:00:00 -0800", ASLEEP["core"]),
        rec(
            SLEEP, "2026-12-20 02:20:00 -0800", "2026-12-20 06:20:00 -0800", ASLEEP["rem"]
        ),  # 20 min awake gap
    ]
    rep = run(tmp_path, apple(recs))
    assert rep.days["sleep"] == {D(20): 7.0}  # asleep time only (3 h + 4 h), one night, wake date the 20th


def test_two_separate_sleeps_same_wake_date_add_up_and_far_apart_nights_do_not(tmp_path: Path) -> None:
    recs = [
        rec(SLEEP, "2026-12-19 23:00:00 -0800", "2026-12-20 06:00:00 -0800", ASLEEP["core"]),
        rec(
            SLEEP, "2026-12-20 14:00:00 -0800", "2026-12-20 14:30:00 -0800", ASLEEP["legacy"]
        ),  # a nap, same day
        rec(SLEEP, "2026-12-20 23:00:00 -0800", "2026-12-21 05:00:00 -0800", ASLEEP["core"]),
    ]
    rep = run(tmp_path, apple(recs))
    assert rep.days["sleep"] == {D(20): 7.5, D(21): 6.0}


def test_in_bed_and_awake_alone_are_not_sleep(tmp_path: Path) -> None:
    recs = night_records(D(20), 360, dup=False)
    only_bed = [r for r in recs if "InBed" in r or "Awake" in r]
    rep = run(tmp_path, apple(only_bed))
    assert rep.days["sleep"] == {}


# --------------------------------------------------------------------------- 4: messy export
def messy() -> tuple[bytes, dict[str, str]]:
    d = D(20)
    marks: dict[str, str] = {}

    def add(key: str, r: str) -> str:
        marks[key] = r
        return r

    recs = [
        rec(STEPS, ts(d, 9), ts(d, 10), "1000", "count", source=CANARY, device=CANARY, meta=CANARY),
        add("badval", rec(STEPS, ts(d, 11), ts(d, 12), "abc", "count")),
        add("baddate", rec(STEPS, "garbage-date-zz", ts(d, 12), "5", "count")),
        add(
            "noend", f' <Record type="{STEPS}" sourceName="x" unit="count" startDate="{ts(d, 9)}" value="5"/>'
        ),
        add("neg", rec(STEPS, ts(d, 13), ts(d, 14), "-50", "count")),
        add("formula", rec(STEPS, ts(d, 15), ts(d, 16), "=1+1", "count", source="=cmd|' /C calc'!A0")),
        add("fdate", rec(STEPS, "=HYPERLINK('http://x')", ts(d, 16), "5", "count")),
        add("bigsteps", rec(STEPS, ts(D(19), 9), ts(D(19), 10), "5000000", "count")),
        add("hr400", rec(RHR, ts(d, 6), ts(d, 6, 1), "400", "count/min")),
        add("hr0", rec(RHR, ts(D(19), 6), ts(D(19), 6, 1), "0", "count/min")),
        rec(RHR, ts(D(18), 6), ts(D(18), 6, 1), "55", "count/min"),
        add("sleep30", rec(SLEEP, ts(D(18), 10), ts(D(19), 16), ASLEEP["core"])),
        add("mass5", rec(MASS, ts(d, 7), ts(d, 7), "5", "kg")),
        add("massunit", rec(MASS, ts(d, 7), ts(d, 7), "70", "stone")),
        rec("HKQuantityTypeIdentifierHeight", ts(d, 7), ts(d, 7), "180", "cm"),
    ]
    wos = [
        add("wo0", workout("HKWorkoutActivityTypeRunning", ts(d, 7), ts(d, 7, 30), "0")),
        add("wounit", workout("HKWorkoutActivityTypeRunning", ts(d, 8), ts(d, 9), "30", unit="fortnights")),
        workout("HKWorkoutActivityTypeRunning", ts(d, 17), ts(d, 17, 30), "30", source=CANARY, note=CANARY),
    ]
    return apple(recs, wos, me=CANARY), marks


def line_of(xml: bytes, needle: str) -> int:
    for i, ln in enumerate(xml.decode().splitlines(), 1):
        if needle in ln:
            return i
    raise AssertionError(needle)


def test_fixture4_messy_rows_are_reported_with_line_numbers_not_dropped_silently(tmp_path: Path) -> None:
    xml, marks = messy()
    rep = run(tmp_path, xml)
    lines = {e.line for e in rep.errors}
    expect = {
        line_of(xml, 'value="abc"'),
        line_of(xml, 'startDate="garbage-date-zz"'),
        line_of(xml, 'sourceName="x" unit="count"'),
        line_of(xml, 'value="-50"'),
        line_of(xml, 'value="=1+1"'),
        line_of(xml, "HYPERLINK"),
        line_of(xml, 'unit="stone"'),
        line_of(xml, 'duration="0"'),
        line_of(xml, 'durationUnit="fortnights"'),
    }
    assert lines == expect and rep.error_count == len(expect)
    for e in rep.errors:
        assert len(e.echo) <= 40 and not e.echo.startswith(("=", "+", "-", "@"))
        assert not any(c in e.echo for c in "=<>\"'")
    # good data survives
    assert rep.days["steps"][D(20)] == 1000.0
    assert rep.days["workout_count"][D(20)] == 1 and rep.days["workout_minutes"][D(20)] == 30.0
    assert rep.days["resting_hr"] == {D(18): 55.0}
    # outliers are excluded AND counted, per metric
    assert rep.outliers == {"steps": 1, "resting_hr": 2, "sleep": 1, "weight": 1}
    assert (
        D(19) not in rep.days["steps"] and D(19) not in rep.days["sleep"] and D(20) not in rep.days["weight"]
    )


def test_fixture4_nothing_private_or_hostile_in_any_output(tmp_path: Path) -> None:
    xml, _ = messy()
    rep = run(tmp_path, xml)
    outs = [
        m.render_summary(rep, TODAY, "all"),
        m.render_status(rep),
        m.render_proposals(rep, TODAY, 14, "all"),
        "\n".join(i["text"] for i in m.source_items(rep, TODAY)),
        repr(rep),
    ]
    for o in outs:
        assert CANARY not in o and "cmd" not in o and "calc" not in o
        assert "iPhone" not in o and "Watch" not in o and "Phone" not in o
        for ln in o.splitlines():
            assert not ln.lstrip().startswith(("=", "+", "@"))
    status = m.render_status(rep)
    assert "9 rows could not be parsed" in status
    assert "implausible" in status and "5" in status  # five outliers (1+2+1+1) flagged, not silent


# --------------------------------------------------------------------------- 5: long export with a known trend
def long_export() -> bytes:
    recs: list[str] = []
    for i in range(0, 40):  # i days back from yesterday (12-21); sleep 6.0 h + 0.1 h per day back
        wake = TODAY - timedelta(days=1 + i)
        recs += night_records(wake, 360 + 6 * i, dup=False)
        recs.append(rec(STEPS, ts(wake, 9), ts(wake, 10), str(5000 + 100 * i), "count"))
    return apple(recs)


def test_fixture5_long_export_windows(tmp_path: Path) -> None:
    rep = run(tmp_path, long_export())
    assert len(rep.days["sleep"]) == 40
    assert rep.days["sleep"][TODAY - timedelta(days=1)] == 6.0
    assert rep.days["sleep"][TODAY - timedelta(days=11)] == 7.0
    text = m.render_summary(rep, TODAY, "all")
    # 7-day window = 12-16..12-22: i=0..5 -> avg 6.25 ; 14-day: i=0..12 -> 6.6 ; 30-day: i=0..28 -> 7.4
    assert "6.3" in text or "6.2" in text  # 6.25
    assert "6.6" in text and "7.4" in text
    assert "6 of 7" in text and "13 of 14" in text and "29 of 30" in text
