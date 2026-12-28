"""Google Fit / Fitbit style long CSV: date, metric, value, unit, with a configurable column map. Every variant of
the same three days must give the same numbers (HAND VALUES in helpers.BASE_*)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pytest
from tests.plugins_health.helpers import (
    BASE_DAYS,
    BASE_RHR,
    BASE_SLEEP,
    BASE_STEPS,
    CANARY,
    TODAY,
    base_rows,
    csv_text,
    load_health,
    write_data,
)

m = load_health()


def run(tmp_path: Path, data: bytes | str, toml: str = "", name: str = "fit.csv") -> Any:
    f = write_data(tmp_path / "d", {name: data}, f'files = ["{name}"]\n{toml}')
    return m.analyze(m.load_config(f))


def check_base(rep: Any) -> None:
    assert rep.days["sleep"] == dict(zip(BASE_DAYS, BASE_SLEEP, strict=True))
    assert rep.days["steps"] == dict(zip(BASE_DAYS, BASE_STEPS, strict=True))
    assert rep.days["resting_hr"] == dict(zip(BASE_DAYS, BASE_RHR, strict=True))
    assert rep.days["weight"] == {BASE_DAYS[2]: pytest.approx(70.0)}
    assert rep.error_count == 0 and rep.outliers == {}


def test_plain_iso(tmp_path: Path) -> None:
    check_base(run(tmp_path, csv_text(base_rows())))


def test_semicolon_tab_bom_crlf_quotes(tmp_path: Path) -> None:
    rows = base_rows()
    check_base(run(tmp_path, csv_text(rows, delim=";")))
    check_base(run(tmp_path, csv_text(rows, delim="\t")))
    check_base(run(tmp_path, b"\xef\xbb\xbf" + csv_text(rows).encode()))
    check_base(run(tmp_path, csv_text(rows).replace("\n", "\r\n")))
    quoted = "\n".join('"' + '","'.join(ln.split(",")) + '"' for ln in csv_text(rows).splitlines()) + "\n"
    check_base(run(tmp_path, quoted))


def test_header_is_case_and_space_insensitive_and_extra_columns_ignored(tmp_path: Path) -> None:
    rows = [(*r, "note", CANARY) for r in base_rows()]
    text = "  DATE , Metric,VALUE ,unit,Comment,Device\n" + "".join(
        ",".join(r[:4] + (r[4], r[5])) + "\n" for r in rows
    )
    check_base(run(tmp_path, text))


def test_custom_column_map(tmp_path: Path) -> None:
    text = csv_text(base_rows(), header="day,type,amount,uom")
    toml = 'date_column = "day"\nmetric_column = "type"\nvalue_column = "amount"\nunit_column = "uom"\n'
    check_base(run(tmp_path, text, toml))


def test_missing_mapped_column_is_refused_naming_it(tmp_path: Path) -> None:
    with pytest.raises(m.Refusal) as e:
        run(tmp_path, csv_text(base_rows(), header="Day,Metric,Value,Unit"))
    assert "Date" in str(e.value)


@pytest.mark.parametrize(
    ("fmt", "toml"),
    [
        ("%d/%m/%Y", 'date_format = "dmy"'),
        ("%m/%d/%Y", 'date_format = "mdy"'),
        ("%d.%m.%Y", 'date_format = "dmy"'),
        ("%Y/%m/%d", ""),
        ("%Y%m%d", ""),
        ("%Y-%m-%dT00:00:00Z", ""),
        ("%Y-%m-%d 07:30:00", ""),
        ("%Y-%m-%dT07:30:00+01:00", ""),
    ],
)
def test_date_formats(tmp_path: Path, fmt: str, toml: str) -> None:
    check_base(run(tmp_path, csv_text(base_rows(fmt)), toml))


def test_ambiguous_dates_are_refused_not_guessed(tmp_path: Path) -> None:
    rows = [("03/04/2026", "steps", "100", "count"), ("05/06/2026", "steps", "100", "count")]
    with pytest.raises(m.Refusal) as e:
        run(tmp_path, csv_text(rows))
    assert "date_format" in str(e.value)
    # day > 12 would disambiguate one row but not the file: still refuses unless configured
    rows2 = [("21/12/2026", "steps", "100", "count"), ("03/04/2026", "steps", "100", "count")]
    with pytest.raises(m.Refusal):
        run(tmp_path, csv_text(rows2))
    rep = run(tmp_path, csv_text(rows2), 'date_format = "dmy"')
    assert rep.days["steps"] == {date(2026, 12, 21): 100.0, date(2026, 4, 3): 100.0}


@pytest.mark.parametrize(
    ("metric", "value", "unit", "key", "want"),
    [
        ("sleep", "450", "min", "sleep", 7.5),
        ("sleep", "450", "minutes", "sleep", 7.5),
        ("sleep", "27000", "s", "sleep", 7.5),
        ("sleep", "27000", "seconds", "sleep", 7.5),
        ("sleep", "7.5", "hours", "sleep", 7.5),
        ("sleep", "7.5", "hr", "sleep", 7.5),
        ("sleep", "7.5", "", "sleep", 7.5),  # no unit: hours
        ("weight", "154.3236", "lb", "weight", 70.0),
        ("weight", "154.3236", "lbs", "weight", 70.0),
        ("weight", "70000", "g", "weight", 70.0),
        ("weight", "70", "kg", "weight", 70.0),
        ("resting heart rate", "58", "bpm", "resting_hr", 58.0),
        ("Resting_HR", "58", "count/min", "resting_hr", 58.0),
        ("RHR", "58", "", "resting_hr", 58.0),
        ("Step Count", "1000", "steps", "steps", 1000.0),
        ("sleep_duration", "7.5", "h", "sleep", 7.5),
    ],
)
def test_unit_conversion_and_metric_aliases(
    tmp_path: Path, metric: str, value: str, unit: str, key: str, want: float
) -> None:
    rep = run(tmp_path, csv_text([("2026-12-20", metric, value, unit)]))
    assert rep.days[key] == {date(2026, 12, 20): pytest.approx(want, abs=0.001)}


def test_wrong_unit_for_the_metric_is_a_row_error(tmp_path: Path) -> None:
    rows = [("2026-12-20", "sleep", "7", "kg")] + [
        (f"2026-12-{d}", "steps", "5", "count") for d in (14, 15, 16, 17)
    ]
    rep = run(tmp_path, csv_text(rows))
    assert rep.error_count == 1 and rep.errors[0].line == 2
    assert rep.days["sleep"] == {} and len(rep.days["steps"]) == 4


def test_decimal_comma(tmp_path: Path) -> None:
    text = csv_text([("2026-12-20", "sleep", "7,5", "h"), ("2026-12-21", "weight", "70,25", "kg")], delim=";")
    rep = run(tmp_path, text, 'decimal = ","')
    assert rep.days["sleep"] == {date(2026, 12, 20): 7.5} and rep.days["weight"][date(2026, 12, 21)] == 70.25
    with pytest.raises(m.Refusal):  # default decimal point: "7,5" is not a number there
        run(tmp_path, text)


def test_workouts_are_one_row_each(tmp_path: Path) -> None:
    rows = [
        ("2026-12-20", "workout", "30", "min"),
        ("2026-12-20", "workout", "0.75", "h"),
        ("2026-12-21", "exercise", "1800", "s"),
    ]
    rep = run(tmp_path, csv_text(rows))
    assert rep.days["workout_count"] == {date(2026, 12, 20): 2, date(2026, 12, 21): 1}
    assert rep.days["workout_minutes"] == {date(2026, 12, 20): 75.0, date(2026, 12, 21): 30.0}


def test_same_day_rows_add_for_steps_and_sleep_and_average_for_rate_and_weight(tmp_path: Path) -> None:
    d = "2026-12-20"
    rows = [
        (d, "steps", "1000", "count"),
        (d, "steps", "2500", "count"),
        (d, "sleep", "4", "h"),
        (d, "sleep", "3", "h"),
        (d, "resting_hr", "58", "bpm"),
        (d, "resting_hr", "62", "bpm"),
        (d, "weight", "70", "kg"),
        (d, "weight", "71", "kg"),
    ]
    rep = run(tmp_path, csv_text(rows))
    dd = date(2026, 12, 20)
    assert rep.days["steps"][dd] == 3500.0 and rep.days["sleep"][dd] == 7.0
    assert rep.days["resting_hr"][dd] == 60.0 and rep.days["weight"][dd] == 70.5


def test_exact_duplicate_rows_are_dropped_and_counted(tmp_path: Path) -> None:
    rows = base_rows()
    rep = run(tmp_path, csv_text(rows + rows[:4]))
    check_base(rep)
    assert rep.duplicates == 4


def test_two_files_from_two_sources_do_not_double_count(tmp_path: Path) -> None:
    d = tmp_path / "d"
    a = csv_text([("2026-12-20", "steps", "5000", "count"), ("2026-12-20", "sleep", "7", "h")])
    b = csv_text([("2026-12-20", "steps", "6000", "count"), ("2026-12-20", "sleep", "7", "h")])
    write_data(d, {"a.csv": a, "b.csv": b}, 'files = ["a.csv", "b.csv"]\n')
    rep = m.analyze(m.load_config(d))
    dd = date(2026, 12, 20)
    assert rep.days["steps"][dd] == 6000.0 and rep.days["sleep"][dd] == 7.0
    assert rep.overlap_days == 1


def test_xml_and_csv_together(tmp_path: Path) -> None:
    from tests.plugins_health.helpers import STEPS, apple, rec, ts

    dd = date(2026, 12, 20)
    x = apple([rec(STEPS, ts(dd, 9), ts(dd, 10), "4000", "count")])
    c = csv_text([("2026-12-21", "steps", "700", "count")])
    d = write_data(tmp_path / "d", {"export.xml": x, "fit.csv": c}, 'files = ["export.xml", "fit.csv"]\n')
    rep = m.analyze(m.load_config(d))
    assert rep.days["steps"] == {dd: 4000.0, date(2026, 12, 21): 700.0}


def test_malformed_rows_have_line_numbers_and_bounded_inert_echo(tmp_path: Path) -> None:
    long_bad = "x" * 90
    rows = [
        ("2026-12-19", "steps", "100", "count"),  # line 2 ok
        ("2026-12-20", "steps", "=cmd|' /C calc'!A0", "count"),  # line 3 bad value (formula)
        ("not-a-date", "steps", "100", "count"),  # line 4
        ("2026-12-21", "steps", long_bad, "count"),  # line 5
        ("2026-12-21", "steps", "NaN", "count"),  # line 6
        ("2026-12-21", "steps", "inf", "count"),  # line 7
        ("2026-12-21", "steps", "-5", "count"),  # line 8 negative
        ("@SUM(A1)", "steps", "100", "count"),  # line 9
        ("2026-12-21", "=1+1", "100", "count"),  # line 10: unknown metric: skipped, counted, not echoed
    ]
    good = "".join(f"2026-12-18,steps,{i},count\n" for i in range(1, 41))  # lines 12-51
    text = csv_text(rows) + "2026-12-21,steps\n" + good  # line 11: short row
    rep = run(tmp_path, text)
    assert [e.line for e in rep.errors] == [3, 4, 5, 6, 7, 8, 9, 11]
    assert rep.error_count == 8 and rep.skipped == 1
    for e in rep.errors:
        assert len(e.echo) <= 40
        assert not e.echo.startswith(("=", "+", "-", "@"))
        assert not any(c in e.echo for c in "=<>\"'|!")
    assert rep.days["steps"] == {date(2026, 12, 19): 100.0, date(2026, 12, 18): 820.0}
    status = m.render_status(rep)
    assert "line 3" in status
    for ln in status.splitlines():
        assert not ln.startswith(("=", "+", "-", "@"))


def test_all_rows_bad_is_a_refusal_not_an_empty_success(tmp_path: Path) -> None:
    with pytest.raises(m.Refusal) as e:
        run(tmp_path, csv_text([("zzz", "steps", "1", "count")]))
    assert "line 2" in str(e.value)


def test_too_many_bad_rows_is_refused(tmp_path: Path) -> None:
    rows = [("2026-12-19", "steps", "100", "count")] + [("2026-12-20", "steps", "oops", "count")] * 3
    with pytest.raises(m.Refusal) as e:
        run(tmp_path, csv_text(rows))
    assert "25" in str(e.value)


def test_unknown_metrics_are_ignored_and_counted_not_echoed(tmp_path: Path) -> None:
    rows = base_rows() + [("2026-12-20", "blood_glucose", "5.5", "mmol"), ("2026-12-20", CANARY, "1", "x")]
    rep = run(tmp_path, csv_text(rows))
    check_base(rep)
    assert rep.skipped == 2
    assert CANARY not in m.render_status(rep)


def test_metric_map_in_config(tmp_path: Path) -> None:
    rows = [("2026-12-20", "Kip", "7.5", "h"), ("2026-12-20", "Schritte", "900", "")]
    rep = run(tmp_path, csv_text(rows), 'metric_map = { Kip = "sleep", Schritte = "steps" }\n')
    assert rep.days["sleep"] == {date(2026, 12, 20): 7.5} and rep.days["steps"] == {date(2026, 12, 20): 900.0}


def test_metric_map_to_unknown_family_is_refused(tmp_path: Path) -> None:
    with pytest.raises(m.Refusal):
        run(tmp_path, csv_text(base_rows()), 'metric_map = { Kip = "blood_pressure" }\n')


def test_empty_file_and_header_only(tmp_path: Path) -> None:
    with pytest.raises(m.Refusal):
        run(tmp_path, "")
    with pytest.raises(m.Refusal):
        run(tmp_path, "Date,Metric,Value,Unit\n")


def test_window_helper_is_today_anchored(tmp_path: Path) -> None:
    rep = run(tmp_path, csv_text(base_rows()))
    assert m.render_summary(rep, TODAY, "7").count("3 of 7 days") >= 3
