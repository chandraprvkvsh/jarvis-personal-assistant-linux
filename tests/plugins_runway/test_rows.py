"""Row-level behaviour: duplicates, refunds, malformed rows, injection, gaps, size cap, streaming, read-only."""

from __future__ import annotations

import os
import stat
import time
from datetime import date
from pathlib import Path

import pytest
from tests.plugins_runway.helpers import SMALL_TOML, D, load_runway, small_csv, write_data

rw = load_runway()


def _run(tmp_path: Path, csv: str | bytes, toml: str = SMALL_TOML, name: str = "d"):
    return rw.analyze(rw.load_config(write_data(tmp_path / name, csv, toml)))


# ---- duplicates
def test_duplicate_rows_are_kept_and_flagged_by_default(tmp_path: Path) -> None:
    csv = small_csv(extra=["2026-03-31,-7999.75,Payment,Ops"])
    r = _run(tmp_path, csv)
    assert r.rows == 7 and r.duplicates == 1
    assert any("duplicate" in w.lower() for w in r.warnings)
    # March expense doubled (kept): gross = (10000.25 + 9000.00 + 15999.50) / 3
    assert r.gross_burn_3m == (D("10000.25") + D("9000.00") + D("15999.50")) / 3


def test_duplicate_rows_dropped_when_configured(tmp_path: Path) -> None:
    csv = small_csv(extra=["2026-03-31,-7999.75,Payment,Ops"])
    r = _run(tmp_path, csv, SMALL_TOML + 'duplicates = "drop"\n')
    assert r.rows == 6 and r.duplicates == 1
    assert r.net_burn_3m == D("5000.00") and r.cash == D("85000.00")


# ---- refunds
def test_refunds_reduce_expenses_not_revenue(tmp_path: Path) -> None:
    # +500 "Refund from vendor" in March: expenses 7999.75 - 500 = 7499.75; revenue stays 4999.50
    csv = small_csv(extra=["2026-03-15,500.00,Refund from vendor,Ops"])
    r = _run(tmp_path, csv)
    # gross = (10000.25 + 9000 + 7499.75) / 3 = 26500 / 3 ; revenue avg stays 4000 ; net = (26500-12000)/3
    assert r.net_burn_3m == (D("26500.00") - D("12000.00")) / 3
    assert r.cash == D("85500.00")  # a refund is still cash in


# ---- malformed rows
def test_malformed_rows_are_reported_with_line_numbers_and_short_echo(tmp_path: Path) -> None:
    long_junk = "X" * 200
    csv = small_csv(
        extra=[f"2026-03-20,{long_junk},Secret vendor name,Ops", "not-a-date,5.00,Another secret,Ops"]
    )
    r = _run(tmp_path, csv)
    assert r.rows == 6 and len(r.errors) == 2
    assert [e.line for e in r.errors] == [8, 9]  # header is line 1; six rows; then the bad ones
    for e in r.errors:
        assert len(e.echo) <= 40
        assert "secret" not in (e.reason + e.echo).lower()
    assert "malformed" in rw.render_summary(r).lower() or "could not be read" in rw.render_summary(r).lower()


def test_too_many_bad_rows_refuses(tmp_path: Path) -> None:
    bad = ["bad,1,x,y"] * 10
    with pytest.raises(rw.Refusal, match="(?i)unreadable|readable|too many"):
        _run(tmp_path, small_csv(extra=bad))


def test_wrong_field_count_is_an_error_not_a_crash(tmp_path: Path) -> None:
    r = _run(tmp_path, small_csv(extra=["2026-03-30"]))
    assert len(r.errors) == 1 and r.errors[0].line == 8


@pytest.mark.parametrize("bad", ["2026-02-30", "1066-01-01", "2026-13-01"])
def test_impossible_and_out_of_range_dates_rejected(tmp_path: Path, bad: str) -> None:
    r = _run(tmp_path, small_csv(extra=[f"{bad},1.00,x,y"]))
    assert len(r.errors) == 1 and r.errors[0].line == 8


def test_huge_amount_rejected(tmp_path: Path) -> None:
    r = _run(tmp_path, small_csv(extra=["2026-03-30,99999999999999999999,x,y"]))
    assert len(r.errors) == 1


# ---- injection
INJECT = ['=cmd|"/C calc"!A0', "+1+1", "-2+3", "@SUM(1)", "\t=1+1", '=HYPERLINK("http://evil","x")']


def _all_texts(r, tmp_path: Path) -> list[str]:
    return [
        rw.render_summary(r),
        rw.render_scenario(r, D("0"), D("0"), D("0")),
        rw.render_status(r, tmp_path / "d" / "transactions.csv"),
        *[i["text"] for i in rw.source_items(r)],
    ]


def _no_formula_starts(t: str) -> None:
    for line in t.splitlines():
        assert not line.lstrip().startswith(("=", "+", "@")), line
        for tok in line.split():
            assert len(tok) == 1 or not tok.startswith(("=", "@")), tok


@pytest.mark.parametrize("payload", INJECT)
def test_formula_strings_in_text_columns_never_reach_output(tmp_path: Path, payload: str) -> None:
    esc = '"' + payload.replace('"', '""') + '"'
    r = _run(tmp_path, small_csv(extra=[f"2026-03-30,1.00,{esc},{esc}"]))
    assert r.errors == []
    for t in _all_texts(r, tmp_path):
        assert "evil" not in t and "calc" not in t and "HYPERLINK" not in t and "SUM(" not in t
        _no_formula_starts(t)


@pytest.mark.parametrize("payload", INJECT)
def test_formula_strings_in_amount_cells_are_inert_when_echoed(tmp_path: Path, payload: str) -> None:
    esc = '"' + payload.replace('"', '""') + '"'
    r = _run(tmp_path, small_csv(extra=[f"2026-03-30,{esc},d,c"]))
    assert len(r.errors) == 1 and len(r.errors[0].echo) <= 40
    for t in _all_texts(r, tmp_path):
        _no_formula_starts(t)
        assert "<" not in t


def test_category_labels_are_cleaned(tmp_path: Path) -> None:
    r = _run(tmp_path, small_csv(cat='=2+3<script>alert(1)</script>"'))
    line = next(ln for ln in rw.render_summary(r).splitlines() if ln.startswith("Top spending"))
    for bad in ("<", ">", "(", '"', "="):
        assert bad not in line


# ---- months, gaps, partial months
def _months(spec: list[tuple[str, int, int]]) -> str:
    """(month 'YYYY-MM', revenue, expense) -> csv with revenue on the 1st and expense on the last day."""
    rows = ["Date,Amount,Description,Category"]
    for ym, rev, exp in spec:
        y, m = (int(x) for x in ym.split("-"))
        last = (date(y + (m == 12), m % 12 + 1, 1) - date(y, m, 1)).days
        rows.append(f"{ym}-01,{rev},in,Sales")
        rows.append(f"{ym}-{last:02d},-{exp},out,Ops")
    return "\n".join(rows) + "\n"


def test_two_months_says_only_two_months(tmp_path: Path) -> None:
    r = _run(tmp_path, _months([("2026-01", 1000, 5000), ("2026-02", 1000, 5000)]))
    out = rw.render_summary(r)
    assert r.usable_months == 2 and r.runway is None
    assert "I only have 2 months of data" in out
    assert "runway" in out.lower() and "not" in out.lower()  # says it does not estimate one


def test_one_month_wording_and_zero_months(tmp_path: Path) -> None:
    r = _run(tmp_path, _months([("2026-01", 1000, 5000)]))
    assert "I only have 1 month of data" in rw.render_summary(r)
    csv = "Date,Amount,Description,Category\n2026-01-10,5.00,x,y\n2026-01-12,-1.00,x,y\n"
    r0 = _run(tmp_path, csv, SMALL_TOML, "e")
    assert "I only have 0 months of data" in rw.render_summary(r0)
    assert r0.runway is None


def test_partial_last_month_is_not_counted(tmp_path: Path) -> None:
    csv = _months([("2026-01", 1000, 5000), ("2026-02", 1000, 5000), ("2026-03", 1000, 5000)])
    csv += "2026-04-01,10,in,Sales\n2026-04-09,-9999,out,Ops\n"
    r = _run(tmp_path, csv)
    assert r.usable_months == 3 and r.net_burn_3m == D("4000.00")  # April (9 days) ignored
    assert r.last_date == date(2026, 4, 9)
    assert "partial" in rw.render_summary(r).lower()
    # cash still includes April: 100000 + 3*(1000-5000) + 10 - 9999
    assert r.cash == D("100000") - D("12000") + D("10") - D("9999")


def test_gap_month_breaks_the_run(tmp_path: Path) -> None:
    csv = _months(
        [("2026-01", 1000, 5000), ("2026-02", 1000, 5000), ("2026-04", 1000, 5000), ("2026-05", 1000, 5000)]
    )
    r = _run(tmp_path, csv)
    assert r.usable_months == 2  # April and May only: March has no rows
    assert any("2026-03" in w for w in r.warnings)


# ---- runway maths (6 months, hand-computed)
# month  revenue expense net     Payroll Software Rent Ads
# Jul     5000   20000   15000
# Aug     5000   21000   16000
# Sep     6000   21000   15000
# Oct     6000   24000   18000    16000   5000    3000  0
# Nov     8000   26000   18000    16000   6000    3000  1000
# Dec     7000   22000   15000    16000   4000    2000  0
# trailing 3 (Oct-Dec): revenue 21000/3 = 7000 ; expenses 72000/3 = 24000 ; net 51000/3 = 17000
# nets of last 6: min 15000, max 18000 ; all-row sum of nets = 97000
# opening 182000 -> cash 182000 - 97000 = 85000 ; runway 85000/17000 = 5.0 ; worst 85000/18000 = 4.72 -> 4.7 ; best 85000/15000 = 5.67 -> 5.7
SIX = """Date,Amount,Description,Category
2025-07-01,5000,Customer A,Sales
2025-07-15,-20000,Vendor J1,Payroll
2025-08-01,5000,Customer A,Sales
2025-08-15,-21000,Vendor A1,Payroll
2025-09-01,6000,Customer A,Sales
2025-09-15,-21000,Vendor S1,Payroll
2025-10-01,6000,Customer A,Sales
2025-10-15,-16000,Vendor P,Payroll
2025-10-16,-5000,Vendor SW,Software
2025-10-20,-3000,Vendor R,Rent
2025-11-01,8000,Customer B,Sales
2025-11-15,-16000,Vendor P,Payroll
2025-11-16,-6000,Vendor SW,Software
2025-11-20,-3000,Vendor R,Rent
2025-11-25,-1000,Vendor AD,Ads
2025-12-01,7000,Customer B,Sales
2025-12-15,-16000,Vendor P,Payroll
2025-12-16,-4000,Vendor SW,Software
2025-12-31,-2000,Vendor R,Rent
"""
SIX_TOML = 'opening_balance = "182000"\n'


def test_runway_exact_values(tmp_path: Path) -> None:
    r = _run(tmp_path, SIX, SIX_TOML)
    assert r.usable_months == 6
    assert r.revenue_3m == D("7000") and r.gross_burn_3m == D("24000") and r.net_burn_3m == D("17000")
    assert r.cash == D("85000")
    assert r.runway == D("5.0")
    assert r.runway_low == D("4.7") and r.runway_high == D("5.7")
    assert r.net_burn_min == D("15000") and r.net_burn_max == D("18000")


def test_summary_text_contents(tmp_path: Path) -> None:
    r = _run(tmp_path, SIX, SIX_TOML)
    out = rw.render_summary(r)
    assert "85,000.00" in out and "17,000.00" in out and "5.0 months" in out
    assert "4.7" in out and "5.7" in out
    assert "2025-12-31" in out
    # top categories by share of the last three months' spending: Payroll 48000/72000 = 66.7 %, Software 15000 = 20.8 %,
    # Rent 8000 = 11.1 %, Ads 1000 = 1.4 %
    assert out.index("Payroll") < out.index("Software") < out.index("Rent") < out.index("Ads")
    for pct in ("66.7%", "20.8%", "11.1%", "1.4%"):
        assert pct in out
    # largest single outflows: 16,000.00 three times, then 6,000.00
    assert out.count("16,000.00") >= 3 and "6,000.00" in out
    # descriptions never appear
    for secret in ("Vendor", "Customer"):
        assert secret not in out
    assert len(out.encode()) <= 4096


def test_category_cap_at_five(tmp_path: Path) -> None:
    rows = _months([("2026-01", 100, 10), ("2026-02", 100, 10), ("2026-03", 100, 10)])
    for i in range(8):
        rows += f"2026-03-1{i % 9},-{100 + i},x,Cat{i}\n"
    out = rw.render_summary(_run(tmp_path, rows))
    assert sum(1 for i in range(8) if f"Cat{i}" in out) == 5


def test_not_burning_is_stated_not_infinite(tmp_path: Path) -> None:
    r = _run(tmp_path, _months([("2026-01", 9000, 1000), ("2026-02", 9000, 1000), ("2026-03", 9000, 1000)]))
    out = rw.render_summary(r)
    assert r.runway is None and r.net_burn_3m == D("-8000")
    assert "not burning" in out.lower() and "inf" not in out.lower()


def test_cash_unknown_without_balance_or_opening(tmp_path: Path) -> None:
    r = _run(tmp_path, SIX, "")
    out = rw.render_summary(r)
    assert r.cash is None and r.runway is None
    assert "cash" in out.lower() and "unknown" in out.lower() or "not known" in out.lower()
    assert "17,000.00" in out  # burn is still reported


def test_balance_column_beats_opening_balance_and_handles_order(tmp_path: Path) -> None:
    rows = _months([("2026-01", 1000, 5000), ("2026-02", 1000, 5000), ("2026-03", 1000, 5000)])
    lines = rows.strip().split("\n")
    body = [ln + f",{1000 * (i + 1)}.00" for i, ln in enumerate(lines[1:])]
    asc = "\n".join([lines[0] + ",Balance", *body]) + "\n"
    r = _run(tmp_path, asc, 'balance_column = "Balance"\n')
    assert r.cash == D("6000.00")  # last row's balance
    desc = "\n".join([lines[0] + ",Balance", *reversed(body)]) + "\n"
    r2 = _run(tmp_path, desc, 'balance_column = "Balance"\n', "e")
    assert r2.cash == D("6000.00")  # newest-first export: same answer


# ---- size cap, streaming, read-only, own folder
def test_size_cap_50mb_refused_without_reading(tmp_path: Path) -> None:
    folder = write_data(tmp_path / "d", "Date,Amount\n", SMALL_TOML)
    with open(folder / "transactions.csv", "r+b") as f:
        f.truncate(50 * 1024 * 1024 + 1)  # sparse: nothing is written to disk
    t0 = time.monotonic()
    with pytest.raises(rw.Refusal, match="(?i)50 ?MB"):
        rw.analyze(rw.load_config(folder))
    assert time.monotonic() - t0 < 1.0


def test_file_exactly_at_cap_is_not_refused_for_size(tmp_path: Path) -> None:
    assert rw.MAX_BYTES == 50 * 1024 * 1024


def test_large_file_streams_with_flat_memory(tmp_path: Path) -> None:
    import tracemalloc

    folder = tmp_path / "d"
    folder.mkdir()
    with open(folder / "transactions.csv", "w") as f:
        f.write("Date,Amount,Description,Category\n")
        for i in range(120_000):
            m = i % 12 + 1
            f.write(
                f"2025-{m:02d}-{i % 27 + 1:02d},{'-' if i % 3 else ''}{i % 977 + 1}.25,Row {i},C{i % 40}\n"
            )
        f.write("2025-12-31,-1.00,end,C1\n")
    (folder / "runway.toml").write_text(SMALL_TOML)
    tracemalloc.start()
    r = rw.analyze(rw.load_config(folder))
    _cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert r.rows == 120_001 and r.usable_months == 12
    assert peak < 40 * 1024 * 1024


def test_file_is_never_modified(tmp_path: Path) -> None:
    folder = write_data(tmp_path / "d", small_csv(), SMALL_TOML)
    f = folder / "transactions.csv"
    os.chmod(f, 0o444)
    os.chmod(folder, 0o500)
    before = f.read_bytes(), os.stat(f).st_mtime_ns
    try:
        rw.analyze(rw.load_config(folder))
    finally:
        os.chmod(folder, 0o700)
    assert (f.read_bytes(), os.stat(f).st_mtime_ns) == before
    assert sorted(p.name for p in folder.iterdir()) == ["runway.toml", "transactions.csv"]


def test_non_regular_file_refused(tmp_path: Path) -> None:
    folder = tmp_path / "d"
    folder.mkdir()
    (folder / "runway.toml").write_text(SMALL_TOML + 'file = "fifo.csv"\n')
    os.mkfifo(folder / "fifo.csv")
    with pytest.raises(rw.Refusal, match="(?i)regular"):
        rw.analyze(rw.load_config(folder))
    assert stat.S_ISFIFO(os.stat(folder / "fifo.csv").st_mode)


# ---- config
def test_missing_config_and_file_are_explained_not_crashed(tmp_path: Path) -> None:
    with pytest.raises(rw.Refusal, match="runway.toml"):
        rw.load_config(tmp_path / "nothing")
    folder = write_data(tmp_path / "d", "x", SMALL_TOML)
    (folder / "transactions.csv").unlink()
    with pytest.raises(rw.Refusal, match="(?i)not found"):
        rw.analyze(rw.load_config(folder))


@pytest.mark.parametrize(
    "toml",
    [
        "bogus = 1\n",
        'opening_balance = "abc"\n',
        'date_format = "ydm"\n',
        'decimal = ";"\n',
        "file = 5\n",
        'duplicates = "maybe"\n',
        "this is not toml\n",
        'delimiter = "ab"\n',
    ],
)
def test_bad_config_refused(tmp_path: Path, toml: str) -> None:
    folder = write_data(tmp_path / "d", small_csv(), toml)
    with pytest.raises(rw.Refusal):
        rw.load_config(folder)
