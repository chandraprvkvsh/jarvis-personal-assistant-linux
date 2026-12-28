"""Parsing matrix: 40 generated files (valid dialects, ambiguity, adversarial). Synthetic data only."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from tests.plugins_runway.helpers import SMALL_TOML, D, load_runway, small_csv, write_data

rw = load_runway()

# ---- expected result of the SMALL dataset (see helpers.py for the hand computation)
SMALL_OK = {"cash": D("85000.00"), "net": D("5000.00"), "gross": D("9000.00"), "runway": D("17.0")}


def _eu(a: str) -> str:  # 1234.5 -> 1.234,50 (decimal comma, dot thousands)
    neg = a.startswith("-")
    whole, _, frac = a.lstrip("-").partition(".")
    whole = f"{int(whole):,}".replace(",", ".")
    return ("-" if neg else "") + whole + "," + frac


def _paren(a: str) -> str:
    return f"({a[1:]})" if a.startswith("-") else a


def _trailing(a: str) -> str:
    return f"{a[1:]}-" if a.startswith("-") else a


def _thousands(a: str) -> str:
    neg = a.startswith("-")
    whole, _, frac = a.lstrip("-").partition(".")
    return ("-" if neg else "") + f"{int(whole):,}" + "." + frac


def _euro(a: str) -> str:
    return "€" + _thousands(a) if not a.startswith("-") else "-€" + _thousands(a)[1:]


def _unicode_minus(a: str) -> str:
    return a.replace("-", "\u2212")


def _plus(a: str) -> str:
    return a if a.startswith("-") else "+" + a


def _spaces(a: str) -> str:
    neg = a.startswith("-")
    whole, _, frac = a.lstrip("-").partition(".")
    return ("-" if neg else "") + f"{int(whole):,}".replace(",", "\u202f") + "," + frac


AMBIG = small_csv(date="dmy").replace("20/01", "10/01").replace("20/02", "10/02").replace("31/03", "11/03")

# (id, csv text/bytes, toml extra, expected). Expected: "ok" or ("refuse", substring)
VALID: list[tuple[str, Any, str]] = [
    ("plain_iso", small_csv(), ""),
    ("bom_utf8", b"\xef\xbb\xbf" + small_csv().encode(), ""),
    ("crlf", small_csv(eol="\r\n"), ""),
    (
        "semicolon_decimal_comma_dmy",
        small_csv(delim=";", date="dmy", amount=lambda a: a.replace(".", ",")),
        "",
    ),
    ("tab_delimited", small_csv(delim="\t"), ""),
    ("pipe_delimited", small_csv(delim="|"), 'delimiter = "|"\n'),
    ("thousands_commas", small_csv(amount=_thousands), ""),
    ("european_1.234,56", small_csv(delim=";", amount=_eu), ""),
    ("parenthesised_negatives", small_csv(amount=_paren), ""),
    ("trailing_minus", small_csv(amount=_trailing), ""),
    ("euro_symbol", small_csv(amount=_euro), ""),
    ("unicode_minus", small_csv(amount=_unicode_minus), ""),
    ("explicit_plus", small_csv(amount=_plus), ""),
    ("narrow_nbsp_thousands_decimal_comma", small_csv(delim=";", amount=_spaces), ""),
    ("dmy_proved_by_day_over_12", small_csv(date="dmy"), ""),  # 20/01/2026 and 31/03/2026
    ("mdy_proved_by_day_over_12", small_csv(date="mdy"), ""),  # 01/20/2026
    ("iso_with_time", small_csv(date="iso_time"), ""),
    ("month_names", small_csv(date="name"), ""),
    ("dotted_dmy", small_csv(date="dots"), ""),
    ("compact_yyyymmdd", small_csv(date="compact"), ""),
    ("header_case_and_spaces", small_csv(header=" DATE , amount ,DESCRIPTION,category"), ""),
    ("quoted_fields_with_commas_and_newlines", small_csv(desc='Pay, "ACME"\nline two'), ""),
    ("formula_injection_descriptions", small_csv(desc='=HYPERLINK("http://x","y")'), ""),
    ("formula_injection_plus_at", small_csv(desc="@SUM(A1)+cmd|' /C calc'!A0", cat="=2+3"), ""),
    ("no_category_column", small_csv(header="Date,Amount,Description,Notes", cat="x"), ""),
    (
        "custom_column_names",
        small_csv(header="Booking,Value,Memo,Bucket"),
        'date_column = "Booking"\namount_column = "Value"\ndescription_column = "Memo"\ncategory_column = "Bucket"\n',
    ),
]


@pytest.mark.parametrize(("case", "csv", "extra"), VALID, ids=[v[0] for v in VALID])
def test_valid_dialects_give_identical_numbers(tmp_path: Path, case: str, csv: Any, extra: str) -> None:
    folder = write_data(tmp_path / case, csv, SMALL_TOML + extra)
    r = rw.analyze(rw.load_config(folder))
    assert r.errors == [], r.errors
    assert r.rows == 6
    assert r.cash == SMALL_OK["cash"]
    assert r.net_burn_3m == SMALL_OK["net"]
    assert r.gross_burn_3m == SMALL_OK["gross"]
    assert r.runway == SMALL_OK["runway"]
    assert r.usable_months == 3
    assert r.last_date == date(2026, 3, 31)
    assert all(isinstance(x, Decimal) for x in (r.cash, r.net_burn_3m, r.gross_burn_3m))


def test_utf16_with_bom(tmp_path: Path) -> None:
    folder = write_data(tmp_path / "u16", small_csv().encode("utf-16"), SMALL_TOML)
    assert rw.analyze(rw.load_config(folder)).net_burn_3m == SMALL_OK["net"]


# ---- refusals (never guess)
REFUSE: list[tuple[str, Any, str, str]] = [
    ("ambiguous_dates", AMBIG, "", "date_format"),
    ("mixed_day_first_and_month_first", small_csv(date="dmy", extra=["02/20/2026,1.00,x,y"]), "", "mixed"),
    ("mixed_currency_symbols", small_csv(amount=_euro, extra=["2026-03-31,$5.00,x,y"]), "", "currenc"),
    (
        "ambiguous_decimal",
        'Date,Amount,Description\n2026-01-02,"1,234",x\n2026-01-03,"2,500",y\n',
        "",
        "decimal",
    ),
    ("missing_amount_column", small_csv(header="Date,Total,Description,Category"), "", "Amount"),
    ("empty_file", "", "", "empty"),
    ("header_only", "Date,Amount,Description,Category\n", "", "no rows"),
    ("binary_nul", b"Date,Amount\x00\n2026-01-01,1\x00\n", "", ""),
    ("whitespace_only", "\n\n  \n", "", "empty"),
    (
        "two_digit_year_everywhere",
        "Date,Amount,Description\n01/02/26,5.00,x\n02/02/26,5.00,y\n",
        "",
        "readable",
    ),
    ("garbage_text", "hello world\nthis is not a csv\n", "", ""),
]


@pytest.mark.parametrize(("case", "csv", "extra", "needle"), REFUSE, ids=[v[0] for v in REFUSE])
def test_refuses_instead_of_guessing(tmp_path: Path, case: str, csv: Any, extra: str, needle: str) -> None:
    folder = write_data(tmp_path / case, csv, SMALL_TOML + extra)
    with pytest.raises(rw.Refusal) as e:
        rw.analyze(rw.load_config(folder))
    assert needle.lower() in str(e.value).lower()


def test_ambiguous_dates_ok_when_configured(tmp_path: Path) -> None:
    # dmy: 02/01, 10/01, 02/02, 10/02, 02/03, 11/03 -> Jan..Mar, last date 11 Mar (partial March!)
    folder = write_data(tmp_path / "d", AMBIG, SMALL_TOML + 'date_format = "dmy"\n')
    r = rw.analyze(rw.load_config(folder))
    assert r.last_date == date(2026, 3, 11) and r.errors == []
    assert r.usable_months == 2  # March ends on the 11th: partial, not counted


def test_configured_format_contradicted_by_data_is_a_row_error(tmp_path: Path) -> None:
    folder = write_data(tmp_path / "d", small_csv(date="dmy"), SMALL_TOML + 'date_format = "mdy"\n')
    with pytest.raises(
        rw.Refusal
    ):  # 20/01/2026 and 31/03/2026 cannot be month-first: more than 25 % bad rows
        rw.analyze(rw.load_config(folder))


def test_ambiguous_decimal_ok_when_configured(tmp_path: Path) -> None:
    csv = "Date,Amount,Description\n" + "\n".join(
        [
            '2026-01-02,"3,000",in',
            '2026-01-20,"-10,000",out',
            '2026-02-02,"4,000",in',
            '2026-02-20,"-9,000",out',
            '2026-03-02,"5,000",in',
            '2026-03-31,"-8,000",out',
        ]
    )
    folder = write_data(tmp_path / "d", csv, SMALL_TOML + 'decimal = "."\n')
    r = rw.analyze(rw.load_config(folder))
    assert r.net_burn_3m == D("5000.00")  # (7000 + 5000 + 3000) / 3
    assert r.cash == D("85000.00")  # 100000 + 12000 - 27000


def test_currency_column(tmp_path: Path) -> None:
    rows = [
        f"{d},{a},x,Ops,{c}"
        for (d, a, c) in [
            ("2026-01-02", "100.00", "EUR"),
            ("2026-01-03", "-50.00", "EUR"),
            ("2026-02-02", "10.00", "USD"),
        ]
    ]
    csv = "Date,Amount,Description,Category,Cur\n" + "\n".join(rows) + "\n"
    folder = write_data(tmp_path / "d", csv, 'currency_column = "Cur"\n')
    with pytest.raises(rw.Refusal, match="(?i)currenc"):
        rw.analyze(rw.load_config(folder))
    ok = write_data(tmp_path / "e", csv.replace("USD", "EUR"), 'currency_column = "Cur"\n')
    assert rw.analyze(rw.load_config(ok)).currency == "EUR"


def test_declared_currency_contradicted_by_amounts(tmp_path: Path) -> None:
    folder = write_data(tmp_path / "d", small_csv(amount=_euro), SMALL_TOML + 'currency = "USD"\n')
    with pytest.raises(rw.Refusal, match="(?i)currenc"):
        rw.analyze(rw.load_config(folder))


def test_currency_symbol_is_reported(tmp_path: Path) -> None:
    folder = write_data(tmp_path / "d", small_csv(amount=_euro), SMALL_TOML)
    assert rw.analyze(rw.load_config(folder)).currency == "EUR"
