"""Shared helpers for the runway plug-in tests: load `main.py` by path (the plug-in folder is not a package),
generate synthetic CSV files (never real bank data) and a tiny data folder with `runway.toml`."""

from __future__ import annotations

import importlib.util
import sys
from decimal import Decimal
from pathlib import Path
from types import ModuleType
from typing import Any

import personal_assistant.plugins as plugins_pkg

RUNWAY_DIR = Path(plugins_pkg.__file__).parent / "examples" / "runway"


def load_runway() -> ModuleType:
    spec = importlib.util.spec_from_file_location("runway_main_under_test", RUNWAY_DIR / "main.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["runway_main_under_test"] = mod
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True  # a __pycache__ in the source folder would make the plug-in untrustable
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = old
    return mod


def D(s: str) -> Decimal:
    return Decimal(s)


def write_data(folder: Path, csv: bytes | str, toml: str = "", name: str = "transactions.csv") -> Path:
    """A data folder holding the CSV and a `runway.toml` (default mapping unless `toml` adds keys)."""
    folder.mkdir(parents=True, exist_ok=True)
    data = csv.encode("utf-8") if isinstance(csv, str) else csv
    (folder / name).write_bytes(data)
    (folder / "runway.toml").write_text(toml, encoding="utf-8")
    return folder


# ---- the small three-month dataset used across the parsing matrix (HAND-COMPUTED)
# month  revenue     expense      net burn
# Jan    3000.50     10000.25     6999.75
# Feb    4000.00      9000.00     5000.00
# Mar    4999.50      7999.75     3000.25
# sums: revenue 12000.00, expenses 27000.00, net 15000.00 -> averages 4000.00 / 9000.00 / 5000.00
# opening balance 100000.00 -> cash 100000 + 12000 - 27000 = 85000.00 -> runway 85000/5000 = 17.0 months
# worst month 6999.75 -> 85000/6999.75 = 12.14 -> 12.1 ; best month 3000.25 -> 28.33 -> 28.3
SMALL = [
    ((2026, 1, 2), "3000.50"),
    ((2026, 1, 20), "-10000.25"),
    ((2026, 2, 2), "4000.00"),
    ((2026, 2, 20), "-9000.00"),
    ((2026, 3, 2), "4999.50"),
    ((2026, 3, 31), "-7999.75"),
]
SMALL_TOML = 'opening_balance = "100000.00"\n'


def small_csv(
    *,
    delim: str = ",",
    date: str = "iso",
    amount: Any = None,
    header: str = "Date,Amount,Description,Category",
    eol: str = "\n",
    desc: str = "Payment",
    cat: str = "Ops",
    extra: list[str] | None = None,
) -> str:
    def fmt_date(y: int, m: int, d: int) -> str:
        return {
            "iso": f"{y:04d}-{m:02d}-{d:02d}",
            "dmy": f"{d:02d}/{m:02d}/{y}",
            "mdy": f"{m:02d}/{d:02d}/{y}",
            "iso_time": f"{y:04d}-{m:02d}-{d:02d}T10:30:00Z",
            "name": f"{d} {['Jan', 'Feb', 'Mar'][m - 1]} {y}",
            "dots": f"{d:02d}.{m:02d}.{y}",
            "compact": f"{y:04d}{m:02d}{d:02d}",
        }[date]

    lines = [header.replace(",", delim)]
    for (y, m, d), amt in SMALL:
        a = amount(amt) if amount else amt
        cells = [fmt_date(y, m, d), a, desc, cat]
        lines.append(delim.join(_q(c, delim) for c in cells))
    lines += extra or []
    return eol.join(lines) + eol


def _q(cell: str, delim: str) -> str:
    return '"' + cell.replace('"', '""') + '"' if delim in cell or '"' in cell or "\n" in cell else cell
