"""Runway and cash plug-in for the Jarvis Console (protocol 1, stdio). Standard library only.

Reads ONE CSV export (bank or accounting tool) named in `runway.toml` inside this plug-in's data folder
(`$PA_PLUGIN_DATA_DIR`, also the working directory) and answers "how many months of runway do I have".

Guarantees (each one has a test in tests/plugins_runway/):
- local only (no network or process modules are imported), read-only on the file (opened O_RDONLY), writes nothing;
- money is `decimal.Decimal` only;
- descriptions are used only to spot refunds and are never returned, never put in the source item;
- ambiguity (day-first vs month-first dates, 1,234 as thousands vs decimal, mixed currencies) is refused, not guessed;
- the file is streamed (cap 50 MB) and parsed in a background thread, so a slow file answers "still reading" instead
  of hitting the console's 5 second limit;
- every tool answers in plain text (the host drops the text of a protocol error, so problems are said in the reply).
"""

from __future__ import annotations

import codecs
import csv
import hashlib
import heapq
import io
import json
import os
import re
import stat
import sys
import threading
import tomllib
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import date
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path
from typing import Any

MAX_BYTES = 50 * 1024 * 1024
MIN_MONTHS = 3  # full months needed before a runway is estimated
RANGE_MONTHS = 6  # months used for the best/worst range
MAX_BAD_FRACTION = Decimal("0.25")
STALE_DAYS = 45
MAX_ABS = Decimal("1e13")
YEAR_MIN, YEAR_MAX = 1990, 2100
MAX_CATEGORIES = 500
MAX_CONFIG_BYTES = 64 * 1024
ECHO = 40
CAP_OUT = 3900  # bytes: the host keeps 4096

TOOLS: dict[str, str] = {
    "summary": "Cash on hand, average monthly burn over the last three full months, runway in months with a range, top spending categories and largest outflows from the exported transactions file. Numbers only: no merchant names or descriptions.",
    "scenario": "What-if runway: applies a monthly hire cost, a revenue change in percent and a one-off spend to the three-month averages and shows runway before and after, with the formula.",
    "status": "Whether the transactions file was found, how old it is, how many rows were read and how many rows could not be parsed.",
}

CONFIG_KEYS = {
    "file", "date_column", "amount_column", "description_column", "category_column", "balance_column",
    "currency_column", "currency", "opening_balance", "delimiter", "date_format", "decimal", "duplicates",
    "edge_tolerance_days",
}  # fmt: skip
SYMBOLS = {"€": "EUR", "$": "USD", "£": "GBP", "¥": "JPY", "₹": "INR"}
MONTHS = {m: i + 1 for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split())}
REFUND = re.compile(r"\b(?:refund(?:ed)?|reversal|chargeback|cashback|credit note)\b", re.I)


class Refusal(Exception):
    """A plain-words reason the numbers cannot be produced. Safe to show: never contains row content."""


class Pending(Exception):
    """The file is still being read in the background."""


# --------------------------------------------------------------------------- inert text
def _inert(text: str, limit: int = ECHO) -> str:
    """Echoed cell content: a small safe alphabet only, so it cannot be markup or a spreadsheet formula."""
    t = re.sub(r"[^A-Za-z0-9 .,:/()%_-]", "?", text.strip())
    return t[:limit]


def _label(raw: str) -> str:
    """A category label as a short plain word group (never starts with a formula character)."""
    t = " ".join(re.sub(r"[^A-Za-z0-9 &/_.-]", " ", raw).split()).lstrip("-./ ")
    return t[:24] or "Uncategorised"


# --------------------------------------------------------------------------- config
@dataclass(frozen=True)
class Config:
    folder: Path
    file: Path
    date_col: str
    amount_col: str
    desc_col: str
    cat_col: str
    bal_col: str | None
    cur_col: str | None
    explicit: frozenset[str]
    currency: str | None
    opening: Decimal | None
    delimiter: str | None
    date_format: str | None
    decimal: str | None
    duplicates: str
    tolerance: int
    key: str


def _read_small(path: Path, limit: int) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError("not a regular file")
        with os.fdopen(fd, "rb", closefd=False) as f:
            return f.read(limit + 1)
    finally:
        os.close(fd)


def load_config(folder: Path) -> Config:
    folder = Path(folder)
    path = folder / "runway.toml"
    try:
        raw = _read_small(path, MAX_CONFIG_BYTES)
    except FileNotFoundError:
        raise Refusal(
            "Not set up yet: there is no runway.toml in this plug-in's data folder. Create it there "
            "(see plugin.toml and the README, Plug-ins) and put your exported transactions CSV next to it."
        ) from None
    except OSError:
        raise Refusal("runway.toml cannot be read (it must be a regular file, not a link).") from None
    if len(raw) > MAX_CONFIG_BYTES:
        raise Refusal("runway.toml is larger than 64 KB.")
    try:
        cfg = tomllib.loads(raw.decode("utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError):
        raise Refusal("runway.toml is not valid TOML.") from None
    unknown = sorted(set(cfg) - CONFIG_KEYS)
    if unknown:
        raise Refusal(f"runway.toml has unknown keys: {', '.join(_inert(k, 30) for k in unknown[:5])}.")

    def text(key: str, default: str | None, limit: int = 200) -> str | None:
        v = cfg.get(key, default)
        if v is None:
            return None
        if not isinstance(v, str) or not v.strip() or len(v) > limit:
            raise Refusal(f"runway.toml: {key} must be short text.")
        return v

    def choice(key: str, allowed: tuple[str, ...]) -> str | None:
        v = cfg.get(key)
        if v is None:
            return None
        if v not in allowed:
            raise Refusal(f"runway.toml: {key} must be one of {', '.join(allowed)}.")
        return str(v)

    opening: Decimal | None = None
    if "opening_balance" in cfg:
        v = cfg["opening_balance"]
        if isinstance(v, bool) or not isinstance(v, (str, int, float)):
            raise Refusal("runway.toml: opening_balance must be a number.")
        try:
            opening = Decimal(str(v).strip())
        except InvalidOperation:
            raise Refusal("runway.toml: opening_balance must be a number.") from None
        if not opening.is_finite() or abs(opening) > MAX_ABS:
            raise Refusal("runway.toml: opening_balance must be a number.")
    delim = cfg.get("delimiter")
    if delim is not None and (not isinstance(delim, str) or len(delim) != 1 or delim in '"\n\r'):
        raise Refusal("runway.toml: delimiter must be one character.")
    tol = cfg.get("edge_tolerance_days", 3)
    if isinstance(tol, bool) or not isinstance(tol, int) or not 0 <= tol <= 7:
        raise Refusal("runway.toml: edge_tolerance_days must be a whole number from 0 to 7.")
    cur = text("currency", None, 8)
    fname = text("file", "transactions.csv", 400) or "transactions.csv"
    file = Path(fname).expanduser()
    if not file.is_absolute():
        file = folder / file
    explicit = frozenset(k for k in cfg if k.endswith("_column"))
    return Config(
        folder=folder,
        file=file,
        date_col=text("date_column", "Date") or "Date",
        amount_col=text("amount_column", "Amount") or "Amount",
        desc_col=text("description_column", "Description") or "Description",
        cat_col=text("category_column", "Category") or "Category",
        bal_col=text("balance_column", None),
        cur_col=text("currency_column", None),
        explicit=explicit,
        currency=cur.strip().upper() if cur else None,
        opening=opening,
        delimiter=delim,
        date_format=choice("date_format", ("dmy", "mdy")),
        decimal=choice("decimal", (".", ",")),
        duplicates=choice("duplicates", ("keep", "drop")) or "keep",
        tolerance=tol,
        key=hashlib.sha256(raw).hexdigest(),
    )


# --------------------------------------------------------------------------- file access
def _norm(name: str) -> str:
    return name.replace("\ufeff", "").strip().casefold()


def _encoding(head: bytes) -> str:
    if head.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16"
    if head.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    try:
        codecs.getincrementaldecoder("utf-8")().decode(head, final=False)
    except UnicodeDecodeError:
        return "cp1252"
    return "utf-8"


@dataclass
class _Layout:
    enc: str
    delim: str
    idx: dict[str, int]  # role -> column index
    width: int


class _Stream:
    """The CSV opened read-only: regular files only, size cap, encoding sniffed, header mapped."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        try:
            fd = os.open(cfg.file, os.O_RDONLY | os.O_NONBLOCK)
        except FileNotFoundError:
            raise Refusal(f"The transactions file was not found: {_inert(cfg.file.name, 60)}.") from None
        except OSError:
            raise Refusal("The transactions file cannot be opened (permission or link problem).") from None
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise Refusal("The transactions path is not a regular file.")
            if st.st_size > MAX_BYTES:
                mb = st.st_size / (1024 * 1024)
                raise Refusal(
                    f"The transactions file is larger than 50 MB ({mb:.0f} MB). Export a shorter period."
                )
            if st.st_size == 0:
                raise Refusal("The file is empty.")
        except BaseException:
            os.close(fd)
            raise
        self.stat = st
        self.raw = os.fdopen(fd, "rb")
        try:
            self.layout = self._layout()
        except BaseException:
            self.raw.close()
            raise

    def _layout(self) -> _Layout:
        head = self.raw.peek(65536)[:65536]
        enc = _encoding(head)
        if enc != "utf-16" and b"\x00" in head:
            raise Refusal("This does not look like a text CSV file (binary content).")
        text = head.decode(enc if enc != "utf-8-sig" else "utf-8-sig", errors="replace")
        first = next((ln for ln in text.splitlines() if ln.strip()), "")
        if not first.strip():
            raise Refusal("The file is empty.")
        cfg = self.cfg
        wanted = [cfg.date_col, cfg.amount_col]
        best: tuple[int, int, str] = (-1, -1, ",")
        for d in (cfg.delimiter,) if cfg.delimiter else (",", ";", "\t", "|"):
            try:
                cells = next(csv.reader([first], delimiter=d))
            except (csv.Error, StopIteration):
                continue
            names = {_norm(c) for c in cells}
            score = sum(_norm(w) in names for w in wanted)
            if (score, len(cells)) > best[:2]:
                best = (score, len(cells), d)
        delim = best[2]
        cells = next(csv.reader([first], delimiter=delim))
        header = [_norm(c) for c in cells]

        def find(name: str) -> int | None:
            return header.index(_norm(name)) if _norm(name) in header else None

        idx: dict[str, int] = {}
        for role, name, required in (
            ("date", cfg.date_col, True),
            ("amount", cfg.amount_col, True),
            ("desc", cfg.desc_col, "description_column" in cfg.explicit),
            ("cat", cfg.cat_col, "category_column" in cfg.explicit),
        ):
            i = find(name)
            if i is None and required:
                found = ", ".join(_inert(c, 20) for c in cells[:12])
                raise Refusal(
                    f"Column '{_inert(name, 30)}' is not in the file. Columns found: {found}. "
                    "Set the column names in runway.toml."
                )
            if i is not None:
                idx[role] = i
        for role, extra in (("bal", cfg.bal_col), ("cur", cfg.cur_col)):
            if extra:
                i = find(extra)
                if i is None:
                    raise Refusal(f"Column '{_inert(extra, 30)}' is not in the file.")
                idx[role] = i
        return _Layout(enc, delim, idx, len(header))

    def rows(self) -> Iterator[tuple[int, list[str]]]:
        """(line number, cells) for every non-blank row below the header."""
        lay = self.layout
        self.raw.seek(0)
        text = io.TextIOWrapper(self.raw, encoding=lay.enc, errors="replace", newline="")
        reader = csv.reader(text, delimiter=lay.delim)
        header_seen = False
        try:
            for row in reader:
                if not any(c.strip() for c in row):
                    continue
                if not header_seen:
                    header_seen = True
                    continue
                yield reader.line_num, row
        except csv.Error:
            raise Refusal(
                "A field in the file is unreasonably long: this does not look like a bank export."
            ) from None
        finally:
            text.detach()

    def close(self) -> None:
        self.raw.close()


# --------------------------------------------------------------------------- cell parsing
_ISO = re.compile(
    r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?:[T ]\d{1,2}:\d{2}(?::\d{2}(?:[.,]\d+)?)?\s*(?:Z|[+-]\d{2}:?\d{2})?)?$"
)
_NUM = re.compile(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})(?:[T ]\d{1,2}:\d{2}(?::\d{2})?)?$")
_COMPACT = re.compile(r"^(\d{4})(\d{2})(\d{2})$")
_DMON = re.compile(r"^(\d{1,2})[ -]([A-Za-z]{3,9})\.?,?[ -](\d{4})$")
_MOND = re.compile(r"^([A-Za-z]{3,9})\.? (\d{1,2}),? (\d{4})$")


def _date_shape(cell: str) -> tuple[str, int, int, int] | None:
    t = cell.strip()
    if m := _ISO.match(t):
        return ("ymd", int(m[1]), int(m[2]), int(m[3]))
    if m := _NUM.match(t):
        return ("num", int(m[1]), int(m[2]), int(m[3]))
    if m := _COMPACT.match(t):
        return ("ymd", int(m[1]), int(m[2]), int(m[3]))
    if m := _DMON.match(t):
        mon = MONTHS.get(m[2][:3].lower())
        return ("ymd", int(m[3]), mon, int(m[1])) if mon else None
    if m := _MOND.match(t):
        mon = MONTHS.get(m[1][:3].lower())
        return ("ymd", int(m[3]), mon, int(m[2])) if mon else None
    return None


def _to_date(shape: tuple[str, int, int, int], fmt: str | None) -> date | None:
    kind, a, b, c = shape
    try:
        if kind == "ymd":
            y, m, d = a, b, c
        elif fmt == "dmy":
            y, m, d = c, b, a
        elif fmt == "mdy":
            y, m, d = c, a, b
        else:
            return None
        if not YEAR_MIN <= y <= YEAR_MAX:
            return None
        return date(y, m, d)
    except ValueError:
        return None


_WS = re.compile(r"[\s\u00a0\u202f\u2009'\u2019]")


def _amount_shape(cell: str) -> tuple[bool, str, str | None] | None:
    """(negative, digits-and-separators, currency) or None when the cell is not an amount."""
    t = _WS.sub("", cell.strip()).replace("\u2212", "-").replace("\u2013", "-")
    if not t:
        return None
    cur: set[str] = set()
    for sym, code in SYMBOLS.items():
        if sym in t:
            cur.add(code)
            t = t.replace(sym, "")
    if m := re.match(r"^([A-Za-z]{3})(?=[\d(+\-.,])", t):
        cur.add(m[1].upper())
        t = t[3:]
    elif m := re.search(r"(?<=[\d)])([A-Za-z]{3})$", t):
        cur.add(m[1].upper())
        t = t[:-3]
    if len(cur) > 1:
        return None
    negs = 0
    if t.startswith("(") and t.endswith(")"):
        negs += 1
        t = t[1:-1]
    if t[:1] in "+-":
        negs += t[0] == "-"
        t = t[1:]
    if t[-1:] in "+-":
        negs += t[-1] == "-"
        t = t[:-1]
    if negs > 1 or not re.fullmatch(r"[\d.,]*\d[\d.,]*", t):
        return None
    return (negs == 1, t, next(iter(cur), None))


def _grouped(ip: str, sep: str) -> bool:
    parts = ip.split(sep)
    return (
        parts[0].isdigit() and 1 <= len(parts[0]) <= 3 and all(len(p) == 3 and p.isdigit() for p in parts[1:])
    )


def _sep_evidence(body: str) -> str | None:
    """Which character is the decimal separator here: '.', ',', 'amb' (cannot tell) or None (no separators).
    Raises ValueError when the shape is impossible in any convention."""
    dots, commas = body.count("."), body.count(",")
    if dots and commas:
        last = max(body.rfind("."), body.rfind(","))
        dec = body[last]
        thou = "," if dec == "." else "."
        ip, fp = body[:last], body[last + 1 :]
        if body.count(dec) != 1 or not fp.isdigit() or not _grouped(ip, thou):
            raise ValueError
        return dec
    sep = "." if dots else "," if commas else None
    if sep is None:
        return None
    other = "," if sep == "." else "."
    if body.count(sep) > 1:
        if not _grouped(body, sep):
            raise ValueError
        return other
    ip, fp = body.split(sep)
    if (ip and not ip.isdigit()) or not fp.isdigit():
        raise ValueError
    if len(fp) != 3 or ip in ("", "0") or len(ip) > 3:
        return sep
    return "amb"


def _decimal_value(neg: bool, body: str, dec: str) -> Decimal:
    thou = "," if dec == "." else "."
    ip, _, fp = body.partition(dec)
    if dec in fp or (dec in body and not fp):
        raise ValueError
    if thou in ip:
        if not _grouped(ip, thou):
            raise ValueError
        ip = ip.replace(thou, "")
    if (ip and not ip.isdigit()) or (fp and not fp.isdigit()) or not (ip or fp):
        raise ValueError
    try:
        v = Decimal(f"{ip or '0'}.{fp or '0'}")
    except InvalidOperation:
        raise ValueError from None
    if v > MAX_ABS:
        raise ValueError
    return -v if neg else v


# --------------------------------------------------------------------------- analysis
@dataclass
class RowError:
    line: int
    reason: str
    echo: str


@dataclass
class _Month:
    rev: Decimal = Decimal(0)
    exp: Decimal = Decimal(0)
    refund: Decimal = Decimal(0)
    n: int = 0
    cats: dict[str, Decimal] = field(default_factory=dict)
    top: list[tuple[Decimal, date, str]] = field(default_factory=list)


@dataclass
class Report:
    rows: int = 0
    errors: list[RowError] = field(default_factory=list)
    duplicates: int = 0
    warnings: list[str] = field(default_factory=list)
    currency: str | None = None
    first_date: date | None = None
    last_date: date | None = None
    cash: Decimal | None = None
    cash_source: str = ""
    usable_months: int = 0
    partial_note: str = ""
    has_categories: bool = False
    gross_burn_3m: Decimal | None = None
    revenue_3m: Decimal | None = None
    net_burn_3m: Decimal | None = None
    net_burn_min: Decimal | None = None
    net_burn_max: Decimal | None = None
    range_months: int = 0
    runway: Decimal | None = None
    runway_low: Decimal | None = None
    runway_high: Decimal | None = None
    top_categories: list[tuple[str, Decimal]] = field(default_factory=list)
    top_outflows: list[tuple[Decimal, date, str]] = field(default_factory=list)


def _scan(stream: _Stream, cfg: Config) -> tuple[str | None, str, str | None]:
    """Pass 1: evidence only. Returns (date format, decimal separator, currency); refuses ambiguity."""
    idx = stream.layout.idx
    dmy = mdy = amb_dates = 0
    dot = comma = amb_dec = 0
    cur: set[str] = {cfg.currency} if cfg.currency else set()
    n = 0
    for _line, row in stream.rows():
        n += 1
        if len(row) <= max(idx["date"], idx["amount"]):
            continue
        shape = _date_shape(row[idx["date"]])
        if shape and shape[0] == "num":
            _k, a, b, _y = shape
            if a > 12 and b > 12:
                pass
            elif a > 12:
                dmy += 1
            elif b > 12:
                mdy += 1
            else:
                amb_dates += 1
        cells = [row[idx["amount"]]]
        if "bal" in idx and idx["bal"] < len(row):
            cells.append(row[idx["bal"]])
        for cell in cells:
            s = _amount_shape(cell) if cell.strip() else None
            if s is None:
                continue
            if s[2]:
                cur.add(s[2])
            try:
                ev = _sep_evidence(s[1])
            except ValueError:
                continue
            if ev == ".":
                dot += 1
            elif ev == ",":
                comma += 1
            elif ev == "amb":
                amb_dec += 1
        if "cur" in idx and idx["cur"] < len(row):
            c = row[idx["cur"]].strip().upper()
            if c and re.fullmatch(r"[A-Z0-9]{1,8}", c):
                cur.add(c)
    if n == 0:
        raise Refusal("The file has no rows below the header.")
    if len(cur) > 1:
        raise Refusal(
            f"Mixed currencies in one file ({', '.join(sorted(_inert(c, 8) for c in cur))}): "
            "export one currency per file."
        )
    fmt = cfg.date_format
    if fmt is None:
        if dmy and mdy:
            raise Refusal(
                "The dates are mixed: some are day-first and some month-first. Fix the export or set date_format."
            )
        if dmy:
            fmt = "dmy"
        elif mdy:
            fmt = "mdy"
        elif amb_dates:
            raise Refusal(
                "Dates like 03/04/2026 cannot be told apart (day first or month first). "
                'Set date_format = "dmy" or "mdy" in runway.toml.'
            )
    dec = cfg.decimal
    if dec is None:
        if dot and comma:
            raise Refusal("The amounts mix decimal points and decimal commas. Fix the export or set decimal.")
        if dot:
            dec = "."
        elif comma:
            dec = ","
        elif amb_dec:
            raise Refusal(
                "Amounts like 1,234 cannot be told apart (one thousand two hundred thirty-four, or 1.234). "
                'Set decimal = "." or "," in runway.toml.'
            )
        else:
            dec = "."
    return fmt, dec, next(iter(cur), None)


def _add_months(ym: tuple[int, int], k: int) -> tuple[int, int]:
    n = ym[0] * 12 + (ym[1] - 1) + k
    return n // 12, n % 12 + 1


def _month_len(ym: tuple[int, int]) -> int:
    nxt = _add_months(ym, 1)
    return (date(nxt[0], nxt[1], 1) - date(ym[0], ym[1], 1)).days


def _q(x: Decimal, places: str = "0.01") -> Decimal:
    return x.quantize(Decimal(places), rounding=ROUND_HALF_UP)


def analyze(cfg: Config) -> Report:
    stream = _Stream(cfg)
    try:
        fmt, dec, cur = _scan(stream, cfg)
        return _aggregate(stream, cfg, fmt, dec, cur)
    finally:
        stream.close()


def _aggregate(stream: _Stream, cfg: Config, fmt: str | None, dec: str, cur: str | None) -> Report:
    idx = stream.layout.idx
    rep = Report(currency=cur, has_categories="cat" in idx)
    months: dict[tuple[int, int], _Month] = {}
    seen: set[int] = set()
    total = Decimal(0)
    bal_first: tuple[date, Decimal] | None = (
        None  # first and last occurrence of the latest date, by file order
    )
    bal_last: tuple[date, Decimal] | None = None
    first_row_date: date | None = None
    last_row_date: date | None = None
    bad = 0
    ncats: set[str] = set()
    need = max(idx["date"], idx["amount"], idx.get("bal", 0))
    for line, row in stream.rows():
        if len(row) <= need:
            rep.errors.append(RowError(line, f"too few fields (found {len(row)})", ""))
            bad += 1
            continue
        shape = _date_shape(row[idx["date"]])
        d = _to_date(shape, fmt) if shape else None
        if d is None:
            reason = "date not recognised" if shape is None else "date impossible or out of range"
            rep.errors.append(RowError(line, reason, _inert(row[idx["date"]])))
            bad += 1
            continue
        s = _amount_shape(row[idx["amount"]])
        try:
            if s is None:
                raise ValueError
            amount = _decimal_value(s[0], s[1], dec)
        except ValueError:
            rep.errors.append(RowError(line, "amount not recognised", _inert(row[idx["amount"]])))
            bad += 1
            continue
        balance: Decimal | None = None
        if "bal" in idx and row[idx["bal"]].strip():
            bs = _amount_shape(row[idx["bal"]])
            try:
                if bs is None:
                    raise ValueError
                balance = _decimal_value(bs[0], bs[1], dec)
            except ValueError:
                rep.errors.append(RowError(line, "balance not recognised", _inert(row[idx["bal"]])))
                bad += 1
                continue
        key = int.from_bytes(
            hashlib.blake2b("\x1f".join(row).encode("utf-8", "replace"), digest_size=8).digest()
        )
        if key in seen:
            rep.duplicates += 1
            if cfg.duplicates == "drop":
                continue
        else:
            seen.add(key)
        desc = row[idx["desc"]] if "desc" in idx and idx["desc"] < len(row) else ""
        raw_cat = row[idx["cat"]] if "cat" in idx and idx["cat"] < len(row) else ""
        label = _label(raw_cat)
        if label not in ncats and len(ncats) >= MAX_CATEGORIES:
            label = "Other"
        ncats.add(label)
        refund = amount > 0 and bool(REFUND.search(f"{desc} {raw_cat}"))

        rep.rows += 1
        total += amount
        if rep.first_date is None or d < rep.first_date:
            rep.first_date = d
        if rep.last_date is None or d > rep.last_date:
            rep.last_date = d
        if first_row_date is None:
            first_row_date = d
        last_row_date = d
        if balance is not None:
            if bal_last is None or d >= bal_last[0]:
                bal_last = (d, balance)
            if bal_first is None or d > bal_first[0]:
                bal_first = (d, balance)
        m = months.setdefault((d.year, d.month), _Month())
        m.n += 1
        if amount < 0:
            m.exp += -amount
            m.cats[label] = m.cats.get(label, Decimal(0)) + -amount
            item = (-amount, d, label)
            if len(m.top) < 5:
                heapq.heappush(m.top, item)
            else:
                heapq.heappushpop(m.top, item)
        elif refund:
            m.refund += amount
            m.cats[label] = m.cats.get(label, Decimal(0)) - amount
        else:
            m.rev += amount
    if rep.rows == 0 or bad / Decimal(rep.rows + bad or 1) > MAX_BAD_FRACTION:
        if rep.rows == 0:
            raise Refusal(
                f"No readable rows: all {bad} rows failed to parse. Check the column names, delimiter and "
                "date format in runway.toml."
            )
        raise Refusal(
            f"Too many rows could not be read ({bad} of {rep.rows + bad}), so no figures are given. "
            "Check the column mapping, date format and delimiter in runway.toml."
        )
    assert rep.first_date is not None and rep.last_date is not None
    if bad:
        rep.warnings.append(
            f"{bad} row{'s' if bad != 1 else ''} could not be read and {'were' if bad != 1 else 'was'} skipped."
        )
    if rep.duplicates:
        fate = (
            "dropped"
            if cfg.duplicates == "drop"
            else 'kept (set duplicates = "drop" if the file overlaps itself)'
        )
        rep.warnings.append(
            f"{rep.duplicates} exact duplicate {'row' if rep.duplicates == 1 else 'rows'} found and {fate}."
        )
    # ---- cash
    if "bal" in idx and bal_last is not None and bal_first is not None:
        descending = (
            first_row_date is not None and last_row_date is not None and first_row_date > last_row_date
        )
        rep.cash = (bal_first if descending else bal_last)[1]
        rep.cash_source = "the balance column"
    elif cfg.opening is not None:
        rep.cash = cfg.opening + total
        rep.cash_source = "the opening balance in runway.toml plus every transaction"
    # ---- months
    first_ym = (rep.first_date.year, rep.first_date.month)
    last_ym = (rep.last_date.year, rep.last_date.month)

    def complete(ym: tuple[int, int]) -> bool:
        m = months.get(ym)
        if m is None or m.n == 0:
            return False
        if ym == first_ym and rep.first_date.day - 1 > cfg.tolerance:  # type: ignore[union-attr]
            return False
        return not (ym == last_ym and _month_len(ym) - rep.last_date.day > cfg.tolerance)  # type: ignore[union-attr]

    cursor = last_ym
    if not complete(cursor):
        start = rep.first_date if cursor == first_ym else date(cursor[0], cursor[1], 1)
        rep.partial_note = (
            f"The data for {cursor[0]}-{cursor[1]:02d} runs only from {start} to {rep.last_date}: "
            "a partial month, not counted in burn."
        )
        cursor = _add_months(cursor, -1)
    usable: list[tuple[int, int]] = []
    while cursor >= first_ym and complete(cursor):
        usable.append(cursor)
        cursor = _add_months(cursor, -1)
    usable.reverse()
    if cursor >= first_ym:
        gap = f"{cursor[0]}-{cursor[1]:02d}"
        if cursor not in months:
            rep.warnings.append(
                f"No transactions in {gap}: months before it are not used. Check the export for a gap."
            )
        elif not complete(cursor):
            rep.warnings.append(
                f"{gap} is only partly covered by the file, so it and earlier months are not used."
            )
    rep.usable_months = len(usable)
    series: list[tuple[Decimal, Decimal, Decimal]] = []  # (gross spending, revenue, net burn)
    for ym in usable:
        m = months[ym]
        gross = m.exp - m.refund
        series.append((gross, m.rev, gross - m.rev))
    if len(usable) >= 1:
        # the figures below use the last three full months; with fewer than three they describe what exists
        last3 = series[-MIN_MONTHS:]
        n3 = Decimal(len(last3))
        rep.gross_burn_3m = sum((s[0] for s in last3), Decimal(0)) / n3
        rep.revenue_3m = sum((s[1] for s in last3), Decimal(0)) / n3
        rep.net_burn_3m = sum((s[2] for s in last3), Decimal(0)) / n3
        window = series[-RANGE_MONTHS:]
        rep.range_months = len(window)
        rep.net_burn_min = min(s[2] for s in window)
        rep.net_burn_max = max(s[2] for s in window)
        cats: dict[str, Decimal] = {}
        outflows: list[tuple[Decimal, date, str]] = []
        for ym in usable[-MIN_MONTHS:]:
            for c, v in months[ym].cats.items():
                cats[c] = cats.get(c, Decimal(0)) + v
            outflows.extend(months[ym].top)
        total_spend = sum((v for v in cats.values() if v > 0), Decimal(0))
        if rep.has_categories and total_spend > 0:
            ranked = sorted(((c, v) for c, v in cats.items() if v > 0), key=lambda kv: (-kv[1], kv[0]))
            rep.top_categories = [(c, v / total_spend * 100) for c, v in ranked[:5]]
        outflows.sort(key=lambda t: (t[0], t[1]), reverse=True)
        rep.top_outflows = outflows[:5]
        if rep.usable_months >= MIN_MONTHS and rep.cash is not None:
            assert rep.net_burn_3m is not None
            if rep.cash <= 0:
                rep.runway = Decimal("0.0")
            elif rep.net_burn_3m > 0:
                rep.runway = _q(rep.cash / rep.net_burn_3m, "0.1")
            if rep.net_burn_max is not None and rep.net_burn_max > 0:
                rep.runway_low = _q(max(rep.cash, Decimal(0)) / rep.net_burn_max, "0.1")
                if rep.net_burn_min is not None and rep.net_burn_min > 0:
                    rep.runway_high = _q(max(rep.cash, Decimal(0)) / rep.net_burn_min, "0.1")
    return rep


# --------------------------------------------------------------------------- text
def _money(x: Decimal, cur: str | None = None) -> str:
    s = f"{_q(x):,.2f}"
    return f"{cur} {s}" if cur else s


def _mo(x: Decimal) -> str:
    return f"{_q(x, '0.1'):.1f} months"


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _short_data(r: Report) -> str:
    n = r.usable_months
    return (
        f"I only have {_plural(n, 'month')} of data (I need {MIN_MONTHS} full months for a runway estimate), "
        "so I am not estimating runway."
    )


def _stale(r: Report, today: date | None) -> str:
    assert r.last_date is not None
    days = ((today or date.today()) - r.last_date).days
    return (
        f"The data is {days} days old (last transaction {r.last_date}); newer spending is not in these numbers."
        if days > STALE_DAYS
        else ""
    )


def _cap(lines: list[str]) -> str:
    out = ""
    for ln in lines:
        if not ln:
            continue
        if len((out + ln + "\n").encode()) > CAP_OUT:
            out += "(shortened)\n"
            break
        out += ln + "\n"
    return out.rstrip()


def render_summary(r: Report, today: date | None = None) -> str:
    assert r.last_date is not None
    cur = r.currency
    head = (
        f"Runway summary. Data from {r.first_date} to {r.last_date}"
        + (f", currency {cur}" if cur else ", currency not stated")
        + "."
    )
    lines = [head]
    if r.cash is not None:
        lines.append(f"Cash on hand: {_money(r.cash, cur)} as of {r.last_date}, from {r.cash_source}.")
    else:
        lines.append(
            "Cash on hand: unknown. Set balance_column or opening_balance in runway.toml to get a runway figure."
        )
    if r.usable_months < MIN_MONTHS:
        lines.append(_short_data(r))
    if r.net_burn_3m is not None:
        k = min(r.usable_months, MIN_MONTHS)
        lines.append(
            f"Average over the last {_plural(k, 'full month')}: spending {_money(r.gross_burn_3m or Decimal(0))} a month, "
            f"revenue {_money(r.revenue_3m or Decimal(0))} a month, net burn {_money(r.net_burn_3m)} a month."
        )
    if r.usable_months >= MIN_MONTHS and r.cash is not None and r.net_burn_3m is not None:
        if r.net_burn_3m <= 0:
            lines.append(
                f"You are not burning cash on this average (net cash flow {_money(-r.net_burn_3m)} a month in), "
                "so runway is not limited by it."
            )
        elif r.runway is not None:
            lines.append(f"Runway: about {_mo(r.runway)} at the 3-month average net burn.")
            if r.runway_low is not None and r.net_burn_max is not None:
                best = (
                    f"{_mo(r.runway_high)} in the best month (burn {_money(r.net_burn_min or Decimal(0))})"
                    if r.runway_high is not None
                    else "no limit in the best month, which did not burn cash"
                )
                lines.append(
                    f"Uncertainty: over the last {_plural(r.range_months, 'full month')} the range is "
                    f"{_mo(r.runway_low)} in the worst month (burn {_money(r.net_burn_max)}) to {best}."
                )
    if r.top_categories:
        lines.append(
            "Top spending categories, last 3 full months: "
            + ", ".join(f"{c} {_q(p, '0.1'):.1f}%" for c, p in r.top_categories)
            + "."
        )
    elif not r.has_categories and r.usable_months:
        lines.append("There is no category column in the file, so there is no spending breakdown.")
    if r.top_outflows:
        lines.append(
            "Largest single outflows, last 3 full months: "
            + "; ".join(
                f"{_money(a)} on {d}" + (f" ({c})" if r.has_categories else "") for a, d, c in r.top_outflows
            )
            + "."
        )
    if r.partial_note:
        lines.append(r.partial_note)
    lines.extend(r.warnings)
    if r.errors:
        e = r.errors[0]
        lines.append(
            f"{_plural(len(r.errors), 'row')} could not be read; the first is line {e.line}: {e.reason}"
            + (f" ('{e.echo}')" if e.echo else "")
            + "."
        )
    stale = _stale(r, today)
    if stale:
        lines.append(stale)
    return _cap(lines)


def render_scenario(
    r: Report, hire: Decimal, pct: Decimal, one_off: Decimal, today: date | None = None
) -> str:
    cur = r.currency
    if r.usable_months < MIN_MONTHS:
        return _short_data(r) + " A scenario needs the 3-month averages."
    if r.cash is None or r.gross_burn_3m is None or r.revenue_3m is None or r.net_burn_3m is None:
        return "Cash on hand is unknown, so I cannot run a scenario. Set balance_column or opening_balance in runway.toml."
    gross, rev, cash = r.gross_burn_3m, r.revenue_3m, r.cash
    net0 = gross - rev
    factor = Decimal(1) + pct / 100
    rev1 = rev * factor
    net1 = gross + hire - rev1
    cash1 = cash - one_off
    lines = [
        f"Scenario on the 3-month averages to {r.last_date}"
        + (f" ({cur})" if cur else "")
        + f": hire cost {_money(hire)} a month, revenue change {pct.normalize():f}%, one-off spend {_money(one_off)}.",
        "Formula: runway = (cash - one-off) / (spending + hire cost - revenue x (1 + change / 100)), per month.",
    ]
    if net0 > 0:
        run0 = _mo(_q(max(cash, Decimal(0)) / net0, "0.1")) if cash > 0 else _mo(Decimal(0))
        lines.append(
            f"Before: {_money(cash)} / ({_money(gross)} - {_money(rev)}) = {_money(cash)} / {_money(net0)}; runway before: {run0}"
        )
    else:
        lines.append(
            f"Before: net burn {_money(net0)} a month; runway before: not burning, so no limit from burn."
        )
    after = (
        f"After: ({_money(cash)} - {_money(one_off)}) / ({_money(gross)} + {_money(hire)} - "
        f"{_money(rev)} x {factor.normalize():f} [revenue {_money(rev1)}]) = {_money(cash1)} / {_money(net1)}"
    )
    if cash1 <= 0:
        lines.append(after + "; runway after: 0.0 months. The one-off spend is more than the cash on hand.")
    elif net1 <= 0:
        lines.append(after + "; runway after: not burning (revenue covers spending), so no limit from burn.")
    else:
        lines.append(after + f"; runway after: {_mo(cash1 / net1)}")
    lines.append("Pure arithmetic on past averages: it is not a forecast.")
    return _cap(lines)


def render_status(r: Report | None, path: Path, *, error: str | None = None, now: float | None = None) -> str:
    import time

    try:
        st = os.stat(path)
    except OSError:
        return f"Transactions file: not found ({_inert(path.name, 60)}). Put the export there and check `file` in runway.toml."
    days = int(((now if now is not None else time.time()) - st.st_mtime) // 86400)
    lines = [
        f"Transactions file: found ({_inert(path.name, 60)}), last changed {_plural(max(days, 0), 'day')} ago."
    ]
    if error:
        lines.append(error)
    if r is not None:
        lines.append(f"{_plural(r.rows, 'row')} read, covering {r.first_date} to {r.last_date}.")
        lines.append(f"Full months usable for burn: {r.usable_months}.")
        if r.errors:
            lines.append(f"{_plural(len(r.errors), 'row')} could not be parsed:")
            for e in r.errors[:5]:
                lines.append(f"line {e.line}: {e.reason}" + (f" ('{e.echo}')" if e.echo else ""))
        else:
            lines.append("0 rows could not be parsed.")
        lines.extend(r.warnings)
    return _cap(lines)


def source_items(r: Report, today: date | None = None) -> list[dict[str, str]]:
    """The context-pack line: numbers only (no names, no descriptions, no category labels)."""
    assert r.last_date is not None
    cur = r.currency
    t = f"Runway (startup finances{', ' + cur if cur else ''}, data to {r.last_date}): "
    parts = [f"cash on hand {_money(r.cash)}" if r.cash is not None else "cash on hand not known"]
    if r.usable_months < MIN_MONTHS:
        parts.append(f"only {_plural(r.usable_months, 'month')} of data, so no runway estimate")
    elif r.net_burn_3m is not None:
        k = MIN_MONTHS
        if r.net_burn_3m <= 0:
            parts.append(
                f"not burning cash, net cash flow {_money(-r.net_burn_3m)} a month in over the last {k} full months"
            )
        else:
            parts.append(f"average net burn {_money(r.net_burn_3m)} a month over the last {k} full months")
            if r.runway is not None:
                s = f"runway about {_mo(r.runway)}"
                if r.runway_low is not None:
                    s += (
                        f" ({_q(r.runway_low, '0.1'):.1f} to {_q(r.runway_high, '0.1'):.1f})"
                        if r.runway_high is not None
                        else f" (worst month {_mo(r.runway_low)})"
                    )
                parts.append(s)
    stale = _stale(r, today)
    text = (
        t
        + "; ".join(parts)
        + "."
        + (f" The data is {((today or date.today()) - r.last_date).days} days old." if stale else "")
    )
    return [{"id": "runway", "text": text[:500]}]


# --------------------------------------------------------------------------- service (cache, background parse, protocol)
def _num(v: Any, lo: Decimal, hi: Decimal) -> Decimal:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError
    d = Decimal(repr(v)) if isinstance(v, float) else Decimal(v)
    if not d.is_finite() or d < lo or d > hi:
        raise ValueError
    return d


class _Job:
    def __init__(self) -> None:
        self.report: Report | None = None
        self.error: Refusal | None = None
        self.done = threading.Event()

    def run(self, cfg: Config) -> None:
        try:
            self.report = analyze(cfg)
        except Refusal as e:
            self.error = e
        except Exception as e:  # noqa: BLE001 - a bug must not kill the plug-in or leak row content
            self.error = Refusal(f"The file could not be analysed (internal error: {type(e).__name__}).")
        finally:
            self.done.set()


class Service:
    def __init__(self, folder: Path | str | None = None, wait_s: float = 3.0) -> None:
        self.folder = Path(folder or os.environ.get("PA_PLUGIN_DATA_DIR") or ".")
        self.wait_s = wait_s
        self._lock = threading.Lock()
        self._key: tuple[Any, ...] | None = None
        self._job: _Job | None = None

    def _get(self) -> tuple[Config, Report]:
        cfg = load_config(self.folder)
        try:
            st = os.stat(cfg.file)
            key: tuple[Any, ...] = (cfg.key, str(cfg.file), st.st_size, st.st_mtime_ns, st.st_ino)
        except OSError:
            key = (cfg.key, str(cfg.file), None)
        with self._lock:
            if self._job is None or self._key != key:
                job = _Job()
                self._job, self._key = job, key
                threading.Thread(target=job.run, args=(cfg,), daemon=True).start()
            job = self._job
        if not job.done.wait(self.wait_s):
            raise Pending
        if job.error is not None:
            raise job.error
        assert job.report is not None
        return cfg, job.report

    def call(self, tool: str, args: dict[str, Any], today: date | None = None) -> str:
        try:
            if tool == "scenario":
                if set(args) - {"hire_cost_per_month", "revenue_change_percent", "one_off_spend"}:
                    return "Invalid arguments: only hire_cost_per_month, revenue_change_percent and one_off_spend are accepted."
                try:
                    hire = _num(args.get("hire_cost_per_month", 0), Decimal(0), Decimal(10) ** 9)
                    pct = _num(args.get("revenue_change_percent", 0), Decimal(-100), Decimal(1000))
                    one = _num(args.get("one_off_spend", 0), Decimal(0), Decimal(10) ** 12)
                except (ValueError, InvalidOperation):
                    return (
                        "Invalid arguments: hire_cost_per_month and one_off_spend must be numbers of at least 0, "
                        "revenue_change_percent a number from -100 to 1000."
                    )
            elif args:
                return "Invalid arguments: this tool takes none."
            if tool == "status":
                return self._status()
            _cfg, rep = self._get()
        except Refusal as e:
            return str(e)
        except Pending:
            return "Still reading the transactions file (it is large). Ask again in a few seconds."
        if tool == "summary":
            return render_summary(rep, today)
        return render_scenario(rep, hire, pct, one, today)

    def _status(self) -> str:
        cfg = load_config(self.folder)
        try:
            _c, rep = self._get()
        except Refusal as e:
            return render_status(None, cfg.file, error=str(e))
        except Pending:
            return render_status(None, cfg.file, error="Still reading the file (it is large).")
        return render_status(rep, cfg.file)

    def summary(self, source: str, query: str) -> list[dict[str, str]]:
        if source != "finance":
            return []
        try:
            _cfg, rep = self._get()
        except (Refusal, Pending):
            return []
        return source_items(rep)

    def handle(self, req: Any) -> dict[str, Any]:
        rid = req.get("id") if isinstance(req, dict) else None

        def err(msg: str) -> dict[str, Any]:
            return {"v": 1, "id": rid, "ok": False, "error": msg}

        def ok(result: Any) -> dict[str, Any]:
            return {"v": 1, "id": rid, "ok": True, "result": result}

        if not isinstance(req, dict):
            return err("bad request")
        method, params = req.get("method"), req.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return err("bad params")
        try:
            if method == "hello":
                tools = [{"name": k, "description": v} for k, v in TOOLS.items()]
                return ok({"protocol": 1, "id": "runway", "tools": tools})
            if method == "call":
                tool, args = params.get("tool"), params.get("args") or {}
                if tool not in TOOLS or not isinstance(args, dict):
                    return err("unknown tool")
                return ok({"text": self.call(str(tool), args)})
            if method == "summary":
                return ok({"items": self.summary(str(params.get("source")), str(params.get("query", "")))})
        except Exception as e:  # noqa: BLE001 - never crash the protocol loop
            return err(f"internal error: {type(e).__name__}")
        return err("unknown method")


def main() -> None:
    svc = Service()
    for line in sys.stdin:
        try:
            out = svc.handle(json.loads(line))
        except ValueError:
            out = {"v": 1, "id": None, "ok": False, "error": "bad json"}
        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
