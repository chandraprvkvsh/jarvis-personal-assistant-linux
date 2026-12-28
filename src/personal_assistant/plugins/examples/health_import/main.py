"""Health import plug-in for the Jarvis Console (protocol 1.1, stdio). Standard library only.

Reads the user's exported health files from this plug-in's data folder (`$PA_PLUGIN_DATA_DIR`, also the working
directory), as named in `health.toml` (default: `export.xml`):

- Apple Health `export.xml`, streamed with `xml.parsers.expat` and hardened by hand: any ENTITY declaration and any
  external DTD is refused (Apple's own internal element/attribute DTD is fine), parameter entities are never read,
  nothing is fetched, nesting is capped. No tree is built.
- Google Fit / Fitbit style long CSV (date, metric, value, unit) with a configurable column map.

It answers with SUMMARY NUMBERS and with capture PROPOSALS as text. Proposals are returned as protocol 1.1
`owner_text` (and the tool is `owner_only`): the console shows them to the user only, never to the model. It never writes anywhere (no builtin `open`, files
opened `O_RDONLY`), has no network or process modules, and never returns device names, source names, notes or file
names: only dates and numbers are ever put in an output.

Guarantees (each has a test in tests/plugins_health/):
- input policy: a regular `.xml` or `.csv` file of at most 200 MB, streamed; anything else is refused;
- days are bucketed in the configured IANA time zone, or in each record's own UTC offset (DST-correct either way);
  sleep is the union of overlapping asleep segments, counted on the WAKE date;
- units are converted (hours/minutes/seconds, lb/g/kg); implausible values are excluded AND counted, never silent;
- exact duplicate records are dropped and counted; overlapping sources never add up (highest source per day);
- malformed rows are listed with their line number and at most 40 inert characters of the bad cell;
- no safety-gate logic lives here: the assistant's own gates handle that.
"""

from __future__ import annotations

import codecs
import csv
import hashlib
import json
import math
import os
import re
import stat
import sys
import threading
import tomllib
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any, BinaryIO
from xml.parsers import expat
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

MAX_BYTES = 200 * 1024 * 1024
MAX_CONFIG_BYTES = 64 * 1024
MAX_FILES = 4
MAX_DEPTH = 64
MAX_ERRORS_KEPT = 50
MAX_BAD_FRACTION = 0.25
MAX_SOURCES = 512
MAX_DEDUPE = 5_000_000
ECHO = 40
CAP_OUT = 3900  # bytes: the host keeps 4096
YEAR_MIN, YEAR_MAX = 1990, 2100
SESSION_GAP_S = 3 * 3600  # asleep segments closer than this belong to one sleep
LIMITS = {  # plausible ranges: anything outside is excluded and counted
    "sleep_max_h": 16.0,
    "hr_min": 25.0,
    "hr_max": 140.0,
    "steps_max": 100_000.0,
    "weight_min_kg": 20.0,
    "weight_max_kg": 400.0,
    "workout_max_min": 1440.0,
}

TOOLS: dict[str, str] = {
    "summary": "Last 7, 14 or 30 days of sleep per night, resting heart rate, steps, workouts and weight from your exported health files: averages, lowest and highest, days with data and a rough direction of change. Numbers only, read-only.",
    "status": "Which kinds of exported health file were read, the date range they cover, how many rows could not be parsed and how many values were set aside as implausible. No file names, device names or notes.",
    "propose_logs": "Proposes capture entries such as sleep hours or steps for recent days, as text for the owner to review on screen. It does not write anywhere; the owner approves any entry separately in Vitalis.",
}
SOURCE = "health_summary"
OWNER_ONLY = frozenset({"propose_logs"})  # protocol 1.1: their text is returned as owner_text

KEYS = ("sleep", "resting_hr", "steps", "workout_count", "workout_minutes", "weight")
CONFIG_KEYS = {
    "files", "timezone", "date_column", "metric_column", "value_column", "unit_column", "delimiter",
    "date_format", "decimal", "metric_map",
}  # fmt: skip
LABEL = {
    "sleep": "sleep",
    "resting_hr": "resting heart rate",
    "steps": "steps",
    "workouts": "workouts",
    "weight": "weight",
}

# Apple Health identifiers
A_STEPS = "HKQuantityTypeIdentifierStepCount"
A_RHR = "HKQuantityTypeIdentifierRestingHeartRate"
A_MASS = "HKQuantityTypeIdentifierBodyMass"
A_SLEEP = "HKCategoryTypeIdentifierSleepAnalysis"
A_ASLEEP = frozenset(
    "HKCategoryValueSleepAnalysis" + s for s in ("Asleep", "AsleepCore", "AsleepDeep", "AsleepREM", "AsleepUnspecified")
)  # fmt: skip
A_TYPES = {A_STEPS: "steps", A_RHR: "resting_hr", A_MASS: "weight", A_SLEEP: "sleep"}

# CSV metric names (normalised to lowercase letters and single underscores) -> family
ALIASES: dict[str, tuple[str, ...]] = {
    "sleep": ("sleep", "sleep_duration", "sleep_hours", "time_asleep", "asleep", "total_sleep"),
    "resting_hr": ("resting_heart_rate", "resting_hr", "rhr", "heart_rate_resting", "resting_pulse"),
    "steps": ("steps", "step_count", "stepcount", "daily_steps"),
    "workout": ("workout", "workouts", "exercise", "exercise_minutes", "workout_minutes"),
    "weight": ("weight", "body_weight", "body_mass", "bodymass", "weight_kg"),
}
FAMILIES = tuple(ALIASES)
# unit -> multiplier into the canonical unit (sleep: hours, workout: minutes, weight: kg)
TIME_H = {"h": 1.0, "hr": 1.0, "hrs": 1.0, "hour": 1.0, "hours": 1.0, "min": 1 / 60, "mins": 1 / 60,
          "minute": 1 / 60, "minutes": 1 / 60, "s": 1 / 3600, "sec": 1 / 3600, "secs": 1 / 3600,
          "second": 1 / 3600, "seconds": 1 / 3600}  # fmt: skip
TIME_MIN = {k: v * 60 for k, v in TIME_H.items()}
MASS_KG = {"kg": 1.0, "kgs": 1.0, "kilogram": 1.0, "kilograms": 1.0, "lb": 0.45359237, "lbs": 0.45359237,
           "pound": 0.45359237, "pounds": 0.45359237, "g": 0.001}  # fmt: skip
HR_UNITS = {"bpm": 1.0, "count/min": 1.0, "beats/min": 1.0, "/min": 1.0, "count": 1.0}
STEP_UNITS = {"count": 1.0, "steps": 1.0, "step": 1.0}
UNITS = {"sleep": TIME_H, "workout": TIME_MIN, "weight": MASS_KG, "resting_hr": HR_UNITS, "steps": STEP_UNITS}
DEFAULT_UNIT = {"sleep": "h", "workout": "min", "weight": "kg", "resting_hr": "bpm", "steps": "count"}

_ISO = re.compile(
    r"\A(\d{4})-(\d{2})-(\d{2})(?:[ T](\d{2}):(\d{2})(?::(\d{2})(?:\.\d{1,9})?)?\s?(Z|[+-]\d{2}:?\d{2})?)?\Z"
)
_YMD_SLASH = re.compile(r"\A(\d{4})/(\d{1,2})/(\d{1,2})\Z")
_COMPACT = re.compile(r"\A(\d{4})(\d{2})(\d{2})\Z")
_DMY = re.compile(r"\A(\d{1,2})([/.\-])(\d{1,2})\2(\d{4})\Z")
_NUM = re.compile(r"\A\d+(?:\.\d+)?\Z")
_NEG = re.compile(r"\A-\d+(?:\.\d+)?\Z")


class Refusal(Exception):
    """A plain-words reason the numbers cannot be produced. Safe to show: never contains row content."""


class Pending(Exception):
    """The files are still being read in the background."""


@dataclass(frozen=True)
class RowError:
    line: int
    reason: str
    echo: str  # at most 40 inert characters of the bad date or value cell; "" when nothing is safe to show


def _inert(text: str, limit: int = ECHO) -> str:
    """Echoed cell content: a small safe alphabet only, so it cannot be markup or a spreadsheet formula."""
    return re.sub(r"[^A-Za-z0-9 .,:/()%_-]", "?", text.strip()).lstrip("-")[:limit]


def _mb(n: int) -> int:
    return n // (1024 * 1024)


# --------------------------------------------------------------------------- config
@dataclass(frozen=True)
class Config:
    folder: Path
    files: tuple[Path, ...]
    tz: tzinfo | None
    date_col: str
    metric_col: str
    value_col: str
    unit_col: str
    unit_explicit: bool
    delimiter: str | None
    date_format: str | None
    decimal: str
    metric_map: dict[str, str]
    key: str


def _read_small(path: Path, limit: int) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError("not a regular file")
        with os.fdopen(fd, "rb", closefd=False) as f:
            return f.read(limit + 1)
    finally:
        os.close(fd)


def _metric_key(name: str) -> str:
    return re.sub(r"[^a-z]+", "_", name.casefold()).strip("_")


def load_config(folder: Path) -> Config:
    folder = Path(folder)
    path = folder / "health.toml"
    raw = b""
    cfg: dict[str, Any] = {}
    try:
        raw = _read_small(path, MAX_CONFIG_BYTES)
    except FileNotFoundError:
        if not (folder / "export.xml").exists():
            raise Refusal(
                "Not set up yet: there is no export.xml and no health.toml in this plug-in's data folder. "
                "Unzip your Apple Health export and put export.xml there, or create health.toml "
                "(see plugin.toml and the README, Plug-ins)."
            ) from None
    except OSError:
        raise Refusal("health.toml cannot be read (it must be a regular file, not a link).") from None
    if len(raw) > MAX_CONFIG_BYTES:
        raise Refusal("health.toml is larger than 64 KB.")
    if raw:
        try:
            cfg = tomllib.loads(raw.decode("utf-8"))
        except (tomllib.TOMLDecodeError, UnicodeDecodeError):
            raise Refusal("health.toml is not valid TOML.") from None
    unknown = sorted(set(cfg) - CONFIG_KEYS)
    if unknown:
        raise Refusal(f"health.toml has unknown keys: {', '.join(_inert(k, 30) for k in unknown[:5])}.")

    def text(key: str, default: str) -> str:
        v = cfg.get(key, default)
        if not isinstance(v, str) or not v.strip() or len(v) > 100:
            raise Refusal(f"health.toml: {key} must be short text.")
        return v

    def choice(key: str, allowed: tuple[str, ...]) -> str | None:
        v = cfg.get(key)
        if v is None:
            return None
        if v not in allowed:
            raise Refusal(f"health.toml: {key} must be one of {', '.join(repr(a) for a in allowed)}.")
        return str(v)

    names = cfg.get("files", ["export.xml"])
    if not isinstance(names, list) or not 1 <= len(names) <= MAX_FILES:
        raise Refusal(f"health.toml: files must be a list of 1 to {MAX_FILES} file names.")
    files: list[Path] = []
    for n in names:
        if not isinstance(n, str) or not n or len(n) > 200 or "\x00" in n:
            raise Refusal("health.toml: every entry in files must be a short file name.")
        p = Path(n)
        if not p.is_absolute() and ".." in p.parts:
            raise Refusal("health.toml: a relative file name cannot contain '..'.")
        files.append(p if p.is_absolute() else folder / p)
    tz: tzinfo | None = None
    if "timezone" in cfg:
        name = cfg["timezone"]
        try:
            tz = ZoneInfo(name) if isinstance(name, str) and name else None
        except (ZoneInfoNotFoundError, ValueError, OSError):
            tz = None
        if tz is None:
            raise Refusal("health.toml: timezone must be an IANA name such as Europe/Berlin.")
    delim = cfg.get("delimiter")
    if delim is not None and (not isinstance(delim, str) or len(delim) != 1 or delim in '"\r\n'):
        raise Refusal("health.toml: delimiter must be one character.")
    mm = cfg.get("metric_map", {})
    if not isinstance(mm, dict) or len(mm) > 100:
        raise Refusal("health.toml: metric_map must be a small table of name = family.")
    metric_map: dict[str, str] = {}
    for k, v in mm.items():
        if not isinstance(v, str) or v not in FAMILIES or not _metric_key(str(k)):
            raise Refusal(f"health.toml: metric_map values must be one of {', '.join(FAMILIES)}.")
        metric_map[_metric_key(str(k))] = v
    return Config(
        folder=folder,
        files=tuple(files),
        tz=tz,
        date_col=text("date_column", "Date"),
        metric_col=text("metric_column", "Metric"),
        value_col=text("value_column", "Value"),
        unit_col=text("unit_column", "Unit"),
        unit_explicit="unit_column" in cfg,
        delimiter=delim,
        date_format=choice("date_format", ("dmy", "mdy")),
        decimal=choice("decimal", (".", ",")) or ".",
        metric_map=metric_map,
        key=hashlib.sha256(raw).hexdigest(),
    )


# --------------------------------------------------------------------------- file access
def _limited(f: BinaryIO, limit: int, chunk: int = 1 << 20) -> Iterator[bytes]:
    """Chunks of a stream that may not exceed `limit` bytes in total (a file that grows while we read is stopped)."""
    total = 0
    while True:
        b = f.read(chunk)
        if not b:
            return
        total += len(b)
        if total > limit:
            raise Refusal(f"A file is larger than {_mb(MAX_BYTES)} MB.")
        yield b


def _open_regular(path: Path, idx: int) -> BinaryIO:
    label = f"File {idx + 1}"
    ext = path.suffix.lower()
    if ext == ".zip":
        raise Refusal(
            f"{label} is a zip archive: unzip your Apple Health export and use the export.xml inside. Only .xml and .csv files are read."
        )
    if ext not in (".xml", ".csv"):
        raise Refusal(f"{label}: only .xml (Apple Health export) and .csv files are read.")
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        raise Refusal(f"{label} was not found in the data folder.") from None
    except OSError:
        raise Refusal(f"{label} cannot be read.") from None
    if stat.S_ISLNK(st.st_mode):
        raise Refusal(f"{label} is a link; put the file itself in the data folder.")
    if not stat.S_ISREG(st.st_mode):
        raise Refusal(f"{label} is not a regular file.")
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        raise Refusal(f"{label} cannot be read.") from None
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise Refusal(f"{label} is not a regular file.")
        if fst.st_size > MAX_BYTES:
            raise Refusal(
                f"{label} is larger than {_mb(MAX_BYTES)} MB, which is the most this plug-in reads."
            )
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


# --------------------------------------------------------------------------- time and numbers
def parse_stamp(s: str | None, tz: tzinfo | None) -> tuple[float | None, date] | None:
    """(epoch seconds or None for a bare date, the LOCAL day) or None when the text is not a date/time.
    With a configured time zone the day is the day there; without one it is the day in the record's own offset."""
    if s is None:
        return None
    mt = _ISO.match(s.strip())
    if mt is None:
        return None
    y, mo, d = int(mt.group(1)), int(mt.group(2)), int(mt.group(3))
    if not YEAR_MIN <= y <= YEAR_MAX:
        return None
    try:
        day = date(y, mo, d)
        if mt.group(4) is None:
            return None, day
        hh, mi, ss = int(mt.group(4)), int(mt.group(5)), int(mt.group(6) or 0)
        off = mt.group(7)
        if off is None:
            if tz is not None:
                return datetime(y, mo, d, hh, mi, ss, tzinfo=tz).timestamp(), day
            return datetime(y, mo, d, hh, mi, ss, tzinfo=UTC).timestamp(), day
        if off == "Z":
            secs = 0
        else:
            digits = off[1:].replace(":", "")
            secs = (int(digits[:2]) * 3600 + int(digits[2:]) * 60) * (-1 if off[0] == "-" else 1)
        aware = datetime(y, mo, d, hh, mi, ss, tzinfo=timezone(timedelta(seconds=secs)))
        return aware.timestamp(), (aware.astimezone(tz).date() if tz is not None else day)
    except (ValueError, OverflowError):
        return None


def _number(cell: str | None, decimal: str = ".") -> tuple[float | None, str]:
    """(value, "") or (None, reason). Plain decimals only: no exponents, NaN, infinity, separators or spaces."""
    if cell is None:
        return None, "value is missing"
    c = cell.strip()
    if decimal == ",":
        c = c.replace(",", ".") if "." not in c else c
    if _NEG.match(c):
        return None, "value is negative"
    if not _NUM.match(c) or len(c) > 24:
        return None, "value is not a number"
    v = float(c)
    return (v, "") if math.isfinite(v) else (None, "value is not a number")


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


# --------------------------------------------------------------------------- accumulation
@dataclass
class Report:
    days: dict[str, dict[date, float]] = field(default_factory=lambda: {k: {} for k in KEYS})
    rows: int = 0
    errors: list[RowError] = field(default_factory=list)
    error_count: int = 0
    outliers: dict[str, int] = field(default_factory=dict)
    duplicates: int = 0
    skipped: int = 0
    overlap_days: int = 0
    kinds: list[str] = field(default_factory=list)
    first_date: date | None = None
    last_date: date | None = None


class _Acc:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.tz = cfg.tz
        self.rows = 0
        self.errors: list[RowError] = []
        self.error_count = 0
        self.skipped = 0
        self.duplicates = 0
        self.outliers: dict[str, int] = {}
        self.seen: set[int] = set()
        self.sources: dict[tuple[int, str], int] = {}
        self.steps: dict[int, dict[date, float]] = {}
        self.csv_sleep: dict[int, dict[date, float]] = {}
        self.csv_workouts: dict[int, dict[date, list[float]]] = {}
        self.intervals: list[tuple[float, float, date]] = []
        self.workouts: list[tuple[float, float, float, date]] = []
        self.hr: dict[date, list[float]] = {}  # [sum, n]
        self.weight: dict[date, list[float]] = {}
        self.kinds: list[str] = []

    # ---- bookkeeping
    def error(self, line: int, reason: str, echo: str = "") -> None:
        self.error_count += 1
        if len(self.errors) < MAX_ERRORS_KEPT:
            self.errors.append(RowError(line, reason, _inert(echo)))

    def outlier(self, key: str, n: int = 1) -> None:
        self.outliers[key] = self.outliers.get(key, 0) + n

    def source_id(self, fi: int, name: str) -> int:
        key = (fi, name)
        sid = self.sources.get(key)
        if sid is None:
            sid = len(self.sources) if len(self.sources) < MAX_SOURCES - 1 else MAX_SOURCES - 1
            if len(self.sources) < MAX_SOURCES:
                self.sources[key] = sid
        return sid

    def dup(self, *key: object) -> bool:
        h = hash(key)
        if h in self.seen:
            self.duplicates += 1
            return True
        if len(self.seen) < MAX_DEDUPE:
            self.seen.add(h)
        return False

    # ---- Apple Health
    def xml_record(self, a: dict[str, str], line: int, fi: int) -> None:
        fam = A_TYPES.get(a.get("type", ""))
        if fam is None:
            return
        if fam == "sleep" and a.get("value") not in A_ASLEEP:
            return  # in bed, awake and unknown stages are not sleep
        sd, ed = a.get("startDate"), a.get("endDate")
        start, end = parse_stamp(sd, self.tz), parse_stamp(ed, self.tz)
        if start is None or end is None or start[0] is None or end[0] is None:
            self.error(line, "start or end date is missing or not recognised", sd or ed or "")
            return
        if fam == "sleep":
            if end[0] < start[0]:
                self.error(line, "end is before start")
                return
            if end[0] > start[0]:
                self.intervals.append((start[0], end[0], end[1]))
            self.rows += 1
            return
        raw = a.get("value")
        val, why = _number(raw)
        if val is None:
            self.error(line, why, raw or "")
            return
        unit = (a.get("unit") or "").strip().casefold()
        src = self.source_id(fi, a.get("sourceName", ""))
        if fam == "steps":
            if unit not in ("", "count", "steps"):
                self.error(line, "unit is not valid for this metric", unit)
                return
            if not self.dup(fam, src, sd, ed, raw):
                self.steps.setdefault(src, {})[start[1]] = self.steps.get(src, {}).get(start[1], 0.0) + val
        elif fam == "resting_hr":
            if unit not in ("", "count/min", "bpm"):
                self.error(line, "unit is not valid for this metric", unit)
                return
            self.add_point(self.hr, "resting_hr", start[1], val, (fam, sd, raw))
        else:
            mult = MASS_KG.get(unit)
            if mult is None:
                self.error(line, "unit is not valid for this metric", unit)
                return
            self.add_point(self.weight, "weight", start[1], val * mult, (fam, sd, raw, unit))
        self.rows += 1

    def xml_workout(self, a: dict[str, str], line: int, fi: int) -> None:
        sd, ed = a.get("startDate"), a.get("endDate")
        start, end = parse_stamp(sd, self.tz), parse_stamp(ed, self.tz)
        if start is None or end is None or start[0] is None or end[0] is None:
            self.error(line, "start or end date is missing or not recognised", sd or ed or "")
            return
        if end[0] <= start[0]:
            self.error(line, "end is not after start")
            return
        raw = a.get("duration")
        if raw is None:
            minutes = (end[0] - start[0]) / 60
        else:
            v, why = _number(raw)
            if v is None:
                self.error(line, why, raw)
                return
            if v <= 0:
                self.error(line, "duration is not positive", raw)
                return
            unit = (a.get("durationUnit") or "min").strip().casefold()
            mult = TIME_MIN.get(unit)
            if mult is None:
                self.error(line, "duration unit is not recognised", unit)
                return
            minutes = v * mult
        self.workouts.append((start[0], end[0], minutes, start[1]))
        self.rows += 1

    def add_point(
        self, store: dict[date, list[float]], key: str, day: date, v: float, ident: tuple[Any, ...]
    ) -> None:
        if self.dup(*ident):
            return
        lo, hi = (
            (LIMITS["hr_min"], LIMITS["hr_max"])
            if key == "resting_hr"
            else (LIMITS["weight_min_kg"], LIMITS["weight_max_kg"])
        )
        if not lo <= v <= hi:
            self.outlier(key)
            return
        cell = store.setdefault(day, [0.0, 0.0])
        cell[0] += v
        cell[1] += 1

    # ---- CSV
    def csv_row(self, fam: str, day: date, v: float, line: int, fi: int, ident: tuple[Any, ...]) -> None:
        if fam in ("resting_hr", "weight"):
            self.add_point(self.hr if fam == "resting_hr" else self.weight, fam, day, v, ident)
        elif self.dup(fi, *ident):
            return
        elif fam == "steps":
            d = self.steps.setdefault(self.source_id(fi, ""), {})
            d[day] = d.get(day, 0.0) + v
        elif fam == "sleep":
            d = self.csv_sleep.setdefault(fi, {})
            d[day] = d.get(day, 0.0) + v
        else:  # workout: one row is one session, value = minutes
            cell = self.csv_workouts.setdefault(fi, {}).setdefault(day, [0.0, 0.0])
            cell[0] += 1
            cell[1] += v

    # ---- final numbers
    def finish(self) -> Report:
        days: dict[str, dict[date, float]] = {k: {} for k in KEYS}
        overlap: set[date] = set()

        def best(pools: list[dict[date, float]], key: str, limit: float) -> None:
            for pool in pools:
                for d in list(pool):
                    if pool[d] > limit:
                        del pool[d]
                        self.outlier(key)
            for d in sorted({d for p in pools for d in p}):
                vals = [p[d] for p in pools if d in p]
                days[key][d] = max(vals)
                if len(vals) > 1:
                    overlap.add(d)

        best([self._sleep_union(), *self.csv_sleep.values()], "sleep", LIMITS["sleep_max_h"])
        best(list(self.steps.values()), "steps", LIMITS["steps_max"])
        # workouts: Apple clusters (overlapping sessions from several sources are one workout) and CSV files
        pools: list[dict[date, list[float]]] = [self._workout_clusters(), *self.csv_workouts.values()]
        for d in sorted({d for p in pools for d in p}):
            cands = [p[d] for p in pools if d in p]
            cnt, mins = max(cands, key=lambda c: (c[1], c[0]))
            days["workout_count"][d], days["workout_minutes"][d] = cnt, mins
            if len(cands) > 1:
                overlap.add(d)
        for key, store in (("resting_hr", self.hr), ("weight", self.weight)):
            for d, (s, n) in store.items():
                days[key][d] = s / n
        every = [d for series in days.values() for d in series]
        return Report(
            days=days,
            rows=self.rows,
            errors=self.errors,
            error_count=self.error_count,
            outliers={k: v for k, v in sorted(self.outliers.items()) if v},
            duplicates=self.duplicates,
            skipped=self.skipped,
            overlap_days=len(overlap),
            kinds=self.kinds,
            first_date=min(every) if every else None,
            last_date=max(every) if every else None,
        )

    def _sleep_union(self) -> dict[date, float]:
        """Asleep time per WAKE date: overlapping segments merge (so two sources or stages never add up twice); segments
        less than three hours apart are one sleep; the sleep is counted on the local date it ends. Elapsed time comes from
        absolute instants, so a night with a clock change is its true length."""
        out: dict[date, float] = {}
        cur_end = -math.inf
        covered = -math.inf
        asleep = 0.0
        end_day: date | None = None
        for s, e, ed in sorted(self.intervals, key=lambda t: t[0]):
            if end_day is not None and s - covered > SESSION_GAP_S:
                out[end_day] = out.get(end_day, 0.0) + asleep / 3600
                asleep, covered, end_day = 0.0, -math.inf, None
            asleep += max(0.0, e - max(s, covered))
            if e >= covered:
                covered, end_day = e, ed
            cur_end = max(cur_end, e)
        if end_day is not None:
            out[end_day] = out.get(end_day, 0.0) + asleep / 3600
        return out

    def _workout_clusters(self) -> dict[date, list[float]]:
        out: dict[date, list[float]] = {}
        cur: list[Any] | None = None  # [end, minutes, day]

        def flush() -> None:
            if cur is None:
                return
            if cur[1] > LIMITS["workout_max_min"]:
                self.outlier("workouts")
                return
            cell = out.setdefault(cur[2], [0.0, 0.0])
            cell[0] += 1
            cell[1] += cur[1]

        for s, e, mins, day in sorted(self.workouts, key=lambda t: t[0]):
            if cur is not None and s < cur[0]:
                cur[0], cur[1] = max(cur[0], e), max(cur[1], mins)
            else:
                flush()
                cur = [e, mins, day]
        flush()
        return out


# --------------------------------------------------------------------------- Apple Health XML (hand-hardened expat)
def _parse_xml(stream: BinaryIO, acc: _Acc, fi: int) -> None:
    state = {"depth": 0}
    p = expat.ParserCreate()

    def no_entity(*_a: Any) -> None:
        raise Refusal(
            "The XML declares an entity. Real Apple Health exports never do, so the file is refused "
            "(entity expansion is how XML bombs and file-reading tricks work)."
        )

    def no_external(*_a: Any) -> int:
        no_entity()
        return 0

    def doctype(_name: str, sysid: str | None, pubid: str | None, _internal: int) -> None:
        if sysid is not None or pubid is not None:
            raise Refusal("The XML points to an external DTD, so the file is refused. Nothing is fetched.")

    def start(name: str, attrs: dict[str, str]) -> None:
        state["depth"] += 1
        depth = state["depth"]
        if depth > MAX_DEPTH:
            raise Refusal(f"The XML is nested more than {MAX_DEPTH} levels deep, so it is refused.")
        if depth == 1:
            if name != "HealthData":
                raise Refusal("This is not an Apple Health export (the root element HealthData is missing).")
        elif depth == 2:
            if name == "Record":
                acc.xml_record(attrs, p.CurrentLineNumber, fi)
            elif name == "Workout":
                acc.xml_workout(attrs, p.CurrentLineNumber, fi)

    def end(_name: str) -> None:
        state["depth"] -= 1

    p.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_NEVER)
    p.UseForeignDTD(False)
    p.EntityDeclHandler = no_entity
    p.ExternalEntityRefHandler = no_external
    p.StartDoctypeDeclHandler = doctype
    p.StartElementHandler = start
    p.EndElementHandler = end
    first = True
    try:
        for chunk in _limited(stream, MAX_BYTES):
            if first:
                first = False
                head = chunk[3:] if chunk.startswith(b"\xef\xbb\xbf") else chunk
                if not head.lstrip()[:1] == b"<":
                    raise Refusal(
                        "The .xml file does not look like XML (it must be UTF-8 text starting with <)."
                    )
            p.Parse(chunk, False)
        p.Parse(b"", True)
    except expat.ExpatError:
        raise Refusal(f"The file is not valid XML (problem near line {p.ErrorLineNumber}).") from None
    if first:
        raise Refusal("The XML file is empty.")
    acc.kinds.append("xml")


# --------------------------------------------------------------------------- CSV
def _text_lines(stream: BinaryIO) -> Iterator[str]:
    dec = codecs.getincrementaldecoder("utf-8-sig")()
    rest = ""
    first = True
    try:
        for chunk in _limited(stream, MAX_BYTES):
            if first:
                first = False
                if b"\x00" in chunk[:8192]:
                    raise Refusal("The .csv file is binary, not text, so it is refused.")
            rest += dec.decode(chunk)
            *lines, rest = rest.split("\n")
            for ln in lines:
                yield ln + "\n"
        rest += dec.decode(b"", final=True)
    except UnicodeDecodeError:
        raise Refusal("The .csv file is not UTF-8 text. Save it as UTF-8 and try again.") from None
    if rest:
        yield rest


def _csv_day(cell: str, cfg: Config) -> date | None:
    c = cell.strip()
    parsed = parse_stamp(c, cfg.tz)
    if parsed is not None:
        return parsed[1]
    for rx in (_YMD_SLASH, _COMPACT):
        mt = rx.match(c)
        if mt:
            try:
                return date(int(mt.group(1)), int(mt.group(2)), int(mt.group(3)))
            except ValueError:
                return None
    mt = _DMY.match(c)
    if mt:
        if cfg.date_format is None:
            raise Refusal(
                "Dates like 03/04/2026 can be day-first or month-first, and this plug-in does not guess. "
                'Set date_format = "dmy" or date_format = "mdy" in health.toml.'
            )
        a, b, y = int(mt.group(1)), int(mt.group(3)), int(mt.group(4))
        try:
            return date(y, b, a) if cfg.date_format == "dmy" else date(y, a, b)
        except ValueError:
            return None
    return None


def _parse_csv(stream: BinaryIO, acc: _Acc, cfg: Config, fi: int) -> None:
    lines = _text_lines(stream)
    try:
        head = next(lines)
    except StopIteration:
        raise Refusal("The .csv file is empty.") from None
    delim = cfg.delimiter or max(",;\t|", key=lambda d: (head.count(d), d == ","))
    reader = csv.reader(_chain(head, lines), delimiter=delim)
    try:
        header = next(reader)
    except (StopIteration, csv.Error):
        raise Refusal("The .csv file has no header row.") from None
    cols = {_norm(h): i for i, h in enumerate(header)}

    def need(name: str) -> int:
        i = cols.get(_norm(name))
        if i is None:
            raise Refusal(
                f"The CSV has no column named '{_inert(name, 30)}'. Name your columns in health.toml "
                "(date_column, metric_column, value_column, unit_column)."
            )
        return i

    ci_date, ci_metric, ci_value = need(cfg.date_col), need(cfg.metric_col), need(cfg.value_col)
    ci_unit = need(cfg.unit_col) if cfg.unit_explicit else cols.get(_norm(cfg.unit_col))
    good = bad = skipped = 0
    first_bad: tuple[int, str] | None = None
    width = max(ci_date, ci_metric, ci_value, ci_unit if ci_unit is not None else 0) + 1
    try:
        for row in reader:
            line = reader.line_num
            if not row or not any(c.strip() for c in row):
                continue
            if len(row) < width - (1 if ci_unit is not None and ci_unit == width - 1 else 0) or len(
                row
            ) <= max(ci_date, ci_metric, ci_value):
                bad += 1
                acc.error(line, "row has too few columns")
                first_bad = first_bad or (line, "row has too few columns")
                continue
            mk = _metric_key(row[ci_metric])
            fam = cfg.metric_map.get(mk) or next((f for f, names in ALIASES.items() if mk in names), None)
            if fam is None:
                skipped += 1
                acc.skipped += 1
                continue
            problem = ""
            echo = ""
            day = _csv_day(row[ci_date], cfg)
            if day is None:
                problem, echo = "date is not recognised", row[ci_date]
            val: float | None = None
            if not problem:
                val, why = _number(row[ci_value], cfg.decimal)
                if val is None:
                    problem, echo = why, row[ci_value]
            unit = ""
            mult = 1.0
            if not problem:
                unit = (row[ci_unit] if ci_unit is not None and ci_unit < len(row) else "").strip().casefold()
                m = UNITS[fam].get(unit or DEFAULT_UNIT[fam])
                if m is None:
                    problem, echo = "unit is not valid for this metric", unit
                else:
                    mult = m
            if problem or day is None or val is None:
                bad += 1
                acc.error(line, problem, echo)
                first_bad = first_bad or (line, problem)
                continue
            good += 1
            acc.rows += 1
            acc.csv_row(fam, day, val * mult, line, fi, (fam, day.toordinal(), row[ci_value].strip(), unit))
    except csv.Error:
        raise Refusal(f"The CSV could not be read (problem near line {reader.line_num}).") from None
    if good + bad == 0:
        if skipped:
            raise Refusal(
                f"No rows with metrics this plug-in reads ({skipped} rows used other metric names). "
                "Use metric_map in health.toml to map your metric names."
            )
        raise Refusal("The CSV has no data rows.")
    if bad > MAX_BAD_FRACTION * (good + bad) and first_bad is not None:
        raise Refusal(
            f"More than 25 % of the rows could not be read (first problem: line {first_bad[0]}, {first_bad[1]}). "
            "Check the column names, units and date format in health.toml."
        )
    acc.kinds.append("csv")


def _norm(name: str) -> str:
    return name.replace("\ufeff", "").strip().casefold()


def _chain(first: str, rest: Iterator[str]) -> Iterator[str]:
    yield first
    yield from rest


def analyze(cfg: Config) -> Report:
    acc = _Acc(cfg)
    for fi, path in enumerate(cfg.files):
        stream = _open_regular(path, fi)
        try:
            if path.suffix.lower() == ".xml":
                _parse_xml(stream, acc, fi)
            else:
                _parse_csv(stream, acc, cfg, fi)
        finally:
            stream.close()
    return acc.finish()


# --------------------------------------------------------------------------- statistics
def _window(series: dict[date, float], today: date, n: int) -> list[tuple[date, float]]:
    lo = today - timedelta(days=n - 1)
    return sorted((d, v) for d, v in series.items() if lo <= d <= today)


def _trend(points: list[tuple[date, float]], today: date, n: int) -> str:
    mid = today - timedelta(days=n - 1) + timedelta(days=n // 2)
    early = [v for d, v in points if d < mid]
    late = [v for d, v in points if d >= mid]
    if len(early) < 3 or len(late) < 3:
        return "not enough days to compare the earlier and recent parts"

    def var(xs: list[float]) -> float:
        m = _mean(xs)
        return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)

    diff = _mean(late) - _mean(early)
    se = math.sqrt(var(early) / len(early) + var(late) / len(late))
    level = abs(_mean(early + late))
    note = f"(rough, {len(early)} and {len(late)} days compared)"
    if abs(diff) <= max(2 * se, 0.02 * level, 1e-9):
        return f"no clear change between the earlier and recent days {note}"
    return f"{'higher' if diff > 0 else 'lower'} in the recent days than in the earlier days {note}"


def _stats(vals: list[float]) -> tuple[float, float, float]:
    return _mean(vals), min(vals), max(vals)


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def _fmt(key: str, v: float) -> str:
    if key == "steps":
        return f"{v:.0f}"
    return f"{v:.1f}"


TITLE = {
    "sleep": "Sleep, hours per night",
    "steps": "Steps per day",
    "resting_hr": "Resting heart rate, beats per minute",
    "weight": "Weight, kg",
}


def _cap(lines: list[str]) -> str:
    out: list[str] = []
    size = 0
    for ln in lines:
        size += len(ln.encode()) + 1
        if size > CAP_OUT:
            out.append("(output cut at the size limit)")
            break
        out.append(ln)
    return "\n".join(out)


def _latest_line(series: dict[date, float], today: date) -> str | None:
    last = max(series)
    age = (today - last).days
    if age > 2:
        return f"  Latest data: {last.isoformat()} ({_plural(age, 'day')} ago)."
    return None


def _extras(rep: Report) -> list[str]:
    out: list[str] = []
    n = sum(rep.outliers.values())
    if n:
        out.append(f"{_plural(n, 'value')} excluded as implausible and not counted in any number above.")
    if rep.error_count:
        out.append(f"{_plural(rep.error_count, 'row')} could not be parsed (see status).")
    return out


def render_summary(rep: Report, today: date, window: str = "all") -> str:
    wins = (7, 14, 30) if window == "all" else (int(window),)
    d = rep.days
    if not any(d[k] for k in KEYS):
        return "No usable health data was found in the files." + (
            " " + " ".join(_extras(rep)) if _extras(rep) else ""
        )
    lines = [
        "Health summary from your exported files (numbers only).",
        f"Data covers {rep.first_date} to {rep.last_date}; today is {today.isoformat()}.",
    ]
    for key in ("sleep", "steps", "resting_hr", "weight"):
        series = d[key]
        if not series:
            continue
        lines.append(TITLE[key])
        for n in wins:
            pts = _window(series, today, n)
            if not pts:
                lines.append(f"  {n} days: 0 of {n} days with data.")
                continue
            avg, lo, hi = _stats([v for _d, v in pts])
            f = _fmt
            lines.append(
                f"  {n} days: avg {f(key, avg)}, min {f(key, lo)}, max {f(key, hi)}; "
                f"{len(pts)} of {n} days with data; {_trend(pts, today, n)}."
            )
        late = _latest_line(series, today)
        if late:
            lines.append(late)
    if d["workout_count"]:
        lines.append("Workouts")
        for n in wins:
            cnt = _window(d["workout_count"], today, n)
            mins = {dd: v for dd, v in _window(d["workout_minutes"], today, n)}
            total = int(sum(v for _d, v in cnt))
            lines.append(
                f"  {n} days: {_plural(total, 'workout')} on {_plural(len(cnt), 'day')}, "
                f"{sum(mins.values()):.0f} min in total."
            )
        late = _latest_line(d["workout_count"], today)
        if late:
            lines.append(late)
    lines.append(
        "Notes: the numbers describe recorded data only. A direction of change is a rough comparison of the "
        "earlier and recent days of a window and can change with a few more days of data."
    )
    lines += _extras(rep)
    return _cap(lines)


def render_status(rep: Report | None, error: str | None = None) -> str:
    if rep is None:
        return error or "No files have been read."
    lines: list[str] = []
    kinds = ", ".join(f"{rep.kinds.count(k)} {k.upper()}" for k in ("xml", "csv") if k in rep.kinds)
    lines.append(f"Files read: {kinds or 'none'}. Rows read: {rep.rows}.")
    if error:
        lines.append(error)
    if rep.first_date is not None:
        lines.append(f"Data covers {rep.first_date} to {rep.last_date}.")
        have = [f"{LABEL[k]} {len(rep.days[c])}" for k, c in (
            ("sleep", "sleep"), ("resting_hr", "resting_hr"), ("steps", "steps"), ("workouts", "workout_count"),
            ("weight", "weight")) if rep.days[c]]  # fmt: skip
        lines.append("Days with data: " + ", ".join(have) + ".")
    if rep.error_count:
        lines.append(f"{_plural(rep.error_count, 'row')} could not be parsed:")
        for e in rep.errors[:5]:
            lines.append(f"line {e.line}: {e.reason}" + (f" ('{e.echo}')" if e.echo else ""))
        if rep.error_count > 5:
            lines.append(f"... and {rep.error_count - 5} more.")
    else:
        lines.append("0 rows could not be parsed.")
    n = sum(rep.outliers.values())
    if n:
        parts = ", ".join(f"{LABEL.get(k, k)} {v}" for k, v in rep.outliers.items())
        lines.append(f"{_plural(n, 'value')} excluded as implausible ({parts}).")
    if rep.duplicates:
        lines.append(f"{_plural(rep.duplicates, 'duplicate record')} ignored.")
    if rep.overlap_days:
        lines.append(
            f"Several sources overlapped on {_plural(rep.overlap_days, 'day')}: the highest source per day is used."
        )
    if rep.skipped:
        lines.append(f"{_plural(rep.skipped, 'row')} used metrics this plug-in does not read.")
    return _cap(lines)


# --------------------------------------------------------------------------- proposals
PROPOSE_METRICS = ("all", "sleep", "steps", "resting_hr", "workouts", "weight")


def render_proposals(rep: Report, today: date, days: int, metric: str) -> str:
    lo = today - timedelta(days=days - 1)
    d = rep.days
    entries: list[tuple[date, int, str]] = []
    for day in sorted({x for s in d.values() for x in s}, reverse=True):
        if not lo <= day <= today:
            continue
        if metric in ("all", "sleep") and day in d["sleep"]:
            entries.append((day, 0, f"Sleep {d['sleep'][day]:.1f} h on {day}"))
        if metric in ("all", "steps") and day in d["steps"]:
            entries.append((day, 1, f"Steps {d['steps'][day]:.0f} on {day}"))
        if metric in ("all", "resting_hr") and day in d["resting_hr"]:
            entries.append((day, 2, f"Resting heart rate {d['resting_hr'][day]:.0f} bpm on {day}"))
        if metric in ("all", "workouts") and day in d["workout_count"]:
            cnt, mins = int(d["workout_count"][day]), d["workout_minutes"].get(day, 0.0)
            entries.append((day, 3, f"Workouts {cnt}, {mins:.0f} min on {day}"))
        if metric in ("all", "weight") and day in d["weight"]:
            entries.append((day, 4, f"Weight {d['weight'][day]:.1f} kg on {day}"))
    head = "PROPOSED entries (nothing has been written): review them on screen, newest first."
    foot = [
        "These are proposals only. To keep one, add it yourself in Vitalis; the Vitalis health log approval "
        "needs your physical confirmation. This tool did not write anywhere."
    ]
    if not entries:
        return "\n".join([head, f"Nothing to propose: no recorded days in the last {days} days.", *foot])
    room = CAP_OUT - len("\n".join([head, *foot]).encode()) - 120
    shown: list[str] = []
    used = 0
    for _day, _o, text in entries:
        used += len(text.encode()) + 1
        if used > room:
            break
        shown.append(text)
    lines = [head, *shown]
    if len(shown) < len(entries):
        lines.append(
            f"{len(entries) - len(shown)} more entries are not shown: ask for a shorter range or one metric."
        )
    return "\n".join([*lines, *foot])


# --------------------------------------------------------------------------- context-pack items
def source_items(rep: Report, today: date) -> list[dict[str, str]]:
    d = rep.days

    def part(key: str, unit: str) -> tuple[str, date] | None:
        s7, s30 = _window(d[key], today, 7), _window(d[key], today, 30)
        if not s30:
            return None
        a30, _lo, _hi = _stats([v for _d, v in s30])
        if s7:
            a7, lo7, hi7 = _stats([v for _d, v in s7])
            seven = (
                f"last 7 days avg {_fmt(key, a7)}, min {_fmt(key, lo7)}, max {_fmt(key, hi7)} over "
                f"{_plural(len(s7), 'day')}"
            )
        else:
            seven = "no days with data in the last 7 days"
        tr = _trend(s30, today, 30)
        word = (
            "higher" if tr.startswith("higher") else "lower" if tr.startswith("lower") else "no clear change"
        )
        if tr.startswith("not enough"):
            word = "not enough days to compare"
        text = (
            f"{unit}: {seven}; last 30 days avg {_fmt(key, a30)} over {_plural(len(s30), 'day')}; "
            f"recent direction {word} (rough)"
        )
        return text, max(v[0] for v in s30)

    items: list[dict[str, str]] = []
    for fid, key, unit in (
        ("sleep", "sleep", "Sleep, hours per night"),
        ("heart", "resting_hr", "Resting heart rate, beats per minute"),
    ):
        got = part(key, unit)
        if got:
            items.append({"id": fid, "text": f"{got[0]} (data to {max(d[key])})."[:500]})
    bits: list[str] = []
    last: date | None = None
    st = part("steps", "Steps per day")
    if st:
        bits.append(st[0])
        last = max(d["steps"])
    w7, w30 = _window(d["workout_count"], today, 7), _window(d["workout_count"], today, 30)
    if w30:
        m7 = sum(v for _d, v in _window(d["workout_minutes"], today, 7))
        m30 = sum(v for _d, v in _window(d["workout_minutes"], today, 30))
        bits.append(
            f"workouts last 7 days {int(sum(v for _d, v in w7))} ({m7:.0f} min), "
            f"last 30 days {int(sum(v for _d, v in w30))} ({m30:.0f} min)"
        )
        last = max(last or date.min, max(d["workout_count"]))
    if bits and last is not None:
        items.append({"id": "activity", "text": f"{'; '.join(bits)} (data to {last})."[:500]})
    wt = part("weight", "Weight, kg")
    if wt:
        items.append({"id": "weight", "text": f"{wt[0]} (data to {max(d['weight'])})."[:500]})
    return items


# --------------------------------------------------------------------------- service (cache, background parse, protocol)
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
            self.error = Refusal(f"The files could not be analysed (internal error: {type(e).__name__}).")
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
        stats: list[Any] = []
        for p in cfg.files:
            try:
                st = os.stat(p)
                stats.append((str(p), st.st_size, st.st_mtime_ns, st.st_ino))
            except OSError:
                stats.append((str(p), None))
        key = (cfg.key, tuple(stats))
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

    @staticmethod
    def _today(cfg: Config, today: date | None) -> date:
        if today is not None:
            return today
        return datetime.now(cfg.tz).date() if cfg.tz is not None else date.today()

    def call(self, tool: str, args: dict[str, Any], today: date | None = None) -> str:
        window, days, metric = "all", 7, "all"
        if tool == "summary":
            if set(args) - {"window"}:
                return "Invalid arguments: only window is accepted."
            window = args.get("window", "all")
            if window not in ("7", "14", "30", "all"):
                return "Invalid arguments: window must be 7, 14, 30 or all."
        elif tool == "propose_logs":
            if set(args) - {"days", "metric"}:
                return "Invalid arguments: only days and metric are accepted."
            days, metric = args.get("days", 7), args.get("metric", "all")
            if isinstance(days, bool) or not isinstance(days, int) or not 1 <= days <= 30:
                return "Invalid arguments: days must be a whole number from 1 to 30."
            if metric not in PROPOSE_METRICS:
                return f"Invalid arguments: metric must be one of {', '.join(PROPOSE_METRICS)}."
        elif args:
            return "Invalid arguments: this tool takes none."
        try:
            cfg, rep = self._get()
        except Refusal as e:
            return str(e)
        except Pending:
            return "Still reading the health files (they are large). Ask again in a few seconds."
        now = self._today(cfg, today)
        if tool == "status":
            return render_status(rep)
        if tool == "summary":
            return render_summary(rep, now, window)
        return render_proposals(rep, now, days, metric)

    def summary(self, source: str, query: str) -> list[dict[str, str]]:
        if source != SOURCE:
            return []
        try:
            cfg, rep = self._get()
        except (Refusal, Pending):
            return []
        return source_items(rep, self._today(cfg, None))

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
                return ok({"protocol": "1.1", "id": "health", "tools": tools})
            if method == "call":
                tool, args = params.get("tool"), params.get("args") or {}
                if tool not in TOOLS or not isinstance(args, dict):
                    return err("unknown tool")
                text = self.call(str(tool), args)
                return ok({"owner_text": text} if tool in OWNER_ONLY else {"text": text})
            if method == "summary":
                return ok({"items": self.summary(str(params.get("source")), str(params.get("query", "")))})
        except Exception as e:  # noqa: BLE001 - never crash the protocol loop
            return err(f"internal error: {type(e).__name__}")
        return err("unknown method")


def _propose_cli(argv: list[str]) -> int:
    """`python -I main.py --propose [--days N] [--metric M] [--today YYYY-MM-DD]`: print the proposals for the user to
    read in a terminal. Same text as the tool; writes nothing."""
    opts: dict[str, str] = {}
    it = iter(argv)
    for a in it:
        if a in ("--days", "--metric", "--today"):
            opts[a] = next(it, "")
    args: dict[str, Any] = {}
    if "--days" in opts:
        try:
            args["days"] = int(opts["--days"])
        except ValueError:
            sys.stdout.write("Invalid arguments: days must be a whole number from 1 to 30.\n")
            return 2
    if "--metric" in opts:
        args["metric"] = opts["--metric"]
    today: date | None = None
    if "--today" in opts:
        parsed = parse_stamp(opts["--today"], None)
        if parsed is None:
            sys.stdout.write("Invalid arguments: --today must look like 2026-12-22.\n")
            return 2
        today = parsed[1]
    sys.stdout.write(Service(wait_s=3600.0).call("propose_logs", args, today) + "\n")
    return 0


def main() -> None:
    if "--propose" in sys.argv[1:]:
        raise SystemExit(_propose_cli(sys.argv[1:]))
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
