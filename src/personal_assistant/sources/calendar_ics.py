"""Read-only calendar from ICS file(s) or a folder of .ics files the user exported. No CalDAV, no network, no writes.

Events in the next 14 days (plus any in progress) become context items: title, start (user's time zone) and duration.
Attendees, organiser, description and location are never read into an item (sensitive). Category `general`; the user
can mark a calendar `startup`. A small strict parser (the `icalendar` package is not installed): anything malformed or
over the limits fails that FILE closed with one line in `status["errors"]`; other files still work.

Recurrence: DAILY/WEEKLY/MONTHLY/YEARLY with INTERVAL, COUNT, UNTIL, BYDAY, BYMONTHDAY, BYMONTH, plus EXDATE and
RECURRENCE-ID overrides. Expansion happens in the event's own wall-clock time zone, so 09:00 stays 09:00 across a DST
change. Sub-daily rules and rule parts not listed are not expanded (only the first instance is used). Bounded: 14 days,
5,000 steps and 60 instances per event, 200,000 steps per file, 200 items in all, and 1.5 s of expansion per `events`
call (a hostile file then gives a partial result and a status note). BYDAY/BYMONTHDAY/BYMONTH/BYSETPOS list at most
7/31/12/366 distinct values (duplicates collapse).
"""

from __future__ import annotations

import asyncio
import calendar as _cal
import hashlib
import os
import re
import stat
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta, tzinfo
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

__all__ = ["MAX_FILE_BYTES", "CalendarSource", "Event", "ICSError", "parse_ics"]

MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_FILES = 50
MAX_LINES = 100_000
MAX_LINE_CHARS = 20_000
MAX_EVENTS = 5_000
MAX_STEPS = 5_000
MAX_PER_EVENT = 60
MAX_FILE_STEPS = 200_000  # candidate instants examined per file, all events together
TIME_BUDGET_S = 1.5  # expansion time per events() call; past it the result is partial and status says so
_BY_CAPS = {"BYDAY": 7, "BYMONTHDAY": 31, "BYMONTH": 12, "BYSETPOS": 366}
MAX_ITEMS = 200
WINDOW_DAYS = 14
TITLE_CHARS = 200
CATS = ("general", "startup")
ENV_PATHS = "PA_CALENDAR_ICS"
ENV_STARTUP = "PA_CALENDAR_STARTUP"
REDACTED = ("attendees", "organizer", "description", "location")

_DAYS = {"MO": 0, "TU": 1, "WE": 2, "TH": 3, "FR": 4, "SA": 5, "SU": 6}
_FREQS = {"SECONDLY", "MINUTELY", "HOURLY", "DAILY", "WEEKLY", "MONTHLY", "YEARLY"}
_SUPPORTED_PARTS = {"FREQ", "INTERVAL", "COUNT", "UNTIL", "BYDAY", "BYMONTHDAY", "BYMONTH", "WKST"}
_DATE = re.compile(r"^\d{8}$")
_DT = re.compile(r"^(\d{8})T(\d{6})(Z?)$")
_DUR = re.compile(r"^([+-])?P(?:(\d+)W)?(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?)?$")
_BYDAY = re.compile(r"^([+-]?\d{1,2})?(MO|TU|WE|TH|FR|SA|SU)$")
_ESCAPE = re.compile(r"\\([\\nN,;])")
_CTRL = re.compile(r"[\x00-\x1f\x7f\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff]")


class ICSError(ValueError):
    """One plain line: why a calendar file was refused."""


class _OverBudget(Exception):
    """The time budget or the per-file step cap ran out: what was expanded so far is kept."""


@dataclass
class _Prop:
    value: str
    params: dict[str, str]


@dataclass
class _VEvent:
    props: dict[str, list[_Prop]] = field(default_factory=dict)

    def one(self, name: str) -> _Prop | None:
        v = self.props.get(name)
        return v[0] if v else None


@dataclass(frozen=True)
class Event:
    uid: str
    title: str
    start: datetime  # timezone-aware
    duration: timedelta
    all_day: bool
    category: str
    calendar: str  # file name only
    text: str


# --------------------------------------------------------------------------- parsing
def _split_prop(line: str) -> tuple[str, dict[str, str], str]:
    in_q = False
    for i, ch in enumerate(line):
        if ch == '"':
            in_q = not in_q
        elif ch == ":" and not in_q:
            head, value = line[:i], line[i + 1 :]
            break
    else:
        raise ICSError("a line has no ':'")
    parts: list[str] = []
    buf, in_q = "", False
    for ch in head:
        if ch == '"':
            in_q = not in_q
        if ch == ";" and not in_q:
            parts.append(buf)
            buf = ""
        else:
            buf += ch
    parts.append(buf)
    name = parts[0].upper()
    if not re.fullmatch(r"[A-Z0-9-]{1,60}", name):
        raise ICSError("a property name is not valid")
    params: dict[str, str] = {}
    for p in parts[1:]:
        k, sep, v = p.partition("=")
        if not sep:
            raise ICSError("a parameter has no '='")
        params[k.upper()] = v.strip('"')
    return name, params, value


def _unfold(text: str) -> Iterator[str]:
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if len(lines) > MAX_LINES:
        raise ICSError(f"more than {MAX_LINES} lines")
    cur: str | None = None
    for raw in lines:
        if raw[:1] in (" ", "\t") and cur is not None:
            cur += raw[1:]
        else:
            if cur:
                yield cur
            cur = raw
        if cur is not None and len(cur) > MAX_LINE_CHARS:
            raise ICSError("a line is too long")
    if cur:
        yield cur


def parse_ics(text: str) -> list[_VEvent]:
    """Strict structural parse. Raises ICSError for anything that is not a well-formed VCALENDAR."""
    stack: list[str] = []
    events: list[_VEvent] = []
    cur: _VEvent | None = None
    seen_cal = False
    for line in _unfold(text):
        name, params, value = _split_prop(line)
        if name == "BEGIN":
            comp = value.strip().upper()
            if not stack and comp != "VCALENDAR":
                raise ICSError("the file does not start with BEGIN:VCALENDAR")
            if not stack and seen_cal:
                raise ICSError("more than one VCALENDAR")
            seen_cal = True
            stack.append(comp)
            if len(stack) > 6:
                raise ICSError("components nested too deeply")
            if comp == "VEVENT" and stack[:-1] == ["VCALENDAR"]:
                cur = _VEvent()
                if len(events) >= MAX_EVENTS:
                    raise ICSError(f"more than {MAX_EVENTS} events")
            continue
        if name == "END":
            comp = value.strip().upper()
            if not stack or stack[-1] != comp:
                raise ICSError(f"END:{comp[:20]} does not match the open component")
            stack.pop()
            if comp == "VEVENT" and cur is not None and stack == ["VCALENDAR"]:
                events.append(cur)
                cur = None
            continue
        if not stack:
            raise ICSError("content outside VCALENDAR")
        if cur is not None and stack[-1] == "VEVENT":
            cur.props.setdefault(name, []).append(_Prop(value, params))
    if not seen_cal:
        raise ICSError("not a calendar (no BEGIN:VCALENDAR)")
    if stack:
        raise ICSError(f"{stack[-1]} is never closed")
    for ev in events:  # validate the parts we rely on now, so a bad file fails as a whole
        if ev.one("DTSTART") is None:
            raise ICSError("an event has no DTSTART")
        for key in ("DTSTART", "DTEND", "RECURRENCE-ID"):
            p = ev.one(key)
            if p is not None:
                _parse_when(p.value, p.params)
        for p in ev.props.get("EXDATE", []):
            for v in p.value.split(","):
                _parse_when(v, p.params)
        d = ev.one("DURATION")
        if d is not None:
            _parse_duration(d.value)
        r = ev.one("RRULE")
        if r is not None:
            _parse_rrule(r.value)
    return events


def _parse_when(value: str, params: Mapping[str, str]) -> tuple[date | datetime, str]:
    """(value, kind) with kind 'date' | 'utc' | 'tzid:<name>' | 'floating'. Naive datetimes for tzid/floating."""
    v = value.strip()
    if params.get("VALUE", "").upper() == "DATE" or _DATE.match(v):
        if not _DATE.match(v):
            raise ICSError("a date value is not valid")
        try:
            return datetime.strptime(v, "%Y%m%d").date(), "date"
        except ValueError:
            raise ICSError("a date value is not valid") from None
    m = _DT.match(v)
    if not m:
        raise ICSError("a date-time value is not valid")
    try:
        dt = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
    except ValueError:
        raise ICSError("a date-time value is not valid") from None
    if m.group(3):
        return dt.replace(tzinfo=UTC), "utc"
    if params.get("TZID"):
        return dt, "tzid:" + params["TZID"]
    return dt, "floating"


def _parse_duration(value: str) -> timedelta:
    m = _DUR.match(value.strip())
    if not m or not any(m.group(i) for i in range(2, 7)):
        raise ICSError("a DURATION is not valid")
    w, d, h, mi, s = (int(m.group(i) or 0) for i in range(2, 7))
    td = timedelta(weeks=w, days=d, hours=h, minutes=mi, seconds=s)
    if m.group(1) == "-" or td > timedelta(days=366):
        raise ICSError("a DURATION is negative or longer than a year")
    return td


def _parse_rrule(value: str) -> dict[str, str]:
    parts: dict[str, str] = {}
    for p in value.split(";"):
        k, sep, v = p.partition("=")
        if not sep or not k:
            raise ICSError("an RRULE part is not valid")
        parts[k.upper()] = v.upper()
    for (
        k,
        cap,
    ) in _BY_CAPS.items():  # duplicates collapse; more distinct values than the calendar has are refused
        if k in parts:
            uniq = list(dict.fromkeys(x.strip() for x in parts[k].split(",")))
            if len(uniq) > cap:
                raise ICSError(f"an RRULE {k} lists more than {cap} values")
            parts[k] = ",".join(uniq)
    if "BYSETPOS" in parts and not all(
        re.fullmatch(r"[+-]?\d{1,3}", x) for x in parts["BYSETPOS"].split(",")
    ):
        raise ICSError("an RRULE BYSETPOS is not valid")
    if parts.get("FREQ") not in _FREQS:
        raise ICSError("an RRULE has no valid FREQ")
    for k in ("INTERVAL", "COUNT"):
        if k in parts and (not parts[k].isdigit() or not 1 <= int(parts[k]) <= 10_000):
            raise ICSError(f"an RRULE {k} is not valid")
    if "UNTIL" in parts:
        _parse_when(parts["UNTIL"], {})
    if "BYDAY" in parts and not all(_BYDAY.match(x) for x in parts["BYDAY"].split(",")):
        raise ICSError("an RRULE BYDAY is not valid")
    for k, lo, hi in (("BYMONTHDAY", -31, 31), ("BYMONTH", 1, 12)):
        if k in parts:
            try:
                vals = [int(x) for x in parts[k].split(",")]
            except ValueError:
                raise ICSError(f"an RRULE {k} is not valid") from None
            if not all(lo <= x <= hi and x != 0 for x in vals):
                raise ICSError(f"an RRULE {k} is not valid")
    return parts


# --------------------------------------------------------------------------- time zones and expansion
def _zone(kind: str, owner: tzinfo) -> tzinfo | None:
    if kind == "utc":
        return UTC
    if kind in ("floating", "date"):
        return owner
    name = kind[5:].strip()
    name = re.sub(
        r"^/(?:[^/]+/[^/]+/)?", "", name
    )  # "/mozilla.org/20050126_1/Europe/Berlin" -> "Europe/Berlin"
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        return None


def _localize(value: date | datetime, kind: str, owner: tzinfo) -> tuple[datetime, tzinfo] | None:
    z = _zone(kind, owner)
    if z is None:
        return None
    if kind == "date":
        assert isinstance(value, date)
        return datetime.combine(value, time(0, 0)), z
    assert isinstance(value, datetime)
    return value.replace(tzinfo=None), z  # naive wall time + its zone


def _aware(naive: datetime, z: tzinfo) -> datetime:
    return naive.replace(tzinfo=z)


def _add_months(y: int, m: int, n: int) -> tuple[int, int]:
    t = y * 12 + (m - 1) + n
    return t // 12, t % 12 + 1


def _nth_weekday(y: int, m: int, wd: int, n: int) -> int | None:
    days = [d for d in range(1, _cal.monthrange(y, m)[1] + 1) if date(y, m, d).weekday() == wd]
    if n == 0:
        return None
    idx = n - 1 if n > 0 else n
    return days[idx] if -len(days) <= idx < len(days) else None


def _candidates(
    start: datetime, rule: dict[str, str], skip_to: datetime, tick: Callable[[], None] = lambda: None
) -> Iterator[datetime]:
    """Naive wall-clock instants of the rule in order, from `start`. Periods before `skip_to` are jumped over when
    COUNT is absent (COUNT needs every instance from the start)."""
    freq = rule["FREQ"]
    interval = int(rule.get("INTERVAL", "1"))
    t = start.time()
    days: list[tuple[str | None, int]] = []
    for part in rule["BYDAY"].split(",") if "BYDAY" in rule else []:
        bm = _BYDAY.match(part)
        if bm is not None:  # validated by _parse_rrule already
            days.append((bm.group(1), _DAYS[bm.group(2)]))
    mdays = [int(x) for x in rule["BYMONTHDAY"].split(",")] if "BYMONTHDAY" in rule else []
    months = [int(x) for x in rule["BYMONTH"].split(",")] if "BYMONTH" in rule else []
    jump = "COUNT" not in rule and skip_to > start
    if freq == "DAILY":
        k = max(0, (skip_to - start).days // interval - 1) if jump else 0
        for i in range(k, k + MAX_STEPS):
            tick()
            d = start + timedelta(days=i * interval)
            if (not months or d.month in months) and (not days or d.weekday() in {w for _, w in days}):
                yield d
    elif freq == "WEEKLY":
        wds = sorted({w for _, w in days}) or [start.weekday()]
        week0 = start.date() - timedelta(days=start.weekday())
        k = max(0, (skip_to - start).days // (7 * interval) - 1) if jump else 0
        for i in range(k, k + MAX_STEPS):
            tick()
            base = week0 + timedelta(weeks=i * interval)
            for wd in wds:
                d = datetime.combine(base + timedelta(days=wd), t)
                if d >= start and (not months or d.month in months):
                    yield d
    elif freq in ("MONTHLY", "YEARLY"):
        step = interval if freq == "MONTHLY" else 12 * interval
        span = (skip_to.year - start.year) * 12 + skip_to.month - start.month
        k = max(0, span // step - 1) if jump else 0
        for i in range(k, k + MAX_STEPS):
            tick()
            y, m = _add_months(start.year, start.month, i * step)
            if freq == "YEARLY" and months:
                month_list = [(y, mm) for mm in sorted(months)]
            else:
                month_list = [(y, m)]
            for yy, mm in month_list:
                if months and mm not in months:
                    continue
                last = _cal.monthrange(yy, mm)[1]
                found: set[int] = set()
                for md in mdays:
                    dd = md if md > 0 else last + 1 + md
                    if 1 <= dd <= last:
                        found.add(dd)
                for n, wd in days:
                    if n:
                        nth = _nth_weekday(yy, mm, wd, int(n))
                        if nth:
                            found.add(nth)
                    else:
                        found |= {d for d in range(1, last + 1) if date(yy, mm, d).weekday() == wd}
                if not mdays and not days:
                    if start.day <= last:
                        found.add(start.day)  # the 31st is skipped in shorter months (RFC 5545)
                for dd in sorted(found):
                    cand = datetime.combine(date(yy, mm, dd), t)
                    if cand >= start:
                        yield cand


def _monotonic() -> float:
    import time as _t

    return _t.monotonic()


def _instant_key(value: date | datetime, kind: str, owner: tzinfo) -> datetime | date | None:
    loc = _localize(value, kind, owner)
    if loc is None:
        return None
    if kind == "date":
        return value if isinstance(value, date) and not isinstance(value, datetime) else None
    return _aware(*loc).astimezone(UTC)


# --------------------------------------------------------------------------- formatting
def _text(v: str, limit: int) -> str:
    # one pass, so an escaped backslash followed by "n" stays a backslash and an "n" (RFC 5545 3.3.11)
    v = _ESCAPE.sub(lambda m: " " if m.group(1) in "nN" else m.group(1), v)
    return " ".join(_CTRL.sub(" ", v).split())[:limit]


def _dur_words(td: timedelta, all_day: bool) -> str:
    if all_day:
        n = max(1, td.days)
        return "all day" if n == 1 else f"{n} days"
    mins = int(td.total_seconds() // 60)
    if mins <= 0:
        return "no set length"
    h, m = divmod(mins, 60)
    if h >= 24:
        return f"{h // 24} days" + (f" {h % 24} h" if h % 24 else "")
    return " ".join(x for x in (f"{h} h" if h else "", f"{m} min" if m else "") if x)


# --------------------------------------------------------------------------- the source
class CalendarSource:
    def __init__(
        self,
        paths: Sequence[Path | str],
        *,
        startup: Collection[Path | str] = (),
        categories: Mapping[Path | str, str] | None = None,
        clock: Callable[[], datetime] | None = None,
        tz: tzinfo | None = None,
        days: int = WINDOW_DAYS,
    ) -> None:
        self.paths = [Path(p) for p in paths]
        cats: dict[Path, str] = {Path(p): "startup" for p in startup}
        for p, c in (categories or {}).items():
            if c not in CATS:
                raise ValueError(f"a calendar can only be marked {' or '.join(CATS)}")
            cats[Path(p)] = c
        self.categories = cats
        self.clock = clock or (lambda: datetime.now(UTC))
        self._tz = tz
        self.days = min(max(1, days), WINDOW_DAYS)
        self._errors: list[str] = []
        self._skipped = 0
        self._files = 0
        self._steps = 0
        self._deadline = 0.0
        self._cache: dict[Path, tuple[tuple[int, ...], list[_VEvent]]] = {}

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> CalendarSource | None:
        e = os.environ if env is None else env
        raw = e.get(ENV_PATHS, "").strip()
        if not raw:
            return None
        startup = [p for p in e.get(ENV_STARTUP, "").split(os.pathsep) if p.strip()]
        return cls([p for p in raw.split(os.pathsep) if p.strip()], startup=startup)

    @property
    def tz(self) -> tzinfo:
        if self._tz is None:
            from personal_assistant.config import user_tz

            self._tz = user_tz()
        return self._tz

    # ---- files
    def _files_of(self, p: Path) -> list[tuple[Path, str]]:
        try:
            st = os.lstat(p)
        except OSError:
            self._errors.append(f"{p.name}: not found")
            return []
        if stat.S_ISLNK(st.st_mode):
            self._errors.append(f"{p.name}: is a link (not followed)")
            return []
        cat = self.categories.get(p, "general")
        if stat.S_ISDIR(st.st_mode):
            try:
                with os.scandir(p) as it:
                    found = sorted(
                        e.path
                        for e in it
                        if e.name.lower().endswith(".ics")
                        and not e.name.startswith(".")
                        and e.is_file(follow_symlinks=False)
                    )
            except OSError as e:  # no permission, or gone since the lstat: the other calendars still work
                self._errors.append(f"{p.name}: cannot be listed ({e.strerror})")
                return []
            return [(Path(f), self.categories.get(Path(f), cat)) for f in found]
        return [(p, cat)]

    def _read(self, p: Path) -> list[_VEvent]:
        try:  # lstat first and O_NONBLOCK: a FIFO or device in place of a calendar must not hang
            pst = os.lstat(p)
        except OSError as e:
            raise ICSError(f"cannot be read ({e.strerror})") from None
        if not stat.S_ISREG(pst.st_mode):
            raise ICSError("is not a regular file")
        try:
            fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError as e:
            raise ICSError(f"cannot be read ({e.strerror})") from None
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise ICSError("is not a regular file")
            if st.st_size > MAX_FILE_BYTES:
                raise ICSError("is larger than 2 MB")
            # ctime and inode too: an edit can keep both the size and the mtime (`touch -r`, a synced copy)
            key = (st.st_mtime_ns, st.st_ctime_ns, st.st_ino, st.st_size)
            hit = self._cache.get(p)
            if hit is not None and hit[0] == key:
                return hit[1]
            with os.fdopen(os.dup(fd), "rb") as f:
                raw = f.read(MAX_FILE_BYTES + 1)
        finally:
            os.close(fd)
        if len(raw) > MAX_FILE_BYTES:
            raise ICSError("is larger than 2 MB")
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise ICSError("is not UTF-8 text") from None
        evs = parse_ics(text)
        self._cache[p] = (key, evs)
        return evs

    # ---- events
    def events(self, now: datetime | None = None) -> list[Event]:
        self._errors, self._skipped, self._files, self._steps = [], 0, 0, 0
        self._deadline = _monotonic() + TIME_BUDGET_S
        now = now or self.clock()
        if now.tzinfo is None:
            now = now.replace(tzinfo=UTC)
        end = now + timedelta(days=self.days)
        files: list[tuple[Path, str]] = []
        for p in self.paths:
            files += self._files_of(p)
        if len(files) > MAX_FILES:
            self._errors.append(f"more than {MAX_FILES} calendar files: only the first {MAX_FILES} are read")
            files = files[:MAX_FILES]
        out: list[Event] = []
        for i, (path, cat) in enumerate(files, 1):
            try:
                vevents = self._read(path)
            except ICSError as e:
                self._errors.append(f"{path.name}: {' '.join(str(e).split())[:160]}")
                continue
            self._files += 1
            self._steps = 0
            try:
                out += self._expand_file(vevents, path.name, cat, now, end)
            except _OverBudget as e:
                out += e.args[0]
                self._errors.append(f"{path.name}: {e.args[1]}: partial results")
                if e.args[1].startswith("took"):
                    if left := len(files) - i:
                        self._errors.append(
                            f"{left} more calendar file(s) not read: the time limit was reached"
                        )
                    break
        out.sort(key=lambda e: (e.start, e.title))
        return out[:MAX_ITEMS]

    def _expand_file(
        self, vevents: list[_VEvent], fname: str, cat: str, now: datetime, end: datetime
    ) -> list[Event]:
        owner = self.tz
        overrides: dict[str, set[Any]] = {}
        for ev in vevents:
            rid = ev.one("RECURRENCE-ID")
            uid = ev.one("UID")
            if rid is not None and uid is not None:
                v, kind = _parse_when(rid.value, rid.params)
                k = _instant_key(v, kind, owner)
                if k is not None:
                    overrides.setdefault(uid.value, set()).add(k)
        out: list[Event] = []
        for ev in vevents:
            try:
                got = self._expand_event(ev, fname, cat, now, end, overrides)
            except _OverBudget as e:
                raise _OverBudget(out + e.args[0], e.args[1]) from None
            if got is None:
                self._skipped += 1
                continue
            out += got
        return out

    def _expand_event(
        self,
        ev: _VEvent,
        fname: str,
        cat: str,
        now: datetime,
        end: datetime,
        overrides: Mapping[str, set[Any]],
    ) -> list[Event] | None:
        owner = self.tz
        if (ev.one("STATUS") or _Prop("", {})).value.strip().upper() == "CANCELLED":
            return []
        ds = ev.one("DTSTART")
        assert ds is not None
        v, kind = _parse_when(ds.value, ds.params)
        loc = _localize(v, kind, owner)
        if loc is None:
            return None  # unknown time zone: skipped and counted, never guessed
        start, zone = loc
        all_day = kind == "date"
        dur_p, end_p = ev.one("DURATION"), ev.one("DTEND")
        if dur_p is not None:
            dur = _parse_duration(dur_p.value)
        elif end_p is not None:
            ev_, ek = _parse_when(end_p.value, end_p.params)
            eloc = _localize(ev_, ek, owner)
            if eloc is None:
                return None
            dur = _aware(*eloc) - _aware(start, zone)
            if dur < timedelta(0) or dur > timedelta(days=366):
                return None
        else:
            dur = timedelta(days=1) if all_day else timedelta(0)
        uid = (ev.one("UID") or _Prop("", {})).value.strip()
        title = _text((ev.one("SUMMARY") or _Prop("(no title)", {})).value, TITLE_CHARS) or "(no title)"
        is_override = ev.one("RECURRENCE-ID") is not None
        excluded: set[Any] = set() if is_override else set(overrides.get(uid, set()))
        for p in ev.props.get("EXDATE", []):
            for x in p.value.split(","):
                xv, xk = _parse_when(x, p.params)
                k = _instant_key(xv, xk, owner)
                if k is not None:
                    excluded.add(k)

        rr = ev.one("RRULE")
        rule = _parse_rrule(rr.value) if rr is not None and not is_override else None
        if rule is not None and (
            rule["FREQ"] in ("SECONDLY", "MINUTELY", "HOURLY") or set(rule) - _SUPPORTED_PARTS
        ):
            rule = None  # not expanded: only the first instance
        skip_to = (now - dur - timedelta(days=1)).astimezone(zone).replace(tzinfo=None)
        cands: Iterator[datetime] = _candidates(start, rule, skip_to, self._tick) if rule else iter([start])
        until: datetime | date | None = None
        if rule is not None and "UNTIL" in rule:
            uv, uk = _parse_when(rule["UNTIL"], {})
            until = uv if uk == "date" else _aware(*(_localize(uv, uk, owner) or (uv, zone))).astimezone(UTC)  # type: ignore[arg-type]
        count = int(rule["COUNT"]) if rule is not None and "COUNT" in rule else None

        out: list[Event] = []
        try:
            self._instances(
                cands, count, until, zone, end, all_day, excluded, dur, now, uid, title, cat, fname, out
            )
        except _OverBudget as e:
            raise _OverBudget(out, e.args[1]) from None
        return out

    def _tick(self) -> None:
        """One recurrence step: bounded per file and by the per-call time budget."""
        self._steps += 1
        if self._steps > MAX_FILE_STEPS:
            raise _OverBudget([], f"more than {MAX_FILE_STEPS} recurrence steps")
        if self._steps % 256 == 0 and _monotonic() > self._deadline:
            raise _OverBudget([], f"took longer than {TIME_BUDGET_S:g} s to expand")

    def _instances(
        self,
        cands: Iterator[datetime],
        count: int | None,
        until: datetime | date | None,
        zone: tzinfo,
        end: datetime,
        all_day: bool,
        excluded: set[Any],
        dur: timedelta,
        now: datetime,
        uid: str,
        title: str,
        cat: str,
        fname: str,
        out: list[Event],
    ) -> None:
        n = 0
        for c in cands:
            n += 1
            if count is not None and n > count:
                break
            at = _aware(c, zone)
            if isinstance(until, datetime) and at.astimezone(UTC) > until:
                break
            if isinstance(until, date) and not isinstance(until, datetime) and c.date() > until:
                break
            if at >= end:
                break
            key: Any = c.date() if all_day else at.astimezone(UTC)
            if key in excluded or at + max(dur, timedelta(seconds=1)) <= now:
                continue
            out.append(self._event(uid, title, at, dur, all_day, cat, fname))
            if len(out) >= MAX_PER_EVENT:
                break

    def _event(
        self, uid: str, title: str, at: datetime, dur: timedelta, all_day: bool, cat: str, fname: str
    ) -> Event:
        local = at.astimezone(self.tz)
        when = local.strftime("%a %d %b") + ("" if all_day else local.strftime(" %H:%M"))
        text = f"Calendar: {title}, {when}, {_dur_words(dur, all_day)}"
        return Event(uid, title, at, dur, all_day, cat, fname, text)

    # ---- context pack + console page
    async def __call__(self, query: str) -> list[dict[str, Any]]:
        evs = await asyncio.to_thread(self.events)
        out = []
        for e in evs:
            ref = hashlib.sha256(f"{e.calendar}|{e.uid}".encode()).hexdigest()[:10]
            out.append(
                {
                    "id": f"cal:{ref}:{int(e.start.timestamp())}",
                    "text": e.text,
                    "category": e.category,
                    "ts": int(e.start.timestamp()),
                }
            )
        return out

    def status(self) -> dict[str, Any]:
        evs = self.events()
        return {
            "configured": True,
            "files": self._files,
            "events_next_days": len(evs),
            "window_days": self.days,
            "skipped_events": self._skipped,
            "errors": list(self._errors),
            "redacted": list(REDACTED),
        }
