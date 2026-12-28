"""Read-only ActivityWatch source: how many minutes the user was at the computer, per local day. Numbers only.

Only the AFK watcher's buckets (`aw-watcher-afk*`, type `afkstatus`) are read, and only the `not-afk` / `afk` status and
the time span of each event. The window watcher's bucket (app names, window titles, URLs) is never requested, and the
bucket list's `hostname` and every other field is dropped on the floor. What leaves this module is aggregate minutes,
local clock times of the first and last activity, and one summary line.

Safety: loopback only (`127.0.0.1` / `localhost`, any port; default 5600), HTTP GET only, no redirects followed, no
proxy from the environment, 2 s timeouts plus an overall deadline per request, 4 MiB reply cap, 20,000 events per bucket,
5 AFK buckets, strict JSON (NaN/Infinity refused), every timestamp must carry a time zone. Bad events are skipped and
counted in `status`; a reply of the wrong shape fails the whole call with one plain sentence.

Days are local days in the user's zone (`PA_TIMEZONE`, see `config.user_tz`), cut with real zone rules, so a day with a
clock change is 23 or 25 hours long. Overlapping and duplicate events are merged before counting. "After hours" is time
active between the cutoff hour (default 22, `PA_ACTIVITYWATCH_AFTER_HOUR`) and the end of that local day.

Opt-in for the context pack: `ActivityWatchSource.from_env` is None unless `PA_ACTIVITYWATCH=1` (or a URL is set).
Category `general`.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta, tzinfo
from datetime import time as dtime
from typing import Any, TypedDict
from urllib.parse import quote, urlsplit

import httpx

from personal_assistant.adapters.base import LOOPBACK_HOSTS

__all__ = [
    "CATEGORY",
    "ActivityWatch",
    "ActivityWatchError",
    "ActivityWatchSource",
    "DayActivity",
    "RecoveryRow",
    "activity_days",
    "status",
    "to_recovery_inputs",
]

CATEGORY = "general"
DEFAULT_URL = "http://127.0.0.1:5600"
ENV_ENABLE = "PA_ACTIVITYWATCH"
ENV_URL = "PA_ACTIVITYWATCH_URL"
ENV_AFTER_HOUR = "PA_ACTIVITYWATCH_AFTER_HOUR"
DEFAULT_AFTER_HOUR = 22
TIMEOUT_S = 2.0
MAX_BYTES = 4 * 1024 * 1024
EVENT_LIMIT = 20_000
MAX_BUCKETS = 5
MAX_DAYS = 31
MAX_EVENT_SECONDS = 366 * 86400
BLIP_MINUTES = 5.0  # less than this much activity in a day is a blip, not a working day
CACHE_S = 60.0

_AFK_ID = re.compile(r"^aw-watcher-afk[A-Za-z0-9._-]{0,120}$")
_VERSION = re.compile(r"^[A-Za-z0-9 ._()+-]{1,40}$")
_FRACTION = re.compile(r"(\.\d{6})\d+")


class RecoveryRow(TypedDict):
    day: str
    last_hour: int
    count: int


class ActivityWatchError(Exception):
    """One plain sentence for the user. `state` is one of down, unsupported, no_afk_bucket, bad_config."""

    def __init__(self, message: str, state: str = "unsupported") -> None:
        super().__init__(message)
        self.message, self.state = message, state


@dataclass(frozen=True)
class DayActivity:
    date: date
    active_minutes: float
    first_active_local: datetime | None
    last_active_local: datetime | None
    afk_minutes: float
    after_hours_minutes: float


@dataclass
class _Fetch:
    days: list[DayActivity]
    afk_buckets: int
    skipped: int
    truncated: bool
    version: str | None


# --------------------------------------------------------------------------- interval maths (epoch seconds)
Interval = tuple[float, float]


def _merge(iv: list[Interval]) -> list[Interval]:
    out: list[Interval] = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            if e > out[-1][1]:
                out[-1] = (out[-1][0], e)
        else:
            out.append((s, e))
    return out


def _subtract(a: list[Interval], b: list[Interval]) -> list[Interval]:
    """a minus b; both merged and sorted."""
    out: list[Interval] = []
    j = 0
    for s, e in a:
        cur = s
        while j < len(b) and b[j][1] <= cur:
            j += 1
        k = j
        while k < len(b) and b[k][0] < e:
            if b[k][0] > cur:
                out.append((cur, b[k][0]))
            cur = max(cur, b[k][1])
            k += 1
        if cur < e:
            out.append((cur, e))
    return out


def _clip(iv: list[Interval], lo: float, hi: float) -> list[Interval]:
    return [(max(s, lo), min(e, hi)) for s, e in iv if min(e, hi) > max(s, lo)]


def _total(iv: list[Interval]) -> float:
    return sum(e - s for s, e in iv)


def _minutes(seconds: float) -> float:
    return round(seconds / 60.0, 1)


# --------------------------------------------------------------------------- parsing
def _parse_ts(value: Any) -> float | None:
    if not isinstance(value, str) or not 10 < len(value) <= 64:
        return None
    try:
        dt = datetime.fromisoformat(_FRACTION.sub(r"\1", value))
        if dt.tzinfo is None or dt.utcoffset() is None:
            return None
        return dt.astimezone(UTC).timestamp()
    except (ValueError, OverflowError, OSError):
        return None


def _parse_event(ev: Any) -> tuple[str, float, float] | None:
    """(status, start, end) in epoch seconds, or None for anything that is not a well-formed AFK event."""
    if not isinstance(ev, dict):
        return None
    data = ev.get("data")
    status_ = data.get("status") if isinstance(data, dict) else None
    if status_ not in ("afk", "not-afk"):
        return None
    dur = ev.get("duration")
    if isinstance(dur, bool) or not isinstance(dur, int | float) or not math.isfinite(dur) or dur < 0:
        return None
    start = _parse_ts(ev.get("timestamp"))
    if start is None:
        return None
    return str(status_), start, start + min(float(dur), MAX_EVENT_SECONDS)


def _no_constant(name: str) -> Any:
    raise ValueError(name)


def _loads(raw: bytes) -> Any:
    try:
        return json.loads(raw.decode("utf-8"), parse_constant=_no_constant)
    except (ValueError, UnicodeDecodeError, RecursionError):
        raise ActivityWatchError("ActivityWatch sent a reply that is not valid") from None


def _local_midnight(d: date, tz: tzinfo) -> float:
    return datetime.combine(d, dtime(0), tz).timestamp()


# --------------------------------------------------------------------------- client
class ActivityWatch:
    def __init__(
        self,
        url: str = DEFAULT_URL,
        *,
        tz: tzinfo | None = None,
        after_hour: int = DEFAULT_AFTER_HOUR,
        timeout: float = TIMEOUT_S,
    ) -> None:
        self.base = self._check_url(url)
        if tz is None:
            from personal_assistant.config import user_tz

            tz = user_tz()
        self.tz: tzinfo = tz
        self.after_hour = after_hour if 0 <= after_hour <= 23 else DEFAULT_AFTER_HOUR
        self.timeout = timeout

    @staticmethod
    def _check_url(url: str) -> str:
        bad = ActivityWatchError(
            "The ActivityWatch address must look like http://127.0.0.1:5600 (this computer only)",
            "bad_config",
        )
        try:
            parts = urlsplit(url)
            port = parts.port
        except (ValueError, AttributeError):
            raise bad from None
        host = (parts.hostname or "").lower()
        if (
            parts.scheme != "http"
            or host not in LOOPBACK_HOSTS
            or parts.username is not None
            or parts.password is not None
            or parts.path not in ("", "/")
            or parts.query
            or parts.fragment
        ):
            raise bad
        return f"http://127.0.0.1:{port or 5600}"  # never resolve "localhost" through the hosts file

    # ---- http
    def _get(self, path: str, params: Mapping[str, str | int] | None = None) -> bytes:
        deadline = time.monotonic() + self.timeout * 2
        try:
            with (
                httpx.Client(
                    timeout=httpx.Timeout(self.timeout),
                    follow_redirects=False,
                    trust_env=False,
                    headers={"Accept": "application/json"},
                ) as c,
                c.stream("GET", self.base + path, params=params) as r,
            ):
                if 300 <= r.status_code < 400:
                    raise ActivityWatchError(
                        "ActivityWatch answered with a redirect, which is refused (this computer only)"
                    )
                if r.status_code != 200:
                    raise ActivityWatchError(
                        "ActivityWatch does not answer the way this version expects (an older or different version?)"
                    )
                try:
                    if int(r.headers.get("content-length", "0")) > MAX_BYTES:
                        raise ActivityWatchError("ActivityWatch sent a reply that is too large")
                except ValueError:
                    raise ActivityWatchError("ActivityWatch sent a reply that is not valid") from None
                buf = bytearray()
                for chunk in r.iter_bytes():
                    buf += chunk
                    if len(buf) > MAX_BYTES:
                        raise ActivityWatchError("ActivityWatch sent a reply that is too large")
                    if time.monotonic() > deadline:
                        raise httpx.ReadTimeout("deadline")
                return bytes(buf)
        except httpx.HTTPError:
            raise ActivityWatchError(
                "ActivityWatch could not be reached (is aw-server running on this computer?)", "down"
            ) from None

    # ---- discovery
    def _info(self) -> str | None:
        info = _loads(self._get("/api/0/info"))
        if not isinstance(info, dict):
            raise ActivityWatchError("That address does not look like ActivityWatch")
        v = info.get("version")
        return v if isinstance(v, str) and _VERSION.match(v) else None

    def _afk_buckets(self) -> list[str]:
        raw = _loads(self._get("/api/0/buckets/"))
        if not isinstance(raw, dict):
            raise ActivityWatchError(
                "ActivityWatch sent its bucket list in a shape this version does not expect (older or different?)"
            )
        ids = []
        for key, b in raw.items():
            if not isinstance(key, str) or not _AFK_ID.match(key) or not isinstance(b, dict):
                continue
            if b.get("id", key) != key or b.get("type", "afkstatus") != "afkstatus":
                continue
            ids.append(key)
        if not ids:
            raise ActivityWatchError(
                "No away-from-keyboard watcher data found: aw-watcher-afk is not installed or has not run yet",
                "no_afk_bucket",
            )
        return sorted(ids)[:MAX_BUCKETS]

    def _events(self, bucket: str, start: datetime, end: datetime) -> tuple[list[Any], bool]:
        raw = _loads(
            self._get(
                f"/api/0/buckets/{quote(bucket, safe='')}/events",
                {"start": start.isoformat(), "end": end.isoformat(), "limit": EVENT_LIMIT},
            )
        )
        if not isinstance(raw, list):
            raise ActivityWatchError("ActivityWatch sent a reply that is not valid")
        return raw[:EVENT_LIMIT], len(raw) >= EVENT_LIMIT

    # ---- the one real operation
    def _collect(self, now: datetime, days: int) -> _Fetch:
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("now must carry a time zone")
        days = max(1, min(int(days), MAX_DAYS))
        today = now.astimezone(self.tz).date()
        dates = [today - timedelta(days=days - 1 - i) for i in range(days)]
        bounds = [_local_midnight(d, self.tz) for d in dates] + [
            _local_midnight(today + timedelta(days=1), self.tz)
        ]
        now_s = now.timestamp()
        version = self._info()
        buckets = self._afk_buckets()
        active: list[Interval] = []
        away: list[Interval] = []
        skipped, truncated = 0, False
        start_dt = datetime.fromtimestamp(bounds[0], UTC)
        end_dt = now.astimezone(UTC)
        for b in buckets:
            events, cut = self._events(b, start_dt, end_dt)
            truncated = truncated or cut
            for ev in events:
                parsed = _parse_event(ev)
                if parsed is None:
                    skipped += 1
                    continue
                st, s, e = parsed
                (active if st == "not-afk" else away).append((s, e))
        lo, hi = bounds[0], min(now_s, bounds[-1])
        act = _merge(_clip(active, lo, hi))
        afk = _subtract(_merge(_clip(away, lo, hi)), act)
        out: list[DayActivity] = []
        for i, d in enumerate(dates):
            ds, de = bounds[i], bounds[i + 1]
            a = _clip(act, ds, de)
            cutoff = max(ds, min(de, datetime.combine(d, dtime(self.after_hour), self.tz).timestamp()))
            late = _clip(a, cutoff, de)
            first = datetime.fromtimestamp(a[0][0], self.tz) if a else None
            last = datetime.fromtimestamp(a[-1][1] - (0.001 if a[-1][1] >= de else 0), self.tz) if a else None
            out.append(
                DayActivity(
                    d,
                    _minutes(_total(a)),
                    first,
                    last,
                    _minutes(_total(_clip(afk, ds, de))),
                    _minutes(_total(late)),
                )
            )
        return _Fetch(out, len(buckets), skipped, truncated, version)

    def activity_days(self, now: datetime, days: int = 14) -> list[DayActivity]:
        """One DayActivity per local day, oldest first, ending with today. Raises ActivityWatchError (plain words)."""
        return self._collect(now, days).days

    def status(self, now: datetime | None = None) -> dict[str, Any]:
        base: dict[str, Any] = {
            "configured": True,
            "reachable": False,
            "state": "down",
            "message": "",
            "version": None,
            "afk_buckets": 0,
            "days_with_data": 0,
            "skipped_events": 0,
            "truncated": False,
            "after_hour": self.after_hour,
        }
        try:
            f = self._collect(now or datetime.now(UTC), 14)
        except ActivityWatchError as e:
            base.update(state=e.state, message=e.message, reachable=e.state != "down")
            return base
        with_data = sum(1 for d in f.days if d.active_minutes > 0 or d.afk_minutes > 0)
        base.update(
            reachable=True,
            state="ok" if with_data else "empty",
            message=(
                f"ActivityWatch is reachable; activity found on {with_data} of the last 14 days"
                if with_data
                else "ActivityWatch is reachable but has recorded no activity in the last 14 days"
            ),
            version=f.version,
            afk_buckets=f.afk_buckets,
            days_with_data=with_data,
            skipped_events=f.skipped,
            truncated=f.truncated,
        )
        return base


# --------------------------------------------------------------------------- recovery adapter
def to_recovery_inputs(days: list[DayActivity], *, min_minutes: float = BLIP_MINUTES) -> list[RecoveryRow]:
    """Rows for `POST /api/v1/rituals/activity` / `Recovery.record_activity(day, last_hour, count)`.

    `last_hour` is the local hour (0-23) of the last activity of the day; `count` is the active minutes (whole). A day
    with under `min_minutes` of activity (a blip, or none) gives no row, which the recovery logic reads as a day off."""
    rows: list[RecoveryRow] = []
    for d in sorted(days, key=lambda x: x.date):
        if d.last_active_local is None or d.active_minutes < min_minutes:
            continue
        rows.append(
            {
                "day": d.date.isoformat(),
                "last_hour": d.last_active_local.hour,
                "count": int(round(d.active_minutes)),
            }
        )
    return rows


# --------------------------------------------------------------------------- context-pack source
class ActivityWatchSource:
    """`(query) -> [{"id", "text", "category", "ts"}]`: one summary item of numbers, or nothing if there is no data."""

    def __init__(self, client: ActivityWatch, now: Callable[[], datetime] | None = None) -> None:
        self.client = client
        self._now = now or (lambda: datetime.now(UTC))
        self._cache: tuple[float, list[dict[str, Any]]] | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> ActivityWatchSource | None:
        e = os.environ if env is None else env
        if e.get(ENV_ENABLE, "").strip() != "1" and not e.get(ENV_URL, "").strip():
            return None
        try:
            hour = int(e.get(ENV_AFTER_HOUR, "") or DEFAULT_AFTER_HOUR)
        except ValueError:
            hour = DEFAULT_AFTER_HOUR
        try:
            return cls(ActivityWatch(e.get(ENV_URL, "").strip() or DEFAULT_URL, after_hour=hour))
        except ActivityWatchError:
            return None

    def _summary(self) -> list[dict[str, Any]]:
        now = self._now()
        try:
            days = self.client.activity_days(now, 7)
        except ActivityWatchError:
            return []
        seen = [d for d in days if d.active_minutes > 0 or d.afk_minutes > 0]
        if not seen:
            return []
        avg = sum(d.active_minutes for d in seen) / len(seen) / 60.0
        late = sum(1 for d in days if d.after_hours_minutes >= BLIP_MINUTES)
        word = "day" if late == 1 else "days"
        text = (
            f"Last 7 days: average {avg:.1f} active hours; "
            f"{late} {word} with activity after {self.client.after_hour:02d}:00"
        )
        return [{"id": "activity#summary", "text": text, "category": CATEGORY, "ts": int(now.timestamp())}]

    async def __call__(self, query: str) -> list[dict[str, Any]]:
        if self._cache and time.monotonic() - self._cache[0] < CACHE_S:
            return list(self._cache[1])
        items = await asyncio.to_thread(self._summary)
        self._cache = (time.monotonic(), items)
        return list(items)

    def status(self) -> dict[str, Any]:
        return self.client.status()


# --------------------------------------------------------------------------- module-level entry points
def _default() -> ActivityWatch:
    try:
        hour = int(os.environ.get(ENV_AFTER_HOUR, "") or DEFAULT_AFTER_HOUR)
    except ValueError:
        hour = DEFAULT_AFTER_HOUR
    return ActivityWatch(os.environ.get(ENV_URL, "").strip() or DEFAULT_URL, after_hour=hour)


def activity_days(now: datetime, days: int = 14) -> list[DayActivity]:
    """Per-local-day aggregate activity from the local ActivityWatch server. Raises ActivityWatchError."""
    return _default().activity_days(now, days)


def status() -> dict[str, Any]:
    """Plain-words health of the source for the console page; never raises."""
    try:
        return _default().status()
    except ActivityWatchError as e:
        return {"configured": False, "reachable": False, "state": e.state, "message": e.message}
