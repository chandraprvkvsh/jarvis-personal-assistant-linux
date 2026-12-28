"""ActivityWatch source: aggregate minutes from the AFK watcher only. Never window titles, never a non-loopback host."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from personal_assistant.sources.activitywatch import (
    ActivityWatch,
    ActivityWatchError,
    ActivityWatchSource,
    DayActivity,
    to_recovery_inputs,
)

from .conftest import CANARY, HOST_CANARY, Fake, afk_event, closed_port

pytestmark = pytest.mark.enable_socket

NY = ZoneInfo("America/New_York")
UTC_NOW = datetime(2026, 3, 2, 12, 0, tzinfo=UTC)


def client(fake: Fake, tz: Any = UTC, after_hour: int = 22, **kw: Any) -> ActivityWatch:
    return ActivityWatch(fake.url, tz=tz, after_hour=after_hour, timeout=2.0, **kw)


def by_day(days: list[DayActivity]) -> dict[date, DayActivity]:
    return {d.date: d for d in days}


# ---------------------------------------------------------------- parsing matrix
def test_basic_day(fake: Fake) -> None:
    fake.afk_events = [
        afk_event("2026-03-01T09:00:00+00:00", 3600),
        afk_event("2026-03-01T10:00:00+00:00", 1800, "afk"),
        afk_event("2026-03-01T10:30:00.500000+00:00", 5400),
    ]
    days = client(fake).activity_days(UTC_NOW, days=3)
    assert [d.date for d in days] == [date(2026, 2, 28), date(2026, 3, 1), date(2026, 3, 2)]
    d = by_day(days)[date(2026, 3, 1)]
    assert d.active_minutes == 150.0
    assert d.afk_minutes == 30.0
    assert d.after_hours_minutes == 0.0
    assert d.first_active_local == datetime(2026, 3, 1, 9, 0, tzinfo=UTC)
    assert d.last_active_local is not None and d.last_active_local.hour == 12
    empty = by_day(days)[date(2026, 2, 28)]
    assert (empty.active_minutes, empty.first_active_local, empty.last_active_local) == (0.0, None, None)


@pytest.mark.parametrize(
    "ts",
    [
        "2026-03-01T09:00:00Z",
        "2026-03-01T09:00:00+00:00",
        "2026-03-01T14:30:00+05:30",
        "2026-03-01T09:00:00.123456789+00:00",  # chrono prints nanoseconds
        "2026-03-01T09:00:00.1Z",
    ],
)
def test_good_timestamps(fake: Fake, ts: str) -> None:
    fake.afk_events = [afk_event(ts, 600)]
    c = client(fake)
    assert by_day(c.activity_days(UTC_NOW, days=2))[date(2026, 3, 1)].active_minutes == 10.0


@pytest.mark.parametrize(
    "event",
    [
        {"timestamp": "2026-03-01T09:00:00", "duration": 600, "data": {"status": "not-afk"}},  # naive
        {"timestamp": "2026-03-01 09:00", "duration": 600, "data": {"status": "not-afk"}},
        {"timestamp": 1772355600, "duration": 600, "data": {"status": "not-afk"}},
        {"timestamp": "2026-03-01T09:00:00Z", "duration": "600", "data": {"status": "not-afk"}},
        {"timestamp": "2026-03-01T09:00:00Z", "duration": True, "data": {"status": "not-afk"}},
        {"timestamp": "2026-03-01T09:00:00Z", "duration": -5, "data": {"status": "not-afk"}},
        {"timestamp": "2026-03-01T09:00:00Z", "duration": None, "data": {"status": "not-afk"}},
        {"timestamp": "2026-03-01T09:00:00Z", "duration": 600, "data": {"status": "busy"}},
        {"timestamp": "2026-03-01T09:00:00Z", "duration": 600, "data": {"status": 1}},
        {"timestamp": "2026-03-01T09:00:00Z", "duration": 600, "data": []},
        {"timestamp": "2026-03-01T09:00:00Z", "duration": 600},
        {"timestamp": "9999-12-31T23:59:59-23:59", "duration": 600, "data": {"status": "not-afk"}},
        "just a string",
        42,
        None,
    ],
)
def test_bad_events_are_skipped_and_counted(fake: Fake, event: Any) -> None:
    fake.afk_events = [event, afk_event("2026-03-01T11:00:00Z", 60)]
    c = client(fake)
    d = by_day(c.activity_days(UTC_NOW, days=2))[date(2026, 3, 1)]
    assert d.active_minutes == 1.0  # only the good event
    assert c.status(UTC_NOW)["skipped_events"] == 1


def test_nan_and_infinity_rejected(fake: Fake) -> None:
    fake.raw["/api/0/buckets/aw-watcher-afk_canary-hostname-box/events"] = lambda: (
        200,
        {},
        b'[{"timestamp":"2026-03-01T09:00:00Z","duration":NaN,"data":{"status":"not-afk"}}]',
    )
    with pytest.raises(ActivityWatchError, match="not valid"):
        client(fake).activity_days(UTC_NOW, days=2)


def test_days_clamped_and_naive_now_refused(fake: Fake) -> None:
    c = client(fake)
    assert len(c.activity_days(UTC_NOW, days=500)) == 31
    assert len(c.activity_days(UTC_NOW, days=0)) == 1
    with pytest.raises(ValueError):
        c.activity_days(datetime(2026, 3, 2, 12, 0), days=2)


def test_future_events_clipped_to_now(fake: Fake) -> None:
    fake.afk_events = [afk_event("2026-03-02T11:00:00Z", 36000)]
    d = by_day(client(fake).activity_days(UTC_NOW, days=1))[date(2026, 3, 2)]
    assert d.active_minutes == 60.0


# ---------------------------------------------------------------- overlap merge
def test_overlaps_and_duplicates_counted_once(fake: Fake) -> None:
    fake.afk_events = [
        afk_event("2026-03-01T09:00:00Z", 3600),
        afk_event("2026-03-01T09:00:00Z", 3600),  # duplicate
        afk_event("2026-03-01T09:30:00Z", 3600),  # overlaps
        afk_event("2026-03-01T10:30:00Z", 600),  # touches
        afk_event("2026-03-01T09:10:00Z", 60),  # inside
    ]
    d = by_day(client(fake).activity_days(UTC_NOW, days=2))[date(2026, 3, 1)]
    assert d.active_minutes == 100.0


def test_afk_overlapping_active_does_not_double_count(fake: Fake) -> None:
    fake.afk_events = [
        afk_event("2026-03-01T09:00:00Z", 3600),
        afk_event("2026-03-01T09:30:00Z", 3600, "afk"),
    ]
    d = by_day(client(fake).activity_days(UTC_NOW, days=2))[date(2026, 3, 1)]
    assert d.active_minutes == 60.0
    assert d.afk_minutes == 30.0


def test_two_afk_buckets_merged(fake: Fake) -> None:
    from .conftest import AFK_ID

    other = AFK_ID.replace("canary", "other")
    fake.buckets[other] = {**fake.buckets[AFK_ID], "id": other}
    fake.afk_events = [afk_event("2026-03-01T09:00:00Z", 600)]  # same for both buckets
    c = client(fake)
    assert by_day(c.activity_days(UTC_NOW, days=2))[date(2026, 3, 1)].active_minutes == 10.0
    assert c.status()["afk_buckets"] == 2


# ---------------------------------------------------------------- after hours
def test_after_hours_and_cutoff(fake: Fake) -> None:
    fake.afk_events = [afk_event("2026-03-01T21:30:00Z", 6300)]  # 21:30-23:15
    days = by_day(client(fake, after_hour=22).activity_days(UTC_NOW, days=2))
    d = days[date(2026, 3, 1)]
    assert (d.active_minutes, d.after_hours_minutes) == (105.0, 75.0)
    assert d.last_active_local is not None and d.last_active_local.hour == 23
    d23 = by_day(client(fake, after_hour=23).activity_days(UTC_NOW, days=2))[date(2026, 3, 1)]
    assert d23.after_hours_minutes == 15.0


def test_crossing_midnight_splits_by_local_day(fake: Fake) -> None:
    fake.afk_events = [afk_event("2026-03-01T23:00:00Z", 7200)]  # 23:00 -> 01:00
    days = by_day(client(fake).activity_days(UTC_NOW, days=2))
    assert days[date(2026, 3, 1)].active_minutes == 60.0
    assert days[date(2026, 3, 1)].after_hours_minutes == 60.0
    assert days[date(2026, 3, 2)].active_minutes == 60.0
    assert days[date(2026, 3, 2)].after_hours_minutes == 0.0
    assert days[date(2026, 3, 2)].first_active_local == datetime(2026, 3, 2, 0, 0, tzinfo=UTC)


def test_local_day_uses_owner_timezone(fake: Fake) -> None:
    kol = ZoneInfo("Asia/Kolkata")
    fake.afk_events = [afk_event("2026-03-01T17:00:00Z", 3600)]  # 22:30-23:30 IST
    d = by_day(client(fake, tz=kol).activity_days(UTC_NOW, days=2))[date(2026, 3, 1)]
    assert d.after_hours_minutes == 60.0
    assert d.first_active_local is not None and d.first_active_local.utcoffset() is not None
    assert d.first_active_local.hour == 22 and d.first_active_local.minute == 30


# ---------------------------------------------------------------- DST (two days a year)
def test_dst_spring_forward_day_is_23_hours(fake: Fake) -> None:
    now = datetime(2026, 3, 9, 12, 0, tzinfo=UTC)
    # 2026-03-08 NY local midnight = 05:00Z; day ends at 04:00Z on the 9th (23 h)
    fake.afk_events = [afk_event("2026-03-07T05:00:00Z", 3 * 86400)]
    days = by_day(client(fake, tz=NY).activity_days(now, days=3))
    assert days[date(2026, 3, 8)].active_minutes == 23 * 60
    assert days[date(2026, 3, 7)].active_minutes == 24 * 60  # 07th 05:00Z is NY midnight (EST)
    assert days[date(2026, 3, 8)].first_active_local == datetime(2026, 3, 8, 0, 0, tzinfo=NY)


def test_dst_fall_back_day_is_25_hours(fake: Fake) -> None:
    now = datetime(2026, 11, 3, 12, 0, tzinfo=UTC)
    # 2026-11-01 NY midnight = 04:00Z (EDT); the day ends at 05:00Z on the 2nd (EST): 25 h
    fake.afk_events = [afk_event("2026-10-31T04:00:00Z", 4 * 86400)]
    days = by_day(client(fake, tz=NY).activity_days(now, days=3))
    assert days[date(2026, 11, 1)].active_minutes == 25 * 60
    assert days[date(2026, 11, 2)].active_minutes == 24 * 60


def test_dst_after_hours_on_transition_day(fake: Fake) -> None:
    now = datetime(2026, 3, 9, 12, 0, tzinfo=UTC)
    # 22:30 EDT on Mar 8 = 02:30Z on the 9th; one hour of work
    fake.afk_events = [afk_event("2026-03-09T02:30:00Z", 3600)]
    d = by_day(client(fake, tz=NY).activity_days(now, days=3))[date(2026, 3, 8)]
    assert d.after_hours_minutes == 60.0
    assert d.first_active_local == datetime(2026, 3, 8, 22, 30, tzinfo=NY)


# ---------------------------------------------------------------- server down, old version, empty
def test_server_down_plain_words() -> None:
    c = ActivityWatch(f"http://127.0.0.1:{closed_port()}", tz=UTC, timeout=1.0)
    st = c.status()
    assert st["state"] == "down" and st["reachable"] is False
    assert "not running" in st["message"] or "could not be reached" in st["message"]
    with pytest.raises(ActivityWatchError, match="could not be reached"):
        c.activity_days(UTC_NOW, days=2)


def test_slow_server_times_out(fake: Fake) -> None:
    fake.delay = 1.0
    c = ActivityWatch(fake.url, tz=UTC, timeout=0.2)
    assert c.status()["state"] == "down"


def test_not_activitywatch(fake: Fake) -> None:
    fake.raw["/api/0/info"] = lambda: (200, {}, b"<html>hello</html>")
    st = client(fake).status()
    assert st["state"] == "unsupported"


def test_old_server_without_events_endpoint(fake: Fake) -> None:
    from .conftest import AFK_ID

    fake.raw[f"/api/0/buckets/{AFK_ID}/events"] = lambda: (404, {}, b"{}")
    st = client(fake).status()
    assert st["state"] == "unsupported"
    assert "older" in st["message"] or "different" in st["message"]


def test_no_afk_bucket(fake: Fake) -> None:
    from .conftest import AFK_ID

    del fake.buckets[AFK_ID]
    st = client(fake).status()
    assert st["state"] == "no_afk_bucket"
    assert "aw-watcher-afk" in st["message"]


def test_empty_bucket(fake: Fake) -> None:
    c = client(fake)
    st = c.status(UTC_NOW)
    assert st["state"] == "empty" and st["days_with_data"] == 0
    assert all(d.active_minutes == 0 for d in c.activity_days(UTC_NOW, days=7))


def test_ok_status(fake: Fake) -> None:
    fake.afk_events = [afk_event("2026-03-01T09:00:00Z", 600)]
    st = client(fake).status(UTC_NOW)
    assert st["state"] == "ok" and st["days_with_data"] == 1
    assert st["version"] == "v0.14.3 (rust)" and st["after_hour"] == 22


# ---------------------------------------------------------------- hostile responses
def test_huge_response_refused(fake: Fake) -> None:
    fake.raw["/api/0/buckets/"] = lambda: (200, {}, b"[" + b"1," * 3_000_000 + b"1]")
    with pytest.raises(ActivityWatchError, match="too large"):
        client(fake).activity_days(UTC_NOW, days=2)


def test_too_many_events_capped(fake: Fake) -> None:
    fake.afk_events = [afk_event("2026-03-01T09:00:00Z", 1) for _ in range(30_000)]
    c = client(fake)
    st = c.status(UTC_NOW)
    assert st["truncated"] is True
    limits = [p for p in fake.paths if "limit=" in p]
    assert limits and all("limit=20000" in p for p in limits)


@pytest.mark.parametrize(
    ("route", "body"),
    [
        ("/api/0/buckets/", b"[]"),
        ("/api/0/buckets/", b'"x"'),
        ("/api/0/buckets/", b"not json"),
        ("/api/0/buckets/", b'{"a": 1}'),
        ("/api/0/buckets/", b'{"aw-watcher-afk_h": {"id": 5, "type": ["x"]}}'),
        ("/api/0/info", b"[]"),
        ("/api/0/info", b'{"version": ["x"]}'),
    ],
)
def test_wrong_types_never_crash(fake: Fake, route: str, body: bytes) -> None:
    fake.raw[route] = lambda: (200, {}, body)
    c = client(fake)
    st = c.status()
    assert st["state"] in {"unsupported", "no_afk_bucket", "ok", "empty"}
    assert isinstance(st["message"], str)


def test_events_not_a_list(fake: Fake) -> None:
    fake.afk_events = {"a": 1}
    with pytest.raises(ActivityWatchError, match="not valid"):
        client(fake).activity_days(UTC_NOW, days=2)


def test_hostile_bucket_id_not_requested(fake: Fake) -> None:
    from .conftest import AFK_ID

    evil = "aw-watcher-afk_../../admin?x=1"
    fake.buckets[evil] = {**fake.buckets[AFK_ID], "id": evil}
    client(fake).activity_days(UTC_NOW, days=2)
    assert all("admin" not in p for p in fake.paths)


def test_redirect_to_other_host_refused(fake: Fake, second: Fake) -> None:
    fake.raw["/api/0/info"] = lambda: (302, {"Location": f"{second.url}/api/0/info"}, b"")
    st = client(fake).status()
    assert st["state"] in {"down", "unsupported"}
    assert "redirect" in st["message"]
    assert second.paths == []


def test_non_loopback_url_refused() -> None:
    for url in (
        "http://192.168.1.5:5600",
        "http://example.com:5600",
        "http://127.0.0.1.evil.com:5600",
        "http://user:pw@127.0.0.1:5600",
        "ftp://127.0.0.1",
        "http://127.0.0.1:5600/x?y=1",
    ):
        with pytest.raises(ActivityWatchError, match="127.0.0.1"):
            ActivityWatch(url)


def test_env_proxy_ignored(fake: Fake, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    assert client(fake).status()["state"] in {"empty", "ok"}


# ---------------------------------------------------------------- the window bucket is never touched
def test_window_bucket_never_requested(fake: Fake) -> None:
    fake.afk_events = [afk_event("2026-03-01T09:00:00Z", 600)]
    c = client(fake)
    c.activity_days(UTC_NOW, days=7)
    c.status()
    import asyncio

    asyncio.run(ActivityWatchSource(c)("how am I doing"))
    assert fake.paths, "something was requested"
    assert fake.window_requests() == []
    assert all(p.startswith(("/api/0/info", "/api/0/buckets/")) for p in fake.paths)
    assert all(
        p.startswith("/api/0/buckets/aw-watcher-afk")
        or p in {"/api/0/buckets/"}
        or p.startswith("/api/0/info")
        for p in fake.paths
    )


# ---------------------------------------------------------------- privacy canary
def test_canaries_never_in_any_output(fake: Fake) -> None:
    fake.afk_events = [
        afk_event("2026-03-01T22:00:00Z", 3600, title=CANARY, app=CANARY),
    ]
    c = client(fake)
    import asyncio

    days = c.activity_days(UTC_NOW, days=7)
    items = asyncio.run(ActivityWatchSource(c)("q"))
    blob = json.dumps(
        {
            "days": [repr(d) for d in days],
            "status": c.status(),
            "items": items,
            "rec": to_recovery_inputs(days),
        },
        default=str,
    )
    for needle in (CANARY, HOST_CANARY, "canary"):
        assert needle.lower() not in blob.lower()


# ---------------------------------------------------------------- recovery adapter
def test_to_recovery_inputs_shape(fake: Fake) -> None:
    from personal_assistant.rituals.api import ActivityIn

    fake.afk_events = [
        afk_event("2026-03-01T21:00:00Z", 9000),  # until 23:30
        afk_event("2026-02-28T09:00:00Z", 120),  # 2 minutes only: a blip
        afk_event("2026-02-27T09:00:00Z", 1800),
    ]
    days = client(fake).activity_days(UTC_NOW, days=7)
    rows = to_recovery_inputs(days)
    assert rows == [
        {"day": "2026-02-27", "last_hour": 9, "count": 30},
        {"day": "2026-03-01", "last_hour": 23, "count": 150},
    ]
    for r in rows:
        ActivityIn(**r)
    assert to_recovery_inputs(days, min_minutes=1)[1]["day"] == "2026-02-28"
    assert to_recovery_inputs([]) == []


def test_to_recovery_inputs_feeds_recovery(tmp_path: Any, fake: Fake) -> None:
    import sqlite3

    from personal_assistant.rituals.recovery import Recovery

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE rit_activity(day TEXT PRIMARY KEY, last_hour INTEGER, count INTEGER)")
    rec = Recovery(conn, lambda: None, lambda: date(2026, 3, 2))  # type: ignore[arg-type,return-value]
    fake.afk_events = [afk_event("2026-03-01T21:00:00Z", 9000)]
    for r in to_recovery_inputs(client(fake).activity_days(UTC_NOW, days=7)):
        rec.record_activity(r["day"], r["last_hour"], r["count"])
    assert conn.execute("SELECT day,last_hour,count FROM rit_activity").fetchall()[0][1:] == (23, 150)


# ---------------------------------------------------------------- context-pack item
@pytest.mark.anyio
async def test_context_item(fake: Fake) -> None:
    fake.afk_events = [
        afk_event("2026-02-24T08:00:00Z", 6 * 3600),
        afk_event("2026-02-25T08:00:00Z", 6 * 3600),
        afk_event("2026-02-26T20:00:00Z", 3 * 3600 + 1800),  # after 22:00
        afk_event("2026-02-28T22:00:00Z", 3600),  # after 22:00
    ]
    items = await ActivityWatchSource(client(fake), now=lambda: UTC_NOW)("anything")
    assert len(items) == 1
    it = items[0]
    assert it["category"] == "general" and it["id"] == "activity#summary"
    assert isinstance(it["ts"], int)
    assert it["text"] == "Last 7 days: average 4.1 active hours; 2 days with activity after 22:00"


@pytest.mark.anyio
async def test_context_item_empty_or_down_gives_nothing(fake: Fake) -> None:
    assert await ActivityWatchSource(client(fake), now=lambda: UTC_NOW)("q") == []
    down = ActivityWatch(f"http://127.0.0.1:{closed_port()}", tz=UTC, timeout=0.5)
    assert await ActivityWatchSource(down, now=lambda: UTC_NOW)("q") == []


def test_from_env_opt_in(monkeypatch: pytest.MonkeyPatch, fake: Fake) -> None:
    monkeypatch.delenv("PA_ACTIVITYWATCH", raising=False)
    monkeypatch.delenv("PA_ACTIVITYWATCH_URL", raising=False)
    assert ActivityWatchSource.from_env() is None
    monkeypatch.setenv("PA_ACTIVITYWATCH", "1")
    monkeypatch.setenv("PA_ACTIVITYWATCH_URL", fake.url)
    monkeypatch.setenv("PA_ACTIVITYWATCH_AFTER_HOUR", "21")
    src = ActivityWatchSource.from_env()
    assert src is not None and src.client.after_hour == 21


def test_consent_category_is_general() -> None:
    from personal_assistant.security.consent import CATEGORIES
    from personal_assistant.sources import activitywatch

    assert activitywatch.CATEGORY in CATEGORIES and activitywatch.CATEGORY == "general"
