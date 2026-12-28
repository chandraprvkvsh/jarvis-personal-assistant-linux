# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""ActivityWatch -> recovery-gap nudge: opt-in, idempotent, counts only. Uses the fake AW server (ports 29300-29399)."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime

import pytest
from tests.sources_aw.conftest import Fake, afk_event, closed_port
from tests.sources_aw.conftest import fake as fake  # noqa: F401  (fixture)

from personal_assistant.rituals import activity
from personal_assistant.rituals import cli as rituals_cli
from personal_assistant.sources.activitywatch import ActivityWatch, ActivityWatchSource

pytestmark = [pytest.mark.enable_socket, pytest.mark.anyio]
NOW = datetime(2026, 12, 22, 10, 0, tzinfo=UTC)


def src(fake: Fake, now=NOW) -> ActivityWatchSource:
    return ActivityWatchSource(ActivityWatch(fake.url, tz=UTC, after_hour=22, timeout=2.0), now=lambda: now)


def late_nights(fake: Fake) -> None:
    fake.afk_events = [
        afk_event("2026-12-20T20:00:00+00:00", 3 * 3600 + 1800),  # until 23:30
        afk_event("2026-12-21T20:00:00+00:00", 3 * 3600 + 1800),
    ]


def rows(svc):
    return svc.conn.execute("SELECT day,last_hour,count FROM rit_activity ORDER BY day").fetchall()


def test_sync_records_rows_and_is_idempotent(svc, fake):
    late_nights(fake)
    r = activity.sync_recovery(svc, src(fake), NOW)
    assert r["state"] == "ok" and r["recorded"] == 2
    first = [tuple(x) for x in rows(svc)]
    assert first == [("2026-12-20", 23, 210), ("2026-12-21", 23, 210)]
    activity.sync_recovery(svc, src(fake), NOW)
    assert [tuple(x) for x in rows(svc)] == first  # same day twice = one record


def test_recovery_nudge_uses_the_synced_days(svc, fake, clock):
    late_nights(fake)
    svc.settings.update(
        {
            "recovery_enabled": True,
            "recovery_after_hour": 22,
            "recovery_max_days": 2,
            "weekly_review_enabled": False,
        }
    )
    assert svc.recovery.state()["streak"] == 0
    activity.sync_recovery(svc, src(fake), NOW)
    st = svc.recovery.state()
    assert st["streak"] == 2 and st["due"] is True
    (p,) = svc.due_today()
    assert p.kind == "recovery.gap"


def test_window_watcher_is_never_requested(svc, fake):
    late_nights(fake)
    activity.sync_recovery(svc, src(fake), NOW)
    assert fake.window_requests() == []


def test_not_opted_in_does_nothing(svc, monkeypatch):
    for k in ("PA_ACTIVITYWATCH", "PA_ACTIVITYWATCH_URL"):
        monkeypatch.delenv(k, raising=False)
    r = activity.sync_recovery(svc, None, NOW)
    assert r == {"state": "not_configured", "recorded": 0, "message": r["message"]} and rows(svc) == []


def test_down_server_is_a_state_not_an_error(svc):
    s = ActivityWatchSource(
        ActivityWatch(f"http://127.0.0.1:{closed_port()}", tz=UTC, timeout=0.5), now=lambda: NOW
    )
    r = activity.sync_recovery(svc, s, NOW)
    assert r["state"] != "ok" and r["recorded"] == 0 and rows(svc) == []


async def test_daily_refresh_runs_once_per_day_after_success(svc, fake, monkeypatch):
    late_nights(fake)
    monkeypatch.setenv("PA_ACTIVITYWATCH_URL", fake.url)
    monkeypatch.setenv("PA_TIMEZONE", "UTC")
    assert (await activity.refresh_daily(svc, NOW))["state"] == "ok"
    n = len(fake.paths)
    assert (await activity.refresh_daily(svc, NOW))["state"] == "done_today"
    assert len(fake.paths) == n  # no second fetch the same day
    fake.afk_events = []
    nxt = datetime(2026, 12, 23, 10, 0, tzinfo=UTC)
    assert (await activity.refresh_daily(svc, nxt))["state"] in ("ok", "empty")


async def test_failed_refresh_is_retried_not_marked(svc, monkeypatch):
    monkeypatch.setenv("PA_ACTIVITYWATCH_URL", f"http://127.0.0.1:{closed_port()}")
    assert (await activity.refresh_daily(svc, NOW))["state"] != "ok"
    assert svc.conn.execute("SELECT COUNT(*) FROM rit_sent WHERE key LIKE 'aw:%'").fetchone()[0] == 0


async def test_refresh_off_when_not_opted_in(svc, monkeypatch):
    for k in ("PA_ACTIVITYWATCH", "PA_ACTIVITYWATCH_URL"):
        monkeypatch.delenv(k, raising=False)
    assert (await activity.refresh_daily(svc, NOW))["state"] == "not_configured"


def test_doctor_row_states(fake, monkeypatch):
    for k in ("PA_ACTIVITYWATCH", "PA_ACTIVITYWATCH_URL"):
        monkeypatch.delenv(k, raising=False)
    r = activity.doctor_row()
    assert r["name"] == "ActivityWatch" and r["status"] == "ok" and "not configured" in r["detail"]
    late_nights(fake)
    monkeypatch.setenv("PA_ACTIVITYWATCH_URL", fake.url)
    r = activity.doctor_row()
    assert r["status"] == "ok" and "CANARY" not in str(r) and fake.url not in r["detail"]
    monkeypatch.setenv("PA_ACTIVITYWATCH_URL", f"http://127.0.0.1:{closed_port()}")
    assert activity.doctor_row()["status"] == "warn"


def test_cli_from_activitywatch(fake, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PA_TIMEZONE", "UTC")
    monkeypatch.setenv("PA_ACTIVITYWATCH_URL", fake.url)
    now = datetime.now(UTC)
    fake.afk_events = [afk_event((now.replace(hour=0, minute=1)).isoformat(), 60)]
    parser = argparse.ArgumentParser(prog="pa")
    rituals_cli.register(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(["rituals", "activity", "--from-activitywatch", "--days", "3"])
    assert args.func(args) == 0
    assert "ActivityWatch" in capsys.readouterr().out
    args = parser.parse_args(["rituals", "activity"])  # neither a day nor the flag
    assert args.func(args) == 1
