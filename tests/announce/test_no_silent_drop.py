# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
"""A due reminder whose notification failed is not marked as told: it is retried until it is shown or spoken."""

from dataclasses import replace

import pytest

from .fakes import World, at

pytestmark = pytest.mark.anyio
KEY = f"momentum.reminder:5:{int(at(10, 0))}"


@pytest.mark.parametrize(
    "state",
    [{"meeting": True}, {"dnd": None}, {"locked": None}],  # rules 8, 6, 7: notification only, no speech
)
async def test_failed_notification_is_retried_until_shown(tmp_path, state):
    w = World(tmp_path, at(10, 0, 30))
    w.sys.state = replace(w.sys.state, **state)
    w.notifier.ok = False
    w.remind(5, "Change the water filter", at(10, 0))
    await w.tick()
    assert w.row(KEY).state == "queued" and w.row(KEY).deliveries == 0
    assert w.svc.announced_reminders() == []
    await w.tick(at(10, 1, 30))
    w.notifier.ok = True
    await w.tick(at(10, 2, 30))
    assert len(w.notifier.sent) == 1
    assert (w.row(KEY).state, w.row(KEY).channel) == ("notified", "notification")
    await w.tick(at(10, 3, 30))
    assert len(w.notifier.sent) == 1 and not w.said


async def test_quiet_hours_failed_notification_is_retried_and_stays_for_the_digest(tmp_path):
    w = World(tmp_path, at(23, 0, 30))
    w.notifier.ok = False
    w.remind(5, "Change the water filter", at(23, 0))
    await w.tick()
    w.notifier.ok = True
    await w.tick(at(23, 1, 30))
    await w.tick(at(23, 2, 30))
    row = w.row(f"momentum.reminder:5:{int(at(23, 0))}")
    assert len(w.notifier.sent) == 1 and (row.state, row.channel) == ("queued", "notification")


class Notifier:
    """Shows (records) every message and reports `result`: False and None are the reports that must not repeat it."""

    def __init__(self, result):
        self.result = result
        self.shown: list[str] = []

    def notify(self, title, body, *, urgency="normal"):
        self.shown.append(body)
        return self.result


def meeting_world(tmp_path, result):
    """A reminder due in a meeting (rule 8: a notification only) with a notifier that reports `result`."""
    w = World(tmp_path, at(10, 0, 30))
    w.sys.state = replace(w.sys.state, meeting=True)
    w.svc.notifier = Notifier(result)
    w.remind(5, "Change the water filter", at(10, 0))
    return w


async def test_a_notifier_that_shows_but_reports_failure_repeats_a_bounded_number_of_times(tmp_path):
    w = meeting_world(tmp_path, False)
    times = []
    for minute in range(180):
        before = len(w.svc.notifier.shown)
        await w.tick(at(10, 0, 30) + 60 * minute)
        assert len(w.svc.notifier.shown) - before <= 1  # never twice in one tick
        if len(w.svc.notifier.shown) > before:
            times.append(minute)
    assert times == [0, 1, 2, 7, 22, 82]
    assert w.row(KEY).state == "queued"  # not lost: the digest still reads it


async def test_an_unknown_result_is_never_sent_again(tmp_path):
    w = meeting_world(tmp_path, None)
    for minute in range(20):
        await w.tick(at(10, 0, 30) + 60 * minute)
    assert len(w.svc.notifier.shown) == 1
    assert (w.row(KEY).state, w.row(KEY).deliveries) == ("queued", 0)


async def test_the_retry_waits_for_do_not_disturb_to_end(tmp_path):
    w = meeting_world(tmp_path, False)
    await w.tick()
    w.svc.notifier = Notifier(True)
    w.sys.state = replace(w.sys.state, meeting=False, dnd=True)
    await w.tick(at(10, 2))
    w.sys.state = replace(w.sys.state, dnd=False)
    w.svc.state.set_dnd_until(at(10, 5), at(10, 2))
    await w.tick(at(10, 4))
    assert w.svc.notifier.shown == [] and w.row(KEY).state == "queued" and not w.said
    await w.tick(at(10, 6))
    assert len(w.svc.notifier.shown) == 1 and w.row(KEY).state == "notified"


async def test_the_retry_respects_a_muted_and_a_disabled_kind(tmp_path):
    w = meeting_world(tmp_path, False)
    await w.tick()
    w.svc.notifier = Notifier(True)
    w.svc.update_settings({"kinds": {"reminder.due": False}})
    await w.tick(at(10, 2))
    assert w.svc.notifier.shown == [] and w.row(KEY).state == "queued"
    w.svc.update_settings({"kinds": {"reminder.due": True}})
    w.svc.state.mute_kind("reminder.due", at(23, 0), at(10, 2))
    await w.tick(at(10, 4))
    assert w.svc.notifier.shown == [] and w.row(KEY).state == "muted"


@pytest.mark.parametrize("privacy", [True, False])
async def test_the_retry_hides_the_text_in_privacy_mode(tmp_path, privacy):
    w = meeting_world(tmp_path, False)
    await w.tick()
    w.svc.notifier = Notifier(True)
    w.sys.state = replace(w.sys.state, meeting=False)
    w.svc.update_settings({"privacy_mode": privacy})
    await w.tick(at(10, 2))
    (body,) = w.svc.notifier.shown
    assert ("water filter" in body) is not privacy


@pytest.mark.parametrize(("result", "most"), [(False, 6), (None, 1)])
async def test_a_failing_health_notification_is_bounded_and_never_spoken(tmp_path, result, most):
    w = World(tmp_path, at(10, 0))
    w.vit.body = {"notifications": [], "due_reminders": [{"title": "x"}], "proposals_pending": 0}
    w.svc.update_settings({"kinds": {"health.nudge": True}})
    w.svc.notifier = Notifier(result)
    for minute in range(180):
        await w.tick(at(10, 0) + 60 * minute)
    assert 1 <= len(w.svc.notifier.shown) <= most and not w.said


@pytest.mark.parametrize(("result", "calls"), [(False, 2), (None, 1)])
async def test_failed_digest_notification_keeps_the_reminder_queued(tmp_path, result, calls):
    w = World(tmp_path, at(10, 0, 30))
    w.sys.state = replace(w.sys.state, locked=True)
    w.remind(5, "Change the water filter", at(10, 0))
    await w.tick()
    reason = w.row(KEY).reason
    assert w.row(KEY).state == "queued" and reason == "screen locked"
    w.sys.state = replace(w.sys.state, locked=False)
    w.svc.state.record_spoken(at(10, 5))  # over the speech budget (rule 10): the digest is a notification
    w.svc.notifier = Notifier(result)
    await w.tick(at(10, 5, 30))
    assert len(w.svc.notifier.shown) == 1, "the digest notification was tried, and nothing else"
    await w.tick(at(10, 6, 30))
    assert len(w.svc.notifier.shown) == calls
    assert not any("water filter" in body for body in w.svc.notifier.shown), "never one by one"
    row = w.row(KEY)
    assert (row.state, row.deliveries, row.reason) == ("queued", 0, reason) and not w.said
