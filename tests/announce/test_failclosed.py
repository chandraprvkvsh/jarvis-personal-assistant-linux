# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
"""Review H1/H2: an unknown desktop state fails closed, and free-text lines are names."""

import pytest

from personal_assistant.announce.models import SysState

from .fakes import World, at

pytestmark = pytest.mark.anyio
UNKNOWN = SysState(dnd=None, locked=None, meeting=None, headphones=True)


async def due(tmp_path, state, title="Call Sam about the Acme deal"):
    w = World(tmp_path, at(10, 0, 30))
    w.sys.state = state
    w.remind(1, title, at(10, 0))
    await w.tick()
    return w


@pytest.mark.parametrize(
    "state",
    [SysState(locked=None), SysState(dnd=None), SysState(meeting=None), UNKNOWN],
    ids=["lock", "dnd", "meeting", "all"],
)
async def test_unknown_state_means_no_speech_and_a_generic_notification(tmp_path, state):
    w = await due(tmp_path, state)
    assert w.said == []
    assert [b for _, b, _ in w.notifier.sent] == ["You have a reminder."]  # no title, no names


async def test_the_digest_waits_while_anything_is_unknown(tmp_path):
    w = World(tmp_path, at(10, 0, 30))
    w.sys.state = SysState(dnd=True)
    w.remind(1, "Call mum", at(10, 0))
    await w.tick()
    w.sys.state = SysState(locked=None)
    await w.tick(at(10, 5))
    await w.tick(at(10, 9))
    assert w.said == []
    w.sys.state = SysState()
    await w.tick(at(10, 11))
    assert len(w.said) == 1 and w.said[0].startswith("While you were away")


async def test_a_machine_where_every_probe_fails_never_speaks_names(tmp_path):  # macOS today
    w = await due(tmp_path, SysState(dnd=None, locked=None, meeting=None, headphones=False))
    for m in range(1, 30):
        await w.tick(at(10, m))
    assert w.said == [] and all("Sam" not in b and "Acme" not in b for _, b, _ in w.notifier.sent)


async def test_reminder_titles_are_names_generic_on_speakers_spoken_on_headphones(tmp_path):
    w = await due(tmp_path, SysState(headphones=False))
    assert w.said[0].startswith("You have a reminder.") and "Sam" not in w.said[0]
    w2 = await due(tmp_path / "h", SysState(headphones=True))
    assert "Call Sam about the Acme deal" in w2.said[0]


async def test_time_block_and_routine_and_briefing_lines_are_names_too(tmp_path):
    w = World(tmp_path, at(14, 0, 20))
    w.sys.state = SysState(headphones=False)
    w.mom.blocks = [{"id": 4, "title": "Board prep with Priya", "start_local": "2026-12-10T14:00"}]
    await w.tick()
    assert w.said[0].startswith("A time block is starting.") and "Priya" not in w.said[0]
    w.rt.conn.execute(
        "INSERT INTO briefings(date,generated_utc,summary_json,summary_source,sections_json) VALUES('2026-12-10',?,?,?,?)",
        (int(at(7, 31)), '["Meet Priya about the Acme deal."]', "llm", "{}"),
    )
    w.clock.to(at(15, 0))
    await w.tick()
    from personal_assistant.announce import grammar

    assert await w.svc.handle_intent(grammar.parse("more"), "c1") == "The details are on screen."


@pytest.mark.parametrize(
    ("state", "extra"),
    [(SysState(locked=True), {}), (SysState(meeting=True), {})],
    ids=["locked", "meeting"],
)
async def test_notifications_are_generic_unless_the_screen_is_known_unlocked_without_a_meeting(
    tmp_path, state, extra
):
    # quiet hours with the screen locked: the lock screen must not show the title
    w = World(tmp_path, at(23, 30, 20))
    w.sys.state = SysState(locked=True, headphones=True)
    w.remind(3, "Pay Acme rent", at(23, 30))
    await w.tick()
    assert [b for _, b, _ in w.notifier.sent] == ["You have a reminder."]
    w2 = World(tmp_path / "m", at(10, 0, 30))
    w2.sys.state = SysState(meeting=True, headphones=True)
    w2.remind(3, "Pay Acme rent", at(10, 0))
    await w2.tick()
    assert [b for _, b, _ in w2.notifier.sent] == ["You have a reminder."]
    # known unlocked, no meeting, quiet hours: the text may show
    w3 = World(tmp_path / "u", at(23, 30, 20))
    w3.remind(3, "Pay Acme rent", at(23, 30))
    await w3.tick()
    assert "Pay Acme rent" in w3.notifier.sent[0][1]


async def test_desktop_state_is_not_probed_when_nothing_is_pending_and_is_cached_30s(tmp_path):
    w = World(tmp_path, at(10, 0))
    await w.tick()
    await w.tick(at(10, 1))
    assert w.sys.calls == 0
    w.remind(1, "x", at(10, 2))
    await w.tick(at(10, 2, 5))
    assert w.sys.calls == 1
    w.remind(2, "y", at(10, 2, 10))
    await w.tick(at(10, 2, 20))  # inside 30 s: cached
    assert w.sys.calls == 1
