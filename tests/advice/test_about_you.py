"""The About-you profile set by voice/text, shown back, and used in the model's context."""

from __future__ import annotations

import pytest

from .advice_helpers import make_adv_rt, reply, say

pytestmark = pytest.mark.anyio


async def test_call_me_sets_the_name_and_the_model_sees_it(tmp_path):
    rt, m = make_adv_rt(tmp_path, "Start with the deck [c1].")
    out = reply(await say(rt, "call me Asha"))
    assert "Asha" in out and m.calls == 0  # a local settings write: no model call
    assert rt.settings.get_sync().about.name == "Asha"
    out = reply(await say(rt, "my work day starts at 9"))
    assert "09:00" in out and rt.settings.get_sync().about.work_start == "09:00"
    profile = reply(await say(rt, "what's my profile?"))
    assert "Asha" in profile and "09:00" in profile
    await say(rt, "should I do the deck or the pull requests first?")
    assert m.calls == 1
    assert "About the owner (their own settings):" in m.prompt_text() and "Asha" in m.prompt_text()


def test_what_do_you_know_about_me_stays_a_memory_question():
    from personal_assistant.agent.quality.about_you import asks_profile

    assert not asks_profile("what do you know about me?")
    assert asks_profile("what's my profile?") and asks_profile("what do you call me")


async def test_without_general_consent_the_profile_stays_out_of_the_prompt(tmp_path):
    rt, m = make_adv_rt(tmp_path, "Start with the deck [c1].", setup=("startup",))
    await say(rt, "call me Asha")
    await say(rt, "should I do the deck or the pull requests first?")
    assert m.calls == 1
    prompt = m.prompt_text()
    # the profile line, the user's own "call me Asha" turn and the reply to it all follow general consent
    assert "About the owner" not in prompt and "Asha" not in prompt


async def test_the_name_write_can_be_undone_to_the_previous_value(tmp_path):
    import uuid

    rt, _m = make_adv_rt(tmp_path, "Okay [c1].")
    await say(rt, "call me Asha")
    await say(rt, "call me Sam")
    assert rt.settings.get_sync().about.name == "Sam"
    rows = rt.assistant.conn.execute(
        "SELECT id FROM actions WHERE tool='profile.set_about' ORDER BY created_utc DESC, rowid DESC"
    ).fetchall()
    assert len(rows) == 2
    await rt.services.actions.undo(uuid.UUID(rows[0]["id"]))
    assert rt.settings.get_sync().about.name == "Asha"
    await rt.services.actions.undo(uuid.UUID(rows[1]["id"]))
    assert rt.settings.get_sync().about.name == ""


async def test_a_stored_time_zone_drives_the_clock_and_undo_restores_it(tmp_path):
    import uuid

    from personal_assistant.config import user_tz

    rt, _m = make_adv_rt(tmp_path, "Okay [c1].")
    before = str(user_tz())  # PA_TIMEZONE or the default
    out = reply(await say(rt, "my time zone is America/New_York"))
    assert "America/New_York" in out and str(user_tz()) == "America/New_York"
    row = rt.assistant.conn.execute("SELECT id FROM actions WHERE tool='profile.set_about'").fetchone()
    await rt.services.actions.undo(uuid.UUID(row["id"]))
    assert str(user_tz()) == before


def test_an_unknown_zone_never_reaches_the_clock():
    from personal_assistant.config import set_profile_tz, user_tz

    before = str(user_tz())
    set_profile_tz("Mars/Olympus")
    assert str(user_tz()) == before
