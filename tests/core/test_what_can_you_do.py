# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, no-check-untyped-defs
""" "what can you do" / "help": the real commands, short aloud, whole on screen, the same with guests present."""

import pytest

from personal_assistant.agent import about_me, research_text, websearch
from personal_assistant.agent.assist import daybrief
from personal_assistant.announce import grammar
from personal_assistant.announce.store import load_settings, save_settings

from .helpers import collect
from .test_assist_flows import rt_with, text

pytestmark = pytest.mark.anyio


async def ask(rt, words, source):
    return await collect(rt, words, source=source)


@pytest.mark.parametrize("words", ["help", "what can you do?"])
async def test_voice_is_short_and_the_screen_has_all_even_with_guests(tmp_path, words):
    rt, _ = rt_with(tmp_path)
    save_settings(rt.conn, load_settings(rt.conn).model_copy(update={"privacy_mode": True}), 0)
    evs = await ask(rt, words, "voice")
    deltas = [e.text for e in evs if e.type == "text_delta"]
    assert len(deltas) == 2 and len(deltas[0].split()) <= 45
    assert deltas[1].strip().startswith("[assist.help: ") and "undo that" in deltas[1]
    assert "Investor update" not in text(evs)
    assert evs[-1].type == "turn_done" and not evs[-1].private


async def test_only_what_is_on_is_listed(tmp_path):
    rt, _ = rt_with(tmp_path)
    websearch.set_enabled(rt.conn, False)
    assert '"research' not in text(await ask(rt, "help", "text"))
    websearch.set_enabled(rt.conn, True)
    out = text(await ask(rt, "help", "text"))
    for say in (
        "brief me",
        "remember that",
        "load my about-me file",
        "research",
        "remind me to",
        "undo that",
        "guests are here",
    ):
        assert f'- "{say}' in out


def test_the_listed_words_are_real_commands():
    assert daybrief.asks("brief me") and about_me.asks_load("load my about-me file")
    assert any(r.match("research power banks") for r in research_text._ASKS)
    assert grammar.parse("guests are here").name == "privacy_on"
