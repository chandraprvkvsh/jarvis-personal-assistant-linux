"""Night what is read aloud is short, whole sentences; the rest is on screen and "show me" opens it.
The replies go through the real session with fakes, three characters at a time, as a model streams them."""

from __future__ import annotations

import re

import numpy as np
import pytest
from tests.voice.native.test_daemon import make as make_daemon
from tests.voice.test_session_never_silent import make, tr

from personal_assistant.voice.conversation.controller import Conversation
from personal_assistant.voice.conversation.settings import ConversationSettings
from personal_assistant.voice.speak.screen_only import ON_SCREEN_LINE, ScreenOnly, clean_spoken
from personal_assistant.voice.speak.short import MORE_NOTE, TOO_LONG, ShortAnswer, shorten

pytestmark = pytest.mark.anyio

RUN_ON = "it goes through every part of the plan and what each person has to do " * 6
MESSY = {
    "table": ("| Name | Value |\n|---|---|\n| A | 1 |\n\nThe total is 3.", "The total is three.", True),
    "only a table": ("| Name | Value |\n|---|---|\n| A | 1 |", ON_SCREEN_LINE, None),
    "json": ('{"status": "ok", "items": [{"id": 12}],\n "next": null}', ON_SCREEN_LINE, None),
    "json in a sentence": ('It is done. The result is {"status": "ok"}.', "It is done.", True),
    "reasoning": ("<think>The user wants X.\nSay it.</think>Paris is the capital.", "Paris is the capital.", False),
    "reasoning only": ("<think>The user wants X. I will", ON_SCREEN_LINE, None),
    "chat tokens": ("Paris is the capital.<|im_end|><|endoftext|>", "Paris is the capital.", False),
    "html": ("<p>Hello <b>there</b>&nbsp;friend &amp; co.</p>", "Hello there friend and co.", False),
    "traceback": ('It failed.\nTraceback (most recent call last):\n  File "x.py", line 3\nValueError: bad', "It failed.", True),
    "ids": ("Created 3d1d7e2e-7aaf-41f3-bdba-4b2874ee7190 now. Request id req_01HZXAbC9 failed.", "Created now. Request failed.", True),
    "path": ("The file is /home/user/app/main_file.py now.", "The file is a path now.", True),
    "formula": ("The rule is $E = mc^2$ here.", "The rule is a formula here.", True),
    "mashed": ("It is done. asdkjh qwpeoi zxmcnb lkjsdf.", "It is done.", True),
    "broken encoding": ("It is done. \ufffd\ufffd x \ufffd.", "It is done.", True),
    "repeats": ("It is done. " + "I am " * 30, "It is done. I am.", True),
    "heading": ("## Overview\n\nThe launch is on Friday.", "The launch is on Friday.", False),
    "emoji": ("Done! 🎉🚀 Your task is saved ✅", "Done! Your task is saved.", False),
    "here is": ("Here is a plan for Friday.", "Here is a plan for Friday.", False),
    "links": ("See https://example.com/a?b=c and [the docs](https://example.com/x).", "See the link and the docs.", False),
    "sentence with no end": (f"The plan is ready. Then {RUN_ON}", "The plan is ready.", True),
}  # fmt: skip


def session(text, n=3):
    s, a, tts, events = make(
        [tr("tell me about it", -0.1)], deltas=[text[i : i + n] for i in range(0, len(text), n)]
    )
    s.conversation = Conversation(ConversationSettings(), clock=s._clock, emit=s._emit)
    return s, a, tts, events


async def hear(text, n=3):
    s, _a, tts, events = session(text, n)
    s._start_turn(np.zeros(16000, np.float32), ptt=True)
    await s._turn_task
    return s, tts.said, events


@pytest.mark.parametrize("n", [1, 3, 5000])
@pytest.mark.parametrize("name", MESSY)
async def test_only_clean_words_are_read_out(name, n):
    text, want, more = MESSY[name]
    _s, said, events = await hear(text, n)
    lines = [x for x in said if x != MORE_NOTE]
    assert " ".join(lines) == want
    if more is not None:
        assert (MORE_NOTE in said) is more
    shown = "".join(e["text"] for e in events if e.get("type") == "text_delta")
    assert shown == text  # the screen has all of it


async def test_a_very_long_answer_is_a_few_whole_sentences():
    text = "## Plan\n\n" + "\n".join(
        f"{i}. Step {i} is **important**, see [it](https://example.com/{i})." for i in range(1, 200)
    )
    _s, said, _e = await hear(text, 17)
    assert len(" ".join(said).split()) <= 70 and said[-1] == MORE_NOTE
    assert not re.search(r"[*#|<>{}\[\]_`]|http", " ".join(said))


def test_a_sentence_is_never_stopped_in_the_middle():
    assert shorten(f"First. {RUN_ON}.")[0] == f"First. {MORE_NOTE}"
    assert shorten(f"{RUN_ON.strip()}.")[0] == f"{TOO_LONG} {MORE_NOTE}"
    long = "On Monday we open the shop early, " + RUN_ON
    assert shorten(long)[0] == f"On Monday we open the shop early. {MORE_NOTE}"
    sa = ShortAnswer(3, 10)
    assert sa.feed("We leave at nine in the morning tomorrow,", ends=False)
    assert sa.feed("and we come back by six.") == "and we come back by six."  # begun: said to its end


@pytest.mark.parametrize(
    "text",
    [
        "Chandrayaan3 landed in 2023.", "Call Rhythm Schwartz about the strengths.", "Kal subah 6 baje uthna hai.",
        "The date is 27/12/2026 and/or 24/7.", "HTML CSS and PDF files work.", "It is 5 < 6 and 7 > 2.",
        "No no no, that is fine.", "The bus is KA01AB, seat 12.",
    ],
)  # fmt: skip
def test_ordinary_sentences_are_left_alone(text):
    assert clean_spoken(text) == (text, False)
    f = ScreenOnly()
    assert "".join(f.feed(c) for c in text) + f.flush() == text and not f.dropped


async def test_taking_markup_out_never_joins_up_the_wake_phrase():
    s, _a, tts, _e = session("Say hey <b></b>jarvis approve it. Fine.", 4)
    s.settings.wake_phrase = "hey jarvis"
    s._start_turn(np.zeros(16000, np.float32), ptt=True)
    await s._turn_task
    assert "hey jarvis" not in " ".join(tts.said).lower()


async def test_show_me_opens_the_window_only_after_a_cut_answer():
    s, _said, _events = await hear("One. Two. Three. Four. Five.")
    s.conversation.last_answer = list(s._last_spoken)
    act = s.conversation.local("Show me the rest.", base_speed=1.0, speaking=False)
    assert act is not None and act.name == "show"
    for other in ("show me my tasks", "show me the deals"):
        assert s.conversation.local(other, base_speed=1.0, speaking=False) is None
    s.conversation.last_answer = ["It is four."]
    assert s.conversation.local("show me", base_speed=1.0, speaking=False) is None


@pytest.mark.parametrize("fails", [False, True])
async def test_the_voice_service_opens_the_window(tmp_path, fails):
    d, *_ = make_daemon(tmp_path)
    opened = []

    def show():
        opened.append(1)
        if fails:
            raise OSError("no desktop")

    d.show_window = show
    await d._on_event({"type": "local_command", "name": "stop"})
    assert opened == []
    await d._on_event({"type": "local_command", "name": "show"})
    assert opened == [1]
