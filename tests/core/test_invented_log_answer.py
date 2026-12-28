""" "is hafte kitni baar pranayam kiya" got "This week: 2 days with Pranayama.
The last Pranayama was Friday. That total comes from your Life Log." with no tool call in the turn:
an invented count with an invented source. Two rules close it:

1. a Hinglish question about the user's own past ("kitni baar ... kiya", "kitna soya", "kab ... gaya") needs a lookup
   like its English form does, so a first answer with no tool call is sent back and a second one with figures is not shown;
2. a reply that names the Life Log as its source in a turn where no life-log tool ran is never shown, whatever was asked.
"""

import pytest

from personal_assistant.agent.loop import LIFE_LOG_NOT_READ, NO_LOOKUP, cites_life_log, wants_lookup

from .helpers import FakeModel, collect, make_runtime, text_chunks, types

pytestmark = pytest.mark.anyio
INVENTED = (
    "This week: 2 days with Pranayama.\n\nThe last Pranayama was Friday, December 18, 2026.\n\n"
    "That total comes from your Life Log."
)


def said(evs):
    return "".join(e.text for e in evs if e.type == "text_delta")


@pytest.mark.parametrize(
    "req",
    [
        "is hafte kitni baar pranayam kiya",
        "kal raat kitna soya",
        "pichhle hafte kitne din gym gaya",
        "aaj kitna kharch hua",
        "last baar kab doctor ke paas gaya tha",
    ],
)
def test_a_hinglish_question_about_my_own_past_needs_a_lookup(req):
    assert wants_lookup(req)


@pytest.mark.parametrize(
    "req",
    [
        "India ki population kitni hai",  # general knowledge
        "Sachin ne kitne run banaye",  # someone else
        "aadha ghanta pranayam kiya",  # a statement, nothing asked
        "kitna accha din tha",  # an exclamation: no past act of mine
    ],
)
def test_other_hinglish_sentences_do_not(req):
    assert not wants_lookup(req)


def test_citing_the_life_log():
    assert cites_life_log(INVENTED)
    assert cites_life_log("According to your life log you ran twice.")
    assert cites_life_log("Your Life Log shows 3 coffees today.")
    assert not cites_life_log("I can recall your life log when you ask.")  # what it can do, no figure cited
    assert not cites_life_log("Say it again and I will add it to your Life Log.")


async def test_an_invented_count_with_an_invented_source_is_never_shown(tmp_path):
    m = FakeModel(text_chunks(INVENTED), text_chunks(INVENTED))
    rt = make_runtime(tmp_path, m)
    rt.assistant.quality_hooks = False
    evs = await collect(rt, "is hafte kitni baar pranayam kiya")
    out = said(evs)
    assert "Pranayama" not in out and "December 18" not in out and "Life Log" not in out, out
    assert out.strip().endswith(NO_LOOKUP) and "tool_started" not in types(evs)
    stored = rt.conn.execute(
        "SELECT content FROM messages WHERE role='assistant' ORDER BY id DESC LIMIT 1"
    ).fetchone()[0]
    assert "Pranayama" not in stored


async def test_a_reply_citing_the_life_log_with_no_life_log_call_is_replaced_whatever_was_asked(tmp_path):
    m = FakeModel(text_chunks("You did well. Your Life Log shows 3 runs."))
    rt = make_runtime(tmp_path, m)
    rt.assistant.quality_hooks = False
    rt.assistant.stream_sentences = False  # the whole reply is held: it is never shown
    evs = await collect(rt, "tell me something nice about my week")
    out = said(evs)
    assert "3 runs" not in out and out.strip().endswith(NO_LOOKUP), out


async def test_when_the_sentences_were_already_streamed_the_reply_corrects_itself(tmp_path):
    m = FakeModel(text_chunks("You did well. Your Life Log shows 3 runs."))
    rt = make_runtime(tmp_path, m)
    rt.assistant.quality_hooks = False
    rt.assistant.stream_sentences = True
    evs = await collect(rt, "tell me something nice about my week")
    out = said(evs)
    assert out.strip().endswith(LIFE_LOG_NOT_READ), out
    stored = rt.conn.execute(
        "SELECT content FROM messages WHERE role='assistant' ORDER BY id DESC LIMIT 1"
    ).fetchone()[0]
    assert LIFE_LOG_NOT_READ in stored
