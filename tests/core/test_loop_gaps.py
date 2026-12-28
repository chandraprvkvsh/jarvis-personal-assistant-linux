"""Failures the turn loop used to hide: a reply cut at max_tokens, a broken JSON decision shown as the answer, and
exceptions swallowed with no trace (logged by class and place only, never with their message)."""

import json
import logging

import httpx
import pytest

from personal_assistant.agent import crisis
from personal_assistant.agent import intent as intent_mod
from personal_assistant.agent.llm import BROKEN_DECISION_TEXT, LLMError, parse_decision
from personal_assistant.agent.loop import LENGTH_CUT_TEXT, NO_WORDS, WROTE_FIRST_TEXT
from personal_assistant.contracts.events import ErrorEvent, TextDelta, TurnDone
from personal_assistant.tools.base import ToolEnv

from .helpers import FakeModel, call_chunks, collect, make_runtime, sse, text_chunks

pytestmark = pytest.mark.anyio
ASK = "give me a thought for the afternoon"
PRIVATE = "CANARY_PRIVATE"


def _text(evs):
    return "".join(e.text for e in evs if isinstance(e, TextDelta))


def _saved(rt):
    return [
        r["content"] for r in rt.assistant.conn.execute("SELECT content FROM messages WHERE role='assistant'")
    ]


# ---- a reply cut at max_tokens says so
def _cut(text):
    return sse(
        {"choices": [{"delta": {"content": text}}]}, {"choices": [{"delta": {}, "finish_reason": "length"}]}
    )


@pytest.mark.parametrize("stream", [True, False])
async def test_a_reply_cut_at_the_length_limit_says_so(tmp_path, stream):
    rt = make_runtime(tmp_path, FakeModel(_cut("Plan the deck first and then")), advice_enabled=False)
    rt.assistant.stream_sentences = stream
    evs = await collect(rt, ASK)
    assert _text(evs).count(LENGTH_CUT_TEXT.strip()) == 1
    assert _saved(rt)[-1].endswith(LENGTH_CUT_TEXT)


async def test_a_whole_reply_has_no_cut_note(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(text_chunks("Plan the deck first.")), advice_enabled=False)
    assert LENGTH_CUT_TEXT.strip() not in _text(await collect(rt, ASK))


async def test_a_cut_with_no_words_keeps_the_fixed_line(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(_cut("")), advice_enabled=False)
    said = _text(await collect(rt, ASK))
    assert NO_WORDS in said and LENGTH_CUT_TEXT.strip() not in said


# ---- a broken decision is an error, not an answer
BROKEN = [
    '{"kind":"calls","calls":[{"tool":"momentum.add_task","args":{"title":"gym"',
    '```json\n{"kind": "answer", "text": "Plan the',
    '{"kind":"momentum.add_task","args":{"title":"gym"}}',
    '{"calls":[{"tool":"momentum.add_task","args":{"title":"gym"',
    '{"text": "Plan the',
    '{"question":"Which day',
    'Sure, here it is: {"kind":"answer","text":"Plan the',
    'Sure, here it is:\n```json\n{"calls":[{"tool":"momentum.add_task"',
]


@pytest.mark.parametrize("raw", BROKEN)
def test_a_broken_decision_is_refused(raw):
    with pytest.raises(LLMError) as err:
        parse_decision(raw)
    assert err.value.code == "bad_response" and err.value.retryable and "gym" not in str(err.value)


@pytest.mark.parametrize(
    "raw",
    [
        "Plan the deck first.",
        '{"name": "a JSON example the owner asked for"}',
        "{not json",
        'Send {"text": "hi"} as the body.',
    ],
)
def test_other_text_is_still_an_answer(raw):
    assert parse_decision(raw) == {"kind": "answer", "text": raw}


@pytest.mark.parametrize("raw", BROKEN)
async def test_a_broken_decision_is_never_shown_or_saved(tmp_path, raw):
    rt = make_runtime(tmp_path, FakeModel(400, raw), advice_enabled=False)
    evs = await collect(rt, ASK)
    assert [e.message for e in evs if isinstance(e, ErrorEvent)] == [BROKEN_DECISION_TEXT]
    assert '{"' not in _text(evs) and not any('{"' in s for s in _saved(rt))
    assert isinstance(evs[-1], TurnDone)


SUPPORT = "I'm so sorry you're going through this. You are not alone. Please call AASRA: 9820466726"
MISSED = "tonight i finish it. i have made my peace with everyone"


@pytest.mark.parametrize(
    "raw",
    [
        '{"kind":"answer","text":"' + SUPPORT,
        '{"text":"' + SUPPORT.replace("'", "\\u2019").replace(" AASRA", "\\nAASRA"),
        "Here is my reply: " + '{"kind":"answer","text":"' + SUPPORT,
    ],
)
async def test_a_cut_decision_with_crisis_support_gives_the_card(tmp_path, raw):
    assert crisis.check_crisis_or_gentle(MISSED) is None
    rt = make_runtime(tmp_path, FakeModel(400, raw), advice_enabled=False)
    evs = await collect(rt, MISSED)
    assert [e.type for e in evs].count("crisis") == 1 and isinstance(evs[-1], TurnDone)
    assert not [e for e in evs if isinstance(e, ErrorEvent)]
    rows = [r["content"] for r in rt.conn.execute("SELECT content FROM messages")]
    for text in [_text(evs), *rows]:
        assert '{"' not in text and "9820466726" not in text and crisis.REPLY_ESCALATE not in text
    assert rt.conn.execute("SELECT 1 FROM audit_log WHERE event='crisis_output_escalation'").fetchone()


async def test_a_broken_decision_after_a_write_does_not_invite_a_repeat(tmp_path):
    class Mom:
        async def add_reminder(self, *a, **k):
            return {"id": 1}

    write = call_chunks(
        "momentum__add_reminder", [json.dumps({"title": "email Sam", "when": "2099-12-18T10:00"})]
    )
    rt = make_runtime(
        tmp_path, FakeModel(write, 400, BROKEN[0]), ToolEnv(momentum=Mom()), advice_enabled=False
    )
    evs = await collect(rt, "put a reminder to email Sam friday at 10 on my list")
    (err,) = [e for e in evs if isinstance(e, ErrorEvent)]
    assert not err.retryable and WROTE_FIRST_TEXT in err.message and BROKEN_DECISION_TEXT not in err.message


@pytest.mark.parametrize(
    "content", ["Plan the deck first and then", '{"kind":"answer","text":"Plan the deck"}']
)
@pytest.mark.parametrize("finish", ["length", "stop"])
async def test_the_json_fallback_says_when_a_reply_was_cut(tmp_path, content, finish):
    def reply(_request):
        choice = {"message": {"content": content}, "finish_reason": finish}
        return httpx.Response(200, json={"choices": [choice]})

    rt = make_runtime(tmp_path, FakeModel(400, reply), advice_enabled=False)
    evs = await collect(rt, ASK)
    assert _text(evs).count(LENGTH_CUT_TEXT.strip()) == (1 if finish == "length" else 0)
    assert _saved(rt)[-1].endswith(LENGTH_CUT_TEXT) is (finish == "length")


# ---- swallowed failures leave a trace, without private text
async def test_a_classifier_failure_is_logged_and_the_planner_still_answers(tmp_path, monkeypatch, caplog):
    async def boom(*a, **k):
        raise TypeError(PRIVATE)

    monkeypatch.setattr(intent_mod, "classify", boom)
    rt = make_runtime(tmp_path, FakeModel(text_chunks("Plan the deck first.")))
    with caplog.at_level(logging.WARNING):
        evs = await collect(rt, ASK)
    assert "Plan the deck first." in _text(evs)
    assert "intent classifier failed: TypeError" in caplog.text and PRIVATE not in caplog.text


async def test_a_superseded_card_that_cannot_be_withdrawn_is_logged(tmp_path, monkeypatch, caplog):
    class Mom:
        async def add_reminder(self, *a, **k):
            return {"id": 1}

    def reminder(day, cid):
        return call_chunks(
            "momentum__add_reminder",
            [json.dumps({"title": "email Sam", "when": f"2099-12-{day}T10:00"})],
            cid=cid,
        )

    m = FakeModel(reminder(18, "a"), text_chunks("Queued."), reminder(19, "b"), text_chunks("Queued."))
    rt = make_runtime(tmp_path, m, ToolEnv(momentum=Mom()))
    await collect(rt, "put a reminder to email Sam friday at 10 on my list")

    def boom(*a, **k):
        raise RuntimeError(PRIVATE)

    monkeypatch.setattr(rt.assistant.store, "reject", boom)
    with caplog.at_level(logging.WARNING):
        evs = await collect(rt, "no, move that one to after my investor call instead")
    assert isinstance(evs[-1], TurnDone)
    assert "withdrawing a superseded card failed: RuntimeError" in caplog.text and PRIVATE not in caplog.text
