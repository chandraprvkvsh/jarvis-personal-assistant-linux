"""LLM client gaps: a connection dropped mid-answer, malformed chunks, errors inside a stream, cut or unreadable JSON
decisions, a full context, a model that is still loading, and callers that must not use half an answer."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import pytest

from personal_assistant.agent import crisis, summary
from personal_assistant.agent.llm import CUT_OFF_TEXT, LENGTH_TEXT, LLMClient, LLMError
from personal_assistant.agent.routing.model import make_model_fn
from personal_assistant.agent.summary import Summarizer
from personal_assistant.config import LLMConfig

from .helpers import FakeModel, collect, make_runtime, sse, text_chunks

pytestmark = pytest.mark.anyio
MSGS = [{"role": "user", "content": "hi"}]


class Dropping(httpx.AsyncByteStream):
    """Sends its parts, then the connection fails."""

    def __init__(self, exc: Exception, *parts: bytes) -> None:
        self.exc, self.parts = exc, parts

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for p in self.parts:
            yield p
        raise self.exc


def client(answer: Callable[[], httpx.Response]) -> LLMClient:
    cfg = LLMConfig(base_url="http://127.0.0.1:1/v1", api_key="k", model="m", source="env")
    return LLMClient(cfg, transport=httpx.MockTransport(lambda _req: answer()))


def chunk(finish: str | None = None, **delta: Any) -> bytes:
    return b"data: " + json.dumps({"choices": [{"delta": delta, "finish_reason": finish}]}).encode() + b"\n\n"


async def run(llm: LLMClient) -> list[tuple[str, Any]]:
    return [item async for item in llm.stream(MSGS, [])]


def decision(content: Any, finish: str = "stop") -> LLMClient:
    body = {"choices": [{"message": {"content": content}, "finish_reason": finish}]}
    return client(lambda: httpx.Response(200, json=body))


DROPS = [httpx.ReadError("reset"), httpx.RemoteProtocolError("peer closed connection")]


@pytest.mark.parametrize("exc", DROPS)
async def test_a_drop_mid_answer_keeps_the_text_marks_it_and_drops_calls(exc: Exception) -> None:
    call = chunk(tool_calls=[{"index": 0, "id": "c", "function": {"name": "x", "arguments": "{}"}}])
    items = await run(
        client(lambda: httpx.Response(200, stream=Dropping(exc, chunk(content="Plan: "), call)))
    )
    assert "".join(v for k, v in items if k == "text") == "Plan: " + CUT_OFF_TEXT
    assert items[-1][1]["finish_reason"] == "cut_off" and items[-1][1]["tool_calls"] == []


@pytest.mark.parametrize("exc", DROPS)
async def test_a_drop_before_any_answer_is_still_unreachable(exc: Exception) -> None:
    llm = client(lambda: httpx.Response(200, stream=Dropping(exc)))
    with pytest.raises(LLMError) as e:
        await run(llm)
    assert e.value.code == "unreachable" and e.value.retryable and llm.last_ok is False


async def test_a_drop_after_the_answer_finished_changes_nothing() -> None:
    parts = (chunk(content="All of it."), chunk("stop"))
    items = await run(client(lambda: httpx.Response(200, stream=Dropping(httpx.ReadError("x"), *parts))))
    assert items[-1][1]["text"] == "All of it." and items[-1][1]["finish_reason"] == "stop"


async def test_a_read_timeout_mid_answer_is_still_a_timeout() -> None:
    stream = Dropping(httpx.ReadTimeout("slow"), chunk(content="Plan"))
    with pytest.raises(LLMError) as e:
        await run(client(lambda: httpx.Response(200, stream=stream)))
    assert e.value.code == "timeout"


@pytest.mark.parametrize(
    "bad",
    [
        [],
        "x",
        None,
        {"choices": "x"},
        {"choices": [None, {"delta": "x"}, {"delta": {"content": 5, "tool_calls": [None]}}]},
    ],
)
async def test_malformed_chunks_are_skipped(bad: Any) -> None:
    body = b"data: " + json.dumps(bad).encode() + b"\n\n" + text_chunks("Hello")
    items = await run(client(lambda: httpx.Response(200, content=body)))
    assert items[-1][1]["text"] == "Hello"


async def test_a_null_tool_index_is_the_first_call() -> None:
    fn = {"name": "x", "arguments": "{}"}
    body = sse({"choices": [{"delta": {"tool_calls": [{"index": None, "id": "c", "function": fn}]}}]})
    items = await run(client(lambda: httpx.Response(200, content=body)))
    assert items[-1][1]["tool_calls"] == [{"id": "c", **fn}]


async def test_an_error_inside_the_stream_is_said_without_the_servers_words() -> None:
    body = sse({"error": {"message": "secret internals"}})
    llm = client(lambda: httpx.Response(200, content=body))
    with pytest.raises(LLMError) as e:
        await run(llm)
    assert e.value.code == "server_error" and e.value.retryable and "secret" not in str(e.value)
    assert llm.last_ok is False


async def test_an_error_after_some_text_is_a_cut_off_answer() -> None:
    body = chunk(content="Half") + sse({"error": {"message": "x"}})
    items = await run(client(lambda: httpx.Response(200, content=body)))
    assert items[-1][1]["text"] == "Half" + CUT_OFF_TEXT and items[-1][1]["finish_reason"] == "cut_off"


async def test_a_full_context_and_a_loading_model_have_their_own_plain_words() -> None:
    full = {"error": {"message": "This model's maximum context length is 8192 tokens. PROMPT"}}
    for call in (lambda c: run(c), lambda c: c.decide(MSGS)):
        with pytest.raises(LLMError) as e:
            await call(client(lambda: httpx.Response(400, json=full)))
        assert e.value.code == "too_long" and "too much text" in str(e.value) and "PROMPT" not in str(e.value)
        with pytest.raises(LLMError) as e:
            await call(client(lambda: httpx.Response(503, json={"error": {"message": "Loading model"}})))
        assert e.value.code == "server_error" and e.value.retryable and "still loading" in str(e.value)


async def test_other_400s_still_step_down() -> None:
    with pytest.raises(LLMError) as e:
        await run(
            client(lambda: httpx.Response(400, json={"error": "tools: model loaded without a template"}))
        )
    assert e.value.code == "unsupported"


@pytest.mark.parametrize(
    "content", ['{"kind":"answer","text":"Your appoi', '```json\n{"kind": "ans', "", None]
)
async def test_a_cut_json_decision_is_an_error_not_an_answer(content: Any) -> None:
    with pytest.raises(LLMError) as e:
        await decision(content, "length").decide(MSGS)
    assert e.value.code == "bad_response" and e.value.retryable and "cut off" in str(e.value)


@pytest.mark.parametrize("finish", ["length", "stop"])
async def test_a_cut_decision_with_crisis_support_still_reaches_the_output_gate(finish: str) -> None:
    raw = '{"kind":"answer","text":"You are not alone. Please call the Kiran helpline on 1800-599-0019'
    got = await decision(raw, finish).decide(MSGS)
    assert got["kind"] == "answer" and crisis.reply_reads_as_crisis(got["text"])


async def test_an_unreadable_json_decision_is_an_error_but_prose_is_an_answer() -> None:
    with pytest.raises(LLMError) as e:
        await decision('{"kind":"answer","text":').decide(MSGS)
    assert e.value.code == "bad_response"
    assert await decision("Plain words.").decide(MSGS) == {"kind": "answer", "text": "Plain words."}
    assert (await decision("Plain wo", "length").decide(MSGS))["text"] == "Plain wo" + LENGTH_TEXT
    whole = {"kind": "answer", "text": "ok"}
    assert await decision(json.dumps(whole)).decide(MSGS) == whole


@pytest.mark.parametrize("body", [[], {"choices": None}, {"choices": [{"message": None}]}])
async def test_a_misshapen_decision_reply_is_a_bad_response(body: Any) -> None:
    with pytest.raises(LLMError) as e:
        await client(lambda: httpx.Response(200, json=body)).decide(MSGS)
    assert e.value.code == "bad_response"


async def test_list_models_survives_a_page_that_is_not_the_api() -> None:
    with pytest.raises(LLMError) as e:
        await client(lambda: httpx.Response(200, content=b"<html>")).list_models()
    assert e.value.code == "bad_response"
    assert await client(lambda: httpx.Response(200, json=[])).list_models() == []


async def test_a_reply_at_the_length_limit_says_so(tmp_path: Any) -> None:
    cut = chunk(content="Here is the start of a long plan") + chunk("length") + b"data: [DONE]\n\n"
    rt = make_runtime(tmp_path, FakeModel(cut), advice_enabled=False)
    evs = await collect(rt, "give me a thought for the afternoon")
    shown = "".join(e.text for e in evs if e.type == "text_delta")
    assert shown.startswith("Here is the start of a long plan") and "length limit" in shown


class Scripted:
    """Streams one text, then ends with `finish`; or never answers."""

    def __init__(self, finish: str = "stop", hang: bool = False) -> None:
        self.finish, self.hang = finish, hang

    async def stream(
        self, messages: Any, tools: Any, *, params: Any = None
    ) -> AsyncIterator[tuple[str, Any]]:
        if self.hang:
            await asyncio.sleep(3600)
        yield "text", "Notes so far"
        yield "done", {"text": "Notes so far", "tool_calls": [], "finish_reason": self.finish}


@pytest.mark.parametrize(
    ("llm", "stored"),
    [
        (Scripted(), True),
        (Scripted("cut_off"), False),
        (Scripted("length"), False),
        (Scripted(hang=True), False),
    ],
)
async def test_only_a_whole_summary_replaces_the_older_messages(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, llm: Scripted, stored: bool
) -> None:
    monkeypatch.setattr(summary, "TIMEOUT_S", 0.2)
    conn = make_runtime(tmp_path, None).conn
    conn.execute("INSERT INTO conversations(id,title,created_utc,updated_utc) VALUES('s','t',1,1)")
    for i in range(6):
        conn.execute(
            "INSERT INTO messages(conversation_id,role,content,created_utc) VALUES('s','user',?,?)",
            ("plain filler " * 20, 10 + i),
        )
    assert await Summarizer(conn, llm, threshold_tokens=1, keep=2).run("s") is stored
    row = conn.execute("SELECT summary, summary_upto FROM conversations WHERE id='s'").fetchone()
    assert bool(row["summary"]) is stored and bool(row["summary_upto"]) is stored


async def test_the_router_ignores_a_cut_off_reply() -> None:
    assert await make_model_fn(Scripted("cut_off"))("add milk") is None


@pytest.mark.parametrize("content", ['{"name": "x"}', '```json\n{"name": "x", "tags": ["a"]}\n```'])
async def test_complete_json_the_owner_asked_for_is_an_answer(content: str) -> None:
    assert await decision(content).decide(MSGS) == {"kind": "answer", "text": content}


@pytest.mark.parametrize(
    ("content", "finish"),
    [
        ('{"name": "x"}', "length"),
        ('{"name": "x"', "stop"),
        ('{"kind": "other", "text": "x"}', "stop"),
        ('{"decision": {"kind": "answer", "text": "x"}}', "stop"),
    ],
)
async def test_cut_broken_or_misshapen_decision_json_is_still_an_error(content: str, finish: str) -> None:
    with pytest.raises(LLMError) as e:
        await decision(content, finish).decide(MSGS)
    assert e.value.code == "bad_response"


class Counting:
    """Streams `text` with `finish`, and counts the calls."""

    def __init__(self, text: str, finish: str) -> None:
        self.text, self.finish, self.calls = text, finish, 0

    async def stream(
        self, messages: Any, tools: Any, *, params: Any = None
    ) -> AsyncIterator[tuple[str, Any]]:
        self.calls += 1
        yield "text", self.text
        yield "done", {"text": self.text, "tool_calls": [], "finish_reason": self.finish}


def long_chat(tmp_path: Any) -> tuple[Any, Callable[[int], None]]:
    conn = make_runtime(tmp_path, None).conn
    conn.execute("INSERT INTO conversations(id,title,created_utc,updated_utc) VALUES('s','t',1,1)")

    def add(n: int) -> None:
        for _ in range(n):
            conn.execute(
                "INSERT INTO messages(conversation_id,role,content,created_utc) VALUES('s','user',?,10)",
                ("plain filler " * 20,),
            )

    add(6)
    return conn, add


async def test_a_summary_at_the_length_limit_keeps_its_whole_sentences(tmp_path: Any) -> None:
    conn, _ = long_chat(tmp_path)
    llm = Counting("The owner moved the launch. Asha will write the notes. The next st", "length")
    assert await Summarizer(conn, llm, threshold_tokens=1, keep=2).run("s") is True
    row = conn.execute("SELECT summary, summary_upto FROM conversations WHERE id='s'").fetchone()
    assert row["summary"] == "The owner moved the launch. Asha will write the notes." and row["summary_upto"]


@pytest.mark.parametrize("finish", ["cut_off", "length"])
async def test_a_failed_summary_is_not_tried_again_after_every_turn(tmp_path: Any, finish: str) -> None:
    conn, add = long_chat(tmp_path)
    llm = Counting("Notes so far", finish)
    s = Summarizer(conn, llm, threshold_tokens=1, keep=2)
    assert await s.run("s") is False and llm.calls == 1
    add(2)  # the next turn
    assert not s.needed("s") and await s.run("s") is False and llm.calls == 1
    add(summary.RETRY_AFTER - 2)
    llm.text, llm.finish = "All of it.", "stop"
    assert s.needed("s") and await s.run("s") is True and llm.calls == 2


async def test_a_summary_that_timed_out_is_not_tried_again_at_once(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(summary, "TIMEOUT_S", 0.05)
    conn, add = long_chat(tmp_path)
    s = Summarizer(conn, Scripted(hang=True), threshold_tokens=1, keep=2)
    assert s.needed("s") and await s.run("s") is False
    add(2)
    assert not s.needed("s")


async def test_a_silent_model_host_ends_the_turn_sooner_and_sooner_still_the_next_time() -> None:
    """the host took requests and never answered, so each turn sat silent for 180 s."""
    waits: list[float] = []
    answers = False

    def handler(req: httpx.Request) -> httpx.Response:
        waits.append(req.extensions["timeout"]["read"])
        if not answers:
            raise httpx.ReadTimeout("silent", request=req)
        return httpx.Response(200, content=chunk("stop", content="hi") + b"data: [DONE]\n\n")

    cfg = LLMConfig(base_url="http://127.0.0.1:1/v1", api_key="k", model="m", source="env")
    llm = LLMClient(cfg, transport=httpx.MockTransport(handler))
    for _ in range(2):
        with pytest.raises(LLMError) as e:
            await run(llm)
        assert e.value.code == "timeout" and e.value.retryable
    answers = True
    assert (await run(llm))[-1][0] == "done"
    await run(llm)
    assert waits == [60.0, 30.0, 30.0, 60.0]
