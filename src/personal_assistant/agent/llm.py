"""OpenAI-compatible chat client: streamed tool calling, plus a JSON-decision fallback ladder.

One call at a time is enforced by the caller (agent/loop.py). Timeouts: 10 s connect, 180 s for each
read (so also to the first byte); the total is the caller's to set (a planner step: `turn_total_s`), because a server that
trickles bytes never trips the read timeout. Reasoning (think blocks, reasoning lines) is removed at this boundary.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import time
from collections.abc import AsyncIterator, Mapping
from typing import Any

import httpx

from personal_assistant.agent import think
from personal_assistant.agent.reasoning import ReasoningFilter, ThinkFilter, strip_reasoning
from personal_assistant.config import LLMConfig
from personal_assistant.tls import shared_ssl_context

__all__ = [
    "LLMClient",
    "LLMError",
    "ThinkFilter",
    "parse_decision",
    "reset_warmup",
    "schedule_priming",
    "schedule_warmup",
    "strip_think",
    "warmup_enabled",
]

log = logging.getLogger(__name__)
# what a caller may set on one streamed request
STREAM_PARAMS = frozenset({"max_tokens", "temperature", "top_p"})
WARMUP_TIMEOUT_S = 20.0
# A streamed reply starts within about 20 s even on a busy host. Once the host accepted requests and never answered:
# every turn sat silent for 180 s. After one such stall the next turns wait less, until the host answers again.
STREAM_SILENCE_S = 60.0
STALLED_SILENCE_S = 30.0
STALL_MEMORY_S = 300.0
_warmed: set[str] = set()  # model hosts (canonical id + model name) already warmed in this process
_warm_tasks: set[asyncio.Task[None]] = set()  # strong references until each warm-up finishes


def warmup_enabled(env: Mapping[str, str] | None = None) -> bool:
    """`PA_LLM_WARMUP=0|false|off|no` switches the startup warm-up off; else `llm_warmup` in config.toml; default on."""
    env = os.environ if env is None else env
    raw = env.get("PA_LLM_WARMUP")
    if raw is not None and raw.strip():
        return raw.strip().lower() not in {"0", "false", "off", "no"}
    try:
        import tomllib

        from personal_assistant import paths

        val = tomllib.loads((paths.config_dir() / "config.toml").read_text()).get("llm_warmup", True)
    except (OSError, ValueError):
        return True
    return val is not False


def reset_warmup() -> None:
    """Forget which hosts were warmed (tests)."""
    _warmed.clear()


def schedule_warmup(llm: Any, *, timeout_s: float = WARMUP_TIMEOUT_S) -> asyncio.Task[None] | None:
    """Start ONE background warm-up request for this model host, unless: warm-up is off, there is no model, the URL
    breaks the model-URL policy, or this host was already warmed in this process (no retry, no storm). Never blocks and
    never raises; one log line says how it went (the host class only: never the address, key or prompt). Must be called
    with a running event loop. Returns the task, or None when nothing was started."""
    from personal_assistant import llm_host

    if llm is None or not hasattr(llm, "warmup") or not warmup_enabled():
        return None
    got = llm_host.host_id_for(str(getattr(llm.cfg, "base_url", "") or ""))
    if got is None:
        log.info("model warm-up skipped: the model address is refused by the URL policy")
        return None
    key = f"{got[0]}|{getattr(llm.cfg, 'model', '')}"
    if key in _warmed:
        return None
    _warmed.add(key)  # before the request: a failure is not retried
    cls = got[1]

    async def run() -> None:
        t0 = time.monotonic()
        outcome = await llm.warmup(timeout_s)
        dt = time.monotonic() - t0
        if outcome == "ok":
            log.info("model warm-up done (%s) in %.1f s", cls, dt)
        else:
            log.warning("model warm-up failed (%s): %s after %.1f s", cls, outcome, dt)

    task = asyncio.get_running_loop().create_task(run())
    _warm_tasks.add(task)
    task.add_done_callback(_warm_tasks.discard)
    return task


PRIME_TIMEOUT_S = 60.0
PRIME_LOOK_S = 0.25  # how soon a priming request gives way to a turn that starts


def schedule_priming(assistant: Any, after: asyncio.Task[None] | None = None) -> asyncio.Task[None] | None:
    """Let the model server read the fixed start of Jarvis's prompts once, in the background, so that the first real turn
    does not wait for it (11,000 tokens: 15 s on the user's server, 0.5 s when it has read them). The server keeps such a
    start after two requests that share it. Only fixed text is sent (`Assistant.fixed_prompts`), one request at a time,
    only to a model on this computer or the LAN, and a request is dropped as soon as the user asks something. Never
    blocks, never raises. Off with the warm-up (`warmup_enabled`)."""
    from personal_assistant import llm_host

    llm = getattr(assistant, "llm", None)
    if llm is None or not hasattr(llm, "prime") or not warmup_enabled():
        return None
    got = llm_host.host_id_for(str(getattr(llm.cfg, "base_url", "") or ""))
    if got is None or got[1] not in ("loopback", "lan"):
        return None

    async def one(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> str:
        while True:
            while assistant.turn_running():
                await asyncio.sleep(PRIME_LOOK_S)
            task = asyncio.ensure_future(llm.prime(messages, tools))
            try:
                while not task.done() and not assistant.turn_running():
                    await asyncio.wait({task}, timeout=PRIME_LOOK_S)
                if task.done():
                    return str(task.result())
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

    async def run() -> None:
        t0 = time.monotonic()
        outcome = "nothing to read"
        try:
            if after is not None:
                await asyncio.wait({after})
            for messages, tools in assistant.fixed_prompts():
                outcome = await one(messages, tools)
                if outcome != "ok":
                    break
        except Exception as exc:  # noqa: BLE001 - only a head start: nothing depends on it
            outcome = type(exc).__name__
        log.info("model priming: %s after %.1f s", outcome, time.monotonic() - t0)

    task = asyncio.get_running_loop().create_task(run())
    _warm_tasks.add(task)
    task.add_done_callback(_warm_tasks.discard)
    return task


DECISION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "enum": ["answer", "calls", "ask"]},
        "text": {"type": "string"},
        "question": {"type": "string"},
        "calls": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"tool": {"type": "string"}, "args": {"type": "object"}},
                "required": ["tool", "args"],
            },
        },
    },
    "required": ["kind"],
}
LADDER = ["json_schema", "json_object", "prompt"]


BAD_RESPONSE_TEXT = (
    "The language model's server sent a reply I could not read (not a model answer). Check the model host."
)
CUT_OFF_TEXT = " [The model's answer was cut off: its connection ended early. Ask again for the rest.]"
BROKEN_DECISION_TEXT = (
    "The language model's reply came back incomplete, so I could not use it. Please ask me again."
)
LENGTH_TEXT = " [The model's answer was cut off: it reached the length limit. Ask me to go on for the rest.]"
CUT_DECISION_TEXT = "The language model's answer was cut off. Please ask again, or ask for less at once."
TOO_LONG_TEXT = (
    "That is too much text for the language model at once. Ask something shorter, or start a new chat."
)
LOADING_TEXT = "The language model is still loading. Please try again in a minute."
STREAM_ERROR_TEXT = "The language model's server reported an error. Check the model host, then ask again."

_TOO_LONG = re.compile(
    rb"maximum context|context_length_exceeded|exceed_context|exceeds?.{0,40}context|prompt is too long"
    rb"|context (?:length|size|window).{0,40}exceed",
    re.I,
)
_LOADING = re.compile(rb"\bloading model\b|model is (?:still )?(?:being )?load(?:ing|ed)\b", re.I)
# a reply that starts like the JSON decision (perhaps in a code fence): never shown as an answer when it cannot be read
_JSON_SHAPED = re.compile(r"^\s*(?:```(?:json)?\s*)?\{\s*\"")
_ENVELOPE = re.compile(r'\{\s*"(?:kind|calls|text|question)"\s*:', re.I)
_FENCE_OR_BLANK = re.compile(r"\s*(?:```(?:json)?\s*)?", re.I)


class LLMError(Exception):
    """`raw` is the unusable reply, kept only so the turn loop can check it for a crisis: never log, show or store it."""

    def __init__(self, code: str, message: str, retryable: bool = False, *, raw: str = "") -> None:
        super().__init__(message)
        self.code, self.retryable, self.raw = code, retryable, raw


def strip_think(text: str) -> str:
    """Remove reasoning blocks and reasoning lines (see agent/reasoning.py)."""
    return strip_reasoning(text)


def _tokens(v: Any) -> int:
    return v if isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 10**9 else 0


def _reported(body: bytes, status: int = 200) -> LLMError | None:
    """The two causes in a server's error body that need their own plain message. The body itself is never shown or
    logged: servers quote the prompt in it."""
    if _TOO_LONG.search(body[:20000]):
        return LLMError("too_long", TOO_LONG_TEXT)
    if status == 503 and _LOADING.search(body[:20000]):
        return LLMError("server_error", LOADING_TEXT, True)
    return None


def _dicts(v: Any) -> list[dict[str, Any]]:
    """The objects in a list the server sent; anything malformed is skipped."""
    return [x for x in v if isinstance(x, dict)] if isinstance(v, list) else []


def _dict(v: Any) -> dict[str, Any]:
    return v if isinstance(v, dict) else {}


def _index(v: Any) -> int:
    try:
        return int(v)
    except (TypeError, ValueError, OverflowError):
        return 0


def _str(v: Any) -> str:
    return v if isinstance(v, str) else ""


class LLMClient:
    def __init__(
        self,
        cfg: LLMConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        connect_timeout: float = 10.0,
        first_byte_timeout: float = 180.0,
    ) -> None:
        self.cfg = cfg
        self.transport = transport
        self.timeout = httpx.Timeout(connect=connect_timeout, read=first_byte_timeout, write=30.0, pool=10.0)
        self.level = 0  # index into LADDER that last worked
        self.last_ok: bool | None = None
        self.last_delay_s: float | None = None
        self._stalled_at: float | None = (
            None  # monotonic time of the last streamed call that got no byte in time
        )
        # running totals for the eval runner and the doctor: calls, estimated and reported tokens
        self.stats: dict[str, int] = {
            "calls": 0,
            "prompt_est": 0,
            "completion_est": 0,
            "prompt": 0,
            "completion": 0,
            "cached": 0,  # prompt tokens the server read from its own prefix cache, when it says so
            "usage_calls": 0,  # streamed calls whose usage the server reported
        }
        self.usage_supported = True  # False once a server refused `stream_options` and answered without it
        self.last_usage: dict[str, int] | None = None  # the last streamed call's numbers; None: not reported

    def _count(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, out: str) -> None:
        self.stats["calls"] += 1
        self.stats["prompt_est"] += len(json.dumps(messages, default=str) + json.dumps(tools or [])) // 4
        self.stats["completion_est"] += len(out) // 4

    def _usage(self, use: Any) -> None:
        """Token counts of one streamed call (numbers only). A server's malformed usage is ignored, never an error."""
        if not isinstance(use, dict):
            return
        details = use.get("prompt_tokens_details")
        got = {
            "prompt": _tokens(use.get("prompt_tokens")),
            "completion": _tokens(use.get("completion_tokens")),
            "cached": _tokens(details.get("cached_tokens")) if isinstance(details, dict) else 0,
        }
        # some servers repeat running totals on every chunk: the last report replaces the one before it
        before = self.last_usage
        if before is None:
            self.stats["usage_calls"] += 1
        for k, v in got.items():
            self.stats[k] += v - (before or {}).get(k, 0)
        self.last_usage = got

    def _client(self) -> httpx.AsyncClient:
        headers = {"Authorization": f"Bearer {self.cfg.api_key}"} if self.cfg.api_key else {}
        return httpx.AsyncClient(
            base_url=self.cfg.base_url.rstrip("/") + "/",
            headers=headers,
            timeout=self.timeout,
            transport=self.transport,
            trust_env=False,
            follow_redirects=False,
            verify=shared_ssl_context(),  # not a new ~0.6 MB TLS context per call (personal_assistant/tls.py)
        )

    def _stream_timeout(self) -> httpx.Timeout:
        stalled = self._stalled_at is not None and time.monotonic() - self._stalled_at < STALL_MEMORY_S
        read = min(self.timeout.read or STREAM_SILENCE_S, STALLED_SILENCE_S if stalled else STREAM_SILENCE_S)
        t = self.timeout
        return httpx.Timeout(connect=t.connect, read=read, write=t.write, pool=t.pool)

    def _body(self, messages: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
        return {"model": self.cfg.model, "messages": messages, "reasoning_effort": "none", **extra}

    @staticmethod
    def _raise(exc: Exception) -> LLMError:
        if isinstance(exc, httpx.TimeoutException):
            return LLMError("timeout", "The language model did not answer in time.", True)
        if isinstance(exc, httpx.HTTPStatusError):
            sc = exc.response.status_code
            try:
                known = _reported(exc.response.content, sc)
            except httpx.ResponseNotRead:
                known = None
            if known is not None:
                return known
            return LLMError(
                "unsupported" if sc in (400, 422) else "server_error",
                f"The language model's server returned an error ({sc}). Check that the model host is running.",
                sc >= 500,
            )
        return LLMError(
            "unreachable", "I can't reach the language model. Check that the model host is running.", True
        )

    async def list_models(self) -> list[str]:
        try:
            async with self._client() as c:
                r = await c.get("models")
                r.raise_for_status()
                return [str(m.get("id")) for m in _dicts(_dict(r.json()).get("data"))]
        except httpx.HTTPError as exc:
            raise self._raise(exc) from exc
        except ValueError as exc:
            raise LLMError("bad_response", BAD_RESPONSE_TEXT, True) from exc

    async def warmup(self, timeout_s: float = WARMUP_TIMEOUT_S) -> str:
        """ONE tiny synthetic request ("ok", 16 tokens, no reasoning, no tools) so the server has the model loaded before
        the user's first turn. Never raises; returns "ok" or the failure kind. Leaves `last_ok` and `stats` alone."""
        return await self._quiet(
            self._body([{"role": "user", "content": "ok"}], max_tokens=16, stream=False), timeout_s
        )

    async def prime(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], timeout_s: float = PRIME_TIMEOUT_S
    ) -> str:
        """Let the server read `messages` (one token is asked for and dropped). Same contract as `warmup`."""
        body = self._body(messages, max_tokens=1, stream=False)
        if tools:
            body.update(tools=tools, tool_choice="auto")
        return await self._quiet(body, timeout_s)

    async def _quiet(self, body: dict[str, Any], timeout_s: float) -> str:
        async def send() -> None:
            async with self._client() as c:
                r = await c.post("chat/completions", json=body)
                r.raise_for_status()

        try:
            await asyncio.wait_for(send(), timeout_s)
        except (TimeoutError, httpx.TimeoutException):
            return "timeout"
        except httpx.HTTPStatusError:
            return "server_error"
        except Exception:  # noqa: BLE001 - a warm-up must never take anything down
            return "unreachable"
        return "ok"

    async def stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        params: Mapping[str, Any] | None = None,
        thinking: bool = False,
    ) -> AsyncIterator[tuple[str, Any]]:
        """Yields ("text", str) and finally ("done", {"text", "tool_calls":[{id,name,arguments}], "finish_reason"}).

        `params` may set only the sampling fields in STREAM_PARAMS (max_tokens, temperature, top_p); anything else is
        ignored, so a caller can never change the model, the messages or the tool list through it. `thinking`: ask the
        thinking twin of the configured model (agent/think.py), when it has one; its reasoning is never read."""
        sampling = {k: v for k, v in (params or {}).items() if k in STREAM_PARAMS}
        body = self._body(messages, stream=True, **sampling)
        deep = think.twin(self.cfg.model) if thinking else None
        if deep is not None:
            body["model"] = deep
            del body["reasoning_effort"]
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        self.last_usage = None
        asked = self.usage_supported
        if asked:
            body["stream_options"] = {"include_usage": True}
        calls: dict[int, dict[str, str]] = {}
        full = ""
        finish: str | None = None
        chunks, ended = 0, False  # completion chunks read; the stream said it was complete ([DONE])
        flt = ReasoningFilter()
        wait = self._stream_timeout()
        try:
            async with self._client() as c, contextlib.AsyncExitStack() as stack:
                r = await stack.enter_async_context(
                    c.stream("POST", "chat/completions", json=body, timeout=wait)
                )
                if (
                    asked
                    and r.status_code in (400, 422)
                    and re.search(rb"stream.?options|include_usage", (await r.aread())[:20000], re.I)
                ):
                    # an older server refuses `stream_options` by name: the same request once more without it. Any other
                    # 400 goes straight to the decision-mode fallback, as before
                    del body["stream_options"]
                    r = await stack.enter_async_context(
                        c.stream("POST", "chat/completions", json=body, timeout=wait)
                    )
                    if r.status_code < 400:
                        self.usage_supported = False
                if r.status_code >= 400:
                    await r.aread()
                    r.raise_for_status()
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        ended = True
                        break
                    try:
                        chunk = json.loads(payload)
                    except ValueError:
                        continue
                    if not isinstance(chunk, dict):
                        continue
                    self._usage(chunk.get("usage"))
                    if chunk.get(
                        "error"
                    ):  # the server failed after its 200: no more of this answer will come
                        if full or calls:
                            break  # what arrived is kept and, unless it had finished, marked as cut off below
                        self.last_ok = False
                        raise _reported(payload.encode()) or LLMError("server_error", STREAM_ERROR_TEXT, True)
                    if isinstance(chunk.get("choices"), list):
                        chunks += 1
                    for ch in _dicts(chunk.get("choices")):
                        if ch.get("finish_reason"):
                            finish = str(ch["finish_reason"])
                        delta = _dict(ch.get("delta"))
                        content = _str(delta.get("content"))
                        if content:
                            full += content
                            vis = flt.feed(content)
                            if vis:
                                yield "text", vis
                        for tc in _dicts(delta.get("tool_calls")):
                            slot = calls.setdefault(
                                _index(tc.get("index")), {"id": "", "name": "", "arguments": ""}
                            )
                            slot["id"] = _str(tc.get("id")) or slot["id"]
                            fn = _dict(tc.get("function"))
                            slot["name"] += _str(fn.get("name"))
                            slot["arguments"] += _str(fn.get("arguments"))
        except (httpx.ReadError, httpx.RemoteProtocolError) as exc:
            if not (full or calls):
                self.last_ok = False
                raise self._raise(exc) from exc
            # the server went away mid-answer: the same as a stream that just stops (below), unless it had finished
        except httpx.HTTPError as exc:
            self.last_ok = False
            if isinstance(exc, httpx.ReadTimeout):
                self._stalled_at = time.monotonic()
            raise self._raise(exc) from exc
        self._stalled_at = None
        tail = flt.flush()
        if tail:
            yield "text", tail
        if chunks == 0 and not ended:
            # HTTP 200 but not a completion stream (a proxy's HTML error page, an empty body): this used to end the
            # turn with an EMPTY answer and no error
            self.last_ok = False
            raise LLMError("bad_response", BAD_RESPONSE_TEXT, True)
        if finish is None and not ended and (full or calls):
            # the connection ended mid-answer (no finish_reason, no [DONE]): say so, and drop tool calls that may be
            # cut mid-argument (the same rule as a reply cut at max_tokens)
            finish = "cut_off"
            calls.clear()
            full += CUT_OFF_TEXT
            yield "text", CUT_OFF_TEXT
        self.last_ok = True
        self._count(messages, tools, full + "".join(c_["arguments"] for c_ in calls.values()))
        if (
            self.last_usage is not None
        ):  # numbers only, never the text: how much of each prompt the server had cached
            log.info(
                "model tokens: prompt %d (cached %d), completion %d",
                self.last_usage["prompt"], self.last_usage["cached"], self.last_usage["completion"],
            )  # fmt: skip
        ordered = [calls[i] for i in sorted(calls)]
        for n, c_ in enumerate(ordered):
            c_["id"] = c_["id"] or f"call_{n}"
        yield "done", {"text": strip_think(full), "tool_calls": ordered, "finish_reason": finish}

    async def decide(
        self, messages: list[dict[str, Any]], *, max_tokens: int | None = None
    ) -> dict[str, Any]:
        """Non-streamed JSON decision; steps down json_schema -> json_object -> prompt-only. `max_tokens` caps the reply.
        A cut or unreadable JSON reply is an LLMError, never an answer; plain prose, and complete JSON that is not a
        decision, are still taken as the answer.
        A usable decision cut at the length limit carries `finish_reason` "length" (the caller adds the note)."""
        last: LLMError | None = None
        for lvl in range(self.level, len(LADDER)):
            extra: dict[str, Any] = {} if max_tokens is None else {"max_tokens": max_tokens}
            if LADDER[lvl] == "json_schema":
                extra["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "decision", "schema": DECISION_SCHEMA, "strict": False},
                }
            elif LADDER[lvl] == "json_object":
                extra["response_format"] = {"type": "json_object"}
            try:
                async with self._client() as c:
                    r = await c.post("chat/completions", json=self._body(messages, **extra))
                    r.raise_for_status()
                    choice = r.json()["choices"][0]
                    content = _str(choice["message"].get("content"))
                    cut = choice.get("finish_reason") == "length"
            except httpx.HTTPError as exc:
                err = self._raise(exc)
                if err.code == "unsupported" and lvl < len(LADDER) - 1:
                    last = err
                    continue
                self.last_ok = False
                raise err from exc
            except (KeyError, IndexError, ValueError, TypeError, AttributeError) as exc:
                raise LLMError("bad_response", "The model returned an unreadable response.") from exc
            self.level = lvl
            self.last_ok = True
            self._count(messages, None, content)
            decision = _read_decision(content)
            if decision is not None:
                decision.pop("finish_reason", None)  # only the server says this, never the model's own JSON
                if cut:
                    decision["finish_reason"] = "length"
                return decision
            text = strip_think(content)
            broken = _broken_envelope(text) or (
                _JSON_SHAPED.match(text) and (cut or not _is_plain_json(text))
            )
            if broken or (cut and not text.strip()):
                from personal_assistant.agent import crisis

                if crisis.reply_reads_as_crisis(
                    text
                ):  # the caller's output gate turns it into the gentle check
                    return {"kind": "answer", "text": text}
                raise LLMError(
                    "bad_response", CUT_DECISION_TEXT if cut else BROKEN_DECISION_TEXT, True, raw=text
                )
            return {"kind": "answer", "text": text + LENGTH_TEXT if cut else text}
        raise last or LLMError("unsupported", "No usable response format.")


def _broken_envelope(text: str) -> bool:
    """True when `text`, not a usable decision, holds our own envelope, cut or malformed. A complete JSON example inside
    a normal sentence (no "kind" or "calls" in it) is an answer."""
    m = _ENVELOPE.search(text)
    if m is None:
        return False
    if _FENCE_OR_BLANK.fullmatch(text, 0, m.start()):
        return True
    try:
        obj, _end = json.JSONDecoder().raw_decode(text, m.start())
    except (ValueError, RecursionError):
        return True
    return "kind" in obj or "calls" in obj


def _is_plain_json(text: str) -> bool:
    """A complete JSON object with no "kind" key anywhere: what the user asked for, not a decision gone wrong."""
    start, end = text.find("{"), text.rfind("}")
    if not 0 <= start < end or '"kind"' in text:
        return False
    try:
        return isinstance(json.loads(text[start : end + 1]), dict)
    except (ValueError, RecursionError):
        return False


def _read_decision(content: str) -> dict[str, Any] | None:
    """The JSON decision in a reply, or None when there is no complete one."""
    text = strip_think(content)
    start, end = (
        text.find("{"),
        text.rfind("}"),
    )  # first brace to last brace (a regex here was quadratic on "{{{{")
    if 0 <= start < end:
        try:
            obj = json.loads(text[start : end + 1])
            if isinstance(obj, dict) and obj.get("kind") in {"answer", "calls", "ask"}:
                return obj
        except ValueError:
            pass
    return None


def parse_decision(content: str) -> dict[str, Any]:
    decision = _read_decision(content)
    if decision is not None:
        return decision
    text = strip_think(content)
    if _broken_envelope(text):  # raw JSON is never shown as the answer
        raise LLMError("bad_response", BROKEN_DECISION_TEXT, True, raw=text)
    return {"kind": "answer", "text": text}
