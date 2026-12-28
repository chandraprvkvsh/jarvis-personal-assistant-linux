"""Project Wellbeing adapter (the user's own Next.js advisor, loopback only).

Wellbeing has no login: it binds to loopback, refuses non-loopback Host headers (DNS-rebinding defence) and refuses a
cross-site Origin on writes. A non-browser client sends no Origin, which Wellbeing accepts. The base URL must be
http on 127.0.0.1/localhost (never an allowlisted sibling host, never https to a remote): the user's questions are
health data and must not leave this machine through the assistant. Redirects are never followed.

`ask` streams `POST /api/chat` (server-sent events) under one overall deadline and returns a small dict (answer,
cited sources, warnings). A Wellbeing-side failure inside the stream (no model configured, model error) is returned as
`error`, not raised: the app is up. Transport failures, HTTP errors and the deadline raise `SourceUnavailable` with a
plain message that never quotes Wellbeing's response. `records` reads what Wellbeing already holds (memories, Life
Context documents, past chats) through GET requests to the three paths in READ_PATHS and nothing else. `ask` is a WRITE for the circuit breaker (it creates a
conversation in Wellbeing and can take minutes), so a slow answer never opens the read breaker that `status` uses.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

import httpx

from personal_assistant.adapters.base import (
    LOOPBACK_HOSTS,
    SourceCfg,
    SourceUnavailable,
    sibling_client,
)
from personal_assistant.adapters.wellbeing_stream import StreamParser
from personal_assistant.agent import relevance
from personal_assistant.config import user_tz

DEADLINE_S = (
    180.0  # whole answer; Wellbeing's own route allows 300 s, a spoken turn should not wait that long
)
CONNECT_S = 3.0
# quick (voice) requests: Wellbeing stops itself at QUICK_BUDGET_MS (60 s by default); a little margin on top
QUICK_DEADLINE_S = 75.0
STATUS_S = 3.0
# a caller's budget (below): the client stops waiting this long after the budget's own time
BUDGET_MARGIN_S = 5.0
# the name Wellbeing lists under `features` in /api/health once POST /api/chat accepts `overrides.budget`
QUICK_ENV = "PA_WELLBEING_QUICK"  # "1": this Wellbeing accepts `overrides.quick`
BUDGET_FEATURE = "chat_budget"
FEATURES_TTL_S = 600.0


@dataclass(frozen=True)
class Budget:
    """A caller's budget for one quick question ("Voice budget"). `seconds` is always enforced here:
    the request is closed BUDGET_MARGIN_S after it, which also stops the work in Wellbeing (a closed connection aborts
    its run). `calls`, `seconds` and `words` (the answer's length) are also sent as `overrides.budget` when Wellbeing
    says it understands them (BUDGET_FEATURE); until then only the time limit applies. The voice caller also asks with
    web research off (tools/wellbeing.py): that was the largest cost measured."""

    calls: int
    seconds: float
    words: int | None = None

    def hint(self) -> dict[str, int]:
        out = {"maxModelCalls": int(self.calls), "timeMs": int(self.seconds * 1000)}
        if self.words is not None:
            out["answerWords"] = int(self.words)
        return out


# measured with a model on the LAN, 5 quick questions: analysis 2.9-4.7 s, then one
# answer pass of about 13 s for 400 output tokens; web research adds 10-17 s. Two calls and 25 s fit a spoken turn; a
# 150-word answer (about 200 tokens, 6-7 s) is plenty for three spoken sentences and a short text on screen.
VOICE_BUDGET = Budget(calls=2, seconds=25.0, words=150)
# a typed question that routing sends to Wellbeing (agent/routing/dispatch.py). Measured live with
# Wellbeing's own quick limits (6 calls, 60 s, web research on): its research search failed or timed out and the LAN
# model was shared, so 6 of 10 asks ran the whole 60 s and several ended with no answer. Three calls (below four,
# Wellbeing offers itself no web research) and 40 s leave room for a busy model; "deep research on ..." is unlimited.
TEXT_BUDGET = Budget(calls=3, seconds=40.0, words=250)
MAX_STREAM_BYTES = 4 * 1024 * 1024
MAX_QUESTION = 2000
# the only addresses `records` may read, always with GET (no path is ever built from a question or from an answer)
READ_PATHS = frozenset({"/api/memories", "/api/context", "/api/search"})
READ_S = 3.5
MEMORY_LIMIT, CHAT_LIMIT = 1000, 6
RECORD_CHARS = 500
OWN_ASK_S = 600  # a chat this fresh is most likely this very question, sent by `ask` a moment ago
_BODY_DOMAINS = frozenset({"health", "fitness"})
_GUESSED = frozenset({"INFERENCE", "HYPOTHESIS"})
_BACKGROUND = ("current-challenges", "habits", "goals")


def _guess(row: dict[str, Any]) -> bool:
    return str(row["text"]).startswith("Wellbeing guess")


def loopback_url(url: str) -> str:
    """The base URL if it is plain http on a loopback name, else SourceUnavailable (checked before any request)."""
    try:
        p = urlsplit(url)
        port = p.port
    except ValueError:
        raise SourceUnavailable("project-wellbeing URL is not usable (loopback http only)") from None
    if p.scheme != "http" or (p.hostname or "") not in LOOPBACK_HOSTS or p.username or p.password:
        raise SourceUnavailable("project-wellbeing URL is not usable (loopback http only)")
    if p.path not in ("", "/") or p.query or p.fragment:
        raise SourceUnavailable("project-wellbeing URL is not usable (loopback http only)")
    return f"http://{p.hostname}{f':{port}' if port else ''}"


def _http_error(status: int) -> SourceUnavailable:
    if status == 429:
        return SourceUnavailable("project-wellbeing is busy (returned 429); try again in a minute")
    return SourceUnavailable(f"project-wellbeing returned {status}")


def _stamp(raw: Any) -> int | None:
    try:
        d = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        return None
    return int((d if d.tzinfo else d.replace(tzinfo=UTC)).timestamp())


def _no_comments(text: str) -> str:
    """`text` without its HTML comments (one that never ends runs to the end of the text). One pass, no pattern."""
    first, *rest = text.split("<!--")
    return first + "".join(part.partition("-->")[2] for part in rest)


def _passages(content: str) -> list[str]:
    """A Life Context document as its paragraphs, each under its own heading. The template's comments and headings
    with nothing under them are not something the user wrote."""
    out: list[str] = []
    head = ""
    for block in re.split(r"\n[ \t]*\n|\n(?=#)", _no_comments(content)):
        lines = [x.strip() for x in block.splitlines() if x.strip()]
        if lines and lines[0].startswith("#"):
            head = lines[0].strip("# ").strip()
            lines = lines[1:]
        body = " ".join(lines).strip()
        if body:
            out.append(f"{head}: {body}" if head else body)
    return out


class WellbeingAdapter:
    def __init__(
        self,
        cfg: SourceCfg | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        tz: str | None = None,
        deadline_s: float = DEADLINE_S,
        safety: Any = None,
    ) -> None:
        self.cfg = cfg or SourceCfg.default("wellbeing")
        self.transport, self.tz, self.deadline_s = transport, tz or user_tz().key, deadline_s
        self.safety = safety  # VitalisSafetyClient-like (tests inject one); None = the default client
        self._features: tuple[float, frozenset[str]] | None = None  # (read at, names) from /api/health

    def _client(self, timeout: httpx.Timeout) -> httpx.AsyncClient:
        return sibling_client(loopback_url(self.cfg.url), transport=self.transport, timeout=timeout)

    async def health(self) -> dict[str, Any]:
        return await self.status()

    async def status(self) -> dict[str, Any]:
        """GET /api/health (no model call in Wellbeing). Only four fields are kept."""
        try:
            async with self._client(httpx.Timeout(STATUS_S, connect=CONNECT_S)) as c:
                r = await c.get("/api/health")
        except httpx.TimeoutException:
            raise SourceUnavailable("project-wellbeing did not answer in time") from None
        except httpx.HTTPError:
            raise SourceUnavailable("project-wellbeing is not reachable") from None
        if 300 <= r.status_code < 400:
            raise SourceUnavailable(
                "project-wellbeing answered with a redirect; redirects are never followed"
            )
        try:
            body = r.json()
        except ValueError:
            body = None
        if not isinstance(body, dict) or body.get("status") not in ("ok", "degraded"):
            if r.status_code >= 400:
                raise _http_error(r.status_code)
            return {"state": "unknown", "db": None, "model_configured": None, "version": None}
        version = body.get("version")
        return {
            "state": "ok" if body["status"] == "ok" and r.status_code == 200 else "degraded",
            "db": body.get("db") is True,
            "model_configured": body.get("openaiConfigured") is True,
            "version": version[:32] if isinstance(version, str) else None,
        }

    async def _read(self, c: httpx.AsyncClient, path: str, params: dict[str, Any]) -> dict[str, Any]:
        if path not in READ_PATHS:
            raise SourceUnavailable("project-wellbeing path is not on the read list")
        raw = b""
        async with c.stream("GET", path, params=params) as r:
            if r.status_code != 200:
                raise (
                    _http_error(r.status_code)
                    if r.status_code >= 400
                    else SourceUnavailable(
                        "project-wellbeing answered with a redirect; redirects are never followed"
                    )
                )
            async for chunk in r.aiter_bytes():
                raw += chunk
                if len(raw) > MAX_STREAM_BYTES:
                    raise SourceUnavailable("project-wellbeing gave an unexpected answer")
        try:
            body = json.loads(raw)
        except ValueError:
            body = None
        if not isinstance(body, dict):
            raise SourceUnavailable("project-wellbeing gave an unexpected answer")
        return body

    async def records(
        self, question: str, *, limit: int = 8, everything: bool = False, background: int = 0
    ) -> list[dict[str, Any]]:
        """What Wellbeing holds that belongs to `question`: memories and goals, passages of the Life Context documents
        and lines of past chats, as {id, text, category, ts}, the best match first. Read-only. `everything`: when the
        question names no subject, the most important memories and the start of each document. `background`: up to this
        many more rows, within `limit`, of what stands behind any advice to the user: their present challenges, then
        their habits and goals."""
        q = question[:MAX_QUESTION]
        find = relevance.search_query(q)
        try:
            async with (
                asyncio.timeout(READ_S),
                self._client(httpx.Timeout(READ_S, connect=CONNECT_S)) as c,
            ):
                mem, ctx, chats = await asyncio.gather(
                    self._read(c, "/api/memories", {"status": "active", "limit": MEMORY_LIMIT}),
                    self._read(c, "/api/context", {}),
                    self._read(c, "/api/search", {"q": find, "types": "conversations", "limit": CHAT_LIMIT})
                    if find
                    else asyncio.sleep(0, {}),
                )
        except (TimeoutError, httpx.TimeoutException):
            raise SourceUnavailable("project-wellbeing did not answer in time") from None
        except httpx.HTTPError:
            raise SourceUnavailable("project-wellbeing is not reachable") from None
        now = time.time()

        def listed(body: dict[str, Any], key: str) -> list[dict[str, Any]]:
            v = body.get(key)
            return [x for x in v if isinstance(x, dict)] if isinstance(v, list) else []

        rows: list[
            dict[str, Any]
        ] = []  # Wellbeing sorts memories by importance; `pick` keeps that order for ties

        def add(rid: Any, domain: Any, text: str, ts: int | None = None) -> None:
            cat = (
                "health" if domain in _BODY_DOMAINS else "relationship"
            )  # life details: the stricter of the two
            rows.append({"id": rid, "domain": domain, "text": text[:RECORD_CHARS], "category": cat, "ts": ts})

        for m in listed(mem, "memories"):
            text = " ".join(str(m.get("content") or "").split())
            ends = _stamp(m["expiresAt"]) if m.get("expiresAt") else None
            if not text or m.get("status") != "active" or (ends is not None and ends < now):
                continue
            kind = str(m.get("kind") or "")
            label = (
                "goal"
                if kind == "GOAL"
                else "guess, not something the owner said"
                if kind in _GUESSED
                else "memory"
            )
            add(m.get("id"), m.get("domain"), f"Wellbeing {label}: {text}")
        firsts: list[dict[str, Any]] = []
        for d in listed(ctx, "docs"):
            for i, part in enumerate(_passages(str(d.get("content") or ""))):
                add(None, d.get("slug"), f"Wellbeing, {d.get('title') or d.get('slug')}: {part}")
                if i == 0:
                    firsts.append(rows[-1])
        for h in listed(chats, "conversations"):
            ts = _stamp(h.get("updatedAt"))
            snippet = " ".join(str(h.get("snippet") or "").split())
            if snippet and (ts is None or now - ts > OWN_ASK_S):
                add(
                    h.get("id"),
                    None,
                    f"From a past Wellbeing chat ({h.get('title') or 'no title'}): {snippet}",
                    ts,
                )
        got = relevance.pick(q, rows, lambda r: str(r["text"]), subject=lambda r: r["domain"], limit=limit)
        if everything and not relevance.key_words(q):
            half = limit // 2
            got = (firsts[:half] + [r for r in rows if r not in firsts])[:limit]
        if background:
            seen = [
                r for d in _BACKGROUND for r in rows if r["domain"] == d and r not in got and not _guess(r)
            ]
            got = got + seen[: min(background, limit - len(got))]
        return [{k: r[k] for k in ("id", "text", "category", "ts")} for r in got]

    def deadline_for(self, *, quick: bool, budget: Budget | None = None) -> float:
        base = min(self.deadline_s, QUICK_DEADLINE_S) if quick else self.deadline_s
        return base if budget is None else min(base, budget.seconds + BUDGET_MARGIN_S)

    async def features(self) -> frozenset[str]:
        """The optional API features Wellbeing lists in /api/health (`features: [...]`); empty when it lists none, or
        cannot be asked. Read at most once every FEATURES_TTL_S."""
        hit = self._features
        if hit is not None and time.monotonic() - hit[0] < FEATURES_TTL_S:
            return hit[1]
        names: frozenset[str] = frozenset()
        try:
            async with self._client(httpx.Timeout(STATUS_S, connect=CONNECT_S)) as c:
                r = await c.get("/api/health")
            raw = r.json().get("features") if r.status_code == 200 else None
            if isinstance(raw, list):
                names = frozenset(x for x in raw[:32] if isinstance(x, str) and len(x) <= 40)
        except (httpx.HTTPError, ValueError, AttributeError, SourceUnavailable):
            names = frozenset()
        self._features = (time.monotonic(), names)
        return names

    async def _stream(self, c: httpx.AsyncClient, body: dict[str, Any], parser: StreamParser) -> bool:
        """Feed one answer to `parser`. False: Wellbeing refused the request's shape (400). Other errors raise."""
        async with c.stream("POST", "/api/chat", json=body) as r:
            if 300 <= r.status_code < 400:
                raise SourceUnavailable(
                    "project-wellbeing answered with a redirect; redirects are never followed"
                )
            if r.status_code == 400:
                return False
            if r.status_code > 400:
                raise _http_error(r.status_code)
            total = 0
            async for chunk in r.aiter_bytes():
                total += len(chunk)
                if total > MAX_STREAM_BYTES:
                    break
                parser.feed(chunk)
        return True

    async def ask(
        self,
        message: str,
        *,
        research: bool = False,
        web: bool | None = None,
        quick: bool = True,
        budget: Budget | None = None,
    ) -> dict[str, Any]:
        """One question to Wellbeing's advisor. `research=True` turns web research on for this request; `web=False`
        turns it off (None: Wellbeing's own analysis decides). `quick` (the default) asks for the voice mode of the
        Jarvis profile: few model calls and a hard time budget; deep research passes quick=False. Every question is
        `isolated`: it neither pulls in nor is recalled from other conversations. `budget` (quick requests only) is the
        caller's own, tighter budget: see `Budget`."""
        q = message.strip()[:MAX_QUESTION]
        if not q:
            raise ValueError("empty question")
        if not quick:
            budget = None
        body: dict[str, Any] = {"message": q, "timezone": self.tz}
        overrides: dict[str, Any] = {}
        if research or web is not None:
            overrides["webSearch"] = True if research else bool(web)
        if quick and os.environ.get(QUICK_ENV) == "1":
            overrides["quick"] = (
                True  # opt-in: the public Project Wellbeing has no quick mode and refuses the key
            )
        overrides["isolated"] = True
        if budget is not None and BUDGET_FEATURE in await self.features():
            # Wellbeing rejects unknown override keys, so this is sent only when it lists the feature
            overrides["budget"] = budget.hint()
        body["overrides"] = overrides
        deadline = self.deadline_for(quick=quick, budget=budget)
        late = (
            "project-wellbeing did not answer in time (caller budget)"
            if budget is not None
            else "project-wellbeing did not answer in time"
        )
        parser = StreamParser()
        try:
            async with asyncio.timeout(deadline):
                async with self._client(httpx.Timeout(deadline, connect=CONNECT_S)) as c:
                    ok = await self._stream(c, body, parser)
                    if not ok and overrides.pop("quick", None):
                        # a Wellbeing without the quick mode refuses the unknown key (400): ask the ordinary way
                        overrides.pop("budget", None)
                        ok = await self._stream(c, body, parser)
                    if not ok:
                        raise _http_error(400)
        except TimeoutError:
            raise SourceUnavailable(late) from None
        except httpx.TimeoutException:
            raise SourceUnavailable(late) from None
        except httpx.HTTPError:
            raise SourceUnavailable("project-wellbeing is not reachable") from None
        res = parser.close()
        out = res.as_dict()
        if res.error_code:
            out["error"] = res.error_code
        elif not res.done and not res.text.strip():
            out["error"] = "no_answer"
        return out
