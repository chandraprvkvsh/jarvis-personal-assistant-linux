"""Tolerant reader for Project Wellbeing's `POST /api/chat` event stream (server-sent events, one JSON object per
`data:` line; see wellbeing/src/shared/types.ts `ChatStreamEvent`).

Only what the assistant needs is kept: the answer text, the cited web sources, warnings, degraded flags and an error
code. Unknown event types, heartbeats (`: heartbeat`), malformed JSON and oversized lines are skipped, never fatal. The
final `done` message wins over the streamed deltas (Wellbeing's citation audit may have removed fabricated labels or
leaking links from the final text). Wellbeing's text is never logged.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

MAX_LINE = 512 * 1024  # one `data:` line (a `done` event carries the whole message with its metadata)
MAX_ANSWER = 16_000  # characters kept from the answer
MAX_SOURCES = 12


@dataclass
class Source:
    title: str
    domain: str
    url: str
    cited: bool

    def as_dict(self) -> dict[str, Any]:
        return {"title": self.title, "domain": self.domain, "url": self.url, "cited": self.cited}


@dataclass
class WellbeingAnswer:
    text: str = ""
    sources: list[Source] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)  # warning codes only
    degraded: list[str] = field(default_factory=list)
    error_code: str | None = None
    error_message: str | None = None  # Wellbeing's own app-authored message (it never forwards provider text)
    status: str | None = None  # done.message.status: complete | error | cancelled
    truncated: bool = False
    refusal: bool = False
    conversation_id: str | None = None
    done: bool = False
    skipped: int = 0  # malformed or unknown lines (for tests and the trace, never shown)

    def as_dict(self) -> dict[str, Any]:
        return {
            "answer": self.text,
            "sources": [s.as_dict() for s in self.sources],
            "warnings": self.warnings,
            "degraded": self.degraded,
            "status": self.status,
            "truncated": self.truncated,
            "refusal": self.refusal,
            "complete": self.done and self.error_code is None,
        }


def _source(raw: Any) -> Source | None:
    if not isinstance(raw, dict):
        return None
    url = raw.get("url")
    if not isinstance(url, str) or len(url) > 2048:
        return None
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username or parts.password:
        return None
    domain = str(raw.get("domain") or parts.hostname).lower()[:120]
    title = str(raw.get("title") or domain).strip()[:200] or domain
    return Source(title=title, domain=domain, url=url, cited=raw.get("cited") is not False)


class StreamParser:
    """Feed raw bytes as they arrive; read `.result` at the end."""

    def __init__(self) -> None:
        self.result = WellbeingAnswer()
        self._buf = b""
        self._deltas: list[str] = []
        self._delta_len = 0
        self._seen_urls: set[str] = set()

    def feed(self, chunk: bytes) -> None:
        self._buf += chunk
        while b"\n" in self._buf:
            line, self._buf = self._buf.split(b"\n", 1)
            self._line(line)
        if len(self._buf) > MAX_LINE:  # a line that never ends: drop it rather than grow without bound
            self._buf = b""
            self.result.skipped += 1

    def close(self) -> WellbeingAnswer:
        if self._buf.strip():
            self._line(self._buf)
        self._buf = b""
        r = self.result
        if not r.text:
            r.text = "".join(self._deltas)[:MAX_ANSWER]
        return r

    def _add_source(self, raw: Any) -> None:
        s = _source(raw)
        if s is None or s.url in self._seen_urls or len(self.result.sources) >= MAX_SOURCES:
            return
        self._seen_urls.add(s.url)
        self.result.sources.append(s)

    def _line(self, raw: bytes) -> None:
        line = raw.strip()
        if not line or line.startswith(b":"):
            return  # blank separator or a heartbeat comment
        if not line.startswith(b"data:"):
            self.result.skipped += 1
            return
        try:
            ev = json.loads(line[5:].strip().decode("utf-8", errors="replace"))
        except ValueError:
            self.result.skipped += 1
            return
        if not isinstance(ev, dict):
            self.result.skipped += 1
            return
        self._event(ev)

    def _event(self, ev: dict[str, Any]) -> None:
        r, kind = self.result, ev.get("type")
        if kind == "meta" and isinstance(ev.get("conversationId"), str):
            r.conversation_id = ev["conversationId"][:64]
        elif kind == "delta" and isinstance(ev.get("text"), str):
            if self._delta_len < MAX_ANSWER:
                self._deltas.append(ev["text"])
                self._delta_len += len(ev["text"])
        elif kind == "web_source":
            self._add_source(ev.get("source"))
        elif kind == "warning" and isinstance(ev.get("code"), str):
            r.warnings.append(ev["code"][:64])
        elif kind == "error":
            r.error_code = str(ev.get("code") or "internal")[:64]
            msg = ev.get("message")
            r.error_message = msg[:300] if isinstance(msg, str) else None
        elif kind == "done":
            self._done(ev.get("message"))
        elif kind in {"status", "analysis", "evidence", "tool", "title", "why", "memory_candidates", "debug"}:
            return  # known, not needed
        else:
            r.skipped += 1

    def _done(self, msg: Any) -> None:
        r = self.result
        r.done = True
        if not isinstance(msg, dict):
            return
        if isinstance(msg.get("content"), str):
            r.text = msg["content"][:MAX_ANSWER]
        if isinstance(msg.get("status"), str):
            r.status = msg["status"][:20]
        raw_meta = msg.get("metadata")
        meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
        web = meta.get("webSources")
        if isinstance(web, list):
            cited = [w for w in web if isinstance(w, dict) and w.get("cited") is not False]
            for w in cited or web:
                self._add_source(w)
        deg = meta.get("degraded")
        if isinstance(deg, list):
            r.degraded = [str(d)[:64] for d in deg if isinstance(d, str)][:10]
        r.truncated = meta.get("truncated") is True
        r.refusal = meta.get("refusal") is True
        err = meta.get("error")
        if isinstance(err, dict) and r.error_code is None and r.status == "error":
            r.error_code = str(err.get("code") or "internal")[:64]
