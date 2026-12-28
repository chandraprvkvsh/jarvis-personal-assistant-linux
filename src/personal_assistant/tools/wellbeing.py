"""Project Wellbeing tools: wellbeing.ask, wellbeing.research, wellbeing.status.

What is sent: only the question. Through the router it is the user's own words, unchanged; a question the planner wrote
needs an approval card (agent/policy.py). No stored context (memories, health logs, notes) is ever added by these tools,
and a question that carries the withheld-item placeholder is refused, so a withheld item cannot be forwarded by accident.

What comes back is health-category data (consent category "health", source policy `wellbeing`, share_with_llm off by
default): the model sees it only if the user allowed both. Before anything is shown or spoken, the answer passes the same
output gate as the advice path: the local lint (doses, diagnosis, start/stop medicine), then vitalis' gate for
health-flavoured text. If vitalis cannot answer, the answer is NOT shown (fail closed) and the fixed unavailable line is.

Spoken text (`summary`): at most 3 plain sentences (no markdown, no [W1] labels, no URLs; the cited sources by site name
count as one of them), then "More on screen." when the window holds more than was said. Shown text (`screen_reply`):
the whole gated answer with its sources by site name and title. Both come from the same gated text.

A spoken turn (`Ctx.source == "voice"`) asks within the voice budget (adapters/wellbeing.py VOICE_BUDGET): web research off for a plain question and a shorter time limit.
"""

from __future__ import annotations

import inspect
import re
from typing import Any

from pydantic import AliasChoices, BaseModel, Field, field_validator

from personal_assistant import ports, sentences
from personal_assistant.adapters.base import SourceUnavailable
from personal_assistant.adapters.wellbeing import TEXT_BUDGET, VOICE_BUDGET
from personal_assistant.agent import health_gate
from personal_assistant.contracts.tools import DataClass, RiskTier, ToolResult, ToolSpec, UndoKind
from personal_assistant.security.consent import PLACEHOLDER
from personal_assistant.tools.base import Ctx, FnTool, ToolRegistry

ASK_TIMEOUT_S = 200.0  # the adapter's own deadline (180 s) ends first and says so plainly
SPOKEN_CHARS = 400
SPOKEN_WORDS = 75
MAX_SENTENCES = 3  # spoken: at most three sentences, the sources line included
MIN_SENTENCES = 2
MORE = "More on screen."
SCREEN_CHARS = 6000

DOWN = (
    "Project Wellbeing is not running, so I could not ask it. Start it from the console "
    "(it uses the command you configured), then ask again."
)
SLOW = (
    "Project Wellbeing did not answer in time. The answer may still finish there: open Wellbeing to see it."
)
BUSY = "Project Wellbeing is busy right now. Try again in a minute."
FAILED = "Project Wellbeing could not answer that right now. Try again, or open Wellbeing."
NO_MODEL = "Project Wellbeing has no model set up yet. Choose one in Wellbeing's Settings, then ask again."
DECLINED = "Project Wellbeing declined to answer that."
EMPTY = "Project Wellbeing returned no answer. Try rephrasing, or open Wellbeing."
BAD_URL = "Project Wellbeing's address is not a local http address, so I did not contact it. Run pa doctor."
NO_WEB = "Web research was unavailable, so there are no web sources for this."
OFFER_DEEP = "Say deep research for a fuller check."
QUICK_TIMEOUT = (
    "That needed more time than a quick answer allows. Say deep research to let Wellbeing take longer."
)
VOICE_TIMEOUT = (
    "Wellbeing needed longer than a spoken answer allows, so I stopped waiting. "
    "Ask again in the chat window for the full answer."
)


class WbQuestion(BaseModel):
    # "message" was the argument name before approval cards stored then still validate
    question: str = Field(min_length=1, max_length=1000, validation_alias=AliasChoices("question", "message"))
    # deep research: the slow multi-pass research (minutes); only when the user asks for it. Default: quick mode.
    deep: bool = False

    @field_validator("question")
    @classmethod
    def _no_withheld(cls, v: str) -> str:
        if PLACEHOLDER in v or "[withheld:" in v:
            raise ValueError(
                "the question carries a withheld item; only the owner's own question may be sent"
            )
        return v


class Empty(BaseModel):
    pass


# ------------------------------------------------------------------------------------------- spoken shaping
_LABELS = re.compile(
    r" ?\[(?:[A-Z]{1,2}\d{1,3})(?:, ?[A-Z]{1,2}\d{1,3})*\]"
)  # no leading \s*: linear (tests/redos)
_MD_LINK = re.compile(r"!?\[([^\]]{0,200})\]\((?:[^)\s]{0,2048})\)")
_URL = re.compile(r"\(?\bhttps?://\S+\)?")
_EMPH = re.compile(r"(?<![\w*])[*_]([^*_\n]{1,200})[*_](?![\w*])")  # *word* / _word_ (bounded: linear)
_SENT = sentences.Splitter(re.compile(r"[A-Z0-9\"'(]"))  # "Aug. 2023", "Dr. Rao" are not sentence ends


def plain(text: str) -> str:
    """Markdown answer -> plain prose: labels, links, URLs, headings, emphasis and bullets removed."""
    t = _LABELS.sub("", text)
    t = _MD_LINK.sub(r"\1", t)
    t = _URL.sub("", t)
    lines = []
    for raw in t.splitlines():
        line = raw.strip()
        if not line or re.match(r"^#{1,6}\s", line) or re.match(r"^[-*_]{3,}$", line) or line.startswith("|"):
            continue  # headings, rules and tables do not read aloud
        line = re.sub(r"^(?:[-*+•]|\d{1,2}[.)])\s+", "", line)
        line = line.replace("**", "").replace("__", "").replace("`", "")
        line = _EMPH.sub(r"\1", line)
        if line and line[-1] not in ".!?:;":
            line += "."
        lines.append(line)
    return re.sub(r"\s+", " ", " ".join(lines)).strip()


def site_name(domain: str) -> str:
    d = domain.lower().strip().rstrip(".")
    return d[4:] if d.startswith("www.") else d


def source_names(sources: list[dict[str, Any]], limit: int = 3) -> list[str]:
    out: list[str] = []
    for s in sources:
        if not isinstance(s, dict) or s.get("cited") is False:
            continue
        name = site_name(str(s.get("domain") or ""))
        if name and name not in out:
            out.append(name)
    return out[:limit]


def _join(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def spoken(answer: str, sources: list[dict[str, Any]], note: str | None = None) -> str:
    """At most 3 sentences and ~75 words: the answer's first sentences, the last of the three being "Sources: a and b."
    (or `note`, when there are no sources) if there is one. Then "More on screen." when the window shows more than
    was said (a longer answer, or the source list)."""
    names = source_names(sources)
    closing = f"Sources: {_join(names)}." if names else (note or "")
    most = MAX_SENTENCES - (1 if closing else 0)
    sents = [s.strip() for s in _SENT.split(plain(answer)) if s.strip()]
    kept: list[str] = []
    for s in sents:
        words = sum(len(x.split()) for x in kept) + len(s.split())
        size = sum(len(x) + 1 for x in kept) + len(s)
        if len(kept) >= min(MIN_SENTENCES, most) and (words > SPOKEN_WORDS or size > SPOKEN_CHARS):
            break
        kept.append(s)
        if len(kept) >= most:
            break
    body = " ".join(kept)
    cut = len(body) > SPOKEN_CHARS
    if cut:  # one or two very long sentences: cut at a word boundary
        body = body[: SPOKEN_CHARS - 1].rsplit(" ", 1)[0].rstrip(",;:") + "…"
    more = cut or len(kept) < len(sents) or bool(names)
    return " ".join(x for x in (body, closing, MORE if more else "") if x)


def screen_reply(result: ToolResult, fallback: str) -> str:
    """What the window shows for a Wellbeing answer: the whole gated answer (labels, links and URLs removed, its lists
    kept), the cited sources by site name and title, and any note. `fallback` (the spoken summary) when there is no
    full answer to show: a failure, or an answer the output gate replaced with fixed copy."""
    data = result.data if isinstance(result.data, dict) else {}
    answer = data.get("answer")
    if not result.ok or not isinstance(answer, str) or not answer.strip():
        return fallback
    text = _URL.sub("", _MD_LINK.sub(r"\1", _LABELS.sub("", answer))).strip()[:SCREEN_CHARS]
    parts = [text]
    cited = [s for s in data.get("sources") or [] if isinstance(s, dict) and s.get("name")]
    if cited:
        lines = [
            f"- {s['name']}" + (f": {str(s.get('title'))[:120]}" if s.get("title") else "") for s in cited[:6]
        ]
        parts.append("Sources:\n" + "\n".join(lines))
    notes = [str(n) for n in data.get("notes") or [] if n]
    if notes:
        parts.append(" ".join(notes))
    return "\n\n".join(parts)


# ------------------------------------------------------------------------------------------- the output gate
async def gate_answer(text: str, client: Any) -> tuple[str, str]:
    """(text to show, outcome). Outcomes: pass, pass_local (not health-flavoured: lint only), sentence_held,
    blocked_local, blocked, unavailable. On any block the returned text is fixed copy, never Wellbeing's words."""
    if health_gate.local_output_hit(text) is not None:
        return health_gate.fixed_text("lint_refusal"), "blocked_local"
    if not health_gate.reply_flavoured(text):
        return text, "pass_local"
    dec = await health_gate.check_output(text, client=client)
    if isinstance(dec, health_gate.Allowed):
        return text, "pass"
    if isinstance(dec, health_gate.Blocked):
        trimmed = await health_gate.hold_back_sentences(
            text, dec, client=client, strip=lambda s: _LABELS.sub("", s)
        )
        if trimmed is not None:
            return trimmed, "sentence_held"
        return dec.text, "blocked"
    return dec.text, "unavailable"


def _takes_budget(fn: Any) -> bool:
    """Does this adapter's `ask` accept `budget` (the real adapter and its breaker wrapper do; older doubles do not)?"""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return "budget" in params or any(p.kind is p.VAR_KEYWORD for p in params.values())


def _failure(exc: SourceUnavailable) -> str:
    msg = str(exc).lower()
    if "caller budget" in msg:
        return VOICE_TIMEOUT
    if "in time" in msg:
        return SLOW
    if "busy" in msg or "429" in msg:
        return BUSY
    if "not usable" in msg or "redirect" in msg:
        return BAD_URL
    if "not reachable" in msg:
        return DOWN
    return FAILED


def _link() -> str | None:
    try:
        return ports.link("wellbeing")
    except Exception:  # noqa: BLE001 - a link is a convenience
        return None


async def _ask(a: WbQuestion, ctx: Ctx, *, research: bool) -> ToolResult:
    well = getattr(ctx.env, "wellbeing", None)
    if well is None:
        return ToolResult(ok=False, summary=DOWN)
    quick = not (research and a.deep)
    kw: dict[str, Any] = {}
    voice = getattr(ctx, "source", "text") == "voice"
    if not research:
        # a plain question: the advisor answers from its own skills, no web research (measured:
        # 10-17 s of every answer, and the whole 60 s when its search is down), within the caller's budget where the
        # adapter supports one: the voice budget for a spoken question, the wider text budget for a typed one
        kw["web"] = False
        if _takes_budget(well.ask):
            kw["budget"] = VOICE_BUDGET if voice else TEXT_BUDGET
    try:
        res = await well.ask(a.question, research=research, quick=quick, **kw)
    except SourceUnavailable as exc:
        typed_budget = "caller budget" in str(exc).lower() and not voice
        return ToolResult(ok=False, summary=QUICK_TIMEOUT if typed_budget else _failure(exc), link=_link())
    err = res.get("error")
    if err == "quick_budget_exceeded":
        return ToolResult(ok=False, summary=QUICK_TIMEOUT, link=_link())
    if err == "ai_not_configured":
        return ToolResult(ok=False, summary=NO_MODEL, link=_link())
    if res.get("refusal"):
        return ToolResult(ok=False, summary=DECLINED, link=_link())
    if err and err != "no_answer":
        return ToolResult(ok=False, summary=FAILED, link=_link())
    answer = str(res.get("answer") or "").strip()
    if not answer:
        return ToolResult(ok=False, summary=EMPTY, link=_link())
    from personal_assistant.agent import claim_guard

    answer = claim_guard.external(answer)  # Wellbeing cannot log or save; its "logged" is never shown
    shown, outcome = await gate_answer(answer, getattr(well, "safety", None))
    sources = [s for s in res.get("sources") or [] if isinstance(s, dict)]
    if outcome in ("pass", "pass_local", "sentence_held"):
        no_web = research and not source_names(sources)
        line = spoken(shown, sources, NO_WEB if no_web else None)
        notes = [NO_WEB] if no_web else []
        if research and quick:
            notes.append(OFFER_DEEP)  # on screen only: the spoken summary stays within three sentences
            if MORE not in line:
                line = f"{line} {MORE}"
        data: dict[str, Any] = {
            "notes": notes,
            "answer": shown,
            "sources": [
                {"name": site_name(str(s.get("domain") or "")), "title": s.get("title"), "url": s.get("url")}
                for s in sources
                if s.get("cited") is not False
            ],  # fmt: skip
            "gate": outcome,
            "degraded": res.get("degraded") or [],
        }
        return ToolResult(ok=True, summary=line[:480], data=data, link=_link())
    # blocked or the gate could not run: fixed copy only, nothing of Wellbeing's text
    return ToolResult(
        ok=True,
        summary=(shown + " The full answer is in Wellbeing.")[:480],
        data={"gate": outcome},
        link=_link(),
    )


async def _status(a: Empty, ctx: Ctx) -> ToolResult:
    well = getattr(ctx.env, "wellbeing", None)
    try:
        if well is None:
            raise SourceUnavailable("project-wellbeing is not reachable")
        st = await well.status()
    except SourceUnavailable:
        return ToolResult(ok=True, summary="Project Wellbeing is not running.", data={"state": "down"})
    state = st.get("state")
    if state == "ok":
        line = "Project Wellbeing is running."
        if st.get("model_configured") is False:
            line += " It has no model set up yet."
    elif state == "degraded":
        line = "Project Wellbeing is running but degraded (its database check failed)."
    else:
        line = "Something answers on Project Wellbeing's port, but not like Wellbeing."
    return ToolResult(ok=True, summary=line, data=st, link=_link() if state == "ok" else None)


def _spec(name: str, desc: str, args: type[BaseModel], **kw: Any) -> ToolSpec:
    return ToolSpec(
        name=name,
        description=desc,
        args_model=args,
        tier=RiskTier.READ,
        data_class=DataClass.MENTAL_HEALTH,
        source="wellbeing",
        undo=UndoKind.NONE,
        **kw,
    )


def build_wellbeing(reg: ToolRegistry) -> None:
    async def ask(a: WbQuestion, ctx: Ctx) -> ToolResult:
        return await _ask(a, ctx, research=False)

    async def research(a: WbQuestion, ctx: Ctx) -> ToolResult:
        return await _ask(a, ctx, research=True)

    reg.register(
        FnTool(
            _spec(
                "wellbeing.ask",
                "Ask the owner's Project Wellbeing advisor a wellbeing question (stress, sleep, habits); the answer "
                "comes back with its sources. Send only the user's question, never stored context. Needs approval.",
                WbQuestion,
                timeout_s=ASK_TIMEOUT_S,
            ),
            ask,
            lambda a: "Ask Project Wellbeing a question (content hidden)",
        )
    )
    reg.register(
        FnTool(
            _spec(
                "wellbeing.research",
                "What does the research say about a health or wellbeing topic: Project Wellbeing searches the web and "
                "answers with cited sources. Send only the user's question. Needs approval.",
                WbQuestion,
                timeout_s=ASK_TIMEOUT_S,
            ),
            research,
            lambda a: "Ask Project Wellbeing to research a question (content hidden)",
        )
    )
    reg.register(
        FnTool(
            _spec("wellbeing.status", "Is Project Wellbeing running and does it have a model set up.", Empty),
            _status,
            lambda a: "Check whether Project Wellbeing is running",
        )
    )


# ------------------------------------------------------------------------------------------- the user's own words
_ASK = re.compile(
    r"^(?:ask|check with)\s+(?:project\s+)?(?:wellbeing|well-being|well being)(?:\s+app)?"
    r"(?:\s*[,:]\s*|\s+(?:about|whether|if)\s+|\s+)(?P<q>.{3,})$",
    re.I,
)
_RESEARCH = re.compile(
    r"^(?:what\s+does\s+(?:the\s+)?(?:research|evidence|science|literature|data)\s+say\s+(?:about|on)\s+.{3,}"
    r"|is\s+there\s+(?:any\s+|good\s+|strong\s+|solid\s+)?(?:evidence|research)\s+(?:that|for|on|about)\s+.{3,})$",
    re.I,
)


_DEEP = re.compile(
    r"^(?:(?:do|run)\s+(?:a\s+)?)?deep\s+research\s+(?:on|about|into|for)\s+(?P<q>.{3,})$", re.I
)


def owner_words_route(text: str, original: str | None = None) -> tuple[str, dict[str, Any]] | None:
    """(tool, args) when the user's words ask Wellbeing directly; the question sent is their words, not a rewrite.
    `text` is the router's cleaned form (end punctuation stripped); `original` is the raw utterance, used when given
    so a question keeps its question mark."""
    t = text.strip()
    m = _ASK.match(t)
    if m:
        q = m.group("q").strip()
        if original:
            om = _ASK.match(original.strip())
            q = om.group("q").strip() if om else q
        return "wellbeing.ask", {"question": q[:1000]}
    m = _DEEP.match(t)
    if m:
        q = m.group("q").strip()
        if original:
            om = _DEEP.match(original.strip())
            q = om.group("q").strip() if om else q
        return "wellbeing.research", {"question": q[:1000], "deep": True}
    if _RESEARCH.match(t):
        return "wellbeing.research", {"question": (original or t).strip()[:1000]}
    return None
