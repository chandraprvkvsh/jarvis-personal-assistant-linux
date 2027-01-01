"""What the user tells Jarvis about themselves, by code and without a model:

- "load my about-me file" saves the ANSWERED sections of ~/Desktop/About-me-for-Jarvis.md as memories and shows them;
- "what do you know about me" lists the saved memories and the About-you settings;
- with guests present these, "remember that ..." and "forget that ..." are refused.

"Remember that ..." and "forget that ..." themselves are the existing memory tools (agent/router.py), and the file goes
into the same store: advice answers read it from there (agent/context_pack.py) under the same consent categories. Secrets
and health details are refused as they are for "remember". The import is LOW, undoable and never offered to a model: the
user's own sentence runs it, a tainted turn waits for a card. The stored action holds counts and ids, never the text.
"""

from __future__ import annotations

import os
import re
import stat
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

from pydantic import BaseModel

from personal_assistant.contracts.events import TextDelta, TurnDone
from personal_assistant.contracts.tools import DataClass, RiskTier, ToolResult, ToolSpec, UndoKind, UndoToken

TOOL = "memory.import_about_me"
FILE_NAME = "About-me-for-Jarvis.md"
MAX_BYTES = 64 * 1024
MAX_FACTS = 60
MAX_FACT = 500  # the memory store's own limit
UNDO_S = 600

GUEST_REFUSAL = (
    "Guest mode is on, so I don't save, forget or show anything about you now. Turn guest mode off first."
)
NOTHING_KNOWN = (
    'I have nothing saved about you yet. Say "remember that I ..." with a fact, or "load my about-me file".'
)
ON_SCREEN = "That is personal, so it is on your screen, not read aloud."

_LEAD = r"^(?:(?:hey|ok|okay|jarvis|please|can you|could you)[ ,]{1,2}){0,3}"
_LOAD = re.compile(
    _LEAD + r"(?:load|import|read|reload) (?:my |the )?about[- ]?me(?:[- ]for[- ]jarvis)?(?:\.md)?"
    r"(?: file| document| note)?(?: (?:again|now|please)){0,2}$"
)
_LIST = re.compile(
    _LEAD
    + r"(?:(?:tell|show) me )?(?:what (?:do|all do|else do) you (?:know|remember) about me|what have you (?:saved|stored|"
    r"remembered) about me|(?:show|list)(?: me)? (?:what|everything) you (?:know|remember) about me)(?: (?:now|please|so far))?$"
)
_REMEMBER = re.compile(r"^(?:please )?(?:remember|don'?t forget|note to self)\b(?! to\b)")


def _norm(text: str) -> str:
    return " ".join(text[:400].lower().replace("\u2019", "'").split()).strip(" .!?")


def asks_load(text: str) -> bool:
    return _LOAD.match(_norm(text)) is not None


def asks_list(text: str) -> bool:
    return _LIST.match(_norm(text)) is not None


def guests_present(conn: Any) -> bool:
    """Guest (privacy) mode from the saved settings. Unreadable: yes."""
    from personal_assistant.announce.store import load_settings

    try:
        return bool(load_settings(conn).privacy_mode)
    except Exception:  # noqa: BLE001 - cannot tell: closed
        return True


def guest_block(memory: Any) -> ToolResult | None:
    """For the memory write tools, whichever path called them (chat, planner, an approved card)."""
    conn = getattr(memory, "conn", None)
    if conn is not None and guests_present(conn):
        return ToolResult(ok=False, summary=GUEST_REFUSAL)
    return None


# ------------------------------------------------------------------------------------------------ the file
@dataclass(frozen=True)
class Parsed:
    facts: list[str]
    unanswered: list[str]


_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*$")
_BULLET = re.compile(r"^(?:[-*+]|\d{1,3}[.)])\s+")
_BOX = re.compile(r"^\[([ xX])\]\s*")
_PROMPT_TAG = re.compile(r"^(?:answer|ans|a|my answer|your answer)\s*:\s*", re.I)
_BLANK = re.compile(
    r"^(?:[\s._\-\u2013\u2014\u2026*]*|n/?a|tbd|todo|to do|\.{2,}|(?:your|my|write your|type your) answer(?: here)?|"
    r"(?:fill|write|type)(?: this| it)?(?: in)?(?: here)?|[\[(<{][^\])>}]*[\])>}])$",
    re.I,
)
_HINT = re.compile(r"^(?:>|(?:e\.g\.|eg|example|for example|hint|tip)\b)", re.I)


def _plain(line: str) -> str:
    return re.sub(r"\*\*|__|`", "", line).strip()


def _label(text: str) -> str:
    text = re.sub(r"^\d{1,3}[.)]\s*", "", _plain(text))
    text = re.sub(r"(?<!\s)\s*\([^()]*\)\s*$", "", text)  # lookbehind: one try per run of spaces
    return text.strip(" :?-\u2013\u2014")[:120]


def _split(line: str) -> tuple[str, str] | None:
    """("label", "value") of "Label: value" or "Question? value"; None for a line that is only text."""
    m = re.match(r"^([^:?]{2,120})(?:\?\s*:?|:)(?:\s+|$)(.*)$", line)
    return (m.group(1), m.group(2).strip()) if m else None


def _pieces(label: str, value: str) -> list[str]:
    """One memory, or several under the same label when the answer is longer than a memory may be."""
    head = f"{label}: " if label else ""
    room = MAX_FACT - len(head)
    out: list[str] = []
    rest = value
    while len(rest) > room:
        cut = max(rest.rfind(sep, 0, room) for sep in (". ", "; ", ", ", " "))
        cut = cut + 1 if cut > 0 else room
        out.append(head + rest[:cut].strip())
        rest = rest[cut:].strip()
    return [*out, head + rest] if rest else out


def parse(text: str) -> Parsed:
    """The answered parts of the file. Text before the first section heading is the instructions and is skipped, as are
    comments, quoted or bracketed or italic hints, unticked boxes and prompts with nothing after them."""
    text = re.sub(r"<!--.*?(?:-->|\Z)", "", text.replace("\r\n", "\n").lstrip("\ufeff"), flags=re.S)
    lines = [ln.strip() for ln in text.split("\n")]
    heads = [i for i, ln in enumerate(lines) if _HEADING.match(ln)]
    # one leading "# Title" over other headings, or over plain "Label: value" lines, is the title and not a question
    if (
        heads
        and lines[heads[0]].startswith("# ")
        and (len(heads) > 1 or any(_split(_plain(_BULLET.sub("", ln))) for ln in lines[heads[0] + 1 :]))
    ):
        lines[heads[0]] = ""
        heads = heads[1:]
    facts: list[str] = []
    unanswered: list[str] = []
    section, body, asked = "", [], []  # type: ignore[var-annotated]
    in_section = not heads

    def close() -> None:
        nonlocal body, asked
        answered = bool(body) or any(v for _, v in asked)
        if body:
            facts.extend(_pieces(section, " ".join(body)))
        for label, value in asked:
            name = (
                f"{section} - {label}"
                if section and label.lower() not in section.lower()
                else (section or label)
            )
            if value:
                facts.extend(_pieces(name, value))
            else:
                unanswered.append(name)
        if section and not answered and not asked:
            unanswered.append(section)
        body, asked = [], []

    for ln in lines:
        head = _HEADING.match(ln)
        if head:
            close()
            section, in_section = _label(head.group(1)), True
            continue
        if not in_section or not ln or _HINT.match(ln):
            continue
        ln = _BULLET.sub("", ln)
        box = _BOX.match(ln)
        if box:
            if box.group(1) == " ":
                continue
            ln = ln[box.end() :]
        if re.fullmatch(r"_[^_]+_|\*[^*]+\*", ln):  # an italic line is a hint
            continue
        ln = _plain(ln)
        tag = _PROMPT_TAG.match(ln)
        if tag:
            value = ln[tag.end() :].strip()
            if value and not _BLANK.match(value):
                if asked and not asked[-1][1]:
                    asked[-1] = (asked[-1][0], value)
                else:
                    body.append(value)
            continue
        if _BLANK.match(ln):
            continue
        pair = _split(ln)
        if pair is not None:
            value = "" if _BLANK.match(pair[1]) or _HINT.match(pair[1]) else pair[1]
            asked.append((_label(pair[0]), value))
        elif asked and not asked[-1][1]:  # the answer on the line under its question
            asked[-1] = (asked[-1][0], ln)
        elif asked:
            asked[-1] = (asked[-1][0], f"{asked[-1][1]} {ln}")
        else:
            body.append(ln)
    close()
    return Parsed(list(dict.fromkeys(facts)), list(dict.fromkeys(unanswered)))


def file_path() -> Path:
    return Path.home() / "Desktop" / FILE_NAME


def read_file(path: Path) -> str:
    """The user's own regular file, no link followed, bounded. ValueError in plain words otherwise."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except FileNotFoundError:
        raise ValueError(f"I found no {FILE_NAME} on your Desktop.") from None
    except OSError:
        raise ValueError(f"I could not open {FILE_NAME} on your Desktop.") from None
    with os.fdopen(fd, "rb") as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid():
            raise ValueError(f"{FILE_NAME} is not a plain file of yours, so I did not read it.")
        raw = f.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError(f"{FILE_NAME} is too long for me to load.")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError(f"{FILE_NAME} is not plain text, so I did not load it.") from None


# ------------------------------------------------------------------------------------------------ the tool
class ImportAboutMe(BaseModel):
    pass


def _key(fact: str) -> str:
    return " ".join(fact.lower().split())


def build_about_me(reg: Any) -> None:
    from personal_assistant.agent.routing.classify import looks_like_injection
    from personal_assistant.security import textsafe
    from personal_assistant.tools.base import FnTool
    from personal_assistant.tools.definitions import remember_refusal

    async def run(a: ImportAboutMe, ctx: Any) -> ToolResult:
        memory = ctx.env.memory
        if memory is None:
            return ToolResult(ok=False, summary="Memory is not available.")
        if (no := guest_block(memory)) is not None:
            return no
        try:
            parsed = parse(read_file(file_path()))
        except ValueError as exc:
            return ToolResult(ok=False, summary=str(exc))
        have = {_key(m.text) for m in await memory.list_items() if m.text}
        saved: list[str] = []
        ids: list[int] = []
        known = 0
        refused: list[str] = []
        for raw in parsed.facts[:MAX_FACTS]:
            try:
                fact = textsafe.clean_text(raw, single_line=True)
            except textsafe.HiddenOnly:
                continue
            if _key(fact) in have:
                known += 1
                continue
            if remember_refusal(fact) is not None or looks_like_injection(fact):
                refused.append(fact.split(":", 1)[0][:80] if ":" in fact else "one line")
                continue
            item = await memory.create(fact, kind="fact", origin="user")
            have.add(_key(fact))
            saved.append(fact)
            ids.append(item.id)
        n = len(saved)
        summary = f"Saved {n} fact{'' if n == 1 else 's'} from your about-me file."
        if known:
            summary += f" {known} {'was' if known == 1 else 'were'} already saved."
        return ToolResult(
            ok=True,
            summary=summary,
            data={
                "saved": saved,
                "refused": list(dict.fromkeys(refused)),
                "unanswered": len(parsed.unanswered),
                "left_out": max(0, len(parsed.facts) - MAX_FACTS),
            },
            undo=UndoToken(tool=TOOL, payload={"ids": ids}, expires_utc=int(time.time()) + UNDO_S)
            if ids
            else None,
        )

    async def undo(token: UndoToken, ctx: Any) -> ToolResult:
        n = 0
        for i in token.payload.get("ids") or []:
            try:
                await ctx.env.memory.delete(int(i))
                n += 1
            except KeyError:  # forgotten by the user since
                continue
        return ToolResult(ok=True, summary=f"Forgot {n} fact{'' if n == 1 else 's'} from your about-me file.")

    reg.register(
        FnTool(
            ToolSpec(
                name=TOOL,
                description="Save the answered parts of the user's about-me file as memories. Local, undoable.",
                args_model=ImportAboutMe,
                tier=RiskTier.LOW,
                data_class=DataClass.GENERAL,
                source="memory",
                undo=UndoKind.LOCAL,
                model_callable=False,
            ),
            run,
            lambda a: f"Save the answers in {FILE_NAME} (on your Desktop) to memory",
            undo,
        )
    )


# ------------------------------------------------------------------------------------------------ the turn
def _personal(a: Any, turn_id: UUID, cid: str, text: str, source: str) -> list[Any]:
    """The user's facts, for the user only: never replayed to a model, never read aloud, never for guests."""
    from personal_assistant.agent.loop import PRIVATE_NOTE_MARK

    spoken = source == "voice"
    mid = a._save(cid, "assistant", f"{ON_SCREEN}\n{text}" if spoken else text, source="router")
    a._tag(mid, [PRIVATE_NOTE_MARK])
    if not spoken:
        return [TextDelta(turn_id=turn_id, text=text), TurnDone(turn_id=turn_id, message_id=mid)]
    shown = " ".join(text.replace("[", "(").replace("]", ")").split())
    return [
        TextDelta(turn_id=turn_id, text=ON_SCREEN),
        TextDelta(
            turn_id=turn_id, text=f"\n[memory.about_me: {shown}]\n"
        ),  # shown, never spoken (voice/session.py)
        TurnDone(turn_id=turn_id, message_id=mid),
    ]


def _hide_from_transcript(a: Any, facts: list[str]) -> None:
    """With the vault on, a remembered sentence is not kept in plain text in the chat (as for memory.remember)."""
    if a.store._vault() is not None:
        a.store.turn_remembered.extend(facts)


async def _list(a: Any) -> tuple[str, list[str]]:
    from personal_assistant.agent.quality import about_you

    items = [m for m in await a.memory.list_items_safe() if m.text]
    profile = about_you.summary(about_you.get(a.settings))
    lines = [f"From your settings: {profile}."] if profile else []
    if items:
        lines.append(f"Saved about you ({len(items)}):")
        lines += [f"- {' '.join(m.text.split())}" for m in items[:MAX_FACTS]]
        if len(items) > MAX_FACTS:
            lines.append(f"{len(items) - MAX_FACTS} more are on the Memory page.")
        lines.append('To remove one, say "forget that" and the fact.')
    return ("\n".join(lines) or NOTHING_KNOWN), [m.text for m in items]


async def handle(
    a: Any, turn_id: UUID, cid: str, text: str, source: str, tts_recent: bool
) -> list[Any] | None:
    """The turn's events, or None when this is not one of these requests."""
    from personal_assistant.agent import router

    if a.memory is None:
        return None
    load, listing = asks_load(text), asks_list(text)
    if guests_present(a.conn) and (
        load or listing or _REMEMBER.match(_norm(text)) or router.forget_query(text) is not None
    ):
        done: list[Any] = a._reply_events(turn_id, cid, GUEST_REFUSAL)
        return done
    if listing:
        reply, facts = await _list(a)
        _hide_from_transcript(a, facts)
        return _personal(a, turn_id, cid, reply, source)
    if not load or a.registry.get(TOOL) is None:
        return None
    evs, res, pending = await a._dispatch(
        turn_id, cid, TOOL, ImportAboutMe(), tainted=tts_recent, actor="router", origin="router"
    )
    if pending:
        wait = f"I need your approval for that: {res.summary}. Approve it on the screen."
        return [*evs, *a._reply_events(turn_id, cid, wait)]
    if not res.ok or not isinstance(res.data, dict):
        return [*evs, *a._reply_events(turn_id, cid, res.summary)]
    d = res.data
    lines = [res.summary, *(f"- {f}" for f in d["saved"])]
    if d["refused"]:
        lines.append(
            f"Not saved (health details, passwords or instructions are not kept in memory): {', '.join(d['refused'])}."
        )
    if d["unanswered"]:
        lines.append(f"Skipped, no answer yet: {d['unanswered']}.")
    if d["left_out"]:
        lines.append(f"{d['left_out']} more did not fit in one go and were not saved.")
    if d["saved"]:
        lines.append('Say "undo that" to take it back, or "forget that" and a fact to remove one.')
    _hide_from_transcript(a, d["saved"])
    return [*evs, *_personal(a, turn_id, cid, "\n".join(lines), source)]
