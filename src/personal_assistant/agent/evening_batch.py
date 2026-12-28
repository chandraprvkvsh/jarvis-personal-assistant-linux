"""The evening review's answers as ONE batch in typed chat.

Before: each answer was proposed in its own turn and a typed "yes" approved only the action of the turn just before, so
"answer, answer, answer, yes" saved the last answer and left two pending. Now, after the last question, the user gets one
read-back of every pending answer of this review (numbered), and:

- "yes" / "haan" saves all of them; "yes 2" saves only number 2;
- "no 2" (or "drop 2", "cancel 2") rejects number 2;
- "change 2 to <text>" rejects number 2 and proposes the new text for the same question (then the list is read back).

Only class-A evening answers qualify: tool `rituals.evening_answer` proposed with origin "evening" (the user's own typed
words), never a private one (health / relationship: origin "evening_private", screen approval only). The batch is this
conversation's pending answers proposed within BATCH_WINDOW_S. Everything goes through the normal approval service.
"""

from __future__ import annotations

import json
import re
import weakref
from typing import Any
from uuid import UUID

from personal_assistant.agent.actions import ActionError
from personal_assistant.data.db import now

TOOL = "rituals.evening_answer"
BATCH_WINDOW_S = 1800
READBACK_MARK = "Waiting for your yes:"
_QUESTION_WORDS = {"well": "What went well", "open": "Still open", "letgo": "Let go of"}
_DROP = re.compile(r"^(?:no|nahi|drop|cancel|remove|delete|skip)\s+(?:number\s+)?([1-9])$")
_CHANGE = re.compile(
    r"^(?:change|edit|replace|make)\s+(?:number\s+)?([1-9])\s+(?:to|into|as|:)\s*(.{1,1000})$", re.I | re.S
)


def pending(assistant: Any, cid: str) -> list[Any]:
    """This conversation's pending class-A evening answers, oldest first (the read-back numbering)."""
    rows = assistant.conn.execute(
        "SELECT id, tool, args_json, preview, created_utc FROM actions WHERE conversation_id=? AND tool=? "
        "AND status='proposed' AND created_utc>=? ORDER BY created_utc, rowid",
        (cid, TOOL, now() - BATCH_WINDOW_S),
    ).fetchall()
    out = []
    for r in rows:
        try:
            args = json.loads(r["args_json"] or "{}")
        except ValueError:
            continue
        if not isinstance(args, dict) or args.get("category") in {"health", "relationship", "mental_health"}:
            continue
        if assistant._proposal_origin(str(r["id"])) != "evening":
            continue
        out.append(r)
    return out


def _text(row: Any) -> tuple[str, str]:
    args = json.loads(row["args_json"] or "{}")
    return str(args.get("question", "")), str(args.get("text", ""))


def readback(assistant: Any, cid: str) -> str | None:
    """The one read-back of every pending answer, or None when fewer than two are waiting (the single-answer wording
    stays as it was)."""
    rows = pending(assistant, cid)
    if len(rows) < 2:
        return None
    items = []
    for i, r in enumerate(rows, 1):
        q, t = _text(r)
        items.append(f"{i}. {_QUESTION_WORDS.get(q, q)}: \u201c{t}\u201d")  # whole: one yes saves it all
    _mark_shown(assistant, cid)
    return (
        f"{READBACK_MARK} " + " ".join(items) + f" Say yes to save all {len(rows)}, 'yes 2' to save one, "
        "'no 2' to drop one, or 'change 2 to ...' to edit one."
    )


# Which typed turn showed the read-back, and the last two typed turns seen, per assistant and conversation. In memory
# only: no transcript is read (the `messages` table has a fixed list of readers, see test_crisis_history.py).
_SHOWN: weakref.WeakKeyDictionary[Any, dict[str, int]] = weakref.WeakKeyDictionary()
_SEEN: weakref.WeakKeyDictionary[Any, dict[str, tuple[int, int]]] = weakref.WeakKeyDictionary()


def _note_turn(assistant: Any, cid: str, umid: int) -> None:
    seen = _SEEN.setdefault(assistant, {})
    last = seen.get(cid, (0, 0))
    if last[1] != umid:
        seen[cid] = (last[1], umid)


def _mark_shown(assistant: Any, cid: str) -> None:
    cur = _SEEN.get(assistant, {}).get(cid, (0, 0))[1]
    _SHOWN.setdefault(assistant, {})[cid] = cur


def _after_readback(assistant: Any, cid: str, umid: int) -> bool:
    """True when the typed turn just before this one ended with the read-back (or an edit of it)."""
    _note_turn(assistant, cid, umid)
    prev = _SEEN.get(assistant, {}).get(cid, (0, 0))[0]
    return prev != 0 and _SHOWN.get(assistant, {}).get(cid) == prev


async def typed_yes(
    assistant: Any, turn_id: UUID, cid: str, n: str | None, umid: int, prev_tools: set[str]
) -> Any:
    """A typed yes right after an evening answer or the read-back. None = not an evening batch (the usual typed-yes path
    decides)."""
    shown = _after_readback(assistant, cid, umid)
    if TOOL not in prev_tools and not shown:
        return None
    rows = pending(assistant, cid)
    if len(rows) < 2 and not shown:
        return None  # one answer waiting: the single typed-yes path (and its "Next:" question) handles it
    if not rows:
        return None
    if n is not None:
        if int(n) > len(rows):
            return assistant._reply_events(
                turn_id, cid, f"There is no number {n} waiting. Type 'yes 1' to pick one."
            )
        rows = [rows[int(n) - 1]]
    done, failed = [], 0
    for r in rows:
        try:
            rec = await assistant.env.approvals.approve(UUID(str(r["id"])), via="typed_yes")
        except ActionError:
            failed += 1
            continue
        if rec.status == "succeeded":
            done.append(_QUESTION_WORDS.get(_text(r)[0], "answer").lower())
        else:
            failed += 1
    msg = f"Done. Saved {len(done)} evening answer{'s' if len(done) != 1 else ''}" + (
        f" ({', '.join(done)})." if done else "."
    )
    if failed:
        msg += f" {failed} did not go through; they are on the screen."
    left = pending(assistant, cid)
    if left:
        msg += f" {len(left)} still waiting."
    wait = assistant._evening_wait.get(cid)
    if wait and wait[0]:
        msg += f" Next: {wait[0][0][1]}"
    return assistant._reply_events(turn_id, cid, msg)


async def edit(assistant: Any, turn_id: UUID, cid: str, text: str, umid: int, tts_recent: bool) -> Any:
    """'no 2' / 'change 2 to ...' right after the read-back (or after a previous edit). None = not an edit."""
    after = _after_readback(
        assistant, cid, umid
    )  # every typed turn passes here first: it also counts the turn
    low = " ".join(text.strip().rstrip(".!").split())
    drop, change = _DROP.match(low.lower()), _CHANGE.match(low)
    if (drop is None and change is None) or not after:
        return None
    rows = pending(assistant, cid)
    k = int((drop or change).group(1))  # type: ignore[union-attr]
    if not 1 <= k <= len(rows):
        return assistant._reply_events(turn_id, cid, f"There is no number {k} waiting.")
    target = rows[k - 1]
    q, old = _text(target)
    try:
        await assistant.env.approvals.reject(UUID(str(target["id"])))
    except ActionError:
        return assistant._reply_events(turn_id, cid, "That answer could not be changed; it is on the screen.")
    out: list[Any] = []
    if change is not None:
        new = change.group(2).strip()
        evs, refusal, _dup = await assistant._propose(
            turn_id, cid, TOOL, {"question": q, "text": new[:1000], "category": json.loads(target["args_json"]).get("category", "general")},
            tainted=tts_recent, origin="evening",
        )  # fmt: skip
        out += list(evs)
        head = refusal or f"Changed {k}: \u201c{old[:120]}\u201d is now \u201c{new[:200]}\u201d."
    else:
        head = f"Dropped {k}: \u201c{old[:120]}\u201d."
    rb = readback(assistant, cid)
    left = pending(assistant, cid)
    if rb is not None:
        msg = f"{head} {rb}"
    elif left:
        q1, t1 = _text(left[0])
        _mark_shown(assistant, cid)
        msg = f"{head} {READBACK_MARK} 1. {_QUESTION_WORDS.get(q1, q1)}: \u201c{t1}\u201d Say yes to save it."
    else:
        msg = f"{head} Nothing else is waiting."
    out += assistant._reply_events(turn_id, cid, msg, tainted=tts_recent)
    return out
