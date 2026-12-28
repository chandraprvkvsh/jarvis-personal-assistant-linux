"""Spoken service status: "status of my services", "is everything running", "kya sab chal raha hai".

`canonical_status_request` maps those spoken forms to "what's running", a phrase the router already answers with
`console.status` for all services (no model call). `spoken_status` turns that tool's summary
("planner running; vitalis stopped; ...") into one sentence to say. Only ids and states are read; the summary holds
nothing else (tools/console.py).
"""

from __future__ import annotations

import re

CANONICAL = "what's running"
_PATTERNS = (
    r"(?:what(?:'s| is) the )?status of (?:my |all (?:of )?(?:my )?|the )?(?:services|apps|tools)",
    r"(?:what(?:'s| is) the )?(?:services?|apps?) status",
    r"(?:is|are) (?:everything|all (?:of )?(?:my |the )?(?:services|apps|tools)|all) (?:running|up|ok|okay|working|fine)",
    r"(?:is|are) (?:my |the )?(?:services|apps|tools) (?:all )?(?:running|up|ok|okay|working|fine)",
    r"(?:kya )?sab (?:kuch )?(?:chal raha hai|chal rha hai|chal rahe hain|theek hai|thik hai|running hai)(?: kya)?",
    r"(?:kya )?(?:saari |sari |sab )?(?:services|apps) (?:chal rahi hain|chal rahe hain|chal raha hai|running hain)(?: kya)?",
)
_STATUS_Q = re.compile(r"^(?:" + "|".join(_PATTERNS) + r")$")
_LEAD = re.compile(r"^(?:(?:hey|ok|okay|so|and|please|tell me|can you tell me|could you tell me)\s+)+")
NAMES = {
    "model-harness": "the model harness",
    "jarvis-computer-use-agent": "jarvis computer use",
    "searxng": "search",
    "work": "the work app",
}
STATE_WORDS = {"running": "running", "stopped": "stopped", "starting": "starting", "unhealthy": "unhealthy"}


def canonical_status_request(text: str) -> str | None:
    """CANONICAL when `text` asks for the state of all services, else None."""
    t = re.sub(r"[^\w\s']", " ", text.lower().replace("’", "'"))
    t = _LEAD.sub("", " ".join(t.split())).strip()
    t = re.sub(r"(?<!\s)\s++(?:please|right now|now)$", "", t)
    return CANONICAL if _STATUS_Q.match(t) else None


def _name(sid: str) -> str:
    return NAMES.get(sid, sid.replace("-", " "))


def _join(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def parse_summary(summary: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for part in summary.split(";"):
        bits = part.strip().split()
        if len(bits) >= 2 and re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", bits[0]):
            out.append((bits[0], bits[1].lower()))
    return out


def spoken_status(summary: str) -> str | None:
    """One sentence from console.status's summary; None when it is not one."""
    items = parse_summary(summary)
    if not items:
        return None
    if len(items) == 1:
        sid, st = items[0]
        n = _name(sid)
        return f"{n[0].upper()}{n[1:]} is {STATE_WORDS.get(st, st)}."
    up = [s for s, st in items if st == "running"]
    if len(up) == len(items):
        return f"All {len(items)} services are running."
    if not up:
        return f"None of your {len(items)} services are running."
    by_state: dict[str, list[str]] = {}
    for sid, st in items:
        if st != "running":
            by_state.setdefault(st, []).append(_name(sid))
    parts = []
    for st, names in by_state.items():
        shown = names if len(names) <= 4 else [*names[:3], f"{len(names) - 3} others"]
        verb = "is" if len(shown) == 1 else "are"
        parts.append(f"{_join(shown)} {verb} {STATE_WORDS.get(st, st)}")
    return f"{len(up)} of {len(items)} services are running; {_join(parts)}."


STATUS_CHUNK_CHARS = 70


def status_chunks(line: str, cap: int = STATUS_CHUNK_CHARS) -> list[str]:
    """The spoken summary in pieces of at most about `cap` characters, cut after ";" and "," only, the count
    first. A summary of 13 services is about 200 characters, and synthesis of one piece that long delayed the first
    audio by 9 s. A short summary is returned whole."""
    if len(line) <= cap:
        return [line]
    out: list[str] = []
    cur = ""
    for piece in re.findall(r"[^;,]+[;,]?\s*", line):
        piece = piece.strip()
        if not piece:
            continue
        if cur and (len(cur) + 1 + len(piece) > cap or cur.endswith(";")):
            out.append(cur)
            cur = piece
        else:
            cur = f"{cur} {piece}".strip()
    if cur:
        out.append(cur)
    return out
