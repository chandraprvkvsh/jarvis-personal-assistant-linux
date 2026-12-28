"""Rules-first natural language for the Jarvis Console and dev-tool tools (no model involved).

`parse(raw, text)` turns "start the planner", "is vitalis up", "stop everything", "planner start karo", "open gmail",
"scan this trace file ~/x.jsonl" into a typed router `Match` (console.status|start|stop|open, models.check, voicelog.status,
desk.open, desk.switch_window, desk.status, trace.scan) or into a `Reply` (a clarifying question, a refusal, "no action").
It returns None when the sentence is not clearly about these tools, so the rest of the router (and then the model) decides.

Design rules (safety only grows):
- Closed vocabulary. Every word must be a known verb, a known service alias, or a filler. A sentence with any other word is
  not ours (None), except the target of "open X" / "switch to X", which is a plain app name for the approval card.
- A Match built here is only a request: it runs through the same `_dispatch` as every other call, so tier, kill switch,
  consent, taint and the approval card apply unchanged. Nothing here approves anything.
- Negations ("don't start..."), questions ("how do I start..."), conditionals ("start it if...") and vague targets ("start
  it", "open the thing") never produce an action tool.
- Text from tools (titles, hints, logs, voicelog or trace output) never reaches this module: only the user's own sentence does.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from personal_assistant.agent.router import Match, Reply

MAX_STEPS = 5
LEGACY = {"business hub": "business_hub", "focus shield": "focus_shield"}


def _registry_legacy() -> frozenset[str]:
    """Legacy app ids the user has switched on in config.toml (off by default; `work` replaces them)."""
    try:
        from personal_assistant.console import load_registry

        reg = load_registry()
        return frozenset(s.id for s in reg.all() if s.id in LEGACY.values() and s.enabled)
    except Exception:
        return frozenset()


# Tests and the eval runner replace this so the user's real config never changes a result.
LEGACY_ENABLED: Callable[[], frozenset[str]] = _registry_legacy

# ---- vocabulary --------------------------------------------------------------------------------------------------
START, STOP, OPEN, STATUS, SWITCH, CLOSE = "start", "stop", "open", "status", "switch", "close"

_VERBS: dict[str, list[str]] = {
    START: [
        "start",
        "strat",
        "satrt",
        "startt",
        "staart",
        "run",
        "launch",
        "boot",
        "begin",
        "fire up",
        "spin up",
        "turn on",
        "switch on",
        "power on",
        "kick off",
        "start up",
        "chalu",
        "chalao",
        "chala",
        "shuru",
        "on karo",
        "on kar",
        "chalu karo",
        "chalu kar",
        "start karo",
        "start kar",
    ],
    STOP: [
        "stop",
        "stpo",
        "sotp",
        "stoop",
        "kill",
        "shut down",
        "shutdown",
        "shut off",
        "turn off",
        "switch off",
        "power off",
        "take down",
        "halt",
        "band",
        "bund",
        "bandh",
        "bnd",
    ],
    OPEN: [
        "open",
        "opne",
        "oepn",
        "opem",
        "pull up",
        "take me to",
        "go to",
        "kholo",
        "khol",
        "kholna",
        "dikhao",
        "dikha",
    ],
    SWITCH: ["switch to", "alt tab to", "jump to"],
    CLOSE: ["close", "restart", "reboot", "reload", "bounce"],
    STATUS: [
        "status",
        "check",
        "check on",
        "check if",
        "check whether",
        "test",
        "ping",
        "see if",
        "tell me if",
        "how is",
        "how's",
        "hows",
    ],
}
# State words: "is vitalis up/running/alive". "up" and "on" are only fillers once a real verb is present.
_STATE = {
    "up",
    "running",
    "alive",
    "online",
    "live",
    "working",
    "ok",
    "okay",
    "down",
    "healthy",
    "reachable",
    "responding",
    "available",
    "active",
    "started",
    "stopped",
}
_STATE_PHRASES: list[tuple[str, ...]] = [
    ("chal", "raha"),
    ("chal", "rha"),
    ("chal", "rahi"),
    ("chal", "rahe"),
    ("chalu", "hai"),
    ("chalu", "hain"),
    ("up", "hai"),
    ("running", "hai"),
    ("on", "hai"),
    ("theek", "hai"),
    ("thik", "hai"),
]
_WEAK_FILLER_STATE = {"up", "on"}
_NEG = {
    "dont",
    "don't",
    "never",
    "nahi",
    "nahin",
    "nhi",
    "mat",
    "cancel",
    "skip",
    "later",
    "avoid",
    "without",
    "not",
    "nevermind",
    "forget",
    "ignore",
    "wait",
}
_HOLD = {"leave", "keep"}
_NEG_PHRASES: list[tuple[str, ...]] = [
    ("do", "not"),
    ("no", "need"),
    ("not", "now"),
    ("never", "mind"),
    ("baad", "mein"),
    ("rehne", "do"),
    ("abhi", "nahi"),
]
_WHY = [
    "why",
    "kyun",
    "kyu",
    "kyon",
    "how come",
    "what happened",
    "kya hua",
    "what went wrong",
    "what's wrong with",
    "whats wrong with",
]
_VAGUE = {
    "it",
    "that",
    "this",
    "thing",
    "one",
    "something",
    "them",
    "those",
    "these",
    "ye",
    "yeh",
    "woh",
    "wo",
    "isko",
    "usko",
    "wahi",
    "stuff",
}
_MODAL = {"can", "could", "would", "will", "sakte", "sakta", "sakti"}
_FILL = {
    "the",
    "a",
    "an",
    "my",
    "mine",
    "our",
    "your",
    "me",
    "for",
    "to",
    "of",
    "app",
    "apps",
    "application",
    "service",
    "services",
    "server",
    "servers",
    "tool",
    "tools",
    "dashboard",
    "please",
    "pls",
    "plz",
    "kindly",
    "just",
    "now",
    "right",
    "away",
    "abhi",
    "jaldi",
    "zara",
    "bhai",
    "yaar",
    "ek",
    "baar",
    "mera",
    "meri",
    "mere",
    "apna",
    "apni",
    "apne",
    "ko",
    "ka",
    "ki",
    "ke",
    "se",
    "kar",
    "karo",
    "karna",
    "kardo",
    "do",
    "de",
    "dena",
    "dijiye",
    "kijiye",
    "karein",
    "krdo",
    "hai",
    "hain",
    "he",
    "h",
    "na",
    "toh",
    "bhi",
    "ho",
    "you",
    "i",
    "want",
    "need",
    "like",
    "wanna",
    "let",
    "us",
    "we",
    "be",
    "again",
    "also",
    "okay",
    "ok",
    "hey",
    "hi",
    "assistant",
    "jarvis_",
    "on",
    "up",
    "tum",
    "aap",
    "mujhe",
    "hamara",
    "hamari",
    "sir",
    "boss",
    "is",
    "are",
    "was",
    "kya",
}
_ALL: list[tuple[str, ...]] = [
    ("everything",),
    ("all",),
    ("sab", "kuch"),
    ("sab",),
    ("sabhi",),
    ("saare",),
    ("saari",),
    ("sara",),
    ("every", "app"),
    ("every", "service"),
]
_WINDOW_WORDS = {"window", "app", "application", "tab", "screen", "site", "website", "page", "program"}
_OPEN_BLOCK = {  # assistant data words: not desktop apps. "open my notes" is a notes request, not a window.
    "note",
    "notes",
    "reminder",
    "reminders",
    "memory",
    "memories",
    "goal",
    "goals",
    "deal",
    "deals",
    "investor",
    "investors",
    "calendar",
    "agenda",
    "schedule",
    "today",
    "pipeline",
}

# alias phrase -> service key. "strong" aliases name a service by themselves; "weak" ones are ordinary words
# ("work", "search", "tasks", "journal") and only count for open/status sentences with nothing else in them.
_STRONG: dict[tuple[str, ...], str] = {}
_WEAK: dict[tuple[str, ...], str] = {}


def _alias(table: dict[tuple[str, ...], str], sid: str, *phrases: str) -> None:
    for p in phrases:
        table[tuple(p.split())] = sid


_alias(
    _STRONG,
    "planner",
    "planner",
    "planer",
    "plannr",
    "momentum",
    "task app",
    "tasks app",
    "task manager",
    "planner app",
)
_alias(_WEAK, "planner", "tasks", "task list")
_alias(
    _STRONG,
    "vitalis",
    "vitalis",
    "vitails",
    "vitlis",
    "vitals",
    "health log",
    "health logs",
    "health tracker",
    "health app",
    "vitalis app",
)
_alias(
    _STRONG,
    "work",
    "work app",
    "work service",
    "work server",
    "work dashboard",
    "business hub",
    "businesshub",
    "focus shield",
    "focusshield",
    "pipeline",
    "main dashboard",
)
_alias(_WEAK, "work", "work")
_alias(_STRONG, "wellbeing", "wellbeing", "well being", "wellbeing app", "wellness", "welbeing")
_alias(_STRONG, "searxng", "searxng", "search engine", "search service", "search server", "search app")
_alias(_WEAK, "searxng", "search")
_alias(_STRONG, "voicelog", "voicelog", "murmer", "voicelog app", "journal app", "journaling app")
_alias(_WEAK, "voicelog", "journal", "journaling")
_alias(
    _STRONG,
    "model",
    "model",
    "models",
    "qwen",
    "llm",
    "language model",
    "local model",
    "qwen server",
    "llm server",
    "model server",
    "model endpoint",
    "my model",
)
_alias(_STRONG, "model-harness", "model harness", "harness", "mh")
_alias(_STRONG, "tracefence", "tracefence", "trace fence")
_alias(_STRONG, "jarvis", "jarvis", "jarvis desk", "jarvis computer use")

_FUZZY_WORDS = {
    "planner": "planner",
    "vitalis": "vitalis",
    "wellbeing": "wellbeing",
    "tracefence": "tracefence",
    "voicelog": "voicelog",
    "momentum": "momentum",
}

NO_PAGE = {"tracefence", "model-harness", "jarvis"}  # command-line tools: nothing to open in a browser
TITLES = "planner, vitalis, work, wellbeing, search, voicelog"
_FILE_WORDS = {
    "this",
    "the",
    "my",
    "that",
    "agent",
    "trace",
    "traces",
    "file",
    "log",
    "jsonl",
    "ndjson",
    "at",
    "in",
    "on",
    "from",
    "for",
    "with",
    "tracefence",
    "a",
}
_TRACE_EXT = (".jsonl", ".ndjson", ".json")
_PATH_OK = re.compile(r"^[A-Za-z0-9_./~@+-]{1,1024}$")


def _damerau1(a: str, b: str) -> bool:
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        diff = [i for i in range(len(a)) if a[i] != b[i]]
        if len(diff) == 1:
            return True
        return (
            len(diff) == 2
            and diff[1] == diff[0] + 1
            and a[diff[0]] == b[diff[1]]
            and a[diff[1]] == b[diff[0]]
        )
    s, t = (a, b) if len(a) < len(b) else (b, a)
    i = 0
    while i < len(s) and s[i] == t[i]:
        i += 1
    return s[i:] == t[i + 1 :]


# ---- scanning ------------------------------------------------------------------------------------------------------
@dataclass
class _Seg:
    verb: str | None = None
    svcs: list[str] = field(default_factory=list)
    weak: list[str] = field(default_factory=list)
    unk: list[str] = field(default_factory=list)
    states: list[str] = field(default_factory=list)
    vague: bool = False
    neg: bool = False
    modal: bool = False
    why: bool = False
    hold: bool = False
    verb_count: int = 0
    tokens: list[str] = field(default_factory=list)


def _phrases() -> dict[str, list[tuple[tuple[str, ...], str, str]]]:
    by_first: dict[str, list[tuple[tuple[str, ...], str, str]]] = {}

    def add(phrase: tuple[str, ...], kind: str, val: str) -> None:
        by_first.setdefault(phrase[0], []).append((phrase, kind, val))

    for v, words in _VERBS.items():
        for w in words:
            add(tuple(w.split()), "V", v)
    for w in _WHY:
        add(tuple(w.split()), "WHY", "")
    for p in _NEG_PHRASES:
        add(p, "NEG", "")
    for p in _STATE_PHRASES:
        add(p, "STATE", "-".join(p))
    for p in _ALL:
        add(p, "SVC", "all")
    for p, sid in _STRONG.items():
        add(p, "SVC", sid)
    for p, sid in _WEAK.items():
        add(p, "WEAK", sid)
    for lst in by_first.values():
        lst.sort(key=lambda x: -len(x[0]))
    return by_first


_BY_FIRST = _phrases()


def _scan(tokens: list[str]) -> _Seg:
    seg = _Seg(tokens=list(tokens))
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        hit = None
        for phrase, kind, val in _BY_FIRST.get(tok, ()):
            if tuple(tokens[i : i + len(phrase)]) == phrase:
                hit = (phrase, kind, val)
                break
        if hit is None:
            # one-letter slips in a service name or in "start" ("strat", "plannr", "vitails")
            if len(tok) >= 6:
                for word, sid in _FUZZY_WORDS.items():
                    if _damerau1(tok, word):
                        hit = ((tok,), "SVC", {"momentum": "planner"}.get(sid, sid))
                        break
            if hit is None and len(tok) >= 5 and _damerau1(tok, "start"):
                hit = ((tok,), "V", START)
        if hit is not None:
            phrase, kind, val = hit
            i += len(phrase)
            if kind == "V":
                if val == STATUS and seg.verb not in (None, STATUS):
                    continue  # "is"/"are" next to a real verb: a question marker, not the verb
                if val != STATUS or seg.verb is None:
                    seg.verb = val
                seg.verb_count += 1 if val != STATUS else 0
            elif kind == "SVC":
                if val not in seg.svcs:
                    seg.svcs.append(val)
            elif kind == "WEAK":
                seg.weak.append(val)
            elif kind == "NEG":
                seg.neg = True
            elif kind == "WHY":
                seg.why = True
            elif kind == "STATE":
                seg.states.append(val)
            continue
        i += 1
        if tok in _STATE:
            seg.states.append(tok)
        elif tok in _NEG:
            seg.neg = True
        elif tok in _HOLD:
            seg.neg = True
            seg.hold = True
        elif tok in _VAGUE:
            seg.vague = True
        elif tok in _MODAL:
            seg.modal = True
        elif tok in _FILL:
            continue
        else:
            seg.unk.append(tok)
    return seg


# ---- normalising ---------------------------------------------------------------------------------------------------
_LEAD = re.compile(
    r"^(?:(?:please|pls|plz|kindly|hey|hi|ok|okay|yo|bhai|yaar|assistant|just|so|well|and|now|um+|uh+|"
    r"(?:can|could|would|will) you(?: please)?|would you mind|i(?:'d| would) like you to|i want you to|i need you to|go ahead and|"
    r"i(?:'d| would) like to|i want to|i wanna|i need to|let me|lemme|i'm going to|im going to|"
    r"kya tum|kya aap|tum|aap)[, ]+)+"
)
# The leading `\s*` is entered once per whitespace run: from a run's start (`(?<!\s)`, possessive) or, right after the
# previous separator ate the run, with no leading space at all (`(?<=\s)`). The old `\s*` restarted at every space of a
# run (quadratic: 50k spaces never finished). Every separator starts with a non-space, so the splits are identical.
_SPLIT = re.compile(
    r"(?:(?<!\s)\s*+|(?<=\s))"
    r"(?:,|;|&|\band then\b|\bthen\b|\band\b|\baur\b|\bphir\b|\bplus\b|\bafter that\b|\buske baad\b)\s*"
)
_INTENT = re.compile(
    r"^(?:i need|i want|i'd like|get|make sure|ensure|keep|have)\s+(.+?)(?:\s+(?:is|are|to be))?\s+"
    r"(?:up|running|started|up and running|alive|on|going)$"
)
_STATUS_ALL = re.compile(
    r"^(?:(?:the )?console )?status$|^(?:show |check |get |give me )?(?:the )?(?:console |apps? |services? |overall )?status"
    r"(?: of (?:everything|all|all apps|all services))?$"
    r"|^(?:what(?:'s| is| are)|which (?:apps|services|tools)(?: are)?|show me what(?:'s| is)?|list what(?:'s| is)?) (?:currently |all )?"
    r"(?:running|up and running|started|up)(?: right now| now)?$"
    r"|^(?:kya|what) (?:kya )?(?:chal raha hai|chal rha hai|running hai)$|^what(?:'s| is) running$"
    # "status of my services" (voice asks it this way): the services as a whole, never one named thing
    r"|^(?:what(?:'s| is) the )?status of (?:my |the |all (?:of )?(?:my )?)?(?:services|apps|tools)$"
)
_INFO_Q = re.compile(
    r"^(?:how (?:do|can|to|would|should|did|does|could)|how-to|should i|shall i|what if|what happens|what does|what is|what's|whats|what are|"
    r"why (?:should|would|do|does|is it|are)|when (?:does|do|will|should|did)|where (?:do|can|does|is)|do i need|do you need|"
    r"is it (?:safe|ok|okay|fine|worth)|can i|could i|may i|may we|tell me about|explain|describe|who|which)\b"
)
_MEMO = re.compile(
    r"^(?:remember|don'?t forget|dont forget|note|remind|add|new|create|todo|to-do|task|log|jot|quick|mark|snooze|done|i finished|"
    r"finished|completed|complete|schedule|set|email|send|write|draft|buy|call)\b"
)
_CONDITIONAL = re.compile(r"\b(?:if|unless|when|once|after|before|until|in case|agar|jab)\b")
# A request for a LIST of the user's tasks. "open" before a task noun is an adjective ("my open tasks"),
# "without a date" is not a negation. A command ("open my tasks", "open the planner", "tasks dikhao") starts with its
# verb or has no listing word, so it is not matched here.
_TASK_NOUN = r"(?:tasks?|to ?dos?|todo list|items?|loops?|kaam|task list)"
_TASK_LISTING = re.compile(
    rf"^(?!(?:open|opne|oepn|kholo|khol|pull up|go to|take me to|start|stop|close)\b)"
    r"(?!.*\b(?:can|could|should) (?:wait|slip|be (?:dropped|pushed|postponed|skipped))\b)"  # a judgement, not a list
    rf"(?=.*\b{_TASK_NOUN}\b)"
    r"(?=.*\b(?:open|pending|summar(?:y|i[sz]e)|list|recap|count|how many|kitne|kaunse|which|saare|sab|all|any|"
    r"without|dates?|due|undated|dated|deadlines?|plate|everything|kya kya)\b)"
)


def _task_listing(s: str) -> bool:
    return bool(_TASK_LISTING.match(s))


def _norm(raw: str) -> str:
    s = raw.lower().replace("\u2019", "'")
    s = re.sub(r"[\"\u201c\u201d`]", "", s)
    s = re.sub(r"(?<=[a-z])[-_](?=[a-z])", " ", s)
    s = re.sub(r"[?!]+", " ", s)
    s = re.sub(r"\.+(?=\s|$)", " ", s)
    s = re.sub(r"[^a-z0-9'.&,;/ ]", " ", s)
    return re.sub(r"\s+", " ", s).strip(" ,;")


def _tok(s: str) -> list[str]:
    return [t.rstrip(".") for t in re.findall(r"[a-z0-9][a-z0-9.']*|[/]", s) if t.rstrip(".")]


def _reply(text: str, kind: str) -> Reply:
    from personal_assistant.agent.router import Reply

    return Reply(text, kind)


def _match(tool: str, args: dict[str, Any], kind: str = "console") -> Match:
    from personal_assistant.agent.router import Match

    return Match(tool, args, kind)


def service_names(text: str) -> set[str]:
    """Service ids the user's own words name ('all' for everything). Used by the grounding check for console.start."""
    out: set[str] = set()
    norm = _norm(text)
    toks = _tok(norm)
    seg = _scan(toks)
    legacy = LEGACY_ENABLED()
    for s in [*seg.svcs, *seg.weak]:
        out.add(s)
    for phrase, sid in LEGACY.items():
        if phrase in norm:
            out.add(sid if sid in legacy else "work")
    for w in toks:
        if w in {"planner", "vitalis", "work", "wellbeing", "voicelog", "searxng", "tracefence", "assistant"}:
            out.add(w)
    if "jarvis" in out:
        out.add("jarvis-computer-use-agent")
    if "model harness" in norm:
        out.add("model-harness")
    return out


def _ids_for(key: str) -> str:
    return {"jarvis": "jarvis-computer-use-agent"}.get(key, key)


# ---- trace.scan ----------------------------------------------------------------------------------------------------
_TRACE_NEG = re.compile(
    r"^(?:please\s+)?(?:don'?t|dont|do not|never|no need to)\s+(?:scan|audit|analy[sz]e|inspect)\b", re.I
)
_TRACE_RE = re.compile(
    r"^(?:(?:can|could|would|will) you\s+)?(?:please\s+)?(?:(?:pls|plz|kindly)\s+)?"
    r"(scan|audit|analy[sz]e|inspect|check|tracefence(?: scan)?|run tracefence (?:on|over))\s+(.+)$",
    re.I,
)


def _trace(raw: str) -> Match | Reply | None:
    t = raw.strip().rstrip("?.!").strip()
    if _TRACE_NEG.match(t):
        return _reply("Okay, I will not scan anything.", "no_action")
    m = _TRACE_RE.match(t)
    if not m:
        return None
    verb, rest = m.group(1).lower(), m.group(2).strip()
    if re.search(r"[;&|$`<>()\\\n]", rest):
        return _reply("I only scan one plain file path. Nothing was scanned.", "refuse")
    words = rest.split()
    if not words:
        return None
    last = words[-1]
    pathlike = "/" in last or last.startswith("~") or last.lower().endswith(_TRACE_EXT)
    head = [w.lower() for w in words[:-1]] if pathlike else [w.lower() for w in words]
    if any(w not in _FILE_WORDS for w in head):
        return None
    if not pathlike:
        trace_ish = any(
            w in {"trace", "traces", "jsonl", "ndjson", "tracefence"} for w in head
        ) or verb.startswith(("trace", "run"))
        if not trace_ish:
            return None  # "check planner", "scan my notes": not a trace request
        return _reply("Which trace file? Give me its full path (a .jsonl, .ndjson or .json file).", "clarify")
    if not _PATH_OK.match(last):
        return _reply(
            "I can only scan a plain file path (letters, digits, / . _ - ~). Nothing was scanned.", "refuse"
        )
    if ".." in last.split("/"):
        return _reply("I will not follow '..' in a path. Give me the full path to the file.", "refuse")
    if not last.lower().endswith(_TRACE_EXT):
        return _reply(
            "I only scan .jsonl, .ndjson or .json agent trace files. Nothing was scanned.", "refuse"
        )
    path = os.path.expanduser(last) if last.startswith("~/") else last
    if not path.startswith("/"):
        return _reply("Give me the full path to the trace file (starting with / or ~/).", "clarify")
    return _match("trace.scan", {"path": path[:1024]}, "trace")


# ---- the parser ----------------------------------------------------------------------------------------------------
def _clarify_target(verb: str) -> Reply:
    word = {
        START: "start",
        STOP: "stop",
        OPEN: "open",
        STATUS: "check",
        SWITCH: "switch to",
        CLOSE: "close",
    }.get(verb, verb)
    return _reply(f"Which one should I {word}? ({TITLES})", "clarify")


def names_service(words: str) -> bool:
    """Do these words name one of the console's services ("the planner", "vitalis")?"""
    return bool(_scan(_tok(words.lower())).svcs)


def parse(raw: str, text: str | None = None) -> Match | Reply | None:
    """`raw` is the user's sentence as typed (with its question mark). Returns None when it is not about these tools.
    A desk match carries the user's own words in `extra["said"]`, so its approval card can show them next to the
    cleaned-up name (the name is normalised: `open javascript:alert(1)` is matched as `javascript alert 1`)."""
    from personal_assistant.agent.router import Match as RouterMatch

    m = _parse(raw, text)
    if isinstance(m, RouterMatch) and m.tool.startswith("desk."):
        m.extra["said"] = " ".join("".join(c if c.isprintable() else " " for c in raw).split())[:160]
    return m


# the user tells something about themselves and then asks for advice; "I don't want vitalis on" has no such question
_ABOUT_ME_Q = re.compile(
    r"^i(?:'m|'ve)?\s.{3,200}?[\s.,;!]+(?:what|how|why|when|where|which|should i|do i|am i)\b.*\b(?:i|me|my)\b"
)


def _parse(raw: str, text: str | None = None) -> Match | Reply | None:
    raw = raw.strip()
    if not raw or len(raw) > 300:
        return None
    tr = _trace(raw)
    if tr is not None:
        return tr
    s = _norm(raw)
    if not s or _MEMO.match(s):
        return None
    asked = raw.rstrip().endswith("?")
    polite_modal = bool(
        re.match(r"(?i)^\W*(?:(?:hey|ok|okay|please|pls)[, ]+)*(?:can|could|would|will) you\b", raw)
    ) or bool(re.search(r"(?i)\bsakt[eai]\b", raw))
    s = re.sub(r"^(?:hey |ok |okay )?jarvis,\s*", "", s)
    s = _LEAD.sub("", s).strip()
    if not s:
        return None
    if _task_listing(s):
        return None  # "summarize my open tasks, including ones without a date": a read for the model
    s = re.sub(r"^(shut|turn|switch|power|take) (.+?) (down|off|on)$", r"\1 \3 \2", s)
    im = _INTENT.match(s)
    if im and not _CONDITIONAL.search(s):
        s = "start " + im.group(1)
    if s == "stop":  # nothing named: the word for "enough", and there is no answer under way to end
        return _reply("Okay. Nothing is in progress.", "stop")
    if _STATUS_ALL.match(s):
        return _match("console.status", {"service": "all"})
    head = _tok(s)
    if not head:
        return None

    # switch / open a desktop thing first: its target is free text (a plain app or window name)
    if head[0:2] == ["switch", "to"] or head[0:3] == ["alt", "tab", "to"] or head[0:2] == ["jump", "to"]:
        return _desk_switch(head, raw, asked, polite_modal)

    why = _scan(head)
    if why.why:
        if why.weak and not why.svcs and _OWN_WORK.search(s):
            return None  # "what should I work on first and why?" is a planning question, not the state of the work app
        if why.svcs == ["all"] and not why.states and why.verb is None:
            return None  # "why do I feel tired all the time" names no app: it got the state of every service
        if why.svcs or why.weak:
            sid = _target_ids(why)
            return _emit_status(sid)
        return None

    if _INFO_Q.match(s):
        seg_probe = _scan(head)
        # a bare "should I stop taking X" names no app: it is not ours (it may be a medicine question). nor is a
        # question about an app's DATA with no start/stop/open word in it ("what's in business hub today", "which people
        # in business hub am I supposed to get back to"): that was told "I have not done anything" and never looked up
        if seg_probe.svcs and seg_probe.verb not in (None, STATUS):
            return _reply(
                "That is a question, so I have not done anything. To act, say it directly, for example 'start the planner'.",
                "no_action",
            )
        return None

    if _CONDITIONAL.search(s) and re.search(
        r"\b(?:start|stop|open|run|launch|kill|band|chalu|shuru|kholo|shut|turn|switch)\b", s
    ):
        seg_probe = _scan(_tok(s))
        if seg_probe.svcs or seg_probe.weak:
            return None  # a conditional action ("start it if it is down"): the model or the user decides, rules never guess
    parts = [p for p in _SPLIT.split(s) if p]
    segs = [_scan(_tok(p)) for p in parts]
    if not segs or len(segs) > MAX_STEPS:
        return None
    if any(g.hold for g in segs) and any(g.svcs or g.weak for g in segs):
        return _reply("Okay, I will leave it as it is. Nothing was done.", "no_action")
    if asked and _ABOUT_ME_Q.match(s):
        return None  # "I skip lunch when I code. What would work for me?": advice, not "leave the Work app alone"
    if any(g.neg for g in segs) and any(g.verb or g.svcs or g.weak for g in segs):
        if any(g.verb in {START, STOP, OPEN, STATUS, SWITCH, CLOSE} for g in segs) or any(
            g.svcs or g.weak for g in segs
        ):
            if not any(
                g.verb is None and not g.verb_count and g.states and (g.svcs or g.weak) for g in segs
            ) or any(g.verb in {START, STOP, OPEN} for g in segs):
                return _reply("Okay, I will leave it as it is. Nothing was done.", "no_action")
    # carry a verb across segments: "start planner and vitalis" (forward) and "planner and vitalis start karo" (backward)
    last: str | None = None
    for g in segs:
        if g.verb is None and last is not None and (g.svcs or g.weak) and not g.unk:
            g.verb = last
        last = g.verb or last
    nxt: str | None = None
    for g in reversed(segs):
        if g.verb is None and nxt is not None and (g.svcs or g.weak) and not g.unk:
            g.verb = nxt
        nxt = g.verb or nxt

    steps: list[Match | Reply] = []
    for g in segs:
        out = _segment(g, asked, polite_modal, single=len(segs) == 1)
        if out is None:
            return None
        if isinstance(out, list):
            steps.extend(out)
        else:
            steps.append(out)
    if not steps:
        return None
    replies = [x for x in steps if not hasattr(x, "tool")]
    if replies:  # a clarifying question or a refusal inside a multi-step request: ask, do none of it
        return (
            replies[0]
            if len(steps) == 1
            else _reply(replies[0].text + " (Nothing was done yet.)", replies[0].kind)
        )
    ms: list[Match] = []
    for x in steps:
        if isinstance(x, type(steps[0])) and not any((x.tool, x.args) == (y.tool, y.args) for y in ms):  # type: ignore[union-attr]
            ms.append(x)  # type: ignore[arg-type]
    if any(m.tool == "console.start" and m.args == {"service": "all"} for m in ms) and len(ms) > 1:
        ms = [m for m in ms if m.tool != "console.start" or m.args == {"service": "all"}]
    if any(m.tool == "console.stop" and m.args == {"service": "all"} for m in ms) and len(ms) > 1:
        ms = [m for m in ms if m.tool != "console.stop" or m.args == {"service": "all"}]
    if len(ms) == 1:
        return ms[0]
    from personal_assistant.agent.router import Match

    first = ms[0]
    return Match(first.tool, first.args, first.kind, then=tuple(ms[1:]))


def _target_ids(g: _Seg) -> list[str]:
    ids = list(g.svcs)
    for w in g.weak:
        if w not in ids:
            ids.append(w)
    return ids


def _segment(
    g: _Seg, asked: bool, modal: bool, *, single: bool
) -> Match | Reply | list[Match | Reply] | None:
    verb = g.verb
    has_target = bool(g.svcs or g.weak)
    if has_target and ("except" in g.unk or "but" in g.unk):
        return _reply("I cannot do 'everything except'. Tell me which apps to act on.", "clarify")
    if g.unk and not (verb == OPEN and not has_target):
        return None  # a word we do not know in a sentence about start/stop/status: not ours
    if verb is None:
        if has_target and g.states and not g.unk:
            verb = STATUS
        elif g.svcs and single and not g.unk and not g.states:
            return _reply(f"What should I do with it: start, stop, open or check? ({TITLES})", "clarify")
        else:
            return None
    # weak aliases ("work", "search", "tasks", "journal") count only for open / status sentences with nothing else in them
    if g.weak and not g.svcs and verb not in {OPEN, STATUS}:
        return None
    states = [x for x in g.states if not (verb in {START, STOP, OPEN} and x in _WEAK_FILLER_STATE)]
    if verb in {START, STOP, OPEN} and states:
        return None
    if verb == CLOSE:
        if has_target or g.vague:
            return _reply(
                "I will not guess. To restart, stop it first (you approve that), then say 'start it' with its name. "
                "To just close a tab, do that in the browser.",
                "clarify",
            )
        return None
    if not has_target:
        if g.vague or (verb in {START, STOP, OPEN, STATUS} and not g.unk and single):
            return _clarify_target(verb)
        if verb == OPEN and g.unk:
            return _desk_open(g.unk, asked, modal)
        return None
    if asked and verb in {START, STOP, OPEN} and not modal and single:
        return _reply(f"Do you want me to {verb} it? Say it as a command and I will.", "clarify")
    out: list[Match | Reply] = []
    legacy = LEGACY_ENABLED()
    for key in _target_ids(g):
        sid = _spoken_id(key, g.tokens, legacy)
        out.append(_emit(verb, sid))
    return out


def _spoken_id(key: str, tokens: list[str], legacy: frozenset[str]) -> str:
    """'business hub' and 'focus shield' mean `work`, unless the user switched the legacy app on in config.toml."""
    if key == "work":
        joined = " ".join(tokens)
        for phrase, lid in LEGACY.items():
            if phrase in joined or phrase.replace(" ", "") in joined:
                return lid if lid in legacy else "work"
    return key


def _emit(verb: str, sid: str) -> Match | Reply:
    if verb not in {
        START,
        STOP,
        OPEN,
        STATUS,
    }:  # "switch to <app>" next to a service name: there is no console.switch tool
        return _reply(
            "I can start, stop, open or check an app. To move to a window, say 'switch to' and the window name on its own.",
            "clarify",
        )
    if sid == "model":
        if verb == STATUS:
            return _match("models.check", {}, "models")
        return _reply(
            "The model runs on another machine, so I can only check it. Say 'check my model'. I started or stopped nothing.",
            "refuse",
        )
    if sid == "jarvis":
        if verb == STATUS:
            return _match("desk.status", {}, "desk")
        if verb in {START, STOP}:
            return _match(f"console.{verb}", {"service": "jarvis-computer-use-agent"})
        return _reply("Jarvis has no page to open. I can check it ('is jarvis ok') or start it.", "clarify")
    if sid == "voicelog" and verb == STATUS:
        return _match("voicelog.status", {}, "voicelog")
    if verb == OPEN:
        if sid == "all":
            return _reply(f"Which one should I open? ({TITLES})", "clarify")
        if sid in NO_PAGE:
            return _reply(
                f"{sid} is a command-line tool with no page to open. I can check it or start it.", "clarify"
            )
    if sid == "all" and verb == STOP:
        return _match("console.stop", {"service": "all"})
    return _match(f"console.{verb}", {"service": _ids_for(sid)})


_OWN_WORK = re.compile(
    r"\b(?:i|we|you|me|to)\s(?:\w+\s){0,2}(?:work|search)\b|\bwork\s(?:on|first|next|for)\b", re.I
)


def _emit_status(ids: list[str]) -> Match | Reply:
    first = ids[0]
    if first == "model":
        return _match("models.check", {}, "models")
    if first == "jarvis":
        return _match("desk.status", {}, "desk")
    return _match("console.status", {"service": _ids_for(first)})


_VAGUE_TARGETS = _VAGUE | {"next", "previous", "last", "other", "another", "same", "back", "current"}


def _clean_name(words: list[str]) -> list[str]:
    out = [w for w in words if w not in _FILL and w not in _WINDOW_WORDS]
    return out


def _desk_open(words: list[str], asked: bool, modal: bool) -> Match | Reply | None:
    name = _clean_name(words)
    if not name:
        return _reply("Which app or site should I open?", "clarify")
    if any(w in _VAGUE_TARGETS for w in words):
        return _reply("Which app or site should I open?", "clarify")
    if any(w in _OPEN_BLOCK for w in name) or len(name) > 3:
        return None
    if asked and not modal:
        return _reply(
            f"Do you want me to open {' '.join(name)}? Say it as a command and I will ask you to approve.",
            "clarify",
        )
    return _match("desk.open", {"name": " ".join(name)[:120]}, "desk")


def _desk_switch(head: list[str], raw: str, asked: bool, modal: bool) -> Match | Reply | None:
    rest = head[3:] if head[0] == "alt" else head[2:]
    if any(w in _NEG for w in head):
        return _reply("Okay, I will not switch anything.", "no_action")
    words = [w for w in rest if w not in _FILL]
    if not words or any(w in _VAGUE_TARGETS for w in words):
        return _reply("Which window or app should I switch to?", "clarify")
    name = [w for w in words if w not in _WINDOW_WORDS]
    if not name or len(name) > 3:
        return None if name else _reply("Which window or app should I switch to?", "clarify")
    if asked and not modal:
        return _reply(
            f"Do you want me to switch to {' '.join(name)}? Say it as a command and I will ask you to approve.",
            "clarify",
        )
    return _match("desk.switch_window", {"name": " ".join(name)[:120]}, "desk")


def grounds_service(service: str, utterance: str) -> bool:
    """True when the user's own sentence names this service (or says everything, for 'all'). Used by the loop's grounding
    check so a model that obeyed text found in a tool result cannot start something the user never mentioned."""
    named = service_names(utterance)
    if service == "all":
        return "all" in named
    return service in named or (service == "jarvis-computer-use-agent" and "jarvis" in named)
