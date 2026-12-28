"""Which everyday questions are plain lookups of the user's own planner data.

"What's due today?", "is anything overdue?", "what reminders do I have tomorrow?", "how's my week?", "what should I do
next?" have one right answer in the Planner. Rules recognise them; `data_answers` then calls the read tools and writes
the answer from the tool results, so no date, title or count comes from a model.

Only questions are matched. Anything that asks to change something (add, remind me, mark, move, log, snooze, delete)
or that carries a feeling or energy word ("I'm tired, what should I do first?") is left to the other paths: those need
judgement, not a list. Regexes are linear (no nested quantifiers); input is capped at 300 characters.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta

MAX_CHARS = 300

_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")

# a request to change something: never a lookup
_WRITE = re.compile(
    r"^(?:please |can you |could you )?(?:add|create|new|remind me|mark|move|push|reschedule|log|snooze|delete|remove|"
    r"cancel|set|change|rename|complete|finish|tick|note|remember|save|start|stop|open|email|send|book)\b"
)
# "aaj raat 9 baje dawai lene ka reminder laga do" starts like a question ("aaj") and names reminders, but it
# asks for one to be set: live, it was answered with today's list. Linear: fixed words at the end of the text.
_HI_COMMAND = re.compile(
    r"\breminder (?:laga|lagaa|set kar|set|bana|daal|dal|rakh|add kar) ?(?:do|dena|dijiye|dijie|de|o)$"
)  # "... ka reminder set karo / lagao / banao" is the same command
# feelings, energy, health: a judgement call for the advice path, never a bare list
_JUDGEMENT = re.compile(
    r"\b(?:tired|exhausted|sleep|slept|energy|sick|ill|stress(?:ed)?|anxious|overwhelm(?:ed)?|burn(?:ed|t)? ?out|"
    r"sad|low|skip|drop|hire|balance (?:fundraising|work)|should i (?:skip|drop|hire|take|cancel)|(?:can|could) wait|thak|neend|"
    # "which of my overdue tasks actually matters this week?" wants one picked, not the list (by voice)
    r"(?:actually|really|most|even) (?:matters?|important|urgent|worth)|matters? (?:most|the most)|and why)\b"
)
_QUESTION = re.compile(
    r"^(?:what|what's|whats|which|is|are|any|anything|do i|did i|have i|show|list|tell me|give me|summari[sz]e|"
    r"how|how's|hows|when|when's|aaj|kal|mera|mere|meri|mujhe|am i)\b"
)

_TODAY = r"(?:today|tonight|aaj)"
_TOMORROW = r"(?:tomorrow|tmrw|kal)"
_DAY = re.compile(
    r"\b("
    + _TODAY[3:-1]
    + "|"
    + _TOMORROW[3:-1]
    + r"|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b"
)

_OVERDUE = re.compile(r"\b(?:overdue|past due|late tasks?|missed (?:any )?deadlines?|behind schedule)\b")
_REMINDERS = re.compile(r"\breminders?\b")
_DUE = re.compile(r"\b(?:due|deadlines?|on my plate|on my list|coming up|scheduled|lined up)\b")
_WEEK = re.compile(
    r"\b(?:this week|next 7 days|next seven days|the week|week ahead|rest of the week|is hafte)\b"
)
_OPEN = re.compile(
    r"\b(?:open|all|every|pending|active|remaining|outstanding)\b(?: \w+){0,3} (?:tasks?|to-?dos?)\b|"
    r"\b(?:my|the) (?:tasks?|to-?do list|task list)\b|\bkya kya pending\b"
)
_COUNT = re.compile(r"\bhow many\b")
_PLATE = re.compile(
    r"\bon my plate\b|\bwhat do i have(?: on)?(?: (?:on )?" + _DAY.pattern[2:-2] + r")?$|"
    r"\bwhat (?:does|will) "
    + _DAY.pattern[2:-2]
    + r" look like$|\bhow(?:'s| is| does) my day\b|\bmy day look|"
    r"\b(?:agenda|schedule) (?:for )?today\b|\bwhat(?:'s| is) (?:on )?(?:my )?(?:agenda|schedule)$|"
    r"\baaj (?:ka plan|kya hai)\b"
)
_NEXT = re.compile(
    r"\bwhat should i (?:do|work on|tackle|start(?: with)?|pick up)\b|\bwhat(?:'s| is) (?:my )?next\b|"
    r"\bwhat (?:do i|should i) do first\b|\bwhere (?:do|should) i start\b|\bpehle kya\b"
)
_NEXT_WHEN = re.compile(
    r"\b(?:next|first|now|right now|today|this (?:morning|afternoon|evening)|aaj|pehle)\b|chahiye"
)
_PLAN = re.compile(
    r"\bplan (?:for )?(?:"
    + _TOMORROW[3:-1]
    + "|"
    + _TODAY[3:-1]
    + r")\b|\b(?:"
    + _TOMORROW[3:-1]
    + "|"
    + _TODAY[3:-1]
    + r")(?:'s)? plan\b|\bkal ka plan\b|\baaj ka plan\b|\bplan (?:my|the) day\b"
)
_HABITS = re.compile(
    r"\b(?:habits?|deep work|rest blocks?|rest(?! of\b)|exercise|workouts?|gym|balance targets?|(?:weekly |my )targets|"
    r"quality time|relationship time|outreach)\b"
)
_METRIC_WORDS = (
    ("deep_work", re.compile(r"\bdeep work\b")),
    ("rest", re.compile(r"\brest\b(?! of\b)")),
    ("exercise", re.compile(r"\b(?:exercise|workouts?|gym)\b")),
    ("quality_time", re.compile(r"\b(?:quality time|relationship time|partner time)\b")),
    ("outreach", re.compile(r"\boutreach\b")),
)
_HABIT_Q = re.compile(
    r"\b(?:how (?:am i|much|many|is|are|did)|did i|have i|am i|what(?:'s| is| are)|show|on track)\b"
)
_FOCUS = re.compile(
    r"\bfocus (?:shield|hours|time|pace|status)\b|\bdistraction(?:s| time| minutes)?\b|\btime (?:lost|wasted)\b|"
    r"\bhow (?:many hours|long) did i (?:focus|waste|lose)\b"
)
_WEEK_STATE = re.compile(
    r"\bhow(?:'s| is| does) (?:my|the) week\b|\bmy week (?:look|going)|\bweek (?:look|looking) like\b|"
    r"\bstate of (?:my|the) week\b|\bweek at a glance\b"
)
_OTHER_SOURCE = re.compile(r"\b(?:follow[- ]?ups?|deals?|grants?|applications?|pipeline|leads?)\b")
_WHEN_DUE = re.compile(r"^(?:when(?:'s| is| are)?|is|are) (?:the |my )?(.{2,80}?) due\b")
# what already came due, not what is still ahead
_FIRED = re.compile(
    r"^(?:what|which)(?: of my)? reminders? (?:have |has )?(?:already )?(?:fired|gone off|went off|rang|come up|came up|"
    r"come due|came due)(?: so far)?(?: today)?(?: so far)?$|^(?:did|have) any (?:of my )?reminders? (?:fire|fired|go off|gone off|"
    r"come up)(?: so far)?(?: today)?$"
)
_NEXT_REMINDER = re.compile(r"\bnext reminder\b")
# "what's on my list?" went to the model with no lookup and came back with tasks that do not
# exist. Whole sentences only, so "my shopping list" and "what do I need to do about the visa" are not these
_MY_LIST = re.compile(
    r"^(?:(?:(?:what(?:'s| is)|whats|tell me what's)(?: still| left)? on|show me what's on|show(?: me)?|read(?: me)?|"
    r"read out|give me) (?:my|the) (?:to-?do |to do |task )?list|"
    r"what do i (?:still )?(?:need|have) to (?:do|get done))(?: (?:right )?now)?"
    r"(?: (?:for |on )?(" + _DAY.pattern[3:-3] + r"))?$"
)


# catalogue NGT-01/02/03/05: the evening questions, whole sentences only
_RECAP_DAY = re.compile(r"^how (?:was my day(?: today)?|did (?:my day|today) go)$")
_RECAP_DONE = re.compile(
    r"^what (?:did i (?:get done|do|complete|finish)|have i (?:got(?:ten)? done|done|completed|finished)) today$"
)
_STILL_PENDING = re.compile(r"^what(?:'s| is|s) still (?:pending|open|left(?: to do)?)$")
_ON_TOMORROW = re.compile(r"^(?:what(?:'s| is|s) (?:on|up)|what do i have on) (?:for )?(?:tomorrow|tmrw)$")


def evening(text: str, today: date) -> DataAsk | None:
    """One of the four evening questions, or None. The turn loop asks this before any other path reads the words."""
    if not text or len(text) > MAX_CHARS:
        return None
    t = _clean(text)
    if _RECAP_DAY.match(t):
        return DataAsk(("done", "left", "log", "focus"), day=today)
    if _RECAP_DONE.match(t):
        return DataAsk(("done", "log"), day=today)
    if _STILL_PENDING.match(t):
        return DataAsk(("open_tasks",))
    if _ON_TOMORROW.match(t):
        return DataAsk(("due_day", "reminders"), day=today + timedelta(days=1))
    return None


# these went to the model, which made up a due date, a second
# task and confidence figures. Whole sentences only.
_STILL_OPEN = re.compile(
    r"^(?:what(?:'s| is|s)|which tasks are|show me what's|tell me what's) (?:still |all )?"
    r"(?:pending|open|left|outstanding|remaining|not done|undone)(?: to do| on my list)?(?: (?:for )?(today|tonight))?$"
)
_DONE_TODAY = re.compile(
    r"^(?:what|which tasks|how much|how many tasks) (?:did i|have i|all did i) "
    r"(?:finish(?:ed)?|complete[d]?|get done|got done|gotten done|tick(?:ed)? off|close[d]?|accomplish(?:ed)?)(?: so far)?(?: today)?(?: so far)?$"
)
_IS_OPEN = re.compile(
    r"^is (?:the |my )?(.{2,80}?) (?:task )?still (?:pending|on my list|to be done|not done|due|open)$"
)
_ANY_ABOUT = re.compile(
    r"^(?:do i have|have i got|is there) (?:anything|something|any tasks?|a task)(?: on my list)? (?:about|for|on|regarding) (?:the |my )?(.{2,60})$"
)
_DECISIONS = re.compile(
    r"^(?:what|which)(?: are| were)?(?: the| my)?(?: recent| last)? decisions?(?: (?:have|did) i (?:logged|log|made|make|recorded|record|taken|take|saved|save))?"
    r"(?: so far| recently| today| this week)?$|^(?:show|list|read)(?: me)? (?:all )?my (?:recent |logged )?decisions$"
)
_ONE_DECISION = re.compile(
    r"^(?:when|why) did i (?:make|take|log|record) (?:the |my |that )?(.{2,60}?) decision$|^(?:when|why) did i decide (?:to |on |about |against )?(.{2,80})$"
)


@dataclass(frozen=True)
class DataAsk:
    """What to look up and how to answer. `parts` in answer order; `day` for one-day asks; `title` for "when is X due"."""

    parts: tuple[str, ...]
    day: date | None = None
    title: str = ""
    metrics: tuple[str, ...] = ()  # Balance rows asked about ("deep work vs rest"); empty = all

    @property
    def tools(self) -> tuple[str, ...]:
        need: list[str] = []
        task_parts = {"due_day", "due_week", "overdue", "open_tasks", "count_tasks", "next", "plate", "plan", "week_state",
                      "when_due", "done", "left", "about"}  # fmt: skip
        if set(self.parts) & task_parts:
            need.append("momentum.tasks")
        if set(self.parts) & {"reminders", "next_reminder", "fired", "plate", "plan"}:
            need.append("momentum.reminders")
        if set(self.parts) & {"habits", "week_state"}:
            need.append("balance.week")
        if set(self.parts) & {"decisions", "decision"}:
            need.append("rituals.due")
        if "focus" in self.parts:
            need.append("focus_shield.status")
        if "log" in self.parts:
            need.append("daybook.today")
        return tuple(need)


def _clean(text: str) -> str:
    t = text.lower().replace("\u2019", "'").strip()
    t = re.sub(r"[?!.]+$", "", t).strip()
    t = re.sub(r"^(?:(?:hey|ok|okay|so|um|uh|jarvis|please)[, ]+){1,4}", "", t)
    return re.sub(r"\s+", " ", t)


def _day_of(t: str, today: date) -> date | None:
    m = _DAY.search(t)
    if m is None:
        return None
    w = m.group(1)
    if w in ("today", "tonight", "aaj"):
        return today
    if w in ("tomorrow", "tmrw", "kal"):
        return today + timedelta(days=1)
    ahead = (_WEEKDAYS.index(w) - today.weekday()) % 7
    return today + timedelta(days=ahead or 7)


# not a task's name: a pronoun, a day or a period ("do I have anything on Saturday?"), or the user's list itself. Looked up
# as a title these said "no open task about saturday" while tasks were due that day
_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]{0,6}"
_VAGUE_THING = re.compile(
    r"^(?:it|that|this|them|those|there|anything|me|us|now|later|today|tomorrow|tmrw|tonight|day after tomorrow"
    r"|(?:my |the )?(?:plate|list|to-?do list|task list|agenda|schedule|calendar|planner|day|week|weekend|month)(?: today| tomorrow)?"
    r"|(?:(?:this|next|coming|the) )?(?:(?:mon|tues|wednes|thurs|fri|satur|sun)day|week|weekend|month|morning|afternoon|evening)"
    r"(?: (?:morning|afternoon|evening|night))?"
    r"|\d{1,2}(?:st|nd|rd|th)?(?: (?:of )?" + _MONTH + r")?|" + _MONTH + r" \d{1,2}(?:st|nd|rd|th)?)$"
)


def _own_records(t: str, today: date) -> DataAsk | None:
    """What is still open, what was finished today, one named task, and the logged decisions."""
    if (m := _STILL_OPEN.match(t)) is not None:
        return DataAsk(("due_day", "undated"), day=today) if m.group(1) else DataAsk(("open_tasks",))
    if _DONE_TODAY.match(t):
        return DataAsk(("done",), day=today)
    if _DECISIONS.match(t):
        return DataAsk(("decisions",), day=today if t.endswith("today") else None)
    if (m := _ONE_DECISION.match(t)) is not None:
        return DataAsk(("decision",), title=(m.group(1) or m.group(2)).strip())
    m = _IS_OPEN.match(t) or _ANY_ABOUT.match(t)
    if m is not None and not _VAGUE_THING.match(m.group(1)) and not _OTHER_SOURCE.search(t):
        return DataAsk(("about",), title=m.group(1).strip())
    return None


def detect(text: str, today: date) -> DataAsk | None:
    """The data ask in `text`, or None when it is not a plain lookup (the other paths answer it)."""
    if (ask := evening(text, today)) is not None:
        return ask
    if not text or len(text) > MAX_CHARS:
        return None
    t = _clean(text)
    if (own := _own_records(t, today)) is not None:
        return own
    if not t or _WRITE.match(t) or _JUDGEMENT.search(t):
        return None
    if "remind me" in t or "ignore" in t or _HI_COMMAND.search(t):
        return None
    if _OTHER_SOURCE.search(t):
        return (
            None  # follow-ups, deals, grants live in the Work app: the planner path or advice answers those
        )
    if _FIRED.match(t):
        return DataAsk(("fired",), day=today)
    if (mine := _MY_LIST.match(t)) is not None:
        on = _day_of(mine.group(1) or "", today)
        if on is None:
            return DataAsk(("open_tasks",))
        return DataAsk(("plate", "next") if on == today else ("due_day",), day=on)
    if not _QUESTION.match(t):
        return None
    if re.search(
        r"\b(?:should i|okay to|ok to|fine to|worth it|is it wise|push harder)\b", t
    ) and not _NEXT.search(t):
        return None  # "should I push harder?", "is it okay to take Sunday off?": a judgement, not a lookup
    day = _day_of(t, today)
    m = _WHEN_DUE.match(t)
    if (
        m
        and not _DAY.search(m.group(1))
        and not re.match(r"^(?:anything|everything|something|it|that|there)\b", m.group(1))
    ):
        return DataAsk(("when_due",), title=m.group(1).strip())
    if _WEEK_STATE.search(t):
        return DataAsk(("week_state",))
    if _FOCUS.search(t) and _HABIT_Q.search(t):
        return DataAsk(("focus",))
    if _HABITS.search(t) and _HABIT_Q.search(t):
        return DataAsk(("habits",), metrics=tuple(k for k, rx in _METRIC_WORDS if rx.search(t)))
    if _NEXT_REMINDER.search(t):
        return DataAsk(("next_reminder",))
    if _REMINDERS.search(t):
        return DataAsk(("reminders",), day=day)
    if _PLAN.search(t) and not re.search(r"\b(?:or|ya|versus|vs)\b", t):
        return DataAsk(("plan",), day=day or today)
    nxt = bool(_NEXT.search(t) and (_NEXT_WHEN.search(t) or t.startswith("what should i do")))
    if _OVERDUE.search(t):
        return DataAsk(("overdue", "next") if nxt else ("overdue",))
    if _COUNT.search(t) and re.search(r"\btasks?\b", t):
        return DataAsk(("count_tasks",))
    if _OPEN.search(t):
        return DataAsk(("open_tasks", "next") if nxt or "first" in t else ("open_tasks",))
    if _DUE.search(t) and _WEEK.search(t):
        return DataAsk(("due_week", "next") if nxt else ("due_week",))
    if _DUE.search(t) and day is not None and not _PLATE.search(t):
        return DataAsk(("due_day", "next") if nxt else ("due_day",), day=day)
    if _PLATE.search(t):
        if day is not None and day != today:  # "what's my day look like tomorrow?" was answered with today
            return DataAsk(("plan",), day=day)
        return DataAsk(("plate", "next"), day=today)
    # "what should I do next?" alone weighs every source (follow-ups, grants, focus): the advice path answers it
    if t in ("what's due", "what is due", "whats due", "anything due"):
        return DataAsk(("due_day",), day=today)
    return None
