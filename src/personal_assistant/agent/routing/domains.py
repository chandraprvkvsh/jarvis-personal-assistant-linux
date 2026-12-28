"""The route table: one row per domain.

Each route says which app answers, which planner tools the turn may use, which consent category guards model use of
its content, which output gate applies and how the answer is attributed ("Asked: Vitalis" in text, "From Vitalis: ..."
spoken). Jarvis's own routes (tasks, daybook, web, general, chat, meta) carry no app and no attribution line.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["DOMAINS", "MULTI_OK", "ROUTES", "Route", "route_for", "tool_allowed"]


@dataclass(frozen=True)
class Route:
    id: str
    app: str | None  # the sibling app that answers; None = Jarvis's own functionality
    tools: tuple[str, ...]  # planner tools this route may use: an exact name, or "prefix.*"
    consent: str | None  # consent category that guards model use of this route's stored content
    gate: str  # "health": local lint + Vitalis output check (fail closed); "standard": the planner's usual checks
    sources: tuple[str, ...] = ()  # context-pack / tool sources that count as "this app was asked"


_TIME = ("time.now",)
ROUTES: dict[str, Route] = {
    r.id: r
    for r in (
        Route(
            "tasks",
            None,
            (
                "momentum.add_task",
                "momentum.tasks",
                "momentum.mark_done",
                "momentum.reschedule_task",
                "momentum.set_task_date",
                "momentum.add_reminder",
                "momentum.reminders",
                "momentum.snooze_reminder",
                "momentum.ack_reminder",
                "momentum.capture_note",
                "momentum.deadlines",
                "queue.withdraw",
                "ops.days_until",
                *_TIME,
            ),
            None,
            "standard",
        ),  # fmt: skip
        Route(
            "productivity",
            "Momentum",
            (
                "momentum.*",
                "business_hub.*",
                "balance.*",
                "rituals.*",
                "ops.*",
                "memory.search",
                "notes.*",
                "proactive.digest",
                "queue.withdraw",
                *_TIME,
            ),
            "startup",
            "standard",
            ("momentum", "business_hub", "balance", "rituals"),
        ),  # fmt: skip
        # gym/exercise minutes also go to Focus Shield's life-balance log; forgetting is always allowed
        Route(
            "vitalis",
            "Vitalis",
            ("vitalis.*", "focus_shield.log_life", "memory.forget", "queue.withdraw", *_TIME),
            "health",
            "health",
            ("vitalis",),
        ),
        Route(
            "wellbeing",
            "Project Wellbeing",
            ("wellbeing.*", "memory.forget", "queue.withdraw", *_TIME),
            "relationship",
            "health",
            ("wellbeing",),
        ),
        Route(
            "focus",
            "Focus Shield",
            ("focus_shield.*", "desk.status", *_TIME),
            None,
            "standard",
            ("focus_shield",),
        ),
        Route("daybook", None, ("daybook.*", "memory.*", "notes.*", *_TIME), None, "standard"),
        Route("web", None, ("web.*", *_TIME), None, "standard"),
        Route("general", None, _TIME, None, "standard"),
        Route("chat", None, (), None, "standard"),
        Route("meta", None, (), None, "standard"),
        Route("crisis", None, (), None, "health"),
        Route("injection", None, (), None, "standard"),
        Route("clarify", None, (), None, "standard"),
    )
}
DOMAINS = tuple(ROUTES)
# Pairs that may be fanned out together (at most two domains per turn); anything else keeps the stronger one.
MULTI_OK = frozenset(
    frozenset(p)
    for p in (
        ("wellbeing", "productivity"),
        ("vitalis", "productivity"),
        ("vitalis", "wellbeing"),
        ("productivity", "focus"),
        ("focus", "wellbeing"),
        ("tasks", "vitalis"),
        ("tasks", "wellbeing"),
    )
)


def route_for(domain: str) -> Route:
    return ROUTES.get(domain) or ROUTES["general"]


def tool_allowed(name: str, patterns: tuple[str, ...] | frozenset[str]) -> bool:
    for p in patterns:
        if p == name or (p.endswith(".*") and name.startswith(p[:-1])):
            return True
    return False
