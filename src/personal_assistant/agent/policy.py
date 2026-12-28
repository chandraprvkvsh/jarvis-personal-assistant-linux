"""Final risk tier decision. The model never chooses its own tier.

1 start from spec.tier; 2 kill switch refuses all but READ; 3 disabled source refuses;
4 tainted turn: LOW -> CONFIRM, web.search -> CONFIRM and a plug-in READ that takes free text -> CONFIRM; 5 HEALTH/MENTAL_HEALTH/DESKTOP always CONFIRM;
6 CONFIRM is approved by a UI click, or (voice allowlist below) by a spoken challenge; nothing here approves.

Voice approvals. `VOICE_CLASS` is an allowlist: a tool that is not in it can only be approved
by a physical action (UI click, notification button, `pa approve`). That default is deliberate: health,
mental-health and desktop tools, accepting momentum proposals, turning the kill switch off, changing source
sharing and the approval setting itself are never listed, and `voice_class` also refuses by data class.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from personal_assistant.contracts.settings import SourcePolicy
from personal_assistant.contracts.tools import DataClass, RiskTier, ToolSpec


@dataclass(frozen=True)
class Decision:
    tier: RiskTier
    refused: bool = False
    reason: str | None = None


def decide(
    spec: ToolSpec,
    *,
    kill_switch: bool,
    sources: Mapping[str, SourcePolicy],
    tainted: bool,
    origin: str | None = None,
) -> Decision:
    tier = spec.tier
    if kill_switch and tier != RiskTier.READ:
        return Decision(tier, True, "kill switch is on")
    pol = sources.get(spec.source)
    if pol is not None and not pol.enabled:
        return Decision(tier, True, f"source {spec.source} is disabled")
    if pol is None and spec.source in {"web", "desktop"}:
        return Decision(tier, True, f"source {spec.source} is disabled")
    if tainted and (tier == RiskTier.LOW or spec.name == "web.search" or _plugin_takes_text(spec)):
        tier = RiskTier.CONFIRM
    if spec.data_class in (
        DataClass.HEALTH,
        DataClass.MENTAL_HEALTH,
        DataClass.DESKTOP,
    ) and not _loopback_health_read(spec, tainted, origin):
        tier = RiskTier.CONFIRM
    return Decision(tier)


def _plugin_takes_text(spec: ToolSpec) -> bool:
    """A plug-in tool with an argument that can hold free text: in a tainted turn an injected instruction could use it to
    carry private text out (a plug-in's `network` list is not enforced). Choices, numbers and yes/no are not free text;
    a schema that cannot be read counts as free text."""
    if not spec.source.startswith("plugin_"):
        return False
    try:
        props = spec.args_model.model_json_schema().get("properties", {})
        return any(_free_text(p) for p in props.values())
    except Exception:
        return True


def _free_text(prop: Mapping[str, Any]) -> bool:
    if "enum" in prop or "const" in prop:
        return False
    if "anyOf" in prop:
        return any(_free_text(p) for p in prop["anyOf"])
    return prop.get("type") not in {"integer", "number", "boolean", "null"}


# Project Wellbeing: the user's own question, in their own words (router origin), to their
# own loopback app needs no card when the turn is untainted; the answer is gated before it is shown. A question the
# planner wrote, or any tainted turn, still needs a click. wellbeing.status sends nothing and reads only up/down.
OWNER_WORDS_HEALTH_READS = frozenset({"wellbeing.ask", "wellbeing.research"})
NO_CARD_HEALTH_READS = frozenset({"wellbeing.status"})


def _loopback_health_read(spec: ToolSpec, tainted: bool, origin: str | None) -> bool:
    if spec.tier != RiskTier.READ:
        return False
    if spec.name in NO_CARD_HEALTH_READS:
        return True
    return spec.name in OWNER_WORDS_HEALTH_READS and origin == "router" and not tainted


def withhold_from_model(spec: ToolSpec, sources: Mapping[str, SourcePolicy]) -> bool:
    """True when this tool's result must not be sent to the LLM (share_with_llm=false)."""
    pol = sources.get(spec.source)
    if pol is None:  # fail closed for health data: only an explicit share_with_llm=true releases it
        return spec.data_class in (DataClass.HEALTH, DataClass.MENTAL_HEALTH)
    return not pol.share_with_llm


class VoiceClass(StrEnum):
    A = "A"  # "say yes": undoable, LOW tools that became CONFIRM only because the turn was tainted
    B = "B"  # "confirm" plus a two-word code read back by the executor
    PHYSICAL = "physical"  # UI click, notification button or `pa approve` only


# The allowlist. Everything not listed is PHYSICAL.
VOICE_CLASS: dict[str, VoiceClass] = {
    "business_hub.add_task": VoiceClass.A,
    "business_hub.complete_task": VoiceClass.A,
    "business_hub.log_interaction": VoiceClass.A,
    "focus_shield.log_distraction": VoiceClass.A,
    "focus_shield.log_life": VoiceClass.A,
    "balance.log": VoiceClass.A,  # deep work / rest minutes, the user's own words
    "notes.quick_note": VoiceClass.A,
    # A reminder only notifies the user, who wants hands-free "remind me". The spoken approval
    # comes with the executor's read-back of the title and time. NOT a precedent for health tools: those stay physical
    # (`voice_class` refuses health, mental-health and desktop data classes whatever this table says).
    # Class A only for a proposal the OWNER asked for: the router matched add_reminder on the user's words this turn, or
    # the REMIND path made it (`origin="remind"`). A planner proposal in a tainted turn (e.g. a web page that says "set a
    # reminder ...") stays physical: see OWNER_ONLY_VOICE and `voice_class`.
    "momentum.add_reminder": VoiceClass.A,
    # The user's own evening-review answer may be saved with a spoken "yes", but only
    # when the loop's evening path proposed it (origin "evening"). Not model-callable; a privately tagged (health-
    # flavoured) answer is proposed with origin "evening_private" and stays physical.
    "rituals.evening_answer": VoiceClass.A,
    # The life logger's general part (work, exercise, habits, relationship minutes,
    # startup actions, spend) is saved with one spoken or typed "yes", only when the daybook path proposed it (origin
    # "daybook"). Health entries and every Vitalis copy are `daybook.log_health` (HEALTH: physical, one per batch).
    "daybook.log": VoiceClass.A,
    "daybook.undo": VoiceClass.A,
    # A due-date change the user asked for in words, read back by the assist path (origin "assist") and
    # approved with one yes. the Planner writes the approved date directly (undo sets the old one). Any other origin
    # (a planner proposal, a tainted turn's model call) stays physical: OWNER_ONLY_VOICE below.
    "momentum.set_task_date": VoiceClass.A,
    "momentum.mark_done": VoiceClass.B,
    "momentum.add_task": VoiceClass.B,  # only reaches CONFIRM when tainted (LOW otherwise)
    "momentum.snooze_reminder": VoiceClass.B,
    # The user's own "forget X" (router origin, the memory found locally, any category) keeps "confirm"
    # plus a code or the card's Approve; a one-word yes would loosen it (safety ratchet) and needs the user's written
    # approval first. A model-proposed or echo-origin forget is now physical only (OWNER_ONLY_VOICE): stricter.
    "memory.forget": VoiceClass.B,
    # The user's own "log a decision: X" (router origin only; the tool is not model-callable)
    "rituals.log_decision": VoiceClass.A,
    "momentum.capture_note": VoiceClass.B,
}
# Voice-approvable only when the proposal came from the user's own request (router match or the REMIND path).
OWNER_ONLY_VOICE = frozenset(
    {
        "momentum.add_reminder",
        "rituals.evening_answer",
        "momentum.set_task_date",
        "memory.forget",
        "rituals.log_decision",
        "daybook.log",
        "daybook.undo",
    }
)
# "assist": agent/assist read the user's words back first
OWNER_ORIGINS = frozenset({"remind", "router", "assist"})
# per tool, the proposal origins that count as the user's own request (default OWNER_ORIGINS)
OWNER_ORIGINS_BY_TOOL: dict[str, frozenset[str]] = {
    "rituals.evening_answer": frozenset({"evening"}),
    "momentum.set_task_date": frozenset({"assist"}),
    "memory.forget": frozenset({"router"}),
    "rituals.log_decision": frozenset({"router"}),
    "daybook.log": frozenset({"daybook"}),
    "daybook.undo": frozenset({"daybook"}),
}
# Convenience mode only: a router-matched, untainted health quick-log (the user's own spoken command).
CONVENIENCE_CLASS_B = frozenset({"vitalis.quick_log"})
# In the `yes` mode a spoken "yes" confirms approval cards, a bulk delete included. Only
# for cards made from the user's own words, and read out in full or counted (agent/voice_approval.py `_said_in_full`).
# Health, mental health and desktop control are refused above this table in every mode.
YES_MODE_TOOLS = frozenset(
    {
        "momentum.drop_tasks",
        "momentum.stop_reminder",
        "momentum.move_reminder",
        "momentum.set_task_priority",
        "console.start",
        "console.stop",
    }
)
# "Yes, do it" is a spoken yes too, for tasks and reminders only. Nothing here deletes,
# stops or completes anything; `takes_do_it` also refuses whatever cannot be undone.
DO_IT_TOOLS = frozenset(
    {
        "business_hub.add_task",
        "momentum.add_reminder",
        "momentum.add_task",
        "momentum.move_reminder",
        "momentum.set_task_date",
        "momentum.set_task_priority",
    }
)
# No undo in the tool, but the user can put it back in words or on a page: one "yes" is enough. Every other action without
# an undo asks for a second "yes" that names it.
PUT_BACK_BY_HAND = frozenset(
    {
        "balance.log",
        "momentum.add_reminder",
        "momentum.add_task",
        "momentum.capture_note",
        "momentum.move_reminder",
        "momentum.set_task_date",
        "momentum.set_task_priority",
        "momentum.stop_reminder",
        "console.start",
        "console.stop",
    }
)


def cannot_be_undone(spec: ToolSpec) -> bool:
    return spec.undo.value == "none" and spec.name not in PUT_BACK_BY_HAND


def takes_do_it(spec: ToolSpec) -> bool:
    """May a spoken "Yes, do it" approve this tool where a plain "yes" may?"""
    return spec.name in DO_IT_TOOLS and not cannot_be_undone(spec)


# Never voice-approvable in any mode.
NEVER_VOICE = frozenset({"desktop.run", "wellbeing.ask", "wellbeing.research", "vitalis.capture"})
APPROVAL_MODES = ("standard", "convenience", "yes")


def voice_class(
    spec: ToolSpec, *, mode: str = "standard", router_matched: bool = False, origin: str | None = None
) -> VoiceClass:
    """Which spoken approval (if any) may approve a proposed action of this tool. `origin` is the path that created the
    proposal ("remind", "router", "planner", ...), when the caller knows it; None means unknown (treated as not the user)."""
    name = spec.name
    # a per-tool origin list is exact: a router match does not stand in for it
    if name in OWNER_ORIGINS_BY_TOOL:
        owner = origin in OWNER_ORIGINS_BY_TOOL[name]
    else:
        owner = router_matched or origin in OWNER_ORIGINS
    if name in OWNER_ONLY_VOICE and not owner:
        return VoiceClass.PHYSICAL
    if name in NEVER_VOICE or spec.data_class in (DataClass.MENTAL_HEALTH, DataClass.DESKTOP):
        return VoiceClass.PHYSICAL
    if spec.data_class == DataClass.HEALTH:
        if mode == "convenience" and router_matched and name in CONVENIENCE_CLASS_B:
            return VoiceClass.B
        return VoiceClass.PHYSICAL
    if mode == "yes" and name in YES_MODE_TOOLS and origin in OWNER_ORIGINS:
        return VoiceClass.A
    return VOICE_CLASS.get(name, VoiceClass.PHYSICAL)
