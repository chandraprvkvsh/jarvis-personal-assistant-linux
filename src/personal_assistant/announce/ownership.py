"""Ownership contract: a reminder is spoken by exactly one owner, the assistant announcer or the app's own desktop
notification, never both and (when unsure) never neither-by-surprise.

Only focus-shield raises its own desktop pop-ups for something the announcer also covers (its limit alerts), and the
app's `notify_via` setting decides who owns them: "desktop" -> the app, "assistant" -> the announcer (the app then
keeps the alert in its inbox only). Every other announcer kind (momentum reminders, business-hub digests, assistant
briefings, pace suggestions) has no app pop-up twin, so the assistant owns it. If the setting cannot be read the app
is presumed to own it: the announcer stays quiet rather than risk a double announcement.

the DESKTOP notification of a Planner reminder belongs to the Planner's reminder daemon
while its heartbeat is fresh (it claims the instance, notifies once, records it as delivered). The announcer then only
speaks. When the heartbeat is stale or unreadable the daemon is down and the announcer notifies, as before, so a reminder
never falls between the two. Speech always belongs to the announcer (the Planner has no voice).
"""

from __future__ import annotations

from typing import Literal

Owner = Literal["assistant", "app"]

# announcer kind -> (source app, the app setting that decides ownership), only for kinds an app also notifies
APP_NOTIFIED: dict[str, str] = {"focus.limit": "focus_shield"}


HEARTBEAT_FRESH_S = (
    180.0  # the Planner's own "daemon down" banner threshold (momentum.daemon.tick.HEARTBEAT_STALE_S)
)


def reminder_owner(heartbeat_age_s: float | None) -> Owner:
    """Who raises the desktop notification of a Planner reminder: "app" (its daemon) or "assistant" (fallback)."""
    if heartbeat_age_s is not None and -60.0 <= heartbeat_age_s <= HEARTBEAT_FRESH_S:
        return "app"
    return "assistant"


def owner_for_focus_shield(notify_via: str | None) -> Owner:
    return "assistant" if notify_via == "assistant" else "app"


def owner_of(kind: str, notify_via: dict[str, str | None] | None = None) -> Owner:
    """Who speaks `kind`. `notify_via` maps source app -> its setting (None when unreadable)."""
    source = APP_NOTIFIED.get(kind)
    if source is None:
        return "assistant"
    return owner_for_focus_shield((notify_via or {}).get(source))


def describe_focus_shield(notify_via: str) -> str:
    if owner_for_focus_shield(notify_via) == "assistant":
        return "Focus-shield keeps reminders in its inbox; the assistant announces them."
    return "Focus-shield shows its own desktop pop-ups; the assistant stays quiet about them."
