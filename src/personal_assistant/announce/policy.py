"""Announcement policy: a PURE function (no I/O, no clock). Rules apply in order and the first match wins.

1 kill switch / announcer off / kind disabled / kind muted   -> drop
2 privacy class health or mental_health                       -> neutral notification only, or drop
3 dedupe state (spoken, acked, muted, ...)                    -> drop (one re-announce of an unacked importance 3)
4 expired                                                     -> expire
5 quiet hours                                                 -> notification + morning digest
6 Do Not Disturb                                              -> queue
7 screen locked                                               -> queue for the on-unlock digest
8 meeting (mic or camera used by another process)             -> notification only
9 a turn or utterance is active, or another tool is speaking   -> wait up to 120 s, then notification
10 per-kind learned cap, then rate budget (importance 3 exempt) -> notification
11 coalescing (see `coalesce`)                                -> one utterance per 60 s window
12 importance: 3 spoken, 2 chime + spoken, 1 notification

Suggestions (rule-based offers with a yes/no) are never queued or notified: where a normal event would be, a
suggestion waits (and dies with its expiry), so nothing is proposed in quiet hours, Do Not Disturb or meetings.
"""

from __future__ import annotations

from personal_assistant.announce.models import (
    ACKED,
    EXPIRED,
    MUTED,
    NOTIFIED,
    QUEUED,
    SNOOZED,
    SOURCE_OF,
    SOURCE_PER_HOUR,
    SPOKEN,
    SUPPRESSED,
    Action,
    Candidate,
    Decision,
    Facts,
)

TURN_WAIT_S = 120
REANNOUNCE_AFTER_S = 15 * 60
MAX_COALESCED = 3
_DEDUPE_STATES = frozenset({SPOKEN, ACKED, MUTED, NOTIFIED, EXPIRED, SUPPRESSED, SNOOZED})


def in_quiet(minutes: int, start: str, end: str) -> bool:
    def m(t: str) -> int:
        h, _, mm = t.partition(":")
        return int(h) * 60 + int(mm or 0)

    a, b = m(start), m(end)
    return a <= minutes < b if a <= b else (minutes >= a or minutes < b)


def _generic(f: Facts) -> bool:
    """A notification shows its text only when the screen is known unlocked with no meeting (and privacy mode is off)."""
    return f.settings.privacy_mode or not f.sys.screen_private


def _budget_ok(c: Candidate, f: Facts) -> bool:
    """1 per 5 minutes (importance 3 is exempt from this gap ONLY), 8 per hour, 40 per day, 4 per hour per source."""
    b = f.settings.budget
    last = max(f.spoken_log, default=None)
    if c.importance < 3 and last is not None and f.now - last < b.min_gap_s:
        return False
    if sum(1 for t in f.spoken_log if f.now - t < 3600) >= b.per_hour:
        return False
    if sum(1 for t in f.spoken_log if f.now - t < 86400) >= b.per_day:
        return False
    src = SOURCE_OF.get(c.kind, c.kind)
    return sum(1 for t in f.source_spoken.get(src, ()) if f.now - t < 3600) < SOURCE_PER_HOUR


def _kind_cap_ok(c: Candidate, f: Facts) -> bool:
    """Learned per-kind daily cap (rolling 24 h). Importance 3 (reminders, deadlines) is exempt: the user set those."""
    cap = f.kind_caps.get(c.kind)
    if cap is None or c.importance >= 3:
        return True
    return sum(1 for t in f.kind_spoken.get(c.kind, ()) if f.now - t < 86400) < cap


def decide(c: Candidate, f: Facts) -> Decision:
    s = f.settings
    muted = f.muted_until.get(c.kind, 0.0) > f.now
    # 1
    if f.kill_switch:
        return Decision(Action.DROP, 1, "kill switch")
    if not s.enabled:
        return Decision(Action.DROP, 1, "announcer off")
    if not s.kind_on(c.kind):
        return Decision(Action.DROP, 1, "kind disabled")
    if muted:
        return Decision(Action.DROP, 1, "kind muted until midnight", MUTED)
    # 2 (health and mental health never reach speech; rule 3's dedupe is applied inside this branch)
    if c.privacy == "mental_health" or c.kind.startswith("wellbeing."):
        return Decision(Action.DROP, 2, "mental health is never announced", SUPPRESSED)
    if c.privacy == "health" or c.kind.startswith("health."):
        if f.state in _DEDUPE_STATES:
            return Decision(Action.DROP, 3, "dedupe (health)")
        if not s.health_neutral:
            return Decision(Action.DROP, 2, "health neutral line off", SUPPRESSED)
        if in_quiet(f.local_hour_min, f.quiet_start, f.quiet_end) or f.sys.dnd:
            return Decision(Action.DROP, 2, "health, quiet or DND", SUPPRESSED)
        return Decision(Action.NOTIFY, 2, "health: neutral notification only", NOTIFIED, generic=True)
    # 3
    if f.state in _DEDUPE_STATES:
        if f.state == SPOKEN and c.importance == 3 and f.last_delivered is not None:
            elapsed = f.now - f.last_delivered
            if f.deliveries == 1 and elapsed >= REANNOUNCE_AFTER_S:
                pass  # announce once more, falls through the other rules
            elif f.deliveries == 2 and elapsed >= REANNOUNCE_AFTER_S:
                return Decision(
                    Action.NOTIFY,
                    3,
                    "unacknowledged after two announcements",
                    NOTIFIED,
                    generic=_generic(f),
                )
            else:
                return Decision(Action.DROP, 3, "dedupe")
        else:
            return Decision(Action.DROP, 3, "dedupe")
    if f.not_before is not None and f.now < f.not_before:
        return Decision(Action.WAIT, 3, "held until later")
    # 4
    if c.expires_utc is not None and f.now > c.expires_utc:
        return Decision(Action.EXPIRE, 4, "expired", EXPIRED)
    sug = c.suggestion
    # 5
    if in_quiet(f.local_hour_min, f.quiet_start, f.quiet_end):
        if sug:
            return Decision(Action.WAIT, 5, "quiet hours, suggestion held")
        return Decision(Action.NOTIFY, 5, "quiet hours", QUEUED, generic=_generic(f), digest=True)
    # 6 (unknown Do Not Disturb: a notification, never speech)
    if f.sys.dnd or f.dnd_until > f.now:
        if sug:
            return Decision(Action.WAIT, 6, "do not disturb, suggestion held")
        return Decision(Action.QUEUE, 6, "do not disturb", QUEUED)
    if f.sys.dnd is None:
        if sug:
            return Decision(Action.WAIT, 6, "do not disturb unknown, suggestion held")
        return Decision(Action.NOTIFY, 6, "do not disturb unknown", NOTIFIED, generic=True)
    # 7
    if f.sys.locked:
        if sug:
            return Decision(Action.WAIT, 7, "locked, suggestion held")
        return Decision(Action.QUEUE, 7, "screen locked", QUEUED)
    if f.sys.locked is None:
        if sug:
            return Decision(Action.WAIT, 7, "lock state unknown, suggestion held")
        return Decision(Action.NOTIFY, 7, "lock state unknown", NOTIFIED, generic=True)
    # 8
    if f.sys.meeting or f.sys.meeting is None:
        if sug:
            return Decision(Action.WAIT, 8, "meeting, suggestion held")
        why = "meeting" if f.sys.meeting else "meeting state unknown"
        return Decision(Action.NOTIFY, 8, why, NOTIFIED, generic=True)
    # 8b: the user paused Jarvis: a silent notification at once, never speech, no waiting for a quiet moment
    if f.voice_paused:
        if sug:
            return Decision(Action.WAIT, 8, "Jarvis is paused, suggestion held")
        return Decision(Action.NOTIFY, 8, "Jarvis is paused", NOTIFIED, generic=_generic(f))
    # 9a: another tool is speaking (or that cannot be told): queue, never talk over it
    if f.sys.other_speech is not False:
        if f.wait_since is not None and f.now - f.wait_since >= TURN_WAIT_S and not sug:
            return Decision(
                Action.NOTIFY, 9, "other speech still going after 120 s", NOTIFIED, generic=_generic(f)
            )
        return Decision(
            Action.WAIT, 9, "other speech in progress" if f.sys.other_speech else "other speech unknown"
        )
    # 9
    if f.turn_active:
        if f.wait_since is not None and f.now - f.wait_since >= TURN_WAIT_S and not sug:
            return Decision(Action.NOTIFY, 9, "turn still active after 120 s", NOTIFIED, generic=_generic(f))
        return Decision(Action.WAIT, 9, "turn active")
    # 10
    if not _kind_cap_ok(c, f):
        if sug:
            return Decision(Action.WAIT, 10, "over this kind's learned daily cap, suggestion held")
        return Decision(Action.NOTIFY, 10, "over this kind's daily cap", NOTIFIED, generic=_generic(f))
    if not _budget_ok(c, f):
        if sug:
            return Decision(Action.WAIT, 10, "over budget, suggestion held")
        return Decision(Action.NOTIFY, 10, "over speech budget", NOTIFIED, generic=_generic(f))
    if sug:
        if f.suggestions_today >= s.suggestions_per_day:
            return Decision(Action.DROP, 10, "suggestion limit for today", SUPPRESSED)
        if f.suggestion_cooldown_until > f.now:
            return Decision(Action.DROP, 10, "suggestion cooling down", SUPPRESSED)
    # 12 (11, coalescing, is applied by the caller over the batch of SPEAK decisions)
    generic = s.privacy_mode or (c.names and s.headphones_only_names and not f.sys.headphones)
    if c.importance >= 3:
        return Decision(Action.SPEAK, 12, "importance 3 is spoken", SPOKEN, generic=generic)
    if c.importance == 2:
        return Decision(
            Action.SPEAK, 12, "importance 2: chime and spoken", SPOKEN, chime=True, generic=generic
        )
    return Decision(Action.NOTIFY, 12, "importance 1 is a notification", NOTIFIED, generic=_generic(f))


_COUNT_WORDS = {2: "Two", 3: "Three"}
FOOTER = "Say more, snooze, or done."


def coalesce(lines: list[str]) -> str:
    """Rule 11: items due within 60 s of each other become one utterance ('Two things: ...')."""
    lines = [ln.strip().rstrip(".") for ln in lines if ln.strip()]
    if not lines:
        return ""
    if len(lines) == 1:
        return lines[0] + "."
    shown, extra = lines[:MAX_COALESCED], len(lines) - MAX_COALESCED
    head = (
        f"{_COUNT_WORDS.get(len(shown), str(len(shown)))} things: "
        if extra <= 0
        else f"{len(lines)} things: "
    )
    tail = f" And {extra} more on screen." if extra > 0 else ""
    return head + ". ".join(shown) + "." + tail
