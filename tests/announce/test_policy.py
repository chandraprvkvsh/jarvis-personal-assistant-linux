# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
import pytest

from personal_assistant.announce.models import Action, AnnounceSettings, Budget, SysState
from personal_assistant.announce.policy import coalesce, decide, in_quiet

from .helpers import NOON, cand, facts

N = NOON + 5


def kinds_off(**off: bool) -> AnnounceSettings:
    s = AnnounceSettings()
    s.kinds.update(off)
    return s


# (id, candidate kwargs, facts kwargs, expected action, expected rule, expected new_state)
CASES = [
    ("1 kill switch", {}, {"kill_switch": True}, Action.DROP, 1, None),
    ("1 announcer off", {}, {"settings": AnnounceSettings(enabled=False)}, Action.DROP, 1, None),
    ("1 kind disabled", {}, {"settings": kinds_off(**{"reminder.due": False})}, Action.DROP, 1, None),
    ("1 kind muted", {}, {"muted_until": {"reminder.due": N + 100}}, Action.DROP, 1, "muted"),
    ("1 mute lapsed", {}, {"muted_until": {"reminder.due": N - 1}}, Action.SPEAK, 12, "spoken"),
    (
        "2 health neutral notification",
        {"kind": "health.nudge", "privacy": "health", "importance": 2},
        {"settings": kinds_off(**{"health.nudge": True})},
        Action.NOTIFY,
        2,
        "notified",
    ),
    (
        "2 health kind off by default is rule 1",
        {"kind": "health.nudge", "privacy": "health"},
        {},
        Action.DROP,
        1,
        None,
    ),
    (
        "2 health, neutral toggle off",
        {"kind": "health.nudge", "privacy": "health"},
        {
            "settings": AnnounceSettings(health_neutral=False).model_copy(
                update={"kinds": {"health.nudge": True}}
            )
        },
        Action.DROP,
        2,
        "suppressed",
    ),
    (
        "2 mental health always dropped",
        {"kind": "wellbeing.nudge", "privacy": "mental_health"},
        {"settings": kinds_off(**{"wellbeing.nudge": True})},
        Action.DROP,
        2,
        "suppressed",
    ),
    ("3 spoken", {}, {"state": "spoken", "deliveries": 1, "last_delivered": N - 10}, Action.DROP, 3, None),
    ("3 acked", {}, {"state": "acked"}, Action.DROP, 3, None),
    ("3 muted", {}, {"state": "muted"}, Action.DROP, 3, None),
    ("3 snoozed", {}, {"state": "snoozed"}, Action.DROP, 3, None),
    ("3 notified", {}, {"state": "notified"}, Action.DROP, 3, None),
    (
        "3 re-announce once after 15 min (importance 3)",
        {},
        {"state": "spoken", "deliveries": 1, "last_delivered": N - 901},
        Action.SPEAK,
        12,
        "spoken",
    ),
    (
        "3 then only notified",
        {},
        {"state": "spoken", "deliveries": 2, "last_delivered": N - 901},
        Action.NOTIFY,
        3,
        "notified",
    ),
    (
        "3 importance 2 is never re-announced",
        {"importance": 2},
        {"state": "spoken", "deliveries": 1, "last_delivered": N - 5000},
        Action.DROP,
        3,
        None,
    ),
    ("3 held until not_before", {}, {"not_before": N + 60}, Action.WAIT, 3, None),
    ("3 not_before passed", {}, {"not_before": N - 1}, Action.SPEAK, 12, "spoken"),
    ("4 expired", {"expires_utc": N - 1}, {}, Action.EXPIRE, 4, "expired"),
    (
        "5 quiet hours",
        {},
        {"local_hour_min": 23 * 60 + 30},
        Action.NOTIFY,
        5,
        "queued",
    ),
    ("5 quiet hours early morning", {}, {"local_hour_min": 6 * 60 + 59}, Action.NOTIFY, 5, "queued"),
    ("5 quiet ends at 07:00", {}, {"local_hour_min": 7 * 60}, Action.SPEAK, 12, "spoken"),
    ("6 gnome dnd", {}, {"sys": SysState(dnd=True)}, Action.QUEUE, 6, "queued"),
    ("6 our own dnd", {}, {"dnd_until": N + 600}, Action.QUEUE, 6, "queued"),
    ("7 locked", {}, {"sys": SysState(locked=True)}, Action.QUEUE, 7, "queued"),
    ("8 meeting", {}, {"sys": SysState(meeting=True)}, Action.NOTIFY, 8, "notified"),
    ("9 active turn waits", {}, {"turn_active": True}, Action.WAIT, 9, None),
    ("9 active turn, waited 119 s", {}, {"turn_active": True, "wait_since": N - 119}, Action.WAIT, 9, None),
    (
        "9 active turn, waited 120 s",
        {},
        {"turn_active": True, "wait_since": N - 120},
        Action.NOTIFY,
        9,
        "notified",
    ),
    ("10 min gap over budget", {"importance": 2}, {"spoken_log": (N - 100,)}, Action.NOTIFY, 10, "notified"),
    ("10 min gap, importance 3 exempt", {}, {"spoken_log": (N - 100,)}, Action.SPEAK, 12, "spoken"),
    (
        "10 hourly cap",
        {"importance": 2},
        {"spoken_log": tuple(N - 400 - i * 60 for i in range(8))},
        Action.NOTIFY,
        10,
        "notified",
    ),
    (
        "10 hourly cap not reached",
        {"importance": 2},
        {"spoken_log": tuple(N - 400 - i * 60 for i in range(7))},
        Action.SPEAK,
        12,
        "spoken",
    ),
    (
        "10 daily cap",
        {"importance": 2},
        {"spoken_log": tuple(N - 4000 - i * 1000 for i in range(40)), "now": N},
        Action.NOTIFY,
        10,
        "notified",
    ),
    ("12 importance 3 speaks", {}, {}, Action.SPEAK, 12, "spoken"),
    ("12 importance 2 chimes", {"importance": 2}, {}, Action.SPEAK, 12, "spoken"),
    ("12 importance 1 notifies", {"importance": 1}, {}, Action.NOTIFY, 12, "notified"),
]


@pytest.mark.parametrize(("name", "ck", "fk", "action", "rule", "state"), CASES, ids=[c[0] for c in CASES])
def test_rules(name, ck, fk, action, rule, state):
    d = decide(cand(**ck), facts(**fk))
    assert (d.action, d.rule, d.new_state) == (action, rule, state), d.reason


def test_importance_2_has_chime_3_does_not():
    assert decide(cand(importance=2), facts()).chime is True
    assert decide(cand(importance=3), facts()).chime is False


def test_rule_order_first_match_wins():
    # quiet hours + DND + locked + meeting + active turn + over budget: rule 1 beats all, then 4, then 5
    everything = dict(
        local_hour_min=23 * 60,
        sys=SysState(dnd=True, locked=True, meeting=True),
        turn_active=True,
        spoken_log=(N - 1,),
    )
    assert decide(cand(importance=2), facts(kill_switch=True, **everything)).rule == 1
    assert decide(cand(importance=2, expires_utc=N - 1), facts(**everything)).rule == 4
    assert decide(cand(importance=2), facts(**everything)).rule == 5
    everything["local_hour_min"] = 12 * 60
    assert decide(cand(importance=2), facts(**everything)).rule == 6
    everything["sys"] = SysState(locked=True, meeting=True)
    assert decide(cand(importance=2), facts(**everything)).rule == 7
    everything["sys"] = SysState(meeting=True)
    assert decide(cand(importance=2), facts(**everything)).rule == 8
    everything["sys"] = SysState()
    assert decide(cand(importance=2), facts(**everything)).rule == 9
    everything["turn_active"] = False
    assert decide(cand(importance=2), facts(**everything)).rule == 10


def test_privacy_rule_beats_dedupe_and_everything_below():
    s = kinds_off(**{"health.nudge": True})
    d = decide(cand(kind="health.nudge", privacy="health"), facts(settings=s, kill_switch=False))
    assert d.action == Action.NOTIFY and d.generic and d.rule == 2


def test_health_never_speaks_whatever_the_importance():
    s = kinds_off(**{"health.nudge": True})
    for imp in (1, 2, 3):
        d = decide(cand(kind="health.nudge", privacy="health", importance=imp), facts(settings=s))
        assert d.action in (Action.NOTIFY, Action.DROP)


def test_health_dedupes_so_it_does_not_repeat_each_tick():
    s = kinds_off(**{"health.nudge": True})
    d = decide(cand(kind="health.nudge", privacy="health"), facts(settings=s, state="notified"))
    assert d.action == Action.DROP


def test_names_generic_without_headphones():
    c = cand(kind="deadline.application", importance=2, names=True)
    assert decide(c, facts()).generic is True
    assert decide(c, facts(sys=SysState(headphones=True))).generic is False
    off = AnnounceSettings(headphones_only_names=False)
    assert decide(c, facts(settings=off)).generic is False


def test_privacy_mode_is_generic_even_on_headphones_and_for_notifications():
    s = AnnounceSettings(privacy_mode=True)
    assert decide(cand(names=False), facts(settings=s, sys=SysState(headphones=True))).generic is True
    assert decide(cand(importance=1), facts(settings=s)).generic is True


def test_custom_budget():
    s = AnnounceSettings(budget=Budget(min_gap_s=0, per_hour=1, per_day=5))
    assert decide(cand(importance=2), facts(settings=s, spoken_log=(N - 1000,))).action == Action.NOTIFY


@pytest.mark.parametrize(
    ("minutes", "start", "end", "expected"),
    [(23 * 60, "22:00", "07:00", True), (3 * 60, "22:00", "07:00", True), (12 * 60, "22:00", "07:00", False),
     (13 * 60, "12:00", "14:00", True), (14 * 60, "12:00", "14:00", False), (7 * 60, "22:00", "07:00", False)],
)  # fmt: skip
def test_in_quiet(minutes, start, end, expected):
    assert in_quiet(minutes, start, end) is expected


# ---- suggestions
SUG = {"suggestion": True, "importance": 2, "kind": "pace.gym"}


@pytest.mark.parametrize(
    "fk",
    [{"local_hour_min": 23 * 60}, {"sys": SysState(dnd=True)}, {"sys": SysState(locked=True)},
     {"sys": SysState(meeting=True)}, {"turn_active": True, "wait_since": NOON - 9999}, {"spoken_log": (N - 5,)}],
)  # fmt: skip
def test_suggestions_wait_instead_of_queue_or_notify(fk):
    assert decide(cand(**SUG), facts(**fk)).action == Action.WAIT


def test_suggestion_daily_limit_and_cooldown():
    assert decide(cand(**SUG), facts()).action == Action.SPEAK
    assert decide(cand(**SUG), facts(suggestions_today=3)).action == Action.DROP
    assert decide(cand(**SUG), facts(suggestion_cooldown_until=N + 5)).action == Action.DROP
    assert decide(cand(**SUG), facts(suggestion_cooldown_until=N - 5)).action == Action.SPEAK


# ---- rule 11
def test_coalesce():
    assert coalesce(["Reminder: call mum."]) == "Reminder: call mum."
    assert coalesce(["A.", "B."]) == "Two things: A. B."
    assert coalesce(["A", "B", "C"]) == "Three things: A. B. C."
    out = coalesce(["A", "B", "C", "D", "E"])
    assert out.startswith("5 things: A. B. C.") and "2 more on screen" in out
    assert coalesce([]) == ""
