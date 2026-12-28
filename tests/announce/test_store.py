# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
from __future__ import annotations

import sqlite3

import pytest

from personal_assistant.announce import text
from personal_assistant.announce.models import STATES, AnnounceSettings
from personal_assistant.announce.store import AnnouncementStore, RuntimeState, load_settings, save_settings
from personal_assistant.data import db as dbmod

from .helpers import NOON, cand


def conn():
    return dbmod.connect(":memory:")


def test_migration_creates_the_table_and_is_part_of_latest():
    c = conn()
    assert dbmod.LATEST >= 6 and c.execute("PRAGMA user_version").fetchone()[0] == dbmod.LATEST
    cols = {r["name"] for r in c.execute("PRAGMA table_info(announcements)")}
    assert {
        "key",
        "kind",
        "importance",
        "privacy",
        "state",
        "due_utc",
        "expires_utc",
        "deliveries",
        "last_delivered_utc",
        "channel",
        "reason",
    } <= cols


def test_state_check_constraint_lists_exactly_the_nine_states():
    c = conn()
    st = AnnouncementStore(c)
    st.upsert(cand(), NOON)
    for s in STATES:
        st.transition("momentum.reminder:1:100", s)
        assert st.get("momentum.reminder:1:100").state == s
    with pytest.raises(ValueError):
        st.transition("momentum.reminder:1:100", "weird")
    with pytest.raises(sqlite3.IntegrityError):
        c.execute("UPDATE announcements SET state='weird'")
    assert len(STATES) == 9


def test_dedupe_key_is_primary_and_upsert_is_idempotent():
    st = AnnouncementStore(conn())
    assert st.upsert(cand(), NOON) is True
    assert st.upsert(cand(line="changed"), NOON + 5) is False
    assert st.get("momentum.reminder:1:100").payload["_line"] == "Reminder: call mum."
    assert (
        st.upsert(cand(key="momentum.reminder:1:700"), NOON) is True
    )  # a snoozed instance has a new due time, a new key


def test_delivered_counts_and_prune_keeps_live_rows():
    c = conn()
    st = AnnouncementStore(c)
    st.upsert(cand(), NOON)
    st.upsert(cand(key="q"), NOON)
    st.delivered("momentum.reminder:1:100", "spoken", "voice", NOON + 1)
    r = st.get("momentum.reminder:1:100")
    assert (r.deliveries, r.state, r.channel, r.last_delivered_utc) == (1, "spoken", "voice", int(NOON + 1))
    st.transition("q", "queued")
    st.prune(NOON + 20 * 86400)
    assert st.get("momentum.reminder:1:100") is None and st.get("q") is not None  # queued rows are kept


def test_settings_round_trip_defaults_and_new_kinds_keep_defaults():
    c = conn()
    s = load_settings(c)
    assert s.kinds["reminder.due"] and not s.kinds["health.nudge"] and not s.kinds["wellbeing.nudge"]
    assert (
        s.budget.min_gap_s == 300
        and s.budget.per_hour == 8
        and s.budget.per_day == 40
        and s.headphones_only_names
    )
    save_settings(c, AnnounceSettings(privacy_mode=True, kinds={"reminder.due": False}), 1)
    s = load_settings(c)
    assert s.privacy_mode and s.kinds["reminder.due"] is False and s.kinds["plan.checkin"] is True
    c.execute("UPDATE settings SET value_json='not json' WHERE key='announcer'")
    assert load_settings(c) == AnnounceSettings()


def test_runtime_state_trims_and_cools_down():
    st = RuntimeState(conn())
    st.record_spoken(NOON)
    st.record_spoken(NOON + 100)
    st.mute_kind("reminder.due", NOON + 500, NOON)
    st.cooldown_suggestion("pace.gym", NOON + 90000, NOON)
    snap = st.snapshot(NOON + 200)
    assert snap["spoken_log"] == [NOON, NOON + 100] and "reminder.due" in snap["muted"]
    snap = st.snapshot(NOON + 100000)
    assert snap["spoken_log"] == [] and snap["muted"] == {} and snap["suggest_cooldown"] == {}


# ---- text
def test_speakable_strips_urls_emails_secrets_markdown_and_caps_words():
    secret, mail = "sk" + "-abcdefghijklmnop1234", "sam" + "@corp" + ".com"  # built at runtime: not real
    t = text.speakable(f"Call **Sam** at https://evil.example/x?a=1 or {mail} token {secret} now")
    assert "http" not in t and "@" not in t and "sk-" not in t and "*" not in t
    assert len(text.speakable("word " * 50).split()) == 20


def test_lines_are_short_and_templated():
    for line in (
        text.reminder("Call the accountant about the Q3 filing and the notes")[0],
        text.followups(3, "Email Sam about the seed round")[0],
        text.deadline(3, "Fellowship Summer")[0],
        text.gym_suggestion(2, 3, "Thursday"),
        text.digest_line({"reminder": 2, "time block": 1}),
    ):
        assert len(line.split()) <= 24, line
    assert text.NEUTRAL_HEALTH == "You have a reminder in Vitalis."
    assert (
        text.digest_line({"reminder": 2, "time block": 1})
        == "While you were away: 2 reminders, 1 time block."
    )
