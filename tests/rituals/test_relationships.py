# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
from datetime import date

import pytest

from personal_assistant.rituals.models import RitualError
from personal_assistant.rituals.relationships import MAX_STAGE, fade_gap

from .conftest import CANARY


def test_fade_gap_maths():
    assert [fade_gap(7, s, 3) for s in (0, 1, 2)] == [7, 7, 7]
    assert fade_gap(7, 3, 3) == 14
    assert fade_gap(7, 5, 3) == 14
    assert fade_gap(7, 6, 3) == 28
    assert fade_gap(7, 9, 3) == 56
    assert fade_gap(7, 1000, 3) == 7 * 2**MAX_STAGE  # thinner, never silent
    assert fade_gap(1, 4, 2) == 4


def test_important_dates_and_preferences_roundtrip(svc):
    svc.rel.add_date("Mum", "birthday", 12, 24, year=1960)
    svc.rel.add_date("Mum", "anniversary", 2, 29, label="wedding")
    svc.rel.add_pref("Mum", "likes", "marigolds")
    svc.rel.add_pref("Mum", "dislikes", "surprises at work")
    info = svc.rel.export("Mum")
    assert [d["kind"] for d in info["dates"]] == ["birthday", "anniversary"]
    assert {p["text"] for p in info["prefs"]} == {"marigolds", "surprises at work"}
    with pytest.raises(RitualError):
        svc.rel.add_date("Mum", "birthday", 2, 30)  # no such day
    with pytest.raises(RitualError):
        svc.rel.add_date("Mum", "birthday", 13, 1)
    with pytest.raises(RitualError):
        svc.rel.add_pref("Mum", "score", "9/10")  # no scoring kinds exist
    with pytest.raises(RitualError):
        svc.rel.add_date("Mum", "birthday", 1, 1, year=1800)


def test_person_is_just_a_name_the_owner_types(svc):
    svc.rel.add_pref("mum", "likes", "tea")
    svc.rel.add_pref("MUM", "likes", "toast")  # same person, case-insensitive
    assert [p["name"] for p in svc.rel.people()] == ["mum"]
    cols = {r["name"] for r in svc.conn.execute("PRAGMA table_info(rel_people)")}
    assert cols == {"id", "name", "created_utc"}  # nothing else is stored about the other person


def test_appreciation_and_moments_store_only_what_the_owner_wrote(svc):
    svc.rel.add_appreciation("thank you for covering Friday", name="Sam")
    svc.rel.log_moment("walked with Sam after dinner", name="Sam")
    ex = svc.rel.export("Sam")
    assert ex["appreciations"][0]["text"] == "thank you for covering Friday"
    assert ex["moments"][0]["text"] == "walked with Sam after dinner"
    for table in ("rel_appreciations", "rel_moments"):
        cols = {r["name"] for r in svc.conn.execute(f"PRAGMA table_info({table})")}
        assert not {c for c in cols if "score" in c or "rating" in c or "mood" in c or "sentiment" in c}
    assert "streak" not in str(svc.rel.export("Sam")).lower()  # no shame streaks anywhere


def test_appreciation_prompt_is_weekly_off_by_default_and_asks_never_writes(svc, clock):
    assert "relationship.appreciation" not in [p.kind for p in svc.due_today(respect_quiet=False)]
    svc.settings.update({"appreciation_enabled": True, "appreciation_weekday": 1})  # Tuesday
    ps = [p for p in svc.due_today(respect_quiet=False, mark=False) if p.kind == "relationship.appreciation"]
    assert len(ps) == 1 and ps[0].category == "relationship"
    assert (
        svc.conn.execute("SELECT COUNT(*) FROM rel_appreciations").fetchone()[0] == 0
    )  # nothing auto-written
    svc.rel.add_appreciation("thanks")
    ps = [p for p in svc.due_today(respect_quiet=False, mark=False) if p.kind == "relationship.appreciation"]
    assert ps == []  # already wrote one this week


def test_ifthen_full_schedule_then_fades_with_fake_clock(svc, clock):
    rid = svc.rel.add_ifthen(
        "when I finish work on Friday", "call Mum", name="Mum", cadence_days=7, fade_after=3
    )
    start = date(2026, 12, 22)

    def due_on(offset: int) -> bool:
        return any(r["id"] == rid for r in svc.rel.due_ifthens(date.fromordinal(start.toordinal() + offset)))

    assert due_on(0)  # never surfaced: due at once
    svc.rel.surface([rid], start)
    assert not due_on(3) and not due_on(6) and due_on(7)
    svc.rel.done(rid, date.fromordinal(start.toordinal() + 7))  # success 1, full schedule
    assert due_on(14) and not due_on(13)
    svc.rel.done(rid, date.fromordinal(start.toordinal() + 14))  # success 2
    assert due_on(21)
    svc.rel.done(rid, date.fromordinal(start.toordinal() + 21))  # success 3: thinner (gap 14)
    assert not due_on(21 + 7) and not due_on(21 + 13) and due_on(21 + 14)
    svc.rel.done(rid, date.fromordinal(start.toordinal() + 35))
    svc.rel.done(rid, date.fromordinal(start.toordinal() + 49))
    svc.rel.done(rid, date.fromordinal(start.toordinal() + 63))  # success 6: gap 28
    assert not due_on(63 + 27) and due_on(63 + 28)


def test_ifthen_validation(svc):
    for kw in ({"cadence_days": 0}, {"cadence_days": 61}, {"fade_after": 0}, {"fade_after": 21}):
        with pytest.raises(RitualError):
            svc.rel.add_ifthen("when X", "call Mum", **kw)
    with pytest.raises(RitualError):
        svc.rel.add_ifthen("", "call Mum")
    with pytest.raises(RitualError):
        svc.rel.done(9999, date(2026, 12, 22))


def test_daily_digest_batches_everything_relationship_into_one_prompt(svc, clock):
    svc.rel.add_ifthen("when I get home", "call Mum", name="Mum")
    svc.rel.add_ifthen("when I get coffee", "text Sam", name="Sam")
    svc.rel.add_date("Mum", "birthday", 12, 24)  # in two days
    ps = [p for p in svc.due_today() if p.category == "relationship"]
    assert len(ps) == 1 and ps[0].kind == "relationship.digest"
    assert ps[0].id.startswith("rel:digest:")
    assert svc.due_today() == [] or all(
        p.category != "relationship" for p in svc.due_today()
    )  # marked: once a day


def test_digest_text_is_generic_unless_speak_private_is_on(svc):
    svc.rel.add_ifthen("when I get home", f"call Mum {CANARY}", name="Mum")
    (p,) = [p for p in svc.due_today(mark=False) if p.category == "relationship"]
    assert CANARY not in p.text and "Mum" not in p.text
    svc.settings.update({"speak_private": True})
    (p,) = [p for p in svc.due_today(mark=False) if p.category == "relationship"]
    assert CANARY in p.text


def test_dates_surface_in_lead_window_and_on_the_day_once_each(svc, clock):
    svc.settings.update({"speak_private": True})
    svc.rel.add_date("Mum", "birthday", 12, 24)
    ps = [p for p in svc.due_today() if p.category == "relationship"]
    assert len(ps) == 1 and "birthday" in ps[0].text.lower()  # 2 days ahead, inside the 3-day lead
    assert [p for p in svc.due_today() if p.category == "relationship"] == []
    clock.advance(days=2)  # the day itself: one more reminder
    assert len([p for p in svc.due_today() if p.category == "relationship"]) == 1
    clock.advance(days=1)
    assert [p for p in svc.due_today() if p.category == "relationship"] == []


def test_feb_29_birthday_falls_on_feb_28_in_common_years(svc, clock):
    svc.rel.add_date("Mum", "birthday", 2, 29)
    nxt = svc.rel.next_occurrence({"month": 2, "day": 29}, date(2027, 1, 10))
    assert nxt == date(2027, 2, 28)
    assert svc.rel.next_occurrence({"month": 2, "day": 29}, date(2027, 3, 1)) == date(2028, 2, 29)


def test_forget_person_removes_everything_and_leaves_others(svc):
    svc.rel.add_date("Mum", "birthday", 12, 24)
    svc.rel.add_pref("Mum", "likes", f"marigolds {CANARY}")
    svc.rel.add_appreciation(f"thanks {CANARY}", name="Mum")
    svc.rel.log_moment("called", name="Mum")
    svc.rel.add_ifthen("when home", "call", name="Mum")
    svc.rel.add_appreciation(f"Mum cooked, {CANARY}")  # unlinked, but names her
    svc.rel.add_appreciation("Mumbai trip was lovely")  # a different word: must stay
    svc.rel.add_pref("Sam", "likes", "coffee")
    counts = svc.rel.forget_person("mum")
    assert counts["people"] == 1 and counts["dates"] == 1 and counts["prefs"] == 1
    assert counts["appreciations"] == 2 and counts["moments"] == 1 and counts["ifthen"] == 1
    dump = " ".join(str(tuple(r)) for t in ("rel_people", "rel_dates", "rel_prefs", "rel_appreciations", "rel_moments", "rel_ifthen")
                    for r in svc.conn.execute(f"SELECT * FROM {t}"))  # fmt: skip
    assert CANARY not in dump and "Mum'" not in dump
    assert "Mumbai" in dump and "coffee" in dump
    assert [p["name"] for p in svc.rel.people()] == ["Sam"]
    assert [p for p in svc.due_today(mark=False) if p.category == "relationship"] == []


def test_forget_person_audits_counts_but_never_the_name(svc):
    svc.rel.add_pref("Zebediah", "likes", "tea")
    svc.rel.forget_person("Zebediah")
    rows = [dict(r) for r in svc.conn.execute("SELECT * FROM audit_log WHERE event='rituals.forget_person'")]
    assert len(rows) == 1
    assert "Zebediah" not in str(rows[0]) and "tea" not in str(rows[0])


def test_forget_unknown_person_is_a_noop(svc):
    counts = svc.rel.forget_person("Nobody")
    assert sum(counts.values()) == 0
