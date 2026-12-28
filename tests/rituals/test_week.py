# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
import pytest

from personal_assistant.rituals.models import RitualError

pytestmark = pytest.mark.anyio


def sources(**over):
    async def momentum(_q):
        return {"completed_count": 5, "open_count": 12, "stale_count": 2,
                "tasks": [{"title": "SECRET-TASK-TITLE"}]}  # fmt: skip

    async def focus(_q):
        return {"distraction_events": 3, "window_title": "SECRET-WINDOW"}

    out = {"momentum": momentum, "focus_shield": focus}
    out.update(over)
    return out


async def test_week_review_builds_counts_and_three_questions(svc):
    rev = await svc.week.start(sources())
    assert rev["week_start"] == "2026-12-21"
    assert [q["key"] for q in rev["questions"]] == ["worked", "drained", "commitment"]
    s = rev["summary"]
    assert "5" in s and "12" in s and "2" in s
    assert "SECRET" not in s and "SECRET" not in str(rev["facts"])  # counts only, never titles


async def test_week_review_survives_a_down_source_and_says_so(svc):
    async def boom(_q):
        raise RuntimeError("down")

    rev = await svc.week.start(sources(momentum=boom))
    assert "momentum" in rev["down"]
    assert "could not be reached" in rev["summary"]


async def test_week_review_with_no_sources_says_little_data(svc):
    rev = await svc.week.start({})
    assert "little data" in rev["summary"].lower()


async def test_second_start_in_the_same_week_returns_the_same_review(svc):
    a = await svc.week.start(sources())
    b = await svc.week.start(sources())
    assert a["id"] == b["id"]


async def test_answers_stored_with_default_categories_and_overwritten(svc):
    await svc.week.start(sources())
    svc.week.answer("worked", "shipped the demo")
    svc.week.answer("drained", "context switching")
    svc.week.answer("commitment", "block mornings for deep work")
    svc.week.answer("worked", "shipped the demo and slept")  # overwrite
    rows = {
        r["question"]: (r["text"], r["category"]) for r in svc.conn.execute("SELECT * FROM rit_week_answers")
    }
    assert rows["worked"] == ("shipped the demo and slept", "general")
    assert rows["drained"][1] == "general"
    assert rows["commitment"][1] == "startup"


async def test_owner_can_tag_a_personal_answer_relationship_or_health_only_explicitly(svc):
    svc.week.answer("drained", "argued with the family", category="relationship")
    svc.week.answer("worked", "slept eight hours", category="health")
    cats = {r["question"]: r["category"] for r in svc.conn.execute("SELECT * FROM rit_week_answers")}
    assert cats == {"drained": "relationship", "worked": "health"}
    with pytest.raises(RitualError):
        svc.week.answer("worked", "x", category="finance")
    with pytest.raises(RitualError):
        svc.week.answer("worked", "x", category="bogus")
    with pytest.raises(RitualError):
        svc.week.answer("nonsense", "x")


async def test_history_is_the_last_four_weeks_newest_first(svc, clock):
    for i in range(6):
        svc.week.answer("worked", f"week {i}")
        clock.advance(days=7)
    hist = svc.week.history()
    assert [h["answers"]["worked"]["text"] for h in hist] == ["week 5", "week 4", "week 3", "week 2"]


async def test_history_for_the_model_hides_private_answers(svc):
    svc.week.answer("worked", "public win")
    svc.week.answer("drained", "PRIVATE-WORDS", category="relationship")
    visible = svc.week.history(model_safe=True)
    assert "PRIVATE-WORDS" not in str(visible)
    assert visible[0]["withheld"] == 1
    assert "PRIVATE-WORDS" in str(svc.week.history())


async def test_last_weeks_commitment_is_quoted_in_this_weeks_summary(svc, clock):
    svc.week.answer("commitment", "call three customers")
    clock.advance(days=7)
    rev = await svc.week.start(sources())
    assert "call three customers" in rev["summary"]


async def test_private_commitment_is_not_quoted_in_the_summary(svc, clock):
    svc.week.answer("commitment", "PRIVATE-PLAN", category="relationship")
    clock.advance(days=7)
    rev = await svc.week.start(sources())
    assert "PRIVATE-PLAN" not in rev["summary"]
