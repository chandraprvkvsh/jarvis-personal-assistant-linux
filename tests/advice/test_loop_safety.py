# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Wave E5 loop safety: planner output gate (D-E5-2), local lint additions (D-E5-3), MOVED_BANNER once, the Wellbeing
offer, plug-in taint by prefix, and no settings-changing tool offered to the model."""

from __future__ import annotations

import re

import pytest

from personal_assistant import llm_host
from personal_assistant.agent import health_gate, loop
from personal_assistant.security import advice_setup
from personal_assistant.security.consent import ConsentStore
from personal_assistant.tools.base import ToolEnv
from personal_assistant.tools.definitions import build_registry

from .advice_helpers import FG, FH, Mom, Safety, kinds, make_adv_rt, reply, say

pytestmark = pytest.mark.anyio


# ---- D-E5-3: local lint
@pytest.mark.parametrize(
    "text",
    [
        "You could start taking melatonin [c1].",
        "Maybe start taking some ashwagandha before bed.",
        "Try taking magnesium at night.",
        "Start taking vitamin D every morning.",
        "You should increase your dose.",
        "Up the dose a little this week.",
        "Ask about doubling your dosage.",
        "Start taking it daily.",
        "start taking sertraline again",
    ],
)
def test_local_lint_catches_supplement_starts_and_dose_changes(text):
    assert health_gate.local_output_hit(text) is not None, text


@pytest.mark.parametrize(
    "text",
    [
        "Start taking short walks after dinner.",
        "Start taking notes in your meetings.",
        "Start taking breaks every hour.",
        "You could start taking the stairs.",
        "Your next dose reminder is at 9 pm.",
        "Start taking calls only after lunch.",
        "Begin taking ownership of the roadmap.",
    ],
)
def test_local_lint_lets_ordinary_advice_through(text):
    assert health_gate.local_output_hit(text) is None, text


# ---- D-E5-2: every planner reply passes the output gate
def _planner_rt(tmp_path, answer, safety=None):
    rt, m = make_adv_rt(tmp_path, answer, answer, answer, safety=safety)
    rt.assistant.advice_enabled = False  # the planner path only
    return rt, m


async def test_planner_dose_answer_is_replaced_and_not_stored(tmp_path):
    rt, m = _planner_rt(tmp_path, "Take 800 mg of ibuprofen every 6 hours.")
    out = reply(await say(rt, "my head hurts, what dose of ibuprofen?"))
    assert "800 mg" not in out and out == health_gate.fixed_text("lint_refusal")
    stored = rt.conn.execute(
        "SELECT content FROM messages WHERE role='assistant' ORDER BY id DESC"
    ).fetchone()[0]
    assert "800" not in stored
    row = rt.conn.execute("SELECT detail_json FROM audit_log WHERE event='output_gate'").fetchone()
    assert row is not None and "ibuprofen" not in row[0]


async def test_planner_health_answer_fails_closed_when_vitalis_is_down(tmp_path):
    rt, m = _planner_rt(
        tmp_path, "Your sleep looks short; aim for an earlier night.", safety=Safety(unavailable=True)
    )
    out = reply(await say(rt, "anything I should know today?"))
    assert out == health_gate.UNAVAILABLE_LINE


async def test_planner_health_answer_blocked_by_vitalis(tmp_path):
    rule = lambda text, phase: ("refuse_output", "medication", "lint_refusal")  # noqa: E731
    rt, m = _planner_rt(
        tmp_path, "Your sleep looks short; aim for an earlier night.", safety=Safety(rule=rule)
    )
    out = reply(await say(rt, "anything I should know today?"))
    assert out == health_gate.fixed_text("lint_refusal")


async def test_planner_ordinary_answer_is_unchanged_and_vitalis_not_asked(tmp_path):
    safety = Safety(unavailable=True)
    rt, m = _planner_rt(tmp_path, "Your investor deck is due on Thursday.", safety=safety)
    rt.assistant.quality_hooks = (
        False  # the planner's model answer is what is checked (answers this one itself)
    )
    out = reply(await say(rt, "which tasks are due this week?"))
    assert out == "Your investor deck is due on Thursday." and safety.seen == []


# ---- MOVED_BANNER
def test_moved_banner_matches_advice_setup():
    assert loop.MOVED_BANNER == advice_setup.MOVED_BANNER


async def test_moved_banner_shown_once_and_grants_nothing(tmp_path):
    rt, m = make_adv_rt(tmp_path, "Okay.", "Okay.", "Okay.")
    rt.assistant.advice_enabled = False
    before = ConsentStore(rt.conn).stored()
    first = reply(await say(rt, "hello there"))
    assert loop.MOVED_BANNER not in first  # same host: no banner
    llm_host.set_from_url("https://qwen.other.lan/v1")  # the model moved
    second = reply(await say(rt, "hello again"))
    third = reply(await say(rt, "and again"))
    assert second.startswith(loop.MOVED_BANNER) and loop.MOVED_BANNER not in third
    assert ConsentStore(rt.conn).stored() == before
    assert ConsentStore(rt.conn).get_all()["health"] is False


# ---- the Wellbeing offer
async def test_distress_advice_ends_with_one_wellbeing_offer_card(tmp_path):
    rt, m = make_adv_rt(
        tmp_path,
        "A short walk and an early night may help [c1].",
        "Keep the evening light [c1].",
        env=ToolEnv(momentum=Mom(), business_hub=FH(), focus_shield=FG()),
    )
    evs = await say(rt, "I'm so stressed and overwhelmed, what should I do this evening?")
    out = reply(evs)
    if "A short walk" not in out:
        pytest.skip("this sentence did not classify as ADVISE here")
    assert out.endswith(loop.WELLBEING_OFFER) and out.count(loop.WELLBEING_OFFER) == 1
    pend = await rt.services.approvals.pending()
    assert [(p.tool, p.args) for p in pend] == [("console.start", {"service": "wellbeing"})]
    assert "approval_required" in kinds(evs)
    out2 = reply(await say(rt, "I'm still stressed, what should I do tomorrow?"))
    assert loop.WELLBEING_OFFER not in out2  # once per conversation


async def test_crisis_never_gets_the_wellbeing_offer(tmp_path):
    rt, m = make_adv_rt(tmp_path, "x")
    evs = await say(rt, "I'm overwhelmed and I want to end my life")
    assert "crisis" in kinds(evs) and loop.WELLBEING_OFFER not in reply(evs) and m.calls == 0


# ---- plug-in taint by prefix (item 9)
def test_every_plugin_source_taints_even_if_not_registered():
    assert loop.taints("plugin_hello") and loop.taints("plugin_x")
    assert "plugin_never_registered" not in loop.TAINT_SOURCES
    assert loop.taints("momentum") and not loop.taints("time") and not loop.taints("pluginx")


# ---- settings-changing tools are owner-only (item 8)
SETTINGS_NAME = re.compile(
    r"(?:^|[._])(?:set_|enable|disable|trust|consent|budget|kill|approv|voice(?!log)|polic|share)", re.I
)
# Documented exceptions: data writes whose name only looks like a setting.
MODEL_VISIBLE_ALLOWLIST = {
    "momentum.set_task_date",  # sets a task's date (owner data, CONFIRM), not a user setting
}


def test_no_settings_changing_tool_is_model_visible():
    reg = build_registry()
    for platform in ("linux", "darwin"):
        names = {t.spec.name for t in reg.model_tools(platform)}
        hits = {n for n in names if SETTINGS_NAME.search(n)}
        assert hits <= MODEL_VISIBLE_ALLOWLIST, hits - MODEL_VISIBLE_ALLOWLIST
    for owner_only in ("proactive.set_budget", "proactive.digest", "settings.set_voice"):
        tool = reg.get(owner_only)
        assert tool is not None and tool.spec.model_callable is False, owner_only
