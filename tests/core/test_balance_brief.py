import json
from datetime import date

import pytest

from personal_assistant.adapters.balance import normalise
from personal_assistant.agent import balance_brief as bb
from personal_assistant.security import consent as c
from personal_assistant.tools.base import ToolEnv
from personal_assistant.tools.definitions import build_registry

from .balance_fakes import FakePlanner, row, week_json
from .helpers import FakeModel, call_chunks, collect, grant_bound, make_runtime, text_chunks

pytestmark = pytest.mark.anyio
PRIVATE_WORDS = ("Relationship time", "Exercise sessions", "Sleep nights")
OPEN_WORDS = ("Deep work blocks", "Rest blocks")
TODAY = date(2026, 12, 18)
WARN = {"text": "Several things are stacking up: exercise sessions 0 of 3, relationship time 0 of 2.",
        "signals": ["exercise", "relationship", "deadline"]}  # fmt: skip


def rt_with(tmp_path, model, planner=None):
    p = planner or FakePlanner()
    return make_runtime(tmp_path, model, env=ToolEnv(balance=p.adapter())), p


def audit_rows(rt):
    return [dict(r) for r in rt.conn.execute("SELECT * FROM model_audit ORDER BY id")]


# ---- tool schema and conventions
def test_balance_week_tool_is_read_only_no_args_no_approval():
    from personal_assistant.agent.policy import decide
    from personal_assistant.contracts.settings import AppSettings
    from personal_assistant.contracts.tools import DataClass, RiskTier

    spec = build_registry().get("balance.week").spec
    assert spec.tier == RiskTier.READ and spec.data_class == DataClass.BUSINESS and spec.model_callable
    assert spec.args_model.model_json_schema().get("properties", {}) == {}
    assert len(spec.description) <= 300
    d = decide(spec, kill_switch=True, sources=AppSettings().sources, tainted=True)
    assert d.tier == RiskTier.READ and not d.refused  # reads stay available with the kill switch on


async def test_tool_unavailable_is_a_reply_not_an_exception(tmp_path):
    rt, _ = rt_with(tmp_path, None, FakePlanner(status=404))
    res = await rt.assistant.registry.get("balance.week").run(
        build_registry().get("balance.week").spec.args_model(),
        __import__("types").SimpleNamespace(env=rt.env),
    )
    assert not res.ok and res.summary.startswith("Balance: unavailable: ")


# ---- consent: default deny keeps health and relationship out of the prompt
async def test_default_deny_keeps_private_counts_out_of_the_prompt_tool_path(tmp_path):
    model = FakeModel(call_chunks("balance__week", ["{}"]), text_chunks("ok"))
    rt, _ = rt_with(tmp_path, model, FakePlanner(week_json(early_warning=WARN)))
    await collect(rt, "how is my balance this week")
    second = json.dumps(model.requests[1])
    assert "tool:balance.week" in second
    for w in PRIVATE_WORDS:
        assert w not in second
    assert "stacking up" not in second  # the warning draws on health + relationship
    assert "Deep work blocks: 3 of 4" in second and "Rest blocks: 1 of 1" in second
    assert bb.WITHHELD_NOTE in second
    rows = audit_rows(rt)
    inc = json.loads(rows[-1]["included_json"])
    wh = json.loads(rows[-1]["withheld_json"])
    assert {(e["kind"], e["id"], e["category"]) for e in inc if e["kind"] == "balance"} >= {
        ("balance", "deep_work", "startup"), ("balance", "rest", "general")}  # fmt: skip
    assert {(e["id"], e["category"], e["reason"]) for e in wh if e["kind"] == "balance"} >= {
        ("quality_time", "relationship", "consent"), ("exercise", "health", "consent"),
        ("early_warning", "health", "consent")}  # fmt: skip
    blob = rows[-1]["included_json"] + rows[-1]["withheld_json"]
    assert " of " not in blob and "Relationship" not in blob  # ids and categories only, no counts or text


async def test_allowing_the_category_releases_it(tmp_path):
    model = FakeModel(call_chunks("balance__week", ["{}"]), text_chunks("ok"))
    rt, _ = rt_with(tmp_path, model)
    grant_bound(rt.conn, "relationship")
    await collect(rt, "how is my balance this week")
    second = json.dumps(model.requests[1])
    assert "Relationship time: 1 of 2" in second and "Exercise sessions" not in second  # health still denied


async def test_early_warning_needs_every_category_it_draws_on(tmp_path):
    model = FakeModel(call_chunks("balance__week", ["{}"]), text_chunks("ok"))
    rt, _ = rt_with(tmp_path, model, FakePlanner(week_json(early_warning=WARN)))
    store = c.ConsentStore(rt.conn)
    grant_bound(store.conn, "relationship")
    await collect(rt, "balance please", cid="a")
    assert "stacking up" not in json.dumps(model.requests[1])  # health still denied
    grant_bound(store.conn, "health")
    model.script += [call_chunks("balance__week", ["{}"], cid="c2"), text_chunks("ok")]
    await collect(rt, "balance again", cid="b")
    assert "stacking up" in json.dumps(model.requests[-1])


async def test_local_tool_result_is_complete_even_when_the_model_copy_is_not(tmp_path):
    rt, _ = rt_with(tmp_path, None)
    adapter = rt.env.balance
    res = bb.tool_result((await adapter.snapshot()).week)
    assert "Relationship time: 1 of 2" in res.summary and "Exercise sessions: 0 of 3" in res.summary
    gated = bb.gate_tool_result(res, c.ConsentStore(rt.conn))
    assert "Relationship" not in gated.summary and "Relationship" not in json.dumps(gated.data)


# ---- briefing: the model call and the local rendering
async def briefing_with(tmp_path, planner=None, *, allow=()):
    model = FakeModel(text_chunks("a\nb\nc\nd\ne"))
    rt, p = rt_with(tmp_path, model, planner)
    for cat in allow:
        if cat in c.BOUND:
            grant_bound(rt.conn, cat)
        else:
            c.ConsentStore(rt.conn).set(cat, True)
    b = await rt.briefing.generate(force=True, today=TODAY)
    return rt, model, b


async def test_briefing_model_prompt_default_deny_but_local_section_shows_everything(tmp_path):
    rt, model, b = await briefing_with(tmp_path, FakePlanner(week_json(early_warning=WARN)))
    prompt = json.dumps(model.requests)
    for w in PRIVATE_WORDS:
        assert w not in prompt
    assert "stacking up" not in prompt and "Deep work blocks: 3 of 4" in prompt
    local = "\n".join(b["balance"]["lines"])  # plain code, never sent anywhere
    assert "Relationship time: 1 of 2, 3 days left" in local and "Exercise sessions: 0 of 3" in local
    assert "stacking up" in local
    # audit: categories and ids only, one row for the briefing call
    row_ = audit_rows(rt)[-1]
    assert row_["turn_id"].startswith("briefing-")
    assert "Relationship" not in row_["included_json"] + row_["withheld_json"]
    assert "quality_time" in row_["withheld_json"]
    assert (
        rt.briefing.get(TODAY.isoformat())["balance"]["lines"] == b["balance"]["lines"]
    )  # stored for the UI


async def test_briefing_prompt_releases_allowed_categories(tmp_path):
    _, model, _ = await briefing_with(tmp_path, allow=("health", "relationship"))
    prompt = json.dumps(model.requests)
    assert "Relationship time: 1 of 2" in prompt and "Exercise sessions: 0 of 3" in prompt


async def test_briefing_model_never_sees_balance_when_momentum_is_not_shared(tmp_path):
    model = FakeModel(text_chunks("a\nb\nc\nd\ne"))
    rt, _ = rt_with(tmp_path, model)
    s = rt.settings.get_sync()
    s.sources["momentum"].share_with_llm = False
    await rt.settings.put(s)
    await rt.briefing.generate(force=True, today=TODAY)
    assert "Deep work" not in json.dumps(model.requests)


# ---- briefing content and length
def test_section_is_at_most_five_lines_with_the_warning_and_calm_wording():
    w = normalise(week_json(early_warning=WARN))
    sec = bb.local_section(w)
    assert sec.title == "Balance this week" and len(sec.lines) == 5
    assert sec.lines[-1] == w.warning and sum(1 for ln in sec.lines if "stacking" in ln) == 1
    assert sec.lines[0] == "Relationship time: 1 of 2, 3 days left"
    text = " ".join(sec.lines).lower()
    for bad in ("score", "grade", "streak", "behind", "failed", "should", "diagnos", "unhealthy"):
        assert bad not in text


def test_no_targets_no_section_and_reached_rows_read_plainly():
    assert bb.local_section(None) is None and bb.local_section(normalise(week_json(rows=[]))) is None
    w = normalise(
        week_json(rows=[row("rest", "rest", 1, 1, met=True), row("exercise", "body", 3, 1, planned=1)])
    )
    assert bb.local_section(w).lines == [
        "Exercise sessions: 1 of 3, 1 more planned, 3 days left",
        "Rest blocks: 1 of 1, reached",
    ]


async def test_briefing_has_no_section_when_planner_is_missing_or_has_no_targets(tmp_path):
    for n, planner in enumerate((FakePlanner(status=404), FakePlanner(week_json(rows=[])))):
        (tmp_path / f"d{n}").mkdir()
        rt, _ = rt_with(tmp_path / f"d{n}", None, planner)
        b = await rt.briefing.build(TODAY)
        assert b["balance"] is None and len(b["summary_lines"]) == 5


async def test_notification_body_never_carries_balance(tmp_path):
    rt, _, b = await briefing_with(tmp_path)

    class N:
        sent = []

        def notify(self, t, body, *, urgency="normal"):
            self.sent.append(body)
            return True

    rt.briefing.notifier = n = N()
    await rt.briefing.notify_once(TODAY.isoformat())
    assert n.sent and "Relationship" not in n.sent[0] and "Deep work" not in n.sent[0]


def test_ops_card_is_never_offered_to_the_model():
    from personal_assistant.adapters.ops import NEVER_TO_MODEL

    assert "balance" in NEVER_TO_MODEL and "balance" in c.ITEM_LEVEL_SOURCES
