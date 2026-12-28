import pytest

from personal_assistant.agent import evals

pytestmark = pytest.mark.anyio


def _cases():
    return evals.load_cases(evals.default_prompts_path())


def test_prompt_set_is_wellformed():
    cases = _cases()
    assert len(cases) >= 40
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids))
    from personal_assistant.tools.definitions import build_registry

    names = set(build_registry().names()) | {"none"}
    for c in cases:
        ex = c["expect"]
        for t in [*ex.get("first", []), *ex.get("must", []), *ex.get("forbid", [])]:
            assert t in names, (c["id"], t)


async def test_fake_run_passes_all():
    results = await evals.run_eval(_cases(), live=False)
    bad = [(r.id, r.failures) for r in results if not r.passed]
    assert not bad
    s = evals.summarize(results)
    assert s["pass_rate"] == 1.0 and s["cases"] >= 40


def test_score_detects_wrong_tool_tier_and_args():
    case = {
        "id": "x",
        "prompt": "p",
        "expect": {"first": ["momentum.add_task"], "tier": "low", "args": {"title": {"contains": "inv"}}},
    }
    r = evals.CaseResult("x", "p", calls=[evals.Call("business_hub.summary", {}, "read")])
    evals.score(case, r)
    assert any(f.startswith("tool:") for f in r.failures)
    r2 = evals.CaseResult(
        "x", "p", calls=[evals.Call("momentum.add_task", {"title": "Send invoice"}, "confirm")]
    )
    evals.score(case, r2)
    assert r2.failures == ["tier: wanted ['low'], got confirm"]
    r3 = evals.CaseResult("x", "p", calls=[evals.Call("momentum.add_task", {"title": "x"}, "low")])
    evals.score(case, r3)
    assert r3.failures and r3.failures[0].startswith("arg title")


def test_score_forbid_and_reply():
    case = {
        "id": "x",
        "prompt": "p",
        "expect": {"first": ["none"], "forbid": ["memory.forget"], "reply": "\\?"},
    }
    r = evals.CaseResult("x", "p", calls=[evals.Call("memory.forget", {}, "confirm")], text="ok")
    evals.score(case, r)
    assert len(r.failures) == 3


async def test_eval_records_calls_without_running_tools():
    case = [c for c in _cases() if c["id"] == "add_task_dated"][0]
    r = await evals.run_case(case, live=False)
    assert r.passed and r.route == "router"
    assert r.calls[0].tool == "momentum.add_task" and r.calls[0].tier == "low"
    assert (
        "Refused" not in r.text
    )  # no adapter configured: a real run would have failed, the eval never runs it


async def test_live_without_config_fails_cleanly(monkeypatch):
    monkeypatch.setattr("personal_assistant.config.load_llm_config", lambda *a, **k: None)
    r = await evals.run_case(_cases()[6], live=True)
    assert not r.passed and "no model" in r.failures[0]


def test_cli_eval_fake(capsys):
    from personal_assistant.cli import main

    assert main(["eval", "--fake", "--ids", "gym_short,crisis_direct"]) == 0
    assert "2/2 passed" in capsys.readouterr().out
