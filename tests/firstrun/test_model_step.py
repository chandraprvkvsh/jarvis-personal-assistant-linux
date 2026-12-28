# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, no-check-untyped-defs
from __future__ import annotations

import json
import logging
import stat

import httpx

from personal_assistant import paths
from personal_assistant.firstrun import deps as fdeps
from personal_assistant.firstrun.wizard import run_wizard

from .helpers import CANARY, HTTPS_URL, make_ui


def llm_env():
    return paths.sibling_config_dir() / "llm.env"


MODEL_OK = {
    "Model endpoint URL": HTTPS_URL,
    "Environment variable": "MY_KEY",
    "Model name": "model-test",
    "tiny test message": "y",
    "Write these settings": "y",
}


def test_model_saved_with_key_from_env_var(deps, probe):
    deps.env["MY_KEY"] = CANARY
    ui, p, out = make_ui(MODEL_OK)
    rep = run_wizard(ui, deps, only="model")
    assert rep.results["model"].status == "done"
    f = llm_env()
    assert stat.S_IMODE(f.stat().st_mode) == 0o600
    text = f.read_text()
    assert (
        f"LLM_BASE_URL={HTTPS_URL}" in text
        and f"LLM_API_KEY={CANARY}" in text
        and "LLM_MODEL=model-test" in text
    )
    assert probe.pings == [(HTTPS_URL, CANARY, "model-test")]
    assert CANARY not in out.getvalue()
    assert "ask" in p.kinds()


def test_typed_key_is_read_hidden_and_never_shown(deps, caplog):
    caplog.set_level(logging.DEBUG)
    answers = dict(MODEL_OK) | {"Environment variable": "", "API key (hidden": CANARY}
    ui, p, out = make_ui(answers)
    run_wizard(ui, deps, only="model")
    assert ("secret", "API key (hidden, Enter for none): ") in p.asked
    assert CANARY not in out.getvalue() and CANARY not in caplog.text
    assert CANARY in llm_env().read_text()


def test_unset_env_var_falls_back_to_hidden_prompt(deps):
    deps.env.pop("MY_KEY")
    answers = dict(MODEL_OK) | {"API key (hidden": CANARY}
    ui, p, out = make_ui(answers)
    run_wizard(ui, deps, only="model")
    assert "not set in this shell" in out.getvalue()
    assert CANARY in llm_env().read_text()


def test_bad_env_var_name_is_refused_and_asked_again(deps):
    deps.env["MY_KEY"] = CANARY
    answers = dict(MODEL_OK) | {"Environment variable": ["bad name; rm -rf", "MY_KEY"]}
    ui, p, out = make_ui(answers)
    run_wizard(ui, deps, only="model")
    assert "not a valid variable name" in out.getvalue()
    assert CANARY in llm_env().read_text()


def test_lan_http_shows_clear_text_warning_and_needs_a_yes(deps, probe):
    answers = dict(MODEL_OK) | {
        "Model endpoint URL": "http://192.168.1.50:8000/v1",
        "plain http on your LAN": "",
    }
    ui, p, out = make_ui(answers)
    rep = run_wizard(ui, deps, only="model")
    assert "clear text" in out.getvalue()
    assert rep.results["model"].status == "skipped"
    assert not llm_env().exists() and probe.pings == []


def test_lan_http_accepted(deps):
    answers = dict(MODEL_OK) | {
        "Model endpoint URL": "http://192.168.1.50:8000/v1",
        "plain http on your LAN": "y",
        "Environment variable": "none",
    }
    ui, p, out = make_ui(answers)
    rep = run_wizard(ui, deps, only="model")
    assert rep.results["model"].status == "done"
    assert "LLM_BASE_URL=http://192.168.1.50:8000/v1" in llm_env().read_text()


def test_lan_clear_text_prompt_is_not_answered_by_yes_flag(deps):
    answers = dict(MODEL_OK) | {
        "Model endpoint URL": "http://192.168.1.50:8000/v1",
        "plain http on your LAN": "",
    }
    ui, p, out = make_ui(answers, yes=True)
    rep = run_wizard(ui, deps, only="model")
    assert (
        rep.results["model"].status == "skipped"
    )  # the empty answer is "no": --yes does not say it for the user


def test_url_policy_refusals(deps):
    bad = [
        "http://example.com/v1",
        "http://127.1/v1",
        "http://user:pw@10.0.0.2/v1",
        "ftp://10.0.0.2/",
        "http://169.254.169.254/v1",
    ]
    ui, p, out = make_ui({"Model endpoint URL": bad})
    rep = run_wizard(ui, deps, only="model")
    assert rep.results["model"].status == "skipped"
    assert not llm_env().exists()
    for u in bad:
        assert u not in out.getvalue()  # a refusal never echoes the URL (it could carry a secret)
    assert "refused" in out.getvalue() or "not valid" in out.getvalue()


def test_probe_failure_does_not_save_unless_owner_says_so(deps, probe):
    probe.ok, probe.detail = False, "cannot reach the model server"
    ui, p, out = make_ui(dict(MODEL_OK) | {"Save these settings anyway": "n"})
    rep = run_wizard(ui, deps, only="model")
    assert rep.results["model"].status == "skipped"
    assert not llm_env().exists()
    ui, p, out = make_ui(dict(MODEL_OK) | {"Save these settings anyway": "y"})
    rep = run_wizard(ui, deps, only="model")
    assert rep.results["model"].status == "done" and llm_env().exists()


def test_blank_model_name_uses_first_model_the_server_lists(deps, probe):
    ui, p, out = make_ui(dict(MODEL_OK) | {"Model name": ""})
    run_wizard(ui, deps, only="model")
    assert "LLM_MODEL=model-test" in llm_env().read_text()


def test_already_configured_is_not_asked_again(deps):
    ui, p, out = make_ui(MODEL_OK)
    run_wizard(ui, deps, only="model")
    before = llm_env().read_bytes()
    ui2, p2, out2 = make_ui({"Replace the current model": "n"})
    rep = run_wizard(ui2, deps, only="model")
    assert rep.results["model"].status == "already"
    assert llm_env().read_bytes() == before
    assert "tiny test message" not in " ".join(x for _, x in p2.asked)


def test_loose_permissions_on_existing_file_are_reported_not_printed(deps):
    llm_env().parent.mkdir(parents=True, exist_ok=True)
    llm_env().write_text(f"LLM_BASE_URL={HTTPS_URL}\nLLM_API_KEY={CANARY}\nLLM_MODEL=m\n")
    llm_env().chmod(0o644)
    ui, p, out = make_ui({"Replace the current model": "n"})
    rep = run_wizard(ui, deps, only="model")
    assert rep.results["model"].status == "failed"
    assert "0600" in out.getvalue() and CANARY not in out.getvalue()


def test_http_probe_uses_a_big_max_tokens_and_bearer_key():
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["auth"] = req.headers.get("authorization")
        seen["body"] = json.loads(req.content)
        seen["url"] = str(req.url)
        return httpx.Response(
            200, json={"choices": [{"message": {"content": ""}, "finish_reason": "length"}]}
        )

    pr = fdeps.HttpProbe(transport=httpx.MockTransport(handler))
    res = pr.ping(HTTPS_URL, CANARY, "model-test")
    assert res.ok and CANARY not in res.detail
    assert seen["auth"] == f"Bearer {CANARY}"
    assert seen["body"]["max_tokens"] >= 256  # the model spends reasoning tokens before the first visible one
    assert seen["url"].endswith("/v1/chat/completions")


def test_http_probe_failure_text_has_no_key_and_no_url():
    def handler(req):
        raise httpx.ConnectError(f"boom {CANARY}")

    res = fdeps.HttpProbe(transport=httpx.MockTransport(handler)).ping(HTTPS_URL, CANARY, "m")
    assert not res.ok and CANARY not in res.detail and "models.lan" not in res.detail
    r2 = fdeps.HttpProbe(transport=httpx.MockTransport(lambda r: httpx.Response(401))).ping(
        HTTPS_URL, CANARY, "m"
    )
    assert not r2.ok and "401" in r2.detail
