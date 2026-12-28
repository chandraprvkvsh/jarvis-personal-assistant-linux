import json

import pytest

from personal_assistant.cli import main
from personal_assistant.security import consent as c
from personal_assistant.security import model_audit
from personal_assistant.security import vault as v
from personal_assistant.tools.base import ToolEnv

from .helpers import FakeModel, call_chunks, collect, grant_bound, make_runtime, text_chunks
from .vault_double import DoubleBackend

pytestmark = pytest.mark.anyio

HEALTH = "QUILLFERN synthetic health fixture"
LOVE = "MARBLEOAK synthetic relationship fixture"
STARTUP = "TEAKWOOD synthetic startup fixture"
GENERAL = "PEBBLEMINT synthetic general fixture"
ALL = {"health": HEALTH, "relationship": LOVE, "startup": STARTUP, "general": GENERAL}


async def seed(rt):
    ids = {}
    for cat, text in ALL.items():
        m = await rt.assistant.memory.create(text)
        await rt.assistant.memory.update(m.id, pinned=True, share_with_llm=True)
        rt.assistant.memory.set_category(m.id, cat)
        ids[cat] = m.id
    return ids


def prompt_dump(model: FakeModel) -> str:
    return json.dumps(model.requests)


# ---- consent store


def test_defaults_deny_health_and_relationship(tmp_path):
    rt = make_runtime(tmp_path, None)
    store = c.ConsentStore(rt.conn)
    assert store.get_all() == {
        "health": False,
        "relationship": False,
        "startup": True,
        "finance": True,
        "general": True,
    }
    assert not store.allowed("health") and not store.allowed("relationship")
    assert not store.allowed("no-such-category")  # unknown: deny


def test_set_persists_audits_and_rejects_unknown(tmp_path):
    rt = make_runtime(tmp_path, FakeModel())  # health is bound to the model host, so there must be one
    store = c.ConsentStore(rt.conn)
    with pytest.raises(ValueError, match="pa advice setup"):  # review M2: only Advice setup allows health
        store.set("health", True)
    store.set("startup", True)
    store.set("general", False)
    assert store.allowed("startup") and not store.allowed("general") and not store.allowed("health")
    rows = rt.conn.execute(
        "SELECT actor,event,outcome,detail_json FROM audit_log WHERE event='consent.set'"
    ).fetchall()
    assert [(r["actor"], r["outcome"], json.loads(r["detail_json"])) for r in rows] == [
        ("user", "allow", {"category": "startup"}),
        ("user", "deny", {"category": "general"}),
    ]
    with pytest.raises(ValueError):
        store.set("medical", True)


def test_unreadable_stored_consent_falls_back_to_defaults(tmp_path):
    rt = make_runtime(tmp_path, None)
    rt.conn.execute("INSERT INTO settings(key,value_json,updated_utc) VALUES('consent','{not json',1)")
    assert not c.ConsentStore(rt.conn).allowed("health")
    rt.conn.execute(
        'UPDATE settings SET value_json=\'{"health":"yes","startup":false}\' WHERE key=\'consent\''
    )
    s = c.ConsentStore(rt.conn)
    assert not s.allowed("health") and not s.allowed("startup")  # non-boolean ignored; boolean honoured


def test_no_model_tool_can_touch_consent_or_the_vault(tmp_path):
    rt = make_runtime(tmp_path, None)
    names = [t.spec.name for t in rt.assistant.registry.model_tools("linux")]
    assert names and not [n for n in names if "consent" in n or "vault" in n or "audit" in n]


# ---- what reaches the prompt


async def test_denied_items_never_appear_in_the_prompt_and_get_placeholders(tmp_path):
    model = FakeModel(text_chunks("ok"))
    rt = make_runtime(tmp_path, model)
    ids = await seed(rt)
    await collect(rt, "what do you know about me and my work")
    dump = prompt_dump(model)
    assert HEALTH not in dump and LOVE not in dump  # denied by default
    assert STARTUP in dump and GENERAL in dump
    assert dump.count(c.PLACEHOLDER) == 2  # a trace in the prompt, not a silent drop
    assert f"memory:{ids['health']}" in dump and f"memory:{ids['relationship']}" in dump


async def test_allowing_a_category_releases_it_and_denying_general_withholds_it(tmp_path):
    model = FakeModel(text_chunks("ok"), text_chunks("ok"))
    rt = make_runtime(tmp_path, model)
    await seed(rt)
    store = c.ConsentStore(rt.conn)
    grant_bound(rt.conn, "health")
    store.set("general", False)
    await collect(rt, "hello", cid="c1")
    dump = prompt_dump(model)
    # health allowed: released as a count line only (planner/advice parity, memory/model_view.py), never its text
    assert HEALTH not in dump and "1 saved health note on file" in dump
    assert GENERAL not in dump and LOVE not in dump


async def test_denied_text_stays_out_of_the_prompt_with_the_vault_on(tmp_path):
    model = FakeModel(text_chunks("ok"))
    rt = make_runtime(tmp_path, model)
    rt.assistant.memory.vault = v.Vault(b"\x07" * 32, DoubleBackend())
    await seed(rt)
    assert (await rt.assistant.memory.list_items())[0].text  # readable with the key
    await collect(rt, "hello")
    dump = prompt_dump(model)
    assert HEALTH not in dump and LOVE not in dump and STARTUP in dump


async def test_memory_search_tool_result_is_gated_too(tmp_path):
    model = FakeModel(call_chunks("memory.search", ['{"query": "synthetic fixture"}']), text_chunks("done"))
    rt = make_runtime(tmp_path, model, env=ToolEnv())
    m = await rt.assistant.memory.create(HEALTH)
    rt.assistant.memory.set_category(m.id, "health")
    await collect(rt, "find my fixture note")
    dump = prompt_dump(model)
    assert "QUILLFERN" not in dump
    with_result = [r for r in model.requests if "tool:memory.search" in json.dumps(r)]
    assert with_result and c.PLACEHOLDER in json.dumps(
        with_result[0]
    )  # the tool result carries the placeholder


async def test_sibling_result_of_a_denied_category_is_withheld(tmp_path):
    class Fh:
        async def summary(self):
            return {"note": "TEAKWOOD synthetic pipeline"}

    for allow in (False, True):
        model = FakeModel(call_chunks("business_hub.summary", ["{}"]), text_chunks("done"))
        rt = make_runtime(tmp_path / str(allow), model, env=ToolEnv(business_hub=Fh()))
        if not allow:
            c.ConsentStore(rt.conn).set("startup", False)  # the source policy shares it: only consent decides
        await collect(rt, "give me my investor numbers please")
        assert len(model.requests) >= 2, "the model must have been called after the tool"
        assert ("TEAKWOOD" in prompt_dump(model)) is allow
        last = model_audit.read_since(rt.conn, 0)[-1]
        mine = [e for e in last["included"] + last["withheld"] if e["id"] == "business_hub.summary"]
        assert len(mine) == 1 and mine[0]["category"] == "startup"
        assert bool(last["withheld"]) is (not allow)


# ---- model-visibility audit


async def test_audit_has_ids_and_categories_never_contents(tmp_path):
    model = FakeModel(text_chunks("ok"))
    rt = make_runtime(tmp_path, model)
    ids = await seed(rt)
    await collect(rt, "hello there")
    rows = model_audit.read_since(rt.conn, 0)
    assert len(rows) == 1
    inc = {(e["kind"], e["id"], e["category"]) for e in rows[0]["included"]}
    wh = {(e["kind"], e["id"], e["category"], e["reason"]) for e in rows[0]["withheld"]}
    assert inc == {("memory", str(ids["startup"]), "startup"), ("memory", str(ids["general"]), "general")}
    assert wh == {
        ("memory", str(ids["health"]), "health", "consent"),
        ("memory", str(ids["relationship"]), "relationship", "consent"),
    }
    raw = json.dumps([dict(r) for r in rt.conn.execute("SELECT * FROM model_audit")])
    for text in ALL.values():
        assert text not in raw
    assert "hello there" not in raw  # no prompt text either
    assert "TEAKWOOD" not in raw and "QUILLFERN" not in raw


async def test_audit_row_per_model_call_and_is_append_only(tmp_path):
    model = FakeModel(call_chunks("memory.search", ['{"query": "fixture"}']), text_chunks("done"))
    rt = make_runtime(tmp_path, model)
    await seed(rt)
    await collect(rt, "look up my fixture notes")
    rows = model_audit.read_since(rt.conn, 0)
    assert [r["step"] for r in rows] == [1, 2]
    assert len(rows[1]["included"]) + len(rows[1]["withheld"]) >= len(rows[0]["included"]) + len(
        rows[0]["withheld"]
    )
    with pytest.raises(Exception, match="append-only"):
        rt.conn.execute("DELETE FROM model_audit")
    with pytest.raises(Exception, match="append-only"):
        rt.conn.execute("UPDATE model_audit SET step=9")


def test_parse_since_and_format():
    assert model_audit.parse_since("2h", now=10_000) == 10_000 - 7200
    assert model_audit.parse_since("2026-01-02") == 1767312000
    with pytest.raises(ValueError):
        model_audit.parse_since("yesterday-ish")
    assert "no model calls" in model_audit.format_rows([])


# ---- CLI


@pytest.fixture
def cli_env(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv(v.ENV_KEY_FILE, raising=False)


def test_cli_consent_show_set_tag(cli_env, capsys, monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:1/v1")  # health is bound to the model host
    monkeypatch.setenv("LLM_API_KEY", "k")
    monkeypatch.setenv("LLM_MODEL", "m")
    assert main(["consent", "show"]) == 0
    out = capsys.readouterr().out
    assert "health        deny" in out and "relationship  deny" in out and "startup       allow" in out
    assert main(["consent", "set", "finance", "allow"]) == 1  # not a tty: needs --yes
    assert "--yes" in capsys.readouterr().err
    assert (
        main(["consent", "set", "health", "allow", "--yes"]) == 1
    )  # review M2: only `pa advice setup` allows health
    assert "pa advice setup" in capsys.readouterr().err
    assert main(["consent", "set", "startup", "deny"]) == 0  # tightening needs no confirmation
    capsys.readouterr()
    main(["consent", "show"])
    out = capsys.readouterr().out
    assert "health        deny" in out and "startup       deny" in out
    assert main(["consent", "tag", "999", "health"]) == 1


async def test_cli_tag_and_audit_model(cli_env, capsys):
    from personal_assistant import paths
    from personal_assistant.data.db import connect
    from personal_assistant.memory.store import MemoryStore

    conn = connect(paths.db_path())
    m = await MemoryStore(conn).create(HEALTH)
    assert main(["consent", "tag", str(m.id), "health"]) == 0
    assert MemoryStore(conn).categories([m.id]) == {m.id: "health"}
    vis = model_audit.ModelVisibility(turn_id="abcdef123456")
    vis.add("memory", str(m.id), "health", included=False, reason="consent")
    model_audit.write(conn, vis)
    capsys.readouterr()
    assert main(["audit", "model", "--since", "1h"]) == 0
    out = capsys.readouterr().out
    assert f"memory:{m.id}(consent)" in out and "health" in out and "QUILLFERN" not in out
    assert main(["audit", "model", "--since", "garbage"]) == 1
