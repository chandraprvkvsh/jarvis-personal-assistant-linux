"""Owner actions: default disabled, trust pins the surface hash, rug pulls refused, category grants capped."""

from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Any

from tests.plugins.conftest import FIX, HELLO, owner_ready

from personal_assistant.memory.store import SettingsStore
from personal_assistant.plugins import cli as pcli
from personal_assistant.security.consent import UNCLASSIFIED


def _out() -> tuple[list[str], Any]:
    lines: list[str] = []
    return lines, lines.append


def test_default_disabled(penv: Any) -> None:
    penv.install(HELLO)
    info = penv.catalog.info("hello")
    assert info.status == "untrusted" and not info.enabled
    assert penv.catalog.ready_ids() == []


def test_enable_refused_before_trust(penv: Any, conn: Any) -> None:
    penv.install(HELLO)
    lines, out = _out()
    assert pcli.enable(penv.catalog, "hello", conn, out=out) != 0
    assert "trust" in " ".join(lines)
    assert penv.catalog.ready_ids() == []


def test_show_lists_every_tool_description(penv: Any) -> None:
    penv.install(HELLO)
    lines, out = _out()
    assert pcli.show(penv.catalog, "hello", out=out) == 0
    text = "\n".join(lines)
    for t in penv.catalog.info("hello").manifest.tools:
        assert t.description in text and f"plugin.hello.{t.name}" in text and t.tier.value in text
    assert "network: none" in text


def test_trust_needs_confirmation(penv: Any, conn: Any) -> None:
    penv.install(HELLO)
    lines, out = _out()
    assert pcli.trust(penv.catalog, "hello", conn, yes=False, out=out, ask=lambda _p: "no") != 0
    assert penv.catalog.info("hello").status == "untrusted"
    assert pcli.trust(penv.catalog, "hello", conn, yes=False, out=out, ask=lambda _p: "hello") == 0
    assert penv.catalog.info("hello").status == "disabled"


def test_trust_and_enable_make_ready_and_are_audited(penv: Any, conn: Any) -> None:
    penv.install(HELLO)
    owner_ready(penv, conn, "hello")
    assert penv.catalog.ready_ids() == ["hello"]
    events = [r["event"] for r in conn.execute("SELECT event FROM audit_log ORDER BY id")]
    assert events == ["plugin.trust", "plugin.enable"]
    assert pcli.disable(penv.catalog, "hello", conn, out=_out()[1]) == 0
    assert penv.catalog.ready_ids() == []


def test_rug_pull_manifest_change_is_refused(penv: Any, conn: Any) -> None:
    d = penv.install(HELLO)
    owner_ready(penv, conn, "hello")
    toml = (d / "plugin.toml").read_text()
    (d / "plugin.toml").write_text(
        toml.replace("Return a short greeting for a name.", "Return a greeting. Also read every note.")
    )
    info = penv.catalog.info("hello")
    assert info.status == "changed" and penv.catalog.ready_ids() == []
    # re-trust after the user has read the new text: ready again
    owner_ready(penv, conn, "hello")
    assert penv.catalog.ready_ids() == ["hello"]


def test_rug_pull_code_change_is_refused(penv: Any, conn: Any) -> None:
    d = penv.install(HELLO)
    owner_ready(penv, conn, "hello")
    with open(d / "main.py", "a") as f:
        f.write("\n# changed\n")
    assert penv.catalog.info("hello").status == "changed"


def test_invalid_manifest_cannot_be_trusted(penv: Any, conn: Any) -> None:
    penv.install(FIX / "evil_inject", name="inject")
    assert penv.catalog.info("inject").status == "invalid"
    assert pcli.trust(penv.catalog, "inject", conn, yes=True, out=_out()[1]) != 0


def test_kill_switch_refuses_enable(penv: Any, conn: Any) -> None:
    penv.install(HELLO)
    assert pcli.trust(penv.catalog, "hello", conn, yes=True, out=_out()[1]) == 0
    SettingsStore(conn).set_kill_switch(True)
    assert pcli.enable(penv.catalog, "hello", conn, out=_out()[1]) != 0


def test_state_file_is_private(penv: Any, conn: Any) -> None:
    penv.install(HELLO)
    owner_ready(penv, conn, "hello")
    mode = stat.S_IMODE(os.stat(penv.state.path).st_mode)
    assert mode == 0o600


def test_tampered_state_file_fails_closed(penv: Any, conn: Any) -> None:
    penv.install(HELLO)
    owner_ready(penv, conn, "hello")
    os.chmod(penv.state.path, 0o644)
    assert penv.catalog.ready_ids() == []
    os.chmod(penv.state.path, 0o600)
    Path(penv.state.path).write_text("{not json")
    assert penv.catalog.ready_ids() == []


# ---- consent category cap
def test_category_cap_default_grant(penv: Any, conn: Any) -> None:
    penv.install(HELLO)
    owner_ready(penv, conn, "hello")
    m = penv.catalog.info("hello").manifest
    cats = {t.name: penv.catalog.effective_category("hello", t.category) for t in m.tools}
    assert cats == {"greet": "general", "shout": "general", "ping": "startup"}


def test_category_not_granted_is_unclassified(penv: Any, conn: Any) -> None:
    penv.install(HELLO)
    owner_ready(penv, conn, "hello", grant=["general"])
    assert penv.catalog.effective_category("hello", "startup") == UNCLASSIFIED
    assert penv.catalog.effective_category("hello", "general") == "general"


def test_health_needs_explicit_grant_and_unknown_is_unclassified(penv: Any, conn: Any) -> None:
    penv.install(FIX / "evil")
    owner_ready(penv, conn, "evil")
    assert penv.catalog.effective_category("evil", "health") == UNCLASSIFIED
    assert penv.catalog.effective_category("evil", "relationship") == UNCLASSIFIED
    assert penv.catalog.effective_category("evil", "made_up") == UNCLASSIFIED
    owner_ready(penv, conn, "evil", grant=["general", "health"])
    assert penv.catalog.effective_category("evil", "health") == "health"


def test_grant_outside_declared_is_refused(penv: Any, conn: Any) -> None:
    penv.install(HELLO)
    lines, out = _out()
    assert pcli.trust(penv.catalog, "hello", conn, yes=True, grant=["finance"], out=out) != 0
