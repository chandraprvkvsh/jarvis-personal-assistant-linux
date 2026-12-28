"""The health import plug-in passes the contract conformance kit (tests/plugins/conformance.py), installed as the user
would (folder name = id `health`)."""

from __future__ import annotations

from pathlib import Path

from tests.plugins.conformance import assert_conformant, clean_copy
from tests.plugins_health.helpers import HEALTH_DIR


def test_health_conforms(tmp_path: Path) -> None:
    rep = assert_conformant(clean_copy(HEALTH_DIR, tmp_path / "health"))
    names = {c.name for c in rep.checks}
    assert {"tool summary", "tool status", "source health_summary"} <= names
    prop = [c for c in rep.checks if c.name == "tool propose_logs"]
    assert prop and "not called" in prop[0].detail  # a CONFIRM tool is never run by the kit
    assert any(c.name == "manifest" and "protocol 1.1" in c.detail for c in rep.checks)
