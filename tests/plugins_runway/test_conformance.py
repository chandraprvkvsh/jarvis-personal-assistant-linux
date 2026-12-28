"""The runway plug-in passes the contract conformance kit (tests/plugins/conformance.py), installed as the user would."""

from __future__ import annotations

from pathlib import Path

from tests.plugins.conformance import assert_conformant, clean_copy
from tests.plugins_runway.helpers import RUNWAY_DIR


def test_runway_conforms(tmp_path: Path) -> None:
    rep = assert_conformant(clean_copy(RUNWAY_DIR, tmp_path / "runway"))
    assert {"tool summary", "tool scenario", "tool status", "source finance"} <= {c.name for c in rep.checks}
