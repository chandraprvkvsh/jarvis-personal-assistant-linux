# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""The autouse guard in tests/conftest.py: no test can read the user's real plug-in folder, calendar or notes vault."""

from __future__ import annotations

import os
from pathlib import Path

from personal_assistant.plugins.catalog import default_catalog
from personal_assistant.sources.calendar_ics import CalendarSource
from personal_assistant.sources.notes_vault import NotesVault

HOME = Path.home().resolve()


def _inside(p: str | Path, root: Path) -> bool:
    return Path(p).resolve().is_relative_to(root)


def test_plugin_calendar_and_vault_paths_are_per_test_temp_dirs(tmp_path_factory):
    base = Path(tmp_path_factory.getbasetemp()).resolve()
    for var in ("PA_PLUGINS_DIR", "PA_CALENDAR_ICS", "PA_NOTES_VAULT"):
        val = os.environ.get(var)
        assert val, var
        for part in val.split(os.pathsep):
            assert _inside(part, base), (var, part)
    assert os.environ.get("PA_CALENDAR_STARTUP", "") == ""
    assert _inside(default_catalog().root, base)
    cal, vault = CalendarSource.from_env(), NotesVault.from_env()
    assert cal is not None and all(_inside(p, base) for p in cal.paths)
    assert vault is not None and _inside(vault.root, base)


def test_the_plugin_host_is_fresh_for_each_test():
    from personal_assistant.tools import plugins as tp

    assert tp._HOST is None
    host = tp.shared_host()
    assert _inside(host.catalog.root, Path(os.environ["PA_PLUGINS_DIR"]).resolve().parent)


def test_the_guard_dirs_are_empty_so_nothing_is_read():
    assert not any(Path(os.environ["PA_PLUGINS_DIR"]).iterdir())
    assert CalendarSource.from_env().events() == []
    assert NotesVault.from_env().search("anything") == []
