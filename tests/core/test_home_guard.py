"""Item 4: tests never resolve, read or write the user's real assistant folders (root conftest guard)."""

from __future__ import annotations

import os
from pathlib import Path

from tests import _home_guard as g

from personal_assistant import paths


def _under(p: Path, root: Path) -> bool:
    try:
        p.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def test_data_config_state_and_key_paths_are_never_the_real_ones() -> None:
    real = g.real_home()
    for p in (
        paths.data_dir(),
        paths.config_dir(),
        paths.state_dir(),
        paths.cache_dir(),
        paths.db_path(),
        Path.home(),
    ):
        assert not _under(p, real), f"{p} resolves inside the real home {real}"
    from personal_assistant import llm_host

    key_dir = Path(paths.db_path()).parent
    assert not _under(key_dir / llm_host.HASH_KEY_NAME, real)


def test_home_and_xdg_point_into_one_temp_tree() -> None:
    home = Path(os.environ["HOME"])
    assert home.name == "home" and home.parent.name.startswith("pa-test-home-")
    for k in g.XDG:
        assert Path(os.environ[k]).parent == home.parent, k


def test_console_run_dir_and_key_file_follow_the_sandbox(monkeypatch, tmp_path: Path) -> None:
    from personal_assistant import llm_host
    from personal_assistant.console.supervisor import Supervisor

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "d"))
    sup = Supervisor(registry=object())  # type: ignore[arg-type]  # default root: computed from paths.data_dir() now
    assert sup.run_dir == tmp_path / "d" / "personal-assistant" / "console" / "run"
    assert paths.data_dir() == tmp_path / "d" / "personal-assistant"
    assert llm_host.HASH_KEY_NAME == "host_hash.key"


def test_snapshot_diff_sees_a_new_file_a_new_dir_and_a_touched_file(tmp_path: Path) -> None:
    root = tmp_path / "share" / "personal-assistant"
    root.mkdir(parents=True)
    (root / "assistant.db").write_bytes(b"x")
    (root / "keep.txt").write_text("a")
    before = g.snapshot([root])
    (root / "assistant.db").write_bytes(b"live service write")  # mtime of the live db is ignored
    assert g.diff(before, g.snapshot([root])) == []
    (root / "host_hash.key").write_bytes(b"k" * 32)
    (root / "console" / "run").mkdir(parents=True)
    os.utime(root / "keep.txt", ns=(1, 1))
    got = g.diff(before, g.snapshot([root]))
    assert any(x.startswith("new:") and x.endswith("host_hash.key") for x in got)
    assert any(x.startswith("new:") and x.endswith("run") for x in got)
    assert any(x.startswith("modified:") and x.endswith("keep.txt") for x in got)


def test_real_dirs_cover_data_config_and_state() -> None:
    names = [str(p) for p in g.real_dirs(Path("/h"))]
    assert names == [
        "/h/.local/share/personal-assistant",
        "/h/.config/personal-assistant",
        "/h/.local/state/personal-assistant",
    ]
