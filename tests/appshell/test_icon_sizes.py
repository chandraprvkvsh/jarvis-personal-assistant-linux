# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""app QA: the menu icon as PNG sizes too.

`pa app install-desktop` wrote only hicolor/scalable/apps/jarvis.svg. A panel, tray or launcher without an SVG loader
then shows no icon, and a detailed drawing turns to a blur at 16 px. It now also writes jarvis.png at the usual
hicolor sizes (16 to 512); 16, 24 and 32 come from a small-size cut of the same original mark (a thicker
ring). Everything stays inside the (sandbox) home and is removed by `pa app uninstall`."""

from __future__ import annotations

import struct

import pytest

from personal_assistant.appshell import desktop
from personal_assistant.cli import main
from personal_assistant.web.render import HERE

ICONS = HERE / "static" / "icons"


def run(argv):
    return main(["app", *argv])


def png_size(data: bytes) -> tuple[int, int]:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", data[16:24])
    return w, h


def test_sizes_cover_the_usual_hicolor_set():
    assert desktop.ICON_PNG_SIZES == (16, 24, 32, 48, 64, 128, 256, 512)


@pytest.mark.parametrize("size", desktop.ICON_PNG_SIZES)
def test_install_writes_each_png_size_under_hicolor(home, size, capsys):
    assert run(["install-desktop"]) == 0
    p = home / f".local/share/icons/hicolor/{size}x{size}/apps/jarvis.png"
    assert p.is_file() and png_size(p.read_bytes()) == (size, size)
    assert p.read_bytes() == (ICONS / f"jarvis-mark-{size}.png").read_bytes()  # one icon everywhere
    assert p.stat().st_mode & 0o777 == 0o644
    assert str(p) in capsys.readouterr().out
    assert (home / ".local/share/icons/hicolor/scalable/apps/jarvis.svg").is_file()  # the SVG stays


def test_install_twice_is_the_same_and_uninstall_removes_every_size(home, capsys):
    assert run(["install-desktop"]) == 0 and run(["install-desktop"]) == 0
    assert len(list((home / ".local/share/icons").rglob("jarvis.*"))) == len(desktop.ICON_PNG_SIZES) + 1
    assert run(["uninstall"]) == 0
    assert list((home / ".local/share/icons").rglob("jarvis.*")) == []
    assert desktop.load_manifest() == {}


def test_a_foreign_png_is_left_alone_and_nothing_is_written(home, capsys):
    p = home / ".local/share/icons/hicolor/48x48/apps/jarvis.png"
    p.parent.mkdir(parents=True)
    p.write_bytes(b"mine")
    assert run(["install-desktop"]) == 1
    assert p.read_bytes() == b"mine" and "was not written by pa app" in capsys.readouterr().err
    assert not (home / ".local/share/applications/jarvis.desktop").exists()  # checked before the first write
    assert desktop.load_manifest() == {}


def test_small_sizes_use_the_small_cut():
    small = (ICONS / "jarvis-mark-small.svg").read_text()
    assert small.lstrip().startswith("<svg") and "<script" not in small and "href=" not in small
    assert "<filter" not in small and "<image" not in small  # self-contained original drawing
    script = (ICONS / "render-icons.sh").read_text()
    assert "jarvis-mark-small.svg" in script and "16 24 32 48 64 128 256 512" in script
