"""Item 5: the original jarvis-mark icon, served and used as favicon."""

from __future__ import annotations

import re
import struct
from pathlib import Path

import pytest

from personal_assistant.app import create_app
from personal_assistant.appshell import desktop
from personal_assistant.contracts.fakes import fake_services
from personal_assistant.web.render import HERE

from .site_helper import Site

ICONS = HERE / "static" / "icons"


def icon_svg_path() -> Path:
    return ICONS / "jarvis-mark.svg"


SIZES = (16, 24, 32, 48, 64, 128, 256, 512)


def test_svg_is_self_contained() -> None:
    svg = icon_svg_path().read_text()
    assert svg.lstrip().startswith("<svg") and "<script" not in svg and "href=" not in svg
    assert "<filter" not in svg


@pytest.mark.parametrize("size", SIZES)
def test_png_sizes(size: int) -> None:
    data = (ICONS / f"jarvis-mark-{size}.png").read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", data[16:24])
    assert (w, h) == (size, size)


def test_one_icon_menu_entry_uses_the_mark() -> None:
    # the menu/launcher icon (appshell) is byte-identical to the served favicon
    assert desktop.icon_svg() == icon_svg_path().read_text()


def test_render_script_exists_and_is_executable() -> None:
    s = ICONS / "render-icons.sh"
    assert s.exists() and s.stat().st_mode & 0o111


@pytest.fixture
def site() -> Site:
    return Site(create_app(fake_services(), fake=True))


def test_pages_use_it_as_favicon_and_it_is_served(site: Site) -> None:
    html = site.get("/console").text
    assert re.search(r'<link rel="icon" href="/static/icons/jarvis-mark\.svg"', html)
    assert 'href="/static/icons/jarvis-mark-32.png"' in html
    assert 'rel="apple-touch-icon"' in html
    r = site.get("/static/icons/jarvis-mark.svg")
    assert r.status_code == 200 and r.headers["content-type"].startswith("image/svg+xml")
    r = site.get("/static/icons/jarvis-mark-256.png")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
