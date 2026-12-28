# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""A2: the menu entry, the icon and the opt-in login entry. Written only under the (sandbox) home, honouring XDG_*,
recorded in a manifest, and removed by `pa app uninstall` only when they are still exactly what was written."""

from __future__ import annotations

import os
import shutil
import subprocess
import xml.etree.ElementTree as ET

import pytest

from personal_assistant.appshell import desktop
from personal_assistant.cli import main


def _validate(path):
    """desktop-file-validate when installed, and always the spec-key validator in desktop.py."""
    assert desktop.validate_desktop(path.read_text()) == [], path.read_text()
    exe = shutil.which("desktop-file-validate")
    if exe:
        r = subprocess.run([exe, str(path)], capture_output=True, text=True, check=False)
        # hints are advice, not errors (Categories is Utility; only, so menus list Jarvis once)
        lines = [x for x in (r.stdout + r.stderr).splitlines() if x.strip() and ": hint: " not in x]
        assert r.returncode == 0 and not lines, r.stdout + r.stderr


def test_menu_entry_keys_and_validation(home):
    text = desktop.render_desktop(["/opt/fc/venv/bin/pa", "app"])
    assert text.startswith("[Desktop Entry]\n")
    keys = dict(line.split("=", 1) for line in text.split("\n[")[0].splitlines()[1:] if "=" in line)
    assert keys["Type"] == "Application" and keys["Name"] == "Jarvis"
    assert keys["Exec"] == "/opt/fc/venv/bin/pa app"
    assert keys["Icon"] == "jarvis"
    assert keys["Categories"] == "Utility;"  # one main category only (no duplicate menu listing)
    assert keys["StartupWMClass"] == desktop.WM_CLASS == "Jarvis"
    assert keys["Terminal"] == "false"
    p = home / "jarvis.desktop"
    p.write_text(text)
    _validate(p)


def test_validator_catches_bad_files():
    bad = "[Desktop Entry]\nName=Jarvis\nExec=pa app\nTerminal=maybe\nCategories=Utility\nFoo=bar\n"
    errs = desktop.validate_desktop(bad)
    joined = " ".join(errs)
    assert "Type" in joined and "Terminal" in joined and "Categories" in joined and "Foo" in joined
    assert desktop.validate_desktop("Name=x\n")  # no group header
    assert desktop.validate_desktop(
        "[Desktop Entry]\nType=Application\nName=a\nName=b\nExec=x\n"
    )  # duplicate key


def test_exec_refuses_unsafe_paths():
    with pytest.raises(desktop.DesktopError):
        desktop.render_desktop(["/home/a b/pa", "app"])
    with pytest.raises(desktop.DesktopError):
        desktop.render_desktop(["/x/pa;rm", "app"])
    with pytest.raises(desktop.DesktopError):
        desktop.render_desktop(["relative/pa", "app"])


def test_icon_is_simple_original_svg():
    svg = desktop.icon_svg()
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    tags = {el.tag.split("}")[-1] for el in root.iter()}
    assert "rect" in tags and "circle" in tags
    assert not ({"image", "script", "foreignObject"} & tags)  # no embedded art, no script
    assert "href" not in svg and "http" not in svg.replace("http://www.w3.org/2000/svg", "")


def test_install_writes_under_xdg_and_prints(home, capsys):
    assert main(["app", "install-desktop"]) == 0
    out = capsys.readouterr().out
    apps = home / ".local/share/applications/jarvis.desktop"
    icon = home / ".local/share/icons/hicolor/scalable/apps/jarvis.svg"
    assert apps.is_file() and icon.is_file()
    _validate(apps)
    assert str(apps) in out and str(icon) in out
    assert "gtk-update-icon-cache" in out and "update-desktop-database" in out  # printed, never run
    assert not (home / ".config/autostart").exists()  # login start is opt-in, never by install
    manifest = desktop.manifest_path()
    assert str(manifest).startswith(str(home)) and manifest.is_file()


def test_install_honours_custom_xdg_inside_home(home, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(home / "xdgdata"))
    assert main(["app", "install-desktop"]) == 0
    assert (home / "xdgdata/applications/jarvis.desktop").is_file()


def test_never_writes_outside_home(home, tmp_path, monkeypatch, capsys):
    outside = tmp_path / "outside"
    monkeypatch.setenv("XDG_DATA_HOME", str(outside))
    assert main(["app", "install-desktop"]) != 0
    assert not outside.exists()
    assert "outside your home" in capsys.readouterr().err
    monkeypatch.setenv("XDG_DATA_HOME", str(home / ".local/share"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(outside))
    assert main(["app", "autostart", "on"]) != 0
    assert not outside.exists()


def test_symlink_and_foreign_file_are_left_alone(home, tmp_path, capsys):
    apps = home / ".local/share/applications"
    apps.mkdir(parents=True)
    target = tmp_path / "elsewhere.desktop"
    target.write_text("keep")
    (apps / "jarvis.desktop").symlink_to(target)
    assert main(["app", "install-desktop"]) != 0
    assert target.read_text() == "keep"
    (apps / "jarvis.desktop").unlink()
    (apps / "jarvis.desktop").write_text("[Desktop Entry]\nName=mine\n")
    assert main(["app", "install-desktop"]) != 0
    assert (apps / "jarvis.desktop").read_text() == "[Desktop Entry]\nName=mine\n"
    assert "not written by pa app" in capsys.readouterr().err


def test_autostart_on_off_prints_exactly_what_it_writes(home, capsys):
    assert main(["app", "autostart", "on"]) == 0
    out = capsys.readouterr().out
    f = home / ".config/autostart/jarvis-autostart.desktop"
    assert f.is_file()
    body = f.read_text()
    assert body in out and str(f) in out
    _validate(f)
    assert "--background" in body.split("Exec=", 1)[1].splitlines()[0]
    assert main(["app", "autostart", "on"]) == 0  # idempotent
    assert main(["app", "autostart", "off"]) == 0
    assert not f.exists()
    assert "removed" in capsys.readouterr().out
    assert main(["app", "autostart", "off"]) == 0  # nothing to remove is fine


def test_autostart_off_keeps_an_edited_file(home, capsys):
    main(["app", "autostart", "on"])
    f = home / ".config/autostart/jarvis-autostart.desktop"
    f.write_text(f.read_text() + "X-Mine=1\n")
    capsys.readouterr()
    assert main(["app", "autostart", "off"]) != 0
    assert f.exists() and "changed since" in capsys.readouterr().err


def test_uninstall_removes_only_what_it_wrote(home, capsys):
    other = home / ".local/share/applications/other.desktop"
    other.parent.mkdir(parents=True)
    other.write_text("[Desktop Entry]\n")
    main(["app", "install-desktop"])
    main(["app", "autostart", "on"])
    profile = desktop.profile_dir()
    profile.mkdir(parents=True)
    (profile / "Cookies").write_text("x")
    assert main(["app", "uninstall"]) == 0
    out = capsys.readouterr().out
    assert not (home / ".local/share/applications/jarvis.desktop").exists()
    assert not (home / ".local/share/icons/hicolor/scalable/apps/jarvis.svg").exists()
    assert not (home / ".config/autostart/jarvis-autostart.desktop").exists()
    assert other.is_file()
    assert profile.is_dir() and str(profile) in out  # the window's browser profile stays unless asked
    assert not desktop.manifest_path().exists()
    assert main(["app", "uninstall", "--purge-profile"]) == 0
    assert not profile.exists()


def test_uninstall_keeps_modified_file(home, capsys):
    main(["app", "install-desktop"])
    f = home / ".local/share/applications/jarvis.desktop"
    f.write_text(f.read_text().replace("Name=Jarvis", "Name=My Jarvis"))
    assert main(["app", "uninstall"]) == 0
    assert f.exists() and "changed since" in capsys.readouterr().out


def test_files_mode(home):
    main(["app", "install-desktop"])
    f = home / ".local/share/applications/jarvis.desktop"
    assert oct(os.stat(f).st_mode & 0o777) == "0o644"
    assert oct(os.stat(desktop.manifest_path()).st_mode & 0o777) == "0o600"
