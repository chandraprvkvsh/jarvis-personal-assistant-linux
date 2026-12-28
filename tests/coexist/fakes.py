# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
"""A fake gsettings: a dict of (schema-with-path, key) -> GVariant text; set() mutates it like the real tool."""

from __future__ import annotations

import ast
from typing import Any

from personal_assistant.coexist import hotkey as hk

VOC = f"{hk.SLOT_BASE}/vocalinux/"


def real_state() -> dict[tuple[str, str], str]:
    """The user's machine as observed in the audit: one custom entry (Vocalinux Alt+V), Ubuntu input-source keys."""
    return {
        (hk.MEDIA_KEYS, hk.LIST_KEY): f"['{VOC}']",
        (f"{hk.SLOT_SCHEMA}:{VOC}", "name"): "'vocalinux'",
        (f"{hk.SLOT_SCHEMA}:{VOC}", "command"): "'/home/u/.local/bin/vocalinux --toggle'",
        (f"{hk.SLOT_SCHEMA}:{VOC}", "binding"): "'<Alt>v'",
        ("org.gnome.desktop.wm.keybindings", "switch-input-source"): "['<Super>space', 'XF86Keyboard']",
        ("org.gnome.desktop.wm.keybindings", "switch-input-source-backward"): "['<Shift><Super>space']",
        ("org.gnome.desktop.wm.keybindings", "activate-window-menu"): "['<Alt>space']",
        ("org.gnome.desktop.wm.keybindings", "close"): "['<Alt>F4']",
        ("org.freedesktop.ibus.general.hotkey", "triggers"): "['<Super>space']",
    }


class FakeGsettings:
    def __init__(self, data: dict[tuple[str, str], str] | None = None, available: bool = True) -> None:
        self.data = dict(real_state() if data is None else data)
        self.available = available
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str]) -> tuple[int, str]:
        self.calls.append(list(argv))
        if not self.available or argv[0] != "gsettings":
            return 127, ""
        if argv[1] == "get":
            v = self.data.get((argv[2], argv[3]))
            return (0, v + "\n") if v is not None else (1, "")
        if argv[1] == "set":
            ast.literal_eval(argv[4].replace("@as ", ""))  # must be valid GVariant text
            self.data[(argv[2], argv[3])] = argv[4]
            return 0, ""
        if argv[1] == "list-recursively":
            rows = [f"{s} {k} {v}" for (s, k), v in self.data.items() if s == argv[2]]
            return (0, "\n".join(rows)) if rows or argv[2] in {s for s, _ in self.data} else (1, "")
        return 1, ""

    def writes(self) -> list[list[str]]:
        return [c for c in self.calls if c[1] == "set"]


def pw_dump(streams: list[dict[str, Any]]) -> str:
    """A minimal pw-dump: each stream = {id, dir: capture|playback, state, app, binary, pid}. Mirrors the real shape."""
    import json

    objs: list[dict[str, Any]] = [
        {"id": 45, "type": "PipeWire:Interface:Node",
         "info": {"state": "running", "props": {"media.class": "Audio/Source", "node.name": "alsa_input.usb"}}},
    ]  # fmt: skip
    for s in streams:
        cid = 1000 + s["id"]
        objs.append(
            {"id": cid, "type": "PipeWire:Interface:Client",
             "info": {"props": {"application.name": s["app"], "application.process.binary": s["binary"],
                                "application.process.id": s["pid"]}}}
        )  # fmt: skip
        cls = "Stream/Input/Audio" if s["dir"] == "capture" else "Stream/Output/Audio"
        objs.append(
            {"id": s["id"], "type": "PipeWire:Interface:Node",
             "info": {"state": s.get("state", "running"),
                      "props": {"media.class": cls, "client.id": cid, "application.name": s["app"],
                                "node.name": f"alsa_capture.{s['binary']}"}}}
        )  # fmt: skip
    return json.dumps(objs)


def vocalinux_idle_stream(pid: int = 6410) -> dict[str, Any]:
    """What the audit observed: Vocalinux's stream is 'PipeWire ALSA [python3.12]', running while idle."""
    return {"id": 120, "dir": "capture", "state": "running", "app": "PipeWire ALSA [python3.12]",
            "binary": "python3.12", "pid": pid}  # fmt: skip


def proc_tree(root, procs: dict[int, str]):
    for pid, cmd in procs.items():
        d = root / str(pid)
        d.mkdir(parents=True, exist_ok=True)
        (d / "cmdline").write_bytes(cmd.replace(" ", "\0").encode())
    return root


class FakePw:
    def __init__(self, out: str = "[]", rc: int = 0) -> None:
        self.out, self.rc = out, rc
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str]) -> tuple[int, str]:
        self.calls.append(argv)
        return (self.rc, self.out) if argv[0] == "pw-dump" else (127, "")
