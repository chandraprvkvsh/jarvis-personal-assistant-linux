# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
from __future__ import annotations

from personal_assistant.coexist import doctor as dr
from personal_assistant.coexist.config import CoexistConfig
from personal_assistant.voice.native.arbiter import SpeechLock

from .fakes import FakeGsettings, proc_tree, pw_dump, vocalinux_idle_stream

VOC_CMD = "/x/python3.12 -m vocalinux.main --start-minimized"


class Machine:
    """gsettings + pw-dump + nvidia-smi behind one runner."""

    def __init__(self, streams, used=822):
        self.gs, self.pw, self.used = FakeGsettings(), pw_dump(streams), used

    def __call__(self, argv):
        if argv[0] == "gsettings":
            return self.gs(argv)
        if argv[0] == "pw-dump":
            return 0, self.pw
        if argv[0] == "nvidia-smi":
            return 0, f"{self.used}, 4096\n"
        return 127, ""


def run(tmp_path, m, **kw):
    proc = proc_tree(tmp_path / "proc", {6410: VOC_CMD})
    return dr.run_coexist_checks(
        run=m, proc_root=proc, temp=kw.pop("temp", lambda: 61.0), vocab=["now", "peter"],
        lock=SpeechLock(tmp_path / "l"), pa="/x/pa", **kw,
    )  # fmt: skip


def by(checks, prefix):
    return [c for c in checks if c.name.startswith(prefix)]


def test_the_observed_machine(tmp_path):
    cs = run(tmp_path, Machine([vocalinux_idle_stream()]))
    text = dr.format_checks(cs)
    assert by(cs, "other capture")[0].status == "warn" and "keeps its microphone stream open" in text
    assert by(cs, "announcer meeting")[0].status == "warn" and "meeting_ignore_apps" in text
    assert by(cs, "VRAM")[0].status == "ok"
    assert by(cs, "thermal")[0].status == "ok"
    assert [c.status for c in by(cs, "hotkey <Super><Alt>")] == ["warn", "warn"]  # free, not installed yet
    assert "pa hotkey --install" in text
    assert by(cs, "wake phrase")[0].status == "info" and "hey jarvis" in text
    assert not [c for c in cs if c.status == "fail"]


def test_conflicting_hotkey_fails_with_fix(tmp_path):
    m = Machine([])
    m.gs.data[("org.gnome.desktop.wm.keybindings", "x")] = "['<Super><Alt>space']"
    cs = run(tmp_path, m)
    bad = [c for c in cs if c.status == "fail"]
    assert bad and "already used" in bad[0].detail and "--ptt-binding" in bad[0].fix


def test_low_vram_and_heat_warn(tmp_path):
    cs = run(tmp_path, Machine([]), temp=lambda: 93.0)
    assert by(run(tmp_path, Machine([], used=3500), temp=lambda: 93.0), "VRAM")[0].status == "warn"
    assert by(cs, "thermal")[0].status == "warn"
    # the default pause is 92 C, so 91 C is only reported
    assert by(run(tmp_path, Machine([]), temp=lambda: 91.0), "thermal")[0].status == "info"


def test_wake_collision_detected(tmp_path):
    cs = run(tmp_path, Machine([]), phrase="hey peter")
    assert by(cs, "wake phrase")[0].status in {"ok", "warn"}
    c = dr.check_wake("hey now", CoexistConfig(), vocab=["new", "nowt"])
    assert c.status == "warn" and "collision" in c.detail
    assert dr.check_wake("hey petra", CoexistConfig(), vocab=["new"]).status == "ok"


def test_without_pipewire_everything_is_reported_not_crashed(tmp_path):
    cs = dr.run_coexist_checks(run=lambda a: (127, ""), proc_root=tmp_path, temp=lambda: None,
                               vocab=[], lock=SpeechLock(tmp_path / "l"), pa="/x/pa")  # fmt: skip
    assert by(cs, "audio clients")[0].status == "warn" and by(cs, "VRAM")[0].status == "info"


def test_doctor_is_read_only(tmp_path):
    m = Machine([vocalinux_idle_stream()])
    run(tmp_path, m)
    assert m.gs.writes() == []
