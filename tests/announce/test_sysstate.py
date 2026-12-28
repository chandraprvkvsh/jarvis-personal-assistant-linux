# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
from __future__ import annotations

import json
import os

from personal_assistant.announce.sysstate import SystemProbe


def runner(table):
    calls = []

    def run(argv):
        calls.append(argv[0])
        for prefix, result in table.items():
            if argv[: len(prefix)] == list(prefix):
                return result
        return 127, ""

    run.calls = calls
    return run


def probe(table, tmp_path, env=None, pid=100):
    return SystemProbe(
        runner(table), proc_root=tmp_path, env=env if env is not None else {}, uid=1000, own_pid=pid
    )


def pwd(streams, sink_props=None, route=None):
    objs = [
        {
            "type": "PipeWire:Interface:Metadata",
            "metadata": [{"key": "default.audio.sink", "value": {"name": "sink0"}}],
        }
    ]
    for i, (cls, state, pid, app) in enumerate(streams):
        objs.append(
            {
                "type": "PipeWire:Interface:Node",
                "id": 200 + i,
                "info": {
                    "state": state,
                    "props": {"media.class": cls, "application.process.id": pid, "application.name": app},
                },
            }
        )
    objs.append(
        {
            "type": "PipeWire:Interface:Node",
            "id": 5,
            "info": {
                "props": {
                    "node.name": "sink0",
                    "media.class": "Audio/Sink",
                    "device.id": 9,
                    **(sink_props or {}),
                }
            },
        }
    )
    objs.append({"type": "PipeWire:Interface:Device", "id": 9, "info": {"params": {"Route": route or []}}})
    return 0, json.dumps(objs)


def test_dnd_false_means_banners_off_is_dnd_on(tmp_path):
    g = ("gsettings", "get", "org.gnome.desktop.notifications", "show-banners")
    assert probe({g: (0, "false\n")}, tmp_path).dnd() == (True, "gsettings")
    assert probe({g: (0, "true\n")}, tmp_path).dnd() == (False, "gsettings")
    assert probe({}, tmp_path).dnd() == (None, "unavailable")
    assert probe({g: (0, "garbage")}, tmp_path).dnd()[0] is None


def test_lock_uses_the_env_session_id_when_set(tmp_path):
    t = {("loginctl", "show-session", "7"): (0, "yes\n")}
    assert probe(t, tmp_path, env={"XDG_SESSION_ID": "7"}).locked() == (True, "loginctl")


def test_lock_finds_the_display_session_when_the_env_is_missing_this_machine(tmp_path):
    t = {("loginctl", "show-user", "1000"): (0, "2\n"), ("loginctl", "show-session", "2"): (0, "no\n")}
    assert probe(t, tmp_path).locked() == (False, "loginctl")


def test_lock_falls_back_to_the_screensaver(tmp_path):
    g = ("gdbus", "call", "--session")
    assert probe({g: (0, "(true,)\n")}, tmp_path).locked() == (True, "gdbus")
    t = {("loginctl", "show-user"): (1, ""), g: (0, "(false,)\n")}
    assert probe(t, tmp_path).locked() == (False, "gdbus")
    assert probe({}, tmp_path).locked() == (None, "unavailable")


def test_lock_hint_garbage_falls_back(tmp_path):
    t = {("loginctl", "show-session", "7"): (0, "maybe"), ("gdbus", "call"): (0, "(true,)")}
    assert probe(t, tmp_path, env={"XDG_SESSION_ID": "7"}).locked() == (True, "gdbus")


def test_mic_in_use_by_another_process(tmp_path):
    out = pwd([("Stream/Input/Audio", "running", 4242, "Google Chrome")])
    assert probe({("pw-dump",): out}, tmp_path).mic_in_use() == (True, "pw-dump")


def test_mic_ignores_idle_internal_and_our_own_streams(tmp_path):
    out = pwd([("Stream/Input/Audio", "suspended", 4242, "Chrome"), ("Stream/Input/Audio/Internal", "running", None, None),
               ("Stream/Output/Audio", "running", 4242, "Chrome"), ("Stream/Input/Audio", "running", 100, "python3")])  # fmt: skip
    assert probe({("pw-dump",): out}, tmp_path).mic_in_use() == (False, "pw-dump")


def test_mic_ignores_the_voice_daemon_by_command_line(tmp_path):
    (tmp_path / "555").mkdir()
    (tmp_path / "555" / "cmdline").write_bytes(b"/usr/bin/python3\0-m\0personal_assistant.cli\0voice\0")
    out = pwd([("Stream/Input/Audio", "running", 555, "python3")])
    assert probe({("pw-dump",): out}, tmp_path).mic_in_use()[0] is False
    (tmp_path / "556").mkdir()
    (tmp_path / "556" / "cmdline").write_bytes(b"/opt/zoom/zoom\0")
    out = pwd([("Stream/Input/Audio", "running", 556, "zoom")])
    assert probe({("pw-dump",): out}, tmp_path).mic_in_use()[0] is True
    assert probe({("pw-dump",): out}, tmp_path).mic_in_use(["Zoom"])[0] is False  # the user's ignore list


def _alsa_capture(pid):
    """What PipeWire really reports for the voice daemon (sounddevice -> ALSA): the stream has no process id, only the
    Client object it links to has one ."""
    return (0, json.dumps([
        {"id": 117, "type": "PipeWire:Interface:Client", "info": {"props": {
            "application.process.id": pid, "application.process.binary": "python3.14", "pipewire.sec.pid": pid}}},
        {"id": 90, "type": "PipeWire:Interface:Node", "info": {"state": "running", "props": {
            "media.class": "Stream/Input/Audio", "application.name": "PipeWire ALSA [python3.14]", "client.id": 117}}},
    ]))  # fmt: skip


def test_our_own_voice_daemon_is_not_another_app_on_the_microphone(tmp_path):
    """it was, so on a real desktop no spoken "yes" could approve anything ("Another app is using the
    microphone")."""
    for pid, argv in (
        (601, b"/v/bin/python\0/v/bin/pa\0voice\0"),
        (602, b"/v/bin/python\0/opt/zoom/client.py\0"),
    ):
        (tmp_path / str(pid)).mkdir()
        (tmp_path / str(pid) / "cmdline").write_bytes(argv)
    assert probe({("pw-dump",): _alsa_capture(601)}, tmp_path).mic_in_use() == (False, "pw-dump")
    assert probe({("pw-dump",): _alsa_capture(602)}, tmp_path).mic_in_use() == (True, "pw-dump")
    assert probe({("pw-dump",): _alsa_capture(None)}, tmp_path).mic_in_use() == (
        True,
        "pw-dump",
    )  # unknown: not ours


def test_mic_falls_back_to_pactl(tmp_path):
    pa = 'Source Output #3\n\tCorked: no\n\tProperties:\n\t\tapplication.name = "Firefox"\n\t\tapplication.process.id = "77"\n'
    assert probe({("pw-dump",): (127, ""), ("pactl", "list"): (0, pa)}, tmp_path).mic_in_use() == (
        True,
        "pactl",
    )
    corked = pa.replace("Corked: no", "Corked: yes")
    assert probe({("pactl", "list"): (0, corked)}, tmp_path).mic_in_use() == (False, "pactl")
    assert probe({}, tmp_path).mic_in_use() == (None, "unavailable")


def test_camera_open_by_another_process_found_by_proc_scan(tmp_path):
    for pid, target in ((200, "/dev/null"), (300, "/dev/video0"), (100, "/dev/video1")):
        fd = tmp_path / str(pid) / "fd"
        fd.mkdir(parents=True)
        os.symlink(target, fd / "5")
    assert probe({}, tmp_path, pid=100).camera_in_use() == (True, "proc-scan")
    for pid in (300,):
        os.unlink(tmp_path / str(pid) / "fd" / "5")
    assert probe({}, tmp_path, pid=100).camera_in_use() == (False, "proc-scan")  # our own (100) is ignored


def test_headphones_are_conservative(tmp_path):
    assert probe({("pw-dump",): pwd([], {"device.form-factor": "headphone"})}, tmp_path).headphones() == (
        True,
        "form-factor",
    )
    route = [{"direction": "Output", "available": "yes", "name": "analog-output-headphones"}]
    assert probe({("pw-dump",): pwd([], None, route)}, tmp_path).headphones() == (True, "route")
    bt = [
        {"direction": "Output", "available": "yes", "name": "headset-output"}
    ]  # a Bluetooth soundbar reports this
    assert probe({("pw-dump",): pwd([], None, bt)}, tmp_path).headphones() == (False, "speakers assumed")
    assert probe({}, tmp_path).headphones()[0] is None


def test_snapshot_combines_and_respects_the_headphone_setting(tmp_path):
    t = {
        ("gsettings",): (0, "false"),
        ("loginctl", "show-user"): (0, "2"),
        ("loginctl", "show-session"): (0, "yes"),
        ("pw-dump",): pwd([]),
    }
    s = probe(t, tmp_path).snapshot(headphones="yes")
    assert (s.dnd, s.locked, s.meeting, s.headphones) == (True, True, False, True)
    assert s.detail["headphones"] == "setting" and s.detail["dnd"] == "gsettings"
    assert probe(t, tmp_path).snapshot(headphones="no").headphones is False


def test_unknown_is_never_reported_as_false(tmp_path):
    s = probe({}, tmp_path).snapshot()
    assert s.dnd is None and s.locked is None and s.meeting is None and s.headphones is False
    assert s.detail["dnd"] == "unavailable" and s.detail["mic"] == "unavailable"


def test_meeting_is_true_on_camera_even_when_the_mic_probe_fails(tmp_path):
    fd = tmp_path / "300" / "fd"
    fd.mkdir(parents=True)
    os.symlink("/dev/video0", fd / "5")
    assert probe({}, tmp_path, pid=100).snapshot().meeting is True


def test_one_pw_dump_per_snapshot_and_camera_scan_can_be_skipped(tmp_path):
    r = runner({("pw-dump",): pwd([])})
    p = SystemProbe(r, proc_root=tmp_path, env={}, uid=1000, own_pid=100)
    s = p.snapshot()
    assert r.calls.count("pw-dump") == 1 and s.meeting is False
    r.calls.clear()
    s = p.snapshot(scan_camera=False)
    assert s.detail["camera"] == "skipped" and s.meeting is None  # cannot say no without the camera check


def test_only_our_own_processes_are_ignored(tmp_path):
    def proc(pid, argv):
        (tmp_path / str(pid)).mkdir()
        (tmp_path / str(pid) / "cmdline").write_bytes(argv.replace(" ", "\0").encode() + b"\0")

    proc(10, "/usr/bin/pa voice")
    proc(11, "/usr/bin/python3 -m personal_assistant.cli voice")
    proc(12, "/usr/bin/python3 /home/u/personal-assistant/scripts/other.py")  # just a path
    proc(13, "/usr/bin/firefox /home/u/Downloads/personal-assistant/docs.html")
    p = probe({}, tmp_path)
    assert [p._is_ours(i) for i in (10, 11, 12, 13, 14)] == [True, True, False, False, False]


def test_mic_holder_names_the_other_app(tmp_path):
    """The voice-approval refusal says which app holds the microphone when the desktop reports it."""
    out = pwd([("Stream/Input/Audio", "running", 4242, "Google Chrome")])
    assert probe({("pw-dump",): out}, tmp_path).mic_holder() == "Google Chrome"
    idle = pwd([("Stream/Input/Audio", "suspended", 4242, "Chrome")])
    assert probe({("pw-dump",): idle}, tmp_path).mic_holder() is None
    pa = 'Source Output #3\n\tCorked: no\n\tProperties:\n\t\tapplication.name = "Firefox"\n\t\tapplication.process.id = "77"\n'
    assert probe({("pw-dump",): (127, ""), ("pactl", "list"): (0, pa)}, tmp_path).mic_holder() == "Firefox"
    assert probe({}, tmp_path).mic_holder() is None


def test_an_unreadable_proc_is_an_unknown_camera_and_an_unknown_meeting(tmp_path):
    p = probe({("pw-dump",): pwd([])}, tmp_path / "missing")
    assert p.camera_in_use() == (None, "unavailable")
    assert p.snapshot().meeting is None


def test_headphones_without_a_default_sink_match_no_other_object(tmp_path):
    client = {"type": "PipeWire:Interface:Client", "id": 1}
    for info in (None, {"props": {"device.form-factor": "headphone"}}):
        dump = (0, json.dumps([{**client, "info": info}]))
        p = probe({("pw-dump",): dump}, tmp_path)
        assert p.headphones() == (None, "no default sink")
        assert p.snapshot().headphones is False
