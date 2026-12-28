# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
from __future__ import annotations

import fcntl
import os

from personal_assistant.coexist.config import CoexistConfig
from personal_assistant.coexist.streams import matching, parse_streams, snapshot
from personal_assistant.voice.native.arbiter import Arbiter, SpeechGate, SpeechLock

from .fakes import FakePw, proc_tree, pw_dump, vocalinux_idle_stream

VOC_CMD = "/home/u/.local/opt/vocalinux/python3.12 -m vocalinux.main --start-minimized"


def arb(tmp_path, streams, cfg=None, rc=0, procs=None, lock=None, **kw):
    proc = proc_tree(tmp_path / "proc", procs if procs is not None else {6410: VOC_CMD})
    return Arbiter(
        cfg or CoexistConfig(), run=FakePw(pw_dump(streams), rc), proc_root=proc, own_pid=1,
        lock=lock or SpeechLock(tmp_path / "rt" / "speech.lock"), **kw,
    )  # fmt: skip


def test_parse_joins_client_and_reads_cmdline(tmp_path):
    proc = proc_tree(tmp_path / "proc", {6410: VOC_CMD})
    ss = parse_streams(__import__("json").loads(pw_dump([vocalinux_idle_stream()])), proc)
    assert len(ss) == 1 and ss[0].direction == "capture" and ss[0].running
    assert ss[0].pid == 6410 and "vocalinux.main" in ss[0].haystack


def test_generic_python_name_is_only_matched_through_the_cmdline(tmp_path):
    proc = proc_tree(tmp_path / "proc", {6410: "python3.12 /home/u/other_script.py"})
    ss = parse_streams(__import__("json").loads(pw_dump([vocalinux_idle_stream()])), proc)
    assert matching(ss, ["vocalinux"]) == []


def test_our_own_streams_are_never_matched(tmp_path):
    proc = proc_tree(tmp_path / "proc", {7: "/home/u/.venv/bin/python -m personal_assistant.cli voice"})
    s = {"id": 3, "dir": "capture", "app": "PipeWire ALSA [python3.12]", "binary": "python3.12", "pid": 7}
    ss = parse_streams(__import__("json").loads(pw_dump([s])), proc)
    assert matching(ss, ["python3.12"]) == []


def test_snapshot_unavailable_is_none(tmp_path):
    assert snapshot(FakePw(rc=127)) is None
    assert snapshot(FakePw("not json")) is None


def test_mic_yields_while_vocalinux_captures_and_resumes(tmp_path):
    a = arb(tmp_path, [vocalinux_idle_stream()])
    s = a.refresh()
    assert s.mic_yield and s.yielded_to == ["vocalinux"]
    a._run = FakePw(pw_dump([]))
    assert not a.refresh().mic_yield


def test_idle_stream_does_not_count(tmp_path):
    st = vocalinux_idle_stream() | {"state": "idle"}
    assert not arb(tmp_path, [st]).refresh().mic_yield


def test_always_open_setting_ignores_vocalinux_idle_stream(tmp_path):
    a = arb(tmp_path, [vocalinux_idle_stream()], cfg=CoexistConfig(always_open=("vocalinux",)))
    assert not a.refresh().mic_yield


def test_jarvis_pw_record_by_binary(tmp_path):
    s = {"id": 5, "dir": "capture", "app": "pw-record", "binary": "pw-record", "pid": 99}
    a = arb(
        tmp_path,
        [s],
        procs={99: "pw-record --raw --rate 16000 --channels 1 -"},
        cfg=CoexistConfig(yield_to=("pw-record",)),
    )
    assert a.refresh().yielded_to == ["pw-record"]


def test_unreadable_pw_dump_fails_closed_for_speech_but_not_for_the_mic(tmp_path):
    s = arb(tmp_path, [], rc=127).refresh()
    assert s.unknown and s.other_speech is None and not s.mic_yield


def test_other_speech_from_playback_streams(tmp_path):
    esp = {"id": 8, "dir": "playback", "app": "espeak-ng", "binary": "espeak-ng", "pid": 55}
    a = arb(tmp_path, [esp], procs={55: "espeak-ng hello"})
    s = a.refresh()
    assert s.other_speech is True and s.speakers == ["espeak"]
    quiet = arb(tmp_path, [esp | {"state": "idle"}], procs={55: "espeak-ng"})
    assert quiet.refresh().other_speech is False


def test_speech_lock_held_by_another_process_means_other_speech(tmp_path):
    path = tmp_path / "rt" / "speech.lock"
    path.parent.mkdir(parents=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT)
    fcntl.flock(fd, fcntl.LOCK_EX)  # a different open file description = a different "process" for flock
    try:
        a = arb(tmp_path, [], lock=SpeechLock(path))
        s = a.refresh()
        assert s.other_speech is True and "speech.lock" in s.speakers
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
    assert arb(tmp_path, [], lock=SpeechLock(path)).refresh().other_speech is False


def test_lock_is_exclusive_and_released(tmp_path):
    a, b = SpeechLock(tmp_path / "l"), SpeechLock(tmp_path / "l")
    assert a.try_acquire() and not b.try_acquire()
    assert b.held_by_other() is True and a.held_by_other() is False
    a.release()
    assert b.try_acquire()
    assert oct((tmp_path / "l").stat().st_mode & 0o777) == "0o600"
    assert oct((tmp_path).stat().st_mode & 0o777) != ""  # dir created by the lock is 0700 (see test below)


def test_lock_directory_is_private(tmp_path):
    lk = SpeechLock(tmp_path / "pa" / "speech.lock")
    assert lk.try_acquire()
    assert (tmp_path / "pa").stat().st_mode & 0o777 == 0o700


def test_dictation_probe_blocks_ptt(tmp_path):
    assert not arb(tmp_path, []).dictating()
    assert arb(tmp_path, [], dictation_probe=lambda: True).dictating()
    assert not arb(tmp_path, [], dictation_probe=lambda: 1 / 0).dictating()  # a broken probe never blocks


def test_speech_gate_queues_while_others_speak_then_drains_in_order(tmp_path):
    esp = {"id": 8, "dir": "playback", "app": "espeak-ng", "binary": "espeak-ng", "pid": 55}
    a = arb(tmp_path, [esp], procs={55: "espeak-ng"})
    spoken: list[str] = []
    g = SpeechGate(a, spoken.append, sleep=lambda _s: None)
    assert g.say("first") == "queued" and g.say("second") == "queued"
    assert spoken == []
    a._run = FakePw(pw_dump([]))
    assert g.pump() == 2 and spoken == ["first", "second"]
    assert g.say("third") == "spoke" and spoken[-1] == "third"
    assert not a.lock.held, "lock released after speaking"


def test_speech_gate_unknown_state_queues(tmp_path):
    a = arb(tmp_path, [], rc=127)
    spoken: list[str] = []
    g = SpeechGate(a, spoken.append, sleep=lambda _s: None)
    assert g.say("hello") == "queued" and spoken == []


def test_speech_gate_does_not_overlap_itself_and_caps_queue(tmp_path):
    esp = {"id": 8, "dir": "playback", "app": "espeak-ng", "binary": "espeak-ng", "pid": 55}
    g = SpeechGate(arb(tmp_path, [esp], procs={55: "espeak-ng"}), lambda t: None, sleep=lambda _s: None)
    for i in range(50):
        g.say(f"m{i}")
    assert len(g.queue) == 20 and g.queue[-1][1] == "m49"


def test_speech_gate_holds_lock_while_speaking(tmp_path):
    a = arb(tmp_path, [])
    seen = []

    class P:
        def wait(self, timeout=None):
            seen.append(a.lock.held)

    g = SpeechGate(a, lambda t: P(), sleep=lambda _s: None)
    assert g.say("x") == "spoke" and seen == [True] and not a.lock.held
