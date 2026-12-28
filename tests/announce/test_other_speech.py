# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
from __future__ import annotations

from dataclasses import replace

from personal_assistant.announce.models import Action, SysState
from personal_assistant.announce.policy import decide

from .helpers import NOON, cand, facts
from .test_sysstate import probe, pwd


def test_other_speech_true_queues_instead_of_speaking():
    d = decide(cand(), facts(sys=SysState(other_speech=True)))
    assert d.action == Action.WAIT and d.rule == 9 and "other speech" in d.reason


def test_other_speech_unknown_fails_closed():
    d = decide(cand(), facts(sys=SysState(other_speech=None)))
    assert d.action == Action.WAIT and "unknown" in d.reason


def test_default_state_still_speaks():
    assert decide(cand(), facts()).action == Action.SPEAK


def test_wait_escalates_to_a_notification_after_120_s():
    f = facts(sys=SysState(other_speech=True), wait_since=NOON - 200)
    assert decide(cand(), replace(f, now=NOON)).action == Action.NOTIFY


def test_do_not_disturb_still_wins_over_other_speech():
    d = decide(cand(), facts(sys=SysState(dnd=True, other_speech=True)))
    assert d.rule == 6


def test_snapshot_sees_espeak_playing(tmp_path):
    table = {("pw-dump",): pwd([("Stream/Output/Audio", "running", 55, "espeak-ng")])}
    p = probe(table, tmp_path)
    assert p.snapshot(scan_camera=False).other_speech is True


def test_snapshot_ignores_our_own_playback_and_idle_streams(tmp_path):
    table = {("pw-dump",): pwd([("Stream/Output/Audio", "running", 100, "espeak-ng"),
                                ("Stream/Output/Audio", "idle", 55, "espeak-ng"),
                                ("Stream/Output/Audio", "running", 56, "firefox")])}  # fmt: skip
    assert probe(table, tmp_path, pid=100).snapshot(scan_camera=False).other_speech is False


def test_snapshot_unknown_when_pw_dump_missing(tmp_path):
    s = probe({}, tmp_path).snapshot(scan_camera=False)
    assert s.other_speech is None
