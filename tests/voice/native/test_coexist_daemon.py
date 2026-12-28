# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
from __future__ import annotations

import asyncio
from pathlib import Path

from personal_assistant.coexist.heat import HeatGuard

from .test_daemon import make, speak_segment, win


class FakeArbiter:
    def __init__(self) -> None:
        self.dictation = False
        self.speech: bool | None = False

    def dictating(self) -> bool:
        return self.dictation

    def other_speech(self) -> bool | None:
        return self.speech


def test_wake_listener_yields_then_resumes_with_one_notification_each(tmp_path: Path) -> None:
    async def go() -> None:
        d, ws, _, said = make(tmp_path, arbiter=FakeArbiter())
        await d._set_yield(["vocalinux"])
        await d._set_yield(["vocalinux"])  # unchanged: no second message
        st = d.status()
        assert st["state"] == "yielded" and st["yielded_to"] == ["vocalinux"] and not st["listening"]
        n = len(ws.audio)
        await speak_segment(d)
        assert len(ws.audio) == n, "nothing is sent while yielded"
        assert [c for c in d.notifier.calls if "paused" in c[1]] and len(d.notifier.calls) == 1
        assert said == [], "never spoken: speech would be heard by the other tool"
        await d._set_yield([])
        assert d.status()["state"] != "yielded" and "resumed" in d.notifier.calls[-1][1]
        await speak_segment(d)
        assert len(ws.audio) > n

    asyncio.run(go())


def test_ptt_still_works_while_yielded(tmp_path: Path) -> None:
    async def go() -> None:
        d, ws, _, _ = make(tmp_path, arbiter=FakeArbiter())
        await d._set_yield(["jarvis"])
        r = await d.ptt("down")
        assert r["ok"] and d.ptt_active
        await d.on_window(win(True))
        assert ws.audio, "push-to-talk audio is sent"

    asyncio.run(go())


def test_ptt_refused_while_other_tool_dictates(tmp_path: Path) -> None:
    async def go() -> None:
        a = FakeArbiter()
        a.dictation = True
        d, _, _, _ = make(tmp_path, arbiter=a)
        r = await d.ptt("down")
        assert not r["ok"] and "dictating" in r["error"] and not d.ptt_active
        a.dictation = False
        assert (await d.ptt("down"))["ok"]

    asyncio.run(go())


def test_heat_pauses_wake_and_says_so_once_then_resumes(tmp_path: Path) -> None:
    async def go() -> None:
        temps = iter([70.0, 91.0, 92.0, 85.0, 79.0])
        d, ws, clock, said = make(tmp_path, heat=HeatGuard(lambda: next(temps), pause_c=88))
        for _ in range(5):
            clock.t += (
                601  # the spoken heat notice is rate-limited to once per 10 min (test_no_mechanical_voice)
            )
            await d._heat_step(d.heat.update())
            if d._heat_paused:
                n = len(ws.audio)
                await speak_segment(d)
                assert len(ws.audio) == n
                assert d.status()["state"] == "heat_paused"
        assert not d._heat_paused
        assert len(said) == 2 and "hot" in said[0] and "resumed" in said[1]

    asyncio.run(go())


def test_say_goes_to_notification_while_another_tool_speaks_or_unknown(tmp_path: Path) -> None:
    for speech in (True, None):
        a = FakeArbiter()
        a.speech = speech
        d, _, _, said = make(tmp_path, arbiter=a)
        d._say("hello")
        assert said == [] and d.notifier.calls[-1][1] == "hello"
    a.speech = False
    d, _, _, said = make(tmp_path, arbiter=a)
    d._say("hello")
    assert said == ["hello"]


def test_status_reports_speech_and_temperature(tmp_path: Path) -> None:
    a = FakeArbiter()
    a.speech = True
    d, _, _, _ = make(tmp_path, arbiter=a, heat=HeatGuard(lambda: 61.4))
    d.heat.update()
    st = d.status()
    assert st["other_speech"] is True and st["cpu_temp_c"] == 61
