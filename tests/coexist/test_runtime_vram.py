# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
from __future__ import annotations

import asyncio
from typing import Any

from personal_assistant.coexist.vram import VramGuard
from personal_assistant.contracts.settings import VoiceSettings
from personal_assistant.voice import select as sel
from personal_assistant.voice.runtime import VoiceRuntime

from .test_guards import Smi


def _rt(smi: Smi) -> VoiceRuntime:
    rt = VoiceRuntime()
    rt.vram = VramGuard(smi, promote_polls=2)
    rt.vram_poll_s = 0
    rt._settings = VoiceSettings()
    rt._engines = (object(), object(), object())  # type: ignore[assignment]
    rt.stt_label = "faster-whisper:small.en:cuda:float16"
    return rt


def test_gpu_model_is_released_to_cpu_when_memory_runs_out_then_promoted_back():
    smi = Smi(3900)  # 196 MiB free
    rt = _rt(smi)
    loads: list[str] = []

    def fake_load(settings: Any) -> Any:
        where = rt.vram.decide_load()
        loads.append(where)
        rt.stt_label = f"faster-whisper:base.en:{'cuda' if where == 'gpu' else 'cpu'}:int8"
        return (object(), object(), object())

    rt._load = fake_load

    async def go() -> None:
        stop = asyncio.Event()
        t = asyncio.create_task(rt.vram_watch(stop))
        for _ in range(50):
            await asyncio.sleep(0.01)
            if loads:
                break
        assert loads == ["cpu"] and not rt.on_gpu
        smi.used = 4096 - 3000  # plenty free again: promoted after 2 polls
        for _ in range(200):
            await asyncio.sleep(0.01)
            if "gpu" in loads:
                break
        stop.set()
        await t
        assert loads[:2] == ["cpu", "gpu"] and rt.on_gpu

    asyncio.run(go())


def test_low_free_vram_at_load_forces_the_cpu_chain(monkeypatch):
    hw = sel.HardwareInfo(cuda_devices=1, vram_total_mb=4096, vram_used_mb=100)  # detect says plenty
    monkeypatch.setattr(sel, "detect_hardware", lambda *a, **k: hw)
    rt = VoiceRuntime()
    rt.vram = VramGuard(Smi(3500))  # nvidia-smi now says 596 MiB free
    seen = {}
    monkeypatch.setattr(
        sel,
        "plan_engines",
        lambda h, s=None: seen.setdefault("hw", h) and (_ for _ in ()).throw(RuntimeError("stop")),
    )
    try:
        rt._load(VoiceSettings())
    except RuntimeError:
        pass
    assert seen["hw"].cuda_devices == 0 and not seen["hw"].cuda_usable
    assert "596" in (rt.vram_note or "")


def test_min_free_is_a_setting_on_hardware_info():
    hw = sel.HardwareInfo(cuda_devices=1, vram_total_mb=4096, vram_used_mb=3000)  # 1096 free
    assert not hw.cuda_usable
    hw.min_free_mb = 1000
    assert hw.cuda_usable
