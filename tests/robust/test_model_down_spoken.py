"""When the Qwen endpoint is down, a spoken turn must end with a spoken, plain-English explanation, never silence."""

from __future__ import annotations

import sys
from pathlib import Path

import httpx
import pytest

from personal_assistant.contracts.fakes import FakeSTT
from personal_assistant.voice.session import SessionConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "voice"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
from helpers import FakeModel, make_runtime  # type: ignore[import-not-found]  # noqa: E402
from test_session import FRAME, Script, make  # type: ignore[import-not-found]  # noqa: E402

pytestmark = pytest.mark.anyio


def _refuse(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("connection refused", request=request)


def _timeout(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("slow", request=request)


@pytest.mark.parametrize("fail", [_refuse, _timeout, 502, 503])
async def test_model_down_is_spoken(tmp_path: Path, fail: object) -> None:
    rt = make_runtime(tmp_path, FakeModel(*([fail] * 8)))
    s, sink, events = make(
        rt.assistant, stt=FakeSTT(["what should I focus on this afternoon"]), config=SessionConfig()
    )
    await s.run(Script([s.ptt_down, *[FRAME] * 10, s.ptt_up]), sink, "c1")
    spoken = " ".join(s.tts.sentences).lower()
    assert spoken.strip(), f"silence: events={[getattr(e, 'type', e) for e in events][-6:]}"
    assert "language model" in spoken and "try again" in spoken, spoken  # names the model and the next step
    assert "nothing from your data" not in spoken  # no claim about data that may not have been read
    assert "traceback" not in spoken and "llmerror" not in spoken and "http" not in spoken


class _Crashing:
    """An assistant whose turn raises an unexpected exception before saying anything."""

    async def run_turn(self, conversation_id: str, text: str, *, source: str):  # type: ignore[no-untyped-def]
        raise RuntimeError("boom with internals /home/x/secret.py")
        yield  # pragma: no cover

    async def cancel(self, turn_id: object) -> None:
        return None


async def test_unexpected_turn_failure_is_spoken_without_internals() -> None:
    s, sink, events = make(_Crashing(), stt=FakeSTT(["what's on today"]))
    await s.run(Script([s.ptt_down, *[FRAME] * 10, s.ptt_up]), sink, "c1")
    spoken = " ".join(s.tts.sentences).lower()
    assert "went wrong" in spoken and "try again" in spoken, spoken
    assert "boom" not in spoken and "secret" not in spoken
