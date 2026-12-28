"""'use the Emma voice' end to end through the router: a LOW, local, undoable setting change."""

import pytest

from .helpers import collect, make_runtime

pytestmark = pytest.mark.anyio


async def test_voice_switch_applies_and_undoes(tmp_path) -> None:
    rt = make_runtime(tmp_path, None)
    evs = await collect(rt, "use the Emma voice", source="voice")
    text = "".join(e.text for e in evs if e.type == "text_delta")
    assert text == "Voice set to Emma."
    assert rt.services.settings.get_sync().voice.voice == "bf_emma"
    assert not [e for e in evs if e.type == "approval_required"]
    recent = [r for r in rt.assistant.conn.execute("SELECT id FROM actions WHERE tool='settings.set_voice'")]
    assert len(recent) == 1
    await rt.services.actions.undo(__import__("uuid").UUID(recent[0]["id"]))
    assert rt.services.settings.get_sync().voice.voice == "af_heart"
