"""settings.set_voice: switch the spoken voice to one of the female voices. LOW, local and undoable.

Only the router (the user's own words, "use the Emma voice") calls it: it is not offered to the model.
"""

from __future__ import annotations

import time
from typing import Literal

from pydantic import BaseModel

from personal_assistant.contracts.tools import DataClass, RiskTier, ToolResult, ToolSpec, UndoKind, UndoToken
from personal_assistant.tools.base import Ctx, FnTool, ToolRegistry
from personal_assistant.voice.speak.voices import FEMALE_VOICES

VoiceName = Literal["af_heart", "af_bella", "bf_emma", "af_sarah", "af_kore"]
assert set(VoiceName.__args__) == set(FEMALE_VOICES)  # type: ignore[attr-defined]
_LABEL = {"af_heart": "Heart", "af_bella": "Bella", "bf_emma": "Emma", "af_sarah": "Sarah", "af_kore": "Kore"}


class SetVoice(BaseModel):
    voice: VoiceName


async def _apply(ctx: Ctx, voice: str) -> str | None:
    """Set the voice; returns the previous one, or None when settings are not available."""
    store = ctx.env.settings
    if store is None:
        return None
    s = store.get_sync()
    prev = str(s.voice.voice)
    s.voice = s.voice.model_copy(update={"voice": voice})
    await store.put(s)
    return prev


def build_voice_tools(reg: ToolRegistry) -> None:
    async def run(a: SetVoice, ctx: Ctx) -> ToolResult:
        prev = await _apply(ctx, a.voice)
        if prev is None:
            return ToolResult(ok=False, summary="Settings are not available.")
        return ToolResult(
            ok=True,
            summary=f"Voice set to {_LABEL[a.voice]}.",
            undo=UndoToken(
                tool="settings.set_voice", payload={"previous": prev}, expires_utc=int(time.time()) + 86400
            ),
        )

    async def undo(token: UndoToken, ctx: Ctx) -> ToolResult:
        prev = str(token.payload.get("previous") or "")
        if not prev:  # never invent the old value and call it restored
            return ToolResult(ok=False, summary="The old voice was not recorded, so nothing was changed.")
        if prev not in FEMALE_VOICES and not prev.replace("_", "").isalnum():
            return ToolResult(ok=False, summary="Cannot restore that voice.")
        if await _apply(ctx, prev) is None:
            return ToolResult(ok=False, summary="Settings are not available.")
        return ToolResult(ok=True, summary="Voice restored.")

    reg.register(
        FnTool(
            ToolSpec(
                name="settings.set_voice",
                description="Switch the spoken voice to one of the female voices (heart, bella, emma, sarah, kore). Local, undoable.",
                args_model=SetVoice,
                tier=RiskTier.LOW,
                data_class=DataClass.GENERAL,
                source="settings",
                undo=UndoKind.LOCAL,
                model_callable=False,
            ),
            run,
            lambda a: f"Use the {_LABEL[a.voice]} voice",
            undo,
        )
    )
