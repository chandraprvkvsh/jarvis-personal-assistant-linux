"""The bridge to the agent's per-conversation session memory (the assist work: pronouns, ellipsis, pending clarifications).

Voice keeps ONE conversation id across a conversation session, so the agent resolves "move it", "and tomorrow?" from its
own history. This module only asks whether the agent is waiting for an answer (a clarification or a yes to a batch), so
the follow-up window opens for it. When the assist session module is absent (this branch), it is a stub that says no.
"""

from __future__ import annotations

import importlib
from typing import Any


def _agent(assistant: Any) -> Any:
    seen = 0
    while hasattr(assistant, "_inner") and seen < 4:  # announce/deliver.WindowAssistant wraps the service
        assistant, seen = assistant._inner, seen + 1
    return assistant


def awaiting_answer(assistant: Any, conversation_id: str) -> bool:
    try:
        core = importlib.import_module("personal_assistant.agent.assist.core")
    except Exception:
        return False  # stub: no session memory API on this branch
    try:
        s = core._session(_agent(assistant), conversation_id)
    except Exception:
        return False
    if s is None:
        return False
    batch = getattr(s, "batch", None)
    return getattr(s, "clarify", None) is not None or (batch is not None and not getattr(batch, "done", True))
