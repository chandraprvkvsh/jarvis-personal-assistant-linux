"""Every contract and fake imports, and the frozen shapes hold."""

from __future__ import annotations

import importlib
from uuid import uuid4

import pytest
from pydantic import ValidationError

from personal_assistant.contracts import events, fakes, ops, services, settings, tools, voice

MODULES = ["tools", "events", "voice", "ops", "settings", "services", "fakes"]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name: str) -> None:
    importlib.import_module(f"personal_assistant.contracts.{name}")


def test_tool_spec_name_pattern() -> None:
    from pydantic import BaseModel

    class A(BaseModel):
        x: int = 0

    spec = tools.ToolSpec(
        name="momentum.add_task",
        description="d",
        args_model=A,
        tier=tools.RiskTier.LOW,
        data_class=tools.DataClass.BUSINESS,
        source="momentum",
        undo=tools.UndoKind.NONE,
    )
    assert spec.timeout_s == 30.0 and spec.platforms == frozenset({"linux", "darwin"})
    with pytest.raises(ValidationError):
        tools.ToolSpec(
            name="BadName",
            description="d",
            args_model=A,
            tier=tools.RiskTier.READ,
            data_class=tools.DataClass.GENERAL,
            source="x",
            undo=tools.UndoKind.NONE,
        )
    with pytest.raises(ValidationError):
        spec.name = "other.name"  # type: ignore[misc]  # frozen


def test_tool_result_summary_limit() -> None:
    with pytest.raises(ValidationError):
        tools.ToolResult(ok=True, summary="x" * 501)


def test_enums_values() -> None:
    assert [t.value for t in tools.RiskTier] == ["read", "low", "confirm"]
    assert {d.value for d in tools.DataClass} == {
        "general",
        "health",
        "mental_health",
        "business",
        "notes",
        "desktop",
        "web",
    }
    assert [u.value for u in tools.UndoKind] == ["none", "remote", "local"]


def test_chat_event_union_roundtrip() -> None:
    tid = uuid4()
    samples: list[events.ChatEvent] = [
        events.TurnStarted(turn_id=tid),
        events.Thinking(turn_id=tid, elapsed_s=2.0, queued=True),
        events.TextDelta(turn_id=tid, text="hi"),
        events.ToolStarted(action=fakes.sample_action()),
        events.ApprovalRequired(action=fakes.sample_action()),
        events.ToolResultEvent(action_id=uuid4(), ok=True, summary="s", link=None),
        events.TurnDone(turn_id=tid, message_id=3),
        events.ErrorEvent(code="timeout", message="m", retryable=True),
        events.Crisis(card=events.CrisisCard(title="t", body="b")),
        events.Citations(
            turn_id=tid, items=[events.Citation(chunk_id=1, doc="a.md", snippet="x", source="notes")]
        ),
        events.State(kill_switch=False, model_ok=True),
    ]
    assert {s.type for s in samples} == {
        "turn_started",
        "thinking",
        "text_delta",
        "tool_started",
        "approval_required",
        "tool_result",
        "citations",
        "turn_done",
        "error",
        "crisis",
        "state",
    }
    for s in samples:
        back = events.CHAT_EVENT_ADAPTER.validate_json(s.model_dump_json())
        assert back == s
    with pytest.raises(ValidationError):
        events.CHAT_EVENT_ADAPTER.validate_python({"type": "nope"})


def test_client_messages() -> None:
    m = events.CLIENT_CHAT_ADAPTER.validate_python(
        {"type": "user_message", "conversation_id": "c", "text": "t", "client_msg_id": "1"}
    )
    assert isinstance(m, events.UserMessage)
    c = events.CLIENT_CHAT_ADAPTER.validate_python({"type": "cancel", "turn_id": str(uuid4())})
    assert isinstance(c, events.CancelMessage)


def test_ops_and_settings_defaults() -> None:
    card = ops.OpsCard(id="x", title="X", state="unavailable", reason="down", fetched_utc=1)
    assert ops.OpsSnapshot(cards=[card], generated_utc=1).cards[0].items == []
    s = settings.AppSettings()
    assert s.kill_switch is False and s.web_search_enabled is False
    assert s.sources["vitalis"].share_with_llm is False and s.sources["web"].enabled is False
    assert s.countdowns == []  # neutral default
    assert settings.AppSettings.model_validate_json(s.model_dump_json()) == s


def test_audio_format_frozen() -> None:
    f = voice.AudioFormat(sample_rate=16000)
    assert f.channels == 1
    with pytest.raises(ValidationError):
        voice.AudioFormat(sample_rate=16000, channels=2)


def test_fake_services_bundle_satisfies_protocols() -> None:
    bundle = fakes.fake_services()
    assert isinstance(bundle, services.Services)
    assert isinstance(bundle.assistant, services.AssistantService)
    assert isinstance(bundle.approvals, services.ApprovalService)
    assert isinstance(bundle.actions, services.ActionLog)
    assert isinstance(bundle.ops, services.OpsService)
    assert isinstance(bundle.memory, services.MemoryService)
    assert isinstance(bundle.ingest, services.IngestService)
    assert isinstance(bundle.settings, services.SettingsService)


def test_voice_fakes_satisfy_protocols() -> None:
    assert isinstance(fakes.FakeSTT(), voice.STTEngine)
    assert isinstance(fakes.FakeTTS(), voice.TTSEngine)
    assert isinstance(fakes.FakeVAD(), voice.VAD)
    assert isinstance(fakes.FakeAudioSource(), voice.AudioSource)
    assert isinstance(fakes.FakeAudioSink(), voice.AudioSink)
    assert isinstance(fakes.FakeNotifier(), voice.Notifier)
