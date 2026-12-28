"""ChatEvent union for /ws/chat and /ws/voice. FROZEN. Owner: SCAFFOLD."""

from __future__ import annotations

from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field, TypeAdapter

from personal_assistant.contracts.tools import ActionRecord


class CrisisCard(BaseModel):
    """Fixed crisis card. Fields are a scaffold assumption; the plan gives no shape."""

    title: str
    body: str
    lines: list[str] = Field(default_factory=list)
    link: str | None = None


class TurnStarted(BaseModel):
    type: Literal["turn_started"] = "turn_started"
    turn_id: UUID


class Thinking(BaseModel):
    type: Literal["thinking"] = "thinking"
    turn_id: UUID
    elapsed_s: float
    queued: bool = False
    # "advice": a voice ADVISE turn's advice call is starting. The voice session may say its fixed, cached line ("Let me
    # look at that."); no text travels here, and screens ignore it ("Advice, first word").
    # "slow" (ADDITIVE): a tool call expected to take more than ~3 s (Wellbeing, web search) is running;
    # `note` is the fixed acknowledgement to say or show ("Let me think about that with Wellbeing: one moment."). "still":
    # the one later line for the same call ("Still with you: ..."). Neither carries any of the user's or an app's text.
    phase: Literal["advice", "slow", "still"] | None = None
    note: str | None = None


class TextDelta(BaseModel):
    type: Literal["text_delta"] = "text_delta"
    turn_id: UUID
    text: str


class ToolStarted(BaseModel):
    type: Literal["tool_started"] = "tool_started"
    action: ActionRecord


class ApprovalRequired(BaseModel):
    type: Literal["approval_required"] = "approval_required"
    action: ActionRecord


class ToolResultEvent(BaseModel):
    type: Literal["tool_result"] = "tool_result"
    action_id: UUID
    ok: bool
    summary: str
    link: str | None = None


class TurnDone(BaseModel):
    type: Literal["turn_done"] = "turn_done"
    turn_id: UUID
    message_id: int
    # ADDITIVE: the answer was built from the user's own details (the advice pack, a health, relationship
    # or unclassified item). With guests present the voice never reads such an answer out.
    private: bool = False


class ErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    code: str
    message: str
    retryable: bool = False


class Crisis(BaseModel):
    type: Literal["crisis"] = "crisis"
    card: CrisisCard
    # ADDITIVE (agent/crisis_late.py): the second look's verdict came after the answer was released. `late`
    # cards follow an answer that was already shown or spoken; `not_reviewed` are the message ids of that answer (the
    # page labels them); `note_id` is the card's own note row. All three keep their defaults on every other card.
    late: bool = False
    not_reviewed: list[int] = Field(default_factory=list)
    note_id: int | None = None
    # ADDITIVE: the turn a late card is about. For reading only: a card is shown whatever this says.
    for_turn: UUID | None = None


class Citation(BaseModel):
    """ADDITIVE (functions slice 3): one note passage that informed the answer (source chip)."""

    chunk_id: int
    doc: str
    heading: str | None = None
    snippet: str
    source: str  # the ingest folder or "quick notes"


class Citations(BaseModel):
    """ADDITIVE (functions slice 3): sent once per turn, before turn_done, when notes were used."""

    type: Literal["citations"] = "citations"
    turn_id: UUID
    items: list[Citation]


class State(BaseModel):
    type: Literal["state"] = "state"
    kill_switch: bool
    model_ok: bool


ChatEvent = Annotated[
    TurnStarted
    | Thinking
    | TextDelta
    | ToolStarted
    | ApprovalRequired
    | ToolResultEvent
    | TurnDone
    | ErrorEvent
    | Crisis
    | Citations
    | State,
    Field(discriminator="type"),
]
CHAT_EVENT_ADAPTER: TypeAdapter[ChatEvent] = TypeAdapter(ChatEvent)


class UserMessage(BaseModel):
    """Client to server over /ws/chat."""

    type: Literal["user_message"] = "user_message"
    conversation_id: str
    text: str
    client_msg_id: str


class CancelMessage(BaseModel):
    """Client to server over /ws/chat."""

    type: Literal["cancel"] = "cancel"
    turn_id: UUID


ClientChatMessage = Annotated[UserMessage | CancelMessage, Field(discriminator="type")]
CLIENT_CHAT_ADAPTER: TypeAdapter[ClientChatMessage] = TypeAdapter(ClientChatMessage)
