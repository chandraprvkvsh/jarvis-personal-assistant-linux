"""App settings contract. FROZEN. Owner: SCAFFOLD."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Appearance(BaseModel):
    theme: Literal["light", "dark", "auto", "high_contrast"] = "dark"  # the user's choice; a saved theme wins
    accent: str = "#3b6ea5"
    density: Literal["compact", "comfortable"] = "comfortable"
    text_size: Literal["small", "medium", "large"] = "medium"
    reduced_motion: bool = False


class VoiceSettings(BaseModel):
    mode: Literal["ptt", "handsfree"] = "ptt"
    voice: str = "af_heart"
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    barge_in: bool = False  # hands-free barge-in is opt-in
    wake_phrase: str | None = None
    stt_engine: str | None = None  # None = auto (voice/select.py)
    tts_engine: str | None = None


_HHMM = r"^(?:[01]\d|2[0-3]):[0-5]\d$|^$"


class AboutYou(BaseModel):
    """ADDITIVE: the user's own words about themselves, used to phrase answers. General category."""

    # patterns, not only lengths: these values are placed in model prompts, whoever writes the settings
    name: str = Field(default="", max_length=40, pattern=r"^[A-Za-z][A-Za-z .'-]{0,39}$|^$")
    timezone: str = Field(
        default="", max_length=64, pattern=r"^[A-Za-z_]{2,20}(?:/[A-Za-z_+-]{2,30}){0,2}$|^$"
    )
    wake_time: str = Field(default="", max_length=5, pattern=_HHMM)  # "HH:MM" or ""
    work_start: str = Field(default="", max_length=5, pattern=_HHMM)
    work_end: str = Field(default="", max_length=5, pattern=_HHMM)
    units: Literal["", "metric", "imperial"] = ""


class SourcePolicy(BaseModel):
    enabled: bool = True
    share_with_llm: bool = True


class Countdown(BaseModel):
    label: str
    date: str  # ISO date, counted in the user's time zone


def _default_sources() -> dict[str, SourcePolicy]:
    # Seeded.
    return {
        "momentum": SourcePolicy(enabled=True, share_with_llm=True),
        "business_hub": SourcePolicy(enabled=True, share_with_llm=True),
        "focus_shield": SourcePolicy(enabled=True, share_with_llm=True),
        "notes": SourcePolicy(enabled=True, share_with_llm=True),
        "vitalis": SourcePolicy(enabled=True, share_with_llm=False),
        "wellbeing": SourcePolicy(enabled=True, share_with_llm=False),
        "daybook": SourcePolicy(enabled=True, share_with_llm=False),  # raw entries never reach a model
        "web": SourcePolicy(enabled=False, share_with_llm=False),
        "desktop": SourcePolicy(enabled=False, share_with_llm=False),
    }


class AppSettings(BaseModel):
    appearance: Appearance = Field(default_factory=Appearance)
    voice: VoiceSettings = Field(default_factory=VoiceSettings)
    sources: dict[str, SourcePolicy] = Field(default_factory=_default_sources)
    countdowns: list[Countdown] = Field(default_factory=list)  # neutral: none until the user adds one
    kill_switch: bool = False
    voice_retention_days: int = Field(
        default=30, ge=0, le=3650
    )  # ADDITIVE: spoken conversations older than this are purged; 0 keeps all
    web_search_enabled: bool = False
    # ADDITIVE: the SearXNG address; "" = the default from ports.py (127.0.0.1:28888, PA_PORT_SEARXNG). Local only: checked
    # with the model-URL policy (loopback, private LAN, .lan/.local names), never a public host.
    web_search_url: str = ""
    ui_layout: dict[str, list[str]] = Field(
        default_factory=dict
    )  # ADDITIVE: per-page widget order, written by the UI
    about: AboutYou = Field(default_factory=AboutYou)  # ADDITIVE: name, hours, units for answers
