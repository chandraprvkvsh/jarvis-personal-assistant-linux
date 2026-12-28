"""Conversation rules: closings, local commands, ack rotation, reply invitations, the follow-up window and its
TV guard, prosody helpers, proactive etiquette and the user lexicon. Pure functions, no audio."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from personal_assistant.voice.conversation import commands, phrases, proactive, prosody
from personal_assistant.voice.conversation.addressed import addressed
from personal_assistant.voice.conversation.controller import Conversation, Timeline
from personal_assistant.voice.conversation.followup import FollowupWindow
from personal_assistant.voice.conversation.settings import ConversationSettings


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


# ---------------------------------------------------------------------------------------------------- closings
@pytest.mark.parametrize(
    "text",
    [
        "thanks", "Thank you.", "thanks, that's all", "That's all.", "that's it for now", "ok bye", "bye Jarvis",
        "goodbye", "no thanks", "nothing else", "I'm done, thanks", "stop", "Okay, that's everything.",
        "bas", "bas itna hi", "theek hai bas", "ok shukriya", "shukriya", "dhanyavaad", "ho gaya", "chalo bye",
        "aur kuch nahi", "nahi bas",
    ],
)  # fmt: skip
def test_closing_en_hinglish(text: str) -> None:
    assert phrases.is_closing(text)


@pytest.mark.parametrize(
    "text",
    [
        "thanks, now add milk to my list", "that's all the tasks for today?", "remind me to say thanks to Ravi",
        "stop the timer at five", "bas stop number kitna hai", "what's next", "", "thanks for adding the call with Meera tomorrow",
    ],
)  # fmt: skip
def test_not_closing(text: str) -> None:
    assert not phrases.is_closing(text)


# ---------------------------------------------------------------------------------------------------- commands
@pytest.mark.parametrize(
    ("text", "name"),
    [
        ("stop", "stop"), ("Stop talking.", "stop"), ("wait", "wait"), ("hold on", "wait"), ("ruko", "wait"),
        ("repeat that", "repeat"), ("what did you just say?", "repeat"), ("dobara bolo", "repeat"),
        ("shorter", "shorter"), ("keep it short", "shorter"), ("louder please", "louder"), ("speak up", "louder"),
        ("quieter", "quieter"), ("too loud", "quieter"), ("faster", "faster"), ("speed up a bit", "faster"),
        ("slower", "slower"), ("slow down", "slower"), ("skip", "skip"), ("skip that", "skip"),
        ("you were saying?", "resume"), ("go on", "resume"), ("haan bolo", "resume"), ("Jarvis, continue", "resume"),
    ],
)  # fmt: skip
def test_local_commands(text: str, name: str) -> None:
    cmd = commands.parse(text)
    assert cmd is not None and cmd.name == name


@pytest.mark.parametrize(
    "text",
    [
        "stop the gym reminder",
        "repeat my last task tomorrow",
        "skip the standup on friday",
        "go on a walk at six",
    ],
)
def test_longer_requests_are_not_local(text: str) -> None:
    assert commands.parse(text) is None


def test_speed_and_volume_are_clamped() -> None:
    assert commands.step_speed(1.0, "faster") == 1.1 and commands.step_speed(1.4, "faster") == 1.4
    assert commands.step_speed(0.7, "slower") == 0.7
    assert commands.step_volume(1.0, "louder") == 1.25 and commands.step_volume(0.3, "quieter") == 0.3


def test_ack_rotation_varied_starts_with_one_moment() -> None:
    conv = Conversation(ConversationSettings(), clock=Clock())
    got = [conv.acks.next() for _ in range(10)]
    assert got[0] == "One moment."
    assert all(a != b for a, b in zip(got, got[1:], strict=False))
    assert set(got) == set(phrases.ACK_POOL)
    assert {"Mm-hm.", "On it.", "One moment."} <= set(phrases.ACK_POOL)


def test_invites_reply() -> None:
    assert phrases.invites_reply(["I can move it.", "Which day works?"])
    assert phrases.invites_reply(["Added."], approval=True)
    assert not phrases.invites_reply(["Added the task.", "It is due Friday."])
    assert not phrases.invites_reply([])


# ---------------------------------------------------------------------------------------------------- window
def test_window_rolls_over_once_then_ends() -> None:
    c = Clock()
    w = FollowupWindow(ConversationSettings(followup_s=6, idle_windows=2), c)
    assert w.open(100.0, "question")
    c.t = 106.3
    assert w.tick() is None  # opened at 100.4 (hold), still open
    c.t = 106.5
    assert w.tick() == "reopened"
    c.t = 112.5
    assert w.tick() == "ended" and not w.active


def test_window_off_when_zero() -> None:
    w = FollowupWindow(ConversationSettings(followup_s=0), Clock())
    assert not w.open(100.0, "question")
    assert not w.judge("and tomorrow?", started_at=100.5, segment_s=1.0, echo_safe=True).accepted


def test_judge_guards() -> None:
    c = Clock()
    w = FollowupWindow(ConversationSettings(), c)
    w.open(100.0, "question")
    assert (
        w.judge("what about tomorrow", started_at=101.0, segment_s=1.2, echo_safe=False).reason
        == "echo_unsafe"
    )
    assert (
        w.judge("what about tomorrow", started_at=99.5, segment_s=1.2, echo_safe=True).reason
        == "started_before_window"
    )
    assert (
        w.judge("what about tomorrow", started_at=101.0, segment_s=14.0, echo_safe=True).reason == "too_long"
    )
    d = w.judge("what about tomorrow", started_at=101.0, segment_s=1.2, echo_safe=True)
    assert d.accepted and d.reason == "opener"
    # one line of TV ends the session: the next plausible line needs the wake phrase again
    assert (
        w.judge(
            "In other news, the markets fell sharply today.", started_at=102.0, segment_s=2.0, echo_safe=True
        ).reason
        == "broadcast"
    )
    assert not w.active
    assert w.judge("and tomorrow?", started_at=102.5, segment_s=1.0, echo_safe=True).reason == "closed"


OWNER_FOLLOWUPS = [
    "and tomorrow?", "what about Friday", "yes", "no, make it ten", "move it to 4 pm", "snooze it", "done", "add milk too",
    "how long will that take", "can you push the gym to evening", "also remind me to call Meera", "thanks, that's all",
    "at 6", "tomorrow morning", "the second one", "what's after that", "delete that one", "louder", "go on",
    "haan, kal subah", "aur kal ka kya", "kitne tasks bache hai", "make it shorter", "who is it with", "is that today",
    "okay do it", "not now", "repeat that", "read the first one", "should I skip it", "why", "you were saying?",
    "put it on Monday", "rename it to investor call", "mark it done", "what time is the call", "and the deadline?",
    "plan it for after lunch", "bilkul", "nahi, Friday", "then add a reminder", "ok great, bye",
]  # fmt: skip
TV_LINES = [
    "In other news, the markets fell sharply today.", "Stay tuned, we'll be right back after the break.",
    "Ladies and gentlemen, please welcome our next guest.", "The prime minister said the policy will change.",
    "He said he would never come back to this town.", "She told the police she saw nothing.",
    "This episode is brought to you by our sponsors.", "Previously on the show, the team lost the final.",
    "Officials said the bridge will reopen next month.", "Don't forget to like and subscribe.",
    "The weather forecast calls for heavy rain in Mumbai.", "Breaking news from the capital this evening.",
    "They said that the deal was already done.", "Welcome back to the show, everyone.",
    "The company has reported record profits this quarter.", "His mother was waiting at the station all night long.",
    "According to police, the suspect fled on foot.", "The team played brilliantly in the second half of the match.",
    "Our guest tonight is a famous chef from Delhi.", "The box office numbers are out for the weekend.",
    "Their new album drops on Friday at midnight.", "The minister has denied all the allegations made against him.",
    "Reporting live from the stadium, the crowd is going wild.", "After the break, we look at the new phones.",
    "The market closed higher on strong bank stocks.", "This just in, a fire has broken out downtown.",
    "Season two picks up right where the story left off.", "The man walked slowly towards the old house by the river.",
    "Viewers have been calling in all night with their questions.", "The police said the road will stay closed until morning.",
]  # fmt: skip


def test_addressed_corpus() -> None:
    owner_ok = [t for t in OWNER_FOLLOWUPS if addressed(t)[0]]
    tv_ok = [t for t in TV_LINES if addressed(t)[0]]
    # measured on this corpus: every owner follow-up accepted, no TV line accepted
    assert len(owner_ok) == len(OWNER_FOLLOWUPS), sorted(set(OWNER_FOLLOWUPS) - set(owner_ok))
    assert tv_ok == []


# ---------------------------------------------------------------------------------------------------- controller
def test_local_actions_and_interruption_memory() -> None:
    c = Clock()
    conv = Conversation(ConversationSettings(), clock=c)
    tl = conv.new_timeline()
    tl.add("First sentence.", 1.0, 100.0)
    tl.add("Second sentence.", 1.0, 100.0)
    tl.add("Third sentence.", 1.0, 100.0)
    conv.remember_cut(101.4)  # mid second sentence
    assert conv.interrupted == ["Second sentence.", "Third sentence."]
    act = conv.local("you were saying?", base_speed=1.0, speaking=False)
    assert act is not None and act.say == ["Second sentence.", "Third sentence."]
    assert conv.local("go on", base_speed=1.0, speaking=False).say == [phrases.NOTHING_INTERRUPTED]  # type: ignore[union-attr]
    conv.remember_cut(100.2)
    assert conv.local("skip", base_speed=1.0, speaking=False).say == ["Second sentence.", "Third sentence."]  # type: ignore[union-attr]
    louder = conv.local("louder", base_speed=1.0, speaking=False)
    assert louder is not None and louder.say == ["Louder."] and conv.volume == 1.25
    assert conv.local("faster", base_speed=1.0, speaking=False).say == ["Okay, a little faster."]  # type: ignore[union-attr]
    assert conv.speed(1.0) == 1.1
    bye = conv.local("thanks, that's all", base_speed=1.0, speaking=False)
    assert bye is not None and bye.end_session and bye.say[0] in phrases.SIGN_OFFS
    assert conv.local("add milk", base_speed=1.0, speaking=False) is None


def test_anything_else_policy() -> None:
    conv = Conversation(ConversationSettings(anything_else="after_actions"), clock=Clock())
    assert conv.after_answer(["Added."], approval=False, changed=True) == [phrases.ANYTHING_ELSE]
    assert conv.after_answer(["Added."], approval=False, changed=True) == []  # once per session
    assert conv.after_answer(["You have three tasks."], approval=False, changed=False) == []
    assert conv.after_answer(["Which one?"], approval=False, changed=True) == []  # already a question
    never = Conversation(ConversationSettings(anything_else="never"), clock=Clock())
    assert never.after_answer(["Added."], approval=False, changed=True) == []


def test_not_caught_counts_then_suggests_typing() -> None:
    conv = Conversation(ConversationSettings(max_not_caught=2), clock=Clock())
    assert [conv.missed(), conv.missed(), conv.missed()] == [
        phrases.NOT_CAUGHT,
        phrases.NOT_CAUGHT,
        phrases.NOT_CAUGHT_TYPE,
    ]
    conv.understood()
    assert conv.missed() == phrases.NOT_CAUGHT


def test_timeline_remaining_empty_when_done() -> None:
    tl = Timeline()
    tl.add("One.", 0.5, 10.0)
    assert tl.remaining(11.0) == [] and tl.end == 10.5


# ---------------------------------------------------------------------------------------------------- prosody
def test_gain_pause_and_mix() -> None:
    x = np.full(100, 0.5, dtype=np.float32)
    assert np.all(np.abs(prosody.apply_gain(x, 2.0)) <= 1.0)
    assert prosody.apply_gain(x, 1.0) is x
    assert prosody.with_pause(x, 24000, 120).shape[0] == 100 + 2880
    assert prosody.parse_mix("af_heart*0.8+af_bella*0.2") == [
        ("af_heart", 0.8),
        ("af_bella", pytest.approx(0.2)),
    ]
    assert prosody.parse_mix("am_adam*1") is None  # only the allowed female voices
    assert prosody.parse_mix("af_heart*0.8;rm -rf") is None and prosody.parse_mix(None) is None


# ---------------------------------------------------------------------------------------------------- proactive
def test_speak_first_only_reminders_and_briefings() -> None:
    assert proactive.may_speak_first("reminder.due") and proactive.may_speak_first("briefing.spoken")
    assert proactive.may_speak_first("safety.alert")
    for k in (
        "pace.gym",
        "pace.outreach",
        "focus.limit",
        "suggest.tomorrow",
        "health.nudge",
        "wellbeing.nudge",
    ):
        assert not proactive.may_speak_first(k)
    assert proactive.with_prompt("Call Ravi is due now.", "reminder.due").endswith("Snooze or done?")
    assert proactive.with_prompt("Call Ravi. Say more, snooze, or done.", "reminder.due").endswith(
        "snooze, or done."
    )

    class S:
        client_caps = {"dictating": True}

    assert proactive.dictating(S())


# ---------------------------------------------------------------------------------------------------- lexicon
def test_owner_lexicon_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from personal_assistant.voice.conversation import lexicon
    from personal_assistant.voice.speak.normalise import normalise_for_speech

    cfg = tmp_path / "cfg"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg))
    p = lexicon.owner_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text('[entries]\n"Asha" = "Ah-sha"\n"Bad" = "Bad again"\n"x$y" = "no"\n', encoding="utf-8")
    os.chmod(p, 0o600)
    assert lexicon.owner_entries() == {"Asha": "Ah-sha"}  # self-containing and unsafe keys are dropped
    lexicon.reload()
    try:
        assert "Ah-sha" in normalise_for_speech("Asha has two calls.", today=None)
        assert "Kwen" in normalise_for_speech("Qwen is up.", today=None)
        assert "teek hai" in normalise_for_speech("Theek hai, done.", today=None)
    finally:
        p.unlink()
        lexicon.reload()
    assert "Asha" in normalise_for_speech("Asha has two calls.", today=None)


def test_owner_lexicon_refuses_group_writable(tmp_path: Path) -> None:
    from personal_assistant.voice.conversation import lexicon

    p = tmp_path / "lexicon.toml"
    p.write_text('[entries]\n"Asha" = "Ah-sha"\n', encoding="utf-8")
    os.chmod(p, 0o666)
    assert lexicon.owner_entries(p) == {}
    os.chmod(p, 0o600)
    link = tmp_path / "link.toml"
    link.symlink_to(p)
    assert lexicon.owner_entries(link) == {}


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("ETA approx 5 min w.r.t. the PR, FYI.", "E T A approximately five minutes with respect to the P R, for your information."),
        ("Pay INR 2,50,000 by Friday.", "two lakh fifty thousand rupees"),
        ("Revenue hit 3 crore.", "three crore"),
        ("Call Dr. Rao at 9am.", "Doctor Rao at nine A M"),
    ],
)  # fmt: skip
def test_spoken_numbers_and_abbreviations(text: str, want: str) -> None:
    from personal_assistant.voice.speak.normalise import normalise_for_speech

    assert want in normalise_for_speech(text, today=None)


def test_on_tomorrow_reads_naturally() -> None:
    from datetime import date, timedelta

    from personal_assistant.voice.speak.normalise import normalise_for_speech

    today = date(2026, 12, 23)
    out = normalise_for_speech(f"Qwen answered at 14:30 on {today + timedelta(days=1)}.", today=today)
    assert "on tomorrow" not in out and "tomorrow" in out


def test_session_memory_bridge_is_a_safe_stub() -> None:
    from personal_assistant.voice.conversation.context import awaiting_answer

    class Wrapped:
        _inner = object()

    assert (
        awaiting_answer(Wrapped(), "voice-2026-12-23") is False
    )  # no assist module on this branch: never opens


def test_without_settings_the_session_behaves_as_before() -> None:
    conv = Conversation(clock=Clock())
    assert not conv.enabled and not conv.window.enabled
    assert (
        conv.local("stop", base_speed=1.0, speaking=True) is None
        and conv.after_answer([], approval=False, changed=True) == []
    )


def test_relative_days_drop_on_only_for_converted_dates() -> None:
    from datetime import date

    from personal_assistant.voice.speak.normalise import normalise_for_speech

    assert (
        "what is on today"
        in normalise_for_speech("Ask me what is on today.", today=date(2026, 12, 23)).lower()
    )


@pytest.mark.parametrize(
    "heard", ["by", "Theek Hi Bass", "chukria", "chakria", "Shakria.", "Shockria.", "bas, shukriya"]
)
def test_closings_as_an_english_stt_writes_them(heard: str) -> None:
    assert phrases.is_closing(heard)  # measured in scripts/convo_e2e.py (base.en, Kokoro voices)


@pytest.mark.parametrize("line", ["by Friday", "bass guitar lessons", "add a task by friday", "theek hai"])
def test_near_closings_are_not_closings(line: str) -> None:
    assert not phrases.is_closing(line)
