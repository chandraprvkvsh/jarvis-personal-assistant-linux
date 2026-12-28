"""W6 advice/follow-up gaps: a crisis or password hold survives later tags; follow-up reasons stay bounded.
Synthetic secrets only."""

import json

import pytest

from personal_assistant.agent import crisis_history as ch
from personal_assistant.agent.followups import _last_said
from personal_assistant.voice.conversation.followup import KEEP_REASONS, FollowupWindow
from personal_assistant.voice.conversation.settings import ConversationSettings

from .helpers import FakeModel, make_runtime


def _row(rt, text, cats):
    a = rt.assistant
    a._ensure_conv("c", "t")
    mid = a._save("c", "user", text, source="text")
    a.conn.execute("UPDATE messages SET categories=? WHERE id=?", (cats, mid))
    return mid


def _cats(rt, mid):
    return rt.assistant.conn.execute("SELECT categories FROM messages WHERE id=?", (mid,)).fetchone()[0]


@pytest.mark.parametrize("hold", [ch.SECRET_CATS, ch.CRISIS_CATS])
@pytest.mark.parametrize("later", [["general"], ["secret", "private_note"], ["crisis", "health"]])
def test_a_hold_is_not_replaced_by_a_later_tag(tmp_path, hold, later):
    rt = make_runtime(tmp_path, FakeModel())
    mid = _row(rt, "sunshine", hold)
    rt.assistant._tag(mid, later)
    want = ch.CRISIS_CATS if hold == ch.CRISIS_CATS or "crisis" in later else ch.SECRET_CATS
    assert _cats(rt, mid) == want
    assert rt.assistant._history("c") == []


def test_ordinary_tags_are_still_replaced(tmp_path):
    rt = make_runtime(tmp_path, FakeModel())
    mid = _row(rt, "hello", json.dumps(["health"]))
    rt.assistant._tag(mid, ["general"])
    assert _cats(rt, mid) == '["general"]'


def test_a_secret_among_other_tags_is_held(tmp_path):
    rt = make_runtime(tmp_path, FakeModel())
    mid = _row(rt, "sunshine", json.dumps(["general", "secret"]))
    _row(rt, "hello", json.dumps(["general"]))
    assert _last_said(rt.assistant, "c", mid + 1) is None
    assert ch.held_secrets(rt.assistant.conn.execute("SELECT content, categories FROM messages")) == [
        "sunshine"
    ]


def test_followup_reasons_are_bounded():
    w = FollowupWindow(ConversationSettings(followup_s=6), lambda: 0.0)
    for _ in range(KEEP_REASONS + 50):
        w.judge("hello", started_at=0.0, segment_s=1.0, echo_safe=True)
    w._no("newest")
    assert len(w.rejected) == KEEP_REASONS and w.rejected[-1] == "newest"
