# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
import pytest

from personal_assistant.announce.grammar import Intent, parse


@pytest.mark.parametrize("t", ["stop", "Okay.", "got it", "Done!", "ok", "thanks"])
def test_ack(t):
    assert parse(t) == Intent("ack")


@pytest.mark.parametrize(
    ("t", "opt"),
    [("snooze", "10m"), ("snooze 10 minutes", "10m"), ("snooze an hour", "1h"), ("Snooze for an hour", "1h"),
     ("snooze till evening", "evening"), ("snooze it", "10m"), ("snooze until tomorrow", "tomorrow")],
)  # fmt: skip
def test_snooze(t, opt):
    assert parse(t) == Intent("snooze", opt)


def test_spoken_number_words():
    assert parse("snooze ten minutes") == Intent("snooze", "10m")
    assert parse("snooze forty five minutes") == Intent("snooze", "1h")
    assert parse("quiet for thirty minutes") == Intent("quiet", "30")


def test_snooze_unparseable_falls_through():
    assert parse("snooze banana") is None


def test_later_more_not_today():
    assert parse("later") == Intent("later")
    assert parse("more") == Intent("more")
    assert parse("say more") == Intent("more")
    assert parse("not today") == Intent("not_today")


def test_quiet_for_an_hour_and_limits():
    assert parse("quiet for an hour") == Intent("quiet", "60")
    assert parse("be quiet for 30 minutes") == Intent("quiet", "30")
    assert parse("quiet for 9 hours") is None


def test_privacy_mode():
    assert parse("privacy mode") == Intent("privacy_on")
    assert parse("privacy mode on") == Intent("privacy_on")
    assert parse("turn off privacy mode") == Intent("privacy_off")
    assert Intent("privacy_on").is_global and not Intent("ack").is_global


def test_yes_no_only_when_a_suggestion_is_pending():
    assert parse("yes") is None
    assert parse("yes", suggestion=True) == Intent("yes")
    assert parse("no thanks", suggestion=True) == Intent("no")
    assert parse("Yeah, sure", suggestion=True) is None  # whole utterance only


@pytest.mark.parametrize(
    "t",
    [
        "I will do it later today then",
        "what is the weather",
        "okay so what is next",
        "",
        "x" * 80,
        "stop the music in an hour",
    ],
)
def test_ordinary_sentences_are_not_swallowed(t):
    assert parse(t, suggestion=True) is None


def test_global_commands_work_outside_a_window():
    assert parse("privacy mode", window=False) == Intent("privacy_on")
    assert parse("quiet for an hour", window=False) == Intent("quiet", "60")
    assert parse("done", window=False) is None
