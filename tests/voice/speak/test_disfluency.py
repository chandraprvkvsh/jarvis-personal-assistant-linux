"""Spoken-language repair (stage V1c): fillers, stutters, self-corrections, clock times said as words, Hinglish and 'gym'."""

import pytest

from personal_assistant.agent.router import Match, route
from personal_assistant.voice.speak.disfluency import (
    apply_corrections,
    clean_transcript,
    normalise_clock,
    strip_fillers,
)


@pytest.mark.parametrize(
    "heard,want",
    [
        ("Um, remind me to. Uh, call Priya tomorrow.", "Remind me to call Priya tomorrow."),
        ("Umm, what's, what's on today?", "What's on today?"),
        ("Add a, a task to call Sharma", "Add a task to call Sharma"),
        ("Err, add a task to um, send the invoice", "Add a task to send the invoice"),
        (
            "hmm, remember that, um, I prefer meetings after 2 pm",
            "remember that I prefer meetings after 2 pm",
        ),
        ("Log, uh, 30 minutes of, um, social media.", "Log 30 minutes of social media."),
        (
            "Add an umbrella to the list",
            "Add an umbrella to the list",
        ),  # a word that only starts with um is not a filler
        ("Call Herman about the error", "Call Herman about the error"),
    ],
)
def test_strip_fillers(heard, want):
    assert strip_fillers(heard) == want


@pytest.mark.parametrize(
    "heard,want",
    [
        ("Add a task to call Rahul, no wait, call Priya.", "Add a task to call Priya."),
        ("Log 30 minutes of social media, I mean 45.", "Log 45 minutes of social media."),
        ("Gym for an hour, no 45 minutes.", "Gym for 45 minutes."),
        ("Snooze my reminder for an hour. Scratch that. Ten minutes.", "Snooze my reminder for Ten minutes."),
        ("Add a task to email Meera on Tuesday, no Thursday.", "Add a task to email Meera on Thursday."),
        (
            "Remind me to send the deck tomorrow, sorry, day after tomorrow.",
            "Remind me to send the deck day after tomorrow.",
        ),
        ("Log 20 minutes of YouTube, sorry, 25.", "Log 25 minutes of YouTube."),
        ("Log gym 40 minutes. Sorry. 45.", "Log gym 45 minutes."),
        # nothing to repair: left alone
        ("No, add a task", "No, add a task"),
        ("I have a meeting, sorry about that", "I have a meeting, sorry about that"),
        (
            "Add a task to call Rahul about the actual contract",
            "Add a task to call Rahul about the actual contract",
        ),
        ("Log 45 minutes of YouTube", "Log 45 minutes of YouTube"),
    ],
)
def test_apply_corrections(heard, want):
    assert apply_corrections(heard) == want


@pytest.mark.parametrize(
    "heard,want",
    [
        ("Remind me at half past four to drink water", "Remind me at 4:30 to drink water"),
        ("Set a reminder for quarter to 6 p.m. to leave", "Set a reminder for 5:45 pm to leave"),
        ("Remind me at a quarter past nine am", "Remind me at 9:15 am"),
        (
            "remind me tomorrow at 7.15 in the morning to take the cab",
            "remind me tomorrow at 7:15 am to take the cab",
        ),
        ("Remind me at four thirty pm to call Priya", "Remind me at 4:30 pm to call Priya"),
        ("Remind me tomorrow at nine o'clock to call", "Remind me tomorrow at 9:00 to call"),
        ("at seven fifteen in the evening", "at 7:15 pm"),
        # not times: untouched
        ("Remember I prefer meetings after 2 pm", "Remember I prefer meetings after 2 pm"),
        ("Log 45 minutes of YouTube", "Log 45 minutes of YouTube"),
        ("Remind me at 4:30 pm", "Remind me at 4:30 pm"),
        ("I read 10 30 pages", "I read 10 30 pages"),
    ],
)
def test_normalise_clock(heard, want):
    assert normalise_clock(heard) == want


def test_clean_transcript_end_to_end_and_idempotent():
    heard = "Um, remind me to. Uh, call Priya tomorrow."
    assert clean_transcript(heard) == "Remind me to call Priya tomorrow."
    assert clean_transcript(clean_transcript(heard)) == clean_transcript(heard)
    assert clean_transcript("Um, kal ke liye task add karo, call the CA").startswith(
        "tomorrow"
    )  # the Hinglish fix still applies after fillers


@pytest.mark.parametrize(
    "heard,want",
    [
        ("Jim, an hour and a half", "gym, an hour and a half"),
        ("Jim for an hour", "gym for an hour"),
        ("Log on. Jim 40 minutes", "Log on. gym 40 minutes"),
        ("I did Jim 45 minutes", "I did gym 45 minutes"),
        ("Call Jim for an hour tomorrow", "Call Jim for an hour tomorrow"),  # the name stays a name
    ],
)
def test_jim_is_gym_only_in_a_log_context(heard, want):
    from personal_assistant.voice.speak.hotwords import correct_transcript

    assert correct_transcript(heard) == want


def test_cleaned_speech_reaches_the_fast_path():
    m = route(clean_transcript("Um, remind me to. Uh, call Priya tomorrow."))
    assert isinstance(m, Match) and m.tool == "momentum.add_task" and m.args["title"].lower() == "call priya"
    m = route(clean_transcript("Umm, what's, what's on today"))
    assert isinstance(m, Match) and m.tool == "ops.snapshot"
    m = route(clean_transcript("Log, uh, 30 minutes of, um, social media"))
    assert isinstance(m, Match) and m.tool == "focus_shield.log_distraction" and m.args["minutes"] == 30
    m = route(clean_transcript("Uh, gym, um, 45 minutes"))
    assert isinstance(m, Match) and m.args == {"kind": "gym", "minutes": 45}


@pytest.mark.parametrize(
    "heard,want",
    [
        ("Aaj Jim Ho Gaya, 45 minutes", "Aaj gym Ho Gaya, 45 minutes"),
        ("Task in.", "tasks"),
        ("Tasks in", "tasks"),
        ("Add a task in the morning", "Add a task in the morning"),
    ],
)
def test_more_measured_mishearings(heard, want):
    from personal_assistant.voice.speak.hotwords import correct_transcript

    assert correct_transcript(heard) == want


def test_article_before_a_number_is_dropped():
    assert strip_fillers("Log a 30 minutes of social media.") == "Log 30 minutes of social media."
    assert strip_fillers("Add a 2 pm meeting") == "Add a 2 pm meeting"  # only before "<n> minutes/hours"
    assert strip_fillers("Add a 30 minute call") == "Add a 30 minute call"


def test_correction_that_leaves_a_doubled_word_and_ugh():
    heard = "Um, remind me to. Ugh. Call Priya tomorrow at no wait day after tomorrow at 4.30 p.m."
    assert clean_transcript(heard) == "Remind me to Call Priya day after tomorrow at 4:30 pm"


@pytest.mark.parametrize(
    "heard,want",
    [
        ("Add a task to send the contract Kalki liye", "Add a task to send the contract tomorrow"),
        ("Tomorrow, Kiliay, add a task called Tiweri Sahab.", "Tomorrow, add a task called Tiweri Sahab."),
        ("Add a task to call Priya tomorrow ke liye", "Add a task to call Priya tomorrow"),
        (
            "Add a task to book the kalki movie",
            "Add a task to book the kalki movie",
        ),  # a film is not "kal ke liye"
    ],
)
def test_hinglish_kal_ke_liye_anywhere(heard, want):
    from personal_assistant.voice.speak.hotwords import correct_transcript

    assert correct_transcript(heard) == want
