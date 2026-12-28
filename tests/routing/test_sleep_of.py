"""Defect found by the real-Vitalis routing E2E: a sleep log proposal carried only `notes`; Vitalis's /log/sleep
requires `night_of`, refused it with a 303 error redirect, and the assistant reported "Logged sleep" while nothing was
saved. The proposal now names the night (last night unless the user says otherwise)."""

from datetime import date

from personal_assistant.agent import log_intent


def test_sleep_log_names_the_night_vitalis_requires():
    p = log_intent.propose_log("slept 6 hours last night", today=date(2026, 12, 23))
    assert isinstance(p, log_intent.LogProposal) and p.args["kind"] == "sleep"
    assert p.args["fields"]["night_of"] == "2026-12-22"


def test_sleep_log_today_word_still_means_last_night():
    p = log_intent.propose_log("log sleep 5 hours", today=date(2026, 12, 23))
    assert isinstance(p, log_intent.LogProposal) and p.args["fields"]["night_of"] == "2026-12-22"
