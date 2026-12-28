# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
""" "What is 18 percent GST on 2.4 lakh rupees?" searched the web and found nothing;
"How many US dollars is one lakh rupees today?" never said the amount; "I want to be known for home robotics in five
years. What should this year look like?" got "Do you mean your tasks and plans ...?"."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from personal_assistant.adapters.web_search import WebResult
from personal_assistant.agent import manner, quickmath, websearch

NOW = datetime(2026, 12, 28, 11, 30, tzinfo=ZoneInfo("Asia/Kolkata"))


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("What is 18 percent GST on 2.4 lakh rupees?", "18% GST on ₹2,40,000 is ₹43,200, so ₹2,83,200 in all."),
        ("18% gst on 50,000", "18% GST on 50,000 is 9,000, so 59,000 in all."),
        ("what's 15% of 340", "15% of 340 is 51."),
        ("how much is a 10% tip on ₹1,850", "10% tip on ₹1,850 is ₹185, so ₹2,035 in all."),
        ("what is 7.5 percent of 1.2 crore", "7.5% of 1,20,00,000 is 9,00,000."),
        ("20 percent discount on 2500 rupees", "20% discount on ₹2,500 is ₹500, so ₹2,000 to pay."),
    ],
)  # fmt: skip
def test_percentages_are_computed(text, want):
    assert quickmath.reply(text, NOW) == want


@pytest.mark.parametrize(
    "text",
    [
        "what is 18 percent of my salary",
        "18% GST on 2.4 lakh and add a task to file it",
        "is 98% of oxygen normal",
        "give 5% of the company to Ravi",
        "10% of patients on 20 mg",
    ],
)
def test_other_sentences_with_a_percentage_keep_their_path(text):
    assert quickmath.reply(text, NOW) is None


def rate(text, i=1):
    return WebResult(title="INR to USD", url=f"https://x{i}.com", snippet=text, domain=f"x{i}.com")


@pytest.mark.parametrize(
    ("asked", "found", "want"),
    [
        ("How many US dollars is one lakh rupees today?", "1 INR = 0.0107696 USD as of Dec 27, 2026", "₹1,00,000 is about $1,077 at 1 USD = ₹92.85 [1]."),
        ("how much is 500 dollars in rupees", "1 USD = 92.85 INR", "$500 is about ₹46,425 at 1 USD = ₹92.85 [1]."),
        ("convert 2.5 lakh rupees to euros", "1 EUR = 108.40 INR today", "₹2,50,000 is about €2,306 at 1 EUR = ₹108.4 [1]."),
    ],
)  # fmt: skip
def test_an_amount_is_worked_out_from_the_rate_a_page_states(asked, found, want):
    assert websearch.exchange(asked, [rate(found)]) == want


@pytest.mark.parametrize(
    ("asked", "found"),
    [
        ("How many US dollars is one lakh rupees today?", "The rupee fell to 92 against the dollar"),
        ("How many US dollars is one lakh rupees today?", "1 EUR = 108.40 INR"),
        ("why is the dollar rising against the rupee", "1 USD = 92.85 INR"),
        ("How many US dollars is one lakh rupees today?", "1 INR = 0 USD"),
    ],
)
def test_no_stated_rate_no_amount(asked, found):
    assert websearch.exchange(asked, [rate(found)]) is None


def test_two_pages_that_disagree_widely_give_no_amount():
    got = [rate("1 USD = 92.85 INR"), rate("1 USD = 71.20 INR", 2)]
    assert websearch.exchange("how much is 500 dollars in rupees", got) is None


@pytest.mark.parametrize(
    "text",
    [
        "I want to be known for home robotics in five years. What should this year look like?",
        "What do I want to be remembered for?",
        "Where should I be in ten years?",
    ],
)
def test_ambition_is_a_question_about_a_life(text):
    assert manner.manner(text) == manner.LIFE


@pytest.mark.parametrize("text", ["What is due this week?", "which laptop is known for a good keyboard?"])
def test_work_and_shopping_are_not(text):
    assert manner.manner(text) != manner.LIFE
