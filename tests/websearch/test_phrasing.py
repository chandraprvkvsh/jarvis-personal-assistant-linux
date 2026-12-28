# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Search and weather phrasings, English, Hinglish and noisy, with and without a colon.

The acceptance rerun on 557dc0e typed `search the web: what is the GST registration threshold ...` (d1.17) and
`search the web: weather in Bengaluru this evening` (d7.18): no trigger matched because every pattern wanted a space
right after "web", so the turn went to the planner, which has no web tool and said "I can't browse the web".

Each row: what the user says -> the exact query that leaves the machine, whether it is a weather question, and (for
weather) the place Open-Meteo is asked about ("" = the user's home city)."""

from __future__ import annotations

import pytest

from personal_assistant.adapters import open_sources
from personal_assistant.agent import websearch as ws

S = None  # not a weather question

# (text, query, place or S)
PHRASES: list[tuple[str, str, str | None]] = [
    # the two acceptance failures
    ("search the web: what is the GST registration threshold for services in India?",
     "what is the GST registration threshold for services in India", S),
    ("search the web: weather in Bengaluru this evening", "weather in Bengaluru this evening", "Bengaluru"),
    # separators after the trigger
    ("Search the web - best CRM for early-stage startups", "best CRM for early-stage startups", S),
    ("search the web, who is the RBI governor", "who is the RBI governor", S),
    ("search online: Zerodha brokerage charges", "Zerodha brokerage charges", S),
    ("search the internet: latest iPhone price in India", "latest iPhone price in India", S),
    ("web search: rust vs go performance", "rust vs go performance", S),
    ("google: Delhi to Jaipur distance", "Delhi to Jaipur distance", S),
    ("search the web:what is ONDC", "what is ONDC", S),
    ("search the web… what is an LLP", "what is an LLP", S),
    ("search the web... what is an LLP", "what is an LLP", S),
    ("search the web — what is a SAFE note", "what is a SAFE note", S),
    ("search   the  web:   Ola Krutrim funding", "Ola Krutrim funding", S),
    ("SEARCH THE WEB FOR NASSCOM EVENTS", "NASSCOM EVENTS", S),
    # quotes
    ('search the web for "best mechanical keyboard under 5000"', "best mechanical keyboard under 5000", S),
    ('"search the web: Sequoia India seed fund size"', "Sequoia India seed fund size", S),
    ("“search the web for Peak XV portfolio”", "Peak XV portfolio", S),
    # politeness, names, fillers
    ("please search the web for startup india tax exemption", "startup india tax exemption", S),
    ("search the web for startup india tax exemption please", "startup india tax exemption", S),
    ("search the web for startup india tax exemption, thanks", "startup india tax exemption", S),
    ("Jarvis, please search the web: DPIIT recognition benefits", "DPIIT recognition benefits", S),
    ("hey jarvis search the web for Bengaluru metro timings", "Bengaluru metro timings", S),
    ("go search the web for vegetarian restaurants in Indiranagar", "vegetarian restaurants in Indiranagar", S),
    ("do a web search for cloud GPU prices in India", "cloud GPU prices in India", S),
    ("do a quick web search on Indian startup layoffs", "Indian startup layoffs", S),
    ("search on google for pitch deck templates", "pitch deck templates", S),
    # google / look up / find out / check online
    ("can you google the population of Pune", "the population of Pune", S),
    ("can you please google what is a SAFE note", "what is a SAFE note", S),
    ("could you google Fellowship Program demo day dates for me", "Fellowship Program demo day dates", S),
    ("google it: how long does a GST refund take", "how long does a GST refund take", S),
    ("look up: the capital gains tax rate for startups", "the capital gains tax rate for startups", S),
    ("look up the Nifty 50 closing level", "the Nifty 50 closing level", S),
    ("can you look up how DPDP Act consent works", "how DPDP Act consent works", S),
    ("find out the founding year of Infosys", "the founding year of Infosys", S),
    ("find out online who founded Razorpay", "who founded Razorpay", S),
    ("find out: when is the next RBI policy meeting", "when is the next RBI policy meeting", S),
    ("check online whether the Mumbai coastal road is open", "whether the Mumbai coastal road is open", S),
    ("check online: price of a Tata Nexon EV", "price of a Tata Nexon EV", S),
    ("check the web for Bengaluru traffic advisory", "Bengaluru traffic advisory", S),
    # the trigger at the end
    ("what is the GST threshold for services? search the web", "what is the GST threshold for services", S),
    ("who won the Ranji trophy, google it", "who won the Ranji trophy", S),
    ("best co-working spaces in HSR Layout - search online", "best co-working spaces in HSR Layout", S),
    ("SEBI angel fund rules, look it up online", "SEBI angel fund rules", S),
    ("search for the Bengaluru property tax deadline online", "the Bengaluru property tax deadline", S),
    ("current repo rate, can you check online?", "current repo rate", S),
    # Hinglish
    ("internet pe dekho GST rate on restaurant food", "GST rate on restaurant food", S),
    ("GST rate on restaurant food internet pe dekho", "GST rate on restaurant food", S),
    ("google karo Bengaluru to Mysuru train timings", "Bengaluru to Mysuru train timings", S),
    ("Bengaluru to Mysuru train timings google karo", "Bengaluru to Mysuru train timings", S),
    ("net pe search karo best laptop under 60000", "best laptop under 60000", S),
    ("zara google karo Ather 450X price", "Ather 450X price", S),
    ("Infosys ka share price google karke batao", "Infosys ka share price", S),
    ("online dekho Delhi metro ki timings", "Delhi metro ki timings", S),
    ("please internet pe dhoondo cheap flights to Goa", "cheap flights to Goa", S),
    ("google karo Delhi ka mausam", "Delhi ka mausam", "Delhi"),
    # weather, no web words
    ("what's the weather in Bengaluru today", "weather in Bengaluru today", "Bengaluru"),
    ("What's the weather in Bengaluru today?", "weather in Bengaluru today", "Bengaluru"),
    ("weather in Bangalore tomorrow", "weather in Bangalore tomorrow", "Bangalore"),
    ("Bengaluru weather today", "weather in Bengaluru today", "Bengaluru"),
    ("will it rain in Mumbai tomorrow", "weather in Mumbai tomorrow", "Mumbai"),
    ("is it going to rain in Delhi this evening?", "weather in Delhi this evening", "Delhi"),
    ("will it rain today", "weather today", ""),
    ("what's the temperature in Delhi right now", "temperature in Delhi right now", "Delhi"),
    ("how hot is it in Delhi today", "weather in Delhi today", "Delhi"),
    ("how cold is it in Shimla", "weather in Shimla", "Shimla"),
    ("do I need an umbrella in Mumbai today", "weather in Mumbai today", "Mumbai"),
    ("should I carry an umbrella today?", "weather today", ""),
    ("what's the forecast for Chennai this weekend", "forecast for Chennai this weekend", "Chennai"),
    ("temperature in Hyderabad", "temperature in Hyderabad", "Hyderabad"),
    ("please tell me the weather in Kochi tonight", "weather in Kochi tonight", "Kochi"),
    ("how's the weather", "weather", ""),
    ("weather today", "weather today", ""),
    ("today's weather", "weather today", ""),
    ("search the web for pune weather", "pune weather", "pune"),
    # weather, Hinglish
    ("Delhi mein kitni garmi hai", "weather in Delhi", "Delhi"),
    ("Delhi mein kitna garam hai aaj", "weather in Delhi today", "Delhi"),
    ("kitna garam hai aaj", "weather today", ""),
    ("aaj barish hogi kya", "weather today", ""),
    ("Mumbai mein kal baarish hogi?", "weather in Mumbai tomorrow", "Mumbai"),
    ("Pune ka mausam kaisa hai", "weather in Pune", "Pune"),
    ("aaj ka mausam kaisa hai", "weather today", ""),
    ("Bengaluru ka temperature kya hai", "weather in Bengaluru", "Bengaluru"),
]  # fmt: skip

NOT_SEARCH = [
    "search my notes: investor list",
    "remind me to google the venue tomorrow",
    "add a task: search the web for venues",
    "find out my tasks for today",
    "find out how much I spent last week",
    "what's my body temperature trend",
    "I have a temperature of 101",
    "how many runs did India score",
    "will it rain on our parade if we launch on Friday",
    "the weather was terrible on my run",
    "log a 5 km run this morning",
    "google karo mera calendar",
    "kitna kaam baaki hai",
    "how hot is the sun",
    "how many runs did I do this week?",
    "search the web:",
    "please google",
    "don't search the web",
    "please don't google it",
    "no need to search the web for that",
    "do not look it up",
]


@pytest.mark.parametrize(("text", "query", "place"), PHRASES, ids=[p[0][:50] for p in PHRASES])
def test_phrasing_reaches_the_search(text, query, place):
    it = ws.detect(text)
    assert it is not None, text
    assert it.query == query
    assert it.weather == (place is not None)
    if place is not None:
        assert open_sources.place_of(it.query) == place


@pytest.mark.parametrize("text", NOT_SEARCH)
def test_not_a_search(text):
    assert ws.detect(text) is None


def test_the_set_is_big_enough():
    assert len(PHRASES) >= 60
