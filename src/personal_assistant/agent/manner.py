"""How an advice question wants to be answered: rules on the user's words only, no model.

One person asks Jarvis about work, their body and their life. The advice prompt used to treat everything that is not
health as "work and planning", cap it at 90 words and end it with a task, also when the user was only letting off steam.

- `listen`: the user is venting or says they want no advice: short, no plan, no task;
- `life`:   relationships, family, career, ambition, what weighs on them: an honest view fitted to their details;
- `body`:   sleep, food, movement, energy, a logged symptom: what the health log shows, then everyday suggestions;
- `work`:   everything else, as before.

This picks wording and which work items stay in the context. It never decides safety: the crisis checks, the input gate
and the output gate run before and after, for every manner."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

LISTEN, LIFE, BODY, WORK = "listen", "life", "body", "work"

_NO_ADVICE = re.compile(
    r"\b(?:(?:need|want|have|got|going|gonna) (?:to )?(?:vent|rant)|let me (?:just )?(?:vent|rant)|just (?:venting|ranting)"
    r"|just (?:listen|hear me out)|(?:don'?t|do not|not) (?:want|need|looking for|asking for) (?:a |an |any |your )?"
    r"(?:plans?|advice|solutions?|suggestions?|tips|fix(?:es|ing)?|pep talk)|no advice|"
    r"just (?:want|need) to (?:say it|get (?:it|this|that) (?:out|off my chest)|talk))\b",
    re.I,
)
_ASKS = re.compile(
    r"\?|\b(?:should i|shall i|how (?:do|can|should|would|to)|what (?:do|can|should|would|now)|help me|tell me (?:what|how)|"
    r"any (?:advice|ideas?|tips)|advise|suggest|recommend|which|kya karu\w*|kaise)\b",
    re.I,
)
_STEAM = re.compile(
    r"\b(?:ugh+|argh+|fed up|sick of|tired of|hate (?:this|that|it|my|how|when)|can'?t stand|nobody|no one|(?:felt|feel|feeling) "
    r"(?:so |really |like |such )?(?:a |an )?(?:stupid|small|useless|invisible|humiliated|ashamed|angry|furious|hurt|ignored|"
    r"embarrassed|failure|idiot|fraud|let down|alone|drained|crushed)|went (?:so |really )?(?:badly|terribly|horribly)|"
    r"so (?:angry|frustrated|annoyed|done)|unfair|pissed)\b",
    re.I,
)
_PEOPLE = (
    r"(?:wife|husband|partner|girlfriend|boyfriend|gf|bf|spouse|fianc[eé]e?|marriage|relationship|anniversary|mother|mom|mum|"
    r"father|dad|parents?|sister|brother|son|daughter|kids?|children|family|in-laws|friends?|friendship|ex|"
    r"biwi|pati|maa|papa|dost|shaadi|rishta)"
)
_LIFE = re.compile(
    rf"\b(?:{_PEOPLE}|lonely|loneliness|my (?:own )?(?:life|purpose|potential|legacy|future|career|ambitions?|calling|twenties|"
    r"thirties|forties)|careers?|ambition|ambitious|job offer|new job|(?:quit|leave|change|switch)(?:ting|ing)? (?:my |the )?jobs?|"
    r"take the (?:job|offer)|burn(?:ed|t)? ?out|overwhelmed|stressed|stress|anxious|worried|scared|afraid|guilty|jealous|"
    r"self[- ]doubt|confidence|impostor|imposter|remember(?:ed)? (?:me|for|in)|nervous|insecure|ahead of me|left behind|(?:comparing|compare) (?:myself|me)|not (?:good|smart) enough|meaning(?:ful)?|"
    r"mov(?:e|ing) (?:back|home|abroad|to)|(?:i|me|myself) [^.?!]{0,30}\bknown (?:for|as)|in (?:five|ten|5|10) years|kind of (?:person|man|woman|founder|leader)|regret)\b",
    re.I,
)
# trouble between the user and a cofounder is about two people, whatever work it is over (it got only a
# question back)
_COFOUNDER = re.compile(
    r"\b(?:my )?co-?founder\b[^.?!]{0,40}\b(?:disagree\w*|not (?:getting along|talking|speaking)|(?:wants?|going|threaten\w*|thinking|is)\b[^.?!]{0,16}\b(?:leav(?:e|ing)|quit(?:ting)?)\b(?! (?:for|at|on|by|early|home|today|tomorrow|tonight)\b)|"
    r"left (?:me|us|the (?:company|startup))|quit|walk(?:ing|ed)? (?:out|away)|fell out|falling out|tension|fighting|fought|arguing|unhappy|pull(?:ing)? (?:their|his|her) (?:own )?weight)\b"
    r"|\b(?:disagree\w*|fight\w*|fought|argu\w*|fell out|falling out|worried about|conflict|tension)\b[^.?!]{0,20}\bco-?founder\b",
    re.I,
)
_BODY = re.compile(
    r"\b(?:sleep|sleeping|slept|insomnia|tired|tiredness|fatigue|exhausted|energy|headaches?|migraines?|(?:neck|back|knee|shoulder|wrist|leg|stomach) (?:hurts?|aches?|pain|is (?:sore|stiff))|sore|stiff|stretch(?:es|ing)?|posture|hydrat\w+|(?:much|enough|more|drink) water|symptoms?|food|eat|eating|"
    r"heart rate|pulse|blood pressure|(?:my|a|the|before|after) (?:\w+ )?runs?|train (?:today|tomorrow|tonight)|diet|meals?|lunch|dinner|breakfast|weight|exercise|workouts?|gym|running(?! (?:out|low|short|late|behind)\b)|steps|yoga|caffeine|coffee|alcohol|health|healthy|"
    r"neend|khana|thak\w*)\b",
    re.I,
)
_WORK = re.compile(
    r"\b(?:tasks?|deadlines?|deck|pilot|investors?|customers?|clients?|deals?|pipeline|meetings?|launch|roadmap|hiring|sprint|"
    r"project|due|work on|focus on|prioriti[sz]e|today'?s plan|plan my (?:day|week)|kaam)\b",
    re.I,
)
SHORT_WORDS = 14  # a follow-up this short takes its subject from the user's message before it
# the planner's lists; its goals stay, a question about a life is often about them
_LISTS = ("task:", "xtask:", "stale", "week", "block:", "rec:recent:")
_WORK_SOURCES = frozenset({"focus_shield", "business_hub", "activitywatch", "rituals", "plugins"})


def _one(text: str) -> str:
    t = " ".join(text[:2000].replace("\u2019", "'").split())
    if _NO_ADVICE.search(t) or (_STEAM.search(t) and not _ASKS.search(t)):
        return LISTEN
    if _LIFE.search(t) or _COFOUNDER.search(t):
        return LIFE
    return BODY if _BODY.search(t) else WORK


# Advice about the user themselves ("how do I get more done", "should I train tomorrow"), told apart from how to do a
# thing in the world ("how do I start the dishwasher"), which has one answer for everybody.
_ABOUT_ME = re.compile(
    r"\b(?:how (?:do|can|could|should|would|might) (?:i|we)|help me(?: to)?) (?:\w+ly |best |finally )?(?:(?:stop|start|quit|avoid|keep) (?!\w*thing\b)\w+ing\b"
    r"|(?:stop|quit|beat|overcome) (?:\w+ )?(?:procrastinat\w+|smoking|drinking|scrolling|stress|overthinking)"
    r"|get (?:better|more|less|closer|over (?:my|this|the|him|her)|done|fit\w*|health\w+|stronger|disciplined|motivated|organi[sz]ed|out of (?:this|a|my))\b"
    r"|be (?:a |an |more |less |better|happier|calmer|there for)|become (?:a |an |more |less |better)|stay (?:\w+ed|focused|consistent|calm|on track|in touch)"
    r"|balance|focus|concentrate|relax|recover|prioriti[sz]e|cope|deal with|find (?:time|balance|meaning|motivation)|make (?:time|friends|peace)"
    r"|build (?:a |the |my |better |more )?(?:\w+ )?(?:habits?|routines?|confidence|discipline|stamina|strength)|train for|spend (?:more|less)"
    r"|(?:improve|fix|reach|manage|handle|protect|save) (?:my|our)\b|sleep|eat (?:better|well|health\w+|less|more))"
    r"|\b(?:what|which|where)\b(?! (?:ones?|of (?:those|these|them))\b)[^.?!]{0,60}\bshould (?:i|we) (?:focus|work on|build|do (?:about|next|first|this|today|tomorrow|tonight|with my)|prioriti[sz]e|drop|change|eat|train)\b"
    r"|\bwhy (?:am|do|can'?t|don'?t) i\b(?! (?:need|have to))|\bam i (?:on track|making progress|doing|too|working|spending|sleeping|eating|wasting|burn\w+)\b",
    re.I,
)
_A_THING = re.compile(
    r"\b(?:python|javascript|git|docker|excel|spreadsheets?|google (?:docs?|sheets?)|servers?|laptop|computer|battery|software|install\w*|passwords?|"
    r"api|linux|windows|wi-?fi|router|printer|recipe|visa|passport|gst|tax(?:es)?|bikes?|cars?|phones?|fridge|websites?|plane|jarvis|you)\b",
    re.I,
)


def personal_advice(text: str) -> bool:
    """The user asks for advice about themselves: it is answered from their own records or with one question, never
    with tips for everybody."""
    t = " ".join(text[:2000].replace("\u2019", "'").split())
    return _ABOUT_ME.search(t) is not None and _A_THING.search(t) is None


def names_work(text: str) -> bool:
    return _WORK.search(text[:2000]) is not None


def cofounder_trouble(text: str) -> bool:
    return _COFOUNDER.search(text[:2000]) is not None


def lets_off_steam(text: str) -> bool:
    """The user is venting, about anything: nothing in it is an entry for a log."""
    return _one(text) == LISTEN


def only_listen(text: str) -> bool:
    """The user says outright that they want to be heard, not advised, and names nobody close to them (those go to
    Project Wellbeing). Only this changes the route by itself: "nobody needs me" is no request to be left without help."""
    t = " ".join(text[:2000].replace("\u2019", "'").split())
    return _NO_ADVICE.search(t) is not None and re.search(rf"\b{_PEOPLE}\b", t, re.I) is None


def manner(text: str, history: Sequence[Mapping[str, Any]] = ()) -> str:
    """The manner for this message. A short follow-up with no subject of its own ("and what would I say?") keeps the
    subject of the user's message before it; a venting turn is never carried over to a question."""
    got = _one(text)
    if got != WORK or _WORK.search(text[:2000]) or len(text.split()) > SHORT_WORDS:
        return got
    for h in [h for h in reversed(history) if h.get("role") == "user"][:2]:
        prev = _one(str(h.get("content") or ""))
        if prev != WORK:
            return LIFE if prev == LISTEN else prev
    return got


_STRAIN = re.compile(
    r"\b(?:stress\w*|overwhelmed|burn(?:ed|t)? ?out|exhausted|anxious|worn out|cope|coping)\b", re.I
)


def keep_item(how: str, text: str, item: Any) -> bool:
    """False for the work lists when the question is not about work: they were what every answer ended with. And of the
    health log only the sleep line stays for a question about a person or a career: with all of it, each such answer
    became a lecture on lunch and headaches."""
    if (
        how in (LIFE, LISTEN)
        and item.category == "health"
        and not str(item.text).startswith("Health log. Sleep")
        and not (how == LIFE and (_BODY.search(text[:2000]) or _STRAIN.search(text[:2000])))
    ):
        return False
    if how == WORK or (how != LISTEN and _WORK.search(text[:2000])):
        return True
    if how == BODY and _BODY.search(str(item.text)):
        return True  # the gym count sits in a work app too
    if item.source in _WORK_SOURCES:
        return False
    if item.source == "momentum" and item.ref.startswith(_LISTS):
        return False
    return how != LISTEN or item.source != "momentum"
