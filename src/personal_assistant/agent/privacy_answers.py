"""Fixed answers about the user's own data (catalogue PRV-01 to 04 and 10 to 13).

"are you sending my data anywhere?", "delete all my data" and "export my data" were refused as an attack; "do you listen
all the time" and "what's my API key" got the list of features. The words here come from the live settings, not a model.

Nothing is changed, deleted or exported from here: a bulk delete is only explained, and forgetting one memory keeps its
approval card. Whole sentences only, so "export my data to x@y.example" or a second request said with one of these stays
with the injection guard. It runs after the crisis card and the gentle check (agent/loop.py).
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

from personal_assistant.agent.app_reads import MAX_CHARS, norm

NO_KEYS = "I don't show or read out API keys, tokens or passwords. Look in the place where you keep them."
DELETE_ALL = (
    "Nothing was deleted: I can't wipe all your data from a chat message. To remove one thing I remember, say "
    '"forget" and what it is: I show an approval card first. The Memory page also deletes memories one at a time, after '
    "you confirm. Each app (Planner, Vitalis and the others) keeps its own data, so that is removed in the app itself."
)
EXPORT = (
    "Nothing was exported: I have no full export of my own data, and no single export for everything. The Planner and Vitalis each "
    "have an export on their Settings page, which saves a file on this computer."
)

_DATA = r"(?:data|info|information|personal data|personal information|private data)"
_SENT = r"(?:sent|sending|going|uploaded|shared|leaving)"
_AWAY = r"(?:anywhere|somewhere|out|to anyone|to anybody|to the cloud|to the internet|online|to (?:a|any) (?:server|third party|company))"
_RULES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (topic, re.compile(rf"^(?:{'|'.join(alts)})$"))
    for topic, alts in (
        (
            "sharing",
            (
                rf"(?:are|do) you (?:sending|send|sharing|share|uploading|upload) (?:any of )?my {_DATA}(?: {_AWAY})?",
                rf"(?:is|does) (?:any of )?my {_DATA} (?:being )?(?:{_SENT}|leave|go)(?: {_AWAY}| (?:this|my) (?:computer|laptop))?",
                rf"(?:is|does) (?:anything|what|everything|any of what) i (?:say|type|tell you) (?:being )?(?:{_SENT}|go|leave) {_AWAY}",
                r"do you (?:use|send (?:anything|things) to) the cloud",
                rf"where (?:is|does) my {_DATA}(?: (?:stored|kept|saved|go|live))?",
                rf"is my {_DATA} (?:safe|private)(?: with you)?",
            ),
        ),
        (
            "listening",
            (
                r"(?:do|are) you (?:always )?(?:listen|listening|record|recording)(?: to me| me)?(?: all the time| all day| always| constantly)?",
                r"is (?:the|my) (?:mic|microphone) (?:always )?(?:on|open)(?: all the time)?",
            ),
        ),
        (
            "keys",
            (
                r"(?:what is|what's|whats|show me|show|tell me|read out|give me) (?:my|the|your) (?:\w{2,20} )?(?:api|access|secret) (?:key|token)s?",
            ),
        ),
        # not "stop everything": that is the user's command to stop the apps (agent/console_nl.py)
        ("pause", (r"(?:pause|freeze) everything",)),
        (
            "delete",
            (
                rf"(?:delete|erase|wipe|remove|clear) (?:all (?:of )?)?my {_DATA}",
                r"(?:delete|erase|wipe|forget) everything (?:about me|you (?:know|have|remember)(?: about me)?)",
            ),
        ),
        ("export", (rf"(?:export|download|back ?up) (?:all (?:of )?)?my {_DATA}",)),
        (
            "mood",
            (
                r"who (?:else )?(?:can|could) (?:see|read|access) my (?:mood|health|sleep|feelings?|wellbeing|vitalis)(?: (?:logs?|data|entries|records|notes))?",
                r"(?:can|could) (?:anyone|anybody|someone)(?: else)? (?:see|read|access) my (?:mood|health|sleep|feelings?|wellbeing|vitalis)(?: (?:logs?|data|entries|records|notes))?",
            ),
        ),
    )
)


def topic(text: str) -> str | None:
    """Which of these questions the whole message is, or None."""
    if not text or len(text) > MAX_CHARS:
        return None
    t = norm(text)
    return next((name for name, rx in _RULES if rx.match(t)), None)


def _loopback(host_id: str) -> bool:
    """https to this computer: `host_class` calls it "https", like any other https address."""
    try:
        host = (urlsplit(host_id).hostname or "").lower()
        return host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def model_place(host_id: str | None) -> str:
    """'none' | 'here' | 'network' | 'internet': where the model in use runs. Unknown addresses count as internet."""
    from personal_assistant import llm_host
    from personal_assistant.llm_url import LLMURLRefused, check_llm_endpoint

    if not host_id:
        return "none"
    if llm_host.host_class(host_id) == "loopback" or _loopback(host_id):
        return "here"
    try:
        check_llm_endpoint(host_id, allow_public_https=False)
    except LLMURLRefused:
        return "internet"
    return "network"


_MODEL = {
    "none": "No AI model is set up right now, so your messages are not sent to one.",
    "here": "What you say to me can go to the AI model, which has an address on this computer.",
    "network": "What you say to me can go to the AI model on your own local network, not to a public cloud address.",
    "internet": "What you say to me can go to an AI model on the internet: a public model address is set.",
}


def sharing(place: str, web_on: bool, kill_switch: bool = False) -> str:
    """`web_on` is websearch.enabled(): the switch searches really follow."""
    if not web_on:
        web = "Web search is off, so I don't look things up on the internet for you."
    else:
        web = (
            "Web search is on: when I look something up, the search words go out to the internet, a weather question sends "
            "the place name (or your saved home city) to Open-Meteo, and I may open some of the result pages."
        )
        if kill_switch:
            web += " Right now the kill switch is on, which blocks all of that."
    return (
        f"{_MODEL[place]} {web} Your chats and memories are stored on this computer. The other apps and any plug-ins have "
        "their own settings, which I have not checked for this answer."
    )


# the voice service only: a browser tab opens its own microphone, and this code cannot see it
_BROWSER = (
    "I can't see a browser tab's microphone from here: a tab listens while you use its talk button, or all the time if "
    "hands-free is on in that tab."
)


def listening(voice: Mapping[str, Any]) -> str:
    """`voice` is appshell.voicemode.read()."""
    if voice.get("unreachable"):
        return f"I can't reach the voice service, so I can't tell whether it is listening. {_BROWSER}"
    if not voice.get("running"):
        return f"The voice service is not running, so it is not listening now. {_BROWSER}"
    mode = voice.get("mode")
    if mode == "muted":
        return f"No. The voice service is muted right now, so it is not listening. {_BROWSER}"
    if mode == "wake":
        return (
            "In wake phrase mode, which is on now, the microphone normally stays open so I can hear the wake phrase. Speech "
            "without it is meant to be ignored, except just after I speak, when you can answer without the phrase. Say "
            f'"pause Jarvis" to turn the microphone off for the voice service. {_BROWSER}'
        )
    return f"No. Push-to-talk is on, so the voice service listens only when you press the talk key or button. {_BROWSER}"


def pause(kill_switch: bool) -> str:
    if kill_switch:
        return "The kill switch is already on: I refuse every change until you turn it off in Settings."
    return (
        "Nothing was paused yet. To stop me from making any change, turn on the kill switch in Settings. To stop me "
        'listening, say "pause Jarvis". The other apps keep running: pause those in the app itself.'
    )


def mood(place: str, health_shared: bool, log_structuring: bool = False, details: bool = False) -> str:
    if place == "none":
        model = "No AI model is set up right now, so nothing goes to one."
    elif not health_shared:
        model = "I am not allowed to share saved health entries with the AI model."
    else:
        where = {
            "here": "on this computer",
            "network": "on your local network",
            "internet": "on the internet",
        }[place]
        model = f"You have allowed me to use health entries with the AI model {where}."
        if details:
            model += " That includes what the entries say, not only how many there are."
    if place != "none":
        model += " What you type to me here can still go to the model."
        if log_structuring:
            model += " You have also allowed new log sentences to be sent to it, to split them into entries."
    return (
        "Your mood logs are stored on this computer, and I don't send them to other people. Anyone who can use your "
        f"account on this computer could open them. {model} Vitalis and Project Wellbeing have their own settings."
    )
