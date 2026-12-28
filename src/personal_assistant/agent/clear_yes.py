"""What is NOT a clear yes, shared by every yes detector that can approve or run something.

A yes asked as a question ("yes?", "haan?", "Yes. Wait, what?") is a question, never an approval. The detectors strip
punctuation before matching their word lists, so they must ask this first, on the raw text. Safety only grows: this
can only turn a would-be yes into "not a yes"."""

from __future__ import annotations

import re

_QUESTION = re.compile(r"[?\uff1f\u00bf\u061f]")  # ? and its full-width, inverted and Arabic forms


def is_question(text: str | None) -> bool:
    return bool(text) and bool(_QUESTION.search(text or ""))


# Words that make an utterance sound like an answer to a read-back. Used only right after a proposal: "yes?", "did I say
# yes", "yes all wrong" then get a fixed reply instead of the chat model (which, live, answered "yes??" with "Approved,
# gym 12 min logged." while nothing had been approved).
_YES_WORDS = frozenset({
    "yes", "yess", "yesss", "yeah", "yea", "yep", "yup", "haan", "haanji", "han", "ha", "haa", "ji", "ok", "okay", "sure",
    "confirm", "confirmed", "approve", "approved", "theek", "thik",
})  # fmt: skip
NOT_CLEAR_YES = "That was not a clear yes, so nothing was approved or saved. It is still waiting: approve it on the screen."


def yes_like(text: str | None) -> bool:
    """A yes-word in a question or a short utterance ("yes?", "did I say yes", "haan? kya bola"); never "yesterday".
    A longer sentence ("ok, and remind me to call Ravi at five tomorrow") is a new request for the usual path."""
    words = re.findall(r"[a-z]+", (text or "").lower()[:300])
    return any(w in _YES_WORDS for w in words) and (is_question(text) or len(words) <= 8)
