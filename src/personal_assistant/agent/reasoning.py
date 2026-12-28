"""Model-output boundary: remove the model's reasoning before anything is displayed, spoken or stored.

Two layers, both generic (no scenario wording):
1. Reasoning blocks: `<think>`, `<thinking>`, `<reasoning>`, `<thought>`, `<reflection>`, `<scratchpad>` (any case),
   including an unclosed one and a stray closing tag with no opener.
2. Reasoning lines: a line that narrates the model's own process ("Okay, the user is...", "The user says...",
   "Let me think...", "According to the system prompt...", "Thinking Process:" with its list). A reply is addressed to
   the user, so third-person talk about "the user" and about the rules is never an answer.

`ReasoningFilter` is the streaming form (chunk boundaries do not matter); `strip_reasoning` is the whole-text form
and runs the same filter, so what is streamed equals what is stored.
"""

from __future__ import annotations

import re

TAGS = ("think", "thinking", "thought", "reasoning", "reflection", "scratchpad")
_OPEN = re.compile(r"<(" + "|".join(TAGS) + r")>", re.I)
_CLOSE = re.compile(r"</(?:" + "|".join(TAGS) + r")>", re.I)
_LONGEST_OPEN = max(len(t) for t in TAGS) + 2
_LONGEST_CLOSE = _LONGEST_OPEN + 1


class ThinkFilter:
    """Streaming removal of reasoning blocks (handles tags split across chunks)."""

    def __init__(self) -> None:
        self.buf = ""
        self.block: str | None = None  # name of the open block, lower case

    def feed(self, chunk: str) -> str:
        self.buf += chunk
        out = ""
        while True:
            if self.block is not None:
                m = re.search(rf"</{self.block}>", self.buf, re.I)
                if m is None:
                    self.buf = self.buf[-_LONGEST_CLOSE:]
                    return out
                self.buf = self.buf[m.end() :]
                self.block = None
                continue
            m = _OPEN.search(self.buf)
            if m is not None:
                out += self.buf[: m.start()]
                self.buf = self.buf[m.end() :]
                self.block = m.group(1).lower()
                continue
            keep = 0
            i = self.buf.rfind("<", max(0, len(self.buf) - _LONGEST_OPEN))
            if i >= 0:
                tail = self.buf[i:].lower()
                if any(f"<{t}>".startswith(tail) for t in TAGS):
                    keep = len(self.buf) - i
            out += self.buf[: len(self.buf) - keep]
            self.buf = self.buf[len(self.buf) - keep :]
            return out

    def flush(self) -> str:
        out = "" if self.block is not None else self.buf
        self.buf = ""
        return out


_LEAD = r"^[\s*_#>\-]*"
_LABEL = r"(?:thinking process|thought process|chain[- ]of[- ]thought|internal monologue|thinking|reasoning|thoughts?|scratchpad|reflection)"
_LABELLED = re.compile(_LEAD + _LABEL + r"\s*(?::|：|\.\.\.|…)\s*(\**)\s*(.*)$", re.I | re.S)
# "the user" as the subject of the model's own musing; "the user story / guide / manual" is ordinary text.
_THE_USER = r"the user(?!\s+(?:stor(?:y|ies)|guides?|manuals?|interfaces?|experiences?|accounts?|flows?|journeys?|bases?|names?|ids?|docs?|documentation)\b)"
_COT = re.compile(
    _LEAD + r"(?:"
    r"(?:okay|ok|alright|hmm+|wait|so)[,.!…]?\s+(?:so\s+)?(?:"
    + _THE_USER
    + r"|let me|let's|i (?:need|should|must|will|'ll|think|see)\b|they\b|this (?:is|seems|looks)\b|first\b)"
    r"|hmm+[,.…]"
    r"|the user(?:'s\s+(?:asking|saying|telling|looking|trying|feeling|got|been|just|not|request|message|query|input|question|probably|likely|first|latest|goal|prompt|wants|needs)|\s+(?:is|has|wants|said|says|asked|asks|mentions|mentioned|seems|just|didn'?t|did not|might|may|wrote|typed|feels|feeling|request|message|query|input|probably|likely))\b"
    r"|(?:let me|let's|lemme)\s+(?:think|figure|reason|consider|analy[sz]e|re-?read|recall|break)"
    r"|i (?:need|should|must|have) to (?:figure out|think|determine|decide|consider|analy[sz]e|follow the|check (?:the )?(?:tool|instruction|rule|system|prompt))"
    r"|i should (?:respond|reply|answer|ask the user|not call)"
    r"|(?:according to|based on|per|following|looking at|checking)\s+(?:the )?(?:system prompt|system message|tool guide)"
    r"|(?:according to|based on|per|following|looking at|checking)\s+(?:the |my )?(?:instructions|rules|guidelines)[,:]?\s+i\b"
    r"|(?:according to|based on|per|following|looking at|checking)\s+my\s+(?:instructions|rules|guidelines)"
    r"|my (?:instructions|rules|system prompt) (?:say|says|state|tell)"
    r"|the system prompt"
    r"|first,\s+i\s+(?:need|should|will|'ll|must)(?!\s+to\s+(?:know|ask|confirm|check with)\b)"
    r"|i(?:'m| am) (?:reali[sz]ing|noticing)\b|i (?:reali[sz]e|notice) (?:that )?i\b|i never (?:actually )?(?:created|called|made|queued|logged)\b"
    r"|i need to (?:set up|create|queue)\b"
    r"|i should actually\b|you'?re right[,.\u2014\u2013 -]+i (?:didn'?t|did not|should|never)\b"
    # "This is a simple greeting, not a task request.", "No tools needed here.", and the model
    # arguing with the claim guard's note ("I cannot call tools. You did not ask me to save ...")
    r"|this is (?:just )?an? (?:simple |casual |basic |friendly ){0,2}(?:greeting|small[- ]talk|chit-?chat)\b"
    r"|this is (?:just )?an? (?:simple |casual |basic |friendly ){0,2}(?:question|request|message|query),? not an? "
    r"|no (?:tools?|tool calls?|function calls?) (?:needed|required|necessary)\b"
    r"|no (?:tool|function) calls? (?:is|are) (?:needed|required|necessary)\b"
    r"|i (?:cannot|can't|can not|will not|won't) call (?:any )?(?:tools?\b|the tool\b|[a-z_]+\.[a-z_]+)"
    r")",
    re.I,
)
# Once a reasoning line was dropped, the lines that follow it are tested on the whole line, anywhere in it.
_COT_ANY = re.compile(
    r"\bthe user\b|\bi need to (?:call|use|add|check|look)\b|\bi'?m going to\b|\bbare weekday\b|\bnext occurrence\b"
    r"|\btool call\b|\bcorrected value\b|\bcall [a-z_]+\.[a-z_]+\b|\bso i need\b"
    r"|\bi should (?:respond|reply|answer)\b|\bno tools? (?:are |is )?needed\b|\bnot a task request\b"
    r"|\bas per my instructions\b",
    re.I,
)
_EARLY_WORDS = 5  # decide a line once five words are in, so speech is delayed by about a third of a second
_EARLY_CHARS = 60


class LineFilter:
    """Drops reasoning lines (and the block under a "Thinking Process:" label) from a stream."""

    def __init__(self) -> None:
        self.line = ""
        self.mode = "start"  # start: collecting the head of a line; pass: emit; drop: discard to end of line
        self.block = False  # inside a labelled reasoning block: drop lines until a blank one
        self.skip_blank = False
        self.lead = False  # a reasoning line was just dropped and no answer text has been emitted since

    def _decide(self, newline: bool) -> str:
        head, self.line = self.line, ""
        out = ""
        if head.strip() == "":
            if newline:
                self.block = False
                if not self.skip_blank:
                    out = head + "\n"
                self.mode = "start"
                return out
            self.mode = "start"
            return head
        lab = _LABELLED.match(head)
        if lab is not None:
            self.block = (
                newline and not lab.group(2).strip()
            )  # a bare "Thinking Process:" label heads a block
            self.lead = True
            self.skip_blank = True
            self.mode = "start" if newline else "drop"
            return ""
        if self.block or _COT.match(head) or (self.lead and _COT_ANY.search(head)):
            self.lead = True
            self.skip_blank = True
            self.mode = "start" if newline else "drop"
            return ""
        self.skip_blank = False
        self.lead = False
        self.mode = "start" if newline else "pass"
        return head + ("\n" if newline else "")

    def feed(self, chunk: str) -> str:
        out = ""
        for c in chunk:
            if self.mode == "pass":
                out += c
                if c == "\n":
                    self.mode = "start"
            elif self.mode == "drop":
                if c == "\n":
                    self.mode = "start"
            elif c == "\n":
                out += self._decide(True)
            else:
                self.line += c
                if self.lead:  # after reasoning, judge each line whole
                    if len(self.line) >= 600:
                        out += self._decide(False)
                elif c.isspace() and (
                    len(self.line.split()) >= _EARLY_WORDS or len(self.line) >= _EARLY_CHARS
                ):
                    out += self._decide(False)
        return out

    def flush(self) -> str:
        out = self._decide(False) if self.mode == "start" and self.line else ""
        self.mode = "start"
        self.line = ""
        return out


class ReasoningFilter:
    def __init__(self) -> None:
        self.tags, self.lines = ThinkFilter(), LineFilter()

    def feed(self, chunk: str) -> str:
        return self.lines.feed(self.tags.feed(chunk))

    def flush(self) -> str:
        return self.lines.feed(self.tags.flush()) + self.lines.flush()


def strip_reasoning(text: str) -> str:
    f = ReasoningFilter()
    out = f.feed(text) + f.flush()
    closers = list(_CLOSE.finditer(out))
    if closers:  # reasoning with no opening tag (the template put it in the prompt): the answer follows the last closer
        out = out[closers[-1].end() :]
    return out.strip()
