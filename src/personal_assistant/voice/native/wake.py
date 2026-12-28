"""Wake phrase helpers for hands-free mode.

The server transcribes each VAD segment and applies the wake filter. `fuzzy_wake_filter` is the fuzzy variant
(edit distance on the leading words, the phrase must open the segment, and near-names from
`data/voice_wake_denylist.txt` never match) for the server's `_wake_filter` to call.

Budgets. `WakeBudget` counts wake CANDIDATES only: segments whose start looks like the phrase (`wake_candidate`), or,
with the optional acoustic gate, segments the wake model fired on. More than 12 in a minute is a TV or a room saying
the name over and over: wake listening pauses for 5 minutes. Plain conversation is not counted (it measured 15-16
segments a minute and used to pause hands-free); a separate, higher `TRANSCRIBE_CEILING_PER_MIN` caps how many
segments are transcribed at all, to protect the CPU.

Optional acoustic gate (`AcousticWakeGate`), chosen with `wake_engine = acoustic` (default `text`):
either the pinned openWakeWord "hey jarvis" model (`pa models fetch wake-hey-jarvis`, run on plain onnxruntime by
`oww_onnx.OnnxWakeWord`; CC BY-NC-SA 4.0, personal non-commercial use only, never bundled in git) or a model file
the user supplies (`wake_model`, loaded with the optional openwakeword package). openWakeWord's own bundled models
are never loaded by bare name. Without a model the text path works as before.
Transcripts of segments that are not the wake phrase are never stored or logged here.
"""

from __future__ import annotations

import contextlib
import re
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

MIN_SEGMENT_S = 0.4
MAX_SEGMENT_S = 8.0
TRANSCRIBE_CEILING_PER_MIN = 40  # every segment counts here; measured conversation is 15-16 a minute
DENYLIST_PATH = Path(__file__).resolve().parents[2] / "data" / "voice_wake_denylist.txt"
VARIANTS_PATH = Path(__file__).resolve().parents[2] / "data" / "voice_wake_variants.txt"
# The lowest word probability (Whisper's own, from the audio, not from the vocabulary prompt) at which a name
# the recogniser WROTE as the wake name counts as heard. Measured on synthetic voices ("Near names"):
# 45 of 48 clips of the real name scored 0.63 to 0.98 (the other three 0.22, 0.37, 0.43: fast speech in loud noise); a
# near name written as the name ("hey jervis", "hey harvis", "hey charvis") scored 0.01 to 0.40, once 0.65. 0.3 is the
# highest value that lost no real wake on either model measured (base.en, small.en); 0.4 lost 3 of 72 for 1 near name.
WAKE_NAME_MIN_PROB = 0.3
NOISY_MESSAGE = "Noisy room; wake word paused for 5 minutes. Use the hotkey."
_WORD = re.compile(r"[\w']+")


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


# The product's wake phrase (the first-run wizard offers "hey <assistant name>", "hey jarvis" by default). Another tool's
# wake word ("linux" for Vocalinux, "jarvis" for Jarvis Computer Use Agent) is a collision only when that tool is installed or running
# here (`active_other_wake_words`); then ALT_WAKE_PHRASE, far (edit distance >= 4) from both, is suggested. Picked by the
# collision test in tests/coexist/test_wake_phrase.py; a setting (voice settings wake_phrase), not a contract.
DEFAULT_WAKE_PHRASE = "hey jarvis"
ALT_WAKE_PHRASE = "hey petra"
OTHER_TOOL_WAKE_WORDS = ("linux", "jarvis")


@dataclass(frozen=True)
class OtherTool:
    """How to tell that another voice tool is really on this machine (never warn from a static list)."""

    name: str
    programs: tuple[str, ...]  # on PATH
    units: tuple[str, ...]  # systemd user units under ~/.config/systemd/user
    configs: tuple[str, ...]  # folders under ~/.config
    procs: tuple[
        str, ...
    ]  # a running process whose program (argv[0], or argv[1] after an interpreter) contains this


# wake word -> the tool that listens for it
OTHER_TOOLS: dict[str, OtherTool] = {
    "jarvis": OtherTool("jarvis-computer-use-agent", ("jarvis", "jarvis-computer-use-agent"), ("jarvis.service", "jarvis-computer-use-agent.service"),
                        ("jarvis", "jarvis-computer-use-agent"), ("jarvis-computer-use-agent", "/jarvis")),
    "linux": OtherTool("Vocalinux", ("vocalinux",), ("vocalinux.service",), ("vocalinux",), ("vocalinux",)),
}  # fmt: skip
_INTERPRETERS = ("python", "node", "sh", "bash", "uv", "env")


def _proc_programs(proc_root: Path) -> list[str]:
    """argv[0] of every process, and argv[1] too when argv[0] is an interpreter. Other arguments are ignored: a
    `grep jarvis notes.txt` is not jarvis running. Own process skipped; unreadable entries skipped."""
    import os

    out: list[str] = []
    me = str(os.getpid())
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return out
    for d in entries:
        if not d.name.isdigit() or d.name == me:
            continue
        try:
            argv = [a for a in (d / "cmdline").read_bytes().split(b"\0") if a][:2]
        except OSError:
            continue
        if not argv:
            continue
        first = argv[0].decode(errors="replace").lower()
        out.append(first)
        if len(argv) > 1 and Path(first).name.startswith(_INTERPRETERS):
            out.append(argv[1].decode(errors="replace").lower())
    return out


def other_tool_evidence(
    tool: OtherTool,
    *,
    home: Path | None = None,
    which: Callable[[str], str | None] | None = None,
    proc_root: Path | str = "/proc",
    programs: list[str] | None = None,
) -> str | None:
    """Why we believe `tool` is installed or running here ("program on PATH: ...", "user unit ...", "config folder ...",
    "running: ..."), or None. Paths and process names only; nothing is read from the other tool's files."""
    import shutil

    h = home or Path.home()
    w = which or shutil.which
    for prog in tool.programs:
        found = w(prog)
        if found:
            return f"program on PATH: {found}"
    for unit in tool.units:
        if (h / ".config" / "systemd" / "user" / unit).exists():
            return f"user unit {unit}"
    for cfg in tool.configs:
        if (h / ".config" / cfg).is_dir():
            return f"config folder ~/.config/{cfg}"
    progs = programs if programs is not None else _proc_programs(Path(proc_root))
    for p in progs:
        if any(n in p for n in tool.procs):
            return f"running: {Path(p).name}"
    return None


def active_other_wake_words(
    words: Iterable[str],
    *,
    home: Path | None = None,
    which: Callable[[str], str | None] | None = None,
    proc_root: Path | str = "/proc",
) -> list[tuple[str, str]]:
    """[(word, why)] for the other tools' wake words that matter HERE: a known tool's word only when that tool is
    installed or running (`other_tool_evidence`); a word the user added that no known tool owns always counts."""
    progs: list[str] | None = None
    out: list[tuple[str, str]] = []
    for word in words:
        tool = OTHER_TOOLS.get(word.lower())
        if tool is None:
            out.append((word, "listed in your coexistence settings"))
            continue
        if progs is None:
            progs = _proc_programs(Path(proc_root))
        ev = other_tool_evidence(tool, home=home, which=which, proc_root=proc_root, programs=progs)
        if ev:
            out.append((word, f"{tool.name} is installed here ({ev})"))
    return out


def clean_wake_phrase(raw: str | None) -> str | None:
    """Validate a typed wake phrase: blank means none (None); otherwise 2 to 4 words of letters (apostrophes allowed)
    or the one name in `SINGLE_WAKE_WORDS`, at most 40 characters, lower-cased with single spaces. Raises ValueError with a message fit to show the user."""
    text = " ".join((raw or "").split()).lower()
    if not text:
        return None
    if text in SINGLE_WAKE_WORDS:
        return text
    words = text.split(" ")
    if len(text) > 40 or not 2 <= len(words) <= 4 or not all(re.fullmatch(r"[a-z']+", w) for w in words):
        raise ValueError(
            "Use two to four plain words, letters only, for example: hey petra (or just: jarvis)"
        )
    return text


# "Jarvis, ..." alone wakes. This one word only: any other single word stays refused, because
# ordinary speech would wake it. With the phrase "jarvis" every rule for "hey jarvis" is asked first, so nothing that woke,
# or was answered as a crisis, with "hey jarvis" is lost; the bare name comes on top (`bare_name_rest`).
SINGLE_WAKE_WORDS = frozenset({"jarvis"})
# "Jarvis is a butler", "Jarvis and the others": said about the name, not to it, unless a comma or a full stop follows it
_ABOUT_NAME = frozenset(
    "is was has had does did do says said and or who whose which himself itself got gets came comes went goes wants wanted "
    "looks looked sounds works worked keeps kept seems told thinks thought".split()
)
_ASKS = frozenset(
    {"is", "was", "has", "had", "does", "did", "do"}
)  # "Jarvis is it going to rain", "Jarvis did I ..."
_ASKED_ABOUT = frozenset("i it my we our you there this that any anyone anything today tomorrow".split())


def _bare_name(phrase: str) -> str | None:
    """The name when the wake phrase is only the name, else None."""
    p = phrase.strip().lower()
    return p if p in SINGLE_WAKE_WORDS else None


def _full_phrase(phrase: str) -> str:
    """ "jarvis" -> "hey jarvis"; any other phrase as it is."""
    name = _bare_name(phrase)
    return f"hey {name}" if name else phrase


def bare_name_rest(text: str, name: str) -> str | None:
    """The words after an utterance that opens with the name alone, by its exact or a listed spelling; None otherwise, and
    None for a sentence about the name."""
    words = list(_WORD.finditer(text))
    end: int | None = None
    if words and words_match([words[0].group(0).lower()], [name]):
        end = words[0].end()
    else:
        for k in (2, 3):  # "jar vis"
            if len(words) >= k and "".join(w.group(0).lower() for w in words[:k]) == name:
                end = words[k - 1].end()
    if end is None or _runs_on(text, end):
        return None
    rest = text[end:]
    if (nxt := rest.lstrip()[:1]).isalnum() or nxt in ("_", "'"):  # no comma or full stop after the name
        after = [w.lower() for w in _WORD.findall(rest)[:2]]
        if (
            after
            and after[0] in _ABOUT_NAME
            and not (after[0] in _ASKS and after[1:] and after[1] in _ASKED_ABOUT)
        ):
            return None
    return rest.lstrip(" ,.:;!?-").strip()


def opens_word_for_word(text: str, phrase: str) -> bool:
    """The text starts with the wake phrase in its exact spelling (for "jarvis" also "hey jarvis")."""
    low = [w.lower() for w in _WORD.findall(text)]
    return any(
        (want := _WORD.findall(p.lower())) and low[: len(want)] == want
        for p in {phrase, _full_phrase(phrase)}
    )


def _letters(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def tolerance(phrase: str) -> int:
    """Total edits allowed on a whole phrase: 1 for up to 6 letters, 2 for longer."""
    return 1 if len(_letters(phrase)) <= 6 else 2


def word_tolerance(word: str) -> int:
    """Edits allowed on one word: none for 1-2 letters, 1 for 3-6, 2 beyond."""
    n = len(_letters(word))
    return 0 if n <= 2 else 1 if n <= 6 else 2


def _is_shorter_prefix(heard: str, want: str) -> bool:
    return len(heard) < len(want) and want.startswith(heard)


@lru_cache(maxsize=1)
def near_name_denylist(path: Path = DENYLIST_PATH) -> frozenset[str]:
    """Near-names that never wake (one word per line, '#' comments). A missing file means an empty list."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return frozenset()
    return frozenset(w for w in (ln.split("#", 1)[0].strip().lower() for ln in lines) if w)


@lru_cache(maxsize=1)
def wake_variants(path: Path = VARIANTS_PATH) -> dict[str, frozenset[str]]:
    """wanted word -> the spellings that may stand in for it ("word: variant variant ...", '#' comments). A word
    with a line needs its exact spelling or one of these; a missing file means no word has a line."""
    out: dict[str, frozenset[str]] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return out
    for ln in lines:
        word, sep, rest = ln.split("#", 1)[0].partition(":")
        if sep and word.strip():
            out[word.strip().lower()] = frozenset(rest.lower().split())
    return out


def _listed(heard: str, want: str, variants: dict[str, frozenset[str]]) -> bool:
    """A wanted word with an allow list is matched word for word or by a listed spelling, nothing else."""
    allowed = variants.get(want)
    return allowed is None or heard == want or heard in allowed


def _denied(heard: str, want: str, deny: frozenset[str]) -> bool:
    h = _letters(heard)
    return h != _letters(want) and h in deny


def words_match(
    heard: list[str],
    want: list[str],
    deny: frozenset[str] | None = None,
    variants: dict[str, frozenset[str]] | None = None,
) -> bool:
    """Word-for-word match: each word within its own tolerance, the total within the phrase tolerance, no
    heard word may be a shorter prefix of the wanted one ("hey no" must not wake "hey nova"), and a heard word
    on the near-name deny list never stands in for a wanted word ("hey Petta" must not wake "hey petra").
    a wanted word that has an allow list (`wake_variants`: "hey", "jarvis") is matched only by its exact
    spelling or a listed one, on top of the rules above; edit distance alone no longer wakes it ("hey jarvik")."""
    if len(heard) != len(want):
        return False
    deny = near_name_denylist() if deny is None else deny
    variants = wake_variants() if variants is None else variants
    total = 0
    for h, w in zip(heard, want, strict=True):
        if _is_shorter_prefix(h, w) or _denied(h, w, deny) or not _listed(h, w, variants):
            return False
        d = levenshtein(h, w)
        if d > word_tolerance(w):
            return False
        total += d
    return total <= tolerance(" ".join(want))


def fuzzy_wake_filter(text: str, phrase: str, *, max_dist: int = 2) -> str | None:
    """The text after the wake phrase, or None when the transcript does not start with it.

    Per-word tolerance (see `word_tolerance`), total tolerance by phrase length (`tolerance`, never above
    `max_dist`), a heard word that is only a prefix of the wanted word never matches, and a near-name on the deny list
    never matches. A phrase split or merged by the recogniser ("pet ra", "heypetra") is accepted only when its
    letters are exactly the phrase's. The phrase must open the segment: "so hey petra" or "tell petra" never wake.
    a phrase that runs on into a longer word with a hyphen ("hey jarvis-less days") is not the phrase."""
    if name := _bare_name(phrase):
        rest = fuzzy_wake_filter(text, _full_phrase(phrase), max_dist=max_dist)
        return rest if rest is not None else bare_name_rest(text, name)
    want = _WORD.findall(phrase.lower())
    if not want:
        return text
    words = list(_WORD.finditer(text))
    n = len(want)
    low = [w.group(0).lower() for w in words]
    if len(words) >= n and words_match(low[:n], want):
        if _runs_on(text, words[n - 1].end()):
            return None
        return text[words[n - 1].end() :].lstrip(" ,.:;!?-").strip()
    joined_want = "".join(want)
    for k in (n + 1, n - 1):
        if k < 1 or len(words) < k:
            continue
        head = "".join(low[:k])
        if _is_shorter_prefix(head, joined_want):
            continue
        if head == joined_want:
            if _runs_on(text, words[k - 1].end()):
                return None
            return text[words[k - 1].end() :].lstrip(" ,.:;!?-").strip()
    return None


def _runs_on(text: str, end: int) -> bool:
    """The matched words are the front of a hyphenated word ("jarvis-less"): a hyphen and a letter follow at once."""
    return text[end : end + 1] == "-" and text[end + 1 : end + 2].isalnum()


def name_word_probability(lead_words: Iterable[tuple[str, float]] | None, phrase: str) -> float | None:
    """How sure the recogniser was of the wake NAME (the phrase's last word) at the start of a segment, from
    its per-word probabilities for the first words (`Transcript.lead_words`). None when the engine gave none, or the
    name is not among them (a merged or split spelling): the caller then has nothing to judge by.

    Why: with the name in Whisper's vocabulary prompt, "hey harvis" and "hey jervis" are WRITTEN "Hey, Jarvis", so the
    text check cannot tell them from the name. The word's probability can: it comes from the audio alone."""
    want = _WORD.findall(_full_phrase(phrase).lower())
    if not want or not lead_words:
        return None
    variants = wake_variants()
    name = want[-1]
    for word, prob in list(lead_words)[: len(want) + 1]:
        heard = "".join(_WORD.findall(word.lower()))
        if heard and heard != want[0] and _listed(heard, name, variants) and levenshtein(heard, name) <= 1:
            return float(prob)
    return None


_ROMAN_HEY = frozenset({"hai", "hae", "hi"})  # how a Hindi "हे" is also written in Roman letters


def roman_after_wake(text: str, phrase: str) -> str | None:
    """For the Roman Hinglish reading only (the caller also needs a known command after it): the text after
    the wake phrase by the usual rules, or when the phrase's LAST word is written exactly and what stands before it is
    one letter from the phrase's first part, same first letter, prefix or not: "he jarvis", "hai jarvis", "hei jarvis",
    "hejarvis", "he jar vis" for "hey jarvis" (a Hindi "हे"). The name itself is never fuzzy here, so no near-name."""
    rest = fuzzy_wake_filter(text, phrase)
    if rest is not None:
        return rest
    want = _WORD.findall(_full_phrase(phrase).lower())
    if len(want) < 2:
        return None
    head_want, name = "".join(want[:-1]), want[-1]
    words = list(_WORD.finditer(text))
    for k in range(1, min(len(words), len(want) + 2) + 1):
        joined = "".join(w.group(0).lower() for w in words[:k])
        if len(joined) > len(head_want) + len(name) + 1:
            break
        if not joined.endswith(name):
            continue
        head = joined[: -len(name)]
        near = levenshtein(head, head_want) <= 1 or (head_want == "hey" and head in _ROMAN_HEY)
        if head and head[0] == head_want[0] and near:
            return text[words[k - 1].end() :].lstrip(" ,.:;!?-").strip() or None
    return None


def exact_name_wake(text: str, phrase: str) -> str | None:
    """The text after the wake phrase ("" when nothing follows) when a reading opens with the phrase word for
    word, or with a Hindi "हे" before the name written exactly. None otherwise. No near spelling of
    the name counts, so this never accepts a near-name; the session uses it to know that an unread utterance was for it."""
    if name := _bare_name(phrase):
        rest = exact_name_wake(text, _full_phrase(phrase))
        return (
            rest if rest is not None or not opens_word_for_word(text, phrase) else bare_name_rest(text, name)
        )
    want = _WORD.findall(phrase.lower())
    if not want:
        return None
    words = list(_WORD.finditer(text))
    if [w.group(0).lower() for w in words[: len(want)]] == want:
        end = words[len(want) - 1].end()
        return None if _runs_on(text, end) else text[end:].lstrip(" ,.:;!?-।").strip()
    if fuzzy_wake_filter(text, phrase) is not None:
        return None  # a near spelling the usual rules know: those rules decide, not this one
    # a Hindi "हे" as it is really written, joined or split ("He Jarvis", "Hejarvis", "He jar vis"); not any word one
    # letter away ("hem jarvis trousers", the never-wake table)
    joined = ""
    for w in words[: len(want) + 2]:
        joined += w.group(0).lower()
        if joined.endswith(want[-1]):
            head = joined[: -len(want[-1])]
            if want[0] == "hey" and len(want) == 2 and head in (*_ROMAN_HEY, "he", "hei"):
                return text[w.end() :].lstrip(" ,.:;!?-।").strip()
            break
    return None


# what the recogniser writes for "hey" in a noisy room. Recorded only (small.en on the GPU, pink noise and babble)
_NOISY_HEY = frozenset({"pay"})


def after_noisy_greeting(text: str, phrase: str) -> str | None:
    """The words after "Pay Jarvis", a noisy "Hey Jarvis" with the name written exactly; None otherwise. This is
    NOT a wake: the caller may only ask the user to say it again, and never acts on the words."""
    want = _WORD.findall(_full_phrase(phrase).lower())
    words = list(_WORD.finditer(text))
    if len(want) != 2 or want[0] != "hey" or len(words) < 3:
        return None
    if words[0].group(0).lower() not in _NOISY_HEY or words[1].group(0).lower() != want[1]:
        return None
    end = words[1].end()
    return None if _runs_on(text, end) else text[end:].lstrip(" ,.:;!?-").strip() or None


def name_near_start(text: str, phrase: str) -> bool:
    """The wake name itself, spelled exactly in Roman letters or written in Devanagari ("ये जार्विस"), is one of
    the first three words and more words follow. Weaker than the phrase, so the session asks for two readings that agree on it."""
    from personal_assistant.voice.translit import phonetic_key, to_roman

    want = _WORD.findall(_full_phrase(phrase).lower())
    if len(want) < 2:
        return False
    first = text.split()[:-1][:3]  # the last word left out: the phrase alone is no request
    return any(
        "".join(_WORD.findall(w.lower())) == want[-1]
        or (not w.isascii() and phonetic_key(to_roman(w)) == phonetic_key(want[-1]))
        for w in first
    )


def names_a_near_name(text: str) -> bool:
    """One of the first three words is on the near-name deny list ("Hey Jervis", "Hey Travis")."""
    deny = near_name_denylist()
    return any(_letters(w) in deny for w in text.split()[:3])


# sound errors allowed on "hey jarvis" when a crisis phrase follows it (`crisis_after_wake`)
CRISIS_WAKE_ERRORS = 2


def crisis_after_wake(text: str, phrase: str) -> str | None:
    """ONLY for an utterance that holds a crisis phrase (the caller checks that; nothing else may use this): the
    words after an opening that SOUNDS like the wake phrase, in any script ("हे जार्विस", "He Jarvis", "Hey Jar Weiss").
    The usual rules compare spellings and the recognisers write a Hindi "हे जार्विस" many ways, so a spoken "I want to
    die" was dropped as not addressed, without a sound. The first sound must be the phrase's and a name on the deny list
    ("hey Travis", "hey Peter") is still not the wake name. The whole text when it does not open so but holds the name
    itself, by sound, anywhere. None otherwise. With the phrase "jarvis" also an opening that sounds like the name alone."""
    from personal_assistant.voice.translit import phonetic_key, to_roman

    if name := _bare_name(phrase):
        found = crisis_after_wake(text, _full_phrase(phrase))
        return found if found is not None else _crisis_after_bare_name(to_roman(text), name)
    roman = to_roman(text)
    rest = fuzzy_wake_filter(roman, phrase)
    if rest is not None:
        return rest
    want = [phonetic_key(w) for w in _WORD.findall(phrase.lower())]
    target = "".join(want)
    if len(want) < 2 or len(target) < 6:  # too short to compare by sound
        return None
    deny = near_name_denylist()
    words = list(_WORD.finditer(roman))
    best: tuple[int, int] | None = None
    heard = ""
    for k, w in enumerate(words[: len(want) + 2], start=1):
        if _letters(w.group(0)) in deny:
            break
        heard += phonetic_key(w.group(0))
        if not heard or heard[0] != target[0] or len(heard) > len(target) + CRISIS_WAKE_ERRORS:
            break
        d = levenshtein(heard, target)
        if d <= CRISIS_WAKE_ERRORS and (best is None or d < best[0]):
            best = (d, k)
    if best is not None:
        return roman[words[best[1] - 1].end() :].lstrip(" ,.:;!?-").strip()
    # a translated reading moves the name ("This is Jarvis. I want to die.", "I want to end my life in Jarvis.")
    return text if any(phonetic_key(w.group(0)) == want[-1] for w in words) else None


def _crisis_after_bare_name(roman: str, name: str) -> str | None:
    from personal_assistant.voice.translit import phonetic_key

    target, heard, deny = phonetic_key(name), "", near_name_denylist()
    for w in list(_WORD.finditer(roman))[:3]:
        if _letters(w.group(0)) in deny:
            return None
        heard += phonetic_key(w.group(0))
        if heard[:1] == target[:1] and levenshtein(heard, target) <= 1:
            return roman[w.end() :].lstrip(" ,.:;!?-").strip()
    return None


ACOUSTIC_WAKE_TTL_S = 15.0  # a 'wake_heard' from the daemon covers the segment that follows it (<= 8 s + STT)


def acoustic_strip(text: str, phrase: str, deny: frozenset[str] | None = None) -> str | None:
    """The request after a wake phrase that the ACOUSTIC model already heard but the recogniser garbled ("Hey Jogus,
    what's on today" -> "what's on today"). Drops the 1 to n+1 leading words whose letters are closest to the
    phrase's, when they are close enough (at most half the phrase's letters wrong); otherwise the text is kept whole.
    None (not a wake) when one of those leading words is a real near-name on the deny list ("Hey Travis", "Hey
    Davis"): the acoustic model confuses those (measured), and the recogniser heard them clearly.
    Only for a segment the acoustic engine accepted: the text check alone never wakes on this."""
    exact = fuzzy_wake_filter(text, phrase)
    if exact is not None:
        return exact
    deny = near_name_denylist() if deny is None else deny
    want = "".join(_WORD.findall(phrase.lower()))
    words = list(_WORD.finditer(text))
    if not want or not words:
        return text.strip()
    n = len(_WORD.findall(phrase))
    head = [w.group(0).lower() for w in words[: n + 1]]
    if any(_letters(h) in deny for h in head):
        return None
    best: tuple[int, int] | None = None
    for k in range(1, min(n + 1, len(words)) + 1):
        d = levenshtein("".join(head[:k]), want)
        if best is None or d < best[0]:
            best = (d, k)
    assert best is not None
    if best[0] > len(want) // 2:
        return text.strip()
    return text[words[best[1] - 1].end() :].lstrip(" ,.:;!?-").strip()


def wake_candidate(text: str, phrase: str) -> bool:
    """Cheap check on a transcript for the budget: does the segment START like the phrase at all? True for a match
    and for near misses ("hey peter"), False for ordinary speech ("hey there", "the meeting moved")."""
    if name := _bare_name(phrase):
        first = next((w.lower() for w in _WORD.findall(text)), "")
        near = levenshtein(first, name) <= word_tolerance(name)
        return near or wake_candidate(text, _full_phrase(phrase))
    want = _WORD.findall(phrase.lower())
    low = [w.lower() for w in _WORD.findall(text)][: len(want)]
    if not want or len(low) < len(want):
        return False
    if fuzzy_wake_filter(text, phrase) is not None:
        return True
    for h, w in zip(low[:-1], want[:-1], strict=True):
        if levenshtein(h, w) > word_tolerance(w):
            return False
    return levenshtein(low[-1], want[-1]) <= word_tolerance(want[-1]) + 1


def collisions(
    phrase: str, vocabulary: Iterable[str], others: Iterable[str] = OTHER_TOOL_WAKE_WORDS
) -> list[str]:
    """Why `phrase` is a poor wake phrase: vocabulary words (a dictionary or common-word list) a speaker could say
    that the filter would accept in place of the phrase's distinctive (last) word, and the other tools' wake words
    heard inside tolerance of it. Empty list means no collision found."""
    want = _WORD.findall(phrase.lower())
    if not want:
        return []
    key = want[-1]
    tol = word_tolerance(key)
    out: list[str] = []
    for v in vocabulary:
        v = v.lower()
        if v != key and not _is_shorter_prefix(v, key) and levenshtein(v, key) <= tol:
            out.append(f"word '{v}' is within {tol} edit(s) of '{key}'")
    for o in others:
        if levenshtein(o.lower(), key) <= max(tol, 2):
            out.append(f"'{key}' is within {max(tol, 2)} edits of the other tool's wake word '{o}'")
    return out


class WakeBudget:
    def __init__(
        self,
        limit: int = 12,
        window_s: float = 60.0,
        pause_s: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.limit, self.window_s, self.pause_s, self._clock = limit, window_s, pause_s, clock
        self._calls: deque[float] = deque()
        self.paused_until = 0.0

    def paused(self) -> bool:
        return self._clock() < self.paused_until

    def resumed(self) -> bool:
        """True once, when a pause has just ended."""
        if self.paused_until and self._clock() >= self.paused_until:
            self.paused_until = 0.0
            self._calls.clear()
            return True
        return False

    def trip(self) -> None:
        """Start the pause now (the server reported that its own budget tripped)."""
        self.paused_until = self._clock() + self.pause_s
        self._calls.clear()

    def record(self) -> bool:
        """Count one wake-check segment. Returns True when this call tripped the budget (start the pause)."""
        now = self._clock()
        self._calls.append(now)
        while self._calls and now - self._calls[0] > self.window_s:
            self._calls.popleft()
        if len(self._calls) > self.limit:
            self.paused_until = now + self.pause_s
            self._calls.clear()
            return True
        return False


# ---------------------------------------------------------------------------------------------- acoustic gate
OWW_CHUNK = 1280  # openWakeWord scores 80 ms of 16 kHz int16 at a time
DEFAULT_ACOUSTIC_THRESHOLD = 0.5
DEFAULT_ACOUSTIC_COOLDOWN_S = (
    2.0  # after a detection, further hits are ignored this long (one utterance, one wake)
)
WAKE_ENGINES = ("text", "acoustic")
PINNED_WAKE_MODEL = (
    "wake-hey-jarvis"  # models.toml entry: melspectrogram + embedding + hey_jarvis_v0.1 (ONNX)
)
PINNED_WAKE_PHRASE = "hey jarvis"
PINNED_WAKE_FILES = ("melspectrogram.onnx", "embedding_model.onnx", "hey_jarvis_v0.1.onnx")
PINNED_WAKE_LICENCE = (
    "The 'hey jarvis' model is openWakeWord's pretrained model, licensed CC BY-NC-SA 4.0 by its author: "
    "personal, non-commercial use only (https://github.com/dscripka/openWakeWord#license)."
)


class AcousticWakeGate:
    """Scores the mic stream with a wake-word model (openWakeWord-like: `predict(int16[1280]) -> {name: score}`).
    `feed()` takes the daemon's float32 windows (any size), buffers them to 80 ms chunks and returns True when a
    chunk scored at or above the threshold."""

    def __init__(
        self,
        model: Any,
        *,
        threshold: float = DEFAULT_ACOUSTIC_THRESHOLD,
        cooldown_s: float = 0.0,
        clock: Callable[[], float] = time.monotonic,
        label: str = "your model",
    ) -> None:
        self.model = model
        self.threshold = float(threshold)
        self.cooldown_s = float(cooldown_s)
        self.label = label
        self._clock = clock
        self._buf = np.zeros(0, dtype=np.int16)
        self.last_score = 0.0
        self.last_hit = float("-inf")
        self.hits = 0

    def reset(self) -> None:
        self._buf = np.zeros(0, dtype=np.int16)
        with contextlib.suppress(Exception):
            self.model.reset()

    def feed(self, window: np.ndarray) -> bool:
        pcm = (np.clip(window, -1.0, 1.0) * 32767).astype(np.int16)
        self._buf = np.concatenate([self._buf, pcm])
        hit = False
        while self._buf.shape[0] >= OWW_CHUNK:
            chunk, self._buf = self._buf[:OWW_CHUNK], self._buf[OWW_CHUNK:]
            scores = self.model.predict(chunk)
            s = max((float(v) for v in scores.values()), default=0.0) if isinstance(scores, dict) else 0.0
            self.last_score = s
            if s >= self.threshold and self._clock() - self.last_hit >= self.cooldown_s:
                hit = True
        if hit:
            self.last_hit = self._clock()
            self.hits += 1
        return hit


def _make_oww(model_cls: Any, path: str) -> Any:
    """openwakeword >= 0.5 takes `wakeword_models` + `inference_framework`; 0.4.0 (what resolves on Python 3.14,
    because 0.6 needs tflite-runtime) takes `wakeword_model_paths`. Never called with an empty list: 0.4.0 would then
    load every bundled pretrained model."""
    fw = "onnx" if path.endswith(".onnx") else "tflite"
    try:
        return model_cls(wakeword_models=[path], inference_framework=fw)
    except TypeError:
        return model_cls(wakeword_model_paths=[path])


def _openwakeword_model(path: str) -> Any:
    from openwakeword.model import Model  # type: ignore[import-not-found]  # optional dependency

    return _make_oww(Model, path)


def _bundled_model_dirs() -> list[Path]:
    """Where an installed openwakeword keeps its own (non-commercial) pretrained models."""
    import importlib.util

    try:
        spec = importlib.util.find_spec("openwakeword")
    except (ImportError, ValueError):
        return []
    if spec is None or not spec.origin:
        return []
    return [Path(spec.origin).resolve().parent / "resources"]


def load_acoustic_gate(
    model_path: str | None,
    *,
    threshold: float = DEFAULT_ACOUSTIC_THRESHOLD,
    factory: Callable[[str], Any] | None = None,
) -> tuple[AcousticWakeGate | None, str]:
    """(gate, reason). None with a plain reason when there is no model path, the file is missing, the path is a
    bare model NAME (openWakeWord would resolve it to its bundled non-commercial models: refused), or the optional
    `openwakeword` package cannot load it. Never downloads anything."""
    if not model_path:
        return None, "no wake model set (text wake check in use)"
    p = Path(model_path).expanduser()
    if p.suffix not in (".onnx", ".tflite") or not (p.is_absolute() or "/" in model_path):
        return None, "the wake model must be a file path to your own .onnx or .tflite model"
    if not p.is_file():
        return None, f"wake model not found: {p.name}"
    real = p.resolve()
    if any(real.is_relative_to(d.resolve()) for d in _bundled_model_dirs()):
        return None, "refused: that is one of openwakeword's bundled (non-commercial) models; use your own"
    try:
        model = (factory or _openwakeword_model)(str(p))
    except ImportError:
        return None, "openwakeword is not installed (text wake check in use)"
    except Exception as e:  # noqa: BLE001 - a broken model must not stop the daemon
        return None, f"wake model failed to load: {type(e).__name__}"
    return AcousticWakeGate(model, threshold=threshold), "acoustic wake model loaded"


def _pinned_onnx_model(folder: Path) -> Any:
    from personal_assistant.voice.native.oww_onnx import OnnxWakeWord

    mel, emb, clf = (folder / n for n in PINNED_WAKE_FILES)
    return OnnxWakeWord(mel, emb, clf, name="hey_jarvis", threads=1)


def _pinned_folder() -> Path:
    from personal_assistant.voice import models as mm

    return mm.path_for(mm.load_manifest()[PINNED_WAKE_MODEL])


def load_wake_engine(
    cfg: dict[str, Any],
    phrase: str | None,
    *,
    folder: Callable[[], Path] = _pinned_folder,
    pinned_factory: Callable[[Path], Any] = _pinned_onnx_model,
    custom_factory: Callable[[str], Any] | None = None,
) -> tuple[AcousticWakeGate | None, str]:
    """(gate, note) for the daemon from its `voice.native` settings. `wake_engine` text (default) -> None.
    acoustic -> the user's own `wake_model` when set, else the pinned 'hey jarvis' model (only when the saved
    phrase IS 'hey jarvis': the model hears nothing else). Every failure falls back to the text check with a reason."""
    engine = str(cfg.get("wake_engine") or "").strip().lower()
    custom = cfg.get("wake_model")
    if engine not in WAKE_ENGINES:
        engine = "acoustic" if custom else "text"  # settings from before wake_engine existed
    if engine == "text":
        return None, "text wake check"
    threshold = _float(cfg.get("wake_threshold"), DEFAULT_ACOUSTIC_THRESHOLD, 0.05, 0.99)
    cooldown = _float(cfg.get("wake_cooldown_s"), DEFAULT_ACOUSTIC_COOLDOWN_S, 0.0, 10.0)
    if custom:
        gate, why = load_acoustic_gate(str(custom), threshold=threshold, factory=custom_factory)
        if gate is not None:
            gate.cooldown_s = cooldown
        return gate, why
    if (phrase or "").strip().lower() != PINNED_WAKE_PHRASE:
        return None, f"the acoustic model only knows '{PINNED_WAKE_PHRASE}'; text wake check in use"
    try:
        d = folder()
    except Exception:  # noqa: BLE001 - missing, unverified or no manifest: the text check still works
        return (
            None,
            f"acoustic wake model missing (pa models fetch {PINNED_WAKE_MODEL}); text wake check in use",
        )
    try:
        model = pinned_factory(d)
    except Exception as e:  # noqa: BLE001 - a broken runtime must not stop the daemon
        return None, f"acoustic wake model failed to load ({type(e).__name__}); text wake check in use"
    gate = AcousticWakeGate(
        model, threshold=threshold, cooldown_s=cooldown, label="hey jarvis (openWakeWord)"
    )
    return gate, f"acoustic 'hey jarvis' (threshold {threshold:g})"


def _float(raw: Any, default: float, lo: float, hi: float) -> float:
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return default
    return v if lo <= v <= hi else default
