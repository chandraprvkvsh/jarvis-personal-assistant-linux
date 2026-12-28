"""Speech-to-text engines: faster-whisper (CUDA or CPU) and Parakeet-MLX (macOS Apple Silicon).

Adapted from jarvis-computer-use-agent (`linux_voice.py`, `stt.py`): the pinned models, the annotation filter and
the Parakeet MLX approach. Nothing is imported from jarvis.
"""

from __future__ import annotations

import logging
import math
import os
import re
import tempfile
import threading
import time
import wave
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from personal_assistant.agent.crisis import check_crisis
from personal_assistant.contracts.voice import AudioFormat, Transcript
from personal_assistant.voice.speak.safety import has_english_command

_log = logging.getLogger("pa.voice")
_ANNOTATION = re.compile(r"\[[^\]]{0,40}\]|\([^)]{0,40}\)|\*[^*]{0,40}\*|♪+")  # [BLANK_AUDIO] (music) *sigh*


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", _ANNOTATION.sub(" ", text)).strip()


FALLBACK_LOGPROB = -0.7  # primary avg_logprob below this is "doubtful": ask the multilingual model too
NO_SPEECH_SKIP = 0.6  # ... but never for what Whisper rates as not speech,
COMPRESSION_SKIP = 2.4  # ... or as a repetition loop


# At or above: spelled-out fragments, not English. Measured: 154 English clips top out at
# 2.25 ("My pin is 70395."), 0 at 2.5; of the 20 Hinglish clips base.en was "sure" about, 13 are at 2.5 or more.
GARBLE_TOKENS_PER_WORD = 2.5
_WORDS = re.compile(r"[A-Za-z']+|\d+")


def is_garbled(tr: Transcript | None) -> bool:
    """The English-only model wrote fragments ("Priakisath, Lanchka"): many decoder tokens per word. Its own confidence
    does not show this: 20 of 88 Hinglish clips scored "sure"."""
    tpw = getattr(tr, "tokens_per_word", None)
    return tpw is not None and tpw >= GARBLE_TOKENS_PER_WORD


def _plain_english(text: str) -> bool:
    """Every word is a common English word or an approval code word. Tokens per word says nothing about such
    a text: "Yes, sir." is 3.0 and "Confirm Walnut Tractor." 2.67 (punctuation and capitals), and both were sent to the
    second model for 4 to 9 s although the first reading was exact."""
    from personal_assistant.voice.approval_words import SOUND_ALIKE, WORDS
    from personal_assistant.voice.english_words import COMMON

    words = [w.lower() for w in re.findall(r"[A-Za-z]+(?:'[a-z]+)?", text or "")]
    # "Confirmed guitar shovel." / "Confirm Jasmine Anker." (a spoken code) waited 8 to 9 s for three more
    # readings that a code is never read from: the confirm forms and a code word's other spelling are plain too
    return bool(words) and all(
        w in COMMON
        or w in WORDS
        or w in SOUND_ALIKE
        or w in ("confirm", "confirmed", "confirms")
        or _code_form(w)
        for w in words
    )


def _code_form(word: str) -> bool:
    """An inflection of a code word as the recogniser writes a clearly said one ("nails", "tigers": the forms
    agent/voice_approval.py `inflection_map` folds back)."""
    from personal_assistant.voice.approval_words import WORDS

    return any(word.endswith(suf) and word[: -len(suf)] in WORDS for suf in ("s", "es", "d", "ed"))


# "Hey Jarvis, call Subha, no bhajjimjani ka, reminder legato." (a Hinglish reminder) scored "sure" at 2.44
# tokens per word, just under GARBLE_TOKENS_PER_WORD, and has English words in it, so nothing asked the second model.
# At 2.0 or more AND with four or more words, at least half of all, outside the common English list, a reading is asked
# about too. Measured on the transcripts of rounds 1 to 3 (tokens counted with the model's own tokenizer): 9 of 22
# Hinglish readings and 0 of 156 English ones meet the conditions.
SOFT_GARBLE_TOKENS_PER_WORD = 2.0


def _mostly_not_english(tr: Transcript | None) -> bool:
    from personal_assistant.voice.english_words import COMMON

    tpw = getattr(tr, "tokens_per_word", None)
    if tpw is None or tpw < SOFT_GARBLE_TOKENS_PER_WORD:
        return False
    words = [w.lower() for w in re.findall(r"[A-Za-z]+(?:'[a-z]+)?", getattr(tr, "text", "") or "")]
    words = [w for w in words if w not in ("hey", "jarvis")]
    odd = sum(w not in COMMON for w in words)
    # four or more: "Log a 5 Kilometre Run." (three words the short list does not have) waited 10 s for nothing
    return odd >= 4 and odd * 2 >= len(words)


def _crisis_near(text: str) -> bool:
    """A Hinglish crisis phrase by sound, or a Hinglish crisis-adjacent word, in what the English model wrote."""
    from personal_assistant.voice import crisis_variants

    try:
        return crisis_variants.phonetic_match(
            [text], loose=True
        ) is not None or crisis_variants.crisis_adjacent([text], english=False)
    except Exception:  # noqa: BLE001 - asking the second model is the safe side
        return True


crisis_near = _crisis_near  # the session's early acknowledgement asks the same question

_PLAIN_ANSWERS = frozenset(
    {"yes", "no", "yeah", "yep", "nope", "yes please", "no thanks", "okay", "ok", "stop", "cancel"}
)


def _plain_answer(text: str) -> str | None:
    """The text as a plain one- or two-word answer ("Yes, please." -> "yes please"), or None when it is anything else."""
    t = " ".join(_WORDS.findall(text.lower()))
    return t if t in _PLAIN_ANSWERS else None


def _letters(text: str) -> str:
    return "".join(_WORDS.findall((text or "").lower()))


def _not_english(text: str) -> bool:
    """Confident, well-formed nonsense ("Muthe Jinan Hehe." for "mujhe jeena nahi hai"): no common English word
    in two or more words. Not for words the crisis gate already answers as heard: the card must not wait for a reading."""
    from personal_assistant.voice.english_words import no_english

    try:
        return no_english(text) and check_crisis(text) is None
    except Exception:  # noqa: BLE001 - asking the second model is the safe side
        return True


def needs_fallback(tr: Transcript) -> bool:
    from personal_assistant.voice.speak.hinglish import looks_hinglish

    if tr.avg_logprob is None:
        return False
    # Hinglish words, fragments, or anything near a Hinglish crisis phrase: ask even when it sounded sure (the
    # last two, a crisis phrase the English model garbled with confidence never reached the multilingual model)
    sure = tr.avg_logprob >= FALLBACK_LOGPROB
    garbled = (is_garbled(tr) and not _plain_english(tr.text)) or _mostly_not_english(tr)
    # code words are not in the common-word list ("Confirmed guitar shovel." read as "not English")
    foreign = _not_english(tr.text) and not _plain_english(tr.text)
    if sure and not (looks_hinglish(tr.text) or garbled or _crisis_near(tr.text) or foreign):
        return False
    if tr.no_speech_prob is not None and tr.no_speech_prob > NO_SPEECH_SKIP:
        return False
    return not (tr.compression_ratio is not None and tr.compression_ratio > COMPRESSION_SKIP)


# The fallback's Hindi-script reading: greedy only, and at most this many new tokens. Real Hindi came to 8.5 to
# 12.5 tokens a second of clip and decodes at the first temperature (same text as the unbounded reading on 16 of 16 clips,
# clean and at 10 dB); the cap, twice that rate and more, only ends a loop on audio that is not Hindi.
NATIVE_TEMPERATURE = 0.0


def native_token_cap(seconds: float) -> int:
    return int(min(400, 48 + 25 * max(0.0, seconds)))  # 400: the prompt and the cap must fit the model's 448


# The fallback's English and Roman readings keep Whisper's own temperatures (a doubtful clip is often read right on a
# retry), but on a short clip each pass gets a token cap, so audio that makes the model loop costs a bounded time too.
# A clip that would need more than 300 (about 10 s) gets no cap, only the model's own limit: a cap there could cut the
# end of long speech, where a crisis phrase may be, and a larger one with the Roman prompt may not fit the model's 448.
PROMPTED_TOKEN_CAP = 300


def reading_decode(audio: np.ndarray) -> dict[str, Any]:
    secs = float(np.asarray(audio).shape[0]) / 16000
    cap = native_token_cap(secs)
    return {"max_new_tokens": cap} if cap <= PROMPTED_TOKEN_CAP else {}


LEAD_WORDS = 4  # the first written words kept with their probability for the wake check
LEAD_TOKENS = 12  # tokens decoded for them: "Hey, Jarvis," is 4 to 6


class FasterWhisperSTT:
    takes_decode = True  # `transcribe(..., _decode={...})` is understood
    wake_aware = True  # `transcribe(..., wake_words=[...])` is understood (see there)

    input_format = AudioFormat(sample_rate=16000)

    def __init__(
        self,
        model_dir: Path | str,
        *,
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = 2,
        prompt_source: Callable[[], str | None] | None = None,
        num_workers: int = 1,
    ) -> None:
        self.num_workers = num_workers  # 2: two readings of one clip side by side (FallbackSTT)
        self.model_dir = str(model_dir)
        self.device, self.compute_type, self.cpu_threads = device, compute_type, cpu_threads
        # the user's vocabulary as Whisper's initial prompt (voice/vocab.py; English-only models, read per call)
        self.prompt_source = prompt_source
        self.name = f"faster-whisper:{Path(self.model_dir).parent.name}:{device}:{compute_type}"
        self._model: Any = None
        # True: a GPU error moves this engine to the CPU (same weights, int8) and the call is made again there
        self.cpu_retry = False
        self.cpu_workers: int | None = None  # `num_workers` after that move (None: unchanged)
        self.gpu_failed = False
        self._load_lock = threading.RLock()

    def load(self) -> None:
        try:
            self._load()
        except Exception as e:
            if not self._to_cpu(e):
                raise
            self._load()

    def _load(self) -> None:
        with self._load_lock:
            if self._model is None:
                from faster_whisper import WhisperModel

                self._model = WhisperModel(
                    self.model_dir,
                    device=self.device,
                    compute_type=self.compute_type,
                    cpu_threads=self.cpu_threads if self.device == "cpu" else 0,
                    num_workers=max(1, int(self.num_workers)),
                )

    def _to_cpu(self, e: Exception) -> bool:
        """After a GPU error (memory taken by another program, driver): this engine works on the CPU from now on, so the
        words just said are not lost. False when the error is not the GPU's: the caller raises it."""
        from personal_assistant.voice.cuda import is_gpu_error

        if not self.cpu_retry or not is_gpu_error(e):
            return False
        with self._load_lock:
            if self.device != "cpu":  # another thread may have moved it already
                _log.warning("GPU speech recognition failed (%s); using the CPU", type(e).__name__)
                self.name = self.name.replace(f":{self.device}:{self.compute_type}", ":cpu:int8")
                self.device, self.compute_type = "cpu", "int8"
                self.num_workers = self.cpu_workers or self.num_workers
                self.gpu_failed, self._model = True, None
        return True

    def lead_word_probs(self, audio: np.ndarray, wake_words: list[str]) -> list[tuple[str, float]] | None:
        """The first written words of `audio` with the model's own probability for each, for the wake check
        (voice/native/wake.py `name_word_probability`). A second, short look taken only after the text already
        opened with the wake phrase: one greedy pass, at most `LEAD_TOKENS` tokens, the same prompt as the wake-aware
        reading (no wake name), and it stops at the first words, so the rest of the clip and its trailing silence
        are never decoded again. None on any error: the caller then has nothing to judge by."""
        try:
            self.load()
            prompt = None
            if self.prompt_source is not None:
                from personal_assistant.voice.vocab import prompt_without

                prompt = prompt_without(self.prompt_source(), wake_words)
            segments, _info = self._model.transcribe(
                np.ascontiguousarray(audio, dtype=np.float32),
                language="en",
                beam_size=1,
                vad_filter=False,
                condition_on_previous_text=False,
                initial_prompt=prompt or None,
                temperature=0.0,
                max_new_tokens=LEAD_TOKENS,
                word_timestamps=True,
            )
            lead: list[tuple[str, float]] = []
            for seg in segments:
                for w in (getattr(seg, "words", None) or ())[: LEAD_WORDS - len(lead)]:
                    lead.append((str(w.word).strip(), float(w.probability)))
                break  # the first segment only: asking for the next one would decode the rest of the clip
            return lead or None
        except Exception:  # noqa: BLE001 - a missing probability never costs the turn
            return None

    def transcribe_bounded(self, audio: np.ndarray, *, language: str = "en") -> Transcript:
        """A reading whose cost is bounded: one greedy pass and a token cap. For the fallback's Hindi-script
        reading, which on audio that is not Hindi loops and is retried at every temperature (39 to 82 s measured)."""
        secs = float(np.asarray(audio).shape[0]) / 16000
        return self.transcribe(
            audio,
            language=language,
            _decode={"temperature": NATIVE_TEMPERATURE, "max_new_tokens": native_token_cap(secs)},
        )

    def transcribe(
        self,
        audio: np.ndarray,
        *,
        language: str = "en",
        hotwords: list[str] | None = None,
        _decode: dict[str, Any] | None = None,
        _prompt: str | None = None,
        wake_words: list[str] | None = None,
    ) -> Transcript:
        def read() -> Transcript:
            return self._read(
                audio,
                language=language,
                hotwords=hotwords,
                _decode=_decode,
                _prompt=_prompt,
                wake_words=wake_words,
            )

        started_on = self.device
        try:
            return read()
        except Exception as e:
            if started_on == "cpu" or not self._to_cpu(e):
                raise
        return read()

    def _read(
        self,
        audio: np.ndarray,
        *,
        language: str,
        hotwords: list[str] | None,
        _decode: dict[str, Any] | None,
        _prompt: str | None,
        wake_words: list[str] | None,
    ) -> Transcript:
        with self._load_lock:  # the model of this call, even when another thread moves the engine meanwhile
            self.load()
            model = self._model
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        prompt = _prompt
        if prompt is None and self.prompt_source is not None and language == "en":
            try:
                prompt = self.prompt_source()
            except Exception:  # noqa: BLE001 - an unreadable setting never costs the transcript
                prompt = None
        decode = dict(_decode or {})
        if wake_words:
            # a reading that the wake check will judge: the wake name is not in the prompt (it made near names
            # come out as the name). Nothing else about the reading changes: word timestamps are NOT asked for here
            # (with them faster-whisper reads the silence after the last word again and invents a tail: "Yes. Yes.",
            # "... to-do list. list. 7"); the name's probability comes from `lead_word_probs`, only on a wake
            from personal_assistant.voice.vocab import prompt_without

            prompt = prompt_without(prompt, wake_words)
        segments, info = model.transcribe(
            audio,
            language=None
            if language == "auto"
            else language,  # "auto": Whisper detects it (multilingual models only)
            beam_size=1,
            vad_filter=False,
            condition_on_previous_text=False,
            initial_prompt=prompt or None,
            hotwords=", ".join(hotwords)
            if hotwords
            else None,  # ignored by faster-whisper if a prefix is set
            **decode,
        )
        lead: list[tuple[str, float]] = []
        parts: list[str] = []
        logprobs: list[float] = []
        no_speech: list[float] = []
        compression: list[float] = []
        tokens = 0
        for s in segments:
            tokens += len(getattr(s, "tokens", None) or ())
            parts.append(s.text)
            logprobs.append(float(s.avg_logprob))
            no_speech.append(float(getattr(s, "no_speech_prob", 0.0)))
            compression.append(float(getattr(s, "compression_ratio", 0.0)))
            for w in (getattr(s, "words", None) or ())[: LEAD_WORDS - len(lead)]:
                lead.append((str(w.word).strip(), float(w.probability)))
        conf = math.exp(sum(logprobs) / len(logprobs)) if logprobs else None
        words = len(_WORDS.findall(" ".join(parts)))
        return Transcript(
            tokens_per_word=tokens / words if tokens and words >= 2 else None,
            text=clean_text(" ".join(parts)),
            confidence=conf,
            duration_s=float(audio.shape[0]) / 16000,
            engine=self.name,
            avg_logprob=sum(logprobs) / len(logprobs) if logprobs else None,
            no_speech_prob=max(no_speech) if no_speech else None,
            compression_ratio=max(compression) if compression else None,
            language=getattr(info, "language", None),
            lead_words=lead or None,
        )


# One line of Roman Hinglish: style only. No approval word ("haan", "nahi") and no crisis word, so the prompt cannot
# put either into a reading of unclear audio.
ROMAN_PROMPT = (
    "Theek hai, main Hinglish mein bol raha hoon. Aaj mera kya plan hai, ek task add karo, "
    "kal subah nau baje reminder laga do, abhi kitne baje hain."
)
ROMAN_TIMEOUT_S = 20.0
_WAKE_WORD = re.compile(r"^\s*\w+[ ,.!:]+")


def _after_wake(text: str) -> tuple[str, ...]:
    """The text, and the text without its first one to three words (a wake phrase): what `to_english` is tried on.
    three, because a Hindi "हे जार्विस" is also written "He jar vis" (h01: the command was not seen, and the
    turn waited 4 s for a third reading it did not need)."""
    t = (text or "").strip()
    out = [t]
    rest = t
    for _ in range(3):
        nxt = _WAKE_WORD.sub("", rest, count=1)
        if not nxt or nxt == rest:
            break
        rest = nxt
        out.append(rest)
    return tuple(out)


class FallbackSTT:
    """The English-only engine first; the multilingual one only when the first result is doubtful (Hinglish and the like).

    `text` stays the primary reading, so English accuracy cannot change. The second reading rides along as `alt_text` /
    `alt_native_text` for the session (crisis check on both, safe line). The second engine is built on
    first use, or before it by `preload`; a failure to build or run it is logged, the primary result stands
    and `second_reading_failed` tells the session that the crisis check on the second readings did not run.
    """

    input_format = AudioFormat(sample_rate=16000)

    def __init__(self, primary: Any, make_secondary: Callable[[], Any], *, roman: bool | None = None) -> None:
        # the Roman Hinglish reading beside the English one; PA_STT_ROMAN=0 turns it off
        self.roman = (os.environ.get("PA_STT_ROMAN") != "0") if roman is None else roman
        self.primary = primary
        self._make = make_secondary
        self._secondary: Any = None
        self.name = f"{primary.name}+fallback"
        self.fallback_calls = 0
        # called (in the recognising thread) with the first reading the moment it is found doubtful, before
        # the 4 to 10 s of second readings: the session says its acknowledgement then, not after them
        self.on_doubtful: Callable[[Transcript], None] | None = None
        self.secondary_name = (
            ""  # set when the fallback engine is first built, e.g. faster-whisper:whisper-small:cpu:int8
        )
        self.last_fallback_s: float | None = None
        self.secondary_error = ""  # why the fallback engine could not be loaded, until it can
        self._build_lock = threading.Lock()

    def load(self) -> None:
        self.primary.load()

    def _ensure_secondary(self) -> Any:
        """The second engine, built and loaded once. None when that fails: logged once, and tried again on
        the very next doubtful clip. No pause: a crisis phrase garbled with confidence shows only in a second reading."""
        # a turn that comes during `preload` waits for it instead of loading a second copy
        with self._build_lock:
            if self._secondary is not None:
                return self._secondary
            try:
                sec = self._make()
                if hasattr(sec, "cpu_retry"):
                    sec.cpu_retry = True
                    sec.cpu_workers = 2 if self.roman else None
                if getattr(sec, "device", None) == "cpu" and hasattr(sec, "num_workers") and self.roman:
                    sec.num_workers = 2  # set before load: a second worker shares the weights
                sec.load()
            except Exception as e:  # noqa: BLE001 - the primary works without it
                if not self.secondary_error:
                    _log.warning("second speech model not loaded: %s: %s", type(e).__name__, str(e)[:200])
                self.secondary_error = f"{type(e).__name__}: {str(e)[:200]}"
                return None
            self.secondary_error = ""
            self._secondary = sec
            self.secondary_name = str(getattr(sec, "name", ""))
            return sec

    def preload(self) -> None:
        """Build the second engine and make its slow first call now, not during the first doubtful request. Never raises."""
        sec = self._ensure_secondary()
        if sec is None:
            return
        try:
            silence = np.zeros(16000, dtype=np.float32)
            (getattr(sec, "transcribe_bounded", None) or sec.transcribe)(silence, language="en")
            self.secondary_name = str(getattr(sec, "name", ""))  # the call may have moved it to the CPU
        except Exception as e:  # noqa: BLE001
            _log.warning("second speech model failed its first call: %s", type(e).__name__)

    @property
    def wake_aware(self) -> bool:
        return bool(getattr(self.primary, "wake_aware", False))

    def lead_word_probs(self, audio: np.ndarray, wake_words: list[str]) -> list[tuple[str, float]] | None:
        look = getattr(self.primary, "lead_word_probs", None)
        return look(audio, wake_words) if look is not None else None

    def transcribe(
        self,
        audio: np.ndarray,
        *,
        language: str = "en",
        hotwords: list[str] | None = None,
        wake_words: list[str] | None = None,
    ) -> Transcript:
        # only the first reading is wake-aware; the second model has no vocabulary prompt at all
        extra: dict[str, Any] = {"wake_words": wake_words} if wake_words and self.wake_aware else {}
        tr: Transcript = self.primary.transcribe(audio, language=language, hotwords=hotwords, **extra)
        if not needs_fallback(tr):
            return tr
        notify = self.on_doubtful
        if notify is not None:
            try:
                notify(tr)
            except Exception:  # noqa: BLE001, S110 - a courtesy sound never costs the transcript
                pass
        try:
            if self._ensure_secondary() is None:
                return tr.model_copy(update={"second_reading_failed": True})
            t0 = time.perf_counter()
            # one reading with the language forced to English (Hindi speech is translated: "I don't want to live."),
            # and, only when that is no command we know and shows no crisis, one in Hindi script
            en, roman = self._english_and_roman(audio, tr)
            native: Transcript | None = None
            native_failed = False
            command = has_english_command(en.text) or has_english_command(tr.text)
            if roman is not None and not command:
                from personal_assistant.voice.hinglish_commands import to_english

                command = any(to_english(part) is not None for part in _after_wake(roman.text))
            # a reading near a Hinglish crisis phrase always gets the Hindi-script reading too, command or not
            # a plain yes / no that both models wrote the same way needs no third reading (a spoken approval
            # answer waited 3 s more for it)
            agreed = _plain_answer(tr.text) is not None and _plain_answer(tr.text) == _plain_answer(en.text)
            # likewise plain English words that both models wrote letter for letter ("Nevermind." and "Never
            # mind."): an unsure "never mind" to a spoken approval waited 10 s for two more readings
            agreed = agreed or (_plain_english(tr.text) and _letters(tr.text) == _letters(en.text))
            if (
                not agreed
                and not check_crisis(en.text)
                and (not command or _crisis_near(tr.text) or _crisis_near(en.text))
            ):
                bounded = getattr(self._secondary, "transcribe_bounded", None)
                try:
                    native = (bounded or self._secondary.transcribe)(audio, language="hi")
                except Exception as e:  # noqa: BLE001 - the finished readings may hold the crisis phrase: keep them
                    _log.warning("Hindi speech reading failed: %s", type(e).__name__)  # never the text
                    native_failed = True
            self.last_fallback_s = time.perf_counter() - t0
            self.fallback_calls += 1
        except Exception as e:  # noqa: BLE001 - never lose the primary result to the fallback
            _log.warning("second speech reading failed: %s", type(e).__name__)  # never the text
            return tr.model_copy(update={"second_reading_failed": True})
        return tr.model_copy(
            update={
                "alt_text": en.text or None,
                "alt_native_text": (native.text or None) if native else None,
                "alt_native_avg_logprob": native.avg_logprob if native else None,
                "alt_avg_logprob": en.avg_logprob,
                "alt_roman_text": (roman.text or None) if roman else None,
                "alt_roman_avg_logprob": roman.avg_logprob if roman else None,
                "second_reading_failed": native_failed,
            }
        )

    def _english_and_roman(self, audio: np.ndarray, tr: Transcript) -> tuple[Transcript, Transcript | None]:
        """The second model's English reading and, beside it, its Roman Hinglish reading: the same model with
               one line of Roman Hinglish as the prompt writes Hindi speech as "aaj mera kya plan hai" (sound error 0.19
        against 0.76 unprompted), which voice/hinglish_commands.py reads as a command.

               The two run side by side when the engine has two workers, so the turn waits for the slower one, not for both.
               Not taken for a plain yes / no, or when the first reading is plain English words (noise, an accent)."""
        sec = self._secondary
        side_by_side = getattr(sec, "num_workers", 1) >= 2
        on_gpu = (
            getattr(sec, "device", None) == "cuda"
        )  # a reading there is a fraction of a second: one after another
        want_roman = (
            self.roman
            and (side_by_side or on_gpu)
            and _plain_answer(tr.text) is None
            and not _plain_english(tr.text)
        )
        kw: dict[str, Any] = {"language": "en"}
        if getattr(sec, "takes_decode", False):
            kw["_decode"] = reading_decode(audio)
        if not want_roman:
            return sec.transcribe(audio, **kw), None
        if not side_by_side:
            en = sec.transcribe(audio, **kw)
            try:
                return en, sec.transcribe(audio, _prompt=ROMAN_PROMPT, **kw)
            except Exception:  # noqa: BLE001 - the Roman reading is an extra: the English one stands
                return en, None
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="stt-roman") as pool:
            fut = pool.submit(sec.transcribe, audio, _prompt=ROMAN_PROMPT, **kw)
            en = sec.transcribe(audio, **kw)
            try:
                roman: Transcript | None = fut.result(timeout=ROMAN_TIMEOUT_S)
            except Exception:  # noqa: BLE001 - the Roman reading is an extra: the English one stands
                roman = None
        return en, roman


class ParakeetSTT:
    """Parakeet TDT 0.6B v2 through parakeet-mlx (reads files only, so a private temp WAV is used)."""

    input_format = AudioFormat(sample_rate=16000)
    name = "parakeet-mlx"

    def __init__(self, model_dir: Path | str) -> None:
        self.model_dir = str(model_dir)
        self._model: Any = None

    def load(self) -> None:
        if self._model is None:
            from parakeet_mlx import from_pretrained

            self._model = from_pretrained(self.model_dir)

    def transcribe(
        self, audio: np.ndarray, *, language: str = "en", hotwords: list[str] | None = None
    ) -> Transcript:
        self.load()
        pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
        with tempfile.TemporaryDirectory(prefix="pa-stt-") as d:  # mode 0700
            wav = Path(d) / "utt.wav"
            fd = os.open(wav, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as raw, wave.open(raw, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(pcm)
            result = self._model.transcribe(str(wav))
        return Transcript(
            text=clean_text(str(result.text)),
            confidence=None,
            duration_s=len(audio) / 16000,
            engine=self.name,
        )
