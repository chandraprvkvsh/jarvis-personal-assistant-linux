"""Spoken daemon errors: one short line aloud (or a distinct tone when no speech engine works) in addition to the
desktop notification, for problems the user cannot see without a screen: microphone missing or busy, the link to
the assistant down, the model host unreachable, speech synthesis failing.

Rate limits so it cannot nag: each kind at most once per `PER_KIND_S` (10 min), any spoken error at most once per
`GLOBAL_S` (60 s). In quiet hours, while another voice tool is speaking, or when the speaker itself is broken, the
sound is skipped (the notification still goes out). The spoken line is the user's Kokoro voice, pre-rendered once
(`phrases.py`, `pa voice warm`) and played through the daemon's own sink, so it goes to the chosen output and the mic is
gated while it plays. Not rendered yet, or Kokoro unavailable: a short tone. espeak only with PA_VOICE_ALLOW_ESPEAK=1.
"""

from __future__ import annotations

import io
import shutil
import subprocess
import time
import wave
from collections.abc import Callable
from typing import Any

import numpy as np

from personal_assistant.voice.native import earcons
from personal_assistant.voice.native.frames import OUT_RATE

PER_KIND_S = 600.0
GLOBAL_S = 60.0
LOCAL_UTT = 0xFFFF_FF00  # a sink utterance id the server never uses: the mic gate covers the spoken error

LINES = {
    "mic_missing": "I can't hear you: the microphone is missing.",
    "mic_busy": "I can't hear you: another app is holding the microphone.",
    "link_down": "I've lost the connection to the assistant. I'll keep trying.",
    "model_down": "My language model can't be reached right now.",
    "tts_failed": "",  # speech synthesis is what failed: tone only
}
NOTIFY = {
    "mic_missing": "The microphone is unavailable; retrying.",
    "mic_busy": "The microphone is busy in another app; retrying.",
    "link_down": "Lost the connection to the assistant; reconnecting.",
    "model_down": "The language model host is unreachable; quick commands still work.",
    "tts_failed": "Speech synthesis failed; replies are on screen only.",
}
_BUSY_HINTS = ("busy", "unavailable", "-9985", "device or resource busy", "in use")


def mic_error_kind(err: str) -> str:
    low = err.lower()
    return "mic_busy" if any(h in low for h in _BUSY_HINTS) else "mic_missing"


def espeak_pcm(
    text: str, *, exe: str | None = None, run: Callable[..., Any] | None = None
) -> np.ndarray | None:
    """Render `text` with espeak-ng to float32 at the sink rate; None when the user has not allowed espeak
    (PA_VOICE_ALLOW_ESPEAK=1), or espeak-ng is missing or fails."""
    from personal_assistant.voice.native.phrases import espeak_allowed

    if not espeak_allowed():
        return None
    run = run or subprocess.run
    path = exe or shutil.which("espeak-ng")
    if not path or not text:
        return None
    try:
        out = run([path, "--stdout", "-s", "165", text], capture_output=True, timeout=10, check=False)  # noqa: S603
        if out.returncode != 0 or not out.stdout:
            return None
        with wave.open(io.BytesIO(out.stdout)) as w:
            rate, n = w.getframerate(), w.getnframes()
            raw = w.readframes(n)
            if w.getsampwidth() != 2:
                return None
            ch = w.getnchannels()
    except Exception:
        return None
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    if rate != OUT_RATE and pcm.size:
        t_new = np.arange(int(pcm.size * OUT_RATE / rate)) / OUT_RATE
        pcm = np.interp(t_new, np.arange(pcm.size) / rate, pcm).astype(np.float32)
    return (pcm * 0.8).astype(np.float32)


_CACHE: Any = None


def _cached_render(text: str) -> np.ndarray | None:
    """The line in the user's Kokoro voice from the phrase cache (espeak only when allowed); None = tone."""
    global _CACHE
    from personal_assistant.voice.native import phrases

    if _CACHE is None:
        _CACHE = phrases.PhraseCache(voice=phrases._saved_voice())
    return phrases.Speaker(_CACHE, lambda p: None, lambda p: None).render(text)


class ErrorAnnouncer:
    def __init__(
        self,
        *,
        notifier: Any,
        play_speech: Callable[[np.ndarray], None],
        play_effect: Callable[[np.ndarray], None],
        render: Callable[[str], np.ndarray | None] | None = None,  # None: the Kokoro phrase cache
        clock: Callable[[], float] = time.monotonic,
        quiet: Callable[[], bool] = lambda: False,
        can_sound: Callable[[], bool] = lambda: True,
    ) -> None:
        self.notifier = notifier
        self.play_speech, self.play_effect = play_speech, play_effect
        self.render = render or _cached_render
        self.clock, self.quiet, self.can_sound = clock, quiet, can_sound
        self._last_kind: dict[str, float] = {}
        self._last_any = float("-inf")
        self._cache: dict[str, np.ndarray | None] = {}
        self.log: list[tuple[str, str]] = []  # (kind, how): for tests and `pa voice status`

    def report(self, kind: str, *, notify: bool = True, sound: bool = True, urgency: str = "normal") -> str:
        """Announce one error. Returns how: 'spoken', 'tone', 'notified' (sound skipped) or 'limited'.
        `sound=False` when the server already said it aloud (model down: its own spoken line)."""
        now = self.clock()
        if now - self._last_kind.get(kind, float("-inf")) < PER_KIND_S:
            return "limited"
        self._last_kind[kind] = now
        if notify:
            try:
                self.notifier.notify("Voice", NOTIFY.get(kind, kind), urgency=urgency)
            except Exception:
                pass
        how = "notified"
        if sound and now - self._last_any >= GLOBAL_S and not self.quiet() and self.can_sound():
            line = LINES.get(kind, "")
            pcm = None
            if line:
                if line not in self._cache:
                    self._cache[line] = self.render(line)
                pcm = self._cache[line]
            if pcm is not None and pcm.size:
                self.play_speech(pcm)
                how = "spoken"
            else:
                self.play_effect(earcons.error_tone())
                how = "tone"
            self._last_any = now
        self.log.append((kind, how))
        return how
