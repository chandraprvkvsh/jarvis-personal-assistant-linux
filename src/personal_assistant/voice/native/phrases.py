"""The voice daemon's fixed phrases in the user's Kokoro voice (af_heart / af_bella), rendered once and cached.

The daemon (`pa voice`) has no speech engine of its own: replies are synthesised by `pa serve`. Its own lines (microphone
missing, link down, noisy room, computer hot) used to be rendered with espeak-ng, a mechanical voice the user found
irritating. Now:

- the fixed lines (`FIXED_PHRASES`) are rendered with Kokoro in the user's chosen voice and stored as raw float32 at the
  sink rate under `<data dir>/voice-phrases/<voice>/` (folder 0700, files 0600, names = hash of voice + text);
- `pa voice warm` renders the missing ones; `pa voice` starts the same render in the background (a separate, niced
  process, so the daemon never loads Kokoro) the first time it finds some missing;
- a line that is not cached (or Kokoro is unavailable) becomes a short generated tone, never another voice;
- espeak is used only when the user sets PA_VOICE_ALLOW_ESPEAK=1 (`espeak_allowed`), and then only as a fallback.
"""

from __future__ import annotations

import hashlib
import os
import stat
import sys
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

from personal_assistant.voice.native import earcons
from personal_assistant.voice.native.frames import OUT_RATE

ALLOW_ESPEAK_ENV = "PA_VOICE_ALLOW_ESPEAK"
DEFAULT_VOICE = "af_heart"
MAX_PHRASE_BYTES = OUT_RATE * 4 * 20  # 20 s of float32: anything bigger is not one of ours
_SAFE_VOICE = set("abcdefghijklmnopqrstuvwxyz_0123456789")

# Every line the daemon itself may say. Kept here (not imported) so the cache module has no daemon dependency; a test
# checks that each daemon line is in this list.
FIXED_PHRASES: tuple[str, ...] = (
    "I can't hear you: the microphone is missing.",
    "I can't hear you: another app is holding the microphone.",
    "I've lost the connection to the assistant. I'll keep trying.",
    "My language model can't be reached right now.",
    "Noisy room; wake word paused for 5 minutes. Use the hotkey.",
    "The computer is hot; wake listening paused until it cools. Push to talk still works.",
    "Cooled down; wake listening resumed.",
)


def espeak_allowed() -> bool:
    """The user's explicit opt-in to the espeak fallback voice. Off unless PA_VOICE_ALLOW_ESPEAK=1."""
    return os.environ.get(ALLOW_ESPEAK_ENV, "").strip() == "1"


def _voice_ok(voice: str) -> str:
    v = (voice or DEFAULT_VOICE).strip()
    return v if v and set(v) <= _SAFE_VOICE and len(v) <= 40 else DEFAULT_VOICE


class PhraseCache:
    """Rendered fixed phrases for one voice. Reads never follow links and refuse anything not a private regular file of
    ours with a whole number of float32 samples; writes are atomic (temp file + rename) with mode 0600."""

    def __init__(self, root: Path | None = None, voice: str = DEFAULT_VOICE) -> None:
        if root is None:
            from personal_assistant import paths

            root = paths.data_dir() / "voice-phrases"
        self.voice = _voice_ok(voice)
        self.folder = Path(root) / self.voice
        self._mem: dict[str, np.ndarray] = {}

    def path_for(self, text: str) -> Path:
        h = hashlib.sha256(f"{self.voice}\0{OUT_RATE}\0{text}".encode()).hexdigest()[:24]
        return self.folder / f"{h}.f32"

    def get(self, text: str) -> np.ndarray | None:
        if text in self._mem:
            return self._mem[text]
        p = self.path_for(text)
        try:
            fd = os.open(p, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
        except OSError:
            return None
        try:
            st = os.fstat(fd)
            if (
                not stat.S_ISREG(st.st_mode)
                or st.st_uid != os.getuid()
                or st.st_mode & 0o077
                or st.st_size == 0
                or st.st_size % 4
                or st.st_size > MAX_PHRASE_BYTES
            ):
                return None
            data = b""
            while len(data) < st.st_size and (chunk := os.read(fd, st.st_size - len(data))):
                data += chunk
        except OSError:
            return None
        finally:
            os.close(fd)
        if len(data) != st.st_size:
            return None
        pcm = np.frombuffer(data, dtype="<f4").astype(np.float32)
        if not np.all(np.isfinite(pcm)):
            return None
        self._mem[text] = pcm
        return pcm

    def put(self, text: str, pcm: np.ndarray) -> None:
        self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.folder, 0o700)
        os.chmod(self.folder.parent, 0o700)
        data = np.asarray(pcm, dtype="<f4").tobytes()
        if not data or len(data) > MAX_PHRASE_BYTES:
            raise ValueError("phrase audio is empty or too long")
        target = self.path_for(text)
        tmp = target.with_suffix(f".{os.getpid()}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            view = memoryview(data)
            while view:
                view = view[os.write(fd, view) :]
        finally:
            os.close(fd)
        os.replace(tmp, target)
        self._mem.pop(text, None)

    def missing(self, texts: Iterable[str] = FIXED_PHRASES) -> list[str]:
        return [t for t in texts if self.get(t) is None]

    def warm(
        self, render: Callable[[str], np.ndarray | None], texts: Iterable[str] = FIXED_PHRASES
    ) -> dict[str, int]:
        """Render and store the missing phrases. Counts only (never the text)."""
        out = {"rendered": 0, "failed": 0, "cached": 0}
        for t in texts:
            if self.get(t) is not None:
                out["cached"] += 1
                continue
            try:
                pcm = render(t)
            except Exception:
                pcm = None
            if pcm is None or not np.asarray(pcm).size:
                out["failed"] += 1
                continue
            self.put(t, pcm)
            out["rendered"] += 1
        return out


def kokoro_renderer(voice: str = DEFAULT_VOICE) -> Callable[[str], np.ndarray | None] | None:
    """Kokoro int8 on the CPU in the user's voice, resampled to the sink rate; None when Kokoro or its model files are
    not available (then the daemon plays tones)."""
    try:
        from personal_assistant.voice import models as mm
        from personal_assistant.voice import select as sel

        manifest = mm.load_manifest()
        if "kokoro-int8" not in manifest or not mm.verify(manifest["kokoro-int8"]).ok:
            return None
        eng = sel.build_tts(sel.EngineChoice("kokoro", "kokoro-int8"), manifest)
        eng.load()
    except Exception:
        return None
    v = _voice_ok(voice)
    src = eng.output_format.sample_rate

    def render(text: str) -> np.ndarray | None:
        pcm = np.asarray(eng.synthesize(text, voice=v), dtype=np.float32)
        if src != OUT_RATE and pcm.size:
            n = int(round(pcm.size * OUT_RATE / src))
            pcm = np.interp(np.linspace(0, pcm.size - 1, n), np.arange(pcm.size), pcm).astype(np.float32)
        return (pcm * 0.8).astype(np.float32)

    return render


class Speaker:
    """Say one daemon line: the cached Kokoro rendering if there is one, else (only with PA_VOICE_ALLOW_ESPEAK=1) espeak,
    else a short tone. Returns 'spoken' or 'tone'."""

    def __init__(
        self,
        cache: PhraseCache,
        play_speech: Callable[[np.ndarray], None],
        play_effect: Callable[[np.ndarray], None],
    ) -> None:
        self.cache, self.play_speech, self.play_effect = cache, play_speech, play_effect

    def render(self, text: str) -> np.ndarray | None:
        pcm = self.cache.get(text)
        if pcm is None and espeak_allowed():
            from personal_assistant.voice.native.spoken_errors import espeak_pcm

            pcm = espeak_pcm(text)
        return pcm

    def __call__(self, text: str) -> str:
        pcm = self.render(text)
        if pcm is not None and pcm.size:
            self.play_speech(pcm)
            return "spoken"
        self.play_effect(earcons.error_tone())
        return "tone"


def warm_in_background(voice: str, cache: PhraseCache | None = None) -> bool:
    """First run: render the missing phrases in a separate niced process (`pa voice warm --voice V`), so the daemon never
    loads Kokoro itself. Nothing when all are cached or the Kokoro model is not downloaded. True when a process started."""
    import subprocess

    c = cache or PhraseCache(voice=voice)
    if not c.missing():
        return False
    try:
        from personal_assistant.voice import models as mm

        manifest = mm.load_manifest()
        if "kokoro-int8" not in manifest or not mm.verify(manifest["kokoro-int8"]).ok:
            return False
    except Exception:
        return False
    try:
        subprocess.Popen(  # noqa: S603 - fixed argv, our own interpreter and module
            [sys.executable, "-m", "personal_assistant.voice.native.phrases", "warm", "--voice", c.voice],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            preexec_fn=lambda: os.nice(19),  # noqa: PLW1509 - only sets niceness in the child
            start_new_session=True,
        )
    except OSError:
        return False
    return True


def warm_command(voice: str | None = None, *, quiet: bool = False) -> int:
    """`pa voice warm`: render the fixed phrases in the user's voice. Exit 0 when all are cached, 3 when Kokoro is
    unavailable (the daemon then plays tones)."""
    v = _voice_ok(voice or _saved_voice())
    cache = PhraseCache(voice=v)
    if not cache.missing():
        if not quiet:
            print(f"voice phrases: all {len(FIXED_PHRASES)} cached for {v} ({cache.folder})")
        return 0
    render = kokoro_renderer(v)
    if render is None:
        if not quiet:
            print(
                "voice phrases: Kokoro is not available (pa models fetch kokoro-int8); the daemon will play tones"
            )
        return 3
    got = cache.warm(render)
    if not quiet:
        print(
            f"voice phrases for {v}: {got['rendered']} rendered, {got['cached']} already cached, {got['failed']} failed"
        )
    return 0 if got["failed"] == 0 else 1


def _saved_voice() -> str:
    """The voice from the shared voice settings (`pa voice set voice ...`), else af_heart."""
    try:
        import sqlite3

        from personal_assistant import paths
        from personal_assistant.contracts.settings import AppSettings

        db = paths.db_path()
        if not db.exists():
            return DEFAULT_VOICE
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=2)
        try:
            row = con.execute("SELECT value_json FROM settings WHERE key='app'").fetchone()
        finally:
            con.close()
        return AppSettings.model_validate_json(row[0]).voice.voice if row else DEFAULT_VOICE
    except Exception:
        return DEFAULT_VOICE


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m personal_assistant.voice.native.phrases")
    ap.add_argument("cmd", choices=["warm"])
    ap.add_argument("--voice", default=None)
    a = ap.parse_args(argv)
    return warm_command(a.voice, quiet=True)


if __name__ == "__main__":
    raise SystemExit(main())
