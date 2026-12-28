"""`pa voice say "text" [--voice V --speed S]`: audition a voice (and a respelling) without the daemon.

Registered by cli.py after the native voice commands; it adds a `say` sub-command to the `voice` parser.
"""

from __future__ import annotations

import argparse
import wave
from pathlib import Path
from typing import Any

import numpy as np

from personal_assistant.voice.speak.normalise import normalise_for_speech
from personal_assistant.voice.speak.voices import FEMALE_VOICES, configured_voice, safe_voice_name


def check_voice(voice: str, *, all_voices: bool) -> str | None:
    """An error message, or None when the voice may be used."""
    if not safe_voice_name(voice):
        return f"invalid voice name {voice!r}"
    if not all_voices and voice not in FEMALE_VOICES:
        return (
            f"{voice} is not in the female allowlist ({', '.join(FEMALE_VOICES)}); add --all-voices to use it"
        )
    return None


def render(tts: Any, text: str, *, voice: str, speed: float) -> tuple[str, np.ndarray]:
    """(normalised text, audio) for `text`; the user's own words, so approval words are kept."""
    from personal_assistant.voice.segmenter import SentenceSegmenter

    spoken = normalise_for_speech(text, strip_approval=False)
    seg = SentenceSegmenter()
    sentences = seg.feed(spoken + " ") + seg.flush()
    pcm = [tts.synthesize(s, voice=voice, speed=speed) for s in sentences]
    return spoken, (np.concatenate(pcm) if pcm else np.zeros(0, dtype=np.float32))


def write_wav(path: Path, pcm: np.ndarray, rate: int) -> None:
    data = (np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(data)


def _load_tts() -> Any:
    from personal_assistant.contracts.settings import VoiceSettings
    from personal_assistant.voice import models as mm
    from personal_assistant.voice import select as sel

    plan = sel.plan_engines(sel.detect_hardware(), VoiceSettings())
    man = mm.load_manifest()
    tts, _, fails = sel.load_chain(plan.tts, lambda c: sel.build_tts(c, man))
    if tts is None:
        raise RuntimeError("no TTS engine could be loaded (run `pa models fetch`): " + "; ".join(fails))
    return tts


def _say(args: argparse.Namespace) -> int:
    voice = args.voice or configured_voice()
    err = check_voice(voice, all_voices=args.all_voices)
    if err:
        print(f"error: {err}")
        return 2
    if not 0.5 <= args.speed <= 2.0:
        print("error: --speed must be between 0.5 and 2.0")
        return 2
    try:
        tts = _load_tts()
        spoken, pcm = render(tts, args.text, voice=voice, speed=args.speed)
    except Exception as e:
        print(f"error: {type(e).__name__}: {e}")
        return 1
    print(f"{voice} at {args.speed}x says: {spoken}")
    rate = tts.output_format.sample_rate
    if args.out:
        write_wav(Path(args.out), pcm, rate)
        print(f"wrote {args.out}")
        return 0
    try:
        import sounddevice as sd  # type: ignore[import-not-found,import-untyped,unused-ignore]
    except Exception:
        print("error: playing needs the `native-audio` extra (sounddevice); use --out FILE.wav instead")
        return 3
    sd.play(pcm, samplerate=rate)
    sd.wait()
    return 0


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    voice = subparsers.choices.get("voice")
    if voice is None:
        return
    action = next((a for a in voice._actions if isinstance(a, argparse._SubParsersAction)), None)
    if action is None:
        return
    p = action.add_parser("say", help="speak a sentence in a chosen voice (audition a voice or a respelling)")
    p.add_argument("text")
    p.add_argument(
        "--voice", default=None, help=f"one of {', '.join(FEMALE_VOICES)} (default: the saved voice)"
    )
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--out", default=None, metavar="FILE.wav", help="write a WAV file instead of playing")
    p.add_argument("--all-voices", action="store_true", help="allow voices outside the female allowlist")
    p.add_argument("--socket", default=None, help=argparse.SUPPRESS)
    p.set_defaults(func=_say)
