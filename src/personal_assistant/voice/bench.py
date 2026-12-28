"""`pa voice-test`: TTS -> STT round trip, optional benchmark (speed, VRAM) and native-microphone check."""

from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from personal_assistant import paths, voice_switch
from personal_assistant.voice import cuda
from personal_assistant.voice import models as mm
from personal_assistant.voice import select as sel
from personal_assistant.voice.audio import resample
from personal_assistant.voice.segmenter import SentenceSegmenter
from personal_assistant.voice.session import FIRST_CHUNK_WORDS
from personal_assistant.voice.speak.voices import configured_voice

DEFAULT_TEXT = "Please remind me to call the dentist tomorrow at nine. Then check my goals for the week."


def vram_used_mb() -> int | None:
    try:
        cp = subprocess.run(  # noqa: S603
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        )  # fmt: skip
        return int(cp.stdout.strip().splitlines()[0])
    except Exception:
        return None


def _words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", s.lower())


def word_overlap(want: str, got: str) -> float:
    w, g = _words(want), _words(got)
    if not w:
        return 0.0
    # longest common subsequence over words, so order counts
    prev = [0] * (len(g) + 1)
    for a in w:
        cur = [0]
        for j, b in enumerate(g):
            cur.append(prev[j] + 1 if a == b else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1] / len(w)


def _pick_stt(plan: sel.EnginePlan, device: str) -> list[sel.EngineChoice]:
    cuda_c = next((c for c in plan.stt if c.device == "cuda"), None)
    cpu_c = next((c for c in plan.stt if c.device == "cpu"), None)
    first = plan.stt[0]
    if device == "cuda":
        return [cuda_c] if cuda_c else []
    if device == "cpu":
        return [cpu_c] if cpu_c else []
    if device == "both":
        return [c for c in (cuda_c, cpu_c) if c] or [first]
    return [first]


def run(*, mic: bool, bench_mode: bool, device: str, text: str | None, tts_engine: str | None = None) -> int:
    if device in ("auto", "cuda", "both"):
        cuda.ensure_cuda_libs()  # may re-exec once so CTranslate2 finds cublas/cudnn
    hw = sel.detect_hardware()
    from personal_assistant.contracts.settings import VoiceSettings

    plan = sel.plan_engines(hw, VoiceSettings(tts_engine=tts_engine))
    man = mm.load_manifest()
    for n in plan.notes:
        print(f"note: {n}")
    sentence = text or DEFAULT_TEXT
    result: dict[str, Any] = {
        "hardware": {
            "system": hw.system,
            "machine": hw.machine,
            "gpu": hw.gpu_name,
            "vram_total_mb": hw.vram_total_mb,
        },
        "sentence": sentence,
        "stt": [],
    }

    tts, tchoice, fails = sel.load_chain(plan.tts, lambda c: sel.build_tts(c, man))
    for f in fails:
        print(f"tts fallback: {f}")
    if tts is None or tchoice is None:
        print("FAIL: no TTS engine could be loaded (run `pa models fetch`)")
        return 1
    seg = SentenceSegmenter(first_chunk_words=FIRST_CHUNK_WORDS)
    sentences = seg.feed(sentence + " ") + seg.flush()
    voice = configured_voice()
    tts.synthesize("Warm up.", voice=voice)
    pieces: list[np.ndarray] = []
    times: list[float] = []
    for s in sentences:
        t0 = time.perf_counter()
        pieces.append(tts.synthesize(s, voice=voice))
        times.append(time.perf_counter() - t0)
    audio24 = np.concatenate(pieces)
    audio_s = audio24.shape[0] / tts.output_format.sample_rate
    result["tts"] = {
        "engine": tts.name,
        "first_chunk_s": round(times[0], 3),
        "first_chunk_text": sentences[0],
        "total_s": round(sum(times), 3),
        "audio_s": round(audio_s, 2),
        "rtf": round(sum(times) / audio_s, 3),
    }
    print(f"TTS {tts.name}: first chunk {sentences[0]!r} {times[0]:.2f}s, {audio_s:.1f}s of audio in {sum(times):.2f}s "
          f"(real-time factor {sum(times) / audio_s:.2f})")  # fmt: skip
    audio16 = resample(audio24, tts.output_format.sample_rate, 16000)

    rc = 0
    for choice in _pick_stt(plan, device):
        base = vram_used_mb()
        eng, used, fails = sel.load_stt([choice], man)
        entry: dict[str, Any] = {"requested": choice.label}
        for f in fails:
            print(f"STT FAILED {f}")
            entry["error"] = f
            rc = 1
        if eng is not None:
            eng.transcribe(audio16[:16000])  # warm-up
            t0 = time.perf_counter()
            tr = eng.transcribe(audio16)
            dt = time.perf_counter() - t0
            peak = vram_used_mb()
            overlap = word_overlap(sentence, tr.text)
            entry.update(
                engine=eng.name,
                seconds=round(dt, 3),
                audio_s=round(tr.duration_s, 2),
                rtf=round(dt / tr.duration_s, 3),
                vram_delta_mb=(peak - base) if (peak is not None and base is not None) else None,
                word_match=round(overlap, 3),
                transcript=tr.text,
            )
            print(f"STT {eng.name}: {dt:.2f}s for {tr.duration_s:.1f}s audio (RTF {dt / tr.duration_s:.2f}), "
                  f"VRAM delta {entry['vram_delta_mb']} MiB, word match {overlap:.0%}")  # fmt: skip
            print(f"  heard: {tr.text!r}")
            if overlap < 0.7:
                print("  FAIL: round trip below 70% word match")
                rc = 1
        result["stt"].append(entry)

    if bench_mode:
        out = paths.state_dir() / "voice-bench.json"
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(result, indent=1))
            print(f"bench written to {out}")
        except OSError as e:
            print(f"could not write bench file: {e}")
    if mic:
        rc = max(rc, _mic_check(plan, man, tts))
    return rc


def _mic_check(plan: sel.EnginePlan, man: dict[str, mm.ModelSpec], tts: Any) -> int:
    try:
        import sounddevice as sd  # type: ignore[import-not-found,import-untyped,unused-ignore]
    except Exception:
        print("FAIL: --mic needs the `native-audio` extra (sounddevice)")
        return 1
    stt, _, fails = sel.load_stt(plan.stt, man)
    if stt is None:
        print("FAIL: no STT engine: " + "; ".join(fails))
        return 1
    hold = voice_switch.Hold("jarvis")  # the microphone: never together with Freefall
    try:
        if not hold.take():
            print("FAIL: Freefall is on. Turn Jarvis on first (`pa resume`), then try again.")
            return 1
        print("Speak for 4 seconds...")
        rec = sd.rec(4 * 16000, samplerate=16000, channels=1, dtype="float32")
        sd.wait()
    except OSError as e:
        print(f"FAIL: the switch between Jarvis and Freefall cannot be used ({type(e).__name__})")
        return 1
    finally:
        hold.release()
    tr = stt.transcribe(rec.reshape(-1))
    print(f"heard: {tr.text!r}")
    if tr.text:
        sd.play(tts.synthesize(tr.text, voice=configured_voice()), samplerate=tts.output_format.sample_rate)
        sd.wait()
    return 0


def bench_path() -> Path:
    return paths.state_dir() / "voice-bench.json"


WER_SENTENCES = [
    "Add a task to call the accountant tomorrow.",
    "How many days until the spring deadline?",
    "What is on my calendar this afternoon?",
    "Remind me to take the parcel to the post office at five.",
    "You have three tasks today and one reminder.",
    "The meeting moved to four thirty on Friday.",
    "Please log twenty minutes of reading.",
    "Your focus score was eighty two percent yesterday.",
    "Mark the first task as done.",
    "I could not reach the server, try again in a minute.",
    "The invoice total is two thousand five hundred dollars.",
    "Open my notes about the investor update.",
    "Snooze that reminder for an hour.",
    "There are no new messages in the pipeline.",
    "Tomorrow looks quiet, with one call at noon.",
    "Check the weather before the evening walk.",
    "Your longest streak is twelve days.",
    "Send the summary to the team after lunch.",
    "Which leads need a follow up this week?",
    "Everything is up to date.",
]


def edit_distance(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate on lower-cased words; digits are spelled out by Whisper, so numbers are normalised first."""
    ref, hyp = _norm_words(reference), _norm_words(hypothesis)
    return edit_distance(ref, hyp) / max(1, len(ref))


_NUM = {
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "12": "twelve",
    "30": "thirty",
    "20": "twenty",
    "82": "eighty two",
}


def _norm_words(s: str) -> list[str]:
    out: list[str] = []
    for w in _words(s):
        out.extend(_NUM.get(w, w).split())
    return out


def run_wer(tts: Any, stt: Any, voice: str | None = None) -> float:
    """Mean round-trip WER for `voice` (default: the configured voice; Kokoro picks the language from its prefix)."""
    voice = voice or configured_voice()
    total = 0.0
    for sentence in WER_SENTENCES:
        audio = resample(tts.synthesize(sentence, voice=voice), tts.output_format.sample_rate, 16000)
        total += wer(sentence, stt.transcribe(audio).text)
    return total / len(WER_SENTENCES)


def wer_main(tts_engine: str | None) -> int:
    """`pa voice-test --wer [--tts ENGINE]`: mean round-trip WER (TTS -> Whisper) over WER_SENTENCES."""
    from personal_assistant.contracts.settings import VoiceSettings

    hw = sel.detect_hardware()
    plan = sel.plan_engines(hw, VoiceSettings(tts_engine=tts_engine))
    man = mm.load_manifest()
    cuda.preload_cuda_libs()
    stt, _, f1 = sel.load_stt(plan.stt, man)
    tts, tc, f2 = sel.load_chain(plan.tts, lambda c: sel.build_tts(c, man))
    if stt is None or tts is None or tc is None:
        print("FAIL: " + "; ".join([*f1, *f2]))
        return 1
    print(
        f"WER {tts.name} ({tc.label}) -> {stt.name}: {run_wer(tts, stt):.3f} over {len(WER_SENTENCES)} sentences"
    )
    return 0
