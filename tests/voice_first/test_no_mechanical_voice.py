"""Item 1: every spoken line is the user's Kokoro female voice or a short generated tone. espeak (the mechanical
voice the user finds irritating) is never used unless PA_VOICE_ALLOW_ESPEAK=1.

- structural: every call that names espeak (or spd-say) sits in a function that first checks `espeak_allowed`;
- behavioural: with the variable unset nothing runs a speech program, the engine chain has no espeak, the daemon's fixed
  phrases come from the on-disk Kokoro cache or become a tone;
- cache: 0600 files in a 0700 folder under the data dir, keyed by voice and text, rendered once (`pa voice warm`);
- heat notice: wake listening pauses above `heat_pause_c` (default 92), and the spoken notice is at most once per 10 min.
"""

from __future__ import annotations

import ast
import asyncio
import os
import stat
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from personal_assistant.coexist.config import CoexistConfig
from personal_assistant.coexist.heat import HeatGuard
from personal_assistant.voice.native import cli as ncli
from personal_assistant.voice.native import phrases, spoken_errors
from personal_assistant.voice.native.wake import NOISY_MESSAGE

SRC = Path(__file__).resolve().parents[2] / "src" / "personal_assistant"
GATED = {
    ("voice/tts.py", "EspeakTTS.load"),
    ("voice/tts.py", "EspeakTTS.synthesize"),
    ("voice/native/spoken_errors.py", "espeak_pcm"),
    ("voice/doctor.py", "_espeak_check"),
    ("voice/select.py", "plan_engines"),
}


@pytest.fixture(autouse=True)
def _no_espeak_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PA_VOICE_ALLOW_ESPEAK", raising=False)


def _speech_literals(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            v = sub.value.lower()
            if v in ("espeak", "espeak-ng", "spd-say") or v.startswith("espeak-ng "):
                return True
    return False


def _calls_with_speech_programs() -> set[tuple[str, str]]:
    """(file, Class.func) of every function containing a CALL whose arguments name a speech program."""
    found: set[tuple[str, str]] = set()
    for f in SRC.rglob("*.py"):
        tree = ast.parse(f.read_text(), str(f))
        rel = str(f.relative_to(SRC))

        def visit(node: ast.AST, prefix: str, rel: str = rel) -> None:
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.ClassDef):
                    visit(child, f"{prefix}{child.name}.", rel)
                elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    name = f"{prefix}{child.name}"
                    for call in ast.walk(child):
                        if isinstance(call, ast.Call) and any(
                            _speech_literals(a) for a in [*call.args, *call.keywords]
                        ):
                            found.add((rel, name))
                    visit(child, f"{name}.", rel)
                else:
                    visit(child, prefix, rel)

        visit(tree, "")
    return found


def test_structural_every_speech_program_call_is_gated() -> None:
    found = _calls_with_speech_programs()
    assert found <= GATED, f"speech program called outside the gated functions: {sorted(found - GATED)}"
    for rel, qual in GATED & found:
        tree = ast.parse((SRC / rel).read_text())
        parts = qual.split(".")
        node: Any = tree
        for p in parts:
            node = next(
                n
                for n in ast.walk(node)
                if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == p
            )
        src = ast.unparse(node)
        assert "espeak_allowed()" in src, f"{rel}:{qual} must check espeak_allowed() first"
    assert not hasattr(ncli, "local_speaker"), "the direct espeak/spd-say/say speaker is gone"


def test_user_visible_text_never_says_local_speech_uses_espeak() -> None:
    roots = [SRC, SRC.parents[1] / "docs", SRC.parents[1] / "README.md"]
    for r in roots:
        files = [r] if r.is_file() else [*r.rglob("*.py"), *r.rglob("*.md"), *r.rglob("*.html")]
        for f in files:
            assert "Local speech uses espeak-ng" not in f.read_text(errors="replace"), f


def test_nothing_runs_a_speech_program_by_default(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    ran: list[Any] = []

    def refuse(name: str) -> Any:
        def run(*a: Any, **k: Any) -> None:
            ran.append(a)
            pytest.fail(name)

        return run

    monkeypatch.setattr(subprocess, "run", refuse("subprocess.run"))
    monkeypatch.setattr(subprocess, "Popen", refuse("subprocess.Popen"))
    assert spoken_errors.espeak_pcm("hello", exe="/usr/bin/espeak-ng") is None
    from personal_assistant.voice.tts import EspeakTTS

    with pytest.raises(RuntimeError, match="PA_VOICE_ALLOW_ESPEAK"):
        EspeakTTS("/usr/bin/espeak-ng").load()

    class Sink:
        def __init__(self) -> None:
            self.speech: list[np.ndarray] = []
            self.effects: list[np.ndarray] = []

    s = Sink()
    speak = phrases.Speaker(
        phrases.PhraseCache(tmp_path / "c", "af_heart"), s.speech.append, s.effects.append
    )
    for line in phrases.FIXED_PHRASES:
        assert speak(line) == "tone"
    assert speak("Some text that is not a fixed phrase") == "tone"
    assert len(s.effects) == len(phrases.FIXED_PHRASES) + 1 and not s.speech and not ran


def test_engine_chain_has_no_espeak_unless_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    from personal_assistant.contracts.settings import VoiceSettings
    from personal_assistant.voice import select as sel

    hw = sel.HardwareInfo(system="Linux", machine="x86_64")
    for s in (VoiceSettings(), VoiceSettings(tts_engine="espeak")):
        kinds = [c.kind for c in sel.plan_engines(hw, s).tts]
        assert "espeak" not in kinds and kinds[0].startswith("kokoro"), kinds
    monkeypatch.setenv("PA_VOICE_ALLOW_ESPEAK", "1")
    assert [c.kind for c in sel.plan_engines(hw).tts][-1] == "espeak"


def test_every_daemon_phrase_is_a_fixed_cached_phrase() -> None:
    from personal_assistant.voice.native import daemon as dmod

    lines = {v for v in spoken_errors.LINES.values() if v}
    assert lines <= set(phrases.FIXED_PHRASES)
    assert {NOISY_MESSAGE, dmod.HEAT_PAUSE_LINE, dmod.HEAT_RESUME_LINE} <= set(phrases.FIXED_PHRASES)


def test_cache_is_private_keyed_by_voice_and_rendered_once(tmp_path: Path) -> None:
    calls: list[str] = []

    def render(text: str) -> np.ndarray:
        calls.append(text)
        return np.linspace(-0.5, 0.5, 480, dtype=np.float32)

    c = phrases.PhraseCache(tmp_path / "voice-phrases", "af_heart")
    assert c.missing() == list(phrases.FIXED_PHRASES)
    got = c.warm(render)
    assert got == {"rendered": len(phrases.FIXED_PHRASES), "failed": 0, "cached": 0}
    assert c.warm(render)["rendered"] == 0 and len(calls) == len(phrases.FIXED_PHRASES)
    d = c.folder
    assert stat.S_IMODE(d.stat().st_mode) == 0o700
    files = list(d.iterdir())
    assert files and all(stat.S_IMODE(f.stat().st_mode) == 0o600 for f in files)
    pcm = c.get(NOISY_MESSAGE)
    assert pcm is not None and pcm.dtype == np.float32 and pcm.size == 480
    assert phrases.PhraseCache(tmp_path / "voice-phrases", "af_bella").get(NOISY_MESSAGE) is None  # per voice
    # a damaged, loose or swapped file is ignored on the next read (tone), never trusted
    f = c.path_for(NOISY_MESSAGE)
    f.write_bytes(b"\x00\x01\x02")
    assert phrases.PhraseCache(tmp_path / "voice-phrases", "af_heart").get(NOISY_MESSAGE) is None
    f.write_bytes(np.ones(8, dtype="<f4").tobytes())
    f.chmod(0o644)
    assert phrases.PhraseCache(tmp_path / "voice-phrases", "af_heart").get(NOISY_MESSAGE) is None
    f.unlink()
    f.symlink_to(c.path_for(spoken_errors.LINES["link_down"]))
    assert phrases.PhraseCache(tmp_path / "voice-phrases", "af_heart").get(NOISY_MESSAGE) is None


def test_default_cache_lives_under_the_data_dir() -> None:
    from personal_assistant import paths

    c = phrases.PhraseCache(voice="af_heart")
    assert c.folder == paths.data_dir() / "voice-phrases" / "af_heart"


def test_cached_phrase_is_spoken_in_the_kokoro_voice(tmp_path: Path) -> None:
    c = phrases.PhraseCache(tmp_path / "p", "af_heart")
    c.warm(lambda text: np.full(240, 0.1, dtype=np.float32))
    speech: list[np.ndarray] = []
    effects: list[np.ndarray] = []
    speak = phrases.Speaker(c, speech.append, effects.append)
    assert speak(NOISY_MESSAGE) == "spoken" and speech and not effects


def test_error_announcer_default_render_uses_the_cache_not_espeak(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("no speech program"))
    played: list[str] = []

    class N:
        def notify(self, *a: Any, **k: Any) -> None:
            pass

    a = spoken_errors.ErrorAnnouncer(
        notifier=N(),
        play_speech=lambda p: played.append("speech"),
        play_effect=lambda p: played.append("tone"),
    )
    assert a.report("mic_missing") == "tone" and played == ["tone"]


def test_sink_speaker_plays_cache_or_tone_and_never_espeak(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("no speech program"))
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("no speech program"))

    class Buf:
        def __init__(self) -> None:
            self.w: list[Any] = []

        def write(self, utt: int, pcm: np.ndarray) -> None:
            self.w.append((utt, pcm.size))

    class Sink:
        def __init__(self) -> None:
            self.buffer = Buf()
            self.fx: list[int] = []

        def effect(self, pcm: np.ndarray) -> None:
            self.fx.append(pcm.size)

    sink = Sink()
    cache = phrases.PhraseCache(tmp_path / "p", "af_heart")
    speak = ncli._sink_speaker(sink, cache)
    speak(NOISY_MESSAGE)
    assert sink.fx and not sink.buffer.w
    cache.warm(lambda t: np.full(100, 0.1, dtype=np.float32))
    speak(NOISY_MESSAGE)
    assert sink.buffer.w == [(spoken_errors.LOCAL_UTT, 100)]


# ---------------------------------------------------------------------------- heat


def test_heat_defaults_pause_at_92_not_below_90() -> None:
    assert CoexistConfig().heat_pause_c == 92.0 and CoexistConfig().heat_resume_c == 80.0
    g = HeatGuard(lambda: 91.0)
    assert g.pause_c == 92.0 and g.update() is None and not g.paused
    temps = iter([89.0, 90.0, 91.9, 92.5])
    g = HeatGuard(lambda: next(temps))
    assert [g.update() for _ in range(4)] == [None, None, None, "pause"]


def test_heat_notice_is_spoken_at_most_once_per_ten_minutes(tmp_path: Path) -> None:
    from .helpers import make_daemon

    async def go() -> None:
        temps = iter([93.0, 79.0, 93.0, 79.0, 93.0])
        d, _, clock, said = make_daemon(tmp_path, heat=HeatGuard(lambda: next(temps)))
        await d._heat_step(d.heat.update())  # pause: spoken
        clock.t += 60
        await d._heat_step(d.heat.update())  # resume: within 10 min, not spoken
        clock.t += 60
        await d._heat_step(d.heat.update())  # pause again: within 10 min, not spoken
        assert d._heat_paused
        from personal_assistant.voice.native.daemon import HEAT_PAUSE_LINE

        assert said == [HEAT_PAUSE_LINE]
        clock.t += 600
        await d._heat_step(d.heat.update())  # resume: 10 min later, spoken
        assert len(said) == 2
        assert not d._heat_paused

    asyncio.run(go())


def test_os_environ_untouched_by_the_cache(tmp_path: Path) -> None:
    before = dict(os.environ)
    phrases.PhraseCache(tmp_path / "p", "af_heart").warm(lambda t: None)
    assert dict(os.environ) == before
