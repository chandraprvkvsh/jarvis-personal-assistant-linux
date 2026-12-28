"""`pa doctor --coexist`: the conflict matrix from, observed live (read-only), each with its fix."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from personal_assistant.coexist import hotkey, streams, vram, wordlist
from personal_assistant.coexist.config import CoexistConfig
from personal_assistant.coexist.heat import read_cpu_temp_c
from personal_assistant.coexist.runner import Runner, default_runner
from personal_assistant.voice.native import wake
from personal_assistant.voice.native.arbiter import Arbiter, SpeechLock

# Vocalinux's PipeWire name, as observed: the generic name of any Python program using ALSA.
VOCALINUX_APP = "PipeWire ALSA [python3.12]"


@dataclass(frozen=True)
class Check:
    name: str
    status: str  # ok | warn | fail | info
    detail: str
    fix: str = ""


def check_hotkeys(run: Runner, pa: str | None) -> list[Check]:
    st = hotkey.read_state(run)
    if not st.available:
        return [Check("hotkeys", "info", "GNOME shortcuts not readable (not GNOME, or gsettings missing)",
                      "macOS: pa hotkey --print shows the Shortcuts steps")]  # fmt: skip
    out = [
        Check(
            "hotkeys: existing",
            "info",
            "; ".join(f"{s.binding} -> {s.name or s.path}" for s in st.slots) or "none",
        )
    ]
    for v in hotkey.evaluate(st, hotkey.wanted(hotkey.pa_command(pa))):
        if v.status == "installed":
            out.append(Check(f"hotkey {v.want.binding}", "ok", f"installed for {v.want.command}"))
        elif v.status == "free":
            out.append(Check(f"hotkey {v.want.binding}", "warn", "free but not installed",
                             "pa hotkey --install --dry-run, then --install --yes"))  # fmt: skip
        elif v.status == "outdated":
            out.append(Check(f"hotkey {v.want.binding}", "fail", v.detail,
                             "pa hotkey --install --replace --dry-run, then with --yes"))  # fmt: skip
        else:
            out.append(Check(f"hotkey {v.want.binding}", "fail", v.detail,
                             "pa hotkey --install --ptt-binding <other> --stop-binding <other>"))  # fmt: skip
    if not shutil.which("pa") and not pa:
        out.append(Check("pa path", "warn", "`pa` is not on PATH, so a shortcut would run the bare name",
                         "pa hotkey --install --pa /absolute/path/to/pa"))  # fmt: skip
    return out


def check_clients(arb: Arbiter, snap: list[streams.Stream] | None, cfg: CoexistConfig) -> list[Check]:
    if snap is None:
        return [Check("audio clients", "warn", "pw-dump unavailable: other microphone users unknown (announcements queue)",
                      "install pipewire-bin (pw-dump)")]  # fmt: skip
    s = arb.state
    out: list[Check] = []
    if s.capture_clients:
        idle_note = (
            " Vocalinux keeps its microphone stream open while idle, so hands-free listening would stay paused."
            if "vocalinux" in s.capture_clients and s.mic_yield  # not once always_open lists it
            else ""
        )
        out.append(Check("other capture clients", "warn" if s.mic_yield else "info",
                         f"{', '.join(s.capture_clients)} capturing; wake listener {'would yield' if s.mic_yield else 'not yielding'}.{idle_note}",
                         "if that is not wanted: pa voice set coexist always-open vocalinux (or Settings > Voice)"
                         if s.mic_yield else ""))  # fmt: skip
    else:
        out.append(
            Check("other capture clients", "ok", "none of " + ", ".join(cfg.yield_to) + " is capturing")
        )
    others = [x for x in snap if x.direction == "capture" and x.running and not streams.is_ours(x, arb._pid)]
    names = sorted({x.app for x in others if x.app})
    if names:
        out.append(Check("announcer meeting detection", "warn",
                         f"a running capture stream ({', '.join(names)}) counts as a meeting: announcements become notifications",
                         f"add \"{VOCALINUX_APP}\" (and other idle listeners) to the announcer's meeting_ignore_apps setting"))  # fmt: skip
    else:
        out.append(Check("announcer meeting detection", "ok", "no other running capture stream"))
    if s.other_speech:
        out.append(
            Check(
                "other speech",
                "info",
                f"another tool is speaking now: {', '.join(s.speakers)}; announcements queue",
            )
        )
    else:
        out.append(Check("other speech", "ok" if s.other_speech is False else "warn",
                         "nobody else is speaking" if s.other_speech is False else "unknown (fails closed)"))  # fmt: skip
    return out


def check_vram(run: Runner, cfg: CoexistConfig) -> Check:
    v = vram.read_vram(run)
    if v is None:
        return Check("VRAM", "info", "no NVIDIA GPU reading (nvidia-smi); speech models use the CPU")
    if v.free_mb >= cfg.min_free_vram_mb:
        return Check(
            "VRAM",
            "ok",
            f"{v.free_mb} MiB free of {v.total_mb} (need {cfg.min_free_vram_mb} for GPU speech models)",
        )
    return Check("VRAM", "warn", f"{v.free_mb} MiB free of {v.total_mb}: under {cfg.min_free_vram_mb}, speech models load on the CPU",
                 "close the GPU program using memory (nvidia-smi shows which) or lower min_free_vram_mb")  # fmt: skip


def check_wake(
    phrase: str | None,
    cfg: CoexistConfig,
    vocab: list[str] | None = None,
    probe: dict[str, Any] | None = None,
) -> Check:
    """Collisions with common words, and with another tool's wake word only when that tool is installed or running
    here (`wake.active_other_wake_words`; `probe` overrides home/which/proc_root for tests)."""
    chosen = (phrase or "").strip()
    if not chosen:
        return Check("wake phrase", "info", f"none set (hands-free off). Recommended: '{wake.DEFAULT_WAKE_PHRASE}'",
                     f"set voice settings wake_phrase to '{wake.DEFAULT_WAKE_PHRASE}'")  # fmt: skip
    active = wake.active_other_wake_words(cfg.other_wake_words, **(probe or {}))
    words = vocab if vocab is not None else wordlist.vocabulary()
    bad = wake.collisions(chosen, words, ())
    key = (chosen.split() or [""])[-1].lower()
    for other, why in active:
        if wake.levenshtein(other.lower(), key) <= max(wake.word_tolerance(key), 2):
            bad.append(f"'{key}' is close to '{other}', the wake word of another tool: {why}")
    if not bad:
        others = (
            f" or the wake words of installed tools ({', '.join(w for w, _ in active)})" if active else ""
        )
        return Check("wake phrase", "ok", f"'{chosen}': no collision with common words{others}")
    return Check("wake phrase", "warn", f"'{chosen}': {len(bad)} collision(s), e.g. {'; '.join(bad[:3])}",
                 f"use a rarer phrase such as '{wake.ALT_WAKE_PHRASE}'")  # fmt: skip


def check_thermal(cfg: CoexistConfig, read: Callable[[], float | None] = read_cpu_temp_c) -> Check:
    t = read()
    if t is None:
        return Check("thermal", "info", "CPU temperature sensor (k10temp) not readable")
    if t > cfg.heat_pause_c:
        return Check("thermal", "warn", f"{t:.0f} C: above {cfg.heat_pause_c:.0f}, wake listening would be paused",
                     "let the machine cool; close heavy jobs")  # fmt: skip
    return Check(
        "thermal",
        "ok" if t < cfg.heat_resume_c else "info",
        f"{t:.0f} C (pause above {cfg.heat_pause_c:.0f}, resume below {cfg.heat_resume_c:.0f})",
    )


def check_speech_lock(lock: SpeechLock) -> Check:
    h = lock.held_by_other()
    return Check("speech lock", "ok" if h is False else "info" if h else "warn",
                 f"{lock.path}: {'free' if h is False else 'held by another process' if h else 'cannot be tested'}")  # fmt: skip


def run_coexist_checks(
    *,
    run: Runner = default_runner,
    cfg: CoexistConfig | None = None,
    phrase: str | None = None,
    pa: str | None = None,
    proc_root: Path | str = "/proc",
    temp: Callable[[], float | None] = read_cpu_temp_c,
    vocab: list[str] | None = None,
    lock: SpeechLock | None = None,
) -> list[Check]:
    cfg = cfg or CoexistConfig()
    arb = Arbiter(cfg, run=run, proc_root=proc_root, lock=lock)
    arb.refresh()
    snap = streams.snapshot(run, proc_root)
    out = check_hotkeys(run, pa)
    out += check_clients(arb, snap, cfg)
    out += [
        check_vram(run, cfg),
        check_wake(phrase, cfg, vocab, probe={"proc_root": proc_root}),
        check_thermal(cfg, temp),
        check_speech_lock(arb.lock),
    ]
    return out


def format_checks(checks: list[Check]) -> str:
    mark = {"ok": "ok  ", "warn": "WARN", "fail": "FAIL", "info": "info"}
    lines = []
    for c in checks:
        lines.append(f"[{mark[c.status]}] {c.name}: {c.detail}")
        if c.fix:
            lines.append(f"        fix: {c.fix}")
    return "\n".join(lines)


def live_phrase() -> str | None:
    try:
        from personal_assistant.voice.speak.stored import stored_wake_phrase

        return stored_wake_phrase()
    except Exception:
        return None


def main(args: Any = None) -> int:
    from personal_assistant.coexist.config import load_config

    checks = run_coexist_checks(cfg=load_config(), phrase=live_phrase())
    print("Coexistence (Vocalinux, Jarvis Computer Use Agent)")
    print(format_checks(checks))
    return 1 if any(c.status == "fail" for c in checks) else 0
