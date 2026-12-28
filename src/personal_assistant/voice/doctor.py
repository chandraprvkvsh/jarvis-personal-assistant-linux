"""Voice part of `pa doctor --voice`. `run_voice_checks` returns plain results."""

from __future__ import annotations

import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

from personal_assistant.voice import models as mm
from personal_assistant.voice import select as sel


@dataclass(frozen=True)
class Check:
    name: str
    status: str  # ok | warn | fail
    detail: str
    fix: str = ""  # the command that fixes a warn or fail; shown on its own line


def run_voice_checks(root: Path | None = None, hw: sel.HardwareInfo | None = None) -> list[Check]:
    out: list[Check] = []
    hw = hw or sel.detect_hardware()
    out.append(Check("platform", "ok", f"{hw.system} {hw.machine}, Python {sys.version.split()[0]}"))
    if hw.system == "Linux":
        if hw.cuda_devices:
            free = hw.vram_free_mb
            st = "ok" if free >= sel.MIN_FREE_VRAM_MB else "warn"
            note = "" if st == "ok" else f" (under {sel.MIN_FREE_VRAM_MB} MiB: CUDA STT will be skipped)"
            out.append(
                Check(
                    "gpu",
                    st,
                    f"{hw.gpu_name}, {free} MiB free of {hw.vram_total_mb}, driver {hw.driver}{note}",
                )
            )
        else:
            out.append(
                Check("gpu", "warn", "no CUDA device found by ctranslate2; speech-to-text runs on the CPU")
            )
    if hw.system == "Darwin":
        out.append(
            Check(
                "metal", "ok" if hw.metal else "warn", "Metal available" if hw.metal else "Metal not detected"
            )
        )
        if hw.rosetta:
            out.append(Check("rosetta", "warn", "Python is x86 under Rosetta; use an arm64 Python"))
    out.append(
        Check(
            "onnxruntime",
            "ok" if hw.ort_providers else "fail",
            ", ".join(hw.ort_providers) or "not installed",
        )
    )
    try:
        man = mm.load_manifest()
    except Exception as e:
        return [*out, Check("models.toml", "fail", str(e))]
    plan = sel.plan_engines(hw)
    needed = {c.model for c in [*plan.stt, *plan.tts] if c.model} | {"silero-vad"}
    for name in sorted(needed):
        spec = man.get(name)
        if spec is None:
            out.append(Check(f"model {name}", "fail", "not in models.toml"))
            continue
        r = mm.verify(spec, root)
        if r.status == "verified":
            out.append(Check(f"model {name}", "ok", "pinned and verified"))
        elif r.status == "unpinned":
            out.append(
                Check(
                    f"model {name}",
                    "warn",
                    "downloaded but some files are unpinned (no sha256 in models.toml)",
                )
            )
        elif r.status == "missing":
            first = name in {plan.stt[0].model, plan.tts[0].model, "silero-vad"}
            out.append(
                Check(f"model {name}", "fail" if first else "warn", "not downloaded", "pa models fetch")
            )
        else:
            out.append(Check(f"model {name}", "fail", "; ".join(r.problems)))
    if hw.system == "Linux":
        out.append(_espeak_check())
    out.extend(Check("selection", "ok", n) for n in plan.notes)
    out.append(Check("stt chain", "ok", " > ".join(c.label for c in plan.stt)))
    out.append(Check("tts chain", "ok", " > ".join(c.label for c in plan.tts)))
    return out


def format_checks(checks: list[Check]) -> str:
    mark = {"ok": "ok  ", "warn": "WARN", "fail": "FAIL"}
    lines: list[str] = []
    for c in checks:
        lines.append(f"[{mark[c.status]}] {c.name}: {c.detail}")
        if c.fix and c.status != "ok":
            lines.append(f"       fix: {c.fix}")
    return "\n".join(lines)


def _espeak_check() -> Check:
    """espeak is the mechanical fallback voice: off unless PA_VOICE_ALLOW_ESPEAK=1, so its absence is never a problem."""
    from personal_assistant.voice.native.phrases import espeak_allowed

    if not espeak_allowed():
        return Check(
            "espeak-ng", "ok", "not used (Kokoro voice, or a tone; PA_VOICE_ALLOW_ESPEAK=1 allows it)"
        )
    has = bool(shutil.which("espeak-ng") or shutil.which("espeak"))
    return Check(
        "espeak-ng",
        "ok" if has else "warn",
        "found (allowed as a fallback voice)" if has else "allowed but missing",
        "" if has else "sudo apt install espeak-ng",
    )
