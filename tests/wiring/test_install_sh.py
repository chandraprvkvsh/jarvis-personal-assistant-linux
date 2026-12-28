"""assistant/install.sh, read through --dry-run only: it prints each command and runs none of them."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "install.sh"

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="the GPU branch is Linux only")


def _dry_run(tmp_path: Path, *flags: str) -> subprocess.CompletedProcess[str]:
    stubs = tmp_path / "bin"
    stubs.mkdir()
    for name, code in (("python3.12", 0), ("nvidia-smi", 1)):  # an interpreter to find, and no GPU
        stub = stubs / name
        stub.write_text(f"#!/bin/sh\nexit {code}\n")
        stub.chmod(0o755)
    env = {
        "HOME": str(tmp_path),
        "PATH": f"{stubs}{os.pathsep}{os.environ['PATH']}",
        "PA_VENV": str(tmp_path / "share" / "venv"),
    }
    return subprocess.run(
        ["bash", str(SCRIPT), "--dry-run", *flags],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )


def _commands(out: str) -> list[str]:
    return [line for line in out.splitlines() if line.startswith("+ ")]


def test_no_voice_skips_gpu_tts_and_voice_doctor(tmp_path: Path) -> None:
    done = _dry_run(tmp_path, "--no-voice", "--gpu-tts")
    commands = _commands(done.stdout)
    assert not any("onnxruntime" in c or "models fetch" in c for c in commands)
    assert commands[-1].endswith("/bin/pa doctor")
    assert "--gpu-tts ignored" in done.stderr


def test_no_models_keeps_gpu_packages_and_fetches_nothing(tmp_path: Path) -> None:
    done = _dry_run(tmp_path, "--gpu-tts", "--no-models")
    commands = _commands(done.stdout)
    assert any("onnxruntime-gpu" in c for c in commands)
    assert not any("models fetch" in c for c in commands)
    assert commands[-1].endswith("/bin/pa doctor")  # the voice doctor fails without the models
    assert "voice models not downloaded" in done.stdout


def test_piper_with_no_models_installs_the_program_and_fetches_nothing(tmp_path: Path) -> None:
    done = _dry_run(tmp_path, "--piper", "--no-models")
    commands = _commands(done.stdout)
    assert any("piper-tts" in c for c in commands)
    assert not any("models fetch" in c for c in commands)
    assert commands[-1].endswith("/bin/pa doctor")
    assert "Piper voice not downloaded" in done.stdout


def test_default_voice_install_runs_the_voice_doctor(tmp_path: Path) -> None:
    commands = _commands(_dry_run(tmp_path, "--gpu-tts").stdout)
    assert any(c.endswith("models fetch kokoro-fp16-gpu") for c in commands)
    assert commands[-1].endswith("/bin/pa doctor --voice")


def test_every_install_uses_the_pins(tmp_path: Path) -> None:
    installs = [c for c in _commands(_dry_run(tmp_path, "--gpu-tts", "--piper").stdout) if "pip install" in c]
    assert len(installs) == 3
    assert all(f"-c {SCRIPT.parent / 'constraints.txt'} " in c for c in installs)


def test_a_missing_pin_file_stops_the_install(tmp_path: Path) -> None:
    script = tmp_path / "install.sh"
    script.write_text(SCRIPT.read_text())
    done = subprocess.run(
        ["bash", str(script), "--dry-run"],
        env={"HOME": str(tmp_path), "PATH": os.environ["PATH"]},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert done.returncode == 1 and "refusing an unpinned install" in done.stderr
    assert "pip install" not in done.stdout
