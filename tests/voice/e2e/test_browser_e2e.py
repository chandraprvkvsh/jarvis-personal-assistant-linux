"""Real end-to-end voice test: headless Chrome with a fake microphone -> /ws/voice -> real STT -> fake assistant -> real TTS.

Slow, needs cached models, Chrome and Playwright, so it is skipped unless PA_E2E=1. The microphone clip is generated with
Kokoro. Run: PA_E2E=1 thermal-run -- pytest tests/voice/e2e -s
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np
import pytest
from tests import _ports

ROOT = Path(__file__).resolve().parents[2]
PLAYWRIGHT = Path.home() / "projects/project-wellbeing/node_modules"
PHRASE = "add a task to call the accountant tomorrow"

pytestmark = pytest.mark.skipif(
    os.environ.get("PA_E2E") != "1", reason="set PA_E2E=1 to run the browser e2e test"
)


def make_wav(path: Path) -> None:
    from personal_assistant.voice import models as mm
    from personal_assistant.voice import select as sel
    from personal_assistant.voice.audio import resample

    man = mm.load_manifest()
    tts = sel.build_tts(sel.EngineChoice("kokoro", "kokoro-int8"), man)
    audio = resample(tts.synthesize(PHRASE, voice="af_heart"), 24000, 16000)
    pcm = np.concatenate([np.zeros(8000, np.float32), audio, np.zeros(16000, np.float32)])
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes())


@pytest.mark.enable_socket
def test_fake_microphone_round_trip(tmp_path: Path) -> None:
    node = shutil.which("node")
    if (
        node is None
        or not (PLAYWRIGHT / "playwright").is_dir()
        or not Path("/usr/bin/google-chrome").exists()
    ):
        pytest.skip("node, playwright or chrome is not available")
    # a free port, never the default 8780: that is the user's live assistant, which this test must neither probe nor
    # (when it happens to be stopped) take over
    port = _ports.free_port()
    wav = tmp_path / "speech.wav"
    make_wav(wav)
    data = Path(
        tempfile.mkdtemp(prefix="pa-e2e-")
    )  # throwaway data/config/state dirs; the model cache stays real
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT / "src"),
        "XDG_DATA_HOME": str(data / "data"),
        "XDG_CONFIG_HOME": str(data / "config"),
        "XDG_STATE_HOME": str(data / "state"),
        "PA_VOICE_REAL": "1",
        "PA_PORT": str(port),
    }
    from personal_assistant.voice import cuda

    libs = (
        cuda.cuda_lib_dirs()
    )  # `serve --fake` does not re-exec for CUDA, so put the libraries on the path here
    if libs:
        env["LD_LIBRARY_PATH"] = ":".join([*libs, env.get("LD_LIBRARY_PATH", "")]).rstrip(":")
    log = open(tmp_path / "server.log", "w")  # noqa: SIM115
    server = subprocess.Popen(
        [sys.executable, "-m", "personal_assistant.cli", "serve", "--fake"],
        env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
    )  # fmt: skip
    try:
        for _ in range(100):
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.2)
        done = subprocess.run(  # noqa: S603
            ["nice", "-n", "19", node, str(ROOT / "tests/voice/e2e/voice-e2e.mjs"), str(PLAYWRIGHT)],
            env={**env, "PA_E2E_WAV": str(wav), "PA_E2E_BASE": f"http://127.0.0.1:{port}"}, capture_output=True, text=True, timeout=240,
        )  # fmt: skip
        assert done.returncode == 0, (
            done.stdout + done.stderr + "\n--- server ---\n" + (tmp_path / "server.log").read_text()[-3000:]
        )
        out = json.loads(done.stdout.strip().splitlines()[-1])
    finally:
        server.terminate()
        server.wait(timeout=15)
        shutil.rmtree(data, ignore_errors=True)
    r = out["result"]
    print(json.dumps(out, indent=1))
    assert r["supported"] and not r["errors"] and not out["pageErrors"]
    final = [t["text"] for t in r["transcripts"] if t["final"]]
    assert final and "accountant" in final[0].lower(), final
    assert r["audioFrames"] > 0 and r["audioSamples"] > 24000 // 2  # real speech came back (> 0.5 s)
    assert r["maxLevel"] > 0.01  # the fake microphone was heard
    assert "speaking" in r["states"] and any(
        e.startswith("text_delta:") and "accountant" in e.lower() for e in r["events"]
    )
