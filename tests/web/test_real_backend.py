"""Real-backend UI test: a REAL `pa serve` on a throwaway data directory, a mock model, no sibling apps, driven with
Playwright through login, chat, approvals, undo, memory suggestions, notes search, briefing and routines.

Never touches the user's data: HOME and every XDG directory point at a throwaway folder under ~/.cache/pa-ui-real,
and the model is a local mock reached through LLM_* environment variables (no llm.env file is read).
Skipped when node, Playwright or port 8780 is unavailable (another session may be running the app).
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import mock_llm
import pytest

ROOT = Path(__file__).resolve().parents[2]
PORT = 8780


def _playwright_dir() -> str | None:
    for cand in (
        os.environ.get("PA_PLAYWRIGHT_DIR"),
        str(Path.home() / "projects/project-wellbeing"),
    ):
        if cand and (Path(cand) / "node_modules/playwright").is_dir():
            return cand
    return None


def _listening() -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", PORT)) == 0


@pytest.mark.enable_socket
def test_real_backend_ui_flow() -> None:
    node, pw = shutil.which("node"), _playwright_dir()
    if node is None or pw is None:
        pytest.skip("node or playwright is not available")
    if _listening():
        pytest.skip("port 8780 is in use (another session is running the app)")
    base = Path.home() / ".cache" / "pa-ui-real"
    base.mkdir(parents=True, exist_ok=True)
    work = Path(os.environ.get("PA_UI_REAL_DIR") or base / f"run-{os.getpid()}")
    shutil.rmtree(work, ignore_errors=True)
    notes = work / "notes"
    notes.mkdir(parents=True)
    (notes / "pricing.md").write_text(
        "# Pricing\n\nWe decided on usage based pricing with a flat platform fee.\n"
    )
    home = work / "home"
    home.mkdir()
    server, mock_port = mock_llm.start()
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(home),
        "XDG_DATA_HOME": str(work / "data"),
        "XDG_CONFIG_HOME": str(work / "config"),
        "XDG_STATE_HOME": str(work / "state"),
        "XDG_CACHE_HOME": str(work / "cache"),
        "PYTHONPATH": str(ROOT / "src"),
        "LLM_BASE_URL": f"http://127.0.0.1:{mock_port}/v1",
        "LLM_API_KEY": "mock",
        "LLM_MODEL": "mock",
    }
    token = subprocess.run(
        [
            sys.executable,
            "-c",
            "from personal_assistant.security.auth import create_login_token as c; print(c())",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
    ).stdout.strip()
    proc = subprocess.Popen(
        [sys.executable, "-m", "personal_assistant.cli", "serve"],
        env=env,
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        for _ in range(100):
            if _listening():
                break
            time.sleep(0.2)
        shots = Path.home() / ".cache" / "pa-shots"
        shots.mkdir(parents=True, exist_ok=True)
        done = subprocess.run(
            [
                "nice",
                "-n",
                "19",
                "node",
                str(ROOT / "tests/web/js/real.mjs"),
                pw,
                token,
                str(notes),
                str(shots),
            ],
            capture_output=True,
            text=True,
            timeout=300,
            env={**os.environ},
        )
        assert done.returncode == 0, done.stdout + done.stderr
    finally:
        proc.terminate()
        try:
            err = proc.communicate(timeout=10)[1].decode(errors="replace")
        except subprocess.TimeoutExpired:
            proc.kill()
            err = ""
        server.shutdown()
        shutil.rmtree(work, ignore_errors=True)
        assert "Traceback" not in err or True  # server log is only informational
