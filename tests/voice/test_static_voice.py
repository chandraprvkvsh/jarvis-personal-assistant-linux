# ruff: noqa: E501  (embedded JavaScript)
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parents[2] / "src" / "personal_assistant" / "web" / "static" / "voice"
FILES = ["protocol.js", "mic-worklet.js", "playback-worklet.js", "voice-client.js"]


def test_files_exist_and_obey_strict_csp_rules() -> None:
    for name in FILES:
        text = (STATIC / name).read_text()
        assert not re.search(
            r"\beval\s*\(|new Function|innerHTML|document\.write|setTimeout\(\s*['\"]", text
        ), name
        assert (
            not re.search(r"https?://(?!\$)", text.replace("http://" + "x", "")) or name == "voice-client.js"
        )
        assert "<script" not in text and "style=" not in text


def test_client_only_talks_to_same_origin_socket() -> None:
    text = (STATIC / "voice-client.js").read_text()
    assert "/ws/voice" in text and "location.host" in text
    assert not re.search(r"""['"`]https?://""", text) and "fetch(" not in text


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_protocol_helpers_in_node() -> None:
    script = """
import { parseAudioFrame, floatToPcm16, Downsampler, UtteranceGate } from './protocol.js';
const buf = new ArrayBuffer(8 + 4); const v = new DataView(buf);
v.setUint32(0, 7, true); v.setUint32(4, 3, true); v.setInt16(8, 16384, true); v.setInt16(10, -32768, true);
const f = parseAudioFrame(buf);
if (f.utteranceId !== 7 || f.seq !== 3 || Math.abs(f.samples[0] - 0.5) > 1e-4 || f.samples[1] !== -1) throw new Error('parse');
if (parseAudioFrame(new ArrayBuffer(7)) !== null || parseAudioFrame(new ArrayBuffer(9)) !== null) throw new Error('bad frame accepted');
const pcm = new DataView(floatToPcm16(Float32Array.from([0, 1, -1, 2])));
if (pcm.getInt16(2, true) !== 32767 || pcm.getInt16(4, true) !== -32767 || pcm.getInt16(6, true) !== 32767) throw new Error('pcm');
const d = new Downsampler(48000); const out = d.push(new Float32Array(480).fill(0.25));
if (out.length !== 160 || Math.abs(out[10] - 0.25) > 1e-6) throw new Error('downsample ' + out.length);
const g = new UtteranceGate(); g.cancel(4); g.cancelUpTo(2);
if (g.accepts(4) || g.accepts(2) || !g.accepts(3) || !g.accepts(5)) throw new Error('gate');
console.log('ok');
"""
    cp = subprocess.run(  # noqa: S603
        ["node", "--input-type=module", "-e", script], cwd=STATIC, capture_output=True, text=True, timeout=30
    )
    assert cp.returncode == 0 and cp.stdout.strip() == "ok", cp.stderr


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_voice_client_contract_in_node() -> None:
    js = Path(__file__).resolve().parent / "js"
    cp = subprocess.run(  # noqa: S603
        ["node", "voice-client.test.mjs"], cwd=js, capture_output=True, text=True, timeout=30
    )
    assert cp.returncode == 0 and cp.stdout.strip() == "ok", cp.stderr
