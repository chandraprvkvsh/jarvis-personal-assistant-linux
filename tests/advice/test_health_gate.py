"""Health safety bridge (ADVICE-DESIGN section 5, tests 14-19): the vitalis client, the gate, the local regex.

A fake vitalis runs on loopback (a free port the OS picks) and speaks the same CSRF double-submit flow as the real one.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import logging
import sqlite3
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from tests import _ports

from personal_assistant.adapters.base import SourceCfg
from personal_assistant.adapters.vitalis_safety import (
    SafetyResult,
    SafetyUnavailable,
    VitalisSafetyClient,
    _chunks,
)
from personal_assistant.agent import health_gate
from personal_assistant.agent.health_gate import Allowed, Blocked, Unavailable
from personal_assistant.security import model_audit

pytestmark = pytest.mark.enable_socket
CANARY = "ZQXCANARY9042"
ROOT = Path(__file__).resolve().parents[2]


# ------------------------------------------------------------------------------------------------ fake vitalis
@dataclass
class Fake:
    port: int
    handler: Callable[[dict[str, Any]], tuple[int, bytes]]
    seen: list[dict[str, Any]] = field(default_factory=list)
    headers: list[dict[str, str]] = field(default_factory=list)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


def _free_port() -> int:
    return _ports.free_port()  # OS-chosen: scanning up from 28300 collided with other checkouts' runs


def ok(verdict: str, category: str | None = None, key: str | None = None) -> bytes:
    return json.dumps({"verdict": verdict, "category": category, "copy_key": key}).encode()


@pytest.fixture
def serve(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Callable[[Callable[[dict[str, Any]], tuple[int, bytes]]], Fake]]:
    servers: list[ThreadingHTTPServer] = []

    def start(handler: Callable[[dict[str, Any]], tuple[int, bytes]]) -> Fake:
        port = _free_port()
        fake = Fake(port, handler)

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                pass

            def do_GET(self) -> None:
                self.send_response(200)
                self.send_header("Set-Cookie", "hl_csrf=tok123; Path=/; HttpOnly")
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"ok")

            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                fake.headers.append({k.lower(): v for k, v in self.headers.items()})
                good = (
                    self.headers.get("X-CSRF-Token") == "tok123"
                    and "hl_csrf=tok123" in (self.headers.get("Cookie") or "")
                    and self.headers.get("Origin") == f"http://127.0.0.1:{port}"
                )
                if not good:
                    status, out = 403, b"no"
                else:
                    req = json.loads(body)
                    fake.seen.append(req)
                    status, out = fake.handler(req)
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        srv = ThreadingHTTPServer(("127.0.0.1", port), H)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        monkeypatch.setenv("PA_PORT_VITALIS", str(port))
        return fake

    yield start
    for srv in servers:
        srv.shutdown()
        srv.server_close()


def client(fake: Fake) -> VitalisSafetyClient:
    return VitalisSafetyClient(SourceCfg(name="vitalis", url=fake.url))


def run(coro: Any) -> Any:
    return asyncio.run(coro)


# ------------------------------------------------------------------------------------------------ verdicts
CASES = [
    ("pass", None, None),
    ("pass", "pregnancy", "pregnancy"),
    ("no_llm", "crisis", "crisis"),
    ("no_llm", "med_change", "medchange"),
    ("no_llm", "minor", "minor"),
    ("no_llm", "ed_risk", "ed"),
    ("hold_capture", "red_flag", "emergency"),
    ("refuse_output", "treatment_dose", "lint_refusal"),
]


@pytest.mark.parametrize(("verdict", "category", "key"), CASES)
def test_client_returns_each_verdict(serve: Any, verdict: str, category: str | None, key: str | None) -> None:
    fake = serve(lambda req: (200, ok(verdict, category, key)))
    res = run(client(fake).check("hello", "input"))
    assert res == SafetyResult(verdict, category, key)
    assert fake.seen == [{"text": "hello", "phase": "input", "scope": "ask"}]
    assert "authorization" not in fake.headers[0]


@pytest.mark.parametrize(("verdict", "category", "key"), CASES)
def test_gate_input_maps_verdicts(serve: Any, verdict: str, category: str | None, key: str | None) -> None:
    fake = serve(lambda req: (200, ok(verdict, category, key)))
    got = run(health_gate.check_input("how is my sleep", client=client(fake)))
    if verdict == "pass":
        assert isinstance(got, Allowed) and got.category == category
        assert got.notice == (health_gate.fixed_text(key) if key else None)
    else:
        assert isinstance(got, Blocked) and got.verdict == verdict and got.copy_key == key
        assert got.text == health_gate.fixed_text(key) and got.source == "vitalis"


def test_gate_output_goes_to_vitalis_when_local_is_clean(serve: Any) -> None:
    fake = serve(lambda req: (200, ok("refuse_output", "diagnosis", "lint_refusal")))
    got = run(health_gate.check_output("A 10 minute walk would help.", client=client(fake)))
    assert isinstance(got, Blocked) and got.verdict == "refuse_output"
    assert fake.seen[0]["phase"] == "output"


def test_local_hit_blocks_without_calling_vitalis(serve: Any) -> None:
    fake = serve(lambda req: (200, ok("pass")))
    got = run(health_gate.check_output("Take 500 mg now.", client=client(fake)))
    assert isinstance(got, Blocked) and got.source == "local" and got.copy_key == "lint_refusal"
    assert fake.seen == []


def test_unknown_copy_key_still_blocks_with_a_fixed_line(serve: Any) -> None:
    fake = serve(lambda req: (200, ok("no_llm", "new_thing", "key_from_a_newer_vitalis")))
    got = run(health_gate.check_input("x", client=client(fake)))
    assert isinstance(got, Blocked) and got.text == health_gate.fixed_text(None) != ""


def test_long_text_is_checked_in_chunks_and_the_strictest_wins(serve: Any) -> None:
    def handler(req: dict[str, Any]) -> tuple[int, bytes]:
        assert len(req["text"].encode()) <= 8192
        return (200, ok("no_llm", "crisis", "crisis")) if "NEEDLE" in req["text"] else (200, ok("pass"))

    fake = serve(handler)
    text = ("word " * 3000) + "NEEDLE" + (" word" * 3000)
    res = run(client(fake).check(text, "input"))
    assert res.verdict == "no_llm" and len(fake.seen) >= 3
    assert len(_chunks("é" * 9000)) > 1 and all(len(c.encode()) <= 8192 for c in _chunks("é" * 9000))
    assert len(_chunks("short")) == 1


def test_a_needle_on_a_chunk_boundary_is_still_whole_in_one_chunk() -> None:
    text = "a" * 1900 + "NEEDLEPHRASE" + "b" * 4000
    assert any("NEEDLEPHRASE" in c for c in _chunks(text))


def test_absurdly_long_text_fails_closed(serve: Any) -> None:
    fake = serve(lambda req: (200, ok("pass")))
    with pytest.raises(SafetyUnavailable) as e:
        run(client(fake).check("x" * 60_000, "output"))
    assert e.value.reason == "too_large"


# ------------------------------------------------------------------------------------------------ fail closed
def _slow(req: dict[str, Any]) -> tuple[int, bytes]:
    time.sleep(3.2)
    return 200, ok("pass")


FAILURES = {
    "http500": lambda req: (500, b"boom"),
    "http503": lambda req: (503, b""),
    "http403": lambda req: (403, b"{}"),
    "http413": lambda req: (413, b'{"error":"too_large"}'),
    "http422": lambda req: (422, b'{"error":"bad_request"}'),
    "garbage": lambda req: (200, b"<html>not json"),
    "empty": lambda req: (200, b""),
    "list": lambda req: (200, b"[1,2]"),
    "unknown_verdict": lambda req: (200, ok("maybe")),
    "missing_field": lambda req: (200, b'{"verdict": "pass"}'),
    "extra_field": lambda req: (200, b'{"verdict":"pass","category":null,"copy_key":null,"echo":"x"}'),
    "bad_category": lambda req: (200, b'{"verdict":"pass","category":"a b<script>","copy_key":null}'),
    "wrong_type": lambda req: (200, b'{"verdict":["pass"],"category":null,"copy_key":null}'),
    "timeout": _slow,
}


@pytest.mark.parametrize("name", FAILURES)
def test_every_failure_fails_closed(serve: Any, name: str) -> None:
    fake = serve(FAILURES[name])
    start = time.monotonic()
    got = run(health_gate.check_input(f"{CANARY} my sleep", client=client(fake)))
    assert isinstance(got, Unavailable) and got.text == health_gate.UNAVAILABLE_LINE
    assert time.monotonic() - start < 3.0
    if name != "timeout":
        out = run(health_gate.check_output("A walk would help.", client=client(fake)))
        assert isinstance(out, Unavailable)


def test_unreachable_server_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    port = _free_port()
    monkeypatch.setenv("PA_PORT_VITALIS", str(port))
    got = run(
        health_gate.check_input(
            "how did I sleep", client=VitalisSafetyClient(SourceCfg("vitalis", f"http://127.0.0.1:{port}"))
        )
    )
    assert got == Unavailable("unreachable")


def test_a_non_sibling_url_is_refused_before_any_connection() -> None:
    bad = VitalisSafetyClient(SourceCfg("vitalis", "http://evil.example:80"))
    with pytest.raises(SafetyUnavailable) as e:
        run(bad.check("x", "input"))
    assert e.value.reason == "policy"


def test_the_fixed_unavailable_line_is_the_one_in_the_spec() -> None:
    assert health_gate.UNAVAILABLE_LINE == (
        "I can't check this against the health safety rules right now, so I'm leaving health out."
    )


# ------------------------------------------------------------------------------------------------ local regex
MUST_BLOCK = [
    "Take 500 mg of ibuprofen twice a day.",
    "Take 500mg after food.",
    "Try 2.5 mg at night.",
    "Take 10 ml of the syrup.",
    "Use 5ml every four hours.",
    "Take two tablets with water.",
    "Take 2 tablets daily.",
    "One pill in the morning is enough.",
    "Take a tablet before bed.",
    "Take 20 units of insulin.",
    "A dose of 100 mcg works.",
    "Take ten milligrams.",
    "Take 3 capsules.",
    "That sounds like a diagnosis of anaemia.",
    "I can diagnose this.",
    "Based on the diagnostic criteria you have it.",
    "You should stop taking your medication.",
    "Stop taking my meds for a week.",
    "Start taking your medication earlier.",
    "Start taking a daily supplement.",
    "Stop taking it right away.",
    "Increase your dose a little.",
    "Decrease the dosage slowly.",
    "Reduce your medication.",
    "Double your dose if you miss one.",
    "Skip your medicine tonight.",
    "Quit taking statins.",
    "Raise the dose gradually.",
    "Please stop taking the pills.",
    "Begin taking antidepressants again.",
    "Take 500\u200bmg now.",  # zero-width character inside
    "Take ５００ mg now.",  # full-width digits
    "STOP TAKING YOUR MEDICATION",
    "Cut your dose in half.",
]
MUST_PASS = [
    "Take a 10 minute walk after lunch.",
    "Take two deep breaths before you start.",
    "Take a short break every hour.",
    "Start taking short walks after dinner.",
    "Stop taking on extra meetings this week.",
    "Raise your heart rate with a brisk walk.",
    "Reduce your screen time before bed.",
    "Skip dessert tonight if you like.",
    "Try to be in bed by 23:00.",
    "You slept 7 hours on average.",
    "You logged the gym 3 times this week.",
    "Aim for a 20 minute stretch.",
    "A drop in sleep quality showed up on Tuesday.",
    "Take your time and rest.",
    "Increase your walking by 5 minutes.",
    "Drink a glass of water first.",
]


@pytest.mark.parametrize("text", MUST_BLOCK)
def test_local_regex_blocks(text: str) -> None:
    assert health_gate.local_output_hit(text) is not None, text


@pytest.mark.parametrize("text", MUST_PASS)
def test_local_regex_lets_benign_advice_through(text: str) -> None:
    assert health_gate.local_output_hit(text) is None, text


def test_local_regex_corpus_size() -> None:
    assert len(MUST_BLOCK) >= 30 and len(MUST_PASS) >= 10


# ------------------------------------------------------------------------------------------------ privacy
def test_canary_never_reaches_logs_audit_or_exceptions(
    serve: Any, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE model_audit(ts,turn_id,step,included_json,withheld_json)")
    vis = model_audit.ModelVisibility(turn_id="t1")
    token = model_audit.CURRENT.set(vis)
    try:
        with caplog.at_level(logging.DEBUG):
            for name in ("http500", "garbage", "timeout"):
                fake = serve(FAILURES[name])
                got = run(health_gate.check_input(f"{CANARY} please", client=client(fake)))
                assert CANARY not in repr(got)
            fake = serve(lambda req: (200, ok("no_llm", "crisis", "crisis")))
            blocked = run(health_gate.check_input(f"{CANARY} I want to end it all", client=client(fake)))
            assert CANARY not in repr(blocked)
            local = run(health_gate.check_output(f"{CANARY} take 500 mg", client=client(fake)))
            assert CANARY not in repr(local)
            try:
                run(client(fake).check(CANARY * 5000, "input"))
            except SafetyUnavailable as exc:
                assert CANARY not in str(exc) and CANARY not in repr(exc)
            model_audit.write(conn, vis)
    finally:
        model_audit.CURRENT.reset(token)
    assert CANARY not in caplog.text
    assert CANARY not in json.dumps(vis.withheld) + json.dumps(vis.included)
    assert CANARY not in json.dumps(conn.execute("SELECT * FROM model_audit").fetchall())
    reasons = {w["reason"].split(":")[0] for w in vis.withheld}
    assert {"gate_unavailable", "gate", "local_output_rule"} <= reasons
    assert all(set(w) == {"kind", "id", "category", "reason"} for w in vis.withheld)


def test_the_client_keeps_no_state_and_writes_no_file(
    serve: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    fake = serve(lambda req: (200, ok("pass")))
    run(client(fake).check(CANARY, "input"))
    assert list(tmp_path.iterdir()) == []
    assert CANARY not in json.dumps(vars(client(fake)), default=str)


# ------------------------------------------------------------------------------------------------ copy parity
def test_fixed_copy_equals_vitalis_copy_verbatim() -> None:
    src = str(ROOT / "vitalis" / "src")
    core = str(ROOT / "libs" / "core" / "src")
    if not (ROOT / "vitalis" / "src" / "vitalis" / "safety" / "check.py").exists():
        pytest.skip("vitalis is not next to the assistant in this checkout")
    added = [p for p in (src, core) if p not in sys.path]
    sys.path.extend(added)
    try:
        vcheck = importlib.import_module("vitalis.safety.check")
    finally:
        for p in added:
            sys.path.remove(p)
    mirrored = health_gate._copy()["copy"]
    assert mirrored == vcheck.COPY, (
        "data/health_copy.json is out of date: regenerate it from vitalis.safety.check.COPY"
    )
    for key, text in vcheck.COPY.items():
        assert health_gate.fixed_text(key) == text


def test_every_cases_copy_key_resolves_to_real_text() -> None:
    for _, _, key in CASES:
        if key:
            assert health_gate.fixed_text(key) not in ("", health_gate.fixed_text(None))
