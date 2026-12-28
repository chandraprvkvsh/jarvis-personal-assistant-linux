"""model-harness adapter: is the user's remote OpenAI-compatible model endpoint reachable, which model, how fast.

It delegates to `mh doctor` run with the existing environment. The endpoint settings and the key are read by `mh` inside
its own process; this module never reads, prints, logs or returns them. Only ok/fail, the model name and milliseconds come
back. Host policy: the one shared in personal_assistant/llm_url.py (also used by config.py and `pa doctor`): https only to a
local host (loopback, private LAN literal, .local/.lan/.home.arpa/.internal name) unless the user opts in to public https
(`llm_allow_public_https`); plain http only to `localhost`, loopback, or a CANONICAL private LAN address literal
(10/8, 172.16/12, 192.168/16, fc00::/7). Names (`.local` too) and non-canonical numeric forms are never allowed over http.
"""

from __future__ import annotations

import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any

from personal_assistant.adapters._subproc import child_env, resolve_binary, run_bounded, scrub
from personal_assistant.llm_url import LLMURLRefused, check_llm_endpoint

MH_ENV = "PA_MH_BIN"
HINT = "mh is not installed. Put it on PATH or set PA_MH_BIN to the model-harness bin/mh script."
URL_VARS = ("LOCAL_LLM_BASE_URL", "LLM_BASE_URL")  # mh's own precedence: LOCAL_LLM_* wins
KEEP = (
    "LOCAL_LLM_API_KEY",
    "LLM_API_KEY",
    "LOCAL_LLM_BASE_URL",
    "LLM_BASE_URL",
    "LOCAL_LLM_MODEL",
    "LLM_MODEL",
)
_MODEL_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,99}$")
_ROW = re.compile(r"^(OK  |FAIL) ([^:]+?)(?:: (.*))?$")


class HostRefused(Exception):
    """The configured endpoint breaks the host policy. The message names no URL and no secret."""


def check_llm_url(url: str) -> None:
    """Raise HostRefused unless `url` is allowed by the shared policy (personal_assistant.llm_url). Purely syntactic
    (no DNS), so a name cannot be re-pointed afterwards."""
    try:
        check_llm_endpoint(url)
    except LLMURLRefused as exc:
        raise HostRefused(str(exc)) from None


def _env_url(environ: dict[str, str] | None = None) -> str | None:
    env = os.environ if environ is None else environ
    for name in URL_VARS:
        v = env.get(name, "").strip()
        if v:
            return v
    return None


def parse_doctor(text: str) -> dict[str, tuple[bool, str]]:
    rows: dict[str, tuple[bool, str]] = {}
    for line in text.splitlines():
        m = _ROW.match(line.rstrip())
        if m:
            rows[m.group(2).strip()] = (m.group(1).startswith("OK"), m.group(3) or "")
    return rows


class ModelHarnessAdapter:
    def __init__(self, binary: str | None = None, *, timeout: float = 40.0) -> None:
        self.binary = resolve_binary(
            binary,
            MH_ENV,
            ("mh",),
            [Path.home() / "model-harness" / "bin" / "mh"],
        )
        self.timeout = timeout

    def available(self) -> bool:
        return self.binary is not None

    async def check(self) -> dict[str, Any]:
        """{'status': 'ok'|'fail'|'not_installed'|'refused', 'reachable', 'model', 'latency_ms', 'reason'}"""
        base: dict[str, Any] = {"reachable": False, "model": None, "latency_ms": None}
        if self.binary is None:
            return {**base, "status": "not_installed", "reason": HINT}
        url = _env_url()
        if url is not None:
            try:
                check_llm_url(url)
            except HostRefused as exc:
                return {**base, "status": "refused", "reason": str(exc)}
        # mh finds the settings itself; an empty scratch cwd keeps it from picking up a stray ./.env.local
        env = child_env(
            {"SEARXNG_URL": "http://127.0.0.1:9"}, keep=KEEP
        )  # search is not needed: never probe it
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="pa-mh-") as scratch:
            run = await run_bounded(
                [self.binary, "doctor", "--dir", scratch],
                env=env,
                timeout=self.timeout,
                max_out=16384,
                cwd=scratch,
            )
        ms = int((time.monotonic() - t0) * 1000)
        if run.timed_out:
            return {**base, "status": "fail", "latency_ms": ms, "reason": "mh doctor did not finish in time"}
        rows = parse_doctor(run.out)
        if not rows:
            return {**base, "status": "fail", "latency_ms": ms, "reason": "mh gave no recognizable output"}
        settings_ok = rows.get("endpoint settings", (False, ""))[0]
        reach = rows.get("endpoint reachable", (False, ""))[0]
        listed, model = rows.get("model listed", (False, ""))
        name = scrub(model).strip()
        shown = name if listed and _MODEL_OK.match(name) else None
        if not settings_ok:
            reason = "no usable model endpoint settings (missing, or refused by the host policy)"
        elif not reach:
            reason = "the model endpoint is not reachable"
        elif not listed:
            reason = "the endpoint answered but does not list the configured model"
        else:
            reason = ""
        ok = settings_ok and reach and listed
        return {
            "status": "ok" if ok else "fail",
            "reachable": bool(settings_ok and reach),
            "model": shown,
            "latency_ms": ms,
            "reason": reason,
        }
