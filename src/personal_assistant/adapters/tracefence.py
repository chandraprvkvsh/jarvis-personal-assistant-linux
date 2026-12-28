"""tracefence adapter: audit one agent trace FILE offline with the tracefence CLI.

The trace is never executed, never read by this module beyond a size/type check, and never sent anywhere. Only fixed
fields come back: rule id, severity, our own fixed title for that rule, numeric line references and the tool's own
fixed failure message (tracefence's messages are static; they are filtered to a strict character set anyway).
"""

from __future__ import annotations

import json
import os
import re
import stat
from pathlib import Path
from typing import Any

from personal_assistant.adapters._subproc import child_env, resolve_binary, run_bounded

BIN_ENV = "PA_TRACEFENCE_BIN"
DIRS_ENV = (
    "PA_TRACE_DIRS"  # os.pathsep (":" on Linux/macOS) separated allowed roots; default: the home directory.
)
# A root that is itself a symlink (a symlinked $HOME) is resolved; symlinks inside a root are still refused.
HINT = "tracefence is not installed. Install it in a venv (pip install the tracefence wheel) or set PA_TRACEFENCE_BIN."
MAX_BYTES = 16 * 1024 * 1024  # tracefence's own total limit
MAX_PATH = 1024
SUFFIXES = frozenset({".jsonl", ".ndjson", ".json"})
DENY_PARTS = frozenset({".ssh", ".gnupg", ".aws", ".kube", ".docker"})
DENY_SEQ = ((".config", "personal-assistant"), (".config", "local-llm"))
TITLES = {
    "TF001": "Sensitive-file access pattern",
    "TF002": "Network capability near sensitive access",
    "TF003": "Credential-like literal",
    "TF004": "Destructive shell command pattern",
    "TF005": "Tool outside the allowlist",
    "TF006": "Unknown tool",
    "TF007": "OpenCode runtime error",
}
_RULE = re.compile(r"^TF\d{3}$")
_SEV = frozenset({"high", "medium"})
_ERR = re.compile(r"^tracefence: (line \d{1,6}: )?[A-Za-z0-9 ,._()/-]{1,120}$")
MAX_FINDINGS = 50


class TraceRefused(Exception):
    """The path was refused before tracefence ran; the message is user-facing."""


def _root_pairs() -> list[tuple[Path, Path]]:
    """(root as configured, normalised; root fully resolved) for each allowed root that exists."""
    raw = os.environ.get(DIRS_ENV, "").strip()
    roots = [Path(p).expanduser() for p in raw.split(os.pathsep) if p.strip()] if raw else [Path.home()]
    out = []
    for r in roots:
        try:
            out.append((Path(os.path.normpath(r)), r.resolve(strict=True)))
        except OSError:
            continue
    return out


def allowed_roots() -> list[Path]:
    return [res for _, res in _root_pairs()]


def validate_trace_path(raw: str) -> Path:
    """Return the canonical path of an existing regular trace file inside an allowed root, else raise TraceRefused."""
    if not isinstance(raw, str) or not raw.strip():
        raise TraceRefused("give the path of a trace file")
    if len(raw) > MAX_PATH or any(ord(c) < 32 or ord(c) == 127 for c in raw):
        raise TraceRefused("that path is not valid")
    p = Path(raw.strip()).expanduser()
    if not p.is_absolute():
        raise TraceRefused("give an absolute path (or one starting with ~/)")
    if ".." in p.parts:
        raise TraceRefused("a path with .. is refused")
    if p.suffix.lower() not in SUFFIXES:
        raise TraceRefused("only .jsonl, .ndjson or .json trace files are accepted")
    if p.name.startswith(".env"):
        raise TraceRefused("that file name is refused")
    try:
        real = Path(os.path.realpath(p, strict=True))
    except OSError:
        raise TraceRefused("that file does not exist") from None
    expected = Path(os.path.normpath(p))
    for (
        configured,
        resolved,
    ) in _root_pairs():  # a symlinked $HOME (or root) is the user's own layout: resolve it
        if expected == configured or configured in expected.parents:
            expected = resolved / expected.relative_to(configured)
            break
    if real != expected:
        raise TraceRefused("symlinked paths are refused; give the canonical path")
    roots = allowed_roots()
    if not any(real == r or r in real.parents for r in roots):
        raise TraceRefused("that file is outside the allowed folders")
    parts = real.parts
    if DENY_PARTS & set(parts) or any(
        parts[i : i + len(seq)] == seq for seq in DENY_SEQ for i in range(len(parts))
    ):
        raise TraceRefused("that folder is never audited")
    try:
        fd = os.open(real, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        raise TraceRefused("that file cannot be opened") from None
    try:
        st = os.fstat(fd)
    finally:
        os.close(fd)
    if not stat.S_ISREG(st.st_mode):
        raise TraceRefused("that is not a regular file")
    if st.st_size > MAX_BYTES:
        raise TraceRefused("that file is larger than 16 MiB")
    if st.st_size == 0:
        raise TraceRefused("that file is empty")
    return real


def _ints(v: Any, limit: int = 20) -> list[int]:
    if not isinstance(v, list):
        return []
    return [x for x in v if isinstance(x, int) and not isinstance(x, bool) and 0 < x < 10_000_000][:limit]


def distill(report: Any) -> dict[str, Any] | None:
    """Keep only whitelisted, fixed-shape fields from the tool's JSON report."""
    if not isinstance(report, dict) or not isinstance(report.get("findings"), list):
        return None
    findings = []
    for f in report["findings"]:
        if not isinstance(f, dict):
            continue
        rule, sev, line = f.get("rule"), f.get("severity"), f.get("line")
        if not (isinstance(rule, str) and _RULE.match(rule) and sev in _SEV):
            continue
        if not isinstance(line, int) or isinstance(line, bool) or line <= 0:
            continue
        findings.append(
            {
                "rule": rule,
                "severity": sev,
                "title": TITLES.get(rule, "tracefence finding"),
                "line": line,
                "related_lines": _ints(f.get("related_lines")),
            }
        )
    raw_counts = report.get("counts")
    counts: dict[str, Any] = raw_counts if isinstance(raw_counts, dict) else {}
    high = (
        counts.get("high")
        if isinstance(counts.get("high"), int)
        else sum(f["severity"] == "high" for f in findings)
    )
    med = (
        counts.get("medium")
        if isinstance(counts.get("medium"), int)
        else sum(f["severity"] == "medium" for f in findings)
    )
    rec = report.get("records")
    return {
        "complete": report.get("complete") is True,
        "records": rec if isinstance(rec, int) and not isinstance(rec, bool) else None,
        "high": high,
        "medium": med,
        "findings": findings[:MAX_FINDINGS],
        "more": max(0, len(findings) - MAX_FINDINGS),
    }


class TracefenceAdapter:
    def __init__(self, binary: str | None = None, *, timeout: float = 30.0) -> None:
        self.binary = resolve_binary(binary, BIN_ENV, ("tracefence",))
        self.timeout = timeout

    def available(self) -> bool:
        return self.binary is not None

    async def audit(self, raw_path: str) -> dict[str, Any]:
        """{'status': 'clean'|'findings'|'error'|'not_installed'|'refused', ...}. Never raises for expected failures."""
        if self.binary is None:
            return {"status": "not_installed", "reason": HINT}
        try:
            path = validate_trace_path(raw_path)
        except TraceRefused as exc:
            return {"status": "refused", "reason": str(exc)}
        env = child_env()  # no secrets in the child at all
        run = await run_bounded(
            [self.binary, "--format", "json", "--fail-on", "medium", str(path)],
            env=env,
            timeout=self.timeout,
            max_out=2 * 1024 * 1024,
            max_err=1024,
            cwd=str(path.parent),
        )
        if run.timed_out:
            return {"status": "error", "reason": "tracefence did not finish in time"}
        if run.code == 2:
            line = next((ln for ln in run.err.splitlines() if ln.strip()), "")
            if _ERR.match(line.strip()):
                return {"status": "error", "reason": line.strip()}
            return {"status": "error", "reason": "tracefence rejected the file (exit 2)"}
        if run.code not in (0, 1) or run.truncated:
            return {"status": "error", "reason": f"tracefence failed (exit {run.code})"[:100]}
        try:
            data = distill(json.loads(run.out))
        except ValueError:
            data = None
        if data is None:
            return {"status": "error", "reason": "tracefence output was not the expected report"}
        return {"status": "findings" if data["findings"] else "clean", **data}
