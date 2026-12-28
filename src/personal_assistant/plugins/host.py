"""Runs plug-ins as child processes and talks protocol 1 to them.

- stdio: one JSON request per line on the child's stdin, one JSON reply per line on its stdout.
- http:  `POST http://127.0.0.1:<port>/v1/rpc` with `Authorization: Bearer <token>`. The console generates the token,
  stores it 0600 in the plug-in's home (outside its folder) and tells the child only the FILE PATH. The token is never
  put in argv, the child's environment, a log line or an audit row, and it is never sent anywhere but that one port,
  and only after /proc shows the listener is a socket held by the child's own process group.
- unix:  JSON lines over a Unix socket at `$PA_PLUGIN_SOCKET`, in a console-owned 0700 folder. Before the first
  request the console checks SO_PEERCRED: the serving process must be ours and in the child's process group. No token.

Children run with `-I -B -X pycache_prefix=<throwaway>`: bytecode is never read from or written to the plug-in folder,
and a folder holding bytecode, native modules, `.pth` files or site hooks is refused (pinning covers what runs).
stderr (and stdout for http/unix) is drained into a log capped at 1 MiB; a child that writes over 10 MiB is killed.

Every request (start + hello included) has a hard timeout (5 s by default; a protocol 1.1 tool may declare its own
`timeout_s`, 1-60 s). Waiting for another request to the same plug-in has its own limit and ends as `busy`, which is not
a failure: a long call is never killed because a short one queued behind it. A timeout, a crash, a reply over 256 KB or a
malformed reply kills the child's whole process group and counts against a per-plug-in circuit breaker (3 failures open
it). A plug-in can therefore never block the console. Children get a sanitised environment (the console supervisor's
allowlist: PATH, HOME, LANG, VIRTUAL_ENV, XDG_*), never the console's secrets.

Before every start AND every call the manifest is re-read and re-hashed (`catalog.ready`), and at start the live `hello`
must report exactly the approved tool names and descriptions (and the manifest's protocol): a changed plug-in is refused
until the user re-trusts it.

Protocol 1.1 (backwards compatible: a protocol-1 plug-in is driven exactly as before):
- `hello` params advertise `{"protocol": "1.1", "accepts": ["1", "1.1"]}`; the reply's `protocol` must equal the manifest's.
- A call result may be `{"text", "owner_text", "category"}`. `owner_text` goes ONLY to the user view (the last-result
  file read by `GET /api/v1/plugins/<id>/last-result` and `pa plugins result <id>`), never to the model; `category` can
  only make that answer stricter. The key `owner_text` is never forwarded to the model whatever the protocol.
- An error reply's message is kept, cleaned: <= 300 characters on one line for the model (as fenced DATA, READ tools
  only) and <= 1 KB for the user view. Traceback frames are dropped (the final exception line is kept).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import secrets
import shutil
import signal
import socket
import stat
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import httpx

from personal_assistant.adapters.base import SourceUnavailable
from personal_assistant.adapters.breaker import CircuitBreaker
from personal_assistant.console.supervisor import sanitized_env
from personal_assistant.plugins.catalog import (
    MAX_OWNER_ERROR_BYTES,
    PluginCatalog,
    PluginError,
    clean_owner_text,
)
from personal_assistant.plugins.manifest import LATEST_PROTOCOL, PROTOCOLS, Manifest, resolve_argv
from personal_assistant.security.injection import cap_bytes, sanitize
from personal_assistant.tls import shared_ssl_context

__all__ = [
    "DEFAULT_TIMEOUT_S",
    "ERROR_CODES",
    "MAX_REPLY_BYTES",
    "CallResult",
    "PluginError",
    "PluginHost",
    "clean_error",
    "clean_text",
    "split_result",
]

DEFAULT_TIMEOUT_S = 5.0
MAX_REPLY_BYTES = 256 * 1024  # a reply line larger than this is a flood: the child is killed
MAX_TEXT_BYTES = 4096  # what one tool result may carry on to the model (the loop caps again when it fences)
MAX_ITEM_CHARS = 500
MAX_ITEMS = 20
LOG_CAP = 1024 * 1024  # the per-plug-in log is truncated in place when it would grow past this
OUTPUT_KILL_BYTES = (
    10 * 1024 * 1024
)  # a child that writes more than this to stderr (or http/unix stdout) is killed
PROTOCOL = 1  # the request envelope's "v": unchanged in 1.1
MAX_MODEL_ERROR_CHARS = 300  # a plug-in's error message as the model may see it
# The stable `kind` words of PluginError (audit `reason`, the model-visible `code`). Documented.
ERROR_CODES = frozenset(
    {
        "timeout",  # no answer within the tool's time limit: child killed, counts against the breaker
        "breaker_open",  # too many recent failures: refused at once for a while
        "changed",  # files, manifest or live hello differ from what the user approved
        "failed",  # crash, malformed or oversized reply, transport error: child killed, counts against the breaker
        "plugin_error",  # the plug-in answered `ok: false` (its message is passed on, cleaned)
        "busy",  # another request to this plug-in was still running: nothing was sent, not a failure
        "disabled",
        "invalid",
        "unknown_tool",
        "unknown_source",
        "kill_switch",
    }
)
_TB_START = "Traceback (most recent call last)"
_TB_FRAME = re.compile(r"\A\s*File \"[^\"\n]{0,500}\", line \d+")


class _Infra(Exception):
    """Transport failure: counts against the breaker and kills the child."""


class _Refused(Exception):
    """The live plug-in does not match what the user approved."""


class _NoExtraEnv:
    env_allow: tuple[str, ...] = ()


def clean_text(value: Any, limit: int = MAX_TEXT_BYTES) -> str:
    """Plug-in output as inert text: fence markers, control and zero-width characters removed, every `<` escaped,
    capped. The loop wraps it as DATA again; this makes it safe even where it is shown or stored first."""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    text = sanitize(cap_bytes(sanitize(text), limit))
    return text.replace("<", "&lt;")


def clean_error(value: Any) -> tuple[str, str]:
    """(model text, owner text) from a plug-in's error message. Traceback frames are dropped and only the final
    exception line of a traceback is kept (no stack traces anywhere); then escapes and control characters go. The model
    text is one line of at most 300 characters, fence-safe (`clean_text`); the user text keeps lines, at most 1 KB."""
    if isinstance(value, dict) and isinstance(value.get("message"), str):
        value = value["message"]
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    text = text[: 16 * 1024]
    kept: list[str] = []
    in_tb = False
    for line in text.splitlines():
        if _TB_START in line:
            head = line.split(_TB_START, 1)[0].strip()
            if head:
                kept.append(head)
            in_tb = True
            continue
        if in_tb and (not line.strip() or line[:1].isspace()):
            continue  # frames and source lines of a traceback
        in_tb = False
        if _TB_FRAME.match(line):
            continue
        kept.append(line)
    owner = clean_owner_text("\n".join(kept), MAX_OWNER_ERROR_BYTES).strip()
    model = " ".join(clean_text(owner, 4 * MAX_MODEL_ERROR_CHARS).split())[:MAX_MODEL_ERROR_CHARS]
    return model, owner


@dataclass(frozen=True)
class CallResult:
    """One tool answer, split by audience. `text` may go to the model (READ tools, as fenced DATA); `owner_text` and
    `owner_view` go only to the user view; `category` is what the plug-in claimed for this answer (protocol 1.1)."""

    text: str
    owner_text: str | None = None
    category: str | None = None
    text_for_owner: str = ""  # the same text cleaned for the user view (for owner_only tools)


def split_result(result: Any, protocol: str) -> CallResult:
    """Split a `call` result. `owner_text` is never part of the model text, whatever the protocol; `owner_text` and
    `category` are honoured only from protocol 1.1 plug-ins."""
    owner: str | None = None
    claimed: str | None = None
    if isinstance(result, dict):
        rest = {k: v for k, v in result.items() if k not in ("owner_text", "category")}
        if protocol != "1":
            ot = result.get("owner_text")
            owner = clean_owner_text(ot) if isinstance(ot, str) and ot else None
            if "category" in result:
                c = result["category"]
                claimed = c if isinstance(c, str) and re.fullmatch(r"[a-z_]{1,30}", c) else "invalid"
        else:
            if "category" in result:
                rest["category"] = result["category"]  # protocol 1: an ordinary key of the answer, as before
        if set(rest) == {"text"} and isinstance(rest["text"], str):
            raw: Any = rest["text"]
        elif not rest:
            raw = ""
        else:
            raw = rest
    else:
        raw = result
    return CallResult(clean_text(raw), owner, claimed, clean_owner_text(raw))


@dataclass
class _Child:
    proc: asyncio.subprocess.Process
    started: float = field(default_factory=time.monotonic)
    seq: int = 0
    reader: asyncio.StreamReader | None = None  # unix transport: the verified connection
    writer: asyncio.StreamWriter | None = None
    drains: list[asyncio.Task[None]] = field(default_factory=list)


class PluginHost:
    def __init__(self, catalog: PluginCatalog, *, timeout_s: float = DEFAULT_TIMEOUT_S) -> None:
        self.catalog = catalog
        self.timeout_s = timeout_s
        self._children: dict[str, _Child] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._breakers: dict[str, CircuitBreaker] = {}

    # ---- introspection (console page, tests)
    def breaker(self, pid: str) -> CircuitBreaker:
        if pid not in self._breakers:
            self._breakers[pid] = CircuitBreaker(
                f"plug-in {pid}", threshold=3, base_s=15.0, max_s=300.0, burst_s=0.0
            )
        return self._breakers[pid]

    def pid(self, pid: str) -> int | None:
        c = self._children.get(pid)
        return c.proc.pid if c is not None and c.proc.returncode is None else None

    def token_path(self, pid: str) -> Path:
        return self.catalog.token_path(pid)

    def status(self) -> list[dict[str, Any]]:
        return [
            {"id": pid, "running": self.pid(pid) is not None, "breaker": self.breaker(pid).snapshot()}
            for pid in sorted(set(self._children) | set(self._breakers))
        ]

    # ---- public calls
    async def call_tool(self, pid: str, tool: str, args: dict[str, Any]) -> str:
        """The model-safe text of one call (protocol 1 shape). See `call` for the full split."""
        return (await self.call(pid, tool, args)).text

    def tool_timeout(self, m: Manifest, tool: str) -> float:
        decl = m.tool(tool)
        return float(decl.timeout_s) if decl is not None and decl.timeout_s is not None else self.timeout_s

    async def call(self, pid: str, tool: str, args: dict[str, Any]) -> CallResult:
        """Call a tool. Every outcome (ok, plug-in error, transport failure) is recorded for the user view; what the
        model may see is decided by tools/plugins.py from the returned CallResult or the raised PluginError."""
        m = self.catalog.ready(pid)
        decl = m.tool(tool)
        if decl is None:
            raise PluginError(f"plug-in {pid} has no tool {tool}", "unknown_tool")
        try:
            result = await self._request(m, "call", {"tool": tool, "args": args}, self.tool_timeout(m, tool))
        except PluginError as e:
            await self._record(pid, tool, ok=False, code=e.kind, error=e.owner_detail or str(e))
            raise
        cr = split_result(result, m.protocol)
        owner = cr.owner_text
        if decl.owner_only:  # everything it says is for the user; the model gets our own fixed line only
            owner = "\n\n".join(x for x in (cr.text_for_owner.strip(), owner or "") if x) or None
            if owner is not None:
                owner = clean_owner_text(owner)
            cr = CallResult("", owner, cr.category, "")
        elif owner is not None:
            cr = CallResult(cr.text, owner, cr.category, cr.text_for_owner)
        await self._record(pid, tool, ok=True, owner_text=owner)
        return cr

    async def _record(self, pid: str, tool: str, **rec: Any) -> None:
        try:
            await asyncio.to_thread(self.catalog.record_result, pid, tool, **rec)
        except Exception:  # noqa: BLE001 - the user view is best effort; a call never fails because of it
            return

    async def summary(self, pid: str, source: str, query: str) -> list[dict[str, str]]:
        m = self.catalog.ready(pid)
        if m.source(source) is None:
            raise PluginError(f"plug-in {pid} has no source {source}", "unknown_source")
        result = await self._request(m, "summary", {"source": source, "query": query[:300]})
        items = result.get("items") if isinstance(result, dict) else None
        out: list[dict[str, str]] = []
        for it in items if isinstance(items, list) else []:
            if isinstance(it, dict) and isinstance(it.get("text"), str) and it["text"].strip():
                ref = "".join(ch for ch in str(it.get("id", len(out))) if ch.isalnum() or ch in "_-.")[
                    :40
                ] or str(len(out))
                text = " ".join(clean_text(it["text"], 2 * MAX_ITEM_CHARS).split())[:MAX_ITEM_CHARS]
                out.append({"id": ref, "text": text})
            if len(out) >= MAX_ITEMS:
                break
        return out

    async def aclose(self) -> None:
        for pid in list(self._children):
            await self._kill(pid)

    # ---- request with timeout + breaker
    async def _request(
        self, m: Manifest, method: str, params: dict[str, Any], timeout_s: float | None = None
    ) -> Any:
        limit = self.timeout_s if timeout_s is None else timeout_s
        br = self.breaker(m.id)
        try:
            br.before()
        except SourceUnavailable as e:
            raise PluginError(str(e), "breaker_open") from None
        lock = self._locks.setdefault(m.id, asyncio.Lock())
        # Waiting for the plug-in's previous request is NOT the plug-in failing: give up as `busy` without killing the
        # child (that would end the long call it is serving) and without counting against the breaker.
        try:
            async with asyncio.timeout(limit):
                await lock.acquire()
        except TimeoutError:
            raise PluginError(
                f"plug-in {m.id} is busy with another request; try again in a moment", "busy"
            ) from None
        try:
            async with asyncio.timeout(limit):
                result = await self._send(m, method, params)
        except TimeoutError:
            await self._kill(m.id)
            br.failure()
            raise PluginError(f"plug-in {m.id} did not answer within {limit:g} s", "timeout") from None
        except _Refused:
            await self._kill(m.id)
            br.failure()
            raise PluginError(
                f"plug-in {m.id} changed since you approved it (its live tool list differs); re-trust it",
                "changed",
            ) from None
        except (_Infra, OSError, ValueError, httpx.HTTPError) as e:
            await self._kill(m.id)
            br.failure()
            raise PluginError(
                f"plug-in {m.id} failed: {' '.join(str(e).split())[:120] or type(e).__name__}", "failed"
            ) from None
        finally:
            lock.release()
        br.success()
        return result

    async def _send(self, m: Manifest, method: str, params: dict[str, Any]) -> Any:
        child = await self._ensure(m)
        return await self._exchange(m, child, method, params)

    async def _exchange(self, m: Manifest, child: _Child, method: str, params: dict[str, Any]) -> Any:
        child.seq += 1
        req = {"v": PROTOCOL, "id": child.seq, "method": method, "params": params}
        if m.transport.kind == "stdio":
            reply = await self._stdio(child, req)
        elif m.transport.kind == "unix":
            reply = await self._unix(child, req)
        else:
            reply = await self._http(m, child, req)
        if not isinstance(reply, dict) or reply.get("id") != child.seq:
            raise _Infra("reply does not match the request")
        if reply.get("ok") is not True:
            # the plug-in answered and said no: not an outage, the child stays up. Its message is passed on cleaned
            # (protocol 1 plug-ins too: it is the same field), never as an instruction: see tools/plugins.py.
            err = reply.get("error")
            model, owner = clean_error(err) if err not in (None, "") else ("", "")
            raise PluginError(
                f"plug-in {m.id} refused the request",
                "plugin_error",
                model_detail=model or None,
                owner_detail=owner or None,
            )
        return reply.get("result")

    async def _stdio(self, child: _Child, req: dict[str, Any]) -> Any:
        proc = child.proc
        if proc.stdin is None or proc.stdout is None or proc.returncode is not None:
            raise _Infra("process is not running")
        proc.stdin.write((json.dumps(req) + "\n").encode())
        await proc.stdin.drain()
        try:
            line = await proc.stdout.readuntil(b"\n")
        except asyncio.IncompleteReadError:
            raise _Infra("process exited") from None
        except asyncio.LimitOverrunError:
            raise _Infra("reply too large") from None
        return json.loads(line)

    async def _unix(self, child: _Child, req: dict[str, Any]) -> Any:
        if child.reader is None or child.writer is None or child.proc.returncode is not None:
            raise _Infra("process is not running")
        child.writer.write((json.dumps(req) + "\n").encode())
        await child.writer.drain()
        try:
            line = await child.reader.readuntil(b"\n")
        except asyncio.IncompleteReadError:
            raise _Infra("process closed the socket") from None
        except asyncio.LimitOverrunError:
            raise _Infra("reply too large") from None
        return json.loads(line)

    async def _http(self, m: Manifest, child: _Child, req: dict[str, Any]) -> Any:
        # The token goes only to a listener held by our own child's process group: another local program
        # that grabbed the port first, or after our child died, never sees it.
        if not await asyncio.to_thread(_listener_owned, m.transport.port or 0, child.proc.pid):
            raise _Infra("the port is not held by the plug-in's own process")
        token = _read_token(self.catalog.token_path(m.id))
        url = f"http://127.0.0.1:{m.transport.port}/v1/rpc"  # built here from a validated port: loopback only
        async with httpx.AsyncClient(
            trust_env=False, follow_redirects=False, timeout=self.timeout_s, verify=shared_ssl_context()
        ) as client:
            async with client.stream(
                "POST", url, json=req, headers={"Authorization": f"Bearer {token}"}
            ) as r:
                if r.status_code != 200:
                    raise _Infra(f"HTTP {r.status_code}")
                body = b""
                async for chunk in r.aiter_bytes():
                    body += chunk
                    if len(body) > MAX_REPLY_BYTES:
                        raise _Infra("reply too large")
        return json.loads(body)

    # ---- process lifecycle
    async def _ensure(self, m: Manifest) -> _Child:
        child = self._children.get(m.id)
        if child is not None and child.proc.returncode is None:
            return child
        if child is not None:
            await self._kill(m.id)
        home = self.catalog.home(m.id)
        data = self.catalog.data_dir(m.id)
        for d in (home, data):
            d.mkdir(parents=True, exist_ok=True, mode=0o700)
            os.chmod(d, 0o700)
        env = sanitized_env(cast(Any, _NoExtraEnv()))
        pycache = home / "pycache"  # throwaway: bytecode is never read from or written to the plug-in folder
        shutil.rmtree(pycache, ignore_errors=True)
        pycache.mkdir(mode=0o700)
        env.update({"PA_PLUGIN_ID": m.id, "PA_PLUGIN_DATA_DIR": str(data), "PA_PLUGIN_PROTOCOL": m.protocol})
        for k in [k for k in env if k.startswith("PYTHON") and k != "PYTHONUNBUFFERED"]:
            del env[k]  # sanitized_env passes none today; belt and braces for a future allow-list change
        env.update({"PYTHONDONTWRITEBYTECODE": "1", "PYTHONPYCACHEPREFIX": str(pycache)})
        if m.transport.kind == "http":
            assert m.transport.port is not None
            if _port_busy(m.transport.port):
                raise _Infra(f"port {m.transport.port} is already in use by another program")
            _write_token(self.catalog.token_path(m.id))  # a fresh token for every start
            env.update(
                {
                    "PA_PLUGIN_PORT": str(m.transport.port),
                    "PA_PLUGIN_TOKEN_FILE": str(self.catalog.token_path(m.id)),
                }
            )
        sock_path: Path | None = None
        if m.transport.kind == "unix":
            sock_dir = home / "sock"  # console-owned, 0700: only this user can even reach the socket
            shutil.rmtree(sock_dir, ignore_errors=True)
            sock_dir.mkdir(mode=0o700)
            sock_path = sock_dir / "rpc.sock"
            if len(os.fsencode(sock_path)) > 100:
                raise _Infra("the plug-in data path is too long for a unix socket")
            env["PA_PLUGIN_SOCKET"] = str(sock_path)
        proc = await asyncio.create_subprocess_exec(
            *resolve_argv(m, pycache=pycache),
            stdin=asyncio.subprocess.PIPE if m.transport.kind == "stdio" else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,  # drained into the capped log
            cwd=str(data),
            env=env,
            start_new_session=True,  # its own process group: a kill takes every grandchild too
            limit=MAX_REPLY_BYTES,
            close_fds=True,
        )
        child = _Child(proc)
        self._children[m.id] = child
        budget = [OUTPUT_KILL_BYTES]
        log_path = self.catalog.log_path(m.id)
        streams = [proc.stderr] if m.transport.kind == "stdio" else [proc.stderr, proc.stdout]
        child.drains = [
            asyncio.create_task(self._drain(m.id, child, st, log_path, budget))
            for st in streams
            if st is not None
        ]
        try:
            if m.transport.kind == "http":
                await _wait_port(m.transport.port or 0, proc)
            if sock_path is not None:
                await self._connect_unix(child, sock_path)
            hello = {"protocol": LATEST_PROTOCOL, "accepts": list(PROTOCOLS)}
            _check_hello(m, await self._exchange(m, child, "hello", hello))
        except BaseException:
            await self._kill(m.id)  # a child that has not passed hello never serves a call
            raise
        return child

    async def _connect_unix(self, child: _Child, path: Path) -> None:
        proc = child.proc
        while proc.returncode is None and not path.exists():
            await asyncio.sleep(0.02)
        if proc.returncode is not None:
            raise _Infra("process exited before it listened")
        st = os.lstat(path)
        if not stat.S_ISSOCK(st.st_mode) or st.st_uid != os.getuid():
            raise _Infra("the plug-in socket is not a socket owned by you")
        reader, writer = await asyncio.open_unix_connection(str(path), limit=MAX_REPLY_BYTES)
        sock = writer.get_extra_info("socket")
        if sock is None or not _peer_is_child(sock, proc.pid):
            writer.close()
            raise _Infra("the socket is not served by the plug-in's own process")
        child.reader, child.writer = reader, writer

    async def _drain(
        self, pid: str, child: _Child, stream: asyncio.StreamReader, path: Path, budget: list[int]
    ) -> None:
        """Copy a child's stderr (and, for http/unix, stdout) into its log: truncated in place at LOG_CAP, and the child
        is killed once it has written OUTPUT_KILL_BYTES in total."""
        try:
            fd = _open_log(path)
        except OSError:
            fd = -1  # no usable log (a link or a special file in its place): keep draining, keep nothing
        try:
            while chunk := await stream.read(65536):
                budget[0] -= len(chunk)
                if budget[0] < 0:
                    with contextlib.suppress(OSError):
                        if fd >= 0:
                            os.write(fd, b"\n[console] plug-in output over the limit: stopped\n")
                    if self._children.get(pid) is child:
                        await self._kill(pid)
                    return
                if fd < 0:
                    continue
                with contextlib.suppress(OSError):
                    if os.fstat(fd).st_size + len(chunk) > LOG_CAP:
                        os.ftruncate(fd, 0)
                        os.write(fd, b"[console] log truncated at 1 MiB\n")
                    os.write(fd, chunk[:LOG_CAP])
        finally:
            if fd >= 0:
                os.close(fd)

    async def _kill(self, pid: str) -> None:
        child = self._children.pop(pid, None)
        if child is None:
            return
        if child.writer is not None:
            with contextlib.suppress(Exception):
                child.writer.close()
        current = asyncio.current_task()
        for task in child.drains:
            if task is not current:
                task.cancel()
        proc = child.proc
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGKILL)
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
        with contextlib.suppress(Exception):
            await asyncio.wait_for(proc.wait(), 2.0)
        for t in (proc.stdin,):
            if t is not None:
                with contextlib.suppress(Exception):
                    t.close()


def _hello_protocol(v: Any) -> str | None:
    if v == 1 and type(v) is int:
        return "1"
    if v == "1.1" or (type(v) is float and v == 1.1):
        return "1.1"
    return None


def _check_hello(m: Manifest, hello: Any) -> None:
    if not isinstance(hello, dict) or hello.get("id") != m.id:
        raise _Refused()
    if (
        _hello_protocol(hello.get("protocol")) != m.protocol
    ):  # the live process must speak what the user approved
        raise _Refused()
    tools = hello.get("tools")
    if tools is None:
        return  # optional; when given it must match the approved manifest exactly
    if not isinstance(tools, list):
        raise _Refused()
    live = {(t.get("name"), t.get("description")) for t in tools if isinstance(t, dict)}
    if len(live) != len(tools) or live != {(t.name, t.description) for t in m.tools}:
        raise _Refused()


# ---- token and file helpers
def _write_token(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with contextlib.suppress(FileNotFoundError):
        os.unlink(path)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(secrets.token_urlsafe(32))


def _read_token(path: Path) -> str:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
            raise _Infra("token file is not private")
        with os.fdopen(os.dup(fd), "r", encoding="utf-8") as f:
            return f.read(200).strip()
    finally:
        os.close(fd)


def _open_log(path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    # O_NONBLOCK and a regular-file check: a FIFO put in place of the log must not hang the console
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK
    with contextlib.suppress(FileNotFoundError):
        st = os.lstat(path)
        if not stat.S_ISREG(st.st_mode):
            raise OSError("plug-in log is not a regular file")
        if st.st_size > LOG_CAP:
            flags |= os.O_TRUNC
    fd = os.open(path, flags, 0o600)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise OSError("plug-in log is not a regular file")
    os.fchmod(fd, 0o600)
    return fd


def _peer_is_child(sock: socket.socket, pgid: int) -> bool:
    """SO_PEERCRED: the process serving the socket is ours (same uid) and in the child's process group."""
    if not hasattr(socket, "SO_PEERCRED"):  # macOS: LOCAL_PEERPID not ported yet: fail closed, never serve
        return False
    raw = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
    pid, uid, _gid = struct.unpack("3i", raw)
    if uid != os.getuid() or pid <= 0:
        return False
    try:
        return pid == pgid or os.getpgid(pid) == pgid
    except ProcessLookupError:
        return False


def _listening_inodes(port: int) -> set[str]:
    out: set[str] = set()
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            lines = Path(table).read_text().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            f = line.split()
            if len(f) > 9 and f[3] == "0A" and int(f[1].rsplit(":", 1)[1], 16) == port:
                out.add(f[9])
    return out


def _listener_owned(port: int, pgid: int) -> bool:
    """True when every listener on the port is a socket held by a process in process group `pgid` (Linux /proc).
    Fails closed: no /proc, no listener, or any listener held elsewhere gives False."""
    inodes = _listening_inodes(port)
    if not inodes:
        return False
    held: set[str] = set()
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            st = (d / "stat").read_text()
            if int(st[st.rindex(")") + 2 :].split()[2]) != pgid:
                continue
            for fd in (d / "fd").iterdir():
                link = os.readlink(fd)
                if link.startswith("socket:["):
                    held.add(link[8:-1])
        except (OSError, ValueError):
            continue
    return inodes <= held


def _port_busy(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.2)
        return s.connect_ex(("127.0.0.1", port)) == 0


async def _wait_port(port: int, proc: asyncio.subprocess.Process) -> None:
    while proc.returncode is None:
        if _port_busy(port):
            return
        await asyncio.sleep(0.05)
    raise _Infra("process exited before it listened")
