"""`pa approve` (bind it to a hotkey): approve the action the assistant is challenging right now.

`pa approve --list` lists every action waiting for approval (id, tool, preview) and `pa approve <id>` approves one by
its id or a unique id prefix (`--reject` rejects it), over the local API, the same as a click on the Approvals page.
The server's DB holds the pending actions, so this works from any terminal while `pa serve` runs.

Order of attempts: the native daemon's control socket (it forwards an `approve` message over /ws/voice), then the
local HTTP API with a one-time login token (the same dance `pa voice` does). Either way the server approves only the
currently challenged action, inside its 20 s window, and refuses while the screen is locked. This sits inside the
same-user trust boundary as the session token: a process running as you can already do it. That limit is accepted.
"""

from __future__ import annotations

import argparse
from typing import Any

import httpx

from personal_assistant import ports


def _http(reject: bool, transport: httpx.BaseTransport | None = None) -> dict[str, Any]:
    """Log in with this command's own one-time token kind, send the CSRF header the API needs, and always drop
    the session afterwards so no long-lived cookie is left behind by a hotkey."""
    from personal_assistant.security.auth import create_login_token

    origin = ports.assistant_url()
    headers = {"Origin": origin}
    try:
        with httpx.Client(base_url=origin, timeout=10.0, headers=headers, transport=transport) as c:
            r = c.get(
                "/auth", params={"t": create_login_token(kind="cli"), "k": "cli"}, follow_redirects=False
            )
            if r.status_code not in (200, 303):
                return {"ok": False, "error": "login failed (is `pa serve` running?)"}
            try:
                c.get("/")  # any page sets the CSRF cookie
                csrf = {"X-CSRF-Token": c.cookies.get("pa_csrf") or ""}
                path = "/api/v1/voice-approvals/" + ("reject" if reject else "approve")
                r = c.post(path, headers=csrf)
                if r.status_code == 200:
                    return {"ok": True, "status": r.json().get("status")}
                return {"ok": False, "error": r.json().get("detail", f"HTTP {r.status_code}")}
            finally:
                try:
                    c.post("/api/v1/session/revoke", headers=csrf)
                except httpx.HTTPError:
                    pass
    except (httpx.HTTPError, ValueError, OSError) as exc:
        return {"ok": False, "error": type(exc).__name__}


def _session(transport: httpx.BaseTransport | None, fn: Any) -> dict[str, Any]:
    """Log in with a one-time `cli` token, run fn(client, csrf_headers), always revoke the session afterwards."""
    from personal_assistant.security.auth import create_login_token

    origin = ports.assistant_url()
    try:
        with httpx.Client(
            base_url=origin, timeout=10.0, headers={"Origin": origin}, transport=transport
        ) as c:
            r = c.get(
                "/auth", params={"t": create_login_token(kind="cli"), "k": "cli"}, follow_redirects=False
            )
            if r.status_code not in (200, 303):
                return {"ok": False, "error": "login failed (is `pa serve` running?)"}
            c.get("/")  # any page sets the CSRF cookie
            csrf = {"X-CSRF-Token": c.cookies.get("pa_csrf") or ""}
            try:
                out: dict[str, Any] = fn(c, csrf)
                return out
            finally:
                try:
                    c.post("/api/v1/session/revoke", headers=csrf)
                except httpx.HTTPError:
                    pass
    except (httpx.HTTPError, ValueError, OSError) as exc:
        return {"ok": False, "error": type(exc).__name__}


def _pending(c: httpx.Client) -> list[dict[str, Any]]:
    r = c.get("/api/v1/approvals")
    r.raise_for_status()
    items = r.json()
    return [
        {"id": str(i.get("id")), "tool": str(i.get("tool")), "preview": str(i.get("preview", ""))}
        for i in items
        if isinstance(i, dict)
    ]


def list_pending(transport: httpx.BaseTransport | None = None) -> dict[str, Any]:
    return _session(transport, lambda c, _h: {"ok": True, "items": _pending(c)})


def decide_by_id(
    prefix: str, reject: bool = False, transport: httpx.BaseTransport | None = None
) -> dict[str, Any]:
    """Approve (or reject) one pending action by its id or a unique prefix (at least 4 characters)."""
    prefix = prefix.strip().lower()
    if len(prefix) < 4:
        return {"ok": False, "error": "give at least 4 characters of the id (see `pa approve --list`)"}

    def go(c: httpx.Client, h: dict[str, str]) -> dict[str, Any]:
        hits = [i for i in _pending(c) if i["id"].lower().startswith(prefix)]
        if not hits:
            return {"ok": False, "error": "no pending action with that id"}
        if len(hits) > 1:
            return {"ok": False, "error": "that id prefix matches more than one action; give more of it"}
        r = c.post(f"/api/v1/approvals/{hits[0]['id']}/" + ("reject" if reject else "approve"), headers=h)
        if r.status_code == 200:
            return {"ok": True, "id": hits[0]["id"], "status": r.json().get("status")}
        try:
            detail = r.json().get("detail", f"HTTP {r.status_code}")
        except ValueError:
            detail = f"HTTP {r.status_code}"
        return {"ok": False, "error": str(detail)}

    return _session(transport, go)


def run(reject: bool = False) -> dict[str, Any]:
    from personal_assistant.voice.native import control

    r = control.request("approve", "reject" if reject else None)
    if (
        r.get("ok") or "state" in r
    ):  # the server answered through the daemon (even a refusal): do not retry over HTTP
        return r
    return _http(reject)


def _cmd(args: argparse.Namespace) -> int:
    if args.list:
        lst = list_pending()
        if not lst.get("ok"):
            print(f"could not list: {lst.get('error', 'unknown')}")
            return 1
        for i in lst["items"]:
            print(f"{i['id'][:8]}  {i['tool']}  {i['preview']}")
        if not lst["items"]:
            print("nothing is waiting for approval")
        return 0
    if args.action_id:
        r = decide_by_id(args.action_id, bool(args.reject))
        print(
            ("rejected " if args.reject else "approved ") + r["id"][:8]
            if r.get("ok")
            else f"nothing approved: {r.get('error')}"
        )
        return 0 if r.get("ok") else 1
    r = run(bool(args.reject))
    if r.get("ok"):
        print("rejected" if args.reject else "approved")
        return 0
    print(f"nothing approved: {r.get('error', 'unknown')}")
    return 1


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p = subparsers.add_parser(
        "approve", help="approve the action being challenged right now (hotkey), or one by id (see --list)"
    )
    p.add_argument("action_id", nargs="?", help="id (or a unique prefix) of a pending action from --list")
    p.add_argument("--list", action="store_true", help="list the actions waiting for approval")
    p.add_argument("--reject", action="store_true", help="reject it instead")
    p.set_defaults(func=_cmd)
