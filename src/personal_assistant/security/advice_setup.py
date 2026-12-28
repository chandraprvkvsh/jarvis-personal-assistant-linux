"""Advice mode setup: the user's one-time, host-bound consent for the advice path.

Reached only from the user's own surfaces: `pa advice setup|show|revoke` and the `/settings/advice` page (web/advice.py,
with session, CSRF, Origin and screen-lock checks). It is NOT a tool, is not registered anywhere the model or the router
can reach, and nothing in the chat path imports it.

Rules enforced here, for both surfaces:
- there must be a model (a valid `llm_host.current`), because consent is bound to that host;
- health and relationship need the user to type the full model host name (the same rule as the `pa setup` wizard);
- the audit row `consent.advice_setup` holds category names, the host class and an 8-character hash, never the address.
"""

from __future__ import annotations

import hmac
import sqlite3
from dataclasses import dataclass
from typing import Any

from personal_assistant import llm_host
from personal_assistant.data.db import audit
from personal_assistant.security.consent import BOUND, LOCAL_HOSTS, PURPOSES, ConsentStore

__all__ = [
    "ADVICE_CATEGORIES",
    "AdviceSetupError",
    "SetupResult",
    "apply_setup",
    "badge_text",
    "banner_text",
    "host_label",
    "revoke",
    "status",
    "status_for_app",
]

ADVICE_CATEGORIES = (
    "general",
    "startup",
    "health",
    "relationship",
)  # the ones the user can tick, in display order
MOVED_BANNER = "Health and relationship context are off because the model moved; re-run setup on screen."
UNBOUND_BANNER = "Health and relationship context are off until Advice setup is run on screen."
NO_MODEL_BANNER = (
    "Health and relationship context are off because no model is configured; run setup on screen once one is."
)


PURPOSE_QUESTION = {
    "log_structuring": "Let the life logger send each new log sentence you say, alone, to this host to structure it",
    "private_details": "Let advice read the health and relationship entries themselves on this host, not only counts",
}


class AdviceSetupError(ValueError):
    """Setup refused. The message is safe to show and never contains the address."""


@dataclass(frozen=True)
class SetupResult:
    categories: list[str]
    host_class: str
    host_sha8: str


def host_label(cls: str | None) -> str:
    return llm_host.HOST_CLASS_LABEL.get(cls or "", "no model")


def clear_text_warning(cls: str | None) -> str:
    if cls == "lan":
        return (
            "This model is reached over plain http on your LAN: prompts, replies and the key cross the network in clear "
            "text. That is acceptable on a LAN you control; use https if it is shared or untrusted."
        )
    if cls == "https":
        return "This model is a remote host: your prompts and any context you allow leave this computer."
    return ""


def apply_setup(
    conn: sqlite3.Connection,
    chosen: set[str],
    confirm: str,
    *,
    actor: str = "user",
    purposes: set[str] | None = None,
) -> SetupResult:
    """Grant exactly `chosen` (a subset of ADVICE_CATEGORIES) and `purposes` (a subset of consent.PURPOSES; none when
    omitted) to the model host in use now. Other stored categories (finance) keep their values. A purpose sends the
    user's own words to the model, so it needs the typed host name like health does. Raises AdviceSetupError when
    refused; nothing is written then."""
    unknown = chosen - set(ADVICE_CATEGORIES)
    if unknown:
        raise AdviceSetupError("unknown category")
    want_purposes = set(purposes or ())
    if want_purposes - set(PURPOSES):
        raise AdviceSetupError("unknown purpose")
    host = llm_host.current()
    if host is None:
        raise AdviceSetupError(
            "No model is configured (or its URL is refused), so there is no host to grant context to."
        )
    if "private_details" in want_purposes and llm_host.host_class(host) not in LOCAL_HOSTS:
        raise AdviceSetupError(
            "Private details are only for a model on this computer or your own local network."
        )
    if chosen & set(BOUND) or want_purposes:
        want = llm_host.confirm_word(host)
        if not confirm or not hmac.compare_digest(confirm.strip().lower().encode(), want.lower().encode()):
            raise AdviceSetupError("The confirmation text does not match the model host name.")
    store = ConsentStore(conn)
    cats, _old_host, _g = store.stored()
    for c in ADVICE_CATEGORIES:
        cats[c] = c in chosen
    store.bind(cats, host, {p: p in want_purposes for p in PURPOSES})
    cls = llm_host.current_class() or "none"
    names = [c for c in ADVICE_CATEGORIES if c in chosen]
    detail = {"categories": ",".join(names), "host_class": cls, "host_sha8": llm_host.sha8(host)}
    if want_purposes:
        detail["purposes"] = ",".join(p for p in PURPOSES if p in want_purposes)
    audit(conn, actor, "consent.advice_setup", outcome="ok", detail=detail)
    return SetupResult(names, cls, llm_host.sha8(host))


def revoke(conn: sqlite3.Connection, actor: str = "user") -> list[str]:
    """Deny every category except general now, and forget the host binding."""
    denied = ConsentStore(conn).revoke()
    cur = llm_host.current()
    audit(
        conn,
        actor,
        "consent.advice_revoke",
        outcome="ok",
        detail={
            "categories": ",".join(denied),
            "host_class": llm_host.current_class() or "none",
            "host_sha8": llm_host.sha8(cur) if cur else "",
        },
    )
    return denied


def status(conn: sqlite3.Connection | None) -> dict[str, Any]:
    """Read-only state for the badge, `GET /api/v1/advice/status`, `pa advice show` and `pa doctor`.
    Never contains the address, only its class."""
    if conn is None:  # fake mode / no database: defaults, nothing bound
        eff = {"health": False, "relationship": False, "startup": True, "finance": True, "general": True}
        st: dict[str, Any] = {
            "effective": eff,
            "stored": dict(eff),
            "bound": False,
            "host_class": llm_host.current_class() or "none",
            "stored_host_class": "none",
            "reason": "not_set_up" if llm_host.current() else "no_model",
            "needs_setup": False,
            "granted_utc": None,
        }
    else:
        st = ConsentStore(conn).advice_state()
    st["categories"] = [c for c in ADVICE_CATEGORIES if st["effective"].get(c)]
    st["purposes"] = (
        [] if conn is None else [p for p in PURPOSES if ConsentStore(conn).purpose_allowed(p)]
    )  # "log_structuring" and future purposes, effective (host-bound) only
    st["host_label"] = host_label(st["host_class"] if st["host_class"] != "none" else None)
    st["banner"] = banner_text(st)
    st["badge"] = badge_text(st)
    return st


def status_for_app(app_state: Any) -> dict[str, Any]:
    """`status()` for a running app (its runtime's database, or defaults in fake mode). Never raises: the badge shows on
    every page, so a database problem must not break them."""
    try:
        rt = getattr(app_state, "runtime", None)
        return status(getattr(rt, "conn", None))
    except Exception:  # noqa: BLE001
        return status(None)


def badge_text(st: dict[str, Any]) -> str:
    cats = ", ".join(st.get("categories") or []) or "none"
    where = st.get("host_label") or "no model"
    return f"Advice: {cats} @ {where}"


def banner_text(st: dict[str, Any]) -> str:
    if not st.get("needs_setup"):
        return ""
    return {"moved": MOVED_BANNER, "unbound": UNBOUND_BANNER, "no_model": NO_MODEL_BANNER}.get(
        st["reason"], ""
    )


# ---- CLI: `pa advice setup|show|revoke` (registered from security/cli.py)


def _cli_db() -> sqlite3.Connection:
    from personal_assistant import paths
    from personal_assistant.data.db import connect

    return connect(paths.db_path())


def _show(_a: Any) -> int:
    llm_host.load_from_config()
    st = status(_cli_db())
    print(st["badge"])
    for c in ADVICE_CATEGORIES:
        print(f"{c:13} {'allow' if st['effective'].get(c) else 'deny'}")
    print(f"finance       {'allow' if st['effective'].get('finance') else 'deny'}")
    for p in PURPOSES:
        print(f"purpose {p}: {'on' if p in st['purposes'] else 'off'}")
    print(f"host class: {st['host_class']}; state: {st['reason']}")
    if st["banner"]:
        print(st["banner"].replace("on screen", "with `pa advice setup`"))
    return 0


def _setup(a: Any) -> int:
    import sys

    llm_host.load_from_config()
    host = llm_host.current()
    if host is None:
        print(
            "error: no model is configured (or its URL is refused), so there is no host to bind to",
            file=sys.stderr,
        )
        return 1
    conn = _cli_db()
    cls = llm_host.current_class()
    print(f"Model host: {host} ({host_label(cls)})")
    warn = clear_text_warning(cls)
    if warn:
        print(f"Warning: {warn}")
    if a.categories is not None:
        chosen = {c.strip() for c in a.categories.split(",") if c.strip()}
        confirm = a.confirm or ""
        purposes = {p.strip() for p in (a.purposes or "").split(",") if p.strip()}
    elif sys.stdin.isatty():
        chosen = set()
        for c in ADVICE_CATEGORIES:
            if input(f"Let advice use stored {c} context on this host? [y/N] ").strip().lower() in {
                "y",
                "yes",
            }:
                chosen.add(c)
        purposes = set()
        for p in PURPOSES:
            if input(f"{PURPOSE_QUESTION[p]} ({p})? [y/N] ").strip().lower() in {"y", "yes"}:
                purposes.add(p)
        confirm = ""
        if chosen & set(BOUND) or purposes:
            confirm = input(f"Type the host name {llm_host.confirm_word(host)!r} to confirm: ")
    else:
        print(
            "error: not interactive; pass --categories and, for health or relationship, --confirm",
            file=sys.stderr,
        )
        return 1
    try:
        res = apply_setup(conn, chosen, confirm, purposes=purposes)
    except AdviceSetupError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(
        f"Advice mode set: {', '.join(res.categories) or 'nothing'} @ {host_label(res.host_class)} (host hash {res.host_sha8})"
    )
    return 0


def _revoke(_a: Any) -> int:
    llm_host.load_from_config()
    denied = revoke(_cli_db())
    print(f"revoked: {', '.join(denied)} are now denied; general is unchanged")
    return 0


def register(sub: Any) -> None:
    ad = sub.add_parser("advice", help="Advice mode: host-bound consent for health and relationship context")
    ads = ad.add_subparsers(dest="advice_cmd", required=True)
    ads.add_parser("show", help="what advice may use right now (never prints the address)").set_defaults(
        func=_show
    )
    st = ads.add_parser("setup", help="choose categories and bind them to the current model host")
    st.add_argument("--categories", default=None, help="comma list of: " + ", ".join(ADVICE_CATEGORIES))
    st.add_argument(
        "--purposes", default=None, help="comma list of: " + ", ".join(PURPOSES) + " (default: none)"
    )
    st.add_argument(
        "--confirm",
        default=None,
        help="the full model host name or address; needed for health/relationship",
    )
    st.set_defaults(func=_setup)
    ads.add_parser("revoke", help="deny every category except general, now").set_defaults(func=_revoke)
