"""One URL policy for the model endpoint, shared by the assistant's own client (config.py), `pa doctor`, and the
model-harness adapter, so the three can never disagree.

Plain `http` is allowed ONLY to:
  - `localhost`, or a loopback address literal (127.0.0.0/8, ::1), or
  - a private LAN address literal: 10/8, 172.16/12, 192.168/16, or an IPv6 unique-local address (fc00::/7).
Every other host, including every NAME (`.local` names too, and look-alikes such as `localhost.evil.com`), must use
`https`. Link-local (169.254/16, fe80::/10, so cloud metadata), unspecified, multicast and reserved addresses are
refused for both schemes.

Purely syntactic (no DNS), so a name cannot be re-pointed after the check. Numeric hosts must be CANONICAL: legacy
forms that a browser or C library would read as an address (`2852039166`, `0x7f000001`, `127.1`, `0177.0.0.1`, `0`)
are refused outright, because they are how a filter gets bypassed. URLs with userinfo, a query or a fragment are refused.

Local-LAN only by default: `https` is accepted only to loopback, `localhost`, a private LAN address literal
or a name under a local-only suffix (`.local`, `.lan`, `.home.arpa`, `.internal`). https to any other host (a public
address or a public name) is refused unless the user sets `llm_allow_public_https = true` in config.toml (or
PA_LLM_ALLOW_PUBLIC_HTTPS=1). The switch never relaxes plain http.

What plain http means: the prompt, the replies and the API key cross the network in clear text. That is acceptable
on a LAN you control; use https when the LAN is shared or untrusted.
"""

from __future__ import annotations

import ipaddress
import os
import re
from urllib.parse import urlsplit

from personal_assistant.adapters.base import address_class

MAX_URL = 2048
_NUMERIC_LABEL = re.compile(r"^(0x[0-9a-f]*|[0-9]+)$")
_UNIQUE_LOCAL = ipaddress.ip_network("fc00::/7")
# adapters.base refuses all of fd00::/8 (it holds cloud metadata); a home or office LAN ULA is normally inside fd00::/8,
# so here only the known metadata prefixes are refused and the rest of fc00::/7 counts as private.
_ULA_METADATA = (ipaddress.ip_network("fd00:ec2::/32"), ipaddress.ip_network("fd20:ce::/32"))


class LLMURLRefused(ValueError):
    """The URL breaks the policy. The message is user-facing and never includes the URL."""


LOCAL_NAME_SUFFIXES = (".local", ".lan", ".home.arpa", ".internal")
PUBLIC_HTTPS_REFUSED = (
    "the model host must be on this machine or your local network (loopback, a private LAN address, or a .local/.lan/"
    ".home.arpa/.internal name); https to a public host is off. To allow it, set llm_allow_public_https = true in "
    "~/.config/personal-assistant/config.toml (or PA_LLM_ALLOW_PUBLIC_HTTPS=1)"
)


def allow_public_https() -> bool:
    """The user's opt-in for https to a public model host: PA_LLM_ALLOW_PUBLIC_HTTPS=1, or a real boolean
    `llm_allow_public_https = true` in config.toml. Default False (local-LAN only); an unreadable file means False."""
    env = os.environ.get("PA_LLM_ALLOW_PUBLIC_HTTPS")
    if env is not None:
        return env.strip() == "1"
    try:
        import tomllib

        from personal_assistant import paths

        raw = tomllib.loads((paths.config_dir() / "config.toml").read_text()).get("llm_allow_public_https")
    except (OSError, ValueError, UnicodeDecodeError):
        return False
    return raw is True


def _public_https(allow: bool | None) -> str:
    if allow if allow is not None else allow_public_https():
        return "https"
    raise LLMURLRefused(PUBLIC_HTTPS_REFUSED)


def check_llm_endpoint(url: str, *, allow_public_https: bool | None = None) -> str:
    """Return 'loopback', 'lan' (plain http to a private address) or 'https', else raise LLMURLRefused.
    `allow_public_https` None reads the user's setting (`allow_public_https`)."""
    if (
        not isinstance(url, str)
        or not url
        or len(url) > MAX_URL
        or any(c.isspace() or ord(c) < 32 or ord(c) == 127 or c == "\\" for c in url)
    ):
        raise LLMURLRefused("the model endpoint URL is not valid")
    try:
        parts = urlsplit(url)
        parts.port  # noqa: B018 - raises ValueError for a bad port
    except ValueError:
        raise LLMURLRefused("the model endpoint URL is not valid") from None
    if parts.scheme not in {"http", "https"}:
        raise LLMURLRefused("the model endpoint must be an http(s) URL with a host")
    if "@" in parts.netloc or parts.username is not None or parts.password is not None:
        raise LLMURLRefused("the model endpoint URL must not carry credentials")
    if parts.query or parts.fragment:
        raise LLMURLRefused("the model endpoint URL must not carry a query or a fragment")
    host = (parts.hostname or "").lower()
    if not host:
        raise LLMURLRefused("the model endpoint must be an http(s) URL with a host")
    if "%" in host or host.endswith(".") or host.startswith("."):
        raise LLMURLRefused("the model endpoint host is not valid")

    ip: ipaddress.IPv4Address | ipaddress.IPv6Address | None = None
    if ":" in host:
        try:
            ip = ipaddress.IPv6Address(host)
        except ValueError:
            raise LLMURLRefused("the model endpoint host is not valid") from None
    elif _NUMERIC_LABEL.match(host.rsplit(".", 1)[-1]):
        # a browser or libc would read this as an IPv4 address: only the canonical dotted quad is accepted
        try:
            ip = ipaddress.IPv4Address(host)
        except ValueError:
            raise LLMURLRefused(
                "the model endpoint address is written in a non-canonical numeric form; "
                "write it as four decimal numbers, for example 192.168.1.20"
            ) from None
        if str(ip) != host:
            raise LLMURLRefused("the model endpoint address is written in a non-canonical numeric form")

    if ip is not None:
        if isinstance(ip, ipaddress.IPv6Address) and ip in _UNIQUE_LOCAL:
            cls = "refused" if any(ip in n for n in _ULA_METADATA) else "private"
        else:
            cls = address_class(str(ip))
        if cls == "refused":
            raise LLMURLRefused(
                "the model endpoint address is refused (link-local, metadata, reserved or hidden)"
            )
        if parts.scheme == "https":
            if cls in ("loopback", "private"):
                return "https"
            return _public_https(allow_public_https)
        if cls == "loopback":
            return "loopback"
        if cls == "private" and (isinstance(ip, ipaddress.IPv4Address) or ip in _UNIQUE_LOCAL):
            return "lan"
    elif host == "localhost":
        if parts.scheme == "http":
            return "loopback"
        return "https"
    elif parts.scheme == "https":
        if host.endswith(LOCAL_NAME_SUFFIXES):
            return "https"
        return _public_https(allow_public_https)
    raise LLMURLRefused(
        "plain http is only allowed to localhost, a loopback address or a private LAN address "
        "(10.x, 172.16-31.x, 192.168.x); use https for a local host name"
    )
