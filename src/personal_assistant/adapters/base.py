"""Shared adapter helpers: source config, token files, JSON bearer client."""

from __future__ import annotations

import asyncio
import ipaddress
import os
import re
import socket
import stat
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from personal_assistant import paths, ports
from personal_assistant.tls import shared_ssl_context

# app -> (data folder name, default port); the ports come from the one table in ports.py
_FOLDERS = {
    "momentum": "momentum",
    "vitalis": "vitalis",
    "business_hub": "business-hub",
    "focus_shield": "focus-shield",
    "wellbeing": "project-wellbeing",
    "daybook": "daybook",
}
DEFAULTS: dict[str, tuple[str, int]] = {n: (f, ports.DEFAULT_PORTS[n]) for n, f in _FOLDERS.items()}
# the apps holding owner data (daybook joined at the merge with)
_FOLDERS_WITH_DATA = frozenset({"momentum", "vitalis", "business_hub", "focus_shield", "daybook"})
# business_hub 4 and focus_shield 3 once builder C migrations (api_writes) land; checks accept >= expected
EXPECTED_VERSIONS = {"momentum": 2, "vitalis": 3, "business_hub": 3, "focus_shield": 2, "daybook": 1}


class SourceUnavailable(Exception):
    """A source cannot be reached or read; the message is user-facing and holds no secrets."""


# Ends the message of a write that was sent but got no usable answer: it may or may not have happened. The breaker reads
# it (an identical write is refused for a while) and plain_reason says so.
UNCLEAR = "it may still have gone through"
BAD_ANSWER = "the app sent an unexpected answer"


def unclear_5xx(status: int) -> str:
    """The end of a write's error message: an app that failed with a 5xx may have saved first."""
    return f"; {UNCLEAR}" if status >= 500 else ""


def as_object(data: Any, *, write: bool = False) -> dict[str, Any]:
    """`data` if it is a JSON object, else SourceUnavailable (a write then has an unknown outcome)."""
    if not isinstance(data, dict):
        raise SourceUnavailable(f"{BAD_ANSWER}; {UNCLEAR}" if write else BAD_ANSWER)
    return data


def as_rows(data: Any, key: str) -> list[dict[str, Any]]:
    """The list of objects under `key` of a JSON object, else SourceUnavailable."""
    rows = as_object(data).get(key)
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise SourceUnavailable(BAD_ANSWER)
    return rows


# --------------------------------------------------------------------------------------------------------------------
# Sibling network policy. Default: loopback only. In separate containers the user names the sibling hostnames
# explicitly (PA_ALLOWED_SIBLING_HOSTS=planner,work,vitalis-gw). Exact match only: no wildcards, no suffix match, an IP
# literal only if it is listed. Link-local / metadata addresses are refused always, even if listed or resolved to.
# Address policy for an allowlisted name (what it may RESOLVE to): loopback and private addresses only (10/8, 172.16/12,
# 192.168/16, fc00::/7 except fd00::/8). Public ("global") answers are refused unless PA_SIBLING_ALLOW_GLOBAL=1, and then
# only over https (a bearer token must not cross the internet in clear). The shared range 100.64.0.0/10 (CGNAT, Tailscale)
# is refused unless PA_SIBLING_ALLOW_CGNAT=1. Never allowed, whatever the opt-ins: metadata hosts (169.254.0.0/16,
# 100.100.100.200, 168.63.129.16, 192.0.0.0/24, fd00::/8), link-local, multicast, reserved/documentation/benchmark ranges,
# and every other address that is neither global nor private. NAT64 (64:ff9b::/96), 6to4 (2002::/16), Teredo (2001::/32),
# IPv4-compatible and IPv4-mapped/translated forms are unwrapped and the embedded IPv4 address is judged by the same rules.
# --------------------------------------------------------------------------------------------------------------------
SIBLING_HOSTS_ENV = "PA_ALLOWED_SIBLING_HOSTS"
READ_ONLY_HOSTS_ENV = (
    "PA_SIBLING_READ_ONLY_HOSTS"  # allowlisted hosts that only ever receive GET/HEAD/OPTIONS
)
HOST_AS_LOOPBACK_ENV = (
    "PA_SIBLING_HOST_AS_LOOPBACK"  # "1": send Host/Origin as 127.0.0.1:<port> (siblings allow-list only that)
)
ALLOW_GLOBAL_ENV = (
    "PA_SIBLING_ALLOW_GLOBAL"  # "1": allowlisted names may resolve to public addresses (https only)
)
ALLOW_CGNAT_ENV = (
    "PA_SIBLING_ALLOW_CGNAT"  # "1": allowlisted names may resolve to 100.64.0.0/10 (not 100.100.100.200)
)
SIBLING_URL_ENV = "PA_SIBLING_URL_{NAME}"  # e.g. PA_SIBLING_URL_MOMENTUM=http://planner:8765
SIBLING_NAMES = frozenset(
    {"momentum", "vitalis", "business_hub", "focus_shield"}
)  # wellbeing and searxng stay loopback
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost"})
_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
_HOST_RE = re.compile(
    r"^(?=.{1,253}$)[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*$"
)
_NETS = ipaddress.ip_network
_REFUSED_NETS = tuple(
    _NETS(n)
    for n in (
        "169.254.0.0/16",  # link-local, cloud metadata
        "fe80::/10",
        "fd00::/8",  # holds cloud IPv6 metadata (fd00:ec2::254, fd20:ce::254)
        "fec0::/10",  # deprecated site-local
        "0.0.0.0/8",
        "224.0.0.0/4",
        "ff00::/8",
        "240.0.0.0/4",  # reserved, incl. 255.255.255.255
        "100.100.100.200/32",  # Alibaba Cloud metadata, inside the shared range
        "168.63.129.16/32",  # Azure wire server
        "192.0.0.0/24",  # IETF protocol assignments (192.0.0.192 is an older Oracle metadata address)
        "192.88.99.0/24",  # 6to4 relay anycast
        "64:ff9b:1::/48",  # local-use NAT64: the embedded address position varies, so no safe unwrap
    )
)
_LOOPBACK_NETS = (_NETS("127.0.0.0/8"), _NETS("::1/128"))
_PRIVATE_NETS = tuple(_NETS(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7"))
_SHARED_NET = _NETS("100.64.0.0/10")
_NAT64 = _NETS("64:ff9b::/96")
_V4_COMPAT = _NETS("::/96")
_V4_TRANSLATED = _NETS("::ffff:0:0:0/96")
_RANK = {"loopback": 0, "private": 1, "global": 2, "shared": 3, "refused": 4}
_getaddrinfo = socket.getaddrinfo  # module-level so tests can substitute a resolver


class SiblingURLError(SourceUnavailable):
    """A sibling URL or request broke the network policy. The message is user-facing and names no secret."""


def _parse_hosts(raw: str) -> frozenset[str]:
    """Comma-separated exact hostnames. Anything that is not a plain hostname (wildcards, URLs, ports) is dropped."""
    out = set()
    for part in raw.split(","):
        h = part.strip().lower()
        if h and _HOST_RE.match(h):
            out.add(h)
    return frozenset(out)


def allowed_sibling_hosts() -> frozenset[str]:
    return _parse_hosts(os.environ.get(SIBLING_HOSTS_ENV, ""))


def read_only_hosts() -> frozenset[str]:
    return _parse_hosts(os.environ.get(READ_ONLY_HOSTS_ENV, ""))


def sibling_ports() -> frozenset[int]:
    # + the legacy standalone focus-shield port: Focus Shield may be found there
    # + the shared SearXNG on 8888: web search falls back to it when Jarvis's own (28888) is down
    return frozenset(ports.port(n) for n in ports.DEFAULT_PORTS) | {
        ports.DEFAULT_PORTS["focus_shield"],
        ports.LEGACY_SEARXNG_PORT,
    }


def _embedded(ip: ipaddress.IPv6Address) -> list[ipaddress.IPv4Address]:
    """IPv4 addresses hidden inside a transition-mechanism IPv6 address (empty for an ordinary IPv6 address)."""
    if ip.ipv4_mapped is not None:
        return [ip.ipv4_mapped]
    if ip in _NAT64 or ip in _V4_TRANSLATED or (ip in _V4_COMPAT and int(ip) > 1):
        return [ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)]
    if ip.sixtofour is not None:
        return [ip.sixtofour]
    if ip.teredo is not None:
        return list(ip.teredo)
    return []


def _classify(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> str:
    """'loopback' | 'private' | 'global' | 'shared' | 'refused' for one address (see the policy comment above)."""
    if isinstance(ip, ipaddress.IPv6Address):
        hidden = _embedded(ip)
        if hidden:
            classes = [_classify(h) for h in hidden]
            worst = max(classes, key=_RANK.__getitem__)
            # a translation prefix never fronts a loopback host; judge the rest by the embedded address
            return "refused" if worst in {"refused", "loopback"} else worst
    if ip.is_unspecified or ip.is_multicast or any(ip in n for n in _REFUSED_NETS):
        return "refused"
    if any(ip in n for n in _LOOPBACK_NETS):
        return "loopback"
    if any(ip in n for n in _PRIVATE_NETS):
        return "private"
    if ip in _SHARED_NET:
        return "shared"
    return "global" if ip.is_global else "refused"


def address_class(addr: str) -> str:
    try:
        ip = ipaddress.ip_address(addr.split("%", 1)[0])
    except ValueError:
        return "refused"
    return _classify(ip)


def address_refused(addr: str) -> bool:
    """True for addresses that are never acceptable: link-local, metadata, unspecified, multicast, reserved, documentation,
    and anything that is neither global nor private, including such addresses hidden in NAT64/6to4/Teredo forms."""
    return address_class(addr) == "refused"


def address_permitted(addr: str) -> bool:
    """May an allowlisted sibling name resolve to `addr`? Loopback and private: yes. Shared (CGNAT) and public: only with
    their explicit opt-in (PA_SIBLING_ALLOW_CGNAT=1 / PA_SIBLING_ALLOW_GLOBAL=1). Everything else: no."""
    cls = address_class(addr)
    if cls in {"loopback", "private"}:
        return True
    if cls == "shared":
        return os.environ.get(ALLOW_CGNAT_ENV) == "1"
    if cls == "global":
        return os.environ.get(ALLOW_GLOBAL_ENV) == "1"
    return False


def _is_ip_literal(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


def _default_port(scheme: str) -> int:
    return 443 if scheme == "https" else 80


def check_sibling_url(url: str, *, strict_loopback: bool = False) -> str:
    """Return `url` if it may be used for a sibling app, else raise SiblingURLError. Purely syntactic (no DNS).

    A loopback URL must also use a port from the sibling/loopback port table when `strict_loopback` is set. That is
    always the case on the real connect path (`_prepare`) and for URLs that come from the environment or config.toml;
    the client constructors leave it off only because tests hand them mock transports with arbitrary ports."""
    if not isinstance(url, str) or not url or any(c.isspace() or ord(c) < 32 or c == "\\" for c in url):
        raise SiblingURLError("sibling URL is not valid")
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        raise SiblingURLError("sibling URL is not valid") from None
    if parts.scheme not in {"http", "https"}:
        raise SiblingURLError("sibling URL must be http or https")
    if "@" in parts.netloc or parts.username is not None or parts.password is not None:
        raise SiblingURLError("sibling URL must not carry credentials")
    host = parts.hostname or ""
    if not host:
        raise SiblingURLError("sibling URL has no host")
    if host in LOOPBACK_HOSTS:
        if strict_loopback and (port or _default_port(parts.scheme)) not in sibling_ports():
            raise SiblingURLError("loopback port is not a configured sibling port")
        return url
    if parts.query or parts.fragment:
        raise SiblingURLError("sibling URL must not carry a query or fragment")
    if _is_ip_literal(host) and not address_permitted(host):
        raise SiblingURLError("sibling host address is refused")
    if host not in allowed_sibling_hosts():
        raise SiblingURLError(
            "sibling host is not on the allowlist; sibling apps are only reachable on loopback"
        )
    if (port or _default_port(parts.scheme)) not in sibling_ports():
        raise SiblingURLError("sibling port is not a configured sibling port")
    return url


def _resolve_checked(host: str, port: int) -> str:
    """Resolve now and refuse every answer outside the address policy (private by default). The caller connects to the
    returned address (pinned)."""
    if _is_ip_literal(host):
        if not address_permitted(host):
            raise SiblingURLError("sibling host address is refused")
        return host
    try:
        infos = _getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError:
        raise SiblingURLError("the app is not reachable") from None
    addrs = [str(i[4][0]) for i in infos]
    if not addrs:
        raise SiblingURLError("the app is not reachable")
    if not all(address_permitted(a) for a in addrs):
        raise SiblingURLError("sibling host resolves to an address outside the allowed networks")
    return addrs[0]


def _explicit_port(name: str) -> bool:
    """The user (or the console that started this process) named this sibling's port or URL itself."""
    if os.environ.get(f"PA_PORT_{name.upper()}", "").strip():
        return True
    if os.environ.get(SIBLING_URL_ENV.format(NAME=name.upper()), "").strip():
        return True
    import tomllib

    try:
        data = tomllib.loads((paths.config_dir() / "config.toml").read_text())
    except (OSError, ValueError):
        return False
    ports_tbl, sources = data.get("ports"), data.get("sources")
    if isinstance(ports_tbl, dict) and name in ports_tbl:
        return True
    return isinstance(sources, dict) and isinstance(sources.get(name), dict) and "url" in sources[name]


def live_port_refused(host: str, port: int) -> str | None:
    """The sibling name when a SANDBOXED process (its data for that sibling lives outside the
    real home: a temp HOME / XDG_DATA_HOME / PA_SIBLING_DATA_ROOT) is about to call that sibling's DEFAULT loopback port,
    which is the user's live app with the user's real data. Not refused: a port or URL the run named itself
    (PA_PORT_<APP>, PA_SIBLING_URL_<APP>, config [ports] / [sources.<app>].url), a normal install, or
    PA_SANDBOX_ALLOW_LIVE_SIBLINGS=1. Only the real network transports ask; injected transports (tests) never do."""
    if host not in LOOPBACK_HOSTS or os.environ.get(paths.ALLOW_LIVE_SIBLINGS_ENV, "").strip() == "1":
        return None
    for name, (folder, default) in DEFAULTS.items():
        if name not in _FOLDERS_WITH_DATA or port != default:
            continue
        if not _explicit_port(name) and paths.sibling_sandboxed(folder):
            return name
    if (
        port == ports.WORK_APP_PORT
        and not _explicit_port("focus_shield")
        and paths.sibling_sandboxed("focus-shield")
    ):
        return "focus_shield"  # the combined Work app serves Focus Shield on business-hub's port
    return None


def _refuse_live_port(request: httpx.Request) -> None:
    host = (request.url.host or "").lower()
    name = live_port_refused(host, request.url.port or _default_port(request.url.scheme))
    if name is not None:
        raise httpx.ConnectError(
            f"sandboxed process: the live {name} app on its default port is not this sandbox's; refused",
            request=request,
        )


def _prepare(request: httpx.Request) -> httpx.Request:
    """Connect-time pinning: re-check the URL, resolve once, connect to that address, keep Host/SNI as the name."""
    host = (request.url.host or "").lower()
    if host in LOOPBACK_HOSTS:
        check_sibling_url(
            str(request.url), strict_loopback=True
        )  # not resolved, but its port is still checked
        return request
    check_sibling_url(str(request.url), strict_loopback=True)
    port = request.url.port or _default_port(request.url.scheme)
    ip = _resolve_checked(host, port)
    if address_class(ip) == "global" and request.url.scheme != "https":
        raise SiblingURLError("a public sibling address is only reachable over https")
    request.headers["Host"] = authority_for(host, request.url.port, port)
    request.extensions = {**request.extensions, "sni_hostname": host}
    request.url = request.url.copy_with(host=ip)
    return request


def authority_for(host: str, explicit_port: int | None, port: int) -> str:
    if os.environ.get(HOST_AS_LOOPBACK_ENV) == "1":
        return f"127.0.0.1:{port}"  # the siblings' Host allow-list is 127.0.0.1:<port>/localhost:<port> only
    return f"{host}:{explicit_port}" if explicit_port else host


def origin_for(base_url: str) -> str:
    """Value for the Origin header of a form write (scheme://authority), honouring the loopback-authority switch."""
    parts = urlsplit(base_url)
    host = (parts.hostname or "").lower()
    if host in LOOPBACK_HOSTS:
        return f"{parts.scheme}://{parts.netloc}"
    port = parts.port or _default_port(parts.scheme)
    return f"{parts.scheme}://{authority_for(host, parts.port, port)}"


class PinnedTransport(httpx.BaseTransport):
    def __init__(self, inner: httpx.BaseTransport | None = None) -> None:
        # one shared TLS context: a context per transport is ~0.6 MB of native memory (see personal_assistant/tls.py)
        self._real = inner is None
        self._inner = inner or httpx.HTTPTransport(verify=shared_ssl_context(trust_env=True))

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if self._real:
            _refuse_live_port(request)
        return self._inner.handle_request(_prepare(request))

    def close(self) -> None:
        self._inner.close()


class PinnedAsyncTransport(httpx.AsyncBaseTransport):
    def __init__(self, inner: httpx.AsyncBaseTransport | None = None) -> None:
        self._real = inner is None
        self._inner = inner or httpx.AsyncHTTPTransport(verify=shared_ssl_context(trust_env=True))

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if self._real:
            _refuse_live_port(request)
        request = await asyncio.to_thread(_prepare, request)  # DNS is blocking
        return await self._inner.handle_async_request(request)

    async def aclose(self) -> None:
        await self._inner.aclose()


def _origin_key(url: httpx.URL) -> tuple[str, str, int]:
    return (url.scheme, (url.host or "").lower(), url.port or _default_port(url.scheme))


def make_guard(base_url: str) -> Callable[[httpx.Request], None]:
    """Per-request check for a client bound to `base_url`: same origin only, allowlist still valid, read-only hosts."""
    want = _origin_key(httpx.URL(base_url))

    def guard(request: httpx.Request) -> None:
        if _origin_key(request.url) != want:
            raise SiblingURLError("request left the configured sibling origin")
        host = want[1]
        if host in LOOPBACK_HOSTS:
            return
        check_sibling_url(str(request.url))
        if host in read_only_hosts() and request.method.upper() not in _SAFE_METHODS:
            raise SiblingURLError("this sibling is read-only for the assistant")

    return guard


def sibling_client(
    base_url: str,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    timeout: httpx.Timeout | float = 20.0,
) -> httpx.AsyncClient:
    check_sibling_url(base_url)
    guard = make_guard(base_url)

    async def hook(request: httpx.Request) -> None:
        guard(request)

    return httpx.AsyncClient(
        base_url=base_url,
        transport=transport if transport is not None else PinnedAsyncTransport(),
        trust_env=False,
        follow_redirects=False,
        timeout=timeout,
        event_hooks={"request": [hook]},
    )


def sibling_sync_client(
    base_url: str, *, transport: httpx.BaseTransport | None = None, timeout: float = 5.0
) -> httpx.Client:
    check_sibling_url(base_url)
    return httpx.Client(
        base_url=base_url,
        transport=transport if transport is not None else PinnedTransport(),
        trust_env=False,
        follow_redirects=False,
        timeout=timeout,
        event_hooks={"request": [make_guard(base_url)]},
    )


def sibling_url_from_env(name: str) -> str | None:
    """`PA_SIBLING_URL_<NAME>` if set and it passes the policy; otherwise None (the loopback default stays)."""
    if name not in SIBLING_NAMES:
        return None
    raw = os.environ.get(SIBLING_URL_ENV.format(NAME=name.upper()), "").strip()
    if not raw:
        return None
    try:
        return check_sibling_url(raw, strict_loopback=True).rstrip("/")
    except SiblingURLError:
        return None


_ENUM_WORDS = {"on_track": "on track", "target_met": "target met", "met": "target met", "ahead": "ahead"}


def plain_enum(value: object) -> str:
    """Spoken wording for an enum-like value: on_track -> "on track", target_met -> "target met"."""
    s = str(value if value is not None else "").strip().lower()
    return _ENUM_WORDS.get(s, s.replace("_", " "))


_REASONS: list[tuple[str, str]] = [
    (
        rf"did not answer in time.*{UNCLEAR}",
        "{A} did not answer in time. It may still have worked; check before retrying.",
    ),
    (UNCLEAR, "{A} did not confirm that. It may still have worked; check before retrying."),
    (r"database file not found", "{A}'s data file was not found. Is it installed?"),
    (
        r"no database path configured|not configured|no token file configured",
        "{A} is not set up here. Run pa doctor.",
    ),
    (r"symlink|not a regular file|outside the home", "{A}'s data file is not usable here. Run pa doctor."),
    (
        r"token file (missing|must be)",
        "{A}'s access token file is missing or cannot be used. Run pa doctor.",
    ),
    (r"token file|token rejected", "{A} did not accept the assistant's access token. Run pa doctor."),
    (r"did not answer in time|timed out", "{A} did not answer in time."),
    (r"not reachable|not running|connection", "{A} is not reachable right now."),
    (r"(returned|answered|unexpected status) 5\d\d", "{A} had an error."),
    (r"(returned|answered|unexpected status) 4\d\d", "{A} refused that request."),
    (
        r"(answered|unexpected status) [23]\d\d|no CSRF cookie|answered with a redirect|unexpected answer",
        "{A} gave an unexpected answer.",
    ),
    (r"read-only for the assistant", "{A} is read-only for the assistant here."),
    (
        r"^(the )?(sibling|loopback port|a public sibling|request left|request path)",
        "{A}'s address is not allowed here. Run pa doctor.",
    ),
    (
        r"cannot open read-only|query failed|table .* (is missing|has no)|columns|schema",
        "{A}'s data could not be read.",
    ),
]


def plain_reason(message: str, app: str) -> str:
    """Short, speakable sentence for a source failure message; never wraps a message that already names the app."""
    app = app.replace("_", "-")  # business_hub is spoken "Business-hub", as everywhere else
    name = app[:1].upper() + app[1:]
    msg = (message or "").strip().rstrip(".")
    for pat, text in _REASONS:
        if re.search(pat, msg, re.I):
            return text.format(A=name)
    if not msg:
        return f"{name} is not available right now."
    if msg.lower().startswith(app.lower()):
        return msg[:1].upper() + msg[1:] + "."
    return f"{name}: {msg}."


@dataclass
class SourceCfg:
    name: str
    url: str
    db: Path | None = None
    token_file: Path | None = None
    write_token_file: Path | None = None

    @classmethod
    def default(cls, name: str) -> SourceCfg:
        folder = DEFAULTS[name][0]
        d = paths.sibling_data_dir(folder)
        return cls(
            name=name,
            url=ports.base_url(name),
            db=None if name == "wellbeing" else d / ("daybook.db" if name == "daybook" else "app.db"),
            token_file=d / "api_token" if name == "business_hub" else None,
            write_token_file=(
                focus_token_file()
                if name == "focus_shield"
                else d / "assistant_token"
                if name in ("business_hub", "daybook")
                else None
            ),
        )


def focus_token_candidates() -> list[Path]:
    """Where focus-shield's assistant token may be, the running app's first. The combined `work` app
    (focus-shield and business-hub in one process, one port) writes a single token under business-hub/; a standalone
    focus-shield writes its own under focus-shield/."""
    fg = paths.sibling_data_dir("focus-shield") / "assistant_token"
    hub = paths.sibling_data_dir("business-hub") / "assistant_token"
    return [hub, fg] if ports.port("focus_shield") == ports.port("business_hub") else [fg, hub]


def focus_token_file() -> Path:
    """The first candidate that is a regular file (not a symlink), else the preferred path (reported as missing)."""
    cands = focus_token_candidates()
    for p in cands:
        try:
            if p.is_file() and not p.is_symlink():
                return p
        except OSError:
            continue
    return cands[0]


def read_token(path: Path | None) -> str:
    """Token files must be regular files (no symlink) with mode 0600."""
    if path is None:
        raise SourceUnavailable("no token file configured")
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        raise SourceUnavailable("token file missing or unreadable") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_mode & 0o077:
            raise SourceUnavailable("token file must be a regular file with mode 0600")
        return os.read(fd, 4096).decode().strip()
    finally:
        os.close(fd)


class JsonApi:
    """Bearer-token JSON client for a sibling's /api endpoints. No Origin header is sent (non-browser client)."""

    def __init__(
        self,
        base_url: str,
        token_file: Path | None,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = 20.0,
    ) -> None:
        self.base_url, self.token_file, self.transport, self.timeout = (
            base_url,
            token_file,
            transport,
            timeout,
        )

    async def request(
        self,
        method: str,
        path: str,
        *,
        json: Any = None,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        auth: bool = True,
        raw: bool = False,
    ) -> Any:
        check_sibling_url(self.base_url)  # before the token is read: a bad URL never sees a credential
        bare = path.split("?", 1)[0]
        if not path.startswith("/") or path.startswith("//") or "\\" in bare or "://" in bare:
            raise SiblingURLError("request path must be a plain absolute path")
        h = dict(headers or {})
        if auth:
            h["Authorization"] = f"Bearer {read_token(self.token_file)}"
        write = "Idempotency-Key" in h  # every write carries one; a POST without it only computes something
        try:
            async with sibling_client(
                self.base_url,
                transport=self.transport,
                timeout=httpx.Timeout(self.timeout, connect=5.0),
            ) as c:
                r = await c.request(
                    method,
                    path,
                    json=json,
                    params={k: v for k, v in (params or {}).items() if v is not None},
                    headers=h,
                )
        except httpx.TimeoutException as exc:
            sent = write and not isinstance(exc, httpx.ConnectTimeout | httpx.PoolTimeout)
            raise SourceUnavailable(
                "the app did not answer in time" + (f"; {UNCLEAR}" if sent else "")
            ) from None
        except httpx.HTTPError as exc:
            if write and isinstance(exc, httpx.ReadError | httpx.RemoteProtocolError):
                raise SourceUnavailable(
                    f"the app closed the connection without an answer; {UNCLEAR}"
                ) from None
            raise SourceUnavailable("the app is not reachable") from None
        if 300 <= r.status_code < 400:
            raise SourceUnavailable("the app answered with a redirect; redirects are never followed")
        if r.status_code == 401:
            raise SourceUnavailable("token rejected (401)")
        if r.status_code >= 400:
            try:
                body = r.json()
            except ValueError:
                body = None
            detail = body.get("error", "") if isinstance(body, dict) else ""
            raise SourceUnavailable(
                f"app returned {r.status_code} {detail}"[:120] + (unclear_5xx(r.status_code) if write else "")
            )
        if raw:
            return r.text[:200_000]
        try:
            return r.json()
        except ValueError:
            raise SourceUnavailable(f"{BAD_ANSWER}; {UNCLEAR}" if write else BAD_ANSWER) from None


def source_cfgs() -> dict[str, SourceCfg]:
    """Defaults, overridden by `[sources.<app>]` (url, db, token_file) in config.toml and `PA_SIBLING_URL_<APP>`.
    URLs must be loopback or an exact host in PA_ALLOWED_SIBLING_HOSTS (see check_sibling_url)."""
    import tomllib

    out = {n: SourceCfg.default(n) for n in DEFAULTS}
    try:
        data = tomllib.loads((paths.config_dir() / "config.toml").read_text())
    except (OSError, ValueError):
        data = {}
    for name, over in (data.get("sources") or {}).items():
        if name not in out or not isinstance(over, dict):
            continue
        cfg = out[name]
        if isinstance(over.get("url"), str):
            try:
                host = urlsplit(over["url"]).hostname
                if host in LOOPBACK_HOSTS or name in SIBLING_NAMES:
                    cfg.url = check_sibling_url(over["url"], strict_loopback=True).rstrip("/")
            except (SiblingURLError, ValueError):
                pass  # not loopback and not on the allowlist: keep the default
        if isinstance(over.get("db"), str):
            cfg.db = Path(over["db"]).expanduser()
        if isinstance(over.get("token_file"), str):
            cfg.token_file = Path(over["token_file"]).expanduser()
    for name, cfg in out.items():  # environment wins (container deployments); invalid values are ignored
        env_url = sibling_url_from_env(name)
        if env_url:
            cfg.url = env_url
    return out
