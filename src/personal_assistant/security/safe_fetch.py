"""SSRF-safe page fetch for web search: read the visible text of ONE public web page.

Used for at most five top web results per question (`fetch_page` asks robots.txt first). The fetched text is untrusted data
(it goes to the model fenced, in a call with no tools). Rules, each covered by tests/websearch/test_safe_fetch.py:

- http/https only; no user:password@ in the URL; any port, but only on an address that passes the checks below.
- A host written as a number in any non-dotted-quad form (2130706433, 0x7f.1, 0177.0.0.1, 127.1) is refused outright.
- The host is resolved ONCE per hop; EVERY address must be public (`is_global`, not multicast, not a cloud metadata
  address; IPv4-mapped / NAT64 / 6to4 / Teredo IPv6 forms are judged by the IPv4 inside). The connection then goes to
  that validated address (the Host header and TLS SNI/certificate check keep the name), so a second DNS answer
  (rebinding) can never change where we connect.
- Redirects are followed by hand, at most 3, and each hop is validated and resolved again from scratch.
- 5 s for the whole fetch, 1 MB read at most, only a 200 with Content-Type text/html or application/xhtml+xml and no
  Content-Encoding (identity was asked for; a compressed body could expand far past the cap in one chunk).
- Only the URL is sent: no cookies (none kept, none sent), no Referer, a generic User-Agent, no proxy from the env.
- `fetch_page`  reads the site's /robots.txt through the same checks (text/plain, 2.5 s, cached an hour) and
  obeys it: no robots.txt (4xx) allows, an unreadable one (5xx, timeout) refuses the page.
"""

from __future__ import annotations

import asyncio
import ipaddress
import re
import socket
import time
from collections.abc import Awaitable, Callable
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

import httpx

from personal_assistant.tls import shared_ssl_context

FETCH_TIMEOUT_S = 5.0
MAX_BYTES = 1_000_000
MAX_REDIRECTS = 3
MAX_TEXT_CHARS = 3000
ROBOTS_AGENT = "JarvisAssistant"  # the robots.txt group looked for before `*`
UA = "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0"  # common, says nothing about us
HEADERS = {"User-Agent": UA, "Accept": "text/html", "Accept-Encoding": "identity"}
_HTML_TYPES = ("text/html", "application/xhtml+xml")
_METADATA = frozenset(
    ipaddress.ip_address(a)
    for a in ("169.254.169.254", "169.254.170.2", "100.100.100.200", "192.0.0.192", "fd00:ec2::254")
)
_NAT64 = ipaddress.ip_network("64:ff9b::/96")
_NUMERIC_HOST = re.compile(r"[0-9a-fx.]{1,64}", re.IGNORECASE)
_DOTTED_QUAD = re.compile(r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?:\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3}")

Resolver = Callable[[str, int], Awaitable[list[str]]]


class FetchRefused(Exception):
    """The URL, an address or the response broke a rule; the message says which (no page content in it)."""


def blocked_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """True for anything that is not a plain public unicast address."""
    if isinstance(ip, ipaddress.IPv6Address):
        inner = ip.ipv4_mapped or ip.sixtofour or (ip.teredo[1] if ip.teredo else None)
        if inner is None and ip in _NAT64:
            inner = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
        if inner is not None and blocked_ip(inner):
            return True
    return ip in _METADATA or ip.is_multicast or not ip.is_global


def _literal(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """The IP a literal host names, or None for a DNS name. Non-canonical numeric forms are refused."""
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        pass
    if _NUMERIC_HOST.fullmatch(host) and not _DOTTED_QUAD.fullmatch(host):
        try:
            socket.inet_aton(
                host
            )  # "2130706433", "0x7f000001", "0177.0.0.1", "127.1": all mean an IPv4 address
        except OSError:
            return None
        raise FetchRefused("numeric host form refused")
    return None


async def system_resolve(host: str, port: int) -> list[str]:
    infos = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return [str(i[4][0]) for i in infos]


async def _validated_target(url: str, resolve: Resolver) -> tuple[str, str, str]:
    """(url to connect to with the IP in it, Host header value, SNI name or "")."""
    if len(url) > 2000:
        raise FetchRefused("url too long")
    try:
        u = urlsplit(url)
        port = u.port
    except ValueError as exc:
        raise FetchRefused("bad url") from exc
    if u.scheme not in ("http", "https"):
        raise FetchRefused("scheme not allowed")
    if u.username is not None or u.password is not None or "@" in u.netloc:
        raise FetchRefused("credentials in url")
    host = (u.hostname or "").rstrip(".").lower()
    if not host:
        raise FetchRefused("no host")
    port = port or (443 if u.scheme == "https" else 80)
    lit = _literal(host)
    if lit is not None:
        addrs = [lit]
    else:
        if host == "localhost" or host.endswith((".localhost", ".local", ".internal", ".arpa")):
            raise FetchRefused("local name refused")
        try:
            raw = await resolve(host, port)
            addrs = [ipaddress.ip_address(a.split("%", 1)[0]) for a in raw]
        except (OSError, ValueError) as exc:
            raise FetchRefused("name did not resolve") from exc
    if not addrs:
        raise FetchRefused("name did not resolve")
    if any(blocked_ip(a) for a in addrs):
        raise FetchRefused("address not public")
    ip = addrs[0]
    ip_host = f"[{ip}]" if ip.version == 6 else str(ip)
    path = u.path or "/"
    target = f"{u.scheme}://{ip_host}:{port}{path}" + (f"?{u.query}" if u.query else "")
    host_header = host if port in (80, 443) else f"{host}:{port}"
    return target, host_header, (host if u.scheme == "https" and lit is None else "")


async def _one(
    client: httpx.AsyncClient, url: str, resolve: Resolver, types: tuple[str, ...] = _HTML_TYPES
) -> tuple[str | None, bytes, str]:
    """One hop: (redirect location or None, body, content type)."""
    target, host_header, sni = await _validated_target(url, resolve)
    req = httpx.Request("GET", target, headers={**HEADERS, "Host": host_header})
    if sni:
        req.extensions["sni_hostname"] = sni
    resp = await client.send(req, stream=True, follow_redirects=False)
    try:
        if resp.status_code in (301, 302, 303, 307, 308):
            loc = resp.headers.get("location")
            if not loc:
                raise FetchRefused("redirect without location")
            return urljoin(url, loc), b"", ""
        if resp.status_code != 200:
            raise FetchRefused(f"http {resp.status_code}")
        ctype = resp.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if ctype not in types:
            raise FetchRefused("not html")
        if resp.headers.get("content-encoding", "identity").strip().lower() not in ("", "identity"):
            raise FetchRefused(
                "compressed body"
            )  # we asked for identity; a gzip bomb would expand past the cap
        body = bytearray()
        async for chunk in resp.aiter_bytes():  # decoded incrementally; the cap counts decoded bytes
            body.extend(chunk)
            if len(body) >= MAX_BYTES:
                del body[MAX_BYTES:]
                break
        return None, bytes(body), resp.headers.get("content-type", "")
    finally:
        await resp.aclose()


async def fetch_html(
    url: str,
    *,
    resolve: Resolver | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    types: tuple[str, ...] = _HTML_TYPES,
    timeout: float = FETCH_TIMEOUT_S,
    allow: Callable[[str], Awaitable[None]] | None = None,
) -> tuple[str, bytes, str]:
    """(final url, body up to 1 MB, content type). Raises FetchRefused (also for timeouts and network errors).
    `allow` is asked about each redirect target before it is requested; it raises FetchRefused to stop."""
    resolve = resolve or system_resolve

    async def run() -> tuple[str, bytes, str]:
        async with httpx.AsyncClient(
            transport=transport,
            verify=shared_ssl_context(),
            trust_env=False,
            follow_redirects=False,
            timeout=min(timeout, FETCH_TIMEOUT_S),
            headers={},
        ) as client:
            cur = url
            for _ in range(MAX_REDIRECTS + 1):
                client.cookies.clear()  # nothing a page sets is ever sent back
                nxt, body, ctype = await _one(client, cur, resolve, types)
                if nxt is None:
                    return cur, body, ctype
                if allow is not None:
                    await allow(nxt)
                cur = nxt
            raise FetchRefused("too many redirects")

    try:
        return await asyncio.wait_for(run(), min(timeout, FETCH_TIMEOUT_S))
    except FetchRefused:
        raise
    except (TimeoutError, httpx.HTTPError, OSError) as exc:
        raise FetchRefused(type(exc).__name__) from exc


# ---------------------------------------------------------------------------------------------------- text extraction
_SKIP = frozenset(
    {"script", "style", "noscript", "template", "svg", "head", "nav", "footer", "header", "aside", "form", "iframe",
     "button", "select", "canvas", "object"}
)  # fmt: skip
_VOID = frozenset(
    {"br", "hr", "img", "input", "meta", "link", "area", "base", "col", "embed", "source", "wbr"}
)
_BLOCK = frozenset(
    {"p", "div", "li", "h1", "h2", "h3", "h4", "td", "tr", "section", "article", "main", "br", "dd"}
)


class _Text(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.skip = 0
        self.main_depth = 0
        self.all: list[str] = []
        self.main: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _VOID:
            return
        if tag in _SKIP:
            self.skip += 1
        elif tag in ("main", "article"):
            self.main_depth += 1
        if tag in _BLOCK:
            self._add("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP and self.skip:
            self.skip -= 1
        elif tag in ("main", "article") and self.main_depth:
            self.main_depth -= 1
        if tag in _BLOCK:
            self._add("\n")

    def handle_data(self, data: str) -> None:
        if not self.skip:
            self._add(data)

    def _add(self, s: str) -> None:
        self.all.append(s)
        if self.main_depth:
            self.main.append(s)


def _tidy(parts: list[str]) -> str:
    lines = (" ".join(x.split()) for x in "".join(parts).split("\n"))
    return "\n".join(ln for ln in lines if len(ln) >= 25 or (ln and ln[-1] in ".!?:"))


def main_text(html: bytes | str, *, limit: int = MAX_TEXT_CHARS) -> str:
    """The page's readable text: <main>/<article> when it holds enough, else the body; scripts, styles, nav, header,
    footer, forms and short menu-like lines removed."""
    s = html.decode("utf-8", "replace") if isinstance(html, bytes) else html
    p = _Text()
    try:
        p.feed(s)
        p.close()
    except Exception:  # noqa: BLE001 - html.parser on hostile input: keep what was read so far
        pass
    main = _tidy(p.main)
    text = main if len(main) >= 300 else _tidy(p.all)
    return text[:limit]


async def fetch_text(
    url: str, *, resolve: Resolver | None = None, transport: httpx.AsyncBaseTransport | None = None
) -> str:
    _final, body, ctype = await fetch_html(url, resolve=resolve, transport=transport)
    m = re.search(r"charset=([\w-]{1,30})", ctype, re.IGNORECASE)
    try:
        html = body.decode(m.group(1) if m else "utf-8", "replace")
    except LookupError:
        html = body.decode("utf-8", "replace")
    return main_text(html)


# ------------------------------------------------------------------------------------------------ robots.txt
def robots_allows(robots_txt: str, url: str, agent: str = ROBOTS_AGENT) -> bool:
    """RFC 9309, the part a one-page reader needs: the group for our agent (else `*`), longest matching Allow/Disallow
    path wins, Allow wins a tie, `*` and a trailing `$` in paths. No group or no matching rule: allowed."""
    try:
        u = urlsplit(url)
    except ValueError:
        return False
    path = (u.path or "/") + (f"?{u.query}" if u.query else "")
    groups: dict[str, list[tuple[bool, str]]] = {}
    agents: list[str] = []
    in_rules = False
    for raw in robots_txt[:500_000].splitlines():
        line = raw.split("#", 1)[0].strip()
        if ":" not in line:
            continue
        key, val = (x.strip() for x in line.split(":", 1))
        key = key.lower()
        if key == "user-agent":
            if in_rules:
                agents, in_rules = [], False
            agents.append(val.lower())
            groups.setdefault(val.lower(), [])
        elif key in ("allow", "disallow"):
            in_rules = True
            if val or key == "allow":
                for a in agents:
                    groups[a].append((key == "allow", val))
    rules = None
    for name in groups:
        if name != "*" and name and name in agent.lower():
            rules = groups[name]
            break
    if rules is None:
        rules = groups.get("*", [])
    best_len, allowed = -1, True
    for allow, pat in rules:
        if not pat:
            continue
        if _robots_match(pat, path) and (len(pat) > best_len or (len(pat) == best_len and allow)):
            best_len, allowed = len(pat), allow
    return allowed


def _robots_match(pat: str, path: str) -> bool:
    anchored = pat.endswith("$")
    parts = (pat[:-1] if anchored else pat).split("*")
    if len(parts) > 12:  # a silly pattern: treat as matching (the cautious reading for a Disallow)
        return True
    if not path.startswith(parts[0]):
        return False
    pos = len(parts[0])
    if len(parts) == 1:
        return not anchored or pos == len(path)
    for part in parts[1:-1]:
        j = path.find(part, pos)
        if j < 0:
            return False
        pos = j + len(part)
    last = parts[-1]
    if anchored:
        return len(path) - len(last) >= pos and path.endswith(last)
    return path.find(last, pos) >= 0


ROBOTS_TIMEOUT_S = 2.5
ROBOTS_TTL_S = 3600.0
_ROBOTS: dict[
    str, tuple[float, str | None]
] = {}  # origin -> (expires, robots.txt text; None: could not be read)


async def robots_text(
    url: str, *, resolve: Resolver | None = None, transport: httpx.AsyncBaseTransport | None = None
) -> str | None:
    """The site's robots.txt (cached an hour per origin). "" when the site has none (4xx: everything is allowed);
    None when it could not be read (5xx, timeout, not text): RFC 9309 says to treat that as disallowed."""
    u = urlsplit(url)
    origin = f"{u.scheme}://{u.netloc}".lower()
    hit = _ROBOTS.get(origin)
    if hit is not None and hit[0] > time.monotonic():
        return hit[1]
    text: str | None
    try:
        _final, body, _ctype = await fetch_html(
            f"{origin}/robots.txt",
            resolve=resolve,
            transport=transport,
            types=("text/plain",),
            timeout=ROBOTS_TIMEOUT_S,
        )
        text = body[:500_000].decode("utf-8", "replace")
    except FetchRefused as exc:
        m = re.fullmatch(r"http (\d{3})", str(exc))
        text = "" if m and 400 <= int(m.group(1)) < 500 else None
    if len(_ROBOTS) >= 500:
        _ROBOTS.clear()
    _ROBOTS[origin] = (time.monotonic() + ROBOTS_TTL_S, text)
    return text


async def fetch_page(
    url: str, *, resolve: Resolver | None = None, transport: httpx.AsyncBaseTransport | None = None
) -> str:
    """One page's HTML for reading: robots.txt is asked first and obeyed (again for each redirect), then the same SSRF-safe fetch as
    fetch_text. Raises FetchRefused, also when robots.txt disallows the path or cannot be read."""

    async def allow(target: str) -> None:
        robots = await robots_text(target, resolve=resolve, transport=transport)
        if robots is None:
            raise FetchRefused("robots.txt unavailable")
        if not robots_allows(robots, target):
            raise FetchRefused("robots.txt disallows")

    await allow(url)
    _final, body, ctype = await fetch_html(url, resolve=resolve, transport=transport, allow=allow)
    m = re.search(r"charset=([\w-]{1,30})", ctype, re.IGNORECASE)
    try:
        return body.decode(m.group(1) if m else "utf-8", "replace")
    except LookupError:
        return body.decode("utf-8", "replace")
