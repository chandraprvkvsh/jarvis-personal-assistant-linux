# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""The SSRF-safe page fetcher (security/safe_fetch.py). No real network: a fake resolver and MockTransport."""

from __future__ import annotations

import ipaddress

import httpx
import pytest

from personal_assistant.security import safe_fetch as sf
from personal_assistant.security.safe_fetch import FetchRefused

pytestmark = pytest.mark.anyio

PUBLIC = "93.184.216.34"
PAGE = b"<html><head><title>t</title><script>steal()</script><style>p{}</style></head><body><nav>Home | About</nav>" \
       b"<main><p>The 2026 final was won by Team Blue, who beat Team Red three goals to one in Mumbai.</p></main>" \
       b"<footer>Copyright footer text that is long enough to keep.</footer></body></html>"  # fmt: skip


def resolver(table: dict[str, list[list[str]] | list[str]]):
    """host -> addresses; a list of lists answers differently on each lookup (DNS rebinding)."""
    calls: dict[str, int] = {}

    async def resolve(host: str, port: int) -> list[str]:
        ans = table.get(host)
        if ans is None:
            raise OSError("nxdomain")
        n = calls.get(host, 0)
        calls[host] = n + 1
        if ans and isinstance(ans[0], list):
            return list(ans[min(n, len(ans) - 1)])
        return list(ans)  # type: ignore[arg-type]

    resolve.calls = calls  # type: ignore[attr-defined]
    return resolve


class Site:
    def __init__(self, routes: dict[str, httpx.Response] | None = None) -> None:
        self.routes = routes or {}
        self.seen: list[httpx.Request] = []

    def handler(self, req: httpx.Request) -> httpx.Response:
        self.seen.append(req)
        key = f"{req.headers.get('host')}{req.url.path}"
        r = self.routes.get(key)
        if r is None:
            return httpx.Response(200, headers={"content-type": "text/html; charset=utf-8"}, content=PAGE)
        return r

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)


async def fetch(url: str, table, site: Site | None = None) -> str:
    site = site or Site()
    return await sf.fetch_text(url, resolve=resolver(table), transport=site.transport)


# ------------------------------------------------------------------------------------------------ happy path
async def test_public_page_text_scripts_styles_nav_stripped():
    site = Site()
    text = await fetch("https://news.example.com/a?x=1", {"news.example.com": [PUBLIC]}, site)
    assert "Team Blue" in text and "steal" not in text and "p{}" not in text and "Home | About" not in text
    req = site.seen[0]
    assert (
        req.url.host == PUBLIC and req.url.path == "/a" and req.url.query == b"x=1"
    )  # pinned to the validated IP
    assert req.headers["host"] == "news.example.com"
    assert req.extensions.get("sni_hostname") == "news.example.com"


async def test_only_the_url_is_sent_no_cookies_referer_or_identity():
    site = Site({
        "a.example.com/": httpx.Response(302, headers={"location": "https://b.example.com/p", "set-cookie": "sid=1"}),
    })  # fmt: skip
    await fetch("https://a.example.com/", {"a.example.com": [PUBLIC], "b.example.com": [PUBLIC]}, site)
    assert len(site.seen) == 2
    for req in site.seen:
        names = {k.lower() for k in req.headers}
        assert "cookie" not in names and "referer" not in names and "authorization" not in names
        assert names <= {"host", "user-agent", "accept", "accept-encoding"}
        assert req.headers["user-agent"] == sf.UA


# ------------------------------------------------------------------------------------------------ address rules
@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/",
        "http://192.168.1.1/",
        "http://172.16.0.1/",
        "http://100.64.0.1/",
        "http://0.0.0.0/",
        "http://[::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://[::ffff:169.254.169.254]/",
        "http://[::ffff:7f00:1]/",
        "http://[64:ff9b::7f00:1]/",
        "http://[2002:7f00:1::]/",
        "http://[fe80::1]/",
        "http://[fd00:ec2::254]/",
        "http://[fc00::1]/",
        "http://224.0.0.1/",
    ],
)
async def test_literal_private_loopback_linklocal_metadata_refused(url):
    site = Site()
    with pytest.raises(FetchRefused):
        await fetch(url, {}, site)
    assert site.seen == []


@pytest.mark.parametrize(
    "host",
    ["2130706433", "0x7f000001", "0177.0.0.1", "0x7f.0.0.1", "127.1", "017700000001", "0251.0376.0251.0376",
     "2852039166", "3232235777"],
)  # fmt: skip
async def test_decimal_octal_hex_ip_forms_refused(host):
    site = Site()
    with pytest.raises(FetchRefused):
        await fetch(f"http://{host}/", {host: [PUBLIC]}, site)  # even if a resolver would say "public"
    assert site.seen == []


async def test_dns_name_to_private_address_refused():
    site = Site()
    for addr in ("127.0.0.1", "169.254.169.254", "10.1.2.3", "::1", "::ffff:127.0.0.1"):
        with pytest.raises(FetchRefused):
            await fetch("http://evil.example/", {"evil.example": [addr]}, site)
    assert site.seen == []


async def test_any_private_address_among_several_is_refused():
    site = Site()
    with pytest.raises(FetchRefused):
        await fetch("http://mixed.example/", {"mixed.example": [PUBLIC, "127.0.0.1"]}, site)
    assert site.seen == []


async def test_dns_rebinding_connects_only_to_the_validated_address():
    """First answer public, every later answer 127.0.0.1: one lookup per hop, and the connection goes to that answer."""
    site = Site()
    res = resolver({"rebind.example": [[PUBLIC], ["127.0.0.1"]]})
    text = await sf.fetch_text("http://rebind.example/x", resolve=res, transport=site.transport)
    assert "Team Blue" in text
    assert [r.url.host for r in site.seen] == [PUBLIC]
    assert res.calls == {"rebind.example": 1}


async def test_dns_rebinding_on_redirect_hop_is_caught():
    site = Site({"rebind.example/x": httpx.Response(302, headers={"location": "/y"})})
    res = resolver({"rebind.example": [[PUBLIC], ["127.0.0.1"]]})
    with pytest.raises(FetchRefused):
        await sf.fetch_text("http://rebind.example/x", resolve=res, transport=site.transport)
    assert [r.url.host for r in site.seen] == [PUBLIC]


@pytest.mark.parametrize(
    "location",
    [
        "http://169.254.169.254/latest/meta-data/iam/",
        "http://127.0.0.1:8765/api/v1/chat",
        "http://[::ffff:127.0.0.1]/",
        "http://2130706433/",
        "http://localhost/",
        "http://metadata.internal/",
        "file:///etc/passwd",
        "gopher://127.0.0.1:25/",
    ],
)
async def test_redirect_to_internal_targets_refused(location):
    site = Site({"ok.example/": httpx.Response(302, headers={"location": location})})
    with pytest.raises(FetchRefused):
        await fetch("http://ok.example/", {"ok.example": [PUBLIC], "metadata.internal": [PUBLIC]}, site)
    assert len(site.seen) == 1  # the internal target was never requested


async def test_redirect_to_name_resolving_to_metadata_refused():
    site = Site({"ok.example/": httpx.Response(301, headers={"location": "http://aws.example/"})})
    with pytest.raises(FetchRefused):
        await fetch("http://ok.example/", {"ok.example": [PUBLIC], "aws.example": ["169.254.169.254"]}, site)
    assert len(site.seen) == 1


async def test_redirect_limit():
    routes = {f"ok.example/{i}": httpx.Response(302, headers={"location": f"/{i + 1}"}) for i in range(10)}
    site = Site(routes)
    with pytest.raises(FetchRefused, match="too many redirects"):
        await fetch("http://ok.example/0", {"ok.example": [PUBLIC]}, site)
    assert len(site.seen) == sf.MAX_REDIRECTS + 1


# ------------------------------------------------------------------------------------------------ url and response rules
@pytest.mark.parametrize(
    "url",
    ["ftp://ok.example/", "file:///etc/passwd", "javascript:alert(1)", "http://user:pw@ok.example/",
     "http://ok.example@127.0.0.1/", "http:///nohost", "http://localhost/", "http://x.localhost/",
     "http://ok.example:99999/"],
)  # fmt: skip
async def test_bad_urls_refused(url):
    site = Site()
    with pytest.raises(FetchRefused):
        await fetch(url, {"ok.example": [PUBLIC], "localhost": [PUBLIC], "x.localhost": [PUBLIC]}, site)
    assert site.seen == []


@pytest.mark.parametrize("ctype", ["application/json", "application/pdf", "image/png", "text/plain", ""])
async def test_only_html_is_read(ctype):
    site = Site({"ok.example/": httpx.Response(200, headers={"content-type": ctype}, content=b"<p>x</p>")})
    with pytest.raises(FetchRefused, match="not html"):
        await fetch("http://ok.example/", {"ok.example": [PUBLIC]}, site)


@pytest.mark.parametrize("enc", ["gzip", "br", "deflate", "zstd"])
async def test_compressed_bodies_refused(enc):
    site = Site({"ok.example/": httpx.Response(200, headers={"content-type": "text/html", "content-encoding": enc},
                                               content=b"x")})  # fmt: skip
    with pytest.raises(FetchRefused, match="compressed"):
        await fetch("http://ok.example/", {"ok.example": [PUBLIC]}, site)


async def test_non_200_refused():
    site = Site(
        {"ok.example/": httpx.Response(404, headers={"content-type": "text/html"}, content=b"<p>nf</p>")}
    )
    with pytest.raises(FetchRefused):
        await fetch("http://ok.example/", {"ok.example": [PUBLIC]}, site)


async def test_body_capped_at_1mb():
    big = b"<html><body><main>" + b"<p>" + b"word " * 400_000 + b"</p></main></body></html>"
    site = Site({"ok.example/": httpx.Response(200, headers={"content-type": "text/html"}, content=big)})
    _u, body, _t = await sf.fetch_html(
        "http://ok.example/", resolve=resolver({"ok.example": [PUBLIC]}), transport=site.transport
    )
    assert len(body) == sf.MAX_BYTES


async def test_timeout_is_a_refusal(monkeypatch):
    import asyncio

    async def slow(req: httpx.Request) -> httpx.Response:
        await asyncio.sleep(1)
        return httpx.Response(200, headers={"content-type": "text/html"}, content=PAGE)

    monkeypatch.setattr(sf, "FETCH_TIMEOUT_S", 0.05)
    with pytest.raises(FetchRefused):
        await sf.fetch_text(
            "http://ok.example/",
            resolve=resolver({"ok.example": [PUBLIC]}),
            transport=httpx.MockTransport(slow),
        )


async def test_unresolvable_name_refused():
    with pytest.raises(FetchRefused):
        await fetch("http://nx.example/", {})


def test_blocked_ip_table():
    ok = ["93.184.216.34", "1.1.1.1", "2606:4700:4700::1111"]
    bad = ["127.0.0.1", "169.254.169.254", "100.100.100.200", "::ffff:10.0.0.1", "64:ff9b::a9fe:a9fe", "::",
           "2001:0:4136:e378:8000:63bf:80ff:fffe", "fd00:ec2::254", "255.255.255.255", "198.18.0.1"]  # fmt: skip
    assert not any(sf.blocked_ip(ipaddress.ip_address(a)) for a in ok)
    assert all(sf.blocked_ip(ipaddress.ip_address(a)) for a in bad)


def test_main_text_prefers_article_and_drops_menus():
    html = (
        "<body><header>Site header menu with many words in it</header><div>Login</div>"
        "<article><h1>Title of the story</h1><p>"
        + "Real sentence about the topic here. "
        * 12
        + "</p></article>"
        "<aside>Related links list that should not appear</aside></body>"
    )
    t = sf.main_text(html)
    assert "Real sentence" in t and "Login" not in t and "Related links" not in t and "header menu" not in t
