"""Sibling network policy: loopback by default; an explicit exact-host allowlist for containers; attacker cases."""

from __future__ import annotations

import socket

import httpx
import pytest

from personal_assistant.adapters import base
from personal_assistant.adapters.base import (
    JsonApi,
    PinnedAsyncTransport,
    PinnedTransport,
    SiblingURLError,
    SourceCfg,
    SourceUnavailable,
    address_refused,
    check_sibling_url,
    source_cfgs,
)
from personal_assistant.adapters.health import probe
from personal_assistant.adapters.web_form import WebFormClient, WriteError

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    for k in (
        "PA_ALLOWED_SIBLING_HOSTS",
        "PA_SIBLING_READ_ONLY_HOSTS",
        "PA_SIBLING_HOST_AS_LOOPBACK",
        "PA_SIBLING_URL_MOMENTUM",
        "PA_SIBLING_URL_VITALIS",
        "PA_SIBLING_URL_BUSINESS_HUB",
        "PA_SIBLING_URL_WELLBEING",
        "PA_PORT_MOMENTUM",
        "PA_SIBLING_ALLOW_GLOBAL",
        "PA_SIBLING_ALLOW_CGNAT",
    ):
        monkeypatch.delenv(k, raising=False)


@pytest.fixture
def allow(monkeypatch):
    monkeypatch.setenv("PA_ALLOWED_SIBLING_HOSTS", "planner,work,vitalis-gw")


def fake_dns(monkeypatch, mapping):
    def gai(host, port, *a, **k):
        if host not in mapping:
            raise socket.gaierror("no such host")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port)) for ip in mapping[host]]

    monkeypatch.setattr(base, "_getaddrinfo", gai)


# ---- default: loopback only (unchanged behaviour) ------------------------------------------------------------------


def test_default_is_loopback_only():
    assert check_sibling_url("http://127.0.0.1:8765")
    assert check_sibling_url("http://localhost:9999")
    for u in ("http://planner:8765", "http://work:8767", "http://example.org", "http://10.0.0.5:8765"):
        with pytest.raises(SiblingURLError):
            check_sibling_url(u)


def test_siblingurlerror_is_a_sourceunavailable():
    assert issubclass(SiblingURLError, SourceUnavailable)


# ---- allowlist: exact match only -----------------------------------------------------------------------------------


def test_allowlisted_hosts_are_accepted(allow):
    for u in ("http://planner:8765", "http://work:8767/api", "http://vitalis-gw:8766", "http://PLANNER:8765"):
        assert check_sibling_url(u) == u


@pytest.mark.parametrize(
    "url",
    [
        "http://planner.evil.com:8765",  # suffix: allowlisted name as a prefix label of another domain
        "http://evilplanner:8765",  # prefix
        "http://xplanner:8765",
        "http://planner.:8765",  # trailing dot is a different name
        "http://sub.planner:8765",  # subdomain of an allowlisted name
        "http://planner%2eevil.com:8765",
        "http://pla\u0000nner:8765",
        "http://other:8765",
        "http://2130706433:8765",  # decimal IP
        "http://0x7f000001:8765",
        "http://[::1]:8765",
        "http://10.0.0.5:8765",  # IP literal not listed
    ],
)
def test_lookalike_hosts_are_refused(allow, url):
    with pytest.raises(SiblingURLError):
        check_sibling_url(url)


@pytest.mark.parametrize(
    "entry", ["*", "*.example.com", ".example.com", "example.*", "http://planner", "planner:8765"]
)
def test_wildcards_and_non_hostnames_in_the_setting_are_dropped(monkeypatch, entry):
    monkeypatch.setenv("PA_ALLOWED_SIBLING_HOSTS", entry)
    assert base.allowed_sibling_hosts() == frozenset()
    for u in ("http://a.example.com:8765", "http://anything:8765", "http://planner:8765"):
        with pytest.raises(SiblingURLError):
            check_sibling_url(u)


def test_setting_is_trimmed_lowercased_and_ignores_junk(monkeypatch):
    monkeypatch.setenv("PA_ALLOWED_SIBLING_HOSTS", " Planner , ,work,*,a b")
    assert base.allowed_sibling_hosts() == frozenset({"planner", "work"})


def test_ip_literal_only_if_listed(monkeypatch):
    monkeypatch.setenv("PA_ALLOWED_SIBLING_HOSTS", "planner")
    with pytest.raises(SiblingURLError):
        check_sibling_url("http://172.20.0.5:8765")
    monkeypatch.setenv("PA_ALLOWED_SIBLING_HOSTS", "planner,172.20.0.5")
    assert check_sibling_url("http://172.20.0.5:8765")


@pytest.mark.parametrize(
    "url",
    [
        "http://169.254.169.254:8765",
        "http://[fd00:ec2::254]:8765",
        "http://[fe80::1]:8765",
        "http://0.0.0.0:8765",
    ],
)
def test_metadata_literals_are_refused_even_when_listed(monkeypatch, url):
    monkeypatch.setenv("PA_ALLOWED_SIBLING_HOSTS", "169.254.169.254,0.0.0.0,planner")
    with pytest.raises(SiblingURLError):
        check_sibling_url(url)


def test_address_refused_table():
    for a in (
        "169.254.169.254",
        "169.254.0.1",
        "fd00:ec2::254",
        "fd12::1",
        "fe80::1",
        "::ffff:169.254.169.254",
        "0.0.0.0",
        "nonsense",
    ):
        assert address_refused(a), a
    for a in ("172.20.0.5", "10.1.2.3", "127.0.0.1", "93.184.216.34"):
        assert not address_refused(a), a


# ---- userinfo, scheme, ports ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "http://user:pw@planner:8765",
        "http://user@planner:8765",
        "http://planner:8765@evil.example",
        "http://planner@evil.example:8765",
        "http://user:pw@127.0.0.1:8765",
        "http://evil.com\\@planner:8765",
        "http://evil.com#@planner:8765",
        "http://planner:8765#frag",
        "http://planner:8765/?x=1",
        "ftp://planner:8765",
        "file:///etc/passwd",
        "//planner:8765",
        "http://",
        "",
    ],
)
def test_userinfo_and_other_tricks_are_refused(allow, url):
    with pytest.raises(SiblingURLError):
        check_sibling_url(url)


def test_ports_are_restricted_to_configured_sibling_ports(allow, monkeypatch):
    for ok in (8765, 8766, 8767, 8768):
        assert check_sibling_url(f"http://planner:{ok}")
    for bad in (22, 80, 443, 5432, 6379, 8780, 9000, 65535):
        with pytest.raises(SiblingURLError):
            check_sibling_url(f"http://planner:{bad}")
    with pytest.raises(SiblingURLError):
        check_sibling_url("http://planner")  # default port 80
    monkeypatch.setenv("PA_PORT_MOMENTUM", "9001")  # a re-configured sibling port becomes valid
    assert check_sibling_url("http://planner:9001")


# ---- DNS: resolve, check, and pin ----------------------------------------------------------------------------------


@pytest.mark.parametrize("ip", ["169.254.169.254", "fd00:ec2::254", "fe80::1", "0.0.0.0"])
def test_name_resolving_to_metadata_is_refused_and_never_connected(allow, monkeypatch, ip):
    fake_dns(monkeypatch, {"planner": [ip]})
    seen: list[httpx.Request] = []
    inner = httpx.MockTransport(lambda r: seen.append(r) or httpx.Response(200))
    with httpx.Client(transport=PinnedTransport(inner)) as c, pytest.raises(SiblingURLError):
        c.get("http://planner:8765/")
    assert seen == []


def test_any_bad_address_in_the_answer_refuses_the_name(allow, monkeypatch):
    fake_dns(monkeypatch, {"planner": ["172.20.0.5", "169.254.169.254"]})
    inner = httpx.MockTransport(lambda r: httpx.Response(200))
    with httpx.Client(transport=PinnedTransport(inner)) as c, pytest.raises(SiblingURLError):
        c.get("http://planner:8765/")


def test_good_resolution_is_pinned_to_the_checked_address(allow, monkeypatch):
    calls = {"n": 0}

    def gai(host, port, *a, **k):
        calls["n"] += 1
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("172.20.0.5", port))]

    monkeypatch.setattr(base, "_getaddrinfo", gai)
    seen: list[httpx.Request] = []
    inner = httpx.MockTransport(lambda r: seen.append(r) or httpx.Response(200, json={"ok": True}))
    with httpx.Client(transport=PinnedTransport(inner)) as c:
        assert c.get("http://planner:8765/api/health").status_code == 200
    (req,) = seen
    assert req.url.host == "172.20.0.5"  # connects to the address that was checked, not to a second lookup
    assert req.headers["host"] == "planner:8765"  # name preserved for the app
    assert req.extensions["sni_hostname"] == "planner"
    assert calls["n"] == 1


def test_host_header_can_be_the_loopback_authority(allow, monkeypatch):
    monkeypatch.setenv("PA_SIBLING_HOST_AS_LOOPBACK", "1")
    fake_dns(monkeypatch, {"planner": ["172.20.0.5"]})
    seen: list[httpx.Request] = []
    inner = httpx.MockTransport(lambda r: seen.append(r) or httpx.Response(200))
    with httpx.Client(transport=PinnedTransport(inner)) as c:
        c.get("http://planner:8765/")
    assert seen[0].headers["host"] == "127.0.0.1:8765"
    assert base.origin_for("http://planner:8765") == "http://127.0.0.1:8765"
    assert base.origin_for("http://127.0.0.1:8765") == "http://127.0.0.1:8765"


async def test_async_transport_refuses_metadata_resolution(allow, monkeypatch):
    fake_dns(monkeypatch, {"planner": ["169.254.169.254"]})
    seen: list[httpx.Request] = []

    async def h(r):
        seen.append(r)
        return httpx.Response(200)

    async with httpx.AsyncClient(transport=PinnedAsyncTransport(httpx.MockTransport(h))) as c:
        with pytest.raises(SiblingURLError):
            await c.get("http://planner:8765/")
    assert seen == []


def test_loopback_is_not_resolved_or_rewritten(monkeypatch):
    fake_dns(monkeypatch, {})
    seen: list[httpx.Request] = []
    inner = httpx.MockTransport(lambda r: seen.append(r) or httpx.Response(200))
    with httpx.Client(transport=PinnedTransport(inner)) as c:
        c.get("http://127.0.0.1:8765/x")
    assert seen[0].url.host == "127.0.0.1"


# ---- redirects are never followed ----------------------------------------------------------------------------------


async def test_json_api_never_follows_a_redirect_off_the_allowlist(allow, tmp_path):
    tok = tmp_path / "t"
    tok.write_text("SECRET-TOKEN")
    tok.chmod(0o600)
    seen: list[httpx.Request] = []

    def h(r):
        seen.append(r)
        return httpx.Response(302, headers={"location": "http://evil.example:8765/steal"})

    api = JsonApi("http://work:8767", tok, httpx.MockTransport(h))
    with pytest.raises(SourceUnavailable, match="redirect"):
        await api.request("GET", "/api/summary")
    assert [r.url.host for r in seen] == ["work"]  # exactly one request; evil.example never contacted


async def test_json_api_never_follows_a_redirect_to_another_allowlisted_host_either(allow, tmp_path):
    tok = tmp_path / "t"
    tok.write_text("SECRET-TOKEN")
    tok.chmod(0o600)
    seen: list[httpx.Request] = []

    def h(r):
        seen.append(r)
        return httpx.Response(307, headers={"location": "http://planner:8765/x"})

    with pytest.raises(SourceUnavailable):
        await JsonApi("http://work:8767", tok, httpx.MockTransport(h)).request("GET", "/api/summary")
    assert len(seen) == 1


async def test_web_form_does_not_follow_redirects(allow):
    seen: list[httpx.Request] = []

    def h(r):
        seen.append(r)
        return httpx.Response(302, headers={"location": "http://evil.example/"})

    resp = await WebFormClient("http://planner:8765", "c", transport=httpx.MockTransport(h)).get("/x")
    assert resp.status_code == 302
    assert [r.url.host for r in seen] == ["planner"]


# ---- credentials only go to the host they were configured for --------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "http://evil.example/x",
        "//evil.example/x",
        "https://evil.example",
        "/a/../../x://y",
        "\\\\evil.example",
        "x",
        "@evil.example/x",
    ],
)
async def test_absolute_or_odd_paths_cannot_redirect_the_token(allow, tmp_path, path):
    tok = tmp_path / "t"
    tok.write_text("SECRET-TOKEN")
    tok.chmod(0o600)
    seen: list[httpx.Request] = []
    transport = httpx.MockTransport(lambda r: seen.append(r) or httpx.Response(200, json={}))
    with pytest.raises(SourceUnavailable):
        await JsonApi("http://work:8767", tok, transport).request("GET", path)
    for r in seen:  # whatever got through must still be for the configured host only
        assert r.url.host == "work"


async def test_token_is_only_sent_to_its_own_host(allow, tmp_path):
    tok = tmp_path / "t"
    tok.write_text("SECRET-TOKEN")
    tok.chmod(0o600)
    seen: list[httpx.Request] = []
    transport = httpx.MockTransport(lambda r: seen.append(r) or httpx.Response(200, json={"ok": 1}))
    api = JsonApi("http://work:8767", tok, transport)
    await api.request("GET", "/api/summary")
    assert seen[0].headers["authorization"] == "Bearer SECRET-TOKEN"
    assert seen[0].url.host == "work"
    # a client bound to `work` refuses a request for any other host, token or not
    async with base.sibling_client("http://work:8767", transport=transport) as c:
        for other in ("http://planner:8765/", "http://evil.example:8767/", "http://work:8765/"):
            with pytest.raises(SiblingURLError):
                await c.get(other, headers={"authorization": "Bearer SECRET-TOKEN"})
    assert len(seen) == 1


async def test_token_is_never_read_for_a_refused_url(tmp_path):
    missing = tmp_path / "does-not-exist"
    api = JsonApi(
        "http://evil.example:8767", missing, httpx.MockTransport(lambda r: httpx.Response(200, json={}))
    )
    with pytest.raises(
        SiblingURLError
    ):  # refused before read_token ("token file missing" would be a different error)
        await api.request("GET", "/x")


async def test_allowlist_removed_at_runtime_stops_requests(allow, monkeypatch, tmp_path):
    api = JsonApi(
        "http://work:8767", None, httpx.MockTransport(lambda r: httpx.Response(200, json={"ok": 1}))
    )
    assert await api.request("GET", "/x", auth=False) == {"ok": 1}
    monkeypatch.delenv("PA_ALLOWED_SIBLING_HOSTS")
    with pytest.raises(SiblingURLError):
        await api.request("GET", "/x", auth=False)


# ---- read-only sibling (vitalis gateway) ---------------------------------------------------------------------------


async def test_read_only_host_refuses_writes(allow, monkeypatch):
    monkeypatch.setenv("PA_SIBLING_READ_ONLY_HOSTS", "vitalis-gw")
    seen: list[httpx.Request] = []
    t = httpx.MockTransport(lambda r: seen.append(r) or httpx.Response(200, json={}))
    api = JsonApi("http://vitalis-gw:8766", None, t)
    await api.request("GET", "/api/health", auth=False)
    for m in ("POST", "PUT", "DELETE", "PATCH"):
        with pytest.raises(SiblingURLError):
            await api.request(m, "/api/anything", auth=False, json={})
    assert [r.method for r in seen] == ["GET"]
    # form writes (WebFormClient does GET / then POST) are stopped at the POST
    seen.clear()
    t2 = httpx.MockTransport(lambda r: seen.append(r) or httpx.Response(200, headers={"set-cookie": "c=1"}))
    with pytest.raises(WriteError):
        await WebFormClient("http://vitalis-gw:8766", "c", transport=t2).post_form("/x", {})
    assert [r.method for r in seen] == ["GET"]
    # a writable allowlisted host is unaffected
    await JsonApi("http://work:8767", None, t).request("POST", "/x", auth=False, json={})


# ---- web form client ------------------------------------------------------------------------------------------------


def test_web_form_client_policy(allow):
    assert WebFormClient("http://planner:8765", "c")
    for u in (
        "http://example.org",
        "http://planner.evil.com:8765",
        "http://u:p@planner:8765",
        "http://planner:22",
    ):
        with pytest.raises(WriteError):
            WebFormClient(u, "c")


async def test_web_form_origin_header_follows_the_switch(allow, monkeypatch):
    seen: list[httpx.Request] = []

    def h(r):
        seen.append(r)
        return httpx.Response(303, headers={"set-cookie": "c=tok", "location": "/"})

    for flag, want in ((None, "http://planner:8765"), ("1", "http://127.0.0.1:8765")):
        if flag:
            monkeypatch.setenv("PA_SIBLING_HOST_AS_LOOPBACK", flag)
        seen.clear()
        await WebFormClient("http://planner:8765", "c", transport=httpx.MockTransport(h)).post_form(
            "/x", {"a": "b"}
        )
        assert seen[-1].headers["origin"] == want


# ---- config / env wiring --------------------------------------------------------------------------------------------


def test_source_cfgs_env_url_needs_the_allowlist(monkeypatch):
    monkeypatch.setenv("PA_SIBLING_URL_MOMENTUM", "http://planner:8765")
    assert source_cfgs()["momentum"].url == "http://127.0.0.1:8765"  # no allowlist: default kept
    monkeypatch.setenv("PA_ALLOWED_SIBLING_HOSTS", "planner")
    assert source_cfgs()["momentum"].url == "http://planner:8765"


def test_source_cfgs_env_url_with_bad_forms_is_ignored(allow, monkeypatch):
    for bad in (
        "http://evil.example:8765",
        "http://planner:8765@evil.example",
        "http://planner:22",
        "http://u:p@planner:8765",
    ):
        monkeypatch.setenv("PA_SIBLING_URL_MOMENTUM", bad)
        assert source_cfgs()["momentum"].url == "http://127.0.0.1:8765"


def test_wellbeing_never_leaves_loopback(allow, monkeypatch):
    monkeypatch.setenv("PA_SIBLING_URL_WELLBEING", "http://planner:8765")
    assert source_cfgs()["wellbeing"].url == "http://127.0.0.1:28310"
    from personal_assistant import paths

    cfgdir = paths.config_dir()
    cfgdir.mkdir(parents=True, exist_ok=True)
    (cfgdir / "config.toml").write_text('[sources.wellbeing]\nurl = "http://planner:3000"\n')
    assert source_cfgs()["wellbeing"].url == "http://127.0.0.1:28310"


def test_config_toml_url_follows_the_same_policy(allow):
    from personal_assistant import paths

    cfgdir = paths.config_dir()
    cfgdir.mkdir(parents=True, exist_ok=True)
    (cfgdir / "config.toml").write_text(
        '[sources.vitalis]\nurl = "http://vitalis-gw:8766"\n[sources.momentum]\nurl = "http://evil.example:8765"\n'
    )
    cfgs = source_cfgs()
    assert cfgs["vitalis"].url == "http://vitalis-gw:8766"
    assert cfgs["momentum"].url == "http://127.0.0.1:8765"


# ---- health probe -----------------------------------------------------------------------------------------------------


def test_probe_reads_planner_status_through_the_allowlist(allow):
    t = httpx.MockTransport(lambda r: httpx.Response(200, json={"status": "ok"}))
    cfg = SourceCfg(name="momentum", url="http://planner:8765")
    assert probe(cfg, t).state == "ok"


def test_probe_refuses_a_non_allowlisted_host(allow):
    seen: list[httpx.Request] = []
    t = httpx.MockTransport(lambda r: seen.append(r) or httpx.Response(200, json={"status": "ok"}))
    assert probe(SourceCfg(name="momentum", url="http://evil.example:8765"), t).state == "down"
    assert probe(SourceCfg(name="momentum", url="http://planner:8765@evil.example"), t).state == "down"
    assert seen == []


def test_probe_does_not_follow_a_redirect(allow):
    seen: list[httpx.Request] = []

    def h(r):
        seen.append(r)
        return httpx.Response(302, headers={"location": "http://evil.example/"})

    probe(SourceCfg(name="momentum", url="http://planner:8765"), httpx.MockTransport(h))
    assert all(r.url.host == "planner" for r in seen)


# ---- review remediation: address policy (private-only by default), transition forms, loopback ports ----------------


def _through_transport(monkeypatch, ip, url="http://planner:8765/"):
    fake_dns(monkeypatch, {"planner": [ip]})
    seen: list[httpx.Request] = []
    inner = httpx.MockTransport(lambda r: seen.append(r) or httpx.Response(200))
    with httpx.Client(transport=PinnedTransport(inner)) as c:
        try:
            c.get(url)
        finally:
            pass
    return seen


@pytest.mark.parametrize(
    "ip", ["8.8.8.8", "1.1.1.1", "93.184.216.34", "2606:4700:4700::1111", "::ffff:8.8.8.8"]
)
def test_allowlisted_name_resolving_to_a_global_address_is_refused_by_default(allow, monkeypatch, ip):
    fake_dns(monkeypatch, {"planner": [ip]})
    seen: list[httpx.Request] = []
    inner = httpx.MockTransport(lambda r: seen.append(r) or httpx.Response(200))
    with httpx.Client(transport=PinnedTransport(inner)) as c, pytest.raises(SiblingURLError):
        c.get("http://planner:8765/")
    assert seen == []  # no request, so no bearer token, ever left


async def test_token_never_goes_to_a_global_answer_over_plain_http(allow, monkeypatch, tmp_path):
    fake_dns(monkeypatch, {"planner": ["8.8.8.8"]})
    tok = tmp_path / "tok"
    tok.write_text("s3cret-token")
    seen: list[httpx.Request] = []

    async def h(r):
        seen.append(r)
        return httpx.Response(200, json={})

    api = JsonApi("http://planner:8765", tok, transport=PinnedAsyncTransport(httpx.MockTransport(h)))
    with pytest.raises(SourceUnavailable):
        await api.request("GET", "/api/x")
    assert seen == []


def test_global_opt_in_is_explicit_https_only_and_never_reaches_metadata(allow, monkeypatch):
    monkeypatch.setenv("PA_SIBLING_ALLOW_GLOBAL", "1")
    assert len(_through_transport(monkeypatch, "8.8.8.8", "https://planner:8765/")) == 1
    with pytest.raises(SiblingURLError):  # plain HTTP to a public address would expose the bearer token
        _through_transport(monkeypatch, "8.8.8.8", "http://planner:8765/")
    for bad in (
        "169.254.169.254",
        "100.100.100.200",
        "64:ff9b::a9fe:a9fe",
        "2002:a9fe:a9fe::",
        "168.63.129.16",
    ):
        with pytest.raises(SiblingURLError):
            _through_transport(monkeypatch, bad, "https://planner:8765/")


@pytest.mark.parametrize("ip", ["8.8.8.8", "100.64.0.1", "0", "yes", "true"])
def test_only_the_exact_value_1_opts_in(allow, monkeypatch, ip):
    monkeypatch.setenv("PA_SIBLING_ALLOW_GLOBAL", "0")
    with pytest.raises(SiblingURLError):
        _through_transport(monkeypatch, ip if ip[0].isdigit() and ip != "0" else "8.8.8.8")


@pytest.mark.parametrize(
    "ip",
    [
        "64:ff9b::a9fe:a9fe",  # NAT64 -> 169.254.169.254
        "64:ff9b::a9fe:a9fe".upper(),
        "64:ff9b::7f00:1",  # NAT64 -> loopback
        "64:ff9b:1::a9fe:a9fe",  # local-use NAT64 prefix
        "2002:a9fe:a9fe::",  # 6to4 -> 169.254.169.254
        "2002:a9fe:a9fe::1",
        "2001:0:4136:e378:8000:63bf:3fff:fdd2",  # Teredo
        "::a9fe:a9fe",  # IPv4-compatible
        "::ffff:0:a9fe:a9fe",  # IPv4-translated (SIIT)
        "::ffff:169.254.169.254",
        "100.100.100.200",  # Alibaba metadata, inside the shared range
        "100.64.0.1",
        "100.127.255.254",
        "192.0.0.192",
        "168.63.129.16",
        "192.0.2.1",
        "198.18.0.1",
        "198.51.100.7",
        "203.0.113.9",
        "240.0.0.1",
        "255.255.255.255",
        "192.88.99.1",
        "2001:db8::1",
        "fec0::1",
        "::",
    ],
)
def test_odd_and_embedded_addresses_are_refused_by_default(allow, monkeypatch, ip):
    assert address_refused(ip) or not base.address_permitted(ip), ip
    fake_dns(monkeypatch, {"planner": [ip]})
    seen: list[httpx.Request] = []
    inner = httpx.MockTransport(lambda r: seen.append(r) or httpx.Response(200))
    with httpx.Client(transport=PinnedTransport(inner)) as c, pytest.raises(SiblingURLError):
        c.get("http://planner:8765/")
    assert seen == []


def test_every_address_that_is_neither_global_nor_private_is_refused_even_with_both_opt_ins(monkeypatch):
    import ipaddress

    monkeypatch.setenv("PA_SIBLING_ALLOW_GLOBAL", "1")
    monkeypatch.setenv("PA_SIBLING_ALLOW_CGNAT", "1")
    probes = [
        "0.0.0.1",
        "192.0.0.8",
        "192.0.2.1",
        "192.88.99.1",
        "198.18.5.5",
        "198.51.100.1",
        "203.0.113.1",
        "240.0.0.9",
        "255.255.255.255",
        "224.0.0.1",
        "239.1.1.1",
        "2001:db8::5",
        "2001:2::1",
        "fe80::5",
        "ff02::1",
        "fec0::9",
        "100::1",
        "64:ff9b:1::1",
    ]
    for a in probes:
        ip = ipaddress.ip_address(a)
        assert not base.address_permitted(a), (a, ip.is_global, ip.is_private)


def test_shared_range_needs_its_own_opt_in_and_metadata_host_stays_refused(allow, monkeypatch):
    monkeypatch.setenv("PA_SIBLING_ALLOW_CGNAT", "1")
    assert len(_through_transport(monkeypatch, "100.64.3.4")) == 1
    with pytest.raises(SiblingURLError):
        _through_transport(monkeypatch, "100.100.100.200")
    with pytest.raises(SiblingURLError):  # the CGNAT opt-in does not open public addresses
        _through_transport(monkeypatch, "8.8.8.8")


@pytest.mark.parametrize(
    "ip",
    [
        "172.16.0.5",
        "172.20.0.5",
        "172.31.255.254",
        "10.0.0.5",
        "10.255.255.254",
        "192.168.1.5",
        "192.168.255.1",
        "fc12::5",
        "fcff::1",
        "127.0.0.1",
        "::1",
    ],
)
def test_normal_container_network_addresses_still_pass(allow, monkeypatch, ip):
    (req,) = _through_transport(monkeypatch, ip)
    assert req.url.host == ip


def test_fd00_stays_refused_as_before(allow):
    """Pinned by test_address_refused_table: fd00::/8 holds cloud IPv6 metadata (fd00:ec2::254), so it is refused whole."""
    assert address_refused("fd12::1") and not base.address_permitted("fd12::1")


@pytest.mark.parametrize(
    "host",
    ["8.8.8.8", "[2606:4700:4700::1111]", "100.100.100.200", "[64:ff9b::a9fe:a9fe]", "[2002:a9fe:a9fe::]"],
)
def test_listed_ip_literals_obey_the_same_address_policy(monkeypatch, host):
    bare = host.strip("[]")
    monkeypatch.setenv("PA_ALLOWED_SIBLING_HOSTS", f"{bare},planner")
    with pytest.raises(SiblingURLError):
        check_sibling_url(f"http://{host}:8765")


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:22",
        "http://localhost:9999",
        "http://127.0.0.1:9000/x",
        "http://127.0.0.1",
        "http://localhost:6379",
        "http://localhost:443",
        "https://127.0.0.1",
    ],
)
def test_loopback_urls_obey_the_port_allowlist_too(url):
    with pytest.raises(SiblingURLError):
        check_sibling_url(url, strict_loopback=True)
    seen: list[httpx.Request] = []
    inner = httpx.MockTransport(lambda r: seen.append(r) or httpx.Response(200))
    with httpx.Client(transport=PinnedTransport(inner)) as c, pytest.raises(SiblingURLError):
        c.get(url)  # the real connect path always enforces it
    assert seen == []


def test_loopback_port_is_enforced_for_env_and_config_urls(monkeypatch, tmp_path):
    monkeypatch.setenv("PA_SIBLING_URL_MOMENTUM", "http://127.0.0.1:5432")
    assert source_cfgs()["momentum"].url == "http://127.0.0.1:8765"  # refused value ignored, default stays
    cfg_dir = tmp_path / ".config" / "personal-assistant"
    cfg_dir.mkdir(parents=True)
    monkeypatch.delenv("PA_SIBLING_URL_MOMENTUM")
    (cfg_dir / "config.toml").write_text('[sources.momentum]\nurl = "http://localhost:6379"\n')
    monkeypatch.setattr(base.paths, "config_dir", lambda: cfg_dir)
    assert source_cfgs()["momentum"].url == "http://127.0.0.1:8765"


def test_loopback_default_port_table_still_passes(monkeypatch):
    for port in (8765, 8766, 8767, 8768, 28310, 8888, 28888):  # 28888: Jarvis's own SearXNG
        assert check_sibling_url(f"http://127.0.0.1:{port}/api", strict_loopback=True)
        assert check_sibling_url(f"http://localhost:{port}", strict_loopback=True)
    monkeypatch.setenv("PA_PORT_MOMENTUM", "9001")
    assert check_sibling_url("http://127.0.0.1:9001", strict_loopback=True)


def test_transport_refuses_loopback_on_a_foreign_port(monkeypatch):
    seen: list[httpx.Request] = []
    inner = httpx.MockTransport(lambda r: seen.append(r) or httpx.Response(200))
    with httpx.Client(transport=PinnedTransport(inner)) as c, pytest.raises(SiblingURLError):
        c.get("http://127.0.0.1:5432/")
    assert seen == []
