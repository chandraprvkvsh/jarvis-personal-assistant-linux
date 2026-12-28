# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Regression (local-CI soak): polling GET /console/overview every 2 s grew the assistant's RSS by ~2 MB a
call without a plateau (104 -> 404 MB in 351 s). Cause: every sibling request built a new httpx client whose transport
built a new `ssl.SSLContext` and loaded the whole CA bundle into it (~0.6 MB of native memory), even for plain
http://127.0.0.1. The closed client is a reference cycle, so the context was only freed by the cyclic GC, which counts
Python objects, not the native memory behind them: under steady polling the contexts piled up faster than they were
collected. The fix shares one verifying context; these tests pin that every call reuses it.

Real HTTP to loopback fakes on ports >= 28300 (tests/quick/conftest.py), never a live port."""

from __future__ import annotations

import asyncio
import gc
import ssl
import weakref
from types import SimpleNamespace

import pytest

from personal_assistant.console import quick as q

pytestmark = pytest.mark.enable_socket
CALLS = 300


class _NoServices:
    registry = SimpleNamespace(get=lambda sid: SimpleNamespace(title=sid))

    def status(self, sid="all"):
        return []


@pytest.fixture
def ssl_census(monkeypatch):
    """Counts CA-bundle loads (the expensive native part) and keeps weak references to every SSLContext created."""
    loads = [0]
    live: weakref.WeakSet[ssl.SSLContext] = weakref.WeakSet()
    orig_load = ssl.SSLContext.load_verify_locations
    orig_new = ssl.SSLContext.__new__

    def load(self, *a, **k):
        loads[0] += 1
        return orig_load(self, *a, **k)

    def new(cls, *a, **k):
        ctx = orig_new(cls, *a, **k)
        live.add(ctx)
        return ctx

    monkeypatch.setattr(ssl.SSLContext, "load_verify_locations", load)
    monkeypatch.setattr(ssl.SSLContext, "__new__", new)
    return SimpleNamespace(loads=loads, live=live)


def _overview_many(n: int) -> list[dict]:
    state = SimpleNamespace(console=_NoServices())

    async def run():
        return [await q.build_overview(state) for _ in range(n)]

    return asyncio.run(run())


def test_overview_polling_reuses_one_tls_context(sibs, ssl_census):
    sibs.start()
    bodies = _overview_many(CALLS)
    assert (
        bodies[-1]["focus"]["status"] == "ok" and bodies[-1]["pipeline"]["status"] == "ok"
    )  # real HTTP happened
    # before the fix: ~3 CA-bundle loads per call (900 here); now at most the one shared context is built
    assert ssl_census.loads[0] <= 1, ssl_census.loads[0]


def test_overview_polling_leaves_no_tls_contexts_for_the_gc(sibs, ssl_census):
    """With the cyclic GC off (the worst case: it runs late), 300 calls must not leave a context per request behind."""
    sibs.start()
    gc.collect()
    gc.disable()
    try:
        _overview_many(CALLS)
        alive = len(ssl_census.live)
    finally:
        gc.enable()
        gc.collect()
    assert alive <= 2, f"{alive} SSL contexts alive after {CALLS} overview calls"
