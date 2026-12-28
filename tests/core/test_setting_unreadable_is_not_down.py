# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""almost every advice answer began "Focus shield unreachable; this leaves out your focus numbers." while
the Work app was up. Its settings page has no `notify_via` field, the announcer reads it on every round, and each miss
counted as an outage, so the reads of the status were cut off too."""

from __future__ import annotations

import httpx
import pytest

from personal_assistant.adapters.base import SourceUnavailable
from personal_assistant.adapters.breaker import guard
from personal_assistant.adapters.focus_shield import FocusShieldAdapter

pytestmark = pytest.mark.anyio


async def test_an_unreadable_setting_does_not_cut_off_the_status():
    def app(request):
        if request.url.path == "/settings":
            return httpx.Response(200, text="<h1>Settings</h1>")
        return httpx.Response(200, json={"schema_version": 1, "targets": []})

    fg = guard(FocusShieldAdapter(transport=httpx.MockTransport(app)), "focus_shield", burst_s=0.0)
    for _ in range(5):
        with pytest.raises(SourceUnavailable):
            await fg.notify_via()
    assert (await fg.status())["schema_version"] == 1


async def test_an_app_that_is_really_down_is_still_cut_off():
    def app(request):
        raise httpx.ConnectError("refused")

    fg = guard(FocusShieldAdapter(transport=httpx.MockTransport(app)), "focus_shield", burst_s=0.0)
    for _ in range(3):
        with pytest.raises(SourceUnavailable):
            await fg.notify_via()
    assert fg.breaker.state() == "open"
