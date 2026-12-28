import asyncio
import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from fastapi.testclient import TestClient

from personal_assistant.agent.briefing import BriefingService, in_quiet
from personal_assistant.app import create_app
from personal_assistant.contracts.settings import SourcePolicy
from personal_assistant.tools.base import ToolEnv

from .helpers import FakeModel, make_runtime, text_chunks
from .test_api_auth import ORIGIN, login

pytestmark = pytest.mark.anyio
TZ = timezone(timedelta(hours=5, minutes=30))
D = datetime(2026, 12, 10, 7, 31, tzinfo=TZ)


class Mom:
    async def tasks(self, limit=20):
        return [
            {"id": 1, "title": "Send invoice", "due_date": "2026-12-09"},
            {"id": 2, "title": "Prep board deck", "due_date": "2026-12-10"},
            {"id": 3, "title": "Later thing", "due_date": "2026-12-30"},
        ]

    async def reminders(self):
        return [{"id": 9, "title": "Standup", "due_utc": 1796880000, "status": "pending"}]

    async def goals(self):
        return [{"id": 1, "statement": "Close seed round", "target_date": "2026-12-25"}]

    async def completed_between(self, a, b):
        return [{"id": 4, "title": "Ship pricing page", "completed_utc": a + 100}]


class FH:
    async def applications(self, limit=50):
        return [
            {
                "program": "Fellowship",
                "cycle_label": "Summer",
                "deadline_date": "2026-12-31",
                "status": "draft",
            }
        ]

    async def tasks(self, due_on_or_before=None, limit=20):
        return [{"id": 7, "title": "Email Sam", "due_date": "2026-12-05", "kind": "follow_up"}]

    async def summary(self):
        return {"deals": 6, "stages": {"x": 1}}


class FG:
    async def status(self):
        return {"targets": [{"key": "deep work", "done": 90, "target": 240, "pace": "behind"}]}


class Notifier:
    def __init__(self, ok=True):
        self.sent, self.ok = [], ok

    def notify(self, title, body, *, urgency="normal"):
        self.sent.append((title, body, urgency))
        return self.ok


def make(tmp_path, model=None, env=None, notifier=None):
    rt = make_runtime(
        tmp_path, model, env=env or ToolEnv(momentum=Mom(), business_hub=FH(), focus_shield=FG())
    )
    svc = BriefingService(
        rt.env,
        rt.conn,
        rt.settings,
        rt.assistant.llm,
        notifier or Notifier(),
        lock=rt.assistant._lock,
        clock=lambda: D,
    )
    return rt, svc


async def test_template_briefing_has_five_lines_and_facts(tmp_path):
    rt, svc = make(tmp_path, None)
    b = await svc.generate(today=D.date())
    assert b["summary_source"] == "template" and len(b["summary_lines"]) == 5
    text = " ".join(b["summary_lines"])
    assert (
        "2 due (1 overdue)" in text
        and "Next deadline: Goal 'Close seed round': 15 days" in text
        and "deep work" in text
    )
    assert any("Fellowship Summer deadline: 21 days" in x["text"] for x in b["sections"]["deadlines"])
    assert "Email Sam" in text and "Ship pricing page" in text
    assert set(b["sections"]) >= {"due", "deadlines", "pace", "followups", "wins"}


async def test_llm_summary_used_and_fenced(tmp_path):
    model = FakeModel(
        text_chunks(
            "Two things are due, one overdue.\nFellowship deadline in 21 days.\nDeep work is behind pace.\nEmail Sam, it is late.\nYou shipped the pricing page."
        )
    )
    rt, svc = make(tmp_path, model)
    b = await svc.generate(today=D.date())
    assert b["summary_source"] == "llm" and b["summary_lines"][1].startswith("Fellowship deadline")
    req = json.dumps(model.requests[0])
    assert "<data" in req and "Send invoice" in req


async def test_slow_model_falls_back_to_template(tmp_path):
    def slow(req):
        async def gen():
            await asyncio.sleep(5)
            yield b"data: [DONE]\n\n"

        return httpx.Response(200, content=gen(), headers={"content-type": "text/event-stream"})

    rt, svc = make(tmp_path, FakeModel(slow))
    svc.set_config({"llm_timeout_s": 1})
    b = await svc.generate(today=D.date())
    assert b["summary_source"] == "template" and len(b["summary_lines"]) == 5


async def test_bad_llm_output_falls_back(tmp_path):
    rt, svc = make(tmp_path, FakeModel(text_chunks("just one line")))
    assert (await svc.generate(today=D.date()))["summary_source"] == "template"


async def test_unshared_sources_never_reach_the_model(tmp_path):
    model = FakeModel(text_chunks("a\nb\nc\nd\ne"))
    rt, svc = make(tmp_path, model)
    s = rt.settings.get_sync()
    s.sources["business_hub"] = SourcePolicy(enabled=True, share_with_llm=False)
    await rt.settings.put(s)
    await svc.generate(today=D.date())
    req = json.dumps(model.requests[0])
    assert "Email Sam" not in req and "Send invoice" in req


async def test_health_data_never_included(tmp_path):
    class Vit:
        async def today(self):
            return {
                "notifications": [{"title": "SECRET-HEALTH", "kind": "x"}],
                "due_reminders": [],
                "proposals_pending": 0,
            }

    model = FakeModel(text_chunks("a\nb\nc\nd\ne"))
    rt, svc = make(
        tmp_path, model, env=ToolEnv(momentum=Mom(), business_hub=FH(), focus_shield=FG(), vitalis=Vit())
    )
    b = await svc.generate(today=D.date())
    assert "SECRET-HEALTH" not in json.dumps(b) and "SECRET-HEALTH" not in json.dumps(model.requests)


async def test_partial_failure_says_which_source_is_down(tmp_path):
    class DownFH(FH):
        async def applications(self, limit=50):
            raise ConnectionError("down")

    rt, svc = make(tmp_path, None, env=ToolEnv(momentum=Mom(), business_hub=DownFH(), focus_shield=FG()))
    b = await svc.generate(today=D.date())
    assert b["unavailable"] == ["business_hub"]
    assert "business-hub is down" in b["summary_lines"][-1] and len(b["summary_lines"]) == 5
    assert any("Send invoice" in x["text"] for x in b["sections"]["due"])  # the rest still there


async def test_generate_is_idempotent_per_date_unless_forced(tmp_path):
    rt, svc = make(tmp_path, None)
    a = await svc.generate(today=D.date())
    b = await svc.generate(today=D.date())
    assert a["generated_utc"] == b["generated_utc"]
    assert rt.conn.execute("SELECT COUNT(*) FROM briefings").fetchone()[0] == 1
    await svc.generate(force=True, today=D.date())
    assert rt.conn.execute("SELECT COUNT(*) FROM briefings").fetchone()[0] == 1


async def test_scheduler_generates_and_notifies_once(tmp_path):
    n = Notifier()
    rt, svc = make(tmp_path, None, notifier=n)
    assert await svc.tick(D.replace(hour=7, minute=29)) == "early"
    assert await svc.tick(D) == "notified"
    assert len(n.sent) == 1 and n.sent[0][0] == "Morning briefing" and n.sent[0][2] == "low"
    assert await svc.tick(D + timedelta(minutes=1)) == "idle"
    assert await svc.tick(D + timedelta(minutes=30)) == "idle"
    assert len(n.sent) == 1  # no spam
    nxt = D + timedelta(days=1)
    assert await svc.tick(nxt.replace(hour=7, minute=40)) == "notified"
    assert len(n.sent) == 2


async def test_late_start_generates_without_notifying(tmp_path):
    n = Notifier()
    rt, svc = make(tmp_path, None, notifier=n)
    assert await svc.tick(D.replace(hour=11, minute=0)) == "generated"
    assert n.sent == [] and svc.get("2026-12-10")


async def test_quiet_hours_hold_the_notification(tmp_path):
    n = Notifier()
    rt, svc = make(tmp_path, None, notifier=n)
    svc.set_config({"time": "06:00", "quiet_end": "08:00"})
    assert await svc.tick(D.replace(hour=6, minute=5)) == "generated"
    assert n.sent == []
    assert (
        await svc.tick(D.replace(hour=8, minute=0)) == "notified"
    )  # quiet hours over, still inside the 3 h window
    assert len(n.sent) == 1


def test_quiet_window_math():
    t = lambda h, m=0: datetime(2026, 1, 1, h, m, tzinfo=TZ)  # noqa: E731
    assert (
        in_quiet(t(23), "22:00", "07:00")
        and in_quiet(t(3), "22:00", "07:00")
        and not in_quiet(t(7, 30), "22:00", "07:00")
    )
    assert in_quiet(t(13), "12:00", "14:00") and not in_quiet(t(15), "12:00", "14:00")


async def test_disabled_does_nothing(tmp_path):
    n = Notifier()
    rt, svc = make(tmp_path, None, notifier=n)
    svc.set_config({"enabled": False})
    assert await svc.tick(D) == "off" and n.sent == [] and svc.get() is None


async def test_failed_notification_can_retry(tmp_path):
    n = Notifier(ok=False)
    rt, svc = make(tmp_path, None, notifier=n)
    await svc.tick(D)
    assert svc.get("2026-12-10")["notified_utc"] is None
    n.ok = True
    assert await svc.tick(D + timedelta(minutes=1)) == "notified"


async def test_concurrent_ticks_send_one(tmp_path):
    n = Notifier()
    rt, svc = make(tmp_path, None, notifier=n)
    await svc.generate(today=D.date())
    await asyncio.gather(svc.notify_once("2026-12-10"), svc.notify_once("2026-12-10"))
    assert len(n.sent) == 1


async def test_run_loop_stops(tmp_path):
    rt, svc = make(tmp_path, None)
    stop = asyncio.Event()
    t = asyncio.create_task(svc.run(stop, interval_s=0.01))
    await asyncio.sleep(0.05)
    stop.set()
    await asyncio.wait_for(t, 2)
    assert t.done() and not t.cancelled()


def test_config_validation(tmp_path):
    rt, svc = make(tmp_path, None)
    with pytest.raises(ValueError):
        svc.set_config({"time": "25:00"})
    assert svc.set_config({"time": "6:05"})["time"] == "06:05"


def test_briefing_api(tmp_path):
    rt, svc = make(tmp_path, None)
    rt.briefing.clock = lambda: D
    app = create_app(rt.services, runtime=rt, auth=True)
    c = TestClient(app, base_url=ORIGIN)
    login(c)
    hdr = {"Origin": ORIGIN, "X-CSRF-Token": "csrfval"}
    assert c.get("/api/v1/briefing").json() == {"exists": False}
    r = c.post("/api/v1/briefing/generate", headers=hdr)
    b = r.json()
    assert r.status_code == 200 and b["exists"] and len(b["summary_lines"]) == 5 and b["date"] == "2026-12-10"
    assert c.get("/api/v1/briefing").json()["date"] == "2026-12-10"
    assert c.get("/api/v1/briefing/settings").json()["time"] == "07:30"
    assert c.put("/api/v1/briefing/settings", json={"time": "08:15"}, headers=hdr).json()["time"] == "08:15"
    assert c.put("/api/v1/briefing/settings", json={"time": "99:00"}, headers=hdr).status_code == 422
    assert c.post("/api/v1/briefing/generate").status_code == 403


def test_app_lifespan_starts_and_stops_scheduler(tmp_path):
    rt, svc = make(tmp_path, None)
    rt.briefing.set_config({"enabled": False})  # no generation: only the lifecycle is under test
    app = create_app(rt.services, runtime=rt, auth=True, scheduler=True)
    with TestClient(app, base_url=ORIGIN) as c:
        assert c.get("/api/v1/health").status_code == 200


# ---- item 3: the pipeline section is plain words, never raw field names
REAL_SUMMARY = {
    "schema_version": 1, "app": "business-hub", "generated_utc": "2026-12-10T01:00:00Z", "tz": "Asia/Kolkata",
    "week": {"start": "2026-12-07", "end": "2026-12-13"},
    "pipeline": {"stages": {"lead": 3, "contacted": 2, "call": 1, "proposal": 0, "won": 0, "lost": 1}, "open_deals": 6,
                 "moved_forward_this_week": 2},
    "outreach": {"sent_this_week": 5, "replies_this_week": 1},
    "followups": {"due_today": 2, "overdue": 1, "items": []},
    "applications": {"upcoming_deadlines": [{"id": 3, "program": "Synthetic Grant", "deadline_date": "2026-12-20", "status": "drafting", "days_left": 7}]},
    "leads": {"awaiting_review": 4},
}  # fmt: skip
RAW_WORDS = (
    "schema_version",
    "generated_utc",
    "business-hub",
    "app:",
    "tz:",
    "Asia/Kolkata",
    "moved_forward",
    "followups",
)


class FHReal(FH):
    async def summary(self):
        return REAL_SUMMARY


async def test_pipeline_section_is_plain_words_with_the_fake_business_hub(tmp_path):
    rt, svc = make(tmp_path, None, env=ToolEnv(momentum=Mom(), business_hub=FHReal(), focus_shield=FG()))
    b = await svc.generate(today=D.date())
    lines = [x["text"] for x in b["sections"]["pipeline"]]
    assert lines[0] == "6 open deals (3 leads, 2 contacted, 1 on a call)"
    assert "3 follow-ups: 1 overdue, 2 due today" in lines
    assert "Outreach this week: 5 messages sent, 1 reply" in lines
    assert "Synthetic Grant application deadline in 7 days" in lines
    assert "4 leads awaiting your review" in lines
    blob = " ".join(lines)  # the text shown; the "source" tag is internal
    assert not [w for w in RAW_WORDS if w in blob] and "_" not in blob


async def test_minimal_summary_gives_no_raw_keys(tmp_path):
    class Minimal(FH):
        async def summary(self):
            return {"schema_version": 1, "app": "business-hub", "generated_utc": "2026-12-13T10:00:00Z"}

    rt, svc = make(tmp_path, None, env=ToolEnv(momentum=Mom(), business_hub=Minimal(), focus_shield=FG()))
    b = await svc.generate(today=D.date())
    assert b["sections"]["pipeline"] == []


async def test_ops_pipeline_card_is_plain_words_too(tmp_path):
    from personal_assistant.adapters.ops import OpsServiceImpl

    rt, _ = make(tmp_path, None, env=ToolEnv(momentum=Mom(), business_hub=FHReal(), focus_shield=FG()))
    ops = OpsServiceImpl(rt.env, rt.conn, rt.settings)
    card = next(c for c in (await ops.snapshot()).cards if c.id == "pipeline")
    labels = [i.label for i in card.items]
    assert "6 open deals (3 leads, 2 contacted, 1 on a call)" in labels
    assert not [w for w in RAW_WORDS if w in json.dumps([i.model_dump() for i in card.items])]
