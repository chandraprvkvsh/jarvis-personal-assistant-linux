import json
import time

import httpx
import pytest

from personal_assistant.adapters.base import SourceUnavailable
from personal_assistant.adapters.momentum import MomentumAdapter
from personal_assistant.contracts.settings import SourcePolicy
from personal_assistant.tools.base import ToolEnv
from personal_assistant.tools.errors import describe_failure

from .helpers import FakeModel, call_chunks, collect, make_runtime, text_chunks
from .test_adapters import build_db, cfg

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


# ---- error messages
@pytest.mark.parametrize(
    ("exc", "needle"),
    [
        (
            SourceUnavailable("the app is not reachable"),
            "Business-hub is not reachable right now.",
        ),
        (TimeoutError(), "did not answer in time"),
        (httpx.ConnectError("x"), "is not reachable right now"),
        (RuntimeError("momentum not configured"), "not set up"),
        (KeyError("secret-token-123"), "failed unexpectedly (KeyError)"),
    ],
)
def test_describe_failure(exc, needle):
    msg = describe_failure(exc, "business_hub" if "usiness" in needle else "momentum", "t.x")
    assert needle in msg and "secret-token" not in msg


async def test_adapter_down_error_is_plain_language(tmp_path):
    class Down:
        async def tasks(self, limit=20):
            raise SourceUnavailable("the app is not reachable")

    model = FakeModel(call_chunks("momentum__tasks", ["{}"]), text_chunks("momentum is down, sorry"))
    rt = make_runtime(tmp_path, model, env=ToolEnv(momentum=Down()))
    evs = await collect(rt, "what are my open tasks right now")
    res = [e for e in evs if e.type == "tool_result"][0]
    assert res.ok is False and res.summary == "Momentum is not reachable right now."


# ---- notes.cite
async def test_notes_cite_by_query_and_id_respects_sharing(tmp_path):
    rt = make_runtime(tmp_path, None)
    from personal_assistant.tools.extra import add_quick_note

    add_quick_note(rt.conn, "The Northwind pilot price is 5000 per month, agreed with Priya.")
    for i in range(6):
        add_quick_note(rt.conn, f"Unrelated note about travel number {i}")
    from uuid import uuid4

    from personal_assistant.tools.base import Ctx
    from personal_assistant.tools.extra import notes_cite

    ctx = Ctx(turn_id=uuid4(), idempotency_key="k", tainted=False, env=rt.env)
    r = await notes_cite(ctx, None, "Northwind pilot price")
    assert (
        r.ok
        and r.data["source"] == "quick notes"
        and "5000" in r.data["quote"]
        and r.data["doc"].startswith("note-")
    )
    r2 = await notes_cite(ctx, r.data["chunk_id"], None)
    assert r2.ok and r2.data["chunk_id"] == r.data["chunk_id"]
    assert not (await notes_cite(ctx, None, None)).ok
    rt.conn.execute("UPDATE doc_sources SET share_with_llm=0")
    assert not (await notes_cite(ctx, r.data["chunk_id"], None)).ok


async def test_cite_tool_feeds_citation_chips(tmp_path):
    rt = None
    from personal_assistant.tools.extra import add_quick_note

    model = FakeModel(
        call_chunks("notes__cite", [json.dumps({"query": "zebra pricing"})]),
        text_chunks("From your quick note."),
    )
    rt = make_runtime(tmp_path, model)
    for i in range(6):
        add_quick_note(rt.conn, f"filler {i} about hiring and offices")
    add_quick_note(rt.conn, "zebra pricing idea: charge per seat")
    evs = await collect(rt, "where did I note the zebra pricing idea")
    cit = [e for e in evs if e.type == "citations"]
    assert cit and cit[0].items[0].source == "quick notes"


# ---- weekly review
class Mom:
    async def completed_between(self, a, b):
        return [{"id": 1, "title": "Ship pricing page", "completed_utc": a + 5}]

    async def tasks(self, limit=20):
        return [
            {"id": 2, "title": "Old invoice", "due_date": "2000-01-01"},
            {"id": 3, "title": "Far future", "due_date": "2999-01-01"},
        ]

    async def stale_tasks(self, days=14, limit=20):
        return [{"id": 9, "title": "Refactor the thing", "created_utc": 1}]


class FH:
    async def tasks(self, due_on_or_before=None, limit=20):
        return [{"id": 5, "title": "Email Sam", "due_date": "2000-01-02", "kind": "follow_up"}]

    async def summary(self):
        return {"deals": 6, "stages": [1]}

    async def applications(self, limit=50):
        return []


class FG:
    async def status(self):
        return {"targets": [{"key": "deep work", "done": 90, "target": 240, "pace": "behind"}]}


async def test_weekly_review_structured_and_partial(tmp_path):
    from uuid import uuid4

    from personal_assistant.tools.base import Ctx
    from personal_assistant.tools.extra import weekly_review

    class DownFG(FG):
        async def status(self):
            raise SourceUnavailable("down")

    rt = make_runtime(tmp_path, None, env=ToolEnv(momentum=Mom(), business_hub=FH(), focus_shield=DownFG()))
    ctx = Ctx(turn_id=uuid4(), idempotency_key="k", tainted=False, env=rt.env)
    r = await weekly_review(ctx)
    d = r.data
    assert r.ok and d["wins"] == ["Ship pricing page"]
    assert d["slipped"][0]["title"] == "Old invoice" and d["slipped"][0]["days_late"] > 1000
    assert d["stuck"] == ["Refactor the thing"] and d["follow_ups_overdue"][0]["title"] == "Email Sam"
    assert d["pipeline"] == {"deals": 6} and d["unavailable"] == ["focus-shield"]
    assert "unavailable: focus-shield" in r.summary


async def test_weekly_review_drops_unshared_sources(tmp_path):
    from uuid import uuid4

    from personal_assistant.tools.base import Ctx
    from personal_assistant.tools.extra import weekly_review

    rt = make_runtime(tmp_path, None, env=ToolEnv(momentum=Mom(), business_hub=FH(), focus_shield=FG()))
    s = rt.settings.get_sync()
    s.sources["business_hub"] = SourcePolicy(enabled=True, share_with_llm=False)
    await rt.settings.put(s)
    r = await weekly_review(Ctx(turn_id=uuid4(), idempotency_key="k", tainted=False, env=rt.env))
    assert r.data["follow_ups_overdue"] == [] and r.data["pipeline"] == {} and r.data["wins"]


async def test_weekly_review_tool_taints_following_write(tmp_path):
    model = FakeModel(
        call_chunks("ops__weekly_review", ["{}"]),
        call_chunks("memory__remember", ['{"text":"x"}'], cid="c2"),
        text_chunks("ok"),
    )
    rt = make_runtime(tmp_path, model, env=ToolEnv(momentum=Mom(), business_hub=FH(), focus_shield=FG()))
    evs = await collect(rt, "do my weekly review and remember the result")
    assert any(e.type == "approval_required" for e in evs)


# ---- momentum.capture_note
def _mom_form(home, post_status=303, location="/capture?batch=b1", insert=True):
    db = home / "momentum.db"
    db.unlink(missing_ok=True)
    build_db("momentum", db).close()
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(200, headers={"set-cookie": "momentum_csrf=tok; Path=/"}, text="ok")
        seen["body"] = req.content.decode()
        seen["path"] = req.url.path
        if insert:
            import sqlite3

            c2 = sqlite3.connect(db)
            c2.execute(
                "INSERT INTO captures(source,raw_text,tz,status,created_utc) VALUES('text',?,'UTC','proposed',?)",
                ("buy a standing desk", int(time.time())),
            )
            c2.commit()
            c2.close()
        return httpx.Response(post_status, headers={"location": location})

    return MomentumAdapter(cfg("momentum", home), transport=httpx.MockTransport(handler)), seen


async def test_capture_note_adapter(tmp_path):
    a, seen = _mom_form(tmp_path)
    res = await a.capture_note("buy a standing desk")
    assert res["status"] == "proposed" and seen["path"] == "/capture"
    assert "text=buy+a+standing+desk" in seen["body"] and "csrf_token=tok" in seen["body"]


async def test_capture_note_not_found_and_bad_redirect(tmp_path):
    a, _ = _mom_form(tmp_path, insert=False)
    with pytest.raises(SourceUnavailable, match="not found"):
        await a.capture_note("buy a standing desk")
    b, _ = _mom_form(tmp_path, location="/login")
    with pytest.raises(SourceUnavailable):
        await b.capture_note("buy a standing desk")


async def test_capture_note_tool_needs_approval(tmp_path):
    class M:
        called = False

        async def capture_note(self, text):
            M.called = True
            return {"id": 1, "status": "proposed"}

    model = FakeModel(
        call_chunks("momentum__capture_note", [json.dumps({"text": "plan the offsite"})]),
        text_chunks("queued"),
    )
    rt = make_runtime(tmp_path, model, env=ToolEnv(momentum=M()))
    evs = await collect(rt, "send this thought to momentum: plan the offsite")
    ar = [e for e in evs if e.type == "approval_required"]
    assert ar and not M.called
    rec = await rt.services.approvals.approve(ar[0].action.id)
    assert rec.status == "succeeded" and M.called


async def test_stale_and_completed_queries(home):
    db = home / "momentum.db"
    c = build_db("momentum", db)
    t = int(time.time())
    c.execute(
        "INSERT INTO tasks(id,title,next_action,created_utc,updated_utc) VALUES(1,'Old thing','x',?,?)",
        (t - 30 * 86400, t),
    )
    c.execute(
        "INSERT INTO tasks(id,title,next_action,created_utc,updated_utc) VALUES(2,'New thing','x',?,?)",
        (t, t),
    )
    c.execute(
        "INSERT INTO tasks(id,title,next_action,status,completed_utc,created_utc,updated_utc) VALUES(3,'Done thing','x','done',?,?,?)",
        (t - 100, t - 1000, t),
    )
    c.commit()
    a = MomentumAdapter(cfg("momentum", home))
    assert [r["title"] for r in await a.stale_tasks(14)] == ["Old thing"]
    assert [r["title"] for r in await a.completed_between(t - 3600, t + 1)] == ["Done thing"]
