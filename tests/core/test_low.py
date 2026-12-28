"""LOW items and D-B3: honest briefs when a source is down, no raw 'None', the withheld placeholder is never an
answer, the hidden count covers every withheld row, system paths are refused as sources, a clean shutdown checkpoints
the WAL. Synthetic data only."""

import select
import signal
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from personal_assistant.adapters.base import SourceUnavailable
from personal_assistant.agent.briefing import BriefingService
from personal_assistant.data import db as dbmod
from personal_assistant.data.ingest import IngestServiceImpl
from personal_assistant.memory.store import MemoryStore
from personal_assistant.security import consent as consentmod
from personal_assistant.tools.base import ToolEnv

from .helpers import FakeModel, collect, make_runtime, text_chunks
from .test_briefing import FG, FH, Mom, make

pytestmark = pytest.mark.anyio


# ---- D-B3 / D-X1: "unavailable: <reason>", never good news from a source that did not answer


class DownMom(Mom):
    async def tasks(self, limit=20):
        raise SourceUnavailable("database file not found")


class DownFH(FH):
    async def applications(self, limit=50):
        raise SourceUnavailable("the app is not reachable")


async def test_planner_unreachable_brief_says_unavailable_not_zero_due(tmp_path):
    from .test_briefing import D

    rt, svc = make(tmp_path, None, env=ToolEnv(momentum=DownMom(), business_hub=FH(), focus_shield=FG()))
    b = await svc.generate(today=D.date())
    text = "\n".join(b["summary_lines"])
    assert "unavailable: planner not reachable" in text
    assert "0 due" not in text and "No deadlines in the next" not in text.replace("Goal", "")


async def test_hub_unreachable_brief_does_not_say_no_overdue_followups(tmp_path):
    from .test_briefing import D

    rt, svc = make(tmp_path, None, env=ToolEnv(momentum=Mom(), business_hub=DownFH(), focus_shield=FG()))
    b = await svc.generate(today=D.date())
    text = "\n".join(b["summary_lines"])
    assert "No overdue follow-ups" not in text
    assert "unavailable: business-hub not reachable" in text
    assert len(b["summary_lines"]) == 5 and "business-hub is down" in b["summary_lines"][-1]


def test_template_everything_up_is_unchanged():
    sec = {k: [] for k in ("due", "reminders", "deadlines", "pace", "followups", "wins", "pipeline")}
    lines = BriefingService.template(sec, [])
    assert lines[0].startswith("Today: 0 due") and "No overdue follow-ups." in lines


# ---- raw "None" in the Balance/pace line


async def test_pace_line_with_no_target_has_no_raw_none(tmp_path):
    class FGNoTarget:
        async def status(self):
            return {"targets": [{"key": "outreach", "done": 0, "target": None, "pace": None}]}

    from .test_briefing import D

    rt, svc = make(tmp_path, None, env=ToolEnv(momentum=Mom(), business_hub=FH(), focus_shield=FGNoTarget()))
    sec, _down = await svc.gather(D.date())
    line = sec["pace"][0]["text"]
    assert "None" not in line and "no target" in line


# ---- the withheld placeholder is never presented as the answer


def test_placeholder_filter_neutralises_split_and_whole_placeholders():
    from personal_assistant.agent.loop import PlaceholderFilter

    ph = consentmod.PLACEHOLDER
    for chunks in ([ph], [ph[:5], ph[5:17], ph[17:]], ["Answer: ", ph, " done"]):
        f = PlaceholderFilter()
        out = "".join(f.feed(c) for c in chunks) + f.flush()
        assert "[withheld" not in out and "privacy settings" in out
    f = PlaceholderFilter()
    assert "".join(f.feed(c) for c in ["plain [1] text"]) + f.flush() == "plain [1] text"


async def test_model_echoing_the_placeholder_shows_the_neutral_notice(tmp_path):
    model = FakeModel(text_chunks(consentmod.PLACEHOLDER))
    rt = make_runtime(tmp_path, model)
    evs = await collect(rt, "tell me a short joke about cats")
    shown = "".join(e.text for e in evs if e.type == "text_delta")
    assert "[withheld" not in shown and "privacy settings" in shown
    saved = " ".join(r[0] for r in rt.conn.execute("SELECT content FROM messages WHERE role='assistant'"))
    assert "[withheld" not in saved


# ---- hidden count covers every withheld row


async def test_hidden_count_counts_all_withheld_rows_including_unclassified(tmp_path):
    conn = dbmod.connect(tmp_path / "a.db")
    store = MemoryStore(conn)
    for i in range(3):
        m = await store.create(f"health synthetic {i}")
        store.set_category(m.id, "health")
    for i in range(2):
        await store.create(
            f"model wrote {i}: I feel low", origin="assistant"
        )  # unclassified (not ordinary text)
    m = await store.create("fine general fact")
    deleted = await store.create("deleted health")
    store.set_category(deleted.id, "health")
    await store.delete(deleted.id)
    counts = consentmod.ConsentStore(conn).denied_counts_all()
    assert counts == {"health": 3, "unclassified": 2}
    assert "5 hidden" in consentmod.withheld_notice(counts)


# ---- sources: refuse system paths, default share_with_llm to false


@pytest.mark.parametrize(
    "path",
    [
        "/etc",
        "/proc",
        "/sys",
        "/dev",
        "/root",
        "/boot",
        "/",
        "/etc/ssh",
        "~/.ssh",
        "~/.gnupg",
        "~/.aws",
        "~/.kube",
    ],
)
async def test_add_source_refuses_system_and_credential_paths(tmp_path, monkeypatch, path):
    monkeypatch.setenv("HOME", str(tmp_path))
    for d in (".ssh", ".gnupg", ".aws", ".kube"):
        (tmp_path / d).mkdir()
    conn = dbmod.connect(tmp_path / "a.db")
    svc = IngestServiceImpl(conn)
    with pytest.raises(ValueError, match="not allowed|system|credential"):
        await svc.add_source(path)
    assert conn.execute("SELECT count(*) FROM doc_sources").fetchone()[0] == 0


async def test_add_source_new_source_is_not_shared_by_default(tmp_path):
    d = tmp_path / "notes"
    d.mkdir()
    conn = dbmod.connect(tmp_path / "a.db")
    src = await IngestServiceImpl(conn).add_source(str(d))
    assert src.share_with_llm is False
    row = conn.execute("SELECT share_with_llm FROM doc_sources").fetchone()
    assert row[0] == 0


# ---- clean shutdown checkpoints the WAL (a .db-only copy is complete)

_CHILD = """
import os, signal, sys, time
from personal_assistant.data import db as dbmod
from personal_assistant.security import fsperms
conn = dbmod.connect(sys.argv[1])
conn.execute("INSERT INTO settings(key,value_json,updated_utc) VALUES('k','1',1)")
from personal_assistant.app import install_shutdown_checkpoint
install_shutdown_checkpoint(conn)
print("ready", flush=True)
time.sleep(30)
"""


def test_sigterm_checkpoints_the_wal_so_a_db_only_copy_is_complete(tmp_path):
    db = tmp_path / "a.db"
    root = str(Path(__file__).resolve().parents[2])
    p = subprocess.Popen(
        [sys.executable, "-W", "ignore", "-c", _CHILD, str(db)],
        env={"PYTHONPATH": f"{root}/src", "PATH": "/usr/bin:/bin"},
        stdout=subprocess.PIPE,
    )
    assert p.stdout is not None
    try:  # a child that hangs before "ready" must fail the test, not hang the suite
        assert select.select([p.stdout], [], [], 30)[0], "child never became ready"
        assert p.stdout.readline().strip() == b"ready"
    except BaseException:
        p.kill()
        p.wait()
        raise
    p.send_signal(signal.SIGTERM)
    p.wait(timeout=20)
    wal = Path(str(db) + "-wal")
    assert not wal.exists() or wal.stat().st_size == 0
    copy = tmp_path / "copy.db"
    copy.write_bytes(db.read_bytes())  # only the .db file
    c = sqlite3.connect(copy)
    assert c.execute("SELECT value_json FROM settings WHERE key='k'").fetchone() == ("1",)
