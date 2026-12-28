import asyncio

from personal_assistant.cli import main
from personal_assistant.data import db as dbmod
from personal_assistant.data import retention

DAY = 86400
NOW = 2_000_000_000


def seed(conn):
    for cid in ("voice-old", "mixed", "text"):
        conn.execute(
            "INSERT INTO conversations(id,title,summary,summary_upto,created_utc,updated_utc) VALUES(?,?,?,?,?,?)",
            (cid, cid, "S", 1, 1, 1),
        )

    def msg(cid, src, age_days):
        conn.execute(
            "INSERT INTO messages(conversation_id,role,content,source,created_utc) VALUES(?,?,?,?,?)",
            (cid, "user", "x", src, NOW - age_days * DAY),
        )

    msg("voice-old", "voice", 40)
    msg("mixed", "voice", 45)
    msg("mixed", "text", 45)
    msg("text", "text", 90)
    msg("text", "voice", 5)  # recent voice stays


def test_purge_voice_deletes_old_voice_only_and_resets_summaries(tmp_path):
    conn = dbmod.connect(tmp_path / "r.db")
    seed(conn)
    rep = retention.purge_voice(conn, 30, now=NOW)
    assert (rep.messages, rep.conversations, rep.summaries) == (2, 1, 1)
    left = {(r["conversation_id"], r["source"]) for r in conn.execute("SELECT * FROM messages")}
    assert left == {("mixed", "text"), ("text", "text"), ("text", "voice")}
    assert conn.execute("SELECT summary FROM conversations WHERE id='mixed'").fetchone()[0] is None
    assert conn.execute("SELECT summary FROM conversations WHERE id='text'").fetchone()[0] == "S"
    assert conn.execute("SELECT COUNT(*) FROM conversations WHERE id='voice-old'").fetchone()[0] == 0


def test_zero_days_keeps_everything_and_dry_run_deletes_nothing(tmp_path):
    conn = dbmod.connect(tmp_path / "r.db")
    seed(conn)
    assert retention.purge_voice(conn, 0, now=NOW).messages == 0
    assert retention.purge_voice(conn, 30, now=NOW, dry_run=True).messages == 2
    assert conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 5


def test_cli_purge_voice(tmp_path, monkeypatch, capsys):
    from personal_assistant import paths

    monkeypatch.setattr(paths, "db_path", lambda: tmp_path / "c.db")
    conn = dbmod.connect(tmp_path / "c.db")
    conn.execute("INSERT INTO conversations(id,title,created_utc,updated_utc) VALUES('a','a',1,1)")
    conn.execute(
        "INSERT INTO messages(conversation_id,role,content,source,created_utc) VALUES('a','user','x','voice',1)"
    )
    conn.close()
    assert main(["purge"]) == 2
    assert main(["purge", "--voice", "--dry-run"]) == 0 and "would delete 1" in capsys.readouterr().out
    assert main(["purge", "--voice"]) == 0 and "deleted 1" in capsys.readouterr().out


def test_default_setting_is_30_days_and_loop_stops(tmp_path):
    from personal_assistant.memory.store import SettingsStore

    conn = dbmod.connect(tmp_path / "s.db")
    assert SettingsStore(conn).get_sync().voice_retention_days == 30

    async def go():
        stop = asyncio.Event()
        t = asyncio.create_task(retention.run(stop, conn, interval_s=0.01))
        await asyncio.sleep(0.05)
        stop.set()
        await asyncio.wait_for(t, 1)

    asyncio.run(go())
