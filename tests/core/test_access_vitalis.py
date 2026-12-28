import httpx
import pytest

from personal_assistant.adapters.base import SourceCfg, SourceUnavailable
from personal_assistant.adapters.vitalis import VitalisAdapter
from personal_assistant.contracts.tools import DataClass, RiskTier
from personal_assistant.tools.definitions import build_registry

pytestmark = pytest.mark.anyio
REG = build_registry()


def adapter(handler):
    return VitalisAdapter(SourceCfg.default("vitalis"), transport=httpx.MockTransport(handler))


def _db(tmp_path, monkeypatch):
    """A Vitalis-shaped database (only the tables and columns the adapter may read), under the test HOME."""
    import sqlite3

    monkeypatch.setenv("HOME", str(tmp_path))
    path = tmp_path / "vitalis.db"
    c = sqlite3.connect(path)
    c.executescript(
        "CREATE TABLE symptom_log(id INTEGER PRIMARY KEY);"
        "CREATE TABLE lab_results(id INTEGER PRIMARY KEY);"
        "CREATE TABLE reminders(id INTEGER PRIMARY KEY, title TEXT, target_table TEXT, active INTEGER);"
        "CREATE TABLE reminder_instances(id INTEGER PRIMARY KEY, reminder_id INTEGER, due_utc INTEGER, due_local TEXT,"
        " status TEXT);"
        "INSERT INTO reminders VALUES(1,'Take tablet','medications',1),(2,'Dentist','appointments',1);"
        "INSERT INTO reminder_instances VALUES(1,1,1,'2026-12-10T08:00','pending'),(2,2,1,'2026-12-11T10:00','pending');"
    )
    c.commit()
    c.close()
    return path


def form_handler(seen, db_path, save=True, status=303):
    """The real Vitalis shape: form routes only, 303 on save AND on refusal; a save adds a row."""
    import sqlite3

    def h(req: httpx.Request) -> httpx.Response:
        if req.method == "GET" and req.url.path == "/":
            return httpx.Response(200, headers={"set-cookie": "hl_csrf=t; HttpOnly"})
        if req.method == "GET":  # the redirect target is read once for Vitalis's own flash line
            kind, text = ("info", "Saved.") if save else ("error", "That could not be saved.")
            return httpx.Response(200, text=f'<p class="flash flash-{kind}" role="status">{text}</p>')
        seen.append((req.method, req.url.path, req.content.decode()))
        if req.url.path.startswith("/api/"):
            return httpx.Response(404)  # no JSON API exists in vitalis/src
        if save:
            c = sqlite3.connect(db_path)
            table = {"/log/symptom": "symptom_log", "/log/lab": "lab_results"}[req.url.path]
            c.execute(f"INSERT INTO {table} DEFAULT VALUES")
            c.commit()
            c.close()
        return httpx.Response(status, headers={"location": "/log?flash=x"})

    return h


def _adapter(handler, db_path):
    cfg = SourceCfg.default("vitalis")
    cfg.db = db_path
    return VitalisAdapter(cfg, transport=httpx.MockTransport(handler))


async def test_symptom_and_lab_go_through_the_real_form_routes(tmp_path, monkeypatch):
    path = _db(tmp_path, monkeypatch)
    seen: list = []
    a = _adapter(form_handler(seen, path), path)
    res = await a.log_symptom({"symptom": "headache", "severity": 4})
    assert res["id"] == 1 and res["safety_cards"] == []
    await a.log_lab({"analyte": "HbA1c", "value": "5.4"})
    assert [x[1] for x in seen] == ["/log/symptom", "/log/lab"]
    assert "symptom=headache" in seen[0][2] and "csrf_token=t" in seen[0][2]


async def test_a_303_without_a_new_row_is_a_refusal_not_a_save(tmp_path, monkeypatch):
    path = _db(tmp_path, monkeypatch)
    a = _adapter(form_handler([], path, save=False), path)
    with pytest.raises(SourceUnavailable, match="did not save"):
        await a.log_symptom({"symptom": "headache"})


async def test_a_safety_card_page_is_saved_and_flagged(tmp_path, monkeypatch):
    path = _db(tmp_path, monkeypatch)
    a = _adapter(form_handler([], path, status=200), path)
    res = await a.log_symptom({"symptom": "chest pain"})
    assert res["safety_cards"] and res["id"] == 1


async def test_reminders_due_read_from_the_database(tmp_path, monkeypatch):
    path = _db(tmp_path, monkeypatch)
    a = _adapter(form_handler([], path), path)
    due = await a.reminders_due(24, "medication")
    assert due["items"] == [
        {"title": "Take tablet", "due_local": "2026-12-10T08:00", "category": "medication"}
    ]
    assert len((await a.reminders_due())["items"]) == 2


def test_tiers():
    for n, tier in [
        ("vitalis.reminders_due", RiskTier.READ),
        ("vitalis.log_symptom", RiskTier.CONFIRM),
        ("vitalis.log_lab", RiskTier.CONFIRM),
    ]:
        spec = REG.get(n).spec
        assert spec.tier == tier and spec.data_class == DataClass.HEALTH
