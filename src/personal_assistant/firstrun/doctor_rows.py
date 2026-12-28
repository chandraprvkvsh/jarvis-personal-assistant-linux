"""`pa doctor` rows for the wiring: the `pa setup --check` items, plug-in trust, calendar and notes vault, the daily digest
and rituals. Read-only: the database is opened read-only (never created or migrated), no network, no plug-in is
started. Rows carry states and counts only: never a secret, a path, a title or note text."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable

from personal_assistant import paths

Row = dict[str, str]


def _r(name: str, status: str, detail: str) -> Row:
    return {"name": name, "status": status, "detail": detail}


def _ro_conn() -> sqlite3.Connection | None:
    p = paths.db_path()
    if not p.exists():
        return None
    conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=2)
    conn.row_factory = sqlite3.Row
    return conn


def _plugins() -> Row:
    from personal_assistant.plugins.catalog import default_catalog

    cat = default_catalog()
    if cat.root_error():
        return _r("Plug-ins", "warn", "the plug-in folder cannot be used (see `pa plugins list`)")
    infos = cat.infos()
    if not infos:
        return _r("Plug-ins", "ok", "none installed")
    bad = [i for i in infos if i.status in ("invalid", "changed")]
    detail = ", ".join(f"{i.id}: {i.status}" for i in infos)
    return _r(
        "Plug-ins",
        "warn" if bad else "ok",
        detail + (" (re-check with `pa plugins show <id>`)" if bad else ""),
    )


def _calendar() -> Row:
    from personal_assistant.sources.calendar_ics import CalendarSource

    try:
        cal = CalendarSource.from_env()
    except ValueError:
        return _r("Calendar", "warn", "PA_CALENDAR_ICS is set but not usable")
    if cal is None:
        return _r("Calendar", "ok", "not configured (optional: PA_CALENDAR_ICS)")
    st = cal.status()
    errs = len(st.get("errors") or [])
    detail = f"{st.get('files', 0)} file(s), {st.get('events_next_days', 0)} event(s) in the next {st.get('window_days')} days"
    return _r("Calendar", "warn" if errs else "ok", detail + (f", {errs} problem(s)" if errs else ""))


def _vault() -> Row:
    from personal_assistant.sources.notes_vault import NotesVault

    v = NotesVault.from_env()
    if v is None:
        return _r("Notes vault", "ok", "not configured (optional: PA_NOTES_VAULT)")
    st = v.status()
    errs = len(st.get("errors") or [])
    cats = st.get("categories") or {}
    by = ", ".join(f"{c} {n}" for c, n in cats.items()) or "no notes"
    return _r(
        "Notes vault",
        "warn" if errs else "ok",
        f"{st.get('files', 0)} note(s) ({by})" + (f", {errs} problem(s)" if errs else ""),
    )


def _digest(conn: sqlite3.Connection | None) -> Row:
    if conn is None:
        return _r("Daily digest", "ok", "off (no database yet)")
    from personal_assistant.proactive.settings import load_settings

    s = load_settings(conn)
    if not s.digest_enabled:
        return _r("Daily digest", "ok", f"off (budget {s.budget_per_day} per day; `pa proactive digest on`)")
    return _r("Daily digest", "ok", f"on at {s.digest_time}, budget {s.budget_per_day} per day")


def _rituals(conn: sqlite3.Connection | None) -> Row:
    if conn is None:
        return _r("Rituals", "ok", "no database yet")
    from personal_assistant.data.db import LATEST

    have = {
        r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'rit_%'")
    }
    if "rit_decisions" not in have:
        ver = int(conn.execute("PRAGMA user_version").fetchone()[0])
        return _r(
            "Rituals", "warn", f"tables missing (schema {ver} of {LATEST}): start `pa serve` once to migrate"
        )
    from personal_assistant.rituals.service import RitualsService

    n = len(RitualsService(conn).due_today(respect_quiet=False, mark=False))  # a listing: nothing is marked
    return _r(
        "Rituals", "ok", f"ready; bound to the digest, API and advice at `pa serve` start; {n} due today"
    )


def _activitywatch() -> Row:
    from personal_assistant.rituals.activity import doctor_row

    return doctor_row()


def wiring_rows() -> list[Row]:
    from personal_assistant.firstrun.check import doctor_results

    rows: list[Row] = []
    try:
        # informational here: the core doctor already fails on a missing database or a bad model config
        rows.extend(
            {**r, "status": "warn" if r["status"] == "fail" else r["status"]} for r in doctor_results()
        )
    except Exception as e:  # noqa: BLE001 - one broken check never hides the others; the type only
        rows.append(_r("First run: checklist", "warn", f"could not check ({type(e).__name__})"))
    conn: sqlite3.Connection | None = None
    try:
        conn = _ro_conn()
    except sqlite3.Error as e:
        rows.append(_r("Database (read-only)", "warn", f"could not open ({type(e).__name__})"))
    checks: list[tuple[str, Callable[[], Row]]] = [
        ("Plug-ins", _plugins),
        ("Calendar", _calendar),
        ("Notes vault", _vault),
        ("Daily digest", lambda: _digest(conn)),
        ("Rituals", lambda: _rituals(conn)),
        ("ActivityWatch", _activitywatch),
    ]
    for name, fn in checks:
        try:
            rows.append(fn())
        except Exception as e:  # noqa: BLE001
            rows.append(_r(name, "warn", f"could not check ({type(e).__name__})"))
    if conn is not None:
        conn.close()
    return rows


__all__ = ["wiring_rows"]
