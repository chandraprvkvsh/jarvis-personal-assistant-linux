"""Relationship rituals from the user's OWN entries only.

Stored: names or nicknames the user types, important dates, short likes/dislikes, a weekly appreciation the user
writes, if-then reminders that fade, and a self-only log of small connection moments. Everything here is category
`relationship`: withheld from models, never spoken unless `speak_private` is on, and no model tool reads these tables.
Not stored, by design: scores, ratings, moods, sentiment, locations, anything about the other person except the name.
"""

from __future__ import annotations

import re
import sqlite3
import unicodedata
from collections.abc import Callable
from datetime import date, datetime
from typing import Any

from personal_assistant.data.db import audit
from personal_assistant.data.db import now as now_utc
from personal_assistant.rituals.models import RitualError, RitualNotFound, clean_text

MAX_STAGE = 3  # the gap grows to at most cadence x 8, so a reminder gets thinner but never silently stops
DATE_KINDS = ("birthday", "anniversary", "other")
PREF_KINDS = ("likes", "dislikes")
TABLES = ("dates", "prefs", "appreciations", "moments", "ifthen")


def fade_gap(cadence_days: int, successes: int, fade_after: int) -> int:
    """Days between reminders: the full schedule until `fade_after` successes, then doubled after each further block."""
    stage = min(max(successes, 0) // max(fade_after, 1), MAX_STAGE)
    return int(cadence_days * 2**stage)


class Relationships:
    def __init__(
        self, conn: sqlite3.Connection, clock: Callable[[], datetime], today: Callable[[], date]
    ) -> None:
        self.conn, self.clock, self.today = conn, clock, today

    # ---- people (a name or nickname and nothing else)
    def _person_id(self, name: str, create: bool) -> int | None:
        n = clean_text(name, 60, "name")
        r = self.conn.execute("SELECT id FROM rel_people WHERE name=?", (n,)).fetchone()
        if r:
            return int(r["id"])
        if not create:
            return None
        return int(
            self.conn.execute(
                "INSERT INTO rel_people(name,created_utc) VALUES(?,?)", (n, now_utc())
            ).lastrowid
            or 0
        )

    def _opt_person(self, name: str | None) -> int | None:
        return self._person_id(name, True) if name is not None and str(name).strip() != "" else None

    def people(self) -> list[dict[str, Any]]:
        out = []
        for p in self.conn.execute("SELECT * FROM rel_people ORDER BY name COLLATE NOCASE"):
            counts = {
                t: int(
                    self.conn.execute(
                        f"SELECT COUNT(*) FROM rel_{t} WHERE person_id=?", (p["id"],)
                    ).fetchone()[0]
                )
                for t in TABLES
            }
            out.append({"name": p["name"], "counts": counts})
        return out

    # ---- entries
    def add_date(
        self, name: str, kind: str, month: int, day: int, year: int | None = None, label: str = ""
    ) -> int:
        if kind not in DATE_KINDS:
            raise RitualError("kind must be one of: " + ", ".join(DATE_KINDS))
        for v in (month, day):
            if isinstance(v, bool) or not isinstance(v, int):
                raise RitualError("month and day must be whole numbers")
        try:
            date(2000, month, day)  # 2000 is a leap year: Feb 29 is allowed
        except ValueError:
            raise RitualError("that is not a real calendar day") from None
        if year is not None and (
            isinstance(year, bool) or not isinstance(year, int) or not 1900 <= year <= 2100
        ):
            raise RitualError("year must be between 1900 and 2100")
        lab = clean_text(label, 80, "label") if label and label.strip() else ""
        pid = self._person_id(name, True)
        return int(
            self.conn.execute(
                "INSERT INTO rel_dates(person_id,kind,label,month,day,year,created_utc) VALUES(?,?,?,?,?,?,?)",
                (pid, kind, lab, month, day, year, now_utc()),
            ).lastrowid
            or 0
        )

    def add_pref(self, name: str, kind: str, text: str) -> int:
        if kind not in PREF_KINDS:
            raise RitualError("kind must be 'likes' or 'dislikes'")
        body = clean_text(text, 200, "text")
        pid = self._person_id(name, True)
        return int(
            self.conn.execute(
                "INSERT INTO rel_prefs(person_id,kind,text,created_utc) VALUES(?,?,?,?)",
                (pid, kind, body, now_utc()),
            ).lastrowid
            or 0
        )

    def add_appreciation(self, text: str, name: str | None = None) -> int:
        body = clean_text(text, 500, "text")
        pid = self._opt_person(name)
        ws = date.fromordinal(self.today().toordinal() - self.today().weekday()).isoformat()
        return int(
            self.conn.execute(
                "INSERT INTO rel_appreciations(person_id,text,week_start,created_utc) VALUES(?,?,?,?)",
                (pid, body, ws, now_utc()),
            ).lastrowid
            or 0
        )

    def appreciated_this_week(self) -> bool:
        ws = date.fromordinal(self.today().toordinal() - self.today().weekday()).isoformat()
        return (
            self.conn.execute("SELECT 1 FROM rel_appreciations WHERE week_start=?", (ws,)).fetchone()
            is not None
        )

    def log_moment(self, text: str, name: str | None = None) -> int:
        body = clean_text(text, 300, "text")
        pid = self._opt_person(name)
        return int(
            self.conn.execute(
                "INSERT INTO rel_moments(person_id,text,day,created_utc) VALUES(?,?,?,?)",
                (pid, body, self.today().isoformat(), now_utc()),
            ).lastrowid
            or 0
        )

    def add_ifthen(
        self, cue: str, action: str, name: str | None = None, cadence_days: int = 7, fade_after: int = 3
    ) -> int:
        c, a = clean_text(cue, 120, "cue"), clean_text(action, 200, "action")
        for v, lo, hi, field in ((cadence_days, 1, 60, "cadence_days"), (fade_after, 1, 20, "fade_after")):
            if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
                raise RitualError(f"{field} must be a whole number from {lo} to {hi}")
        pid = self._opt_person(name)
        return int(
            self.conn.execute(
                "INSERT INTO rel_ifthen(person_id,cue,action,cadence_days,fade_after,created_utc) VALUES(?,?,?,?,?,?)",
                (pid, c, a, cadence_days, fade_after, now_utc()),
            ).lastrowid
            or 0
        )

    def remove_ifthen(self, rid: int) -> None:
        if self.conn.execute("DELETE FROM rel_ifthen WHERE id=?", (rid,)).rowcount == 0:
            raise RitualNotFound("no reminder with that id")

    # ---- if-then fading
    def due_ifthens(self, today: date) -> list[dict[str, Any]]:
        out = []
        for r in self.conn.execute(
            "SELECT i.*, p.name AS pname FROM rel_ifthen i LEFT JOIN rel_people p ON p.id=i.person_id WHERE i.enabled=1 ORDER BY i.id"
        ):
            last = r["last_surfaced"]
            gap = fade_gap(r["cadence_days"], r["successes"], r["fade_after"])
            if last is None or (today - date.fromisoformat(last)).days >= gap:
                out.append({"id": r["id"], "cue": r["cue"], "action": r["action"], "name": r["pname"]})
        return out

    def surface(self, ids: list[int], today: date) -> None:
        for i in ids:
            self.conn.execute("UPDATE rel_ifthen SET last_surfaced=? WHERE id=?", (today.isoformat(), i))

    def done(self, rid: int, today: date) -> dict[str, Any]:
        cur = self.conn.execute(
            "UPDATE rel_ifthen SET successes=successes+1, last_surfaced=? WHERE id=?",
            (today.isoformat(), rid),
        )
        if cur.rowcount == 0:
            raise RitualNotFound("no reminder with that id")
        r = self.conn.execute("SELECT * FROM rel_ifthen WHERE id=?", (rid,)).fetchone()
        return {
            "id": rid,
            "successes": r["successes"],
            "next_gap_days": fade_gap(r["cadence_days"], r["successes"], r["fade_after"]),
        }

    # ---- dates
    @staticmethod
    def next_occurrence(d: Any, today: date) -> date:
        month, day = int(d["month"]), int(d["day"])
        for year in range(today.year, today.year + 9):
            try:
                cand = date(year, month, day)
            except ValueError:  # Feb 29 in a common year: Feb 28
                cand = date(year, 2, 28)
            if cand >= today:
                return cand
        raise RitualError("no upcoming date")  # unreachable

    def due_dates(self, today: date, lead: int, sent: Callable[[str], bool]) -> list[dict[str, Any]]:
        out = []
        for r in self.conn.execute(
            "SELECT d.*, p.name AS pname FROM rel_dates d JOIN rel_people p ON p.id=d.person_id ORDER BY d.id"
        ):
            occ = self.next_occurrence(r, today)
            delta = (occ - today).days
            if delta > lead:
                continue
            key = f"date:{r['id']}:{occ.isoformat()}:{'0' if delta == 0 else 'lead'}"
            if not sent(key):
                out.append(
                    {"key": key, "name": r["pname"], "kind": r["kind"], "label": r["label"], "days": delta}
                )
        return out

    # ---- owner view and deletion
    def export(self, name: str) -> dict[str, Any]:
        pid = self._person_id(name, False)
        out: dict[str, Any] = {
            "name": clean_text(name, 60, "name"),
            "dates": [],
            "prefs": [],
            "appreciations": [],
            "moments": [],
            "ifthen": [],
        }
        out["evenings"] = self._evenings_naming(name)
        if pid is None:
            return out
        for t in TABLES:
            out[t] = [
                dict(r)
                for r in self.conn.execute(f"SELECT * FROM rel_{t} WHERE person_id=? ORDER BY id", (pid,))
            ]
            for row in out[t]:
                row.pop("person_id", None)
        return out

    def forget_person(self, name: str) -> dict[str, int]:
        """Delete everything that names one person, in one transaction, with secure_delete on:
        - every person row whose name is, or contains as a whole word, the name (and so every entry linked to them);
        - every entry of ANYONE whose text names them: date labels, preferences, appreciations, moments, if-then cues
          and actions;
        - evening-review answers (`rit_evenings`, any category) whose text names them;
        - saved notes in `memories` that name them (any category: quick relationship notes live there), including
          soft-deleted ones, their full-text index entries, and the `message_context` refs that pointed at them.
        Matching is a whole word, case-insensitive, after NFKC and accent folding ("ASHA", "Ásha", fullwidth).
        Returns counts per table; `memories_sealed_unchecked` counts encrypted notes that could not be read."""
        n = clean_text(name, 60, "name")
        target = _fold(n)
        if not target.strip():
            raise RitualError("name must contain letters")
        pat = re.compile(r"(?<!\w)" + re.escape(target) + r"(?!\w)")

        def names_it(v: Any) -> bool:
            return isinstance(v, str) and pat.search(_fold(v)) is not None

        counts = dict.fromkeys(
            ("people", *TABLES, "evenings", "memories", "message_context", "memories_sealed_unchecked"), 0
        )
        old = self.conn.execute("PRAGMA secure_delete").fetchone()[0]
        self.conn.execute("PRAGMA secure_delete=ON")
        try:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                pids = [
                    int(r["id"])
                    for r in self.conn.execute("SELECT id, name FROM rel_people")
                    if names_it(r["name"])
                ]
                for pid in pids:
                    for t in TABLES:
                        counts[t] += int(
                            self.conn.execute(
                                f"SELECT COUNT(*) FROM rel_{t} WHERE person_id=?", (pid,)
                            ).fetchone()[0]
                        )
                    self.conn.execute("DELETE FROM rel_people WHERE id=?", (pid,))  # ON DELETE CASCADE
                    counts["people"] += 1
                for t, cols in _TEXT_COLS:
                    for r in self.conn.execute(f"SELECT * FROM rel_{t}").fetchall():
                        if any(names_it(r[c]) for c in cols):
                            self.conn.execute(f"DELETE FROM rel_{t} WHERE id=?", (r["id"],))
                            counts[t] += 1
                counts["evenings"] += self._forget_evenings(names_it)
                self._forget_memories(names_it, counts)
                audit(
                    self.conn,
                    "user",
                    "rituals.forget_person",
                    outcome="allow",
                    detail={"count": sum(v for k, v in counts.items() if k != "memories_sealed_unchecked")},
                )
                self.conn.execute("COMMIT")
            except Exception:
                self.conn.execute("ROLLBACK")
                raise
            if counts["memories"]:
                for cmd in (
                    "optimize",
                ):  # merge the FTS segments so the deleted tokens are gone from the index too
                    try:
                        self.conn.execute(f"INSERT INTO memories_fts(memories_fts) VALUES('{cmd}')")
                    except sqlite3.Error:
                        pass
        finally:
            self.conn.execute(f"PRAGMA secure_delete={int(old)}")
        try:
            self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except sqlite3.Error:
            pass
        return counts

    def _forget_evenings(self, names_it: Callable[[Any], bool]) -> int:
        """Evening-review answers (rit_evenings, the user's free text, any category) that name the person."""
        try:
            rows = self.conn.execute("SELECT day, question, text FROM rit_evenings").fetchall()
        except sqlite3.Error:
            return 0  # no table in this database
        n = 0
        for r in rows:
            if names_it(r["text"]):
                self.conn.execute(
                    "DELETE FROM rit_evenings WHERE day=? AND question=?", (r["day"], r["question"])
                )
                n += 1
        return n

    def _evenings_naming(self, name: str) -> list[dict[str, Any]]:
        target = _fold(clean_text(name, 60, "name"))
        if not target.strip():
            return []
        pat = re.compile(r"(?<!\w)" + re.escape(target) + r"(?!\w)")
        try:
            rows = self.conn.execute(
                "SELECT day, question, text, category FROM rit_evenings ORDER BY day, question"
            )
            return [dict(r) for r in rows if pat.search(_fold(r["text"])) is not None]
        except sqlite3.Error:
            return []

    def _forget_memories(self, names_it: Callable[[Any], bool], counts: dict[str, int]) -> None:
        try:
            rows = self.conn.execute("SELECT id, text, text_enc FROM memories").fetchall()
        except sqlite3.Error:
            return  # no memories table in this database
        vault = None
        if any(r["text_enc"] is not None for r in rows):
            try:
                from personal_assistant.security import vault as vaultmod

                vault = vaultmod.from_env()
            except Exception:  # noqa: BLE001 - an unusable key: the sealed rows are reported, not guessed
                vault = None
        gone: list[int] = []
        for r in rows:
            text = r["text"]
            if r["text_enc"] is not None:
                try:
                    from personal_assistant.security import vault as vaultmod

                    if vault is None:
                        raise ValueError("locked")
                    text = vault.open(r["text_enc"], vaultmod.memory_aad(r["id"]))
                except Exception:  # noqa: BLE001
                    counts["memories_sealed_unchecked"] += 1
                    continue
            if names_it(text):
                gone.append(int(r["id"]))
        for mid in gone:
            # the AFTER DELETE trigger removes the full-text entry; the row itself is deleted, not soft-deleted
            self.conn.execute("DELETE FROM memories WHERE id=?", (mid,))
            counts["memories"] += 1
            try:
                counts["message_context"] += self.conn.execute(
                    "DELETE FROM message_context WHERE source='memory' AND ref=?", (f"m{mid}",)
                ).rowcount
            except sqlite3.Error:
                pass

    def forget_report(self, name: str) -> dict[str, Any]:
        """`forget_person` plus the plain list of what it cannot reach (shown by the CLI and the API)."""
        counts = self.forget_person(name)
        return {"deleted": counts, "not_covered": not_covered(counts)}


_TEXT_COLS = (
    ("dates", ("label",)),
    ("prefs", ("text",)),
    ("appreciations", ("text",)),
    ("moments", ("text",)),
    ("ifthen", ("cue", "action")),
)


def _fold(text: str) -> str:
    """NFKC, accents removed from Latin/Greek/Cyrillic letters (Indic vowel signs are kept: they change the word),
    casefolded. Applied to both the name and the stored text."""
    t = unicodedata.normalize("NFKD", unicodedata.normalize("NFKC", text))
    out: list[str] = []
    for ch in t:
        if unicodedata.combining(ch) and out and ord(out[-1]) < 0x0590:
            continue
        out.append(ch)
    return unicodedata.normalize("NFC", "".join(out)).casefold()


def not_covered(counts: dict[str, int]) -> str:
    parts = [
        "Not covered: chat history (conversations that mention the name are not searched; delete them from the history"
        " page), backups or exports you made earlier (they still contain it until you delete them), and anything kept"
        " in other apps."
    ]
    sealed = counts.get("memories_sealed_unchecked", 0)
    if sealed:
        parts.append(
            f"{sealed} encrypted saved note{'s' if sealed != 1 else ''} could not be checked because the vault key is"
            " not set; set it and run this again."
        )
    return " ".join(parts)
