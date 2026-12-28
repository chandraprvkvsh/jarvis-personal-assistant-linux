"""Idempotency for Planner Balance copies.

The Planner's `/balance/log` form has no Idempotency-Key: a copy whose reply was lost (timeout, dropped connection)
may or may not be saved, and posting again could add the same deep-work hours twice. So every copy is recorded here
BEFORE it is posted, with the newest `balance_log` row id seen at that moment:

- `done` -> never posted again (the recorded Planner id is reused);
- `posting` (an earlier attempt ended without a known outcome) -> the Planner database is read (read-only, ids and the
  matching kind/date/minutes only) for a row newer than the recorded id: found = done; not found = post again; the
  database unreadable = not posted again (the copy is marked "unclear" for the user to check in the Planner).

The ledger is a small JSON file in the assistant's state directory (0600, atomic replace, newest 2000 keys).
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

__all__ = ["BalanceLedger", "VitalisLedger", "planner_rows_after"]

MAX_KEYS = 2000


def _path(name: str) -> Path:
    from personal_assistant import paths

    return Path(paths.state_dir()) / "daybook" / name


class BalanceLedger:
    FILE = "balance_ledger.json"

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or _path(self.FILE)

    def _load(self) -> dict[str, dict[str, Any]]:
        try:
            data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _save(self, data: dict[str, dict[str, Any]]) -> None:
        if len(data) > MAX_KEYS:
            keep = sorted(data.items(), key=lambda kv: float(kv[1].get("ts", 0)))[-MAX_KEYS:]
            data = dict(keep)
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".ledger-")
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w") as fh:
                json.dump(data, fh)
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def get(self, key: str) -> dict[str, Any] | None:
        return self._load().get(key)

    def posting(self, key: str, max_id: int | None) -> None:
        data = self._load()
        data[key] = {"state": "posting", "max_id": max_id, "ts": time.time()}
        self._save(data)

    def done(self, key: str, ref: str, *, held: bool = False) -> None:
        data = self._load()
        data[key] = {"state": "done", "ref": ref, "ts": time.time()}
        if held:  # Vitalis showed a safety card for it: a repeated delivery must report that again
            data[key]["held"] = True
        self._save(data)

    def forget(self, key: str) -> None:
        """A definite refusal (the Planner answered and did not save): a later attempt may post again."""
        data = self._load()
        if data.pop(key, None) is not None:
            self._save(data)


class VitalisLedger(BalanceLedger):
    """The same record for Vitalis' `/log/*` forms (`max_id`: the newest row id of the form's table)."""

    FILE = "vitalis_ledger.json"


def planner_rows_after(
    cfg: Any, after_id: int | None, kind: str, day: str, minutes: int | None
) -> str | None | bool:
    """The id (str) of a matching balance_log row newer than `after_id`; None when there is none; False when the
    Planner database cannot be read. Read-only; reads ids, kind, date and minutes only."""
    from personal_assistant.adapters.sqlite_ro import SourceDb, Unavailable, open_ro

    try:
        db = SourceDb(open_ro(cfg.db), {"balance_log": frozenset({"id", "kind", "local_date", "minutes"})})
    except (Unavailable, Exception):  # noqa: BLE001 - unreadable is an answer here
        return False
    try:
        db.require("balance_log", {"id", "kind", "local_date", "minutes"})
        rows = db.rows(
            "SELECT id, minutes FROM balance_log WHERE id > ? AND kind = ? AND local_date = ? ORDER BY id",
            (int(after_id or 0), kind, day),
        )
    except Exception:  # noqa: BLE001
        return False
    finally:
        db.close()
    for r in rows:
        if minutes is None or r["minutes"] == minutes:
            return str(r["id"])
    return None


def max_planner_id(cfg: Any) -> int | None:
    from personal_assistant.adapters.sqlite_ro import SourceDb, Unavailable, open_ro

    try:
        db = SourceDb(open_ro(cfg.db), {"balance_log": frozenset({"id"})})
    except (Unavailable, Exception):  # noqa: BLE001
        return None
    try:
        return int(db.rows("SELECT COALESCE(MAX(id),0) AS n FROM balance_log")[0]["n"])
    except Exception:  # noqa: BLE001
        return None
    finally:
        db.close()
