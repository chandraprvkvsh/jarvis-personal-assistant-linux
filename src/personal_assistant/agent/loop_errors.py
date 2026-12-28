"""Report a background loop's failures: one log line and one audit row per distinct failure, not one per tick.

Only the exception type and the place are recorded. The message may quote the user's data, so it is left out.
"""

from __future__ import annotations

import logging
import sqlite3
import traceback

from personal_assistant.data.db import audit

log = logging.getLogger("personal_assistant.scheduler")


class LoopErrors:
    def __init__(self, conn: sqlite3.Connection, event: str) -> None:
        self.conn, self.event = conn, event
        self._seen: set[str] = set()
        self._bad = False  # something failed since the last ok()

    def failed(self, exc: Exception, source: str = "loop") -> bool:
        """Report `exc` unless the same failure was already reported since the last clean tick. Never raises."""
        self._bad = True
        frames = traceback.extract_tb(exc.__traceback__)
        where = f"{frames[-1].name}:{frames[-1].lineno}" if frames else "unknown"
        what = f"{type(exc).__name__} at {where}"
        key = f"{source} {what}"
        if key in self._seen:
            return False
        self._seen.add(key)
        log.error("%s failed (%s): %s", self.event, source, what)
        try:
            audit(
                self.conn, "system", self.event, outcome="failed", detail={"source": source, "reason": what}
            )
        except (
            Exception
        ) as audit_exc:  # the database itself may be what failed; the log line above is already out
            log.error("%s: could not write the audit row: %s", self.event, type(audit_exc).__name__)
        return True

    def ok(self) -> None:
        """The tick finished. If nothing failed during it, a failure that comes back later is reported again."""
        if not self._bad:
            self._seen.clear()
        self._bad = False
