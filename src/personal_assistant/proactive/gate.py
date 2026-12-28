"""The stateful side of the budget: how many unsolicited announcements today, kept in the settings table so a restart
neither forgets nor double-counts. One slot is spent per announcement key (a retry of the same item costs nothing)."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from datetime import tzinfo
from typing import Any

from personal_assistant.proactive.policy import Nudge, Priority, Verdict, decide_nudge, local_day
from personal_assistant.proactive.settings import (
    ProactiveSettings,
    load_settings,
    load_state,
    save_state,
)


class ProactiveGate:
    def __init__(self, conn: sqlite3.Connection, clock: Callable[[], float], tz: tzinfo) -> None:
        self.conn, self.clock, self.tz = conn, clock, tz

    def settings(self) -> ProactiveSettings:
        return load_settings(self.conn)

    def _today(self, now: float) -> dict[str, Any]:
        st = load_state(self.conn)
        day = local_day(now, self.tz)
        return st if st["day"] == day else {"day": day, "keys": []}

    def used_today(self, now: float | None = None) -> int:
        return len(self._today(self.clock() if now is None else now)["keys"])

    def admit(self, n: Nudge, *, quiet: bool, now: float | None = None) -> Verdict:
        """Decide one nudge; a delivery of a non-P0 nudge spends one slot of today's budget."""
        t = self.clock() if now is None else now
        st = self._today(t)
        verdict = decide_nudge(
            n, now=t, quiet=quiet, used_today=len(st["keys"]), budget=self.settings().budget_per_day,
            counted=n.key in st["keys"],
        )  # fmt: skip
        if verdict is Verdict.DELIVER and n.priority is not Priority.P0 and n.key not in st["keys"]:
            st["keys"].append(n.key)
            save_state(self.conn, st, int(t))
        return verdict
