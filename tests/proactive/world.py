# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
"""End-to-end helpers: the announcer's own fakes (tests/announce/fakes.py) plus a way to feed candidates in."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # assistant/: `tests.` is the canonical name

from tests.announce.fakes import World as _World  # noqa: E402
from tests.announce.fakes import at  # noqa: E402

from personal_assistant.announce import build_announcer  # noqa: E402
from personal_assistant.announce.models import Candidate  # noqa: E402
from personal_assistant.proactive.settings import ProactiveSettings, save_settings  # noqa: E402

__all__ = ["World", "at", "cand"]


def cand(key: str, kind: str = "focus.limit", t: float = 0.0, **kw: Any) -> Candidate:
    base: dict[str, Any] = dict(
        key=key,
        kind=kind,
        importance=2,
        line=f"Heads up {key}.",
        generic_line="Heads up.",
        due_utc=t,
        expires_utc=None,
    )
    base.update(kw)
    return Candidate(**base)


class World(_World):
    def __init__(self, tmp_path: Any, start: float, **kw: Any) -> None:
        super().__init__(tmp_path, start, **kw)
        self.feed: list[Candidate] = []
        self._wrap(self.svc)

    def _wrap(self, svc: Any) -> None:
        real = svc.probe.collect

        async def collect(cfg: Any) -> Any:
            cands, failed = await real(cfg)
            return [*cands, *self.feed], failed

        svc.probe.collect = collect

    def restart(self) -> Any:
        """A new announcer over the same database, as after a service restart."""
        svc = build_announcer(self.rt, self.notifier, sysprobe=self.sys, clock=self.clock)
        svc.clients.clients.append(self.client)  # type: ignore[arg-type]
        self._wrap(svc)
        self.svc = svc
        return svc

    def configure(self, **kw: Any) -> None:
        save_settings(self.rt.conn, ProactiveSettings(**kw), int(self.clock()))
