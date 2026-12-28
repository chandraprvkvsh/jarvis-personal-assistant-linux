"""User profile for the planner prompt: pinned memories plus momentum's standing context (read-only SQLite).

Only built when the momentum source is enabled and share_with_llm is on. Text is the user's own writing, so it is
wrapped as DATA (never an instruction), and since other programs can write that database too, a render that shows any of
its text taints the turn (`shown_text`). Cached briefly; failures are silent.
"""

from __future__ import annotations

import time
from typing import Any

from personal_assistant.memory.model_view import PRIVATE, PRIVATE_REASON, count_line
from personal_assistant.security import model_audit
from personal_assistant.security.consent import PLACEHOLDER, ConsentStore, profile_section_category
from personal_assistant.security.injection import wrap_data

SECTIONS = ("identity", "ambitions", "constraints", "routines", "commitments", "values", "energy")
PER_SECTION_CHARS = 350
TOTAL_CHARS = 1400
CACHE_S = 120.0


class ProfileBuilder:
    def __init__(self, env: Any, settings: Any, clock: Any = time.monotonic) -> None:
        self.env, self.settings, self.clock = env, settings, clock
        self.shown_text = False  # did the last render put a section's own words in front of the model?
        self._cache: tuple[float, list[tuple[str, str]]] | None = None

    async def sections(self) -> list[tuple[str, str]]:
        s = self.settings.get_sync()
        pol = s.sources.get("momentum")
        mom = getattr(self.env, "momentum", None)
        if mom is None or pol is None or not pol.enabled or not pol.share_with_llm:
            return []
        if self._cache and self.clock() - self._cache[0] < CACHE_S:
            return self._cache[1]
        try:
            rows = await mom.context_sections()
        except Exception:
            rows = []
        by = {r["section"]: str(r["body"]) for r in rows}
        out: list[tuple[str, str]] = []
        used = 0
        for name in SECTIONS:
            body = " ".join(by.get(name, "").split())[:PER_SECTION_CHARS]
            if not body or used + len(body) > TOTAL_CHARS:
                continue
            used += len(body)
            out.append((name, body))
        self._cache = (self.clock(), out)
        return out

    async def render(self, nonce: str) -> str:
        self.shown_text = False
        secs = await self.sections()
        if not secs:
            return ""
        shown = False
        consent = ConsentStore(
            self.settings.conn
        ).get_all()  # checked on every render: the cache holds text, not consent
        lines = []
        for n, b in secs:
            cat = profile_section_category(n)
            ok = consent.get(cat, False)
            if ok and cat in PRIVATE:  # health (energy): counts only even with consent, as on the advice path
                model_audit.record("profile", n, cat, included=False, reason=PRIVATE_REASON)
                lines.append(wrap_data(f"{n}: {count_line(cat, 1)}", f"profile:{n}", nonce))
                continue
            model_audit.record("profile", n, cat, included=ok, reason="" if ok else "consent")
            shown = shown or ok
            lines.append(wrap_data(f"{n}: {b if ok else PLACEHOLDER}", f"profile:{n}", nonce))
        self.shown_text = shown
        return "\n".join(lines)
