"""Real Services bundle over the assistant database."""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from personal_assistant import llm_host, paths
from personal_assistant.adapters.ops import OpsServiceImpl
from personal_assistant.adapters.web_search import SearxClient
from personal_assistant.agent.actions import ActionLogImpl, ActionStore, ApprovalsImpl
from personal_assistant.agent.briefing import BriefingService
from personal_assistant.agent.llm import LLMClient
from personal_assistant.agent.loop import Assistant
from personal_assistant.agent.routines import RoutineEngine
from personal_assistant.config import ConfigError, load_llm_config
from personal_assistant.contracts.services import Services
from personal_assistant.data import db as dbmod
from personal_assistant.data.embed import SemanticIndex
from personal_assistant.data.ingest import IngestServiceImpl, NotesSearch
from personal_assistant.memory.store import MemoryStore, SettingsStore
from personal_assistant.tools.base import ToolEnv
from personal_assistant.tools.definitions import build_registry

log = logging.getLogger(__name__)


@dataclass
class Runtime:
    conn: sqlite3.Connection
    services: Services
    assistant: Assistant
    settings: SettingsStore
    store: ActionStore
    env: ToolEnv
    semantic: SemanticIndex | None = None
    briefing: BriefingService | None = None
    routines: RoutineEngine | None = None


def build_runtime(
    *,
    db_path: Path | None = None,
    env: ToolEnv | None = None,
    llm_transport: httpx.AsyncBaseTransport | None = None,
    llm: LLMClient | None = None,
    ops: Any = None,
    ingest: Any = None,
    web_transport: httpx.AsyncBaseTransport | None = None,
    notifier: Any = None,
) -> Runtime:
    conn = dbmod.connect(db_path or paths.db_path())
    from personal_assistant.security import vault as vaultmod

    vaultmod.startup_check(
        conn
    )  # wrong or missing key: refuse to start (a VaultError with a one-line message)
    registry = build_registry()
    settings = SettingsStore(conn)
    from personal_assistant.config import set_profile_tz

    try:  # follow-up: the user's About-you zone drives the clock ("" clears a previous runtime's)
        set_profile_tz(settings.get_sync().about.timezone)
    except Exception:  # a settings row that does not load leaves the configured zone
        set_profile_tz("")
    memory = MemoryStore(conn)
    env = env or ToolEnv()
    env.memory = env.memory or memory
    env.settings = env.settings or settings
    semantic = SemanticIndex(conn)
    env.notes = env.notes or NotesSearch(conn, semantic)
    if env.web is None:
        env.web = SearxClient(
            transport=web_transport, url_provider=lambda: settings.get_sync().web_search_url or None
        )
    if env.web_extra is None:
        from personal_assistant.adapters.open_sources import OpenSources

        env.web_extra = OpenSources()
    ingest = ingest or IngestServiceImpl(conn)
    holder: dict[str, Any] = {}
    if ops is None:
        ops = OpsServiceImpl(
            env,
            conn,
            settings,
            lambda: {"model_ok": holder["a"].model_ok(), "last_delay": _fmt_delay(holder["a"].llm)},
        )
    env.ops = env.ops or ops
    store = ActionStore(conn, registry, settings, env)
    if closed := store.fail_interrupted():
        log.warning("%d action(s) were interrupted by the last stop; marked failed, not run again", closed)
    env.approvals = env.approvals or ApprovalsImpl(store)
    model_problem = ""
    if llm is None:
        try:
            cfg = load_llm_config()
        except ConfigError as e:
            # Start anyway, WITHOUT a model: a damaged llm.env made the app exit at start, so the settings
            # page, where the user fixes the model, was unreachable. The refused endpoint is never contacted.
            cfg, model_problem = None, " ".join(str(e).split())[:200]
            log.warning("model settings cannot be used: %s", model_problem)
        llm = LLMClient(cfg, transport=llm_transport) if cfg else None
    llm_host.set_from_url(
        llm.cfg.base_url if llm is not None else None
    )  # host-bound consent (security/consent.py)
    assistant = Assistant(conn, registry, store, settings, memory, env, llm)
    assistant.model_problem = model_problem
    holder["a"] = assistant
    services = Services(
        assistant=assistant,
        approvals=env.approvals,
        actions=ActionLogImpl(store),
        ops=ops,
        memory=memory,
        ingest=ingest,
        settings=settings,
    )
    briefing = BriefingService(env, conn, settings, llm, notifier, lock=assistant._lock)
    routines = RoutineEngine(conn, assistant, settings, notifier)
    store.on_event = routines.fire
    briefing.on_event = routines.fire
    return Runtime(conn, services, assistant, settings, store, env, semantic, briefing, routines)


def _fmt_delay(llm: LLMClient | None) -> str | None:
    if llm is None or llm.last_delay_s is None:
        return None
    return f"last reply {llm.last_delay_s:.0f}s"
