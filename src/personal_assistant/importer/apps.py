"""What is imported from each old app, and how. Derived from the apps' own migration code (the old standalone schemas are
byte-identical prefixes of the suite's migrations; tests/importer/synth.py holds the hashes).

Why not the suite apps' own `import_data` (planner/vitalis services/export.py)? They restore a JSON export into an EMPTY
database, all or nothing, keeping ids. Jarvis may already hold data, a re-run must not duplicate, and one bad row must
not block thousands of good ones. Their rules are reused here instead: the confirm-gate and decision triggers stay on,
a proposal is inserted as `proposed` and then given its recorded decision (vitalis export.py does the same).
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Reasons are fixed strings: they go into reports.
TELEMETRY = "model-call telemetry: not life data"
AUDIT = "the old app's audit trail: its row ids mean nothing in the suite"
CONFIG = "settings and tokens belong to the suite's own setup (tokens are regenerated, never copied)"
DELIVERY = "delivery history; the suite rebuilds what it needs"
INSTANCES = "pending reminder occurrences: the suite re-creates them from the reminders (copying could re-fire old ones)"
JOBS = "background job queue / cache of the old app"
CONSENT = "consent is given again in the suite, never copied"


@dataclass(frozen=True)
class AppSpec:
    name: str  # the data folder name under $XDG_DATA_HOME
    label: str
    db_name: str = "app.db"
    aliases: tuple[str, ...] = ()
    exclude: dict[str, str] = field(default_factory=dict)
    # (table, column) -> parent table, for links the schema does not declare
    soft_refs: dict[tuple[str, str], str] = field(default_factory=dict)
    # (table, column) -> (type column, {type value: parent table}); other type values: no link
    poly_refs: dict[tuple[str, str], tuple[str, dict[str, str]]] = field(default_factory=dict)
    # links that close a cycle: written NULL first and filled in by a fix-up pass at the end
    deferred: frozenset[tuple[str, str]] = frozenset()
    # table -> statuses a row may be INSERTED with (the suite's start trigger); others go in as 'proposed' then UPDATE
    start_status: dict[str, frozenset[str]] = field(default_factory=dict)
    # columns cleared on import because their meaning depends on context that cannot be checked (never guessed)
    clear: frozenset[tuple[str, str]] = frozenset()
    create_target: bool = (
        False  # the importer may create a missing target database (the assistant: same code base)
    )


_PROPOSED = frozenset({"proposed"})

MOMENTUM = AppSpec(
    name="momentum",
    label="Planner (Momentum)",
    aliases=("planner",),
    exclude={
        "settings": CONFIG,
        "llm_calls": TELEMETRY,
        "audit_log": AUDIT,
        "notifications": DELIVERY,
        "reminder_instances": INSTANCES,
        "balance_consent": CONSENT,
    },
    deferred=frozenset({("proposals", "dedupe_of_task_id")}),
    clear=frozenset({("proposals", "target_id")}),
)

VITALIS = AppSpec(
    name="vitalis",
    label="Health (Vitalis)",
    aliases=("health",),
    exclude={
        "settings": CONFIG,
        "llm_calls": TELEMETRY,
        "audit_log": AUDIT,
        "notifications": DELIVERY,
        "reminder_instances": INSTANCES,
        "profile": "the profile (adult confirmation, region, pregnancy) is set up again in the suite",
        "search_log": "outgoing web-search log of the old app",
    },
    poly_refs={
        ("reminders", "target_id"): (
            "target_table",
            {"medications": "medications", "appointments": "appointments", "habits": "habits"},
        )
    },
    start_status={"proposals": _PROPOSED},
)

BUSINESS_HUB = AppSpec(
    name="business-hub",
    label="Work (Business-hub)",
    aliases=("work", "business_hub"),
    exclude={
        "settings": CONFIG,
        "llm_calls": TELEMETRY,
        "audit_log": AUDIT,
        "jobs": JOBS,
        "api_writes": "idempotency records of the old app's API",
        "robots_cache": JOBS,
    },
    soft_refs={
        ("leads", "run_id"): "research_runs",
        ("leads", "accepted_org_id"): "organisations",
        ("leads", "accepted_deal_id"): "deals",
        ("fetched_pages", "run_id"): "research_runs",
        ("tasks", "change_item_id"): "change_items",
        ("change_items", "note_id"): "notes",
        ("change_items", "task_id"): "tasks",
    },
    poly_refs={
        ("notes", "source_ref_id"): ("source", {"competitor_change": "change_items", "lead": "leads"})
    },
    deferred=frozenset(
        {
            ("leads", "accepted_org_id"),
            ("leads", "accepted_deal_id"),
            ("change_items", "note_id"),
            ("change_items", "task_id"),
        }
    ),
    start_status={
        "leads": frozenset({"candidate", "proposed"}),
        "critiques": _PROPOSED,
        "change_items": _PROPOSED,
    },
)

FOCUS_SHIELD = AppSpec(
    name="focus-shield",
    label="Focus (Focus-shield)",
    aliases=("focus", "focus_shield"),
    exclude={
        "settings": CONFIG,
        "llm_calls": TELEMETRY,
        "audit_log": AUDIT,
        "jobs": JOBS,
        "api_writes": "idempotency records of the old app's API",
        "notifications": DELIVERY,
    },
    start_status={"review_proposals": _PROPOSED},
)

ASSISTANT = AppSpec(
    name="personal-assistant",
    label="Assistant (old personal-assistant)",
    db_name="assistant.db",
    aliases=("assistant", "pa", "personal_assistant"),
    exclude={
        "settings": CONFIG,
        "source_policies": CONSENT,
        "vault_canary": "vault key check of the old install (keys are never copied)",
        "actions": "tool-call history with sealed arguments",
        "audit_log": AUDIT,
        "model_audit": AUDIT,
        "message_citations": "links to note chunks: run `pa ingest` on the folders again",
        "message_context": AUDIT,
        "doc_sources": "note folders: run `pa ingest` on them again",
        "documents": "note index: rebuilt by `pa ingest`",
        "chunks": "note index: rebuilt by `pa ingest`",
        "chunk_vectors": "note index: rebuilt by `pa embed --index`",
        "ops_cache": JOBS,
        "quick_idempotency": JOBS,
        "announcements": DELIVERY,
        "approval_challenges": "one-time approval codes (security tokens)",
        "rit_sent": DELIVERY,
    },
    soft_refs={("memory_suggestions", "source_message_id"): "messages"},
    create_target=True,
)

APPS: tuple[AppSpec, ...] = (MOMENTUM, VITALIS, BUSINESS_HUB, FOCUS_SHIELD, ASSISTANT)
NOT_IMPORTED = {
    "project-wellbeing": "Wellbeing keeps its own data; not part of this import",
    "voicelog": "Voicelog stores everything in the browser (IndexedDB), not on disk",
}
# Our own bookkeeping tables in each target database.
LEDGER_TABLES = ("pa_import_ledger", "pa_import_fixups", "pa_import_runs")


def resolve(names: tuple[str, ...] | None) -> tuple[AppSpec, ...]:
    """The specs for `--only` names (folder names or aliases). Raises ValueError naming an unknown one."""
    if not names:
        return APPS
    out: list[AppSpec] = []
    for raw in names:
        key = raw.strip().lower()
        spec = next((a for a in APPS if key == a.name or key in a.aliases), None)
        if spec is None:
            known = ", ".join(a.name for a in APPS)
            raise ValueError(f"unknown app {raw[:40]!r} (known: {known})")
        if spec not in out:
            out.append(spec)
    return tuple(out)
