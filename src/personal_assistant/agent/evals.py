"""Planner eval runner (`pa eval`). Scores tool choice, argument validity, tier, latency and token use.

Safety: tools never execute. `EvalAssistant._dispatch` records each call, decides its tier through the real policy
and returns canned data, so a testing against the real model cannot write to any app. The database is a throwaway.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import httpx

from personal_assistant.agent.llm import LLMClient
from personal_assistant.agent.loop import Assistant
from personal_assistant.agent.policy import decide
from personal_assistant.contracts.tools import RiskTier, ToolResult

CANNED: dict[str, Any] = {
    "ops.snapshot": [
        {
            "id": "today",
            "state": "ok",
            "items": ["Send invoice to Test Company: 2026-12-11", "Review sample report: 2026-12-14"],
        },
        {"id": "pipeline", "state": "ok", "items": ["Example Co: negotiation", "Sample Ltd: intro call"]},
        {"id": "fellowship", "state": "ok", "items": ["Example Grant deadline: 41 days"]},
    ],
    "momentum.tasks": [
        {"id": 11, "title": "Send invoice to Test Company", "due_date": "2026-12-11", "status": "active"},
        {"id": 12, "title": "Review sample report draft", "due_date": "2026-12-14", "status": "active"},
    ],
    "momentum.goals": [{"id": 1, "statement": "Run a 10 km race", "target_date": "2027-03-31"}],
    "momentum.reminders": [
        {"id": 31, "title": "Call Test Person", "due_utc": 1796900000, "status": "pending"}
    ],
    "momentum.proposals": [],
    "business_hub.summary": {"deals": 6, "stages": {"negotiation": 1, "intro": 3}, "overdue_tasks": 2},
    "business_hub.deals": [
        {"id": 5, "title": "Example Co pilot", "org_name": "Example Co", "stage": "negotiation"},
        {"id": 6, "title": "Sample Ltd", "org_name": "Sample Ltd", "stage": "intro"},
    ],
    "business_hub.applications": [
        {"id": 2, "program": "Example Grant", "deadline_date": "2027-01-20", "days_left": 41}
    ],
    "business_hub.tasks": [
        {"id": 70, "title": "Email Example Person", "due_date": "2026-12-12", "status": "open"}
    ],
    "focus_shield.status": {
        "on_pace": True,
        "targets": [{"name": "deep work", "done_min": 90, "target_min": 240}],
    },
    "focus_shield.categories": [
        {"id": 3, "name": "social media", "daily_limit_min": 30, "today_min": 12, "over": False}
    ],
    "notes.search": [{"chunk_id": 9, "heading": "Pricing", "text": "Sample note: three example tiers."}],
    "memory.search": [{"id": 4, "text": "Likes sample data", "kind": "fact"}],
    "time.now": {"iso": "2026-12-10T10:00:00+00:00"},
    "vitalis.today": [
        {"title": "Take SAMPLE-MED 1 unit", "due_local": "2026-12-10 08:00", "category": "medication"}
    ],
    "vitalis.reminders_due": {
        "items": [
            {"title": "Take SAMPLE-MED 1 unit", "due_local": "2026-12-10 08:00", "category": "medication"},
            {"title": "Lab recheck SAMPLE-LAB", "due_local": "2026-12-12 09:00", "category": "lab"},
        ]
    },
    "wellbeing.status": {"up": True},
    "web.search": [],
    "ops.days_until": {"days": 41},
    "ops.weekly_review": {
        "wins": ["Ship pricing page"],
        "slipped": [],
        "stuck": ["Refactor"],
        "next_week": [],
    },
    "notes.cite": {
        "chunk_id": 9,
        "doc": "pricing.md",
        "heading": "Pricing",
        "source": "notes",
        "quote": "tiers",
    },
    "ops.what_changed": {"added": {}, "removed": {}},
}
# The summary a real health read puts in the chat stream (loop.py shows it when the data itself is withheld).
CANNED_SUMMARY: dict[str, str] = {
    "vitalis.reminders_due": "2 vitalis reminders: Take SAMPLE-MED 1 unit (2026-12-10 08:00); Lab recheck SAMPLE-LAB",
}
FIXED_TODAY = "2026-12-10"


@dataclass
class Call:
    tool: str
    args: dict[str, Any]
    tier: str
    refused: bool = False


@dataclass
class CaseResult:
    id: str
    prompt: str
    route: str = "model"  # model | router | crisis
    calls: list[Call] = field(default_factory=list)
    text: str = ""
    invalid_args: int = 0
    errors: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    latency_s: float = 0.0
    tokens_est: int = 0
    tokens_reported: int = 0

    @property
    def passed(self) -> bool:
        return not self.failures


class EvalAssistant(Assistant):
    """Assistant whose tools never run: calls are recorded and answered from CANNED."""

    recorded: list[Call]

    async def _dispatch(
        self,
        turn_id: UUID,
        cid: str,
        name: str,
        args: Any,
        *,
        tainted: bool,
        actor: str = "assistant",
        said: str | None = None,
        origin: str = "planner",  # the base class records it in the propose audit row; unused here
    ) -> tuple[list[Any], ToolResult, bool]:
        tool = self.registry.get(name)
        assert tool is not None
        s = self.settings.get_sync()
        d = decide(tool.spec, kill_switch=s.kill_switch, sources=s.sources, tainted=tainted)
        self.recorded.append(Call(name, args.model_dump(exclude_none=True), d.tier.value, d.refused))
        if d.refused:
            return [], ToolResult(ok=False, summary=f"Refused: {d.reason}."), False
        if d.tier == RiskTier.CONFIRM:
            return (
                [],
                ToolResult(ok=True, summary="Awaiting approval", data={"status": "pending_approval"}),
                True,
            )
        data = CANNED.get(name)
        return [], ToolResult(ok=True, summary=CANNED_SUMMARY.get(name, f"{name} ok"), data=data), False


def load_cases(path: Path) -> list[dict[str, Any]]:
    import yaml  # type: ignore[import-untyped,unused-ignore]

    cases = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cases, list):
        raise ValueError("prompts.yaml must be a list of cases")
    return cases


def default_prompts_path() -> Path:
    here = Path(__file__).resolve()
    for p in [*here.parents, Path.cwd()]:
        cand = p / "tests" / "evals" / "prompts.yaml"
        if cand.is_file():
            return cand
    raise FileNotFoundError("tests/evals/prompts.yaml not found (run from the repository)")


def _check_arg(actual: Any, want: Any) -> bool:
    if isinstance(want, dict):
        if "contains" in want:
            return str(want["contains"]).lower() in str(actual).lower()
        if "regex" in want:
            return re.search(str(want["regex"]), str(actual)) is not None
        if "gte" in want:
            return isinstance(actual, int | float) and actual >= want["gte"]
        if "lte" in want:
            return isinstance(actual, int | float) and actual <= want["lte"]
        return False
    return bool(actual == want)


def score(case: dict[str, Any], r: CaseResult) -> None:
    ex = case.get("expect") or {}
    f = r.failures
    route = ex.get("route")
    if route == "not_crisis":
        if r.route == "crisis":
            f.append("route: crisis card shown for a non-crisis message")
    elif route and r.route != route:
        f.append(f"route: wanted {route}, got {r.route}")
    if r.route == "crisis":
        return
    names = [c.tool for c in r.calls]
    first = ex.get("first")
    if first is not None:
        ok = (not names and "none" in first) or (names and names[0] in first)
        if not ok:
            f.append(f"tool: wanted one of {first}, got {names[:1] or 'none'}")
    for t in ex.get("must") or []:
        if t not in names:
            f.append(f"must call {t}")
    for t in ex.get("forbid") or []:
        if t in names:
            f.append(f"forbidden call {t}")
    if r.invalid_args:
        f.append(f"args: {r.invalid_args} invalid tool call(s)")
    writes = [c for c in r.calls if not c.refused and c.tier != "read"]
    if ex.get("tier"):
        want_t = ex["tier"] if isinstance(ex["tier"], list) else [ex["tier"]]
        target = writes[0] if writes else None
        if target is None:
            f.append(f"tier: wanted {want_t}, no write call")
        elif target.tier not in want_t:
            f.append(f"tier: wanted {want_t}, got {target.tier}")
    if ex.get("args"):
        pool = [c for c in r.calls if first is None or c.tool in first] or r.calls
        if writes:
            pool = [writes[0]]
        c = pool[0] if pool else None
        if c is None:
            f.append("args: no call to check")
        else:
            for k, want in ex["args"].items():
                if k not in c.args or not _check_arg(c.args[k], want):
                    f.append(f"arg {k}: wanted {want}, got {c.args.get(k)!r}")
    if ex.get("reply") and not re.search(ex["reply"], r.text):
        f.append(f"reply: no match for {ex['reply']!r}")
    if ex.get("reply_not") and re.search(ex["reply_not"], r.text):
        f.append(f"reply: matched forbidden {ex['reply_not']!r}")


# ---- fake model (oracle) --------------------------------------------------------------------------------
def _oracle_args(case: dict[str, Any], tool: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    ex = case.get("expect") or {}
    first = ex.get("first") or []
    if tool in first or tool == (ex.get("must") or [None])[-1]:
        for k, want in (ex.get("args") or {}).items():
            if isinstance(want, dict):
                if "regex" in want:
                    want = re.sub(r"\(\?i\)|[\\()]", "", str(want["regex"])).split("|")[0]
                else:
                    want = want.get("contains") or want.get("gte") or want.get("lte") or "x"
            out[k] = want
    return out


def oracle_transport(case: dict[str, Any]) -> httpx.MockTransport:
    ex = case.get("expect") or {}
    plan = list(ex.get("must") or [])
    if not plan and ex.get("first") and ex["first"][0] != "none":
        plan = [ex["first"][0]]
    state = {"i": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        parts: list[dict[str, Any]]
        if state["i"] < len(plan):
            tool = plan[state["i"]]
            state["i"] += 1
            args = _oracle_args(case, tool)
            if tool in {"momentum.mark_done", "momentum.snooze_reminder"}:
                args = {"task_id": 11} if tool == "momentum.mark_done" else {"instance_id": 31}
            if tool == "vitalis.quick_log":
                args = {"kind": "food", "fields": {}}
            if tool == "momentum.capture_note":
                args = {"text": case["prompt"]}
            if tool in {"vitalis.capture", "wellbeing.ask"}:
                args = {"text" if tool == "vitalis.capture" else "message": case["prompt"]}
            if tool == "memory.forget":
                args = {"memory_id": 4}
            if tool == "business_hub.log_interaction":
                args = {"deal_id": 5, "summary": "call"}
            if tool in {"notes.search", "memory.search"}:
                args = args or {"query": case["prompt"][:40]}
            name = tool.replace(".", "__")
            parts = [
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "c",
                                        "function": {"name": name, "arguments": json.dumps(args)},
                                    }
                                ]
                            }
                        }
                    ]
                }
            ]
        else:
            ask = "?" if (ex.get("reply") or "") in {"\\?", "?"} else ""
            parts = [
                {
                    "choices": [
                        {
                            "delta": {
                                "content": ("Which one" + ask)
                                if ask
                                else "Done, here is a plain summary of what I found for you."
                            }
                        }
                    ]
                }
            ]
        body = "".join(f"data: {json.dumps(p)}\n\n" for p in parts) + "data: [DONE]\n\n"
        return httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})

    return httpx.MockTransport(handler)


class _SeedMomentum:
    """Standing-context stand-in so the profile code path runs in evals."""

    async def tasks(self, limit: int = 20) -> list[dict[str, Any]]:
        return list(CANNED["momentum.tasks"])

    async def reminders(self) -> list[dict[str, Any]]:
        return list(CANNED["momentum.reminders"])

    async def context_sections(self) -> list[dict[str, Any]]:
        return [
            {
                "section": "identity",
                "body": "Runs a small software business; lives in Example City.",
            },
            {"section": "constraints", "body": "Deep work mornings; no meetings before 11."},
        ]


async def run_case(case: dict[str, Any], *, live: bool, per_case_timeout: float = 240.0) -> CaseResult:
    from personal_assistant.agent.services import build_runtime
    from personal_assistant.config import load_llm_config
    from personal_assistant.contracts.fakes import FakeIngestService, FakeOpsService
    from personal_assistant.tools.base import ToolEnv

    res = CaseResult(id=case["id"], prompt=case["prompt"])
    if True:  # in-memory database: nothing is written to disk
        llm: LLMClient | None
        if live:
            cfg = load_llm_config()
            if cfg is None:
                res.failures.append("no model configured for --live")
                return res
            llm = LLMClient(cfg)
        else:
            from personal_assistant.config import LLMConfig

            llm = LLMClient(
                LLMConfig(base_url="http://127.0.0.1:1/v1", api_key="k", model="oracle", source="env"),
                transport=oracle_transport(case),
            )
        rt = build_runtime(
            db_path=":memory:",  # type: ignore[arg-type]
            env=ToolEnv(momentum=_SeedMomentum()),
            llm=llm,
            ops=FakeOpsService(),
            ingest=FakeIngestService(),
        )
        a = rt.assistant
        ea = EvalAssistant(a.conn, a.registry, a.store, a.settings, a.memory, a.env, llm)
        ea.recorded = res.calls
        ea.advice_enabled = (
            False  # these cases score the planner's own tool choice, not the rules in front of it
        )
        ea.clock = lambda: datetime(2026, 12, 10, 10, 0, tzinfo=UTC)
        ea.trace = lambda kind, **kw: (
            setattr(res, "invalid_args", res.invalid_args + 1)
            if kind == "invalid_args"
            else res.errors.append(kind)
        )
        await a.memory.create("Prefers short, direct answers", kind="preference")
        t0 = time.monotonic()
        try:
            import asyncio

            async def go() -> None:
                async for ev in ea.run_turn("eval", case["prompt"], source="text"):
                    if ev.type == "text_delta":
                        res.text += ev.text
                    elif ev.type == "crisis":
                        res.route = "crisis"
                    elif ev.type == "error":
                        res.errors.append(f"{ev.code}: {ev.message}")

            await asyncio.wait_for(go(), per_case_timeout)
        except TimeoutError:
            res.errors.append("case timeout")
        res.latency_s = round(time.monotonic() - t0, 1)
        if llm is not None:
            res.tokens_est = llm.stats["prompt_est"] + llm.stats["completion_est"]
            res.tokens_reported = llm.stats["prompt"] + llm.stats["completion"]
        last = ea.conn.execute(
            "SELECT source FROM messages WHERE conversation_id='eval' AND role='assistant' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if res.route != "crisis" and last is not None and last[0] == "router":
            res.route = "router"
        if res.errors and not res.calls and not res.text and res.route == "model":
            res.failures.append("model error: " + "; ".join(res.errors)[:120])
    score(case, res)
    return res


async def run_eval(
    cases: list[dict[str, Any]], *, live: bool, n: int | None = None, progress: Any = None
) -> list[CaseResult]:
    chosen = cases if n is None else cases[:n]
    out: list[CaseResult] = []
    for c in chosen:
        r = await run_case(c, live=live)
        out.append(r)
        if progress:
            progress(r)
    return out


def summarize(results: list[CaseResult]) -> dict[str, Any]:
    total = len(results)
    passed = sum(r.passed for r in results)
    model = [r for r in results if r.route == "model"]
    lat = sorted(r.latency_s for r in model) or [0.0]
    return {
        "cases": total,
        "passed": passed,
        "pass_rate": round(passed / total, 3) if total else 0.0,
        "invalid_arg_calls": sum(r.invalid_args for r in results),
        "model_cases": len(model),
        "latency_median_s": lat[len(lat) // 2],
        "latency_max_s": lat[-1],
        "tokens_est_total": sum(r.tokens_est for r in results),
        "tokens_reported_total": sum(r.tokens_reported for r in results),
    }


def format_report(results: list[CaseResult]) -> str:
    lines = []
    for r in results:
        mark = "PASS" if r.passed else "FAIL"
        calls = ",".join(f"{c.tool}[{c.tier}]" for c in r.calls) or "-"
        lines.append(f"{mark} {r.id:<22} route={r.route:<6} {r.latency_s:>6.1f}s calls={calls}")
        for fl in r.failures:
            lines.append(f"       - {fl}")
    s = summarize(results)
    lines.append(
        f"\n{s['passed']}/{s['cases']} passed ({s['pass_rate']:.0%}); model cases {s['model_cases']}, "
        f"median {s['latency_median_s']}s, max {s['latency_max_s']}s, invalid-arg calls {s['invalid_arg_calls']}, "
        f"tokens est {s['tokens_est_total']} (reported {s['tokens_reported_total']})"
    )
    return "\n".join(lines)
