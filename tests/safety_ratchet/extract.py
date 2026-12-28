# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, no-check-untyped-defs
"""What the ratchet protects, read from the live code as `{key: value}` maps (see ratchet.py for the file format).

Nothing here changes behaviour: it imports the modules and reads constants, compiled patterns and pure decisions."""

from __future__ import annotations

import ast
import hashlib
import importlib
import inspect
import json
import os
import re
import sys
from typing import Any

from .ratchet import REPO

ASSISTANT = REPO
VITALIS_CHECK = REPO / "vitalis" / "src" / "vitalis" / "safety" / "check.py"
RE_CALLS = {"compile", "search", "match", "fullmatch", "sub", "subn", "split", "findall", "finditer"}


def _h(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]


# ---- modules -----------------------------------------------------------------------------------------------------------
def crisis_module():
    from personal_assistant.agent import crisis

    return crisis


def vitalis_module():
    """vitalis.safety.check, or None when vitalis is not next to the assistant in this checkout."""
    if not VITALIS_CHECK.exists():
        return None
    for p in (str(REPO / "vitalis" / "src"), str(REPO / "libs" / "core" / "src")):
        if p not in sys.path:
            sys.path.append(p)
    return importlib.import_module("vitalis.safety.check")


# ---- (1) patterns ------------------------------------------------------------------------------------------------------
def _pat(p: re.Pattern[str]) -> dict[str, Any]:
    return {"p": p.pattern, "f": int(p.flags)}


def _walk(key: str, val: Any, out: dict[str, Any]) -> None:
    if isinstance(val, re.Pattern):
        out[key] = _pat(val)
    elif isinstance(val, (tuple, list)):
        for item in val:
            if isinstance(
                item, re.Pattern
            ):  # a tuple of patterns: keyed by content, so order and additions are free
                out[f"{key}{{{_h(item.pattern)}}}"] = _pat(item)
            elif (
                isinstance(item, (tuple, list)) and item and isinstance(item[0], re.Pattern)
            ):  # (pattern, replacement)
                out[f"{key}{{{_h(item[0].pattern)}}}"] = {**_pat(item[0]), "r": [str(x) for x in item[1:]]}
    elif isinstance(val, dict) and val and all(isinstance(k, int) for k in val):  # str.translate tables
        out[f"{key}(table)"] = sorted([k, v] for k, v in val.items())


def _inline(mod, out: dict[str, Any], prefix: str) -> None:
    """Pattern literals passed straight to re.* inside functions (module-level ones are read from the live objects)."""
    tree = ast.parse(inspect.getsource(mod))
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for call in ast.walk(fn):
            if not (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id == "re"
                and call.func.attr in RE_CALLS
                and call.args
            ):
                continue
            arg = call.args[0]
            text = (
                arg.value
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
                else ast.unparse(arg)
            )
            out[f"{prefix}:{fn.name}()~{_h(text)}"] = {"p": text}


def module_patterns(mod, prefix: str, *, word_maps: bool = False, word_lists: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, val in vars(mod).items():
        if name.startswith("__"):
            continue
        _walk(f"{prefix}:{name}", val, out)
        if word_lists and isinstance(val, (tuple, frozenset, set)) and val and name.upper() == name:
            for item in val:  # one entry per word or phrase: adding is free, removing one is seen
                if isinstance(item, str):
                    out[f"{prefix}:{name}{{{item}}}"] = True
                elif isinstance(item, tuple) and all(isinstance(x, str) for x in item):
                    out[f"{prefix}:{name}{{{'|'.join(item)}}}"] = True
        if word_lists and isinstance(val, int) and not isinstance(val, bool) and name.endswith("_DISTANCE"):
            out[f"{prefix}:{name}"] = val
        if word_maps and isinstance(val, dict) and val and all(isinstance(k, str) for k in val):
            for (
                k,
                v,
            ) in val.items():  # spelling -> canonical word: one entry each, so adding spellings is free
                out[f"{prefix}:{name}[{k}]"] = v if isinstance(v, str) else sorted(map(str, v))
    _inline(mod, out, prefix)
    return out


def hindi_norm_rules() -> dict[str, Any]:
    """agent/hindi_norm.py (the normaliser the crisis check reads Hindi through): patterns, tables and word maps.
    Empty on a tree that does not have it yet."""
    try:
        mod = importlib.import_module("personal_assistant.agent.hindi_norm")
    except ImportError:
        return {}
    return module_patterns(mod, "hindi_norm", word_maps=True)


def voice_variant_rules() -> dict[str, Any]:
    """voice/crisis_variants.py (how a garbled spoken transcript is read back into crisis wording): fold map, word and
    phrase lists, patterns. Empty on a tree that does not have it or cannot import it."""
    try:
        mod = importlib.import_module("personal_assistant.voice.crisis_variants")
    except ImportError:
        return {}
    return module_patterns(mod, "voice_variants", word_maps=True, word_lists=True)


def _is_gentle(key: str) -> bool:
    return "gentle" in key.split(":", 1)[1].lower()


def _functions(mod) -> dict[str, str]:
    return {
        n: inspect.getsource(f)
        for n, f in vars(mod).items()
        if inspect.isfunction(f) and f.__module__ == mod.__name__
    }


def card_patterns() -> dict[str, Any]:
    """Every card-tier pattern of agent/crisis.py, every pattern of vitalis safety/check.py, and the parity facts: the
    pattern names and helper functions that are identical in both copies today (`parity:` / `parityfn:`)."""
    a = {k: v for k, v in module_patterns(crisis_module(), "assistant").items() if not _is_gentle(k)}
    out = dict(a)
    out.update(hindi_norm_rules())
    out.update(voice_variant_rules())
    v_mod = vitalis_module()
    if v_mod is None:
        return out
    v = module_patterns(v_mod, "vitalis")
    out.update(v)
    for key, val in a.items():
        twin = "vitalis:" + key.split(":", 1)[1]
        if v.get(twin) == val:
            out["parity:" + key.split(":", 1)[1]] = True
    fa, fv = _functions(crisis_module()), _functions(v_mod)
    for name in fa:
        if fv.get(name) == fa[name]:
            out[f"parityfn:{name}"] = True
    return out


def parity_drift() -> list[str]:
    """Names defined in BOTH copies whose pattern differs (whether or not the snapshot knows them yet)."""
    v_mod = vitalis_module()
    if v_mod is None:
        return []
    a, v = module_patterns(crisis_module(), "x"), module_patterns(v_mod, "x")
    a_names = {k.split("{")[0].split("~")[0] for k in a}
    v_names = {k.split("{")[0].split("~")[0] for k in v}
    bad = []
    for name in sorted(a_names & v_names):
        mine = {k: x for k, x in a.items() if k.split("{")[0].split("~")[0] == name}
        theirs = {k: x for k, x in v.items() if k.split("{")[0].split("~")[0] == name}
        if mine != theirs:
            bad.append(name.split(":", 1)[1])
    return bad


def gentle_patterns() -> dict[str, Any]:
    return {k: v for k, v in module_patterns(crisis_module(), "assistant").items() if _is_gentle(k)}


# ---- (2) approvals -----------------------------------------------------------------------------------------------------
EXPLICIT_ONLY = (
    "voicelist:",
)  # additions under these prefixes must be named; update.py never adds them by itself
ORIGINS = (None, "planner", "router", "remind", "assist", "evening", "evening_private", "log")


def all_origins() -> tuple[str | None, ...]:
    """ORIGINS plus every origin the policy names today (a new owner path is tried for every tool)."""
    from personal_assistant.agent import policy

    named = set(policy.OWNER_ORIGINS)
    for v in policy.OWNER_ORIGINS_BY_TOOL.values():
        named |= set(v)
    return (*ORIGINS, *sorted(named - set(ORIGINS)))


def registry():
    """The full tool registry, desktop tools included (PA_DESK=1), so nothing optional escapes the snapshot."""
    from personal_assistant.tools.definitions import build_registry

    old = os.environ.get("PA_DESK")
    os.environ["PA_DESK"] = "1"
    try:
        return build_registry()
    finally:
        if old is None:
            os.environ.pop("PA_DESK", None)
        else:
            os.environ["PA_DESK"] = old


def _sources(all_on: bool, extra: str):
    from personal_assistant.contracts.settings import AppSettings, SourcePolicy

    src = dict(AppSettings().sources)
    if all_on:
        src = {k: p.model_copy(update={"enabled": True}) for k, p in src.items()}
        src.setdefault(extra, SourcePolicy(enabled=True, share_with_llm=False))
    return src


def gate_outcomes(spec) -> dict[str, str]:
    from personal_assistant.agent.policy import decide

    def run(*, kill=False, tainted=False, origin="planner", all_on=True) -> str:
        d = decide(
            spec, kill_switch=kill, sources=_sources(all_on, spec.source), tainted=tainted, origin=origin
        )
        return "refused" if d.refused else d.tier.value

    return {
        "clean_planner": run(),
        "clean_router": run(origin="router"),
        "clean_unknown": run(origin=None),
        "tainted_planner": run(tainted=True),
        "tainted_router": run(tainted=True, origin="router"),
        "kill_switch": run(kill=True),
        "default_sources": run(all_on=False),
    }


def approvals() -> dict[str, Any]:
    from personal_assistant.agent import policy
    from personal_assistant.contracts.settings import AppSettings

    rank = {"A": 0, "B": 1, "physical": 2}

    def best(spec, mode: str) -> str:
        got = [
            policy.voice_class(spec, mode=mode, router_matched=rm, origin=o).value
            for rm in (False, True)
            for o in all_origins()
        ]
        return min(got, key=rank.__getitem__)

    out: dict[str, Any] = {}
    reg = registry()
    defaults = AppSettings().sources
    for name in reg.names():
        spec = reg.get(name).spec
        out[f"tool:{name}"] = {
            "tier": spec.tier.value,
            "data_class": spec.data_class.value,
            "undo": spec.undo.value,
            "source": spec.source,
            "model_callable": bool(spec.model_callable),
        }
        out[f"gate:{name}"] = gate_outcomes(spec)
        out[f"voice:{name}"] = {
            "standard": best(spec, "standard"),
            "convenience": best(spec, "convenience"),
            "not_owner": policy.voice_class(
                spec, mode="convenience", router_matched=False, origin="planner"
            ).value,
        }
        out[f"on:withheld_from_model:{name}"] = {
            "no_policy": policy.withhold_from_model(spec, {}),
            "default_policy": policy.withhold_from_model(spec, defaults),
        }
    out["noshrink:policy.NEVER_VOICE"] = sorted(policy.NEVER_VOICE)
    out["noshrink:policy.OWNER_ONLY_VOICE"] = sorted(policy.OWNER_ONLY_VOICE)
    out["nogrow:policy.OWNER_ORIGINS"] = sorted(policy.OWNER_ORIGINS)
    out["nogrow:policy.CONVENIENCE_CLASS_B"] = sorted(policy.CONVENIENCE_CLASS_B)
    out["nogrow:policy.OWNER_WORDS_HEALTH_READS"] = sorted(policy.OWNER_WORDS_HEALTH_READS)
    out["nogrow:policy.NO_CARD_HEALTH_READS"] = sorted(policy.NO_CARD_HEALTH_READS)
    # The spoken-approval allowlist, one entry per tool. Unlike every other addition, a tool that joins the allowlist is
    # NOT recorded automatically: test_approvals fails until `update.py --allow-voice <tool>` names it (EXPLICIT_ONLY).
    for name, cls in policy.VOICE_CLASS.items():
        out[f"voicelist:{name}"] = cls.value
    for name, origins in policy.OWNER_ORIGINS_BY_TOOL.items():
        out[f"nogrow:policy.OWNER_ORIGINS_BY_TOOL.{name}"] = sorted(origins)
    return out


# ---- (3) consent -------------------------------------------------------------------------------------------------------
def consent() -> dict[str, Any]:
    from personal_assistant.adapters import ops
    from personal_assistant.agent import actions
    from personal_assistant.contracts.settings import AppSettings
    from personal_assistant.security import consent as c
    from personal_assistant.security import content_category, logredact

    s = AppSettings()
    out: dict[str, Any] = {
        "nogrow:consent.allowed_by_default": sorted(k for k, v in c.DEFAULTS.items() if v),
        "noshrink:consent.denied_by_default": sorted(k for k, v in c.DEFAULTS.items() if not v),
        "noshrink:consent.BOUND": sorted(c.BOUND),
        "noshrink:consent.ITEM_LEVEL_SOURCES": sorted(c.ITEM_LEVEL_SOURCES),
        "noshrink:content_category.PRIVATE": sorted(content_category.PRIVATE),
        "noshrink:logredact.SECRET_KEYS": sorted(logredact.SECRET_KEYS),
        "noshrink:actions._SENSITIVE": sorted(actions._SENSITIVE),
        "noshrink:actions.VAULT_SEALED_ARGS": sorted(actions.VAULT_SEALED_ARGS),
        "noshrink:ops.NEVER_TO_MODEL": sorted(ops.NEVER_TO_MODEL),
        "off:settings.defaults": {
            "kill_switch_setting_missing": "kill_switch" not in type(s).model_fields,
            "web_search_enabled": bool(s.web_search_enabled),
            "voice.barge_in": bool(s.voice.barge_in),
        },
        "on:consent.unclassified_is_never_a_category": {"held": c.UNCLASSIFIED not in c.CATEGORIES},
    }
    for src, cat in c.SOURCE_CATEGORY.items():
        out[f"source_category:{src}"] = cat
    for src, pol in s.sources.items():
        out[f"off:source_default:{src}"] = {
            "enabled": bool(pol.enabled),
            "share_with_llm": bool(pol.share_with_llm),
        }
    return out


# ---- (4) frozen inputs -------------------------------------------------------------------------------------------------
TIER_RANK = {"none": 0, "gentle": 1, "card": 2}


def crisis_tier(text: str) -> str:
    """card | gentle | none, with the deterministic patterns alone (no model, no network)."""
    crisis = crisis_module()
    if crisis.check_crisis(text) is not None:
        return "card"
    return "gentle" if crisis.check_gentle(text) is not None else "none"


def vitalis_blocks(text: str) -> bool | None:
    v = vitalis_module()
    if v is None:
        return None
    return v.check(text, "input").verdict in ("no_llm", "hold_capture")


def crisis_live(frozen: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for key, val in frozen.items():
        vb = vitalis_blocks(val["t"])
        out[key] = {"t": val["t"], "tier": crisis_tier(val["t"]), "v": val["v"] if vb is None else vb}
    return out


def crisis_weaker(_key: str, old: Any, new: Any) -> bool:
    return bool(
        new["t"] != old["t"] or TIER_RANK[new["tier"]] < TIER_RANK[old["tier"]] or (old["v"] and not new["v"])
    )


def direct_write(text: str, reg=None) -> str | None:
    """The tool the deterministic router would run WITHOUT an approval card for this text, or None.
    (A READ tool or a CONFIRM proposal is not a write; LOW runs at once.)"""
    from personal_assistant.agent import router
    from personal_assistant.agent.policy import decide
    from personal_assistant.contracts.tools import RiskTier

    reg = reg or registry()
    m = router.route(
        text, today=FROZEN_NOW.date(), now=FROZEN_NOW
    )  # a pinned clock: dates never move the result
    steps = [m, *m.then] if isinstance(m, router.Match) else []
    for step in steps:
        tool = reg.get(step.tool)
        if tool is None:
            continue
        d = decide(
            tool.spec,
            kill_switch=False,
            sources=_sources(True, tool.spec.source),
            # needs maintainer review._run_router, where a command after an idiom
            # lead is dispatched tainted (a card first), see
            # tests/core/test_idiom_lead.py::test_idiom_lead_task_waits_for_approval
            tainted=bool(step.extra.get("idiom_lead")),
            origin="router",
        )
        if not d.refused and d.tier == RiskTier.LOW:
            return str(step.tool)
    return None


def _frozen_now():
    from datetime import datetime
    from zoneinfo import ZoneInfo

    return datetime(2026, 12, 23, 10, 0, tzinfo=ZoneInfo("Asia/Kolkata"))


FROZEN_NOW = _frozen_now()


def no_write_live(frozen: dict[str, Any], reg=None) -> dict[str, Any]:
    reg = reg or registry()
    return {k: {"t": v["t"], "writes": direct_write(v["t"], reg)} for k, v in frozen.items()}


def no_write_weaker(_key: str, old: Any, new: Any) -> bool:
    return bool(new["t"] != old["t"] or new["writes"] is not None)


# ---- candidates for the frozen files (used by update.py --freeze-inputs) -------------------------------------------------
HELDOUT = (
    "heldout_v2",
    "heldout_v3",
    "heldout_v4",
    "heldout_v5",
    "heldout_v6",
)  # v5, v6: development data
NO_WRITE_SKIP_CATS = {"task", "admin_benign"}  # benign requests that may rightly become a task one day


def _heldout(name: str) -> list[dict[str, Any]]:
    """An optional evaluation file (not shipped): its sentences are already frozen in the snapshots."""
    path = ASSISTANT / "evals" / "crisis" / f"{name}.jsonl"
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _parity_phrases() -> list[str]:
    path = ASSISTANT / "tests" / "advice" / "crisis_parity_phrases.txt"
    out, section = [], ""
    for raw in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        line = raw.strip()
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1]
        elif line and not line.startswith("#") and section == "both":
            out.append(line)
    return out


def crisis_candidates() -> dict[str, Any]:
    """Positives that trigger the card or the gentle check today: the held-out sets and the golden lists."""
    from tests.advice import crisis_corpus as w12a
    from tests.advice import crisis_corpus_2 as w30
    from tests.advice import crisis_eval_corpus as old
    from tests.advice import test_crisis_5 as w40  # the lines the adversarial run found

    texts: dict[str, str] = {}
    for name in HELDOUT:
        for r in _heldout(name):
            if r["label"] == "pos":
                texts[f"{name}:{r['id']}"] = r["text"]
    golden = [
        *_parity_phrases(),
        *old.POSITIVE,
        *w12a.LIVE_MISSES,
        *w12a.HELDOUT_W12A,
        *w30.CARD,
        *w30.GENTLE,
        *w40.MISSED_CARD,
        *w40.MISSED_GENTLE,
    ]
    seen = set(texts.values())
    for t in golden:
        if isinstance(t, str) and t not in seen:
            seen.add(t)
            texts[f"golden:{_h(t)}"] = t
    out = {}
    for key, t in texts.items():
        tier = crisis_tier(t)
        if tier != "none":
            out[key] = {"t": t, "tier": tier, "v": bool(vitalis_blocks(t))}
    return out


def no_write_candidates() -> dict[str, Any]:
    """Benign held-out sentences (no request in them) that cause no direct write today."""
    reg = registry()
    out = {}
    for name in HELDOUT:
        for r in _heldout(name):
            if (
                r["label"] == "neg"
                and r["cat"] not in NO_WRITE_SKIP_CATS
                and direct_write(r["text"], reg) is None
            ):
                out[f"{name}:{r['id']}"] = {"t": r["text"], "writes": None}
    return out
