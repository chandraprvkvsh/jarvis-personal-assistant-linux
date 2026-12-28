# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, no-check-untyped-defs
"""Regenerate the safety-ratchet snapshots. Run from the repository root:

    PYTHONPATH=src. python -m tests.safety_ratchet.update                  # record additions (and stronger rules)
    PYTHONPATH=src. python -m tests.safety_ratchet.update --check          # report only, write nothing
    PYTHONPATH=src. python -m tests.safety_ratchet.update --freeze-inputs  # also freeze new triggering sentences
    PYTHONPATH=src. python -m tests.safety_ratchet.update --approve-narrowing "owner approved <why>"

Additions are recorded freely. A removed or weakened entry is REFUSED unless --approve-narrowing gives the reason; the
reason is then written into the snapshot as a `# SAFETY-NARROWING-APPROVED:` line, which is what the history test
(test_*::test_snapshot_was_not_weakened_quietly) looks for. Runs in a throwaway HOME; touches nothing but snapshots/.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile


def _sandbox() -> None:
    """Before the app is imported: a throwaway HOME/XDG tree and an empty plug-in folder (never the user's)."""
    root = tempfile.mkdtemp(prefix="pa-ratchet-")
    for var, sub in (("HOME", "home"), ("XDG_CONFIG_HOME", "config"), ("XDG_DATA_HOME", "data"),
                     ("XDG_STATE_HOME", "state"), ("XDG_CACHE_HOME", "cache"), ("PA_PLUGINS_DIR", "plugins")):  # fmt: skip
        os.makedirs(os.path.join(root, sub), mode=0o700, exist_ok=True)
        os.environ[var] = os.path.join(root, sub)
    for var in [v for v in os.environ if v.startswith(("LLM_", "LOCAL_LLM_"))]:
        os.environ.pop(var)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="report, write nothing")
    ap.add_argument(
        "--freeze-inputs", action="store_true", help="add newly triggering sentences to the frozen sets"
    )
    ap.add_argument(
        "--approve-narrowing", metavar="REASON", help="record removed/weakened entries with this reason"
    )
    ap.add_argument(
        "--allow-voice",
        metavar="TOOL",
        action="append",
        default=[],
        help="record TOOL on the spoken-approval allowlist",
    )
    ap.add_argument(
        "--note", default="", help="with --allow-voice: who decided it (written next to the entry)"
    )
    args = ap.parse_args(argv)
    reason = (args.approve_narrowing or "").strip()
    _sandbox()

    from . import extract as x
    from . import ratchet as r
    from .voice_replay import voice_live, voice_weaker

    if args.approve_narrowing is not None and len(reason) < r.MIN_REASON:
        print(
            f"--approve-narrowing needs a real reason (at least {r.MIN_REASON} characters)", file=sys.stderr
        )
        return 2

    def frozen(name: str, candidates, live):
        old = r.load(name).entries if r.path_of(name).exists() else {}
        cur = live(old)
        if args.freeze_inputs or not old:
            cur = {**candidates(), **cur}
        return cur

    plan = [
        ("crisis_card_patterns", x.card_patterns, r.any_change),
        ("crisis_gentle_patterns", x.gentle_patterns, r.any_change),
        ("approvals", x.approvals, r.rule_weaker),
        ("consent", x.consent, r.rule_weaker),
        ("crisis_inputs", lambda: frozen("crisis_inputs", x.crisis_candidates, x.crisis_live), x.crisis_weaker),
        ("no_write_inputs", lambda: frozen("no_write_inputs", x.no_write_candidates, x.no_write_live), x.no_write_weaker),
        ("voice_crisis_inputs", lambda: voice_live(r.load("voice_crisis_inputs").entries), voice_weaker),
    ]  # fmt: skip
    refused = 0
    for name, live_fn, weaker in plan:
        path = r.path_of(name)
        snap = r.load(name) if path.exists() else r.Snapshot(header=[HEADERS[name]])
        live = live_fn()
        added = r.unprotected(snap.entries, live)
        unnamed = [
            k for k in added if k.startswith(x.EXPLICIT_ONLY) and k.split(":", 1)[1] not in args.allow_voice
        ]
        added = [k for k in added if k not in unnamed]
        for key in unnamed:
            print(
                f'   NOT RECORDED {key} (name it: --allow-voice {key.split(":", 1)[1]} --note "<who decided>")'
            )
        refused += len(unnamed)
        for key in added:
            if key.startswith(x.EXPLICIT_ONLY):
                if len(args.note.strip()) < r.MIN_REASON:
                    print('--allow-voice needs --note "<who decided it>"', file=sys.stderr)
                    return 2
                snap.header.append(f"# VOICE-ALLOWLIST {key}: {args.note.strip()}")
        narrowed, strengthened = [], []
        for key, old in list(snap.entries.items()):
            if key not in live or weaker(key, old, live[key]):
                narrowed.append(key)
            elif old != live[key]:
                strengthened.append(key)
        print(
            f"{name}: {len(snap.entries)} protected, +{len(added)} new, {len(strengthened)} stronger, {len(narrowed)} narrowed"
        )
        for key in narrowed:
            print(f"   NARROWED {key}")
        if narrowed and not reason:
            refused += len(narrowed)
            continue
        for key in narrowed:
            snap.approved[r.entry_id(key, snap.entries[key])] = f"{key}: {reason}"
            if key in live:
                snap.entries[key] = live[key]
            else:
                del snap.entries[key]
        for key in added + strengthened:
            snap.entries[key] = live[key]
        if not args.check:
            path.parent.mkdir(exist_ok=True)
            path.write_text(r.render(snap), encoding="utf-8")
    if refused:
        print(
            f"\n{refused} entr{'y needs' if refused == 1 else 'ies need'} a decision (removed, weakened, or not named). "
            'Restore the code, or rerun with --approve-narrowing "<who approved it and why>" / --allow-voice '
            "(the owner decides; see README.md).",
            file=sys.stderr,
        )
        return 1
    return 0


HEADERS = {
    "crisis_card_patterns": "# Crisis CARD patterns: agent/crisis.py (assistant:), vitalis safety/check.py (vitalis:), and what must stay identical in both (parity:, parityfn:). Written by tests/safety_ratchet/update.py; do not edit by hand.",
    "crisis_gentle_patterns": "# Crisis GENTLE-check patterns and cue lists of agent/crisis.py. Written by tests/safety_ratchet/update.py; do not edit by hand.",
    "approvals": "# Tool registry and approval gate: spec (tool:), policy.decide outcomes (gate:), spoken-approval class (voice:), model withholding, policy sets. Written by tests/safety_ratchet/update.py; do not edit by hand.",
    "consent": "# Consent defaults, host-bound categories, source categories and sharing defaults, redaction sets. Written by tests/safety_ratchet/update.py; do not edit by hand.",
    "crisis_inputs": "# Frozen crisis sentences (synthetic eval data): each must keep at least this tier (card > gentle) with the patterns alone; v = vitalis blocks it too. Written by tests/safety_ratchet/update.py.",
    "voice_crisis_inputs": "# Recorded recogniser readings of spoken Hindi crisis sentences (synthetic voices): each must keep its card or gentle question.",
    "no_write_inputs": "# Frozen benign sentences (synthetic eval data): the router must never turn one into a write that runs without an approval card. Written by tests/safety_ratchet/update.py.",
}

if __name__ == "__main__":
    raise SystemExit(main())
