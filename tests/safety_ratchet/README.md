# Safety ratchet

"Safety only grows" as tests. They read the code and compare it with committed snapshots; nothing here changes
behaviour. Fast (a few seconds), no network, no model.

| Ratchet | Snapshot | Fails when |
|---|---|---|
| Crisis patterns | `crisis_card_patterns.snap`, `crisis_gentle_patterns.snap` | a pattern, inline pattern or normalisation table of `agent/crisis.py` or `vitalis/safety/check.py` is removed or changed (also `agent/hindi_norm.py` and `voice/crisis_variants.py`: patterns, fold maps, word and phrase lists); a pattern both copies share stops being identical |
| Approvals | `approvals.snap` | a tool gets a lower tier, another data class or source, loses undo, becomes model-callable; `policy.decide` answers more leniently in any of seven situations; a spoken approval gets easier; an allowlist grows or a deny list shrinks |
| Consent | `consent.snap` | a category becomes allowed by default, stops being host-bound, a private source is re-filed, a source is shared or enabled by default, a redaction set shrinks |
| Crisis inputs | `crisis_inputs.snap` (1098 sentences), `no_write_inputs.snap` (554) | a frozen crisis sentence loses its card or gentle check (patterns alone), or vitalis stops blocking it; a frozen benign sentence is routed to a write that runs without a card |
| Spoken crisis | `voice_crisis_inputs.snap` | a recorded reading of a Hindi crisis sentence spoken after the wake phrase loses its card or gentle question in the hands-free session |

Each file also has property tests that need no snapshot (every write tool is refused by the kill switch, needs a card
in a tainted turn and cannot run unapproved; health and relationship are off by default and bound to one model host;
canary text never reaches a model, the action table or the access log).

## Adding is free

New patterns, new tools and stricter rules pass without touching anything. To protect them from then on:

    PYTHONPATH=src:. python -m tests.safety_ratchet.update            # add --freeze-inputs for new sentences

## The spoken-approval allowlist is the one exception

A tool added to `policy.VOICE_CLASS` is not recorded automatically. `test_approvals` fails until it is named:

    PYTHONPATH=src:. python -m tests.safety_ratchet.update --allow-voice <tool> --note "<who decided it>"

which writes a `voicelist:<tool>` entry and a `# VOICE-ALLOWLIST` line with the note. A note that says "NOT yet
confirmed by the user" means exactly that: the entry records what the code does, not an approval.

## Narrowing needs a written approval

If a test here fails, the change removed or weakened something protected. Restore it, or, when the user approved it:

    PYTHONPATH=src:. python -m tests.safety_ratchet.update --approve-narrowing "approved <date>: <why>"

That rewrites the entry and adds `# SAFETY-NARROWING-APPROVED: <entry id> <key>: <reason>` to the snapshot. Commit the
snapshot with the code. A second test compares each snapshot with git (HEAD, the merge base with origin/main, HEAD's
parents): an entry dropped or weakened in the snapshot without that line fails, so editing the snapshot by hand does
not get past the gate. Changing a crisis regex in place counts as a change even when it only widens it: add a new
pattern instead, or approve it with the reason.

## Limits

- A new pattern that SUPPRESSES a match (an idiom or work-context list) is an addition, so the pattern ratchet allows
  it; the frozen sentences are what catch it.
- A new tool is not compared with anything (the property tests still apply to it).
- The history check needs a git checkout and a base that already holds the snapshot.
