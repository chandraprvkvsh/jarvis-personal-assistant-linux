"""Proactive policy: ONE daily digest, an interruption budget, quiet hours and stale-nudge dropping.

Pure pieces: `policy` (priorities, verdicts), `digest` (build_digest, speak_text), `templates`, `wording`.
Stateful pieces live in the settings table (no migration): `settings`, `gate`. `sources` gathers digest data,
`delivery` turns a digest into one announcer candidate per local day. No module here calls a model.
Submodules are imported by name (this package imports nothing eagerly: announce.service and proactive.digest
would otherwise import each other).
"""
