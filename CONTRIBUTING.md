# Contributing

Bug reports, tests, documentation and fixes are welcome.

## Set up

You need Linux and Python 3.11 or newer (3.12 is what the installer builds). Node is optional: without it the
JavaScript tests are skipped.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
pip install -c constraints.txt -e '.[dev,vault]'
```

## Before you send a change

```sh
scripts/check.sh             # ruff, mypy, secret scan, tests
scripts/test.sh tests/core   # or only one part
```

- Tests never touch the network, your real Jarvis data or your running apps. Keep it that way: use the fixtures in
  `tests/conftest.py`.
- Keep a change small and focused. For a bug, write the failing test first.
- Use synthetic data only. Never commit keys, `llm.env`, logs, recordings or personal data.
- Safety code only grows. `tests/safety_ratchet/` compares crisis patterns, approval rules and consent defaults with a
  recorded snapshot. Read its README before you change one.
- Never bundle a model file. Add a pinned entry (revision and sha256) to `models.toml`, with its licence.
- Update the README when behaviour, defaults or limits change, and say what you actually ran.
- Security problems: see [SECURITY.md](SECURITY.md#reporting), not a public issue.

By contributing you agree that your work is released under the [MIT licence](LICENSE).
