"""Jarvis background services: one catalogue (services.toml), one user unit (jarvis.service), one manager.

Modules: catalogue (load/check services.toml), envfiles (0600 secret env files), preflight (non-interactive /
unencrypted checks), dockerctl (allow-listed docker compose), manager (start order, health, backoff restarts),
daemon (`pa services run`: the loop behind jarvis.service, control socket), unit (renders jarvis.service),
smoke (one real call per service through Jarvis's adapters), cli (`pa services ...`), api (/api/v1/services).
catalogue, envfiles and unit use the standard library only (the installer runs them before a venv exists).
"""
