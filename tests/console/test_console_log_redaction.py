# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""N8: the one-time login token must not reach the access log."""

from __future__ import annotations

import logging
import logging.config

from personal_assistant.security import logredact


def _record(path: str) -> logging.LogRecord:
    return logging.LogRecord(
        "uvicorn.access",
        logging.INFO,
        __file__,
        1,
        '%s - "%s %s HTTP/%s" %d',
        ("127.0.0.1:5", "GET", path, "1.1", 303),
        None,
    )


def test_n8_filter_redacts_t_and_k_in_a_record():
    rec = _record("/auth?t=SECRETTOKEN123&next=/console")
    logredact.TokenRedactFilter().filter(rec)
    out = rec.getMessage()
    # /auth drops its whole query
    assert "SECRETTOKEN123" not in out and "/auth?REDACTED" in out
    rec = _record("/auth?next=/&k=KEYVALUE")
    logredact.TokenRedactFilter().filter(rec)
    assert "KEYVALUE" not in rec.getMessage()
    rec = _record("/elsewhere?t=SECRET2&next=/console")
    logredact.TokenRedactFilter().filter(rec)
    assert "SECRET2" not in rec.getMessage() and "t=REDACTED&next=/console" in rec.getMessage()
    plain = _record("/api/v1/health?x=1")
    logredact.TokenRedactFilter().filter(plain)
    assert "/api/v1/health?x=1" in plain.getMessage()


def test_notes_search_words_are_redacted():
    for path in ("/api/v1/search?q=private+words&limit=5", "/search?limit=5&%71=private+words"):
        rec = _record(path)
        logredact.TokenRedactFilter().filter(rec)
        assert "private" not in rec.getMessage() and "limit=5" in rec.getMessage()


def test_n8_uvicorn_config_applies_the_filter_to_the_real_access_logger(capsys):
    saved = {
        n: (lg.handlers[:], lg.filters[:], lg.propagate)
        for n in ("uvicorn.access", "uvicorn")
        for lg in [logging.getLogger(n)]
    }
    try:
        logging.config.dictConfig(logredact.uvicorn_log_config())
        logging.getLogger("uvicorn.access").info(
            '%s - "%s %s HTTP/%s" %d', "127.0.0.1:5", "GET", "/auth?t=SECRETTOKEN123&next=/", "1.1", 303
        )
        out = capsys.readouterr()
        text = out.out + out.err
        assert "GET /auth?REDACTED" in text and "SECRETTOKEN123" not in text
    finally:
        for n, (h, f, p) in saved.items():
            lg = logging.getLogger(n)
            lg.handlers[:], lg.filters[:], lg.propagate = h, f, p


def test_n8_serve_passes_the_redacting_log_config_to_uvicorn(monkeypatch):
    from personal_assistant import app as app_mod

    seen = {}
    monkeypatch.setattr("uvicorn.run", lambda *a, **k: seen.update(k))
    monkeypatch.setattr(
        app_mod,
        "create_app",
        lambda **k: __import__("types").SimpleNamespace(state=__import__("types").SimpleNamespace()),
    )
    monkeypatch.setattr(app_mod, "install_shutdown_checkpoint", lambda *a, **k: None)
    monkeypatch.setattr("personal_assistant.security.fsperms.tighten_all", lambda: None)
    app_mod.serve(fake=True)
    cfg = seen.get("log_config")
    assert cfg and cfg["handlers"]["access"]["filters"] == ["redact_token"]
