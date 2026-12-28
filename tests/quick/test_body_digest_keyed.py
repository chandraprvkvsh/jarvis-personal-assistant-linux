# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""The quick-action body digest kept for 24 h is keyed: HMAC-SHA256 with the per-install key, so a copied
database cannot confirm a guessed note ("Asha prefers calls after 6") by hashing it."""

from __future__ import annotations

import hashlib
import hmac
import json

from personal_assistant import llm_host, paths
from personal_assistant.console import quick as q


def test_digest_is_an_hmac_with_the_install_key(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "db_path", lambda: tmp_path / "db" / "assistant.db")
    parsed = {"text": "Asha prefers calls after 6"}
    d = q.body_digest("note", parsed)
    blob = json.dumps({"kind": "note", "p": parsed}, sort_keys=True, ensure_ascii=True, default=str).encode()
    assert d != hashlib.sha256(blob).hexdigest()  # an unkeyed hash is a dictionary lookup away
    assert d == hmac.new(llm_host._hash_key(), blob, hashlib.sha256).hexdigest()
    assert q.body_digest("note", parsed) == d  # stable: same request, same digest


def test_another_install_gets_another_digest(tmp_path, monkeypatch):
    parsed = {"text": "same body"}
    monkeypatch.setattr(paths, "db_path", lambda: tmp_path / "a" / "assistant.db")
    a = q.body_digest("note", parsed)
    monkeypatch.setattr(paths, "db_path", lambda: tmp_path / "b" / "assistant.db")
    assert q.body_digest("note", parsed) != a
