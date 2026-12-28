"""XML hardening: no entity expansion, no external entities, no network, bounded work. Apple's own export carries a
DOCTYPE with an internal element/attribute DTD (no entities), so that shape must work; any ENTITY must be refused."""

from __future__ import annotations

import socket
import time
from pathlib import Path
from typing import Any

import pytest
from tests.plugins_health.helpers import CANARY, STEPS, TODAY, apple, load_health, rec, ts, write_data

m = load_health()
D = TODAY.replace(day=20)
GOOD = rec(STEPS, ts(D, 9), ts(D, 10), "1234", "count")


def _folder(tmp_path: Path, xml: bytes) -> Path:
    return write_data(tmp_path / "d", {"export.xml": xml})


def _refused(tmp_path: Path, xml: bytes) -> str:
    cfg = m.load_config(_folder(tmp_path, xml))
    with pytest.raises(m.Refusal) as e:
        m.analyze(cfg)
    return str(e.value)


def test_apple_style_internal_dtd_without_entities_is_accepted(tmp_path: Path) -> None:
    rep = m.analyze(m.load_config(_folder(tmp_path, apple([GOOD]))))
    assert rep.days["steps"][D] == 1234.0


def test_no_doctype_at_all_is_accepted(tmp_path: Path) -> None:
    rep = m.analyze(m.load_config(_folder(tmp_path, apple([GOOD], doctype=""))))
    assert rep.days["steps"][D] == 1234.0


def test_billion_laughs_is_refused_fast_and_does_not_expand(tmp_path: Path) -> None:
    ents = '<!ENTITY a0 "lol">' + "".join(
        f'<!ENTITY a{i} "&a{i - 1};&a{i - 1};&a{i - 1};&a{i - 1};&a{i - 1};&a{i - 1};&a{i - 1};&a{i - 1};&a{i - 1};&a{i - 1};">'
        for i in range(1, 10)
    )
    dt = f"<!DOCTYPE HealthData [{ents}]>\n"
    xml = apple([rec(STEPS, ts(D, 9), ts(D, 10), "1&a9;", "count")], doctype=dt)
    t0 = time.monotonic()
    msg = _refused(tmp_path, xml)
    assert time.monotonic() - t0 < 2.0
    assert "entit" in msg.lower() and "lol" not in msg


def test_quadratic_blowup_single_big_entity_is_refused(tmp_path: Path) -> None:
    dt = f'<!DOCTYPE HealthData [<!ENTITY big "{"A" * 50000}">]>\n'
    xml = apple([rec(STEPS, ts(D, 9), ts(D, 10), "1", "count", source="&big;&big;&big;")], doctype=dt)
    assert "entit" in _refused(tmp_path, xml).lower()


def test_external_entity_is_refused_and_file_content_never_read(tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text(CANARY)
    dt = f'<!DOCTYPE HealthData [<!ENTITY xxe SYSTEM "file://{secret}">]>\n'
    xml = apple([rec(STEPS, ts(D, 9), ts(D, 10), "1", "count", source="&xxe;")], doctype=dt)
    msg = _refused(tmp_path, xml)
    assert CANARY not in msg and "entit" in msg.lower()


def test_external_dtd_subset_is_refused_and_no_connection_attempted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*a: Any, **k: Any) -> None:
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket.socket, "connect", boom)
    monkeypatch.setattr(socket, "getaddrinfo", boom)
    dt = '<!DOCTYPE HealthData SYSTEM "http://127.0.0.1:1/evil.dtd">\n'
    assert "dtd" in _refused(tmp_path, apple([GOOD], doctype=dt)).lower()


def test_parameter_entity_is_refused(tmp_path: Path) -> None:
    dt = '<!DOCTYPE HealthData [<!ENTITY % pe "x"> %pe;]>\n'
    assert "entit" in _refused(tmp_path, apple([GOOD], doctype=dt)).lower()


def test_entity_hidden_after_normal_declarations_is_refused(tmp_path: Path) -> None:
    dt = '<!DOCTYPE HealthData [<!ELEMENT Record EMPTY><!ATTLIST Record type CDATA #IMPLIED><!ENTITY e "x">]>\n'
    assert "entit" in _refused(tmp_path, apple([GOOD], doctype=dt)).lower()


def test_undefined_entity_reference_is_a_parse_refusal(tmp_path: Path) -> None:
    xml = apple([rec(STEPS, ts(D, 9), ts(D, 10), "1", "count", source="&nope;")])
    assert "line" in _refused(tmp_path, xml).lower()


def test_truncated_and_garbage_xml_is_refused_with_a_line_number(tmp_path: Path) -> None:
    good = apple([GOOD])
    msg = _refused(tmp_path, good[: len(good) - 40])
    assert "not valid xml" in msg.lower() and "line" in msg.lower()
    assert "<" not in msg


def test_absurd_nesting_is_refused(tmp_path: Path) -> None:
    deep = "<a>" * 500 + "</a>" * 500
    xml = apple([deep])
    assert "nest" in _refused(tmp_path, xml).lower()


def test_xml_that_is_not_health_data_is_refused(tmp_path: Path) -> None:
    assert "HealthData" in _refused(tmp_path, b'<?xml version="1.0"?><note><to>x</to></note>')
