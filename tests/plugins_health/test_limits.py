"""Input policy: only a regular .xml or .csv file, at most 200 MB, nothing else."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest
from tests.plugins_health.helpers import base_rows, csv_text, load_health, write_data

m = load_health()
OK_CSV = csv_text(base_rows())


def _cfg(tmp_path: Path, name: str, data: bytes | str, toml: str = "") -> object:
    f = write_data(tmp_path / "d", {name: data}, toml or f'files = ["{name}"]\n')
    return m.load_config(f)


def test_the_cap_is_200_megabytes() -> None:
    assert m.MAX_BYTES == 200 * 1024 * 1024


def test_file_over_the_cap_is_refused_before_reading(tmp_path: Path) -> None:
    d = tmp_path / "d"
    d.mkdir()
    big = d / "export.xml"
    with open(big, "wb") as f:
        f.truncate(m.MAX_BYTES + 1)  # sparse: nothing is written to disk
    (d / "health.toml").write_text('files = ["export.xml"]\n')
    t0 = time.monotonic()
    with pytest.raises(m.Refusal) as e:
        m.analyze(m.load_config(d))
    assert time.monotonic() - t0 < 2.0
    assert "200 MB" in str(e.value)


def test_small_cap_can_be_lowered_in_tests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(m, "MAX_BYTES", 100)
    cfg = _cfg(tmp_path, "a.csv", OK_CSV)
    with pytest.raises(m.Refusal) as e:
        m.analyze(cfg)
    assert "200 MB" in str(e.value) or "larger" in str(e.value)


def test_a_stream_that_outgrows_the_cap_while_reading_is_stopped() -> None:
    import io

    chunks = list(m._limited(io.BytesIO(b"x" * 50), 100, chunk=10))
    assert b"".join(chunks) == b"x" * 50
    with pytest.raises(m.Refusal):
        list(m._limited(io.BytesIO(b"x" * 500), 100, chunk=10))


@pytest.mark.parametrize(
    "name", ["notes.txt", "export.zip", "export.json", "export", "export.xml.exe", "x.pdf"]
)
def test_other_extensions_are_refused(tmp_path: Path, name: str) -> None:
    f = write_data(tmp_path / "d", {name: OK_CSV}, f'files = ["{name}"]\n')
    with pytest.raises(m.Refusal) as e:
        m.analyze(m.load_config(f))
    assert ".xml" in str(e.value) and ".csv" in str(e.value)


def test_zip_gets_a_helpful_message(tmp_path: Path) -> None:
    f = write_data(tmp_path / "d", {"export.zip": b"PK\x03\x04"}, 'files = ["export.zip"]\n')
    with pytest.raises(m.Refusal) as e:
        m.analyze(m.load_config(f))
    assert "unzip" in str(e.value).lower()


def test_binary_content_named_csv_is_refused(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, "a.csv", b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + b"\x00" * 64)
    with pytest.raises(m.Refusal) as e:
        m.analyze(cfg)
    assert "binary" in str(e.value).lower() or "text" in str(e.value).lower()


def test_text_that_is_not_xml_named_xml_is_refused(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, "export.xml", "just some words\n")
    with pytest.raises(m.Refusal):
        m.analyze(cfg)


def test_symlink_directory_and_fifo_are_refused(tmp_path: Path) -> None:
    d = write_data(tmp_path / "d", {"real.csv": OK_CSV}, 'files = ["link.csv"]\n')
    os.symlink(d / "real.csv", d / "link.csv")
    with pytest.raises(m.Refusal):
        m.analyze(m.load_config(d))
    (d / "dir.csv").mkdir()
    (d / "health.toml").write_text('files = ["dir.csv"]\n')
    with pytest.raises(m.Refusal):
        m.analyze(m.load_config(d))
    os.mkfifo(d / "pipe.csv")
    (d / "health.toml").write_text('files = ["pipe.csv"]\n')
    t0 = time.monotonic()
    with pytest.raises(m.Refusal):
        m.analyze(m.load_config(d))
    assert time.monotonic() - t0 < 2.0  # a FIFO must not hang the plug-in


def test_missing_file_and_missing_setup_explain_themselves(tmp_path: Path) -> None:
    d = tmp_path / "d"
    d.mkdir()
    with pytest.raises(m.Refusal) as e:
        m.load_config(d)
    assert "export.xml" in str(e.value) and "health.toml" in str(e.value)
    (d / "health.toml").write_text('files = ["gone.csv"]\n')
    with pytest.raises(m.Refusal) as e2:
        m.analyze(m.load_config(d))
    assert "not found" in str(e2.value)


@pytest.mark.parametrize(
    "toml",
    [
        'files = ["../x.csv"]',
        'files = ["a.csv", "b.csv", "c.csv", "d.csv", "e.csv"]',
        "files = []",
        'files = "a.csv"',
        'bogus = 1\nfiles = ["a.csv"]',
        'files = ["a.csv"]\ntimezone = "Mars/Base"',
        'files = ["a.csv"]\ndate_format = "ymd2"',
        "files = [",
    ],
)
def test_bad_config_is_refused(tmp_path: Path, toml: str) -> None:
    f = write_data(tmp_path / "d", {"a.csv": OK_CSV}, toml)
    with pytest.raises(m.Refusal):
        m.analyze(m.load_config(f))


def test_default_is_export_xml_without_a_config_file(tmp_path: Path) -> None:
    from tests.plugins_health.helpers import STEPS, TODAY, apple, rec, ts

    d = TODAY.replace(day=20)
    f = write_data(tmp_path / "d", {"export.xml": apple([rec(STEPS, ts(d, 9), ts(d, 10), "10", "count")])})
    assert m.analyze(m.load_config(f)).days["steps"][d] == 10.0
