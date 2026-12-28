"""Static guarantees (AST) and privacy: no network/process/write modules, no XML library with entity support,
no crisis logic here, and a canary in every free-text field never reaches any output."""

from __future__ import annotations

import ast
import re
from datetime import date
from pathlib import Path
from typing import Any

from tests.plugins_health.helpers import (
    CANARY,
    HEALTH_DIR,
    MASS,
    RHR,
    SLEEP,
    STEPS,
    TODAY,
    apple,
    csv_text,
    load_health,
    rec,
    ts,
    workout,
    write_data,
)

m = load_health()
SRC = (HEALTH_DIR / "main.py").read_text()
TREE = ast.parse(SRC)
BANNED_MODULES = {
    "socket", "ssl", "http", "urllib", "ftplib", "smtplib", "xmlrpc", "subprocess", "multiprocessing",
    "asyncio", "sqlite3", "shutil", "tempfile", "pickle", "marshal", "ctypes", "importlib", "requests",
    "httpx", "defusedxml", "lxml", "webbrowser", "signal", "pty", "glob", "fileinput", "zipfile", "tarfile",
    "gzip", "bz2", "lzma", "logging", "sched", "selectors", "select",
}  # fmt: skip


def _imports() -> set[str]:
    out: set[str] = set()
    for n in ast.walk(TREE):
        if isinstance(n, ast.Import):
            out |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module:
            out.add(n.module)
    return out


def test_standard_library_only_and_no_network_process_or_storage_modules() -> None:
    mods = _imports()
    assert not {x.split(".")[0] for x in mods} & BANNED_MODULES
    assert not any(x.startswith(("xml.etree", "xml.dom", "xml.sax", "xml.parsers.expat.")) for x in mods)
    assert "xml.parsers.expat" in mods or "xml.parsers" in mods  # hand-hardened expat, not a tree builder
    import sys

    std = sys.stdlib_module_names
    assert all(x.split(".")[0] in std for x in mods - {"__future__"})


def test_no_writes_no_builtin_open_no_dangerous_calls() -> None:
    names = {n.id for n in ast.walk(TREE) if isinstance(n, ast.Name)}
    attrs = {n.attr for n in ast.walk(TREE) if isinstance(n, ast.Attribute)}
    assert "open" not in names and "eval" not in names and "exec" not in names and "compile" not in names
    assert not attrs & {
        "write_text", "write_bytes", "unlink", "remove", "rename", "mkdir", "makedirs", "rmdir",
        "chmod", "O_WRONLY", "O_RDWR", "O_CREAT", "O_TRUNC", "O_APPEND", "system", "popen", "fork", "exec",
        "spawn", "connect", "urlopen",
    }  # fmt: skip
    for n in ast.walk(TREE):  # sys.stdout.write is the only .write allowed
        if isinstance(n, ast.Attribute) and n.attr == "write":
            assert ast.unparse(n.value) in {"sys.stdout", "sys.stderr"}


def test_no_crisis_logic_here() -> None:
    assert not re.search(r"(?i)crisis|suicid|self.?harm|overdose|hotline|emergency", SRC)
    assert not re.search(
        r"(?i)crisis|suicid|self.?harm|overdose|hotline", (HEALTH_DIR / "plugin.toml").read_text()
    )


def test_entity_handling_is_explicit_in_the_source() -> None:
    assert "EntityDeclHandler" in SRC and "ExternalEntityRefHandler" in SRC
    assert "SetParamEntityParsing" in SRC and "XML_PARAM_ENTITY_PARSING_NEVER" in SRC


def test_plugin_folder_has_exactly_the_expected_files() -> None:
    assert sorted(p.name for p in HEALTH_DIR.iterdir() if p.name != "__pycache__") == [
        "main.py",
        "plugin.toml",
    ]
    assert not (HEALTH_DIR / "__pycache__").exists()


def test_tool_descriptions_match_the_manifest() -> None:
    import tomllib

    toml = tomllib.loads((HEALTH_DIR / "plugin.toml").read_text())
    assert {t["name"]: t["description"] for t in toml["tools"]} == m.TOOLS


# --------------------------------------------------------------------------- canary
def _xml_with_canaries() -> bytes:
    d = date(2026, 12, 20)
    c = CANARY
    recs = [
        rec(
            STEPS,
            ts(d, 9),
            ts(d, 10),
            "1000",
            "count",
            source=c,
            device=f"&lt;&lt;HKDevice: name:{c}&gt;&gt;",
            meta=c,
        ),
        rec(RHR, ts(d, 6), ts(d, 6, 1), "58", "count/min", source=f"{c}-2", meta=c),
        rec(SLEEP, ts(d, 0), ts(d, 6), "HKCategoryValueSleepAnalysisAsleepCore", source=c),
        rec(MASS, ts(d, 7), ts(d, 7), "70", "kg", source=c, meta=c),
        rec("HKQuantityTypeIdentifierDietaryCaffeine", ts(d, 7), ts(d, 7), "80", "mg", source=c, meta=c),
        rec(STEPS, ts(d, 11), ts(d, 12), "bad", "count", source=c, device=c, meta=c),  # an error row
    ]
    wos = [workout("HKWorkoutActivityTypeRunning", ts(d, 17), ts(d, 17, 30), "30", source=c, note=c)]
    return apple(recs, wos, me=c)


def _csv_with_canaries() -> str:
    rows = [("2026-12-20", "steps", "100", "count", c, c) for c in (CANARY,)]
    rows += [("2026-12-20", "sleep", "7", "h", CANARY, CANARY), ("2026-12-20", CANARY, "7", "h", "", "")]
    text = "Date,Metric,Value,Unit,Note,Device\n" + "".join(",".join(r) + "\n" for r in rows)
    return text


def _all_outputs(tmp_path: Path, name: str, data: bytes | str, toml: str) -> list[str]:
    f = write_data(tmp_path / name, {name: data}, toml)
    cfg = m.load_config(f)
    rep: Any = m.analyze(cfg)
    outs = [
        m.render_summary(rep, TODAY, "all"),
        m.render_status(rep),
        m.render_proposals(rep, TODAY, 30, "all"),
        repr(rep),
        repr(cfg),
        "\n".join(f"{i['id']} {i['text']}" for i in m.source_items(rep, TODAY)),
    ]
    svc = m.Service(f, wait_s=5.0)
    outs += [svc.call(t, {}, TODAY) for t in ("summary", "status", "propose_logs")]
    outs += [repr(svc.summary("health_summary", "q"))]
    return outs


def test_canary_in_device_source_note_and_profile_never_appears_in_xml_outputs(tmp_path: Path) -> None:
    for o in _all_outputs(tmp_path, "export.xml", _xml_with_canaries(), 'files = ["export.xml"]\n'):
        assert CANARY not in o


def test_canary_in_csv_free_text_columns_never_appears(tmp_path: Path) -> None:
    outs = _all_outputs(tmp_path, "fit.csv", _csv_with_canaries(), 'files = ["fit.csv"]\n')
    for o in outs:
        assert CANARY not in o


def test_canary_in_the_file_name_and_in_a_wrong_header_is_not_echoed(tmp_path: Path) -> None:
    name = f"{CANARY}.csv"
    f = write_data(
        tmp_path / "d", {name: csv_text([("2026-12-20", "steps", "1", "count")])}, f'files = ["{name}"]\n'
    )
    rep = m.analyze(m.load_config(f))
    assert CANARY not in m.render_status(rep)
    g = write_data(tmp_path / "e", {"a.csv": f"{CANARY},x,y,z\n1,2,3,4\n"}, 'files = ["a.csv"]\n')
    try:
        m.analyze(m.load_config(g))
    except m.Refusal as e:
        assert CANARY not in str(e)
    else:  # pragma: no cover
        raise AssertionError("expected a refusal")


def test_outputs_stay_inside_the_host_cap_and_are_plain_text(tmp_path: Path) -> None:
    for o in _all_outputs(tmp_path, "export.xml", _xml_with_canaries(), 'files = ["export.xml"]\n')[:3]:
        assert len(o.encode()) <= 3900
        assert not re.search(r"[<>`{}\x00-\x08\x0b-\x1f]", o)
