"""Scenario maths, tool texts, privacy (descriptions never leave the plug-in), source item, protocol shape."""

from __future__ import annotations

import json
import os
import time
import tomllib
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from tests.plugins_runway.helpers import RUNWAY_DIR, D, load_runway, write_data
from tests.plugins_runway.test_rows import SIX, SIX_TOML

rw = load_runway()
CANARY = "ACME-CANARY-9d2f-GB29NWBK60161331926819"


def _report(tmp_path: Path, csv: str = SIX, toml: str = SIX_TOML, name: str = "d") -> Any:
    return rw.analyze(rw.load_config(write_data(tmp_path / name, csv, toml)))


# Base (hand-computed in test_rows): cash 85000, revenue 7000/month, gross burn 24000, net burn 17000 -> 5.0 months
SCENARIOS = [
    # hire, revenue %, one-off, expected after-runway, why
    ("5000", "0", "0", "3.9"),  # 85000 / (24000 + 5000 - 7000) = 85000 / 22000 = 3.8636
    ("0", "20", "0", "5.4"),  # revenue 7000 * 1.2 = 8400 ; 85000 / (24000 - 8400) = 85000 / 15600 = 5.4487
    ("0", "0", "10000", "4.4"),  # (85000 - 10000) / 17000 = 4.4117
    ("5000", "20", "10000", "3.6"),  # 75000 / (24000 + 5000 - 8400) = 75000 / 20600 = 3.6407
    ("0", "-50", "0", "4.1"),  # revenue 3500 ; 85000 / (24000 - 3500) = 85000 / 20500 = 4.1463
    ("0", "0", "0", "5.0"),  # unchanged
]


@pytest.mark.parametrize(("hire", "pct", "one_off", "after"), SCENARIOS)
def test_scenario_exact(tmp_path: Path, hire: str, pct: str, one_off: str, after: str) -> None:
    r = _report(tmp_path)
    out = rw.render_scenario(r, D(hire), D(pct), D(one_off))
    assert "before: 5.0 months" in out
    assert f"after: {after} months" in out
    assert "formula" in out.lower()


def test_scenario_shows_its_formula_with_numbers(tmp_path: Path) -> None:
    out = rw.render_scenario(_report(tmp_path), D("5000"), D("20"), D("10000"))
    assert "75,000.00" in out and "20,600.00" in out and "8,400.00" in out


def test_scenario_one_off_larger_than_cash(tmp_path: Path) -> None:
    out = rw.render_scenario(_report(tmp_path), D("0"), D("0"), D("90000"))
    assert "after: 0.0 months" in out and "more than" in out.lower()


def test_scenario_turns_profitable(tmp_path: Path) -> None:
    out = rw.render_scenario(_report(tmp_path), D("0"), D("300"), D("0"))  # revenue 28000 > burn 24000
    assert "not burning" in out.lower() and "after: 5.0" not in out


def test_scenario_without_runway_basis_refuses_numbers(tmp_path: Path) -> None:
    r = _report(tmp_path, SIX, "")  # no cash known
    assert "cash" in rw.render_scenario(r, D("1"), D("0"), D("0")).lower()
    short = "Date,Amount,Description,Category\n2026-01-01,5,a,b\n2026-01-31,-9,a,b\n"
    out = rw.render_scenario(_report(tmp_path, short, SIX_TOML, "e"), D("1"), D("0"), D("0"))
    assert "I only have 1 month of data" in out


def test_scenario_args_validated_and_exact_from_json(tmp_path: Path) -> None:
    svc = rw.Service(write_data(tmp_path / "d", SIX, SIX_TOML))
    ok = svc.call(
        "scenario", {"hire_cost_per_month": 1234.56, "revenue_change_percent": 12.5, "one_off_spend": 0}
    )
    assert "1,234.56" in ok and "12.5" in ok
    for bad in (
        {"hire_cost_per_month": "abc"},
        {"hire_cost_per_month": -1},
        {"revenue_change_percent": -150},
        {"revenue_change_percent": 100000},
        {"one_off_spend": -5},
        {"hire_cost_per_month": float("nan")},
        {"hire_cost_per_month": True},
        {"nonsense": 1},
    ):
        assert "invalid" in svc.call("scenario", bad).lower(), bad


def test_stale_data_is_called_out(tmp_path: Path) -> None:
    r = _report(tmp_path)
    assert "days old" in rw.render_summary(r, today=date(2026, 3, 1))  # last data 2025-12-31 -> 60 days
    assert "days old" not in rw.render_summary(r, today=date(2026, 1, 5))


# ---- privacy: descriptions never in any output
def test_descriptions_never_in_tool_output_or_source_item(tmp_path: Path) -> None:
    csv = SIX.replace("Customer A", CANARY).replace("Vendor P", CANARY).replace("Vendor SW", CANARY)
    folder = write_data(tmp_path / "d", csv, SIX_TOML + 'description_column = "Description"\n')
    svc = rw.Service(folder)
    outs = [svc.call("summary", {}), svc.call("scenario", {}), svc.call("status", {})]
    items = svc.summary("finance", "")
    outs += [
        json.dumps(items),
        json.dumps(
            svc.handle({"v": 1, "id": 1, "method": "summary", "params": {"source": "finance", "query": ""}})
        ),
    ]
    for o in outs:
        assert CANARY not in o and "GB29" not in o and "ACME" not in o


def test_source_item_is_numbers_only(tmp_path: Path) -> None:
    svc = rw.Service(write_data(tmp_path / "d", SIX, SIX_TOML))
    items = svc.summary("finance", "anything")
    assert len(items) == 1 and set(items[0]) == {"id", "text"}
    t = items[0]["text"]
    assert len(t) <= 500
    for word in ("Payroll", "Software", "Rent", "Ads", "Vendor", "Customer", "Sales"):
        assert word not in t
    assert "85,000.00" in t and "17,000.00" in t and "5.0" in t and "2025-12-31" in t
    assert svc.summary("nope", "") == []


def test_source_item_when_short_data_and_when_unconfigured(tmp_path: Path) -> None:
    short = "Date,Amount,Description,Category\n2026-01-01,5,a,b\n2026-02-28,-9,a,b\n"
    svc = rw.Service(write_data(tmp_path / "d", short, SIX_TOML))
    items = svc.summary("finance", "")
    assert "only 2 months" in items[0]["text"]
    assert rw.Service(tmp_path / "empty").summary("finance", "") == []


# ---- status
def test_status_tool(tmp_path: Path) -> None:
    folder = write_data(tmp_path / "d", SIX + "bad,1,x,y\n", SIX_TOML)
    f = folder / "transactions.csv"
    old = time.time() - 3 * 86400
    os.utime(f, (old, old))
    out = rw.Service(folder).call("status", {})
    assert "found" in out and "3 days" in out and "19 rows" in out and "1 row" in out and "line 21" in out
    assert str(tmp_path) not in out  # no directory paths
    assert "not found" in rw.Service(write_data(tmp_path / "e", "x", SIX_TOML + 'file = "gone.csv"\n')).call(
        "status", {}
    )
    assert "runway.toml" in rw.Service(tmp_path / "none").call("status", {})


# ---- service / protocol shape (no process)
def test_hello_lists_exactly_the_manifest_tools(tmp_path: Path) -> None:
    m = tomllib.loads((RUNWAY_DIR / "plugin.toml").read_text())
    svc = rw.Service(tmp_path)
    res = svc.handle({"v": 1, "id": 7, "method": "hello", "params": {}})
    assert (
        res["id"] == 7
        and res["ok"] is True
        and res["result"]["protocol"] == 1
        and res["result"]["id"] == "runway"
    )
    live = {(t["name"], t["description"]) for t in res["result"]["tools"]}
    assert live == {(t["name"], t["description"]) for t in m["tools"]}


@pytest.mark.parametrize(
    "req",
    [
        {},
        {"method": 5},
        {"v": 1, "id": 1, "method": "nope"},
        {"v": 1, "id": 1, "method": "call", "params": {"tool": "x"}},
        {"v": 1, "id": 1, "method": "call", "params": "str"},
        {"v": 1, "id": 1, "method": "summary", "params": []},
    ],
)
def test_bad_requests_get_a_clean_error(tmp_path: Path, req: dict[str, Any]) -> None:
    out = rw.Service(tmp_path).handle(req)
    assert out["ok"] is False and isinstance(out["error"], str) and out.get("v") == 1


def test_slow_file_answers_pending_then_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = rw.analyze

    def slow(cfg: Any, **kw: Any) -> Any:
        time.sleep(0.6)
        return real(cfg, **kw)

    monkeypatch.setattr(rw, "analyze", slow)
    svc = rw.Service(write_data(tmp_path / "d", SIX, SIX_TOML), wait_s=0.05)
    assert "still reading" in svc.call("summary", {}).lower()
    time.sleep(0.8)
    assert "85,000.00" in svc.call("summary", {})


def test_cache_invalidates_when_file_changes(tmp_path: Path) -> None:
    folder = write_data(tmp_path / "d", SIX, SIX_TOML)
    svc = rw.Service(folder)
    assert "85,000.00" in svc.call("summary", {})
    (folder / "transactions.csv").write_text(SIX + "2025-12-31,-1000,x,Rent\n")
    assert "84,000.00" in svc.call("summary", {})


def test_tool_errors_are_text_not_protocol_errors(tmp_path: Path) -> None:
    res = rw.Service(tmp_path).handle(
        {"v": 1, "id": 3, "method": "call", "params": {"tool": "summary", "args": {}}}
    )
    assert (
        res["ok"] is True and "runway.toml" in res["result"]["text"]
    )  # the host drops error text, so say it as text


# ---- static guarantees on the plug-in code
def test_no_network_or_process_imports() -> None:
    import ast

    tree = ast.parse((RUNWAY_DIR / "main.py").read_text())
    names = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    names |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert not names & {
        "socket",
        "http",
        "urllib",
        "ssl",
        "subprocess",
        "requests",
        "httpx",
        "ftplib",
        "smtplib",
        "asyncio",
    }
    third_party = names - set(__import__("sys").stdlib_module_names) - {"__future__"}
    assert third_party == set(), third_party


def test_main_writes_nothing_by_static_scan() -> None:
    import re

    src = (RUNWAY_DIR / "main.py").read_text()
    assert not re.search(r"(?<![\w.])open\(", src)  # only os.open(..., O_RDONLY) is used
    for needle in (
        "write_text",
        "write_bytes",
        "os.remove",
        "unlink",
        "rename",
        "shutil",
        "mkdir",
        "O_WRONLY",
        "O_RDWR",
        "O_CREAT",
    ):
        assert needle not in src, needle


def test_manifest_declares_no_network_and_startup_category() -> None:
    m = tomllib.loads((RUNWAY_DIR / "plugin.toml").read_text())
    assert m["network"] == [] and m["transport"]["kind"] == "stdio" and m["id"] == "runway"
    assert [t["name"] for t in m["tools"]] == ["summary", "scenario", "status"]
    assert all(t["tier"] == "read" and t["category"] == "startup" for t in m["tools"])
    assert [(s["name"], s["category"]) for s in m["sources"]] == [("finance", "startup")]
    assert set(m["tools"][1]["schema"]["properties"]) == {
        "hire_cost_per_month",
        "revenue_change_percent",
        "one_off_spend",
    }
