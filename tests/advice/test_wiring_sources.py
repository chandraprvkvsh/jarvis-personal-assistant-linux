# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Wiring: calendar, notes vault, plug-ins and rituals reach a REAL advice turn (`run_turn`), and each item is checked
against consent by ITS OWN category (D-E5-5, D-E5-7). Canaries prove what never reaches the model."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

import personal_assistant.rituals as rituals_pkg
from personal_assistant.agent import advise
from personal_assistant.agent.context_pack import ITEM_SOURCES, SOURCE_IDS, build_pack, render_for_model
from personal_assistant.memory import message_context
from personal_assistant.rituals.service import RitualsService
from personal_assistant.security.consent import UNCLASSIFIED
from personal_assistant.tools.base import ToolEnv

from .advice_helpers import FG, FH, NOW, Mom, last_message_id, make_adv_rt, reply, say

pytestmark = pytest.mark.anyio

HEALTH = "CANARY_HEALTH_7f3a"
REL = "CANARY_REL_19bd"
UNTAGGED = "CANARY_UNTAGGED_c4e0"
PRIVATE = "CANARY_PRIVATE_aa21"
PEOPLE = "CANARY_PEOPLE_5d0e"
CLOCK = datetime(2027, 1, 4, 9, 0, tzinfo=UTC)
Q = "should I practise the investor pitch tomorrow?"


def _note(root: Path, rel: str, body: str, tags: str | None) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text((f"---\ntags: {tags}\n---\n" if tags is not None else "") + body)


def _vault(tmp_path: Path) -> Path:
    v = tmp_path / "vault"
    v.mkdir()
    _note(v, "pitch.md", "pitch deck story: start with the investor problem", "[startup]")
    _note(v, "doctor.md", f"pitch voice strain, doctor visit {HEALTH}", "[health, startup]")
    _note(v, "people/ana.md", f"pitch practice with Ana {REL}", "relationship")
    _note(v, "scratch.md", f"pitch scratch {UNTAGGED}", None)
    _note(v, "secret.md", f"pitch secret {PRIVATE}", "private")
    return v


def _ics(tmp_path: Path) -> Path:
    start = (datetime.now(UTC) + timedelta(days=1)).replace(hour=10, minute=0, second=0, microsecond=0)
    ev = (
        "BEGIN:VEVENT\r\nUID:a\r\nSUMMARY:Investor pitch practice\r\nDTSTART:" + start.strftime("%Y%m%dT%H%M%SZ")
        + f"\r\nDESCRIPTION:{HEALTH}\r\nATTENDEE:mailto:ana@example.com\r\nEND:VEVENT\r\n"
    )  # fmt: skip
    p = tmp_path / "work.ics"
    p.write_text("BEGIN:VCALENDAR\r\nVERSION:2.0\r\nPRODID:-//t//EN\r\n" + ev + "END:VCALENDAR\r\n")
    return p


# ------------------------------------------------------------------------------------------------ registry of sources
def test_new_sources_are_registered_with_owner_labels():
    for sid in ("calendar", "vault", "plugins", "rituals"):
        assert sid in SOURCE_IDS and sid in ITEM_SOURCES
        assert message_context.SOURCE_NAMES.get(sid), sid


# ------------------------------------------------------------------------------------------------ D-E5-7 at pack level
@pytest.mark.parametrize("sid", ["notes", "vault"])
async def test_every_item_is_filtered_by_its_own_category(tmp_path, sid):
    from personal_assistant.sources.notes_vault import NotesVault

    consent = {"general": True, "startup": True, "health": False, "relationship": False}
    pack = await build_pack(None, "pitch", consent, lambda: CLOCK, {sid: NotesVault(_vault(tmp_path))})
    out = render_for_model(pack, "n" * 32)
    for canary in (HEALTH, REL, UNTAGGED, PRIVATE):
        assert canary not in out, (sid, canary)
    assert "pitch deck story" in out
    assert {i.category for i in pack.items} <= {"general", "startup"}
    assert pack.withheld_counts.get("health", 0) >= 1 and pack.withheld_counts.get("relationship", 0) >= 1
    assert pack.withheld_counts.get(UNCLASSIFIED, 0) >= 2  # untagged and `private`


async def test_allowed_private_categories_are_collapsed_to_counts(tmp_path):
    from personal_assistant.sources.notes_vault import NotesVault

    consent = {"general": True, "startup": True, "health": True, "relationship": True}
    pack = await build_pack(None, "pitch", consent, lambda: CLOCK, {"vault": NotesVault(_vault(tmp_path))})
    out = render_for_model(pack, "n" * 32)
    assert HEALTH not in out and REL not in out and UNTAGGED not in out and PRIVATE not in out
    assert "saved health note" in out and "saved relationship note" in out


async def test_refs_are_ids_never_file_paths(tmp_path):
    from personal_assistant.sources.notes_vault import NotesVault

    async def search(_q):  # the NotesSearch passage shape
        return [{"chunk_id": 5, "relpath": "private/plans/q1.md", "heading": "Q1", "text": "pitch plan"}]

    consent = {"general": True, "startup": True}
    pack = await build_pack(None, "pitch", consent, lambda: CLOCK,
                            {"notes": search, "vault": NotesVault(_vault(tmp_path))})  # fmt: skip
    refs = [i.ref for i in pack.items] + [r for _, r, _ in pack.withheld]
    assert refs and not [r for r in refs if ".md" in r or "/" in r], refs


# ------------------------------------------------------------------------------------------------ through run_turn
async def test_calendar_and_vault_reach_a_real_advice_turn_with_consent_per_item(tmp_path, monkeypatch):
    monkeypatch.setenv("PA_CALENDAR_ICS", str(_ics(tmp_path)))
    monkeypatch.setenv("PA_NOTES_VAULT", str(_vault(tmp_path)))
    rt, m = make_adv_rt(tmp_path, "Practise it [c1].", setup=("general", "startup"))
    evs = await say(rt, Q)
    assert reply(evs) and m.calls == 1
    sent = m.prompt_text()
    assert "Investor pitch practice" in sent  # calendar
    assert "pitch deck story" in sent  # vault, startup-tagged
    for canary in (HEALTH, REL, UNTAGGED, PRIVATE, "ana@example.com"):
        assert canary not in sent, canary
    used = message_context.context_for(rt.conn, last_message_id(evs))
    assert used is not None
    srcs = {u["source"] for u in used["used"]}
    assert {"calendar", "vault"} <= srcs
    assert used["withheld"].get("health", 0) >= 1
    assert not [u for u in used["used"] if ".md" in u["ref"] or "/" in u["ref"]]
    rows = rt.conn.execute("SELECT ref FROM message_context").fetchall()
    assert rows and not [r["ref"] for r in rows if ".md" in r["ref"]]


async def test_a_vault_wired_as_the_notes_source_withholds_health_through_run_turn(tmp_path):
    from personal_assistant.sources.notes_vault import NotesVault

    class VaultAsNotes:  # the NotesSearch call shape, answering with the vault's {id, text, category, ts} items
        def __init__(self, vault):
            self.vault = vault

        async def search(self, q, limit=6, shared_only=True):
            return await self.vault(q)

    env = ToolEnv(
        momentum=Mom(), business_hub=FH(), focus_shield=FG(), notes=VaultAsNotes(NotesVault(_vault(tmp_path)))
    )
    rt, m = make_adv_rt(tmp_path, "Practise it [c1].", env=env, setup=("general", "startup"))
    await say(rt, Q)
    sent = m.prompt_text()
    assert "pitch deck story" in sent
    for canary in (HEALTH, REL, UNTAGGED, PRIVATE):
        assert canary not in sent, canary


async def test_unconfigured_item_sources_are_not_offered(tmp_path, monkeypatch):
    for k in ("PA_CALENDAR_ICS", "PA_NOTES_VAULT"):
        monkeypatch.delenv(k, raising=False)
    rituals_pkg.bind(None)
    rt, _ = make_adv_rt(tmp_path, setup=("general",))
    got = advise.advice_sources(rt.env, rt.assistant.settings, rt.assistant.memory, rt.assistant.profile)
    assert not set(got) & {"calendar", "vault", "plugins", "rituals"}


async def test_a_policy_row_switches_an_item_source_off(tmp_path, monkeypatch):
    from personal_assistant.contracts.settings import SourcePolicy

    monkeypatch.setenv("PA_CALENDAR_ICS", str(_ics(tmp_path)))
    rt, _ = make_adv_rt(tmp_path, setup=("general",))
    st = rt.assistant.settings
    got = advise.advice_sources(rt.env, st, rt.assistant.memory, rt.assistant.profile)
    assert "calendar" in got
    cur = st.get_sync()
    await st.put(
        cur.model_copy(
            update={"sources": {**cur.sources, "calendar": SourcePolicy(enabled=False, share_with_llm=False)}}
        )
    )
    got = advise.advice_sources(rt.env, st, rt.assistant.memory, rt.assistant.profile)
    assert "calendar" not in got


# ------------------------------------------------------------------------------------------------ rituals (D-E5-5)
async def test_rituals_commitment_and_decision_reach_advice_but_never_relationship_rows(tmp_path):
    rt, m = make_adv_rt(tmp_path, "Keep the demo commitment [c1].", setup=("general", "startup"))
    svc = rituals_pkg.bind_runtime(rt)
    assert svc is not None and rituals_pkg.bound() is svc and rt.env.rituals is svc
    svc.week.answer("commitment", "ship the beta demo to three design partners")
    svc.week.answer("drained", f"health worries {HEALTH}", category="health")
    svc.decisions.add_decision("Hire a contract designer", ["hire", "wait"], 70, "2027-02-01")
    svc.rel.add_pref(f"Ana {PEOPLE}", "likes", f"pitch tea {PEOPLE}")
    svc.rel.log_moment(f"pitch walk {PEOPLE}", name=f"Ana {PEOPLE}")
    await say(rt, "should I keep my commitment this week or switch to fundraising?")
    sent = m.prompt_text()
    assert "ship the beta demo" in sent
    assert "Hire a contract designer" in sent
    assert HEALTH not in sent and PEOPLE not in sent


async def test_rituals_source_reads_no_relationship_table(tmp_path):
    from personal_assistant.data.db import connect
    from personal_assistant.rituals.sources import advice_source

    conn = connect(tmp_path / "r.db")
    svc = RitualsService(conn, clock=lambda: NOW)
    seen: list[str] = []
    conn.set_trace_callback(seen.append)
    await advice_source(svc)("anything")
    conn.set_trace_callback(None)
    touched = " ".join(seen).lower()
    assert "rit_week_answers" in touched  # the trace works
    for table in ("rel_people", "rel_dates", "rel_prefs", "rel_appreciations", "rel_moments", "rel_ifthen",
                  "rit_activity", "rit_premortems"):  # fmt: skip
        assert table not in touched, table


# ------------------------------------------------------------------------------------------------ plug-in sources
HELLO = Path(__file__).resolve().parents[2] / "src" / "personal_assistant" / "plugins" / "examples" / "hello"


def _install_hello(root: Path) -> None:
    import os
    import shutil

    dst = root / "hello"
    shutil.copytree(HELLO, dst, ignore=shutil.ignore_patterns("__pycache__"))
    for d, _dirs, files in os.walk(dst):
        os.chmod(d, 0o700)
        for f in files:
            os.chmod(os.path.join(d, f), 0o600)


async def test_a_ready_plugin_source_reaches_advice_and_the_kill_switch_makes_it_down(tmp_path):
    import os

    from personal_assistant.memory.store import SettingsStore
    from personal_assistant.plugins import cli as pcli
    from personal_assistant.plugins.catalog import default_catalog

    root = Path(os.environ["PA_PLUGINS_DIR"])  # the autouse guard's per-test folder
    _install_hello(root)
    rt, m = make_adv_rt(tmp_path, "Fine [c1].", "Fine [c1].", setup=("general", "startup"))
    lines: list[str] = []
    cat = default_catalog()
    assert pcli.trust(cat, "hello", rt.conn, yes=True, out=lines.append) == 0, lines
    assert pcli.enable(cat, "hello", rt.conn, out=lines.append) == 0, lines
    try:
        evs = await say(rt, Q)
        assert "The hello plug-in is running." in m.prompt_text(0)
        used = message_context.context_for(rt.conn, last_message_id(evs))
        assert used is not None and "plugins" in {u["source"] for u in used["used"]}
        SettingsStore(rt.conn).set_kill_switch(True)
        await say(rt, Q, cid="c2")
        assert m.calls == 2
        last = m.prompt_text(-1)
        assert "The hello plug-in is running." not in last
        assert "could not be reached" in last and "plug-ins" in last  # named as down, not silently dropped
    finally:
        from personal_assistant.tools.plugins import shared_host

        await shared_host().aclose()
