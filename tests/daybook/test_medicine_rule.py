"""The life logger's local medicine-change rule (no daybook server needed). It only decides that the
structuring model is skipped, so its misses are covered by vitalis' full check and its false hits by this list."""

from __future__ import annotations

import pytest

from personal_assistant.agent.daybook.turn import medicine_change

CHANGES = [
    "ran 5k, then stopped taking my sertraline today",
    "ran 5k, then halved my metformin dose this morning",
    "ran 5k, then tapered my prednisone to 5mg",
    "ran 5k, then sorted out to come off my antidepressants",
    "ran 5k, then weaned off my antidepressants",
    "walked 30 minutes, then doubled my insulin at dinner",
    "ran 5k, then cut my propranolol dose in half",
    "discontinued my medication after lunch",
    "reduced the dose of my blood pressure tablets",
    "my insulin dose changed today",
    "went off my meds last week",
    "switched my statin yesterday",
]
ORDINARY = [
    "had oats and banana", "walked 30 minutes", "took my vitamin D", "took my metformin this morning",
    "took my blood pressure tablet at 8am", "picked up my prescription", "dropped off my prescription at the pharmacy",
    "got off work and took my pills", "changed into gym clothes and took my vitamins", "stopped at the pharmacy",
    "switched off the lights and took my magnesium", "cut the grass, then took my iron supplement",
    "increased my run to 5k and took my vitamins", "went off to the gym", "stopped for coffee after the run",
    "took 2 puffs of my inhaler before running", "forgot my evening tablet yesterday",
    "had a protein shake after the gym", "reduced screen time to two hours", "cut out sugar this week",
    "doubled my water intake", "changed my running shoes", "quit social media for a day",
    "took my thyroid pill before breakfast", "had my iron supplement with orange juice",
    "lowered my screen time", "slept 7 hours", "ran 10k", "did 20 minutes of yoga", "had two coffees",
    "took paracetamol for a headache", "had a headache in the afternoon", "weight 72 kg this morning",
    "blood pressure 128/82", "meditated for 15 minutes", "had chicken curry and roti", "swam 20 laps",
    "walked the dog for 45 minutes", "drank 2 litres of water", "had eggs on toast",
]  # fmt: skip


def test_sizes() -> None:
    assert len(ORDINARY) >= 40 and len(set(ORDINARY)) == len(ORDINARY)


@pytest.mark.parametrize("text", CHANGES)
def test_a_medicine_change_is_read(text: str) -> None:
    assert medicine_change(text), text


@pytest.mark.parametrize("text", ORDINARY)
def test_an_ordinary_log_line_is_not(text: str) -> None:
    assert not medicine_change(text), text


def test_long_text_is_fast() -> None:
    import time

    t = time.monotonic()
    medicine_change(("stop " + "x " * 3 + ", ") * 2000)
    medicine_change("! " * 20000 + "stop")
    assert time.monotonic() - t < 0.5
