"""Hostile calendar files: a FIFO never hangs the reader, BY* lists are capped, and one `events` call
has a hard time budget that returns a partial result with a plain status note."""

from __future__ import annotations

import os
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest

from personal_assistant.sources import calendar_ics
from personal_assistant.sources.calendar_ics import CalendarSource, ICSError, parse_ics

CLOCK = datetime(2026, 12, 22, tzinfo=UTC)
RULES = {
    "weekly": "FREQ=WEEKLY;BYDAY=MO,TU,WE,TH,FR,SA,SU;COUNT=10000",
    "monthly": "FREQ=MONTHLY;BYDAY="
    + ",".join(["MO", "TU", "WE", "TH", "FR", "SA", "SU"] * 40)
    + ";COUNT=10000",
}


def _demo(tmp: Path, n: int, variant: str) -> Path:
    """The review's demo file: n events from 1900 with a dense rule and a large COUNT (expanded from the start)."""
    ev = "".join(
        f"BEGIN:VEVENT\r\nUID:{i}\r\nDTSTART:19000101T090000Z\r\nRRULE:{RULES[variant]}\r\nSUMMARY:x\r\nEND:VEVENT\r\n"
        for i in range(n)
    )
    f = tmp / "a.ics"
    f.write_text("BEGIN:VCALENDAR\r\n" + ev + "END:VCALENDAR\r\n")
    return f


@pytest.mark.parametrize(("n", "variant"), [(100, "weekly"), (20, "monthly"), (400, "weekly")])
def test_demo_file_is_bounded_in_time(tmp_path: Path, n: int, variant: str) -> None:
    src = CalendarSource([_demo(tmp_path, n, variant)], tz=UTC, clock=lambda: CLOCK)
    t = time.perf_counter()
    src.events()
    assert time.perf_counter() - t < 2.0  # 1.5 s budget plus parsing


def test_budget_gives_a_partial_result_with_a_note(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(calendar_ics, "TIME_BUDGET_S", 0.0)
    src = CalendarSource([_demo(tmp_path, 5, "weekly")], tz=UTC, clock=lambda: CLOCK)
    src.events()
    assert any("partial" in e for e in src.status()["errors"])


def test_repeated_byday_values_are_refused() -> None:
    text = "BEGIN:VCALENDAR\r\nBEGIN:VEVENT\r\nUID:1\r\nDTSTART:20261201T090000Z\r\nRRULE:{}\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n"
    with pytest.raises(ICSError, match="BYDAY"):
        parse_ics(text.format("FREQ=MONTHLY;BYDAY=" + ",".join([f"{k}MO" for k in range(1, 6)] * 3 + ["1TU", "2TU",
                              "3TU", "4TU", "1WE", "2WE", "3WE", "4WE", "1TH", "2TH", "3TH", "4TH"] * 2)))  # fmt: skip
    with pytest.raises(ICSError, match="BYMONTHDAY"):
        parse_ics(text.format("FREQ=MONTHLY;BYMONTHDAY=" + ",".join(str(d) for d in range(-31, 32) if d)))
    with pytest.raises(ICSError, match="BYSETPOS"):
        parse_ics(text.format("FREQ=MONTHLY;BYDAY=MO;BYSETPOS=" + ",".join(str(d) for d in range(1, 400))))
    # duplicates collapse: the list of the review's demo has only 7 unique days and is accepted
    parse_ics(text.format(RULES["monthly"]))


def test_the_expanded_instances_per_file_are_capped(tmp_path: Path) -> None:
    src = CalendarSource([_demo(tmp_path, 300, "weekly")], tz=UTC, clock=lambda: CLOCK)
    src.events()
    assert src._steps <= calendar_ics.MAX_FILE_STEPS + calendar_ics.MAX_STEPS


def test_a_fifo_does_not_hang_the_reader(tmp_path: Path) -> None:
    fifo = tmp_path / "c.ics"
    os.mkfifo(fifo)
    src = CalendarSource([fifo], tz=UTC, clock=lambda: CLOCK)
    done: list[object] = []
    t = threading.Thread(target=lambda: done.append(src.events()), daemon=True)
    t.start()
    t.join(3.0)
    assert done == [[]], "events() blocked on a FIFO"
    assert any("regular file" in e for e in src.status()["errors"])


def test_files_left_unread_by_the_time_budget_are_named_in_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(calendar_ics, "TIME_BUDGET_S", 0.0)
    first = _demo(tmp_path, 5, "weekly")
    later = [tmp_path / "b.ics", tmp_path / "c.ics"]
    for f in later:
        f.write_text(first.read_text())
    src = CalendarSource([first, *later], tz=UTC, clock=lambda: CLOCK)
    assert any(e.startswith("2 more calendar file(s) not read") for e in src.status()["errors"])
