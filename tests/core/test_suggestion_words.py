"""Privacy audit 2026-12-25, finding 6: an accepted memory suggestion keeps none of the user's words."""

# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
from __future__ import annotations

import pytest

from personal_assistant.data.db import connect, migrate
from personal_assistant.memory.suggest import REDACTED, SuggestionStore

pytestmark = pytest.mark.anyio
SAID = "I prefer quiet cafes near the old harbour"


class Memory:
    def __init__(self, fail=False):
        self.fail, self.saved = fail, []

    async def create(self, text, *, kind, origin):
        if self.fail:
            raise PermissionError("vault locked")
        self.saved.append(text)
        return text


def row(conn):
    return tuple(conn.execute("SELECT text, norm, status FROM memory_suggestions").fetchone())


async def test_the_words_are_gone_and_it_is_not_proposed_again(tmp_path):
    conn = connect(tmp_path / "a.db")
    migrate(conn)
    s, mem = SuggestionStore(conn), Memory()
    (made,) = s.propose_from(SAID)
    await s.accept(made["id"], mem)
    assert mem.saved == [SAID]
    text, norm, _status = row(conn)
    assert text == REDACTED and "quiet" not in norm and "harbour" not in norm
    assert s.propose_from(SAID) == []
    assert len(s.propose_from("I love long walks")) == 1  # a blanked row does not match everything


async def test_a_failed_save_keeps_the_words(tmp_path):
    conn = connect(tmp_path / "a.db")
    migrate(conn)
    s = SuggestionStore(conn)
    (made,) = s.propose_from(SAID)
    with pytest.raises(PermissionError):
        await s.accept(made["id"], Memory(fail=True))
    assert row(conn)[0] == SAID


async def test_a_dismissed_suggestion_keeps_no_words(tmp_path):
    conn = connect(tmp_path / "a.db")
    migrate(conn)
    s = SuggestionStore(conn)
    (made,) = s.propose_from(SAID)
    s.dismiss(made["id"])
    text, norm, status = row(conn)
    assert (text, status) == (REDACTED, "dismissed") and "quiet" not in norm
    assert s.propose_from(SAID) == []
