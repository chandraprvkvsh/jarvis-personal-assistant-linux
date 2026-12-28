"""A password said to "remember" or "note" was saved as said."""

import pytest

from personal_assistant.security.credentials import REFUSAL, holds_secret

from .helpers import collect, make_runtime

pytestmark = pytest.mark.anyio


@pytest.mark.parametrize(
    "said",
    [
        "remember my bank password is hunter2",
        "remember that my ATM pin is 4821",
        "take a note: the API key for billing is sk-" + "abcdefghij0123456789",
        "note my gmail passcode: Tr0ub4dor&3 and nothing else",
    ],
)
async def test_a_secret_is_refused_and_not_stored(tmp_path, said):
    rt = make_runtime(tmp_path, None)
    evs = await collect(rt, said)
    shown = "".join(e.text for e in evs if e.type == "text_delta")
    assert REFUSAL in shown, shown
    for table in ("memories", "documents", "messages", "actions", "conversations"):
        rows = rt.assistant.conn.execute(f"SELECT * FROM {table}").fetchall()
        assert not any(k in str(tuple(r)) for r in rows for k in ("hunter2", "4821", "sk-abc", "Tr0ub4dor"))


@pytest.mark.parametrize(
    "text",
    [
        "the wifi password hint is the blue router",
        "change the password for the router on friday",
        "my password is written in the red diary at home",
        "the pin is on the map near the station",
        "my pin code is 560001",
        "my password is wrong",
    ],
)
def test_talk_about_passwords_is_kept(text):
    assert not holds_secret(text)
