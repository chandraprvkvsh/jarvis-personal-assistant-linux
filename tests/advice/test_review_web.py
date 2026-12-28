# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""L1: an unknown screen-lock state refuses Advice mode changes (fail closed)."""

from __future__ import annotations

from personal_assistant.security import advice_setup as adv
from personal_assistant.security import consent as c

from .test_advice_web import GOOD, client, login, post


class Boom:
    def locked(self):
        raise RuntimeError("no lock source")


def test_unknown_lock_state_refuses_setup_and_revoke(tmp_path):
    cl, rt = client(tmp_path, locked=None)
    login(cl)
    r = post(cl, "/settings/advice", GOOD)
    assert r.status_code == 403 and "lock" in r.text.lower() and "pa advice" in r.text
    assert not c.ConsentStore(rt.conn).allowed("health")
    adv.apply_setup(rt.conn, {"health"}, "192.168.1.20")
    assert post(cl, "/settings/advice/revoke").status_code == 403


def test_unreadable_lock_state_refuses_setup(tmp_path):
    cl, rt = client(tmp_path)
    cl.app.state.advice_probe = Boom()
    login(cl)
    r = post(cl, "/settings/advice", GOOD)
    assert r.status_code == 403 and not c.ConsentStore(rt.conn).allowed("health")


def test_unlocked_still_works(tmp_path):
    cl, rt = client(tmp_path, locked=False)
    login(cl)
    assert post(cl, "/settings/advice", GOOD).status_code == 303
    assert c.ConsentStore(rt.conn).allowed("health")
