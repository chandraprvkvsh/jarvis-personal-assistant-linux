import os
import shutil

os.environ["PA_WELLBEING_QUICK"] = "1"  # most Wellbeing tests cover the quick mode too
os.environ["TZ"] = "Asia/Kolkata"  # any fixed zone with a half-hour offset: it catches whole-hour assumptions

import pytest
from tests import _home_guard, _ports

# Before any test module is imported: HOME and every XDG_* folder point at one temp tree (tests/_home_guard.py).
_GUARD_ROOT, _GUARD_BEFORE, _GUARD_OLD_ENV = _home_guard.install()
# And no test process ever binds or connects to one of the user's live ports (tests/_ports.py).
_ports.install_live_port_guard()


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Fail the session when the user's real assistant folders changed while the tests ran."""
    changed = _home_guard.diff(_GUARD_BEFORE, _home_guard.snapshot(_home_guard.real_dirs()))
    for k, v in _GUARD_OLD_ENV.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    shutil.rmtree(_GUARD_ROOT, ignore_errors=True)
    if _ports.LIVE_TOUCHES:
        rep = session.config.pluginmanager.get_plugin("terminalreporter")
        msg = (
            "LIVE PORT touched by a test and refused (tests/_ports.py; point the sibling at a free port): "
            + ", ".join(sorted(set(_ports.LIVE_TOUCHES)))
        )
        if rep is not None:
            rep.write_line(msg, yellow=True)
        else:
            print(msg)
    if changed:
        rep = session.config.pluginmanager.get_plugin("terminalreporter")
        msg = "REAL DATA DIR TOUCHED by this test session (tests/_home_guard.py):\n  " + "\n  ".join(
            changed[:40]
        )
        if rep is not None:
            rep.write_line(msg, red=True)
        else:
            print(msg)
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


@pytest.fixture
def free_port():
    """`free_port` -> a loopback port nothing listens on (OS-chosen); `free_port(lo, hi)` -> one inside a range the
    code under test insists on. Never a fixed number: other checkouts and the user's install share this machine.
    A label gives the same port again within the test: `free_port(label="web")`."""
    got: dict[object, int] = {}

    def take(lo: int | None = None, hi: int | None = None, label: object = None) -> int:
        key = label if label is not None else object()
        if key not in got:
            got[key] = _ports.free_port(lo, hi)
        return got[key]

    yield take
    _ports.release(*got.values())


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(autouse=True)
def _no_owner_plugins_calendar_or_vault(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """Every test gets its own EMPTY plug-in folder, calendar folder and notes vault, so no test can read the user's real
    ones (`default_catalog` would otherwise read <config dir>/plugins). A test that needs one sets its own value.
    The process-wide plug-in host, the advice item-source cache and the bound rituals service start fresh too."""
    guard = tmp_path_factory.mktemp("owner-guard")
    for name in ("plugins", "calendar", "vault"):
        (guard / name).mkdir(mode=0o700)
    monkeypatch.setenv(
        "VOICE_SWITCH_DIR", str(guard / "switch")
    )  # never the user's real Jarvis/Freefall switch
    # the caller's own region would put "112" into fixed safety text; a test that wants a region sets it
    monkeypatch.delenv("PA_SAFETY_REGION", raising=False)
    monkeypatch.setenv("PA_PLUGINS_DIR", str(guard / "plugins"))
    monkeypatch.setenv("PA_CALENDAR_ICS", str(guard / "calendar"))
    monkeypatch.setenv("PA_CALENDAR_STARTUP", "")
    monkeypatch.setenv("PA_NOTES_VAULT", str(guard / "vault"))
    monkeypatch.setenv(
        "PA_DOCTOR_SANDBOX", "1"
    )  # `pa doctor` never probes the default (possibly live) app ports in tests

    import personal_assistant.rituals as rituals_pkg
    from personal_assistant.agent import advise
    from personal_assistant.tools import plugins as tool_plugins

    monkeypatch.setattr(tool_plugins, "_HOST", None)
    monkeypatch.setattr(advise, "_ITEM_CACHE", {})
    monkeypatch.setattr(rituals_pkg, "_default", None)
    from personal_assistant import config as pa_config

    monkeypatch.setattr(
        pa_config, "_profile_tz", ""
    )  # the About-you zone is process-wide: each test starts unset


@pytest.fixture(autouse=True)
def _route_model_off_unless_a_test_injects_one(monkeypatch: pytest.MonkeyPatch) -> None:
    """Domain routing's model fallback (agent/routing) is a separate model call; scripted-model tests count every call,
    so it is off here. Routing tests inject `assistant.route_model` (or set PA_ROUTE_MODEL=1) to exercise it."""
    monkeypatch.setenv("PA_ROUTE_MODEL", "0")


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "crisis_screen: run with the crisis second-look screen enabled")


@pytest.fixture(autouse=True)
def _crisis_screen_off_unless_marked(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Screens every consented turn with one extra model call. Scripted-model tests count model calls, so the
    screen is off unless a test is marked `crisis_screen` (tests/advice/test_crisis_3.py exercises it end to end)."""
    if request.node.get_closest_marker("crisis_screen") is None:
        from personal_assistant.agent import crisis_second_look

        monkeypatch.setattr(crisis_second_look, "allowed", lambda *a, **k: False)
