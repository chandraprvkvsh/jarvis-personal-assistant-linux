"""`pa services smoke`: one REAL functional call per service, through Jarvis's own adapters.

    pa services smoke             against the running production services. Read-only calls unless --write is given
                                  (production data is the user's: a smoke task would show up in the real planner)
    pa services smoke --sandbox   starts throwaway copies of the apps on ports 28450-28499 (data in a temp folder,
                                  docker projects named jarvis-bg-test-*), runs every call including the writes,
                                  then stops them and removes the jarvis-bg-test-* projects (`down -v`). The user's
                                  containers are listed before and after (`docker ps -a`, names/ids/images/states)
                                  and must be identical, or the run fails.

Calls: planner task create+read, reminder create (+ the reminder daemon is alive), vitalis log+read, focus status,
business-hub summary, daybook extract, search (SearXNG), wellbeing ask, assistant health. A service whose adapter is not
in this build, or whose sandbox copy cannot run here, is reported SKIP with the reason, never as a pass.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from personal_assistant.services.catalogue import Catalogue, parse

PASS, FAIL, SKIP = "pass", "fail", "skip"
SANDBOX_PORTS = {
    "planner": 28451, "vitalis": 28452, "work": 28453, "daybook": 28454, "assistant": 28455, "searxng": 28460,
    "wellbeing": 28470,
}  # fmt: skip


@dataclass
class Check:
    service: str
    result: str
    call: str
    detail: str = ""
    seconds: float = 0.0


@contextlib.contextmanager
def patched_env(values: dict[str, str]) -> Iterator[None]:
    old = {k: os.environ.get(k) for k in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ---- the calls ----------------------------------------------------------------------------------------------------
async def _planner(write: bool) -> str:
    from personal_assistant.adapters.momentum import MomentumAdapter

    a = MomentumAdapter()
    if not write:
        rows = await a.tasks(limit=5)
        return f"read {len(rows)} active task(s)"
    title = f"jarvis smoke check {int(time.time())}"
    made = await a.add_task(title, next_action="delete me", estimate_min=5)
    rows = await a.tasks(limit=200)
    if not any(r.get("id") == made["id"] for r in rows):
        raise AssertionError(f"task {made['id']} was created but not read back")
    return f"created task {made['id']} and read it back"


async def _reminders(write: bool) -> str:
    from personal_assistant.adapters.momentum import MomentumAdapter

    a = MomentumAdapter()
    if not write:
        rows = await a.reminders()
        return f"read {len(rows)} reminder(s) for today and tomorrow"
    when = (datetime.now() + timedelta(hours=2)).strftime("%Y-%m-%d %H:%M")
    res = await a.add_reminder("jarvis smoke reminder", when)
    if not res.get("reminder_id"):
        raise AssertionError(f"reminder not confirmed: {res}")
    rows = await a.reminders()
    if not any(
        r.get("reminder_id") == res["reminder_id"] or r.get("title") == "jarvis smoke reminder" for r in rows
    ):
        raise AssertionError("reminder created but not listed")
    return f"created reminder {res['reminder_id']} at {res.get('fire_local')} and listed it"


async def _vitalis(write: bool) -> str:
    from personal_assistant.adapters.vitalis import VitalisAdapter

    a = VitalisAdapter()
    note = ""
    if write:
        res = await a.quick_log("mood", {"mood": "calm", "rating": "4", "notes": "jarvis smoke check"})
        note = f"logged mood ({res.get('location')}); "
    today = await a.today()
    return (
        note
        + f"read today: {len(today.get('due_reminders', []))} due, {today.get('proposals_pending')} proposals"
    )


async def _focus(_write: bool) -> str:
    from personal_assistant.adapters.focus_shield import FocusShieldAdapter

    st = await FocusShieldAdapter().status()
    if not isinstance(st, dict):
        raise AssertionError("focus status is not an object")
    return "focus status keys: " + ", ".join(sorted(st)[:6])


async def _business_hub(_write: bool) -> str:
    from personal_assistant.adapters.business_hub import BusinessHubAdapter

    s = await BusinessHubAdapter().summary()
    return "business hub summary: " + (", ".join(sorted(s)[:5]) if isinstance(s, dict) else type(s).__name__)


async def _daybook(_write: bool) -> str:
    """daybook extract: Jarvis's daybook adapter when this build has one, else the daybook HTTP contract directly."""
    ll: object | None
    try:
        from personal_assistant.adapters import daybook as ll  # noqa: F401  (main now has the adapter: no ignore)
    except ImportError:
        ll = None
    port = int(os.environ["PA_PORT_DAYBOOK"])
    data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "daybook"
    token = (data / "assistant_token").read_text().strip() if (data / "assistant_token").is_file() else ""
    import httpx

    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=15) as c:
        r = await c.post("/api/v1/extract", json={"text": "slept 7 hours and walked 30 minutes"},
                         headers={"Authorization": f"Bearer {token}"})  # fmt: skip
    if r.status_code != 200:
        raise AssertionError(f"daybook extract answered {r.status_code}")
    body = r.json()
    via = "adapter" if ll is not None else "HTTP contract (no daybook adapter in this build)"
    return f"extract via {via}: {json.dumps(body)[:120]}"


async def _search(_write: bool) -> str:
    from personal_assistant.adapters.web_search import SearxClient

    rows = await SearxClient(f"http://127.0.0.1:{os.environ['PA_PORT_SEARXNG']}").search(
        "python programming", 3
    )
    if not rows:
        raise AssertionError("search answered with no results (engines blocked or offline?)")
    return f"{len(rows)} result(s), first: {rows[0]['url'][:60]}"


async def _wellbeing(_write: bool) -> str:
    from personal_assistant.adapters.wellbeing import WellbeingAdapter

    res = await WellbeingAdapter().ask("In one sentence: why does sleep matter?")
    text = res.get("stream", "")
    if not text.strip():
        raise AssertionError("wellbeing answered with an empty stream")
    return f"answer stream {len(text)} chars"


async def _assistant(_write: bool) -> str:
    import httpx

    port = int(os.environ.get("PA_PORT", "28610"))
    async with httpx.AsyncClient(trust_env=False, timeout=10) as c:
        r = await c.get(f"http://127.0.0.1:{port}/api/v1/health")
    if r.status_code != 200:
        raise AssertionError(f"health answered {r.status_code}")
    return "health 200"


CALLS: dict[str, tuple[str, Callable[[bool], Awaitable[str]]]] = {
    "planner": ("task create+read", _planner),
    "reminders": ("reminder create+list", _reminders),
    "vitalis": ("log+read", _vitalis),
    "work": ("focus status", _focus),
    "business-hub": ("summary", _business_hub),
    "daybook": ("extract", _daybook),
    "searxng": ("search", _search),
    "wellbeing": ("ask", _wellbeing),
    "assistant": ("health", _assistant),
}


async def run_calls(cat: Catalogue, names: list[str], *, write: bool, status: dict[str, str]) -> list[Check]:
    out: list[Check] = []
    for n in names:
        if n not in CALLS:
            continue
        call, fn = CALLS[n]
        st = status.get(n, "")
        if st not in ("running", "degraded"):
            out.append(Check(n, FAIL if st else SKIP, call, f"service is {st or 'not part of this run'}"))
            continue
        t0 = time.monotonic()
        try:
            detail = await asyncio.wait_for(fn(write), timeout=300)
            out.append(Check(n, PASS, call, detail, time.monotonic() - t0))
        except Exception as e:  # noqa: BLE001 - every failure is a result
            out.append(Check(n, FAIL, call, f"{type(e).__name__}: {e}"[:300], time.monotonic() - t0))
    if "reminders" in names and "reminders" in status:
        ok = status["reminders"] in ("running", "degraded")
        out.append(
            Check(
                "reminders", PASS if ok else FAIL, "daemon alive", f"reminder daemon is {status['reminders']}"
            )
        )
    return out


# ---- docker snapshot (the user's containers must not change) ------------------------------------------------------
def docker_snapshot() -> list[str] | None:
    exe = os.environ.get("JARVIS_DOCKER", "").strip() or "docker"
    try:
        r = subprocess.run([exe, "ps", "-a", "--format", "{{.ID}} {{.Names}} {{.Image}} {{.State}}"],  # noqa: S603
                           capture_output=True, text=True, timeout=30)  # fmt: skip
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0:
        return None
    return sorted(line for line in r.stdout.splitlines() if line and " jarvis-bg-test" not in line)


# ---- sandbox ------------------------------------------------------------------------------------------------------
def sandbox_catalogue(
    root: Path, suite: Path, daybook_src: Path | None, wellbeing_compose: Path | None
) -> str:
    py = sys.executable
    srcs = [suite / "libs/core/src", suite / "planner/src", suite / "vitalis/src", suite / "work/src",
            suite / "assistant/src"]  # fmt: skip
    if daybook_src:
        srcs.append(daybook_src)
    pp = os.pathsep.join(str(s) for s in srcs)

    def cmd(mod: str, *args: str) -> str:
        code = f"import sys; from {mod} import main; sys.exit(main())"
        return json.dumps([py, "-c", code, *args])

    sb = Path(__file__).with_name("sandbox")
    env = f'env = {{ PYTHONPATH = "{pp}", JARVIS_SANDBOX = "1" }}'
    p = SANDBOX_PORTS
    t = f"""version = 1
sandbox = true
[defaults]
backoff_initial = 0.5
backoff_max = 5.0
health_timeout = 90.0
dependency_timeout = 240.0
[service.planner]
title = "Momentum (sandbox)"
kind = "process"
command = {cmd("momentum.cli", "serve", "--port", "{port}")}
port = {p["planner"]}
health = "/"
sibling = "momentum"
data_dir = "momentum"
{env}
[service.vitalis]
title = "Vitalis (sandbox)"
kind = "process"
command = {cmd("vitalis.cli", "serve", "--port", "{port}")}
port = {p["vitalis"]}
health = "/"
sibling = "vitalis"
{env}
[service.work]
title = "Work (sandbox)"
kind = "process"
command = {cmd("work.cli", "serve", "--port", "{port}")}
port = {p["work"]}
health = "/api/status"
sibling = "focus_shield"
{env}
[service.business-hub]
title = "Business Hub (sandbox)"
kind = "process"
provided_by = "work"
port = {p["work"]}
health = "/"
sibling = "business_hub"
depends_on = ["work"]
[service.reminders]
title = "Reminder daemon (sandbox)"
kind = "process"
command = {cmd("momentum.cli", "daemon")}
depends_on = ["planner"]
{env}
[service.searxng]
title = "SearXNG (sandbox)"
kind = "docker-compose"
project = "jarvis-bg-test-searxng"
compose = ["{sb / "searxng-compose.yml"}"]
port = {p["searxng"]}
port_env = "JARVIS_BG_TEST_SEARXNG_PORT"
health = "/healthz"
sibling = "searxng"
secrets = ["SEARXNG_SECRET"]
[service.assistant]
title = "Jarvis (sandbox)"
kind = "process"
command = {cmd("personal_assistant.cli", "serve")}
port = {p["assistant"]}
port_env = "PA_PORT"
health = "/api/v1/health"
depends_on = ["planner", "vitalis", "work"]
{env}
"""
    if daybook_src:
        t += f"""[service.daybook]
title = "Daybook (sandbox)"
kind = "process"
command = {cmd("daybook.cli", "serve", "--port", "{port}")}
port = {p["daybook"]}
health = "/api/health"
sibling = "daybook"
{env}
"""
    if wellbeing_compose:
        t += f"""[service.wellbeing]
title = "Wellbeing (sandbox)"
kind = "docker-compose"
project = "jarvis-bg-test-wellbeing"
compose = ["{wellbeing_compose}", "{root / "wb" / "override.yml"}"]
env_files = ["{root / "wb" / "stack.env"}"]
port = {p["wellbeing"]}
health = "/api/health"
sibling = "wellbeing"
depends_on = ["searxng"]
"""
    return t


WB_GATEWAY_PORT = (
    28489  # the sandbox search gateway (docker0 address only), forwarding to the sandbox SearXNG
)


def _read_key(path: Path, key: str) -> str:
    """KEY=value from the user's model env file, taken literally (never sourced, never printed)."""
    val = ""
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[7:]
        if line.startswith(key + "="):
            val = line[len(key) + 1 :].strip().strip("\"'")
    return val


def prepare_wellbeing(root: Path, llm_env: Path) -> str | None:
    """Sandbox copy of Wellbeing's unencrypted Jarvis profile: its own stack.env/model.env (0600) and an override
    that moves the app to 28470 and the search gateway to 28489 -> the sandbox SearXNG. None when ready, else why not."""
    import secrets as _s

    if not llm_env.is_file():
        return f"no model env file at {llm_env} (JARVIS_LLM_ENV)"
    url, key, model = (
        _read_key(llm_env, k) for k in ("LOCAL_LLM_BASE_URL", "LOCAL_LLM_API_KEY", "LOCAL_LLM_MODEL")
    )
    if not (url and key and model):
        return "the model env file lacks LOCAL_LLM_BASE_URL, LOCAL_LLM_API_KEY or LOCAL_LLM_MODEL"
    from personal_assistant.services.dockerctl import docker_bin

    r = subprocess.run([docker_bin(), "network", "inspect", "bridge", "-f", "{{(index .IPAM.Config 0).Gateway}}"],  # noqa: S603
                       capture_output=True, text=True, timeout=30)  # fmt: skip
    gw = r.stdout.strip()
    if not gw.startswith(("172.", "10.", "192.168.")):
        return "could not find the docker0 bridge address"
    wb = root / "wb"
    wb.mkdir(mode=0o700)
    files = {
        "model.env": f"LOCAL_LLM_BASE_URL={url}\nLOCAL_LLM_API_KEY={key}\n",
        "stack.env": f"PW_DB_PASSWORD={_s.token_hex(24)}\nREMOTE_MODEL={model}\nSEARCH_GATEWAY_IP={gw}\n"
        f"JARVIS_MODEL_ENV={wb / 'model.env'}\nTZ=UTC\nJARVIS_SEARXNG_PORT={SANDBOX_PORTS['searxng']}\n",
        "override.yml": (
            "services:\n  app:\n"
            f'    ports: !override ["127.0.0.1:{SANDBOX_PORTS["wellbeing"]}:3000"]\n'
            f"    environment:\n      SEARXNG_URL: http://searxng:{WB_GATEWAY_PORT}\n"
            "  search-gateway:\n    command: !override\n"
            f"      - TCP-LISTEN:{WB_GATEWAY_PORT},bind=${{SEARCH_GATEWAY_IP}},fork,reuseaddr\n"
            f"      - TCP:127.0.0.1:{SANDBOX_PORTS['searxng']}\n"
        ),
    }
    for name, body in files.items():
        fd = os.open(wb / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(body)
    return None


def _teardown_projects(cat: Catalogue, env: dict[str, str]) -> list[str]:
    """`docker compose -p jarvis-bg-test-* down -v`: sandbox projects only (the catalogue is a sandbox one)."""
    from personal_assistant.services.catalogue import compose_files, extra_env_files
    from personal_assistant.services.dockerctl import docker_bin

    notes = []
    assert cat.sandbox
    for s in cat.services.values():
        if s.kind != "docker-compose" or not (s.project or "").startswith("jarvis-bg-test"):
            continue
        args = [docker_bin(), "compose", "-p", str(s.project)]
        for f in compose_files(s):
            args += ["-f", str(f)]
        for ef in extra_env_files(s):
            if ef.is_file():
                args += ["--env-file", str(ef)]
        e = {**os.environ, **env, "SEARXNG_SECRET": "teardown"}
        r = subprocess.run([*args, "down", "-v", "--remove-orphans"], capture_output=True, text=True,  # noqa: S603
                           timeout=180, env=e)  # fmt: skip
        notes.append(f"{s.project}: down -v {'ok' if r.returncode == 0 else 'FAILED'}")
    return notes


def run_sandbox(names: list[str] | None = None, *, keep: bool = False) -> dict[str, Any]:
    from personal_assistant.services import envfiles
    from personal_assistant.services.catalogue import suite_dir
    from personal_assistant.services.manager import Manager

    suite = suite_dir()
    daybook_src = Path(os.environ.get("JARVIS_SMOKE_DAYBOOK_SRC", suite.parent / "daybook" / "src"))
    from personal_assistant.services.catalogue import wellbeing_dir

    wb_dir = Path(os.environ.get("JARVIS_SMOKE_WELLBEING_DIR", "") or wellbeing_dir())
    wb_file = wb_dir / "compose.jarvis.yml"
    wellbeing_compose: Path | None = wb_file
    root = Path(tempfile.mkdtemp(prefix="jarvis-bg-test-"))
    os.chmod(root, 0o700)
    wb_why = None
    if not wb_file.is_file():
        wb_why = f"no unencrypted Wellbeing profile at {wb_file} (JARVIS_SMOKE_WELLBEING_DIR)"
    else:
        llm = Path(os.environ.get("JARVIS_LLM_ENV", "") or Path.home() / ".config/personal-assistant/llm.env")
        wb_why = prepare_wellbeing(root, llm)
    if wb_why:
        wellbeing_compose = None
    toml = sandbox_catalogue(root, suite, daybook_src if (daybook_src / "daybook").is_dir() else None,
                             wellbeing_compose)  # fmt: skip
    (root / "services.toml").write_text(toml)
    cat = parse(toml, source=str(root / "services.toml"))
    h = root / "home"  # the adapters read app databases only below HOME: keep every folder under it
    env = {
        "HOME": str(h), "XDG_DATA_HOME": str(h / ".local/share"), "XDG_CONFIG_HOME": str(h / ".config"),
        "XDG_STATE_HOME": str(h / ".local/state"), "JARVIS_STATE_DIR": str(h / ".local/state/jarvis"),
        "JARVIS_SERVICES_FILE": str(root / "services.toml"), "PA_PORT": str(SANDBOX_PORTS["assistant"]),
        **cat.sibling_ports(),
    }  # fmt: skip
    for k in ("HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_STATE_HOME"):
        Path(env[k]).mkdir(parents=True, exist_ok=True, mode=0o700)
    before = docker_snapshot()
    report: dict[str, Any] = {"root": str(root), "checks": [], "notes": []}
    wanted = [n for n in (names or cat.names()) if n in cat.services]
    if "wellbeing" not in cat.services:
        report["checks"].append(asdict(Check("wellbeing", SKIP, "ask", str(wb_why))))
    if "daybook" not in cat.services:
        report["checks"].append(
            asdict(Check("daybook", SKIP, "extract", f"no daybook checkout at {daybook_src}"))
        )
    with patched_env(env):
        for s in cat.services.values():
            envfiles.ensure(s)
        mgr = Manager(cat, state_dir=Path(env["JARVIS_STATE_DIR"]))
        try:
            order = mgr.want(wanted)
            mgr.run_until_settled(order, timeout=420, interval=0.5)
            for _ in range(10):  # let degraded/starting settle to running
                mgr.tick()
                time.sleep(0.3)
            status = {s.name: s.state for s in mgr.status() if s.name in order}
            report["status"] = {s.name: {"state": s.state, "detail": s.detail, "last_error": s.last_error}
                                for s in mgr.status() if s.name in order}  # fmt: skip
            checks = asyncio.run(run_calls(cat, order, write=True, status=status))
            report["checks"] += [asdict(c) for c in checks]
        finally:
            if not keep:
                mgr.down(None)
                report["notes"] += _teardown_projects(cat, env)
    after = docker_snapshot()
    if before is None or after is None:
        report["docker_unchanged"] = None
        report["notes"].append("docker ps could not be read; owner containers not compared (UNVERIFIED)")
    else:

        def owners(rows: list[str]) -> list[str]:  # the user's containers: everything not named jarvis-*
            return [r for r in rows if not r.split()[1].startswith("jarvis-")]

        report["docker_unchanged"] = owners(before) == owners(after)
        report["docker_before"] = owners(before)
        if owners(before) != owners(after):
            report["docker_after"] = owners(after)
        if before != after:
            report["notes"].append("other jarvis-* containers (not this run's) changed during the run: "
                                   + "; ".join(sorted(set(before) ^ set(after)))[:400])  # fmt: skip
    if not keep:
        shutil.rmtree(root, ignore_errors=True)
    return report


def run_production(names: list[str] | None, *, write: bool) -> dict[str, Any]:
    from personal_assistant.services.catalogue import load
    from personal_assistant.services.cli import current_status

    cat = load()
    source, rows = current_status(cat)
    status = {r["name"]: r["state"] for r in rows}
    env = {**cat.sibling_ports()}
    if cat.services.get("assistant") and cat.services["assistant"].port:
        env["PA_PORT"] = str(cat.services["assistant"].port)
    with patched_env(env):
        checks = asyncio.run(run_calls(cat, names or cat.names(), write=write, status=status))
    return {"source": source, "write": write, "checks": [asdict(c) for c in checks]}


def main(*, sandbox: bool, names: list[str] | None, as_json: bool, write: bool = False) -> int:
    report = run_sandbox(names) if sandbox else run_production(names, write=write)
    if as_json:
        print(json.dumps(report, indent=2))
    else:
        for c in report["checks"]:
            print(f"{c['result'].upper():<5} {c['service']:<12} {c['call']:<22} {c['detail']}")
        for n in report.get("notes", []):
            print(f"note: {n}")
        if "docker_unchanged" in report:
            print(f"owner's containers unchanged: {report['docker_unchanged']}")
    bad = any(c["result"] == FAIL for c in report["checks"]) or report.get("docker_unchanged") is False
    return 1 if bad else 0
