"""Render jarvis.service: the one systemd user unit that runs every Jarvis service. Standard library only.

    python -m personal_assistant.services.unit --pa /path/to/venv/bin/pa [--marker LINE]

Type=notify: `pa services run` sends READY=1 once every start-at-login service has settled (running, degraded or a
reported failure) and WATCHDOG=1 on every loop, so systemd restarts a hung manager too. Restart=always with backoff:
the manager itself restarts failed services; systemd restarts the manager. KillMode=mixed: SIGTERM reaches the manager,
which stops its processes in reverse order; docker containers are NOT stopped (they come back after a reboot through
`restart: unless-stopped`).
"""

from __future__ import annotations

import re
import sys

UNIT_NAME = "jarvis.service"
_SAFE = re.compile(r"\A/[A-Za-z0-9_./-]+\Z")


class UnitError(ValueError):
    pass


def render(pa: str, *, marker: str = "", suite: str = "") -> str:
    if not _SAFE.match(pa):
        raise UnitError("the pa path must be absolute and contain only letters, digits, _ . / -")
    if suite and not _SAFE.match(suite):
        raise UnitError("the suite path must be absolute and contain only letters, digits, _ . / -")
    head = f"{marker}\n" if marker else ""
    env_suite = f"Environment=JARVIS_SUITE_DIR={suite}\n" if suite else ""
    return f"""{head}[Unit]
Description=Jarvis: runs every app Jarvis uses in the background (pa services run)
Documentation=man:systemd.service(5)
After=default.target
StartLimitIntervalSec=0

[Service]
Type=notify
NotifyAccess=main
ExecStart={pa} services run
Restart=always
RestartSec=5
RestartSteps=6
RestartMaxDelaySec=120
TimeoutStartSec=600
TimeoutStopSec=150
WatchdogSec=120
KillMode=mixed
Environment=PYTHONUNBUFFERED=1
Environment=OMP_NUM_THREADS=2
Environment=OPENBLAS_NUM_THREADS=2
{env_suite}Nice=5
NoNewPrivileges=yes
LimitCORE=0

[Install]
WantedBy=default.target
"""


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="jarvis-unit")
    p.add_argument("--pa", required=True)
    p.add_argument("--marker", default="")
    p.add_argument("--suite", default="")
    a = p.parse_args(argv)
    try:
        sys.stdout.write(render(a.pa, marker=a.marker, suite=a.suite))
    except UnitError as e:
        print(f"jarvis-unit: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
