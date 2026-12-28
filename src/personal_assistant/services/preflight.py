"""Preflight: can every service start NON-INTERACTIVELY (no passphrase, keyring or unlock prompt)?

Checks per service (each finding has a level, a one-line message and a fix hint; secret values are never read into a
message):
- program: the command's program exists and is executable (process services);
- compose: each compose file exists; docker is installed; the Docker daemon starts at boot (`systemctl is-enabled
  docker`, read-only; enabling it needs sudo, so it is reported, never done);
- unencrypted: no encryption that needs a person at start:
    * git-crypt: `filter=git-crypt` in .gitattributes, or a file starting with the git-crypt header;
    * sops: a YAML/JSON/ENV file holding `sops:`/`"sops":` metadata with ENC[...] values;
    * password-gated volumes: a compose file (or one it includes) using gocryptfs, cryptsetup/LUKS, /dev/fuse with
      SYS_ADMIN, or SECURE_MODE: "true" (Project Wellbeing's vault edition: a password after every restart);
    * encrypted mounts: the data folder sits on ecryptfs, gocryptfs, encfs, cryfs or securefs (/proc/self/mountinfo);
    * keyring/unlock: the command line or env asks for a passphrase (`--passphrase`, `*_PASSPHRASE` with no value);
- secrets: the env file exists, is 0600 and has every listed name (`pa services doctor --fix` creates it);
- conflicts: a unit listed in conflicts_with_units is active (systemctl --user is-active, read-only).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from personal_assistant.services import envfiles
from personal_assistant.services.catalogue import Catalogue, ServiceSpec, argv, compose_files, extra_env_files
from personal_assistant.services.dockerctl import daemon_enabled, docker_bin, systemctl_bin

OK, WARN, FAIL = "ok", "warn", "fail"
GITCRYPT_MAGIC = b"\x00GITCRYPT\x00"
ENCRYPTED_FS = ("ecryptfs", "fuse.gocryptfs", "fuse.encfs", "fuse.cryfs", "fuse.securefs", "fuse.sshfs-crypt")
_COMPOSE_LOCKED = (
    (re.compile(r"gocryptfs", re.I), "a gocryptfs vault"),
    (re.compile(r"cryptsetup|luksOpen|\bluks\b", re.I), "a LUKS volume"),
    (
        re.compile(r"^[ \t]*SECURE_MODE:[ \t]*[\"']?true", re.I | re.M),
        "SECURE_MODE (unlock with a password after every start)",
    ),
    (re.compile(r"/dev/fuse"), "a FUSE device (an encrypted mount inside the container)"),
)
_SOPS = re.compile(rb"(^sops:|\"sops\"\s*:|^sops_[a-z_]+=)", re.M)
_SCAN_SUFFIXES = (".yml", ".yaml", ".json", ".env", ".toml", ".ini")
MAX_SCAN_FILES = 4000


@dataclass(frozen=True)
class Finding:
    service: str
    check: str
    level: str
    message: str
    hint: str = ""


def _f(s: ServiceSpec, check: str, level: str, msg: str, hint: str = "") -> Finding:
    return Finding(s.name, check, level, msg, hint)


# ---- encryption scanners ------------------------------------------------------------------------------------------
def scan_tree(root: Path) -> list[str]:
    """Reasons this folder needs a key or password to be usable. Bounded walk; skips .git, node_modules, venvs."""
    reasons: list[str] = []
    ga = root / ".gitattributes"
    try:
        if ga.is_file() and re.search(r"filter\s*=\s*git-crypt", ga.read_text(errors="replace")):
            reasons.append(f"git-crypt is configured in {ga} (files are encrypted until `git-crypt unlock`)")
    except OSError:
        pass
    seen = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            d for d in dirnames if d not in {".git", "node_modules", ".venv", "venv", "__pycache__", ".next"}
        ]
        for fn in filenames:
            seen += 1
            if seen > MAX_SCAN_FILES:
                return reasons
            p = Path(dirpath) / fn
            try:
                if p.is_symlink() or not p.is_file():
                    continue
                with open(p, "rb") as fh:
                    head = fh.read(4096)
            except OSError:
                continue
            if head.startswith(GITCRYPT_MAGIC):
                reasons.append(f"{p} is git-crypt encrypted (locked)")
            elif fn.endswith(_SCAN_SUFFIXES) and b"ENC[" in head and _SOPS.search(head):
                reasons.append(f"{p} is a sops-encrypted file (needs a key to decrypt)")
            if len(reasons) >= 5:
                return reasons
    return reasons


def _includes(path: Path) -> list[Path]:
    """Compose files a compose file pulls in with `include:` (one level is enough for the lists we use)."""
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return []
    out: list[Path] = []
    inside = False
    for line in text.splitlines():  # line by line: no regex over the whole file (ReDoS gate)
        if line.rstrip() == "include:":
            inside = True
            continue
        if not inside:
            continue
        item = line.strip()
        if not item.startswith("-"):
            if item and not line[:1].isspace():
                break  # the next top-level key
            continue
        item = item[1:].strip().strip("\"'")
        if item.startswith("path:"):
            item = item[5:].strip().strip("\"'")
        for part in item.strip("[]").split(","):
            part = part.strip().strip("\"'")
            if part.endswith((".yml", ".yaml")):
                out.append(path.parent / part)
    return out


def scan_compose(files: Iterable[Path]) -> list[str]:
    reasons: list[str] = []
    todo = list(files)
    done: set[Path] = set()
    while todo:
        f = todo.pop()
        if f in done or len(done) > 20:
            continue
        done.add(f)
        try:
            text = f.read_text(errors="replace")
        except OSError:
            continue
        for rx, what in _COMPOSE_LOCKED:
            if rx.search(text):
                reasons.append(f"{f.name} uses {what}")
        todo.extend(_includes(f))
    return sorted(set(reasons))


def mount_fs_type(path: Path) -> str | None:
    """The filesystem type of the mount holding `path` (longest mountpoint prefix in /proc/self/mountinfo)."""
    try:
        lines = Path("/proc/self/mountinfo").read_text().splitlines()
    except OSError:
        return None
    try:
        target = str(path.resolve())
    except OSError:
        target = str(path)
    best, fstype = "", None
    for line in lines:
        left, _, right = line.partition(" - ")
        parts = left.split()
        if len(parts) < 5 or not right:
            continue
        mp = parts[4].replace("\\040", " ")
        if (target == mp or target.startswith(mp.rstrip("/") + "/")) and len(mp) >= len(best):
            best, fstype = mp, right.split()[0]
    return fstype


def data_home() -> Path:
    raw = os.environ.get("XDG_DATA_HOME", "").strip()
    return Path(raw) if raw and os.path.isabs(raw) else Path.home() / ".local" / "share"


# ---- per-service checks -------------------------------------------------------------------------------------------
def _program(s: ServiceSpec) -> list[Finding]:
    if s.provided_by or not s.command:
        return []
    cmd = argv(s)
    exe = cmd[0]
    path = Path(exe) if "/" in exe else (Path(w) if (w := shutil.which(exe)) else None)
    if path is None or not path.is_file() or not os.access(path, os.X_OK):
        return [_f(s, "program", FAIL, f"{exe} not found or not executable",
                   "install the app into Jarvis's environment (README, Connect other apps)")]  # fmt: skip
    joined = " ".join(cmd).lower()
    if "--passphrase" in joined or "--password" in joined or "unlock" in joined:
        return [_f(s, "unencrypted", FAIL, "its command asks for a passphrase or unlock",
                   "use a command that starts without a password")]  # fmt: skip
    return [_f(s, "program", OK, f"{path}")]


def _compose(s: ServiceSpec) -> list[Finding]:
    if s.kind != "docker-compose":
        return []
    out: list[Finding] = []
    files = compose_files(s)
    missing = [f for f in files if not f.is_file()]
    if missing:
        hint = (
            "clone Project Wellbeing there (README, Connect other apps) or set JARVIS_WELLBEING_DIR"
            if "repos" in str(missing[0])
            else "this compose file ships with this repository; update the checkout"
        )
        out.append(_f(s, "compose", FAIL, f"compose file {missing[0]} not found", hint))
    else:
        out.append(_f(s, "compose", OK, ", ".join(str(f) for f in files)))
        reasons = scan_compose(files)
        if reasons:
            out.append(_f(s, "unencrypted", FAIL, "needs unlock at start: " + "; ".join(reasons),
                          "use a compose file that needs no unlock step"))  # fmt: skip
        roots = {f.parent for f in files}
        tree = [r for root in sorted(roots) for r in scan_tree(root)]
        if tree:
            out.append(_f(s, "unencrypted", FAIL, "locked files: " + "; ".join(tree[:3]),
                          "decrypt once (git-crypt unlock / sops -d) into a plain checkout, or drop the encryption"))  # fmt: skip
        elif not reasons:
            out.append(_f(s, "unencrypted", OK, "no git-crypt, sops or password-gated volume found"))
    exe = docker_bin()
    if shutil.which(exe) is None and not Path(exe).is_file():
        out.append(_f(s, "docker", FAIL, "docker not found", "install Docker Engine with the compose plugin"))
    return out


def _restart_policy(cat: Catalogue, s: ServiceSpec) -> list[Finding]:
    """Containers that exist must come back after a reboot: `docker inspect` on this project's own containers."""
    if s.kind != "docker-compose" or not all(f.is_file() for f in compose_files(s)):
        return []
    from personal_assistant.services.dockerctl import OK_POLICIES, DockerRefused, JarvisDocker

    try:
        pol = JarvisDocker(cat, state_dir=Path("/nonexistent")).restart_policies(s.name)
    except (DockerRefused, OSError, ValueError) as e:
        return [_f(s, "restart", WARN, f"could not read restart policies: {str(e)[:200]}")]
    if not pol:
        return [_f(s, "restart", OK, "no containers yet (up applies restart: unless-stopped)")]
    bad = {c: p for c, p in pol.items() if p not in OK_POLICIES}
    if bad:
        return [_f(s, "restart", WARN, "will not come back after a reboot: " + ", ".join(f"{c}={p}" for c, p in bad.items()),
                   f"pa services restart {s.name} (re-applies restart: unless-stopped)")]  # fmt: skip
    return [_f(s, "restart", OK, f"{len(pol)} container(s) restart unless-stopped")]


def _unencrypted_data(s: ServiceSpec) -> list[Finding]:
    if not s.data_dir:
        return []
    d = data_home() / s.data_dir
    fs = mount_fs_type(d if d.exists() else data_home())
    if fs and fs in ENCRYPTED_FS:
        return [_f(s, "unencrypted", FAIL, f"its data folder {d} is on an encrypted mount ({fs}) that needs unlocking",
                   "move the data folder to a plain disk, or set XDG_DATA_HOME for jarvis.service")]  # fmt: skip
    if s.kind == "process" and s.command:
        if d.is_dir() and (r := scan_tree(d)):
            return [
                _f(
                    s,
                    "unencrypted",
                    FAIL,
                    "; ".join(r[:2]),
                    "decrypt the data once; Jarvis starts without keys",
                )
            ]
        return [_f(s, "unencrypted", OK, f"data folder {d} needs no unlock")]
    return []


def _setup_files(s: ServiceSpec) -> list[Finding]:
    """Env files the app's own setup writes (Wellbeing: scripts/jarvis-up.sh): present, ours, 0600. Never read here."""
    out = []
    for p in extra_env_files(s):
        bad = envfiles.check_file(p)
        if bad is None:
            out.append(_f(s, "secrets", OK, f"{p} (0600, written by its setup; not printed)"))
        elif bad == "missing":
            out.append(
                _f(s, "secrets", FAIL, f"{p} not created yet", f"run once: {s.setup}" if s.setup else "")
            )
        else:
            out.append(_f(s, "secrets", FAIL, bad, f"fix it, or re-run: {s.setup}" if s.setup else ""))
    return out


def _secrets(s: ServiceSpec) -> list[Finding]:
    st = envfiles.state(s)
    if st.state == "none":
        return []
    if st.state == "ok":
        return [_f(s, "secrets", OK, f"{st.path} (0600, {len(s.secrets)} value(s), not printed)")]
    if st.state == "unsafe":
        return [
            _f(
                s,
                "secrets",
                FAIL,
                st.detail,
                "fix the file mode/owner, or remove it and run pa services doctor --fix",
            )
        ]
    return [
        _f(
            s,
            "secrets",
            FAIL,
            f"{st.path}: {st.detail}",
            "run: pa services doctor --fix (generates it, mode 600)",
        )
    ]


def _active(unit: str) -> str:
    try:
        r = subprocess.run(
            [systemctl_bin(), "--user", "is-active", unit], capture_output=True, text=True, timeout=10
        )  # noqa: S603
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    return (r.stdout.strip().splitlines() or ["unknown"])[0]


def _conflicts(s: ServiceSpec) -> list[Finding]:
    """An old copy of the same app still running as its own unit (same data folder, same jobs, or the microphone):
    this service waits (FAIL = blocked) until the user retires it. Queried only; Jarvis never stops it."""
    out: list[Finding] = []
    for u in s.conflicts_with_units:
        if _active(u) == "active":
            out.append(_f(s, "conflict", FAIL,
                          f"{u} is active: an old copy of this app (same data, same jobs or the microphone) still runs",
                          f"retire it first: systemctl --user disable --now {u} (Jarvis never stops it for you)"))  # fmt: skip
    return out


def _vault() -> list[Finding]:
    """The assistant's own memory vault: encrypted at rest with a key FILE (no prompt), so it never blocks a start."""
    if os.environ.get("PA_VAULT_KEY_FILE"):
        return [Finding("assistant", "unencrypted", WARN,
                        "PA_VAULT_KEY_FILE is set: remembered facts are sealed with a key file (no prompt at start)",
                        "you asked for unencrypted apps: unset PA_VAULT_KEY_FILE after `pa vault` export if wanted")]  # fmt: skip
    return []


def speech(cat: Catalogue, names: list[str] | None = None) -> list[Finding]:
    """Speech that runs on the CPU although this machine has an NVIDIA GPU (3 to 5 times slower, and a missing
    package or model is skipped silently at run time). `pa services doctor` only: it asks nvidia-smi and loads the speech
    libraries, too much for every service start. A warning, never a block: voice works on the CPU."""
    s = cat.services.get("voice")
    if s is None or not s.enabled or (names is not None and "voice" not in names):
        return []
    try:
        from personal_assistant.voice import cuda, select
        from personal_assistant.voice import models as mm

        hw = select.detect_hardware()
        if hw.system != "Linux" or not hw.gpu_name:
            return []
        plan, manifest = select.plan_engines(hw), mm.load_manifest()
        first = {"recogniser": plan.stt[0], "voice": plan.tts[0]}
        on_cpu = [k for k, c in first.items() if c.device != "cuda"]
        wanted = {c.model for c in first.values() if c.device == "cuda" and c.model in manifest}
        no_libs = cuda.missing_libs() if first["recogniser"].device == "cuda" else []
        missing = sorted(m for m in wanted if not mm.model_dir(manifest[m]).is_dir())
    except Exception as e:  # noqa: BLE001 - a check that cannot run is said, never a crash of the doctor
        return [_f(s, "speech", WARN, f"could not check where speech runs ({type(e).__name__})")]
    if no_libs:  # the plan says GPU, but the first call would fail and voice falls back to the CPU
        return [_f(s, "speech", WARN, f"the recogniser runs on the CPU although this machine has a {hw.gpu_name}: "
                   f"CUDA library missing: {', '.join(no_libs)}",
                   "./install.sh --native-audio")]  # fmt: skip
    if missing:
        return [_f(s, "speech", WARN, f"speech runs on the CPU although this machine has a {hw.gpu_name}: "
                   f"model(s) not downloaded: {', '.join(missing)}", f"pa models fetch {' '.join(missing)}")]  # fmt: skip
    if not on_cpu:
        return [_f(s, "speech", OK, f"speech runs on the {hw.gpu_name}")]
    what = f"{' and '.join(on_cpu)} on the CPU although this machine has a {hw.gpu_name}"
    if hw.cuda_devices and not hw.cuda_usable:
        return [_f(s, "speech", WARN, f"{what}: only {hw.vram_free_mb} MiB of GPU memory is free right now",
                   "close what uses the GPU, then restart voice: pa services restart voice")]  # fmt: skip
    if on_cpu == ["voice"] and os.environ.get("PA_TTS_CPU") == "1":
        return [_f(s, "speech", OK, "the voice is kept on the CPU by PA_TTS_CPU=1")]
    return [_f(s, "speech", WARN, f"{what}: the GPU speech packages are not installed",
               "./install.sh --native-audio")]  # fmt: skip


def run(cat: Catalogue, names: list[str] | None = None) -> list[Finding]:
    out: list[Finding] = []
    for n in cat.order(names):
        s = cat.services[n]
        if not s.enabled:
            out.append(
                _f(s, "enabled", WARN, "disabled in services.toml", f"set enabled = true under [service.{n}]")
            )
            continue
        out += (
            _program(s) + _compose(s) + _unencrypted_data(s) + _secrets(s) + _setup_files(s) + _conflicts(s)
        )
        if not any(f.service == n and f.level == FAIL for f in out):
            out += _restart_policy(cat, s)
    if any(s.kind == "docker-compose" and s.enabled for s in cat.services.values()):
        word, hint = daemon_enabled()
        out.append(
            Finding(
                "docker",
                "boot",
                OK if word == "enabled" else WARN,
                f"systemctl is-enabled docker: {word}",
                hint,
            )
        )
    if names is None or "assistant" in names:
        out += _vault()
    return out


def blocking(findings: list[Finding]) -> dict[str, list[Finding]]:
    """service -> its FAIL findings (a service with one cannot start in the background)."""
    out: dict[str, list[Finding]] = {}
    for f in findings:
        if f.level == FAIL:
            out.setdefault(f.service, []).append(f)
    return out
