"""The nine wizard steps. Each shows what it will do before it does it, is safe to run twice, and can be skipped.

Step functions never print a secret: keys are registered with the UI scrubber the moment they are read.
"""

from __future__ import annotations

import asyncio
import hmac
import re
import shutil
import sys
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from personal_assistant import llm_host, paths
from personal_assistant.config import ConfigError, LLMConfig, load_llm_config
from personal_assistant.firstrun import files
from personal_assistant.firstrun.deps import Deps
from personal_assistant.firstrun.ui import UI
from personal_assistant.llm_url import LLMURLRefused, check_llm_endpoint
from personal_assistant.security import advice_setup

ENV_NAME = re.compile(r"^[A-Z_][A-Z0-9_]{0,63}$")
MAX_TRIES = 3


@dataclass
class StepResult:
    status: str  # done | already | skipped | refused | failed
    detail: str = ""


@dataclass
class Ctx:
    ui: UI
    deps: Deps
    explicit: bool = False  # the user named this step (`--step`)


def pa_cmd() -> str:
    return "pa" if shutil.which("pa") else f"{sys.executable} -m personal_assistant.cli"


def load_cfg(deps: Deps) -> tuple[LLMConfig | None, str | None]:
    try:
        return load_llm_config(deps.env), None
    except ConfigError as exc:
        return None, str(exc)


# ---- 1 environment -----------------------------------------------------------------------------------------------


def step_environment(ctx: Ctx) -> StepResult:
    ui = ctx.ui
    ver = sys.version_info
    ui.say(
        f"Python {ver.major}.{ver.minor}.{ver.micro}: "
        + ("ok" if ver >= (3, 11) else "too old, 3.11 or newer is needed")
    )
    ui.say(
        "Virtual environment: "
        + (
            "yes"
            if sys.prefix != getattr(sys, "base_prefix", sys.prefix)
            else "no (works, but a venv keeps it tidy)"
        )
    )
    if ver < (3, 11):
        return StepResult("failed", "Python is too old")
    db = paths.db_path()
    if db.exists():
        ui.say("Database: present.")
    elif not ui.interactive:
        ui.say("Database: not created yet (run `pa setup` in a terminal, or start `pa serve` once).")
    else:
        ui.say(
            f"Database: not created yet. I will create an empty one under {db.parent} (private folder, owner only)."
        )
        if ui.confirm("Create the database now?", default=True, allow_yes_flag=True):
            ctx.deps.db_factory().close()
            ui.say("Database created.")
        else:
            ui.say("Left for later; `pa serve` creates it too.")
    try:
        from personal_assistant.security import vault

        on = bool(ctx.deps.env.get(vault.ENV_KEY_FILE))
    except Exception:  # noqa: BLE001 - vault module problems must not stop first-run
        on = False
    ui.say("Vault (encrypted memories): " + ("enabled" if on else "off (optional, see SECURITY.md)"))
    return StepResult("done")


# ---- 2 model -----------------------------------------------------------------------------------------------------


def _ask_url(ui: UI) -> tuple[str, str] | None:
    for _ in range(MAX_TRIES):
        raw = ui.ask("Model endpoint URL (an OpenAI-style /v1 address, Enter to skip): ")
        if not raw:
            return None
        try:
            cls = check_llm_endpoint(raw)
        except LLMURLRefused as exc:
            ui.say(f"That address is refused: {exc}.")  # the message never echoes the URL
            continue
        if cls == "lan":
            ui.say(
                "Warning: this is plain http on your LAN. Your prompts, the replies and the API key cross the network in "
                "clear text, so anyone on that network can read them. That is a fair trade on a home LAN you control; "
                "use https if the LAN is shared or untrusted."
            )
            if not ui.confirm("Continue with plain http on your LAN?", default=False):
                return None
        elif cls == "https":
            ui.say("This is a remote host: your prompts and any context you allow leave this computer.")
        else:
            ui.say("This model runs on this computer.")
        return raw, cls
    ui.say("Skipping the model for now.")
    return None


def _ask_key(ui: UI, deps: Deps) -> str | None:
    for _ in range(MAX_TRIES):
        name = ui.ask(
            "Environment variable that holds the API key (Enter to type it hidden, 'none' for no key): "
        )
        if name.lower() == "none":
            return ""
        if not name:
            return ui.ask_secret("API key (hidden, Enter for none): ")
        if not ENV_NAME.match(name):
            ui.say("That is not a valid variable name (capital letters, digits and underscores).")
            continue
        val = deps.env.get(name, "")
        if val:
            ui.add_secret(val)
            return val
        ui.say(f"{name} is not set in this shell; type the key instead (hidden).")
        return ui.ask_secret("API key (hidden, Enter for none): ")
    return None


def step_model(ctx: Ctx) -> StepResult:
    ui, deps = ctx.ui, ctx.deps
    cfg, err = load_cfg(deps)
    if err:
        ui.say(f"The current model settings cannot be used: {err}.")
        if not ui.confirm("Replace the current model settings?", default=False):
            return StepResult("failed", err)
    elif cfg is not None:
        host = urlsplit(cfg.base_url).hostname or "?"
        ui.say(
            f"Model already set: {host} ({advice_setup.host_label(check_llm_endpoint(cfg.base_url))}), model {cfg.model or '(default)'}."
        )
        if not ctx.explicit or not ui.confirm("Replace the current model settings?", default=False):
            return StepResult("already")
    got = _ask_url(ui)
    if got is None:
        return StepResult("skipped", "no model chosen")
    url, _cls = got
    key = _ask_key(ui, deps)
    if key is None:
        return StepResult("skipped", "no key chosen")
    model = ui.ask("Model name (Enter to let the server tell me): ")
    if not model:
        names = deps.probe.list_models(url, key)
        if not names:
            ui.say("The server listed no models; type the name next time (`pa setup --step model`).")
            return StepResult("skipped", "no model name")
        model = names[0]
        ui.say(f"Using the first model the server lists: {model}.")
    ui.say(
        "Next: one tiny test message ('reply ok') goes to that server, with the key, to check it answers. No notes or personal data are sent."
    )
    ok = True
    if ui.confirm("Send one tiny test message now?", default=True, allow_yes_flag=True):
        res = deps.probe.ping(url, key, model)
        ok = res.ok
        ui.say(("Test passed: " if res.ok else "Test failed: ") + res.detail + ".")
    if not ok and not ui.confirm("The test failed. Save these settings anyway?", default=False):
        return StepResult("skipped", "test failed, nothing saved")
    ui.say(
        f"I will write {files.llm_env_path()} (owner-only, mode 0600) with the address, the model name and the key. The key is never shown."
    )
    if not ui.confirm("Write these settings now?", default=True, allow_yes_flag=True):
        return StepResult("skipped", "not written")
    try:
        files.write_llm_env(url, key, model)
    except (files.FileError, OSError) as exc:
        ui.say(f"Could not write the settings: {exc}.")
        return StepResult("failed", "write failed")
    ui.say("Saved.")
    if any(deps.env.get(k) for k in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL")):
        ui.say("Note: LLM_* variables set in your environment win over this file.")
    return StepResult("done")


# ---- 3 helpline region -------------------------------------------------------------------------------------------


def step_region(ctx: Ctx) -> StepResult:
    from personal_assistant.agent import crisis

    ui = ctx.ui
    env_val = (ctx.deps.env.get("PA_SAFETY_REGION") or "").strip().upper()
    cur = files.read_region() or (env_val if env_val in crisis.REGIONS else None)
    if cur:
        ui.say(f"Helpline region already set: {cur}.")
        return StepResult("already")
    ui.say(
        "If a message ever looks like a crisis, the assistant shows helpline numbers for your region instead of asking the model."
    )
    ui.say("It never guesses a country. Choices:")
    for code in crisis.REGIONS:
        ui.say(f"  {code:6} {crisis.card_for(code).lines[0]}")
    for _ in range(MAX_TRIES):
        code = ui.ask("Your region code (US, IN, ...; Enter to skip): ").upper()
        if not code:
            ui.say(
                "Skipped. Until you set it, crisis messages show both the India and the US numbers; set it with `pa setup --step region`."
            )
            return StepResult("skipped", "no region chosen")
        if code not in crisis.REGIONS:
            ui.say(f"{code} is not one of: {', '.join(crisis.REGIONS)}.")
            continue
        ui.say(
            f'I will add `[safety] region = "{code}"` to {files.config_toml()} and leave everything else alone.'
        )
        try:
            files.write_region(code)
        except (files.FileError, OSError) as exc:
            ui.say(f"Not written: {exc}.")
            return StepResult("failed", "config not writable")
        ui.say("Saved.")
        return StepResult("done")
    return StepResult("skipped", "no valid region")


# ---- 4 login -----------------------------------------------------------------------------------------------------


def step_login(ctx: Ctx) -> StepResult:
    ui, pa = ctx.ui, pa_cmd()
    ui.say(
        "The console signs you in with a one-time link that works once, for 60 seconds. I do not create one now."
    )
    ui.say(
        "To open it, run either of these (they print no token; `window` hands it to the browser through a private file):"
    )
    ui.say(f"  {pa} console window      # the Jarvis Console in its own window")
    ui.say(f"  {pa} open                # the assistant in your browser")
    ui.say(
        "Start the assistant first with `pa serve` or as a service (step 8). On Linux run `loginctl enable-linger $USER` once so it survives logout."
    )
    return StepResult("done")


# ---- 5 advice setup (consent) ------------------------------------------------------------------------------------


def step_advice(ctx: Ctx) -> StepResult:
    ui, deps = ctx.ui, ctx.deps
    cfg, _err = load_cfg(deps)
    if cfg is None:
        ui.say("Advice setup needs a model first. Skipped; run `pa setup --step advice` after step 2.")
        return StepResult("skipped", "no model")
    prev = (llm_host.current(), llm_host.current_class())
    try:
        llm_host.set_from_url(cfg.base_url)
        host = llm_host.current()
        if host is None:
            return StepResult("skipped", "model address refused")
        conn = deps.db_factory()
        st = advice_setup.status(conn)
        if st["reason"] == "ok" and any(st["effective"].get(c) for c in ("health", "relationship")):
            ui.say(
                f"Advice context is already on for this model host ({', '.join(st['categories'])}). Revoke any time with `pa advice revoke`."
            )
            return StepResult("already")
        ui.say("Advice setup (optional, off unless you say yes).")
        ui.say(
            "Health and relationship notes are the most personal things the assistant stores. By default they are never sent to the model."
        )
        ui.say(
            "If you allow them, the assistant may include stored health or relationship context in what it sends to the model when you ask for advice."
        )
        ui.say(
            "The permission is bound to this model host only. If the model moves to another host, it switches off until you do this again."
        )
        ui.say(
            "If the model is reached over plain http on a LAN, that context crosses your network in clear text; use https if the LAN is shared or untrusted."
        )
        hostname = (urlsplit(cfg.base_url).hostname or "").lower()
        ui.say(f"This model host: {hostname} ({advice_setup.host_label(llm_host.current_class())}).")
        if not ui.confirm(
            "Let the assistant use your health and relationship notes with this model?", default=False
        ):
            ui.say("Left off (the default). Change it any time with `pa advice setup`.")
            return StepResult("done", "left off")
        cats, _h, _g = _stored(conn)
        chosen = {
            c for c in advice_setup.ADVICE_CATEGORIES if cats.get(c) and c not in ("health", "relationship")
        }
        for c in ("health", "relationship"):
            if ui.confirm(f"Allow {c} context?", default=False):
                chosen.add(c)
        if not chosen & {"health", "relationship"}:
            ui.say("Nothing chosen; nothing changed.")
            return StepResult("done", "left off")
        typed = ui.ask(f"Type the host name to confirm ({hostname}): ").lower()
        if not hostname or not hmac.compare_digest(typed.encode(), hostname.encode()):
            ui.say("That does not match the host name. Nothing was changed.")
            return StepResult("skipped", "confirmation did not match")
        try:
            res = advice_setup.apply_setup(conn, chosen, llm_host.confirm_word(host))
        except advice_setup.AdviceSetupError as exc:
            ui.say(f"Refused: {exc}")
            return StepResult("failed", "refused")
        ui.say(f"Set: {', '.join(res.categories) or 'nothing'} (bound to this host, hash {res.host_sha8}).")
        return StepResult("done")
    finally:
        llm_host.set_current(*prev)


def _stored(conn: Any) -> tuple[dict[str, bool], str | None, str | None]:
    from personal_assistant.security.consent import ConsentStore

    return ConsentStore(conn).stored()


# ---- 6 services --------------------------------------------------------------------------------------------------


def step_services(ctx: Ctx) -> StepResult:
    from personal_assistant.console.registry import ConsoleConfigError, load_registry

    ui, pa = ctx.ui, pa_cmd()
    try:
        reg = load_registry()
    except ConsoleConfigError as exc:
        ui.say(f"config.toml [console] has a problem: {exc}")
        return StepResult("failed", "console config")
    core = [s for s in reg.all() if s.kind == "core"]
    rest = [s for s in reg.all() if s.kind != "core"]
    ui.say("Core (what `pa console up all` starts, in the background, on 127.0.0.1 only):")
    for s in core:
        ui.say(
            f"  {s.id:10} {s.title}"
            + (
                ""
                if s.installed()
                else "   [not installed: " + (s.install_hint or "see `pa console list`") + "]"
            )
        )
    ui.say("Optional (start only when you name them):")
    for s in rest:
        ui.say(f"  {s.id:10} {s.title} ({s.kind})")
    if reg.autostart:
        ui.say(f"Also started by `up all` because config.toml lists them: {', '.join(reg.autostart)}.")
    ui.say(
        f"Start the core ones: {pa} console up all     Optional one: {pa} console up <id>     (I start nothing from here.)"
    )
    ui.say('To always start an optional one, add `[console]  autostart = ["voicelog"]` to config.toml.')
    return StepResult("done")


# ---- 7 voice -----------------------------------------------------------------------------------------------------


def step_voice(ctx: Ctx) -> StepResult:
    from personal_assistant.config import assistant_name
    from personal_assistant.voice.native.wake import clean_wake_phrase
    from personal_assistant.voice.speak.voices import DEFAULT_VOICE, FEMALE_VOICES

    ui, deps, pa = ctx.ui, ctx.deps, pa_cmd()
    if not deps.voice_installed():
        ui.say(
            "The voice stack is not installed here. Skipped. Install it (voice extras and models) with the installer you used: "
            "./install.sh --native-audio, then run `pa setup --step voice`."
        )
        return StepResult("skipped", "voice not installed")
    ui.say("Microphone check (this wizard does not open the microphone itself). Run these yourself:")
    ui.say(f"  {pa} voice devices        # lists microphones and speakers")
    ui.say(f"  {pa} doctor --voice       # checks the voice engines and the microphone")
    ui.say(f"  {pa} voice-test --check   # voice doctor")
    ui.say(f"Voices (female, as you asked): {', '.join(FEMALE_VOICES)}.")
    voice = ""
    for _ in range(MAX_TRIES):
        v = ui.ask(f"Voice name ({', '.join(FEMALE_VOICES)}; Enter for {DEFAULT_VOICE}): ") or DEFAULT_VOICE
        if v in FEMALE_VOICES:
            voice = v
            break
        ui.say(f"{v} is not one of: {', '.join(FEMALE_VOICES)}.")
    if not voice:
        return StepResult("skipped", "no valid voice")
    # How to talk: hold-to-talk is always on. Hands-free (always listening for a wake phrase) needs a wake model the user
    # trains; the text-only wake check transcribes every sentence in the room, so it is never switched on by default.
    ui.say(
        f"Talking: hold-to-talk is on. Bind `{pa} ptt toggle` to a hotkey, or press the mic button on the console page."
    )
    ui.say("Hands-free wake needs a model you train; until then use the hotkey or the console mic button.")
    try:
        default_phrase = clean_wake_phrase(f"hey {assistant_name().lower()}") or "hey jarvis"
    except ValueError:
        default_phrase = "hey jarvis"
    phrase: str | None = None
    got = False
    for _ in range(MAX_TRIES):
        raw = (
            ui.ask(
                f"Wake phrase for when hands-free is on (two to four words; Enter for '{default_phrase}', '-' for none): "
            )
            or default_phrase
        )
        if raw.strip() == "-":
            got = True
            break
        try:
            phrase = clean_wake_phrase(raw)
            got = True
            break
        except ValueError as exc:
            ui.say(str(exc))
    if not got:
        return StepResult("skipped", "no valid wake phrase")
    wake_model = _wake_model(deps)
    mode = "ptt"
    if wake_model and phrase:
        if ui.confirm(f"A wake model is set ({wake_model}). Turn hands-free on now?", default=False):
            mode = "handsfree"
    else:
        ui.say(
            f"Hands-free stays off. After you train a wake model: `{pa} voice set wake-model /abs/model.onnx`, then "
            f"`{pa} voice set mode hands-free`."
        )
    shown = f"'{phrase}'" if phrase else "none"
    ui.say(
        f"I will save: voice {voice}, wake phrase {shown}, mode {'hands-free' if mode == 'handsfree' else 'hold-to-talk'}. "
        "It applies the next time the voice session starts."
    )
    if not ui.confirm("Save these voice settings?", default=True, allow_yes_flag=True):
        return StepResult("skipped", "not saved")
    from personal_assistant.memory.store import SettingsStore

    store = SettingsStore(deps.db_factory())
    cur = store.get_sync()
    cur.voice = cur.voice.model_copy(update={"voice": voice, "wake_phrase": phrase, "mode": mode})
    asyncio.run(store.put(cur))
    ui.say("Saved.")
    return StepResult("done")


def _wake_model(deps: Any) -> str | None:
    """The wake model file set with `pa voice set wake-model` (key voice.native), if it still exists."""
    from pathlib import Path

    try:
        from personal_assistant.voice.native.config_cli import load_native

        m = load_native(deps.db_factory()).get("wake_model")
    except Exception:  # noqa: BLE001 - unreadable settings: no model
        return None
    return str(m) if isinstance(m, str) and m and Path(m).is_file() else None


# ---- 8 start at login --------------------------------------------------------------------------------------------


def unit_dir() -> Any:
    from personal_assistant import paths

    return paths.user_config_home() / "systemd" / "user"


def step_autostart(ctx: Ctx) -> StepResult:
    ui, pa = ctx.ui, pa_cmd()
    ui.say("To live hands-free, start at login. I only print these commands; I never run them.")
    ui.say(
        "  loginctl enable-linger $USER                      # once: keep user services running after logout"
    )
    ui.say(
        f"  {pa} install-service --write                       # writes the assistant unit (does not enable it)"
    )
    ui.say("  systemctl --user enable --now personal-assistant.service")
    ui.say(
        f"  {pa} voice install-service --write                 # writes the voice unit (does not enable it)"
    )
    ui.say("  systemctl --user daemon-reload && systemctl --user enable --now jarvis-console-voice.service")
    have = [
        n
        for n in (
            "personal-assistant",
            "jarvis-console-voice",
            "personal-assistant-voice",
            "jarvis-console",
        )
        if (unit_dir() / f"{n}.service").exists()
    ]
    ui.say("Unit files present now: " + (", ".join(have) if have else "none"))
    return StepResult("done")


# ---- 9 summary ---------------------------------------------------------------------------------------------------


def step_summary(ctx: Ctx) -> StepResult:
    from personal_assistant.config import assistant_name
    from personal_assistant.firstrun import check

    ui = ctx.ui
    name = assistant_name()
    items = check.collect(ctx.deps)
    ui.say(check.render(items))
    ui.say()
    ui.say("The three things to say first:")
    ui.say(f'  "{name}, what\'s on today?"')
    ui.say(f'  "{name}, log that ..."')
    ui.say(f'  "{name}, remind me ..."')
    return StepResult("done", "ready" if check.exit_code(items) == 0 else "not ready")
