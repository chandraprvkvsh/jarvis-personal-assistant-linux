"""`pa voice`, `pa voice devices|stop|status`, `pa ptt toggle|down|up`. cli.py calls register()."""

from __future__ import annotations

import argparse
import asyncio
import json
import signal
import sqlite3
from pathlib import Path
from typing import Any, Literal

from personal_assistant import ports
from personal_assistant.voice.native import control
from personal_assistant.voice.native.devices import AudioDepError


def native_settings() -> dict[str, Any]:
    """Optional `voice.native` settings key ({"mode","input","output","headphones"}); read-only, {} on any problem."""
    try:
        from personal_assistant import paths

        db = paths.db_path()
        if not db.exists():
            return {}
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=2)
        try:
            row = con.execute("SELECT value_json FROM settings WHERE key='voice.native'").fetchone()
        finally:
            con.close()
        val = json.loads(row[0]) if row else {}
        return val if isinstance(val, dict) else {}
    except Exception:
        return {}


def daemon_config() -> dict[str, Any]:
    """Everything the daemon reads at start and on `reload`: the `voice.native` key plus barge-in from the shared
    voice settings. {} on any problem (defaults apply)."""
    cfg = dict(native_settings())
    try:
        from personal_assistant import paths
        from personal_assistant.contracts.settings import AppSettings

        db = paths.db_path()
        if db.exists():
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=2)
            try:
                row = con.execute("SELECT value_json FROM settings WHERE key='app'").fetchone()
            finally:
                con.close()
            if row:
                vs = AppSettings.model_validate_json(row[0]).voice
                cfg["barge_in"] = vs.barge_in
                cfg["wake_phrase"] = vs.wake_phrase
    except Exception:
        pass
    return cfg


def _reloaded(forced_mode: str | None) -> dict[str, Any]:
    """The settings for a running daemon. Started with `--mode`, it keeps that mode whatever is saved."""
    cfg = daemon_config()
    if forced_mode:
        cfg.pop("mode", None)
    return cfg


def _sink_speaker(sink: Any, cache: Any = None) -> Any:
    """Daemon messages ('noisy room', 'computer is hot') in the user's Kokoro voice from the phrase cache, through our
    own sink as a gated utterance (the chosen output; the mic is dropped meanwhile). Not cached: a short tone. Never a
    separate speech program (espeak only as a cache fallback with PA_VOICE_ALLOW_ESPEAK=1)."""
    from personal_assistant.voice.native import phrases
    from personal_assistant.voice.native.spoken_errors import LOCAL_UTT

    speaker = phrases.Speaker(
        cache if cache is not None else phrases.PhraseCache(voice=phrases._saved_voice()),
        lambda pcm: sink.buffer.write(LOCAL_UTT, pcm),
        sink.effect,
    )

    def speak(text: str) -> None:
        speaker(text)

    return speak


def _print(reply: dict[str, Any]) -> int:
    if not reply.get("ok"):
        print(f"error: {reply.get('error', 'failed')}")
        return 1
    return 0


async def run_daemon(args: argparse.Namespace) -> int:
    from personal_assistant.notify import make_notifier
    from personal_assistant.security.auth import create_login_token
    from personal_assistant.voice import models as mm
    from personal_assistant.voice.native.daemon import HANDSFREE_SEGMENT_S, VoiceDaemon
    from personal_assistant.voice.native.devices import detect_headphones, import_sounddevice
    from personal_assistant.voice.native.gate import LocalGate
    from personal_assistant.voice.native.sink import NativeSink
    from personal_assistant.voice.native.source import NativeSource
    from personal_assistant.voice.native.wsclient import WsClient
    from personal_assistant.voice.select import load_vad

    cfg = daemon_config()
    from personal_assistant.coexist.config import load_config
    from personal_assistant.coexist.heat import HeatGuard
    from personal_assistant.voice.native import status_file
    from personal_assistant.voice.native.arbiter import Arbiter
    from personal_assistant.voice.native.state import CueSettings, PhaseTracker, parse_quiet_hours
    from personal_assistant.voice.native.stopword import StopSpotter
    from personal_assistant.voice.native.wake import load_wake_engine
    from personal_assistant.voice.runtime import session_vad

    cx = load_config()
    try:
        sd = import_sounddevice()
    except AudioDepError as e:
        print(f"error: {e}")
        return 3
    try:
        vad = load_vad(mm.load_manifest())
    except Exception as e:
        print(
            f"error: the voice-activity model is missing ({type(e).__name__}). Fix: pa models fetch silero-vad"
        )
        return 3
    mode: Literal["ptt", "handsfree"] = (
        "handsfree" if (args.mode or cfg.get("mode")) == "handsfree" else "ptt"
    )
    gate = LocalGate(vad, max_segment_s=HANDSFREE_SEGMENT_S if mode == "handsfree" else None)
    acoustic, wake_note = (
        load_wake_engine(cfg, cfg.get("wake_phrase")) if mode == "handsfree" else (None, "off (push to talk)")
    )
    try:
        quiet = parse_quiet_hours(str(cfg.get("quiet_hours", "22:00-07:00")))
    except ValueError:
        quiet = parse_quiet_hours("22:00-07:00")
    sink = NativeSink(sd=sd)
    from personal_assistant.voice.native import phrases

    phrase_cache = phrases.PhraseCache(voice=phrases._saved_voice())
    phrases.warm_in_background(
        phrase_cache.voice, phrase_cache
    )  # first run: Kokoro renders in another niced process
    cues = PhaseTracker(sink.effect, CueSettings(mode=str(cfg.get("cues", "off")), quiet_hours=quiet))

    def ws_factory(**kw: Any) -> WsClient:
        return WsClient(
            base_url=args.url or ports.assistant_url(),
            token_provider=lambda: create_login_token(kind="voice"),
            **kw,
        )

    daemon = VoiceDaemon(
        mode=mode,
        gate=gate,
        sink=sink,
        source_factory=lambda dev: NativeSource(sd=sd, device=dev),
        ws_factory=ws_factory,
        notifier=make_notifier(),
        sd=sd,
        input_name=args.input or cfg.get("input"),
        output_name=args.output or cfg.get("output"),
        headphones=args.headphones or str(cfg.get("headphones") or "auto"),
        detect_headphones=detect_headphones,
        speak=_sink_speaker(sink, phrase_cache),
        control_path=Path(args.socket) if args.socket else None,
        arbiter=Arbiter(cx) if cx.enabled else None,
        heat=HeatGuard(pause_c=cx.heat_pause_c, resume_c=cx.heat_resume_c) if cx.enabled else None,
        acoustic=acoustic,
        barge_in=bool(cfg.get("barge_in", False)),
        spotter=StopSpotter(session_vad(vad).prob),
        cues=cues,
        reload=lambda: _reloaded(args.mode),
        load_wake=lambda c: load_wake_engine(c, c.get("wake_phrase"))[0],
        # the console overview reads this (status_file.py); next to the control socket
        status_path=(Path(args.socket).parent / status_file.NAME)
        if args.socket
        else status_file.status_path(),
    )
    if cfg.get("enabled") is False:
        # `pa voice disable`: the mic stays closed to the assistant until `pa voice enable`
        daemon.muted = True
        print("voice is disabled (pa voice enable); the daemon runs muted")
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, daemon.request_stop)
    print(f"voice daemon running ({mode}); wake: {wake_note}; `pa ptt toggle` to talk, Ctrl-C to quit")
    try:
        await daemon.run()
    except RuntimeError as e:
        print(f"error: {e}")
        return 1
    return 0


def _voice(args: argparse.Namespace) -> int:
    path = Path(args.socket) if args.socket else None
    sub = getattr(args, "voice_cmd", None)
    if sub == "devices":
        r = control.request("devices", path=path)
        if not r.get("ok"):
            # not running: list directly
            try:
                from personal_assistant.voice.native.devices import import_sounddevice, list_devices

                devs = list_devices(import_sounddevice())
            except AudioDepError as e:
                print(f"error: {e}")
                return 3
            r = {"ok": True, "devices": devs}
        for d in r["devices"]:
            print(f"{d['index']:3} in={d['inputs']} out={d['outputs']}  {d['name']}")
        return 0
    if sub == "stop":
        return _print(control.request("stop", path=path))
    if sub == "enable" or (sub == "mute" and args.state == "off"):
        from personal_assistant.appshell import voicemode

        try:
            voicemode._turn_on()  # Jarvis on means Freefall off
        except voicemode.ModeError as e:
            print(f"error: {e}")
            return 1
    if sub in ("enable", "disable", "set", "voices", "config"):
        return _config(args, path)
    if sub == "status":
        r = control.request("status", path=path)
        try:
            from personal_assistant.voice.native import config_cli as cc

            for line in cc.status_report(_conn(), r):
                print(line)
        except Exception as e:
            print(f"settings unreadable: {type(e).__name__}")
        if not r.get("ok"):
            return 0
        mark = "LISTENING" if r["listening"] else r["state"].upper()
        print(
            f"{mark}: mode={r['mode']} connected={r['connected']} muted={r['muted']} headphones={r['headphones']}"
        )
        print(f"input={r['input']} output={r['output']} mic_ok={r['mic_ok']} last_error={r['last_error']}")
        if r.get("stop_by_voice"):
            print(
                f'say "stop" while it talks: on, heard {int(r.get("stops_heard") or 0)} times since it started'
            )
        if r.get("yielded_to"):
            print(
                f"YIELDED: hands-free listening paused while {', '.join(r['yielded_to'])} uses the microphone"
            )
        if r.get("heat_paused"):
            print(f"HOT: wake listening paused (CPU {r.get('cpu_temp_c')} C)")
        if r.get("other_speech"):
            print("another tool is speaking: announcements are queued")
        return 0
    if sub == "install-service":
        from personal_assistant.packaging.service import ServiceError
        from personal_assistant.voice.native import service

        if getattr(args, "dry_run", False) and (args.write or args.enable):
            print("error: --dry-run cannot be combined with --write or --enable")
            return 1
        try:
            for line in service.install(
                service.make_plan(exec_start=args.exec_start), write=args.write, enable=args.enable
            ):
                print(line)
        except (ServiceError, OSError) as e:
            print(f"error: {e}")
            return 1
        return 0
    if sub == "mute":
        r = control.request("mute", args.state, path=path)
        if r.get("ok"):  # kept over a restart, like the window's Pause
            from personal_assistant.voice.native import config_cli as cc

            cc.set_enabled(_conn(), args.state == "off")
        return _print(r)
    if sub == "warm":
        from personal_assistant.voice.native.phrases import warm_command

        return warm_command(args.voice)
    try:
        return asyncio.run(run_daemon(args))
    except KeyboardInterrupt:
        return 0


SETTABLE_KEYS = (
    "spoken-approval",
    "wake-phrase",
    "mode",
    "headphones",
    "voice",
    "cues",
    "quiet-hours",
    "wake-model",
    "wake-engine",
    "wake-threshold",
    "coexist",
)


def _conn() -> sqlite3.Connection:
    from personal_assistant import paths
    from personal_assistant.data.db import connect

    return connect(paths.db_path())


def _config(args: argparse.Namespace, path: Path | None) -> int:
    from personal_assistant.voice.native import config_cli as cc

    sub = args.voice_cmd
    if sub == "voices":
        from personal_assistant.memory.store import SettingsStore

        try:
            current = SettingsStore(_conn()).get_sync().voice.voice
        except Exception:
            current = "af_heart"
        for line in cc.voices_report(cc.default_voices_file(), current=current):
            print(line)
        return 0
    conn = _conn()
    if sub in ("enable", "disable"):
        res = cc.set_enabled(conn, sub == "enable")
    else:
        res = cc.set_value(conn, args.key, " ".join(args.value))
    print(res.message if res.ok else f"error: {res.message}")
    if not res.ok:
        return 2
    r = control.request("reload", path=path)
    if r.get("ok"):
        print("the running voice daemon picked it up" + (
            "" if args.voice_cmd != "set" or (args.key == "mode" and "mode" in (r.get("applied") or [])) or args.key not in ("mode", "wake-model", "wake-engine", "wake-threshold", "coexist") else
            "; restart it for the mode or wake model to change"))  # fmt: skip
    else:
        print("applies when the voice daemon next starts")
    return 0


def _ptt(args: argparse.Namespace) -> int:
    try:
        r = control.request("ptt", args.action, path=Path(args.socket) if args.socket else None)
    except (OSError, ValueError):
        r = {"ok": False, "error": "the voice service is busy and did not answer; try again"}
    if args.notify and not r.get("ok"):
        from personal_assistant.notify import make_notifier

        # pressed on the keyboard: nobody sees the printed line, and a key that does nothing looks broken
        why = str(r.get("error") or "failed")
        make_notifier().notify("Jarvis did not listen", why[:1].upper() + why[1:], urgency="normal")
    return _print(r)


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    v = subparsers.add_parser("voice", help="native voice daemon (mic and speakers, no browser tab)")
    v.add_argument("--mode", choices=["ptt", "handsfree"], default=None)
    v.add_argument("--input", default=None, metavar="NAME", help="microphone, by name substring")
    v.add_argument("--output", default=None, metavar="NAME", help="speaker, by name substring")
    v.add_argument("--headphones", choices=["auto", "yes", "no"], default=None)
    v.add_argument("--url", default=None, help=argparse.SUPPRESS)
    v.add_argument("--socket", default=None, help=argparse.SUPPRESS)
    vs = v.add_subparsers(dest="voice_cmd")
    for name, help_ in (
        ("devices", "list audio devices"),
        ("stop", "stop speaking now"),
        ("status", "daemon state"),
    ):
        p = vs.add_parser(name, help=help_)
        p.add_argument("--socket", default=None, help=argparse.SUPPRESS)
    sv = vs.add_parser("install-service", help="preview or write the voice daemon's systemd/launchd unit")
    sv.add_argument("--write", action="store_true")
    sv.add_argument("--dry-run", action="store_true", help="print the unit and write nothing (the default)")
    sv.add_argument("--enable", action="store_true", help="refused: prints the exact enable command instead")
    sv.add_argument("--exec-start", default=None, metavar="PATH")
    sv.add_argument("--socket", default=None, help=argparse.SUPPRESS)
    for name, help_ in (
        ("enable", "turn voice on (the daemon listens again)"),
        ("disable", "turn voice off (the daemon stays muted)"),
        ("voices", "list installed TTS voices and their licences"),
    ):
        p = vs.add_parser(name, help=help_)
        p.add_argument("--socket", default=None, help=argparse.SUPPRESS)
    st = vs.add_parser(
        "set",
        help="set wake-phrase | mode hands-free|push-to-talk | headphones on|off | voice NAME | cues off|soft | "
        "quiet-hours HH:MM-HH:MM|off | wake-model PATH|off | wake-engine text|acoustic | wake-threshold 0.05-0.99",
    )
    st.add_argument("key", choices=list(SETTABLE_KEYS))
    st.add_argument("value", nargs="+")
    st.add_argument("--socket", default=None, help=argparse.SUPPRESS)
    w = vs.add_parser(
        "warm", help="render the daemon's fixed phrases once in your Kokoro voice (cached, 0600)"
    )
    w.add_argument("--voice", default=None, help="voice name (default: the saved voice)")
    w.add_argument("--socket", default=None, help=argparse.SUPPRESS)
    m = vs.add_parser(
        "mute", help="mute (release) or unmute the microphone; same as `pa pause` / `pa resume`"
    )
    m.add_argument("state", choices=["on", "off"])
    m.add_argument("--socket", default=None, help=argparse.SUPPRESS)
    v.set_defaults(func=_voice)
    p = subparsers.add_parser(
        "ptt", help="push-to-talk: toggle, down or up (bind `pa ptt toggle` to a hotkey)"
    )
    p.add_argument("action", choices=["toggle", "down", "up"])
    p.add_argument("--notify", action="store_true", help="show a desktop notification when it cannot listen")
    p.add_argument("--socket", default=None, help=argparse.SUPPRESS)
    p.set_defaults(func=_ptt)
