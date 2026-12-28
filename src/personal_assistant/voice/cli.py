"""`pa voice-test` and `pa models` subcommands; cli.py (A) calls register."""

from __future__ import annotations

import argparse
import sys

from personal_assistant.voice import models as mm


def _manifest_selection(names: list[str], *, all_platforms: bool) -> list[mm.ModelSpec]:
    man = mm.load_manifest()
    if names:
        missing = [n for n in names if n not in man]
        if missing:
            raise mm.ModelError(f"unknown model(s): {', '.join(missing)}")
        return [man[n] for n in names]
    return [
        m
        for m in man.values()
        if (all_platforms or not m.platforms or sys.platform in m.platforms)
        and (all_platforms or not m.purpose.endswith("-extra"))
    ]


def _models(args: argparse.Namespace) -> int:
    try:
        specs = _manifest_selection(args.names, all_platforms=args.all)
    except mm.ModelError as e:
        print(f"error: {e}")
        return 2
    rc = 0
    for spec in specs:
        if args.action == "list":
            r = mm.verify(spec)
            pin = "pinned" if spec.pinned else "UNPINNED"
            lic = f"  [{spec.license}]" if spec.license else ""
            print(
                f"{spec.name:20} {spec.purpose:4} {pin:9} {r.status:10} {spec.repo}@{spec.revision[:12]}{lic}"
            )
        elif args.action == "fetch":
            try:
                if "-NC" in spec.license:
                    print(f"{spec.name}: licence {spec.license}: personal, non-commercial use only")
                r = mm.fetch(spec, progress=print)
                print(f"{spec.name}: {r.status}")
                if r.status == "unpinned":
                    print(f"  note: unpinned files; observed hashes: {mm.model_dir(spec) / 'observed.json'}")
            except Exception as e:  # network and disk errors are reported, not raised
                print(f"{spec.name}: FAILED: {type(e).__name__}: {e}")
                rc = 1
        elif args.action == "verify":
            r = mm.verify(spec)
            print(f"{spec.name}: {r.status}" + (f" ({'; '.join(r.problems)})" if r.problems else ""))
            if not r.ok:
                rc = 1
            if args.online:
                try:
                    for line in mm.verify_online(spec):
                        print("  " + line)
                        rc = rc or int(line.startswith("FAIL"))
                except Exception as e:
                    print(f"  online check failed: {type(e).__name__}: {e}")
                    rc = 1
    return rc


def _voice_test(args: argparse.Namespace) -> int:
    if args.wer:
        from personal_assistant.voice import bench

        return bench.wer_main(args.tts)
    if args.check:
        from personal_assistant.voice import doctor

        checks = doctor.run_voice_checks()
        print(doctor.format_checks(checks))
        return 1 if any(c.status == "fail" for c in checks) else 0
    from personal_assistant.voice import bench

    return bench.run(
        mic=args.mic, bench_mode=args.bench, device=args.device, text=args.text, tts_engine=args.tts
    )


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    vt = subparsers.add_parser("voice-test", help="test and benchmark the voice pipeline")
    vt.add_argument("--mic", action="store_true", help="use the native microphone (needs sounddevice)")
    vt.add_argument("--bench", action="store_true", help="measure STT/TTS speed and VRAM")
    vt.add_argument("--check", action="store_true", help="voice doctor: hardware, models, engine chains")
    vt.add_argument("--device", choices=["auto", "cuda", "cpu", "both"], default="auto")
    vt.add_argument("--tts", default=None, help="prefer a TTS engine: kokoro, piper or espeak")
    vt.add_argument(
        "--wer", action="store_true", help="round-trip word error rate of the TTS over 20 sentences"
    )
    vt.add_argument("--text", default=None, help="sentence to synthesize and transcribe back")
    vt.set_defaults(func=_voice_test)
    models = subparsers.add_parser("models", help="download and verify voice models")
    models.add_argument("action", choices=["fetch", "verify", "list"])
    models.add_argument(
        "names", nargs="*", metavar="NAME", help="model names (default: this platform's models)"
    )
    models.add_argument(
        "--online", action="store_true", help="verify: cross-check hashes with HF/GitHub metadata"
    )
    models.add_argument("--all", action="store_true", help="include models for other platforms")
    models.set_defaults(func=_models)
