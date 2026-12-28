#!/usr/bin/env bash
# Install personal-assistant into its own Python 3.12 virtualenv, choosing extras by platform, then run the doctor.
# No sudo, no apt, no brew. Usage: ./install.sh [--dry-run] [--no-voice] [--native-audio] [--embed] [--no-models] [--piper] [--gpu-tts]
# --gpu-tts swaps onnxruntime for onnxruntime-gpu 1.23.2 (CUDA 12 build) so Kokoro runs on the GPU (RTF 0.2 vs 0.7 on the CPU).
# --piper installs Piper (GPL-3.0) into its OWN venv as an optional external text-to-speech program, never into ours.
# Environment: PA_VENV (venv path), PA_RUNNER (prefix for heavy commands, for example "nice -n 19").
# Python: the package needs 3.11+; this script builds a 3.12 environment.
set -euo pipefail

DRY=0; VOICE=1; NATIVE=0; EMBED=0; MODELS=1; PIPER=0; GPU_TTS=0
for a in "$@"; do
  case "$a" in
    --dry-run) DRY=1 ;;
    --no-voice) VOICE=0 ;;
    --native-audio) NATIVE=1 ;;
    --embed) EMBED=1 ;;
    --no-models) MODELS=0 ;;
    --piper) PIPER=1 ;;
    --gpu-tts) GPU_TTS=1 ;;
    -h|--help) sed -n '2,7p' "$0"; exit 0 ;;
    *) echo "unknown option: $a" >&2; exit 2 ;;
  esac
done

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OS="$(uname -s)"; ARCH="$(uname -m)"
case "$OS" in
  Linux)  DEFAULT_VENV="$HOME/.local/share/personal-assistant/venv" ;;
  Darwin) DEFAULT_VENV="$HOME/Library/Application Support/personal-assistant/venv" ;;
  *) echo "unsupported OS: $OS" >&2; exit 1 ;;
esac
VENV="${PA_VENV:-$DEFAULT_VENV}"
RUNNER="${PA_RUNNER:-}"
PINS="$ROOT/constraints.txt"  # exact versions; see the note in that file
[ -f "$PINS" ] || { echo "missing $PINS: refusing an unpinned install" >&2; exit 1; }

# extras by platform
EXTRAS=""
if [ "$VOICE" = 1 ]; then
  if [ "$OS" = Linux ]; then
    EXTRAS="voice,voice-linux"
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then EXTRAS="$EXTRAS,voice-cuda"; fi
  else
    EXTRAS="voice,voice-mac"
  fi
fi
[ "$NATIVE" = 1 ] && EXTRAS="${EXTRAS:+$EXTRAS,}native-audio"
[ "$EMBED" = 1 ] && EXTRAS="${EXTRAS:+$EXTRAS,}embed"
TARGET="$ROOT"; [ -n "$EXTRAS" ] && TARGET="$ROOT[$EXTRAS]"

# Python 3.12: use an existing one, else let uv fetch it (user-level, no root).
PY=""
if command -v python3.12 >/dev/null 2>&1; then PY="$(command -v python3.12)"; fi
if [ -z "$PY" ] && command -v uv >/dev/null 2>&1; then PY="uv-managed"; fi
[ -n "$PY" ] || { echo "Python 3.12 not found. Install it (or uv: https://docs.astral.sh/uv/) and re-run." >&2; exit 1; }

run() { echo "+ $*"; if [ "$DRY" = 0 ]; then "$@"; fi; }
echo "platform: $OS $ARCH | venv: $VENV | extras: ${EXTRAS:-none} | python: $PY"
echo "note: this installs Jarvis only; the README (Connect other apps) shows how to add Momentum, Vitalis and Project Wellbeing"
[ "$OS" = Darwin ] && [ "$ARCH" = x86_64 ] && [ "$(sysctl -n sysctl.proc_translated 2>/dev/null || echo 0)" = 1 ] \
  && echo "warning: running under Rosetta; use an arm64 shell for Parakeet and speed" >&2

mkdir -p "$(dirname "$VENV")"
if [ "$PY" = "uv-managed" ]; then
  run uv venv --python 3.12 "$VENV"
  # shellcheck disable=SC2086
  run $RUNNER uv pip install --python "$VENV/bin/python" -c "$PINS" -e "$TARGET"
else
  run "$PY" -m venv "$VENV"
  # shellcheck disable=SC2086
  run $RUNNER "$VENV/bin/python" -m pip install -c "$PINS" -e "$TARGET"
fi
if [ "$GPU_TTS" = 1 ] && [ "$VOICE" = 0 ]; then
  echo "warning: --gpu-tts ignored because of --no-voice" >&2
  GPU_TTS=0
fi
if [ "$GPU_TTS" = 1 ] && [ "$OS" = Linux ]; then
  GPU_PKGS="onnxruntime-gpu==1.23.2 nvidia-cuda-runtime-cu12 nvidia-cufft-cu12 nvidia-curand-cu12 nvidia-cuda-nvrtc-cu12 nvidia-nvjitlink-cu12"
  if [ "$PY" = "uv-managed" ]; then
    run uv pip uninstall --python "$VENV/bin/python" onnxruntime
    # shellcheck disable=SC2086
    run $RUNNER uv pip install --python "$VENV/bin/python" -c "$PINS" $GPU_PKGS
  else
    run "$VENV/bin/python" -m pip uninstall -y onnxruntime
    # shellcheck disable=SC2086
    run $RUNNER "$VENV/bin/python" -m pip install -c "$PINS" $GPU_PKGS
  fi
  if [ "$MODELS" = 1 ]; then run "$VENV/bin/pa" models fetch kokoro-fp16-gpu; fi
fi
if [ "$VOICE" = 1 ] && [ "$MODELS" = 1 ]; then
  # shellcheck disable=SC2086
  run $RUNNER "$VENV/bin/pa" models fetch
fi
if [ "$PIPER" = 1 ]; then
  PIPER_VENV="$(dirname "$VENV")/piper-venv"
  if [ "$PY" = "uv-managed" ]; then
    run uv venv --python 3.12 "$PIPER_VENV"
    run uv pip install --python "$PIPER_VENV/bin/python" -c "$PINS" piper-tts
  else
    run "$PY" -m venv "$PIPER_VENV"
    run "$PIPER_VENV/bin/python" -m pip install -c "$PINS" piper-tts
  fi
  if [ "$MODELS" = 1 ]; then run "$VENV/bin/pa" models fetch piper-lessac-medium; fi
fi
# the voice checks fail without the voice extras, which under set -e would end the script here
# the voice doctor fails while the voice models are missing, so --no-models gets the plain one and a note
if [ "$VOICE" = 1 ] && [ "$MODELS" = 1 ]; then
  run "$VENV/bin/pa" doctor --voice
else
  run "$VENV/bin/pa" doctor
fi
if [ "$MODELS" = 0 ]; then
  if [ "$VOICE" = 1 ]; then
    echo "voice models not downloaded: run \"$VENV/bin/pa\" models fetch, then \"$VENV/bin/pa\" doctor --voice"
  fi
  if [ "$PIPER" = 1 ]; then echo "Piper voice not downloaded: run \"$VENV/bin/pa\" models fetch piper-lessac-medium"; fi
fi
echo "done. Preview the service with: \"$VENV/bin/pa\" install-service"
