# Jarvis for Linux

[![CI](https://github.com/chandraprvkvsh/jarvis-personal-assistant-linux/actions/workflows/ci.yml/badge.svg)](https://github.com/chandraprvkvsh/jarvis-personal-assistant-linux/actions/workflows/ci.yml)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![Platform: Linux](https://img.shields.io/badge/platform-Linux-lightgrey)
![Status: early release](https://img.shields.io/badge/status-early%20release-orange)

A private assistant that runs on your own computer. Type or talk to it about your day, your tasks and your notes. It
answers from your own apps, and it asks before it changes anything that matters.

- **Local first.** The app listens on `127.0.0.1` only. Your data stays in files in your home folder.
- **Bring your own model.** Any OpenAI-compatible server works. No model and no key is included.
- **Approval gates in code, not in the prompt.** The model can propose an action. Fixed rules decide whether it runs, waits
  for your click, or is refused.
- **Voice is optional.** Speech recognition and the voice both run on your computer.

> **Status: early release.** Expect rough edges, and read [Honest limits](#honest-limits) first. It is not a medical, crisis or emergency service.

## Contents

[Features](#features) · [Requirements](#requirements) · [Quick start](#quick-start) · [Bring your own model](#bring-your-own-model) ·
[Voice](#voice) · [Connect your apps](#connect-your-apps) · [Web search](#web-search-optional) · [Start at login](#start-at-login) ·
[Settings](#settings) · [Folder map](#folder-map) · [Privacy](#privacy) · [Troubleshooting](#troubleshooting) ·
[Honest limits](#honest-limits) · [Uninstall](#uninstall) · [Contributing](#contributing) · [Licence](#licence)

## Features

| Say or type | What happens |
|---|---|
| "what's due today?" | reads your planner and answers, with the source |
| "add a task to call the plumber tomorrow" | shows or reads back the change and writes it to Momentum |
| "remind me at 6 to stretch" | proposes a reminder in Momentum for you to accept |
| "should I take the morning or the evening class?" | advice from your model, using only what you allowed it to see |
| "search the web for ..." | asks your own SearXNG, if you turned it on |
| "pause" | releases the microphone and stays silent |

It also has notes search, a morning briefing, a weekly review, a decision log, plug-ins, and one page that starts and
stops your local apps. The answers are in English. Many commands also work in Hinglish (Hindi in Latin letters).

## Requirements

- Linux with systemd. Developed and tested on Ubuntu with GNOME.
- Python 3.12 for the installer, or [uv](https://docs.astral.sh/uv/), which can fetch it. The package itself needs 3.11 or newer.
- A model server ([Bring your own model](#bring-your-own-model)). Without one, only fixed commands work.
- For voice: about 1.5 GB of disk for the default models, and a microphone. A GPU helps but is not required.

## Quick start

**Step 1. Get the code and install it.** This makes its own Python environment. It never uses `sudo`.

```sh
git clone https://github.com/chandraprvkvsh/jarvis-personal-assistant-linux.git
cd jarvis-personal-assistant-linux
./install.sh --no-voice          # text only: small and quick
# or: ./install.sh --native-audio   # with voice; downloads the speech models
```

`./install.sh --dry-run` prints every command without running it.

**Step 2. Put `pa` on your PATH** (add this line to `~/.bashrc` to keep it):

```sh
export PATH="$HOME/.local/share/personal-assistant/venv/bin:$PATH"
```

**Step 3. Run the setup questions.** They cover your model, what it may see, and your helpline region.

```sh
pa setup
```

**Step 4. Start it, then open it from a second terminal.**

```sh
pa serve        # http://127.0.0.1:8780, stop with Ctrl+C
pa open         # opens your browser with a one-time login link
```

Only want to look around? `pa serve --fake` runs with made-up data and no model.

## Bring your own model

Jarvis talks to any server with an OpenAI-compatible `/v1/chat/completions` endpoint, such as llama.cpp, vLLM, LM Studio or
Ollama. `pa setup` writes the settings for you. To do it by hand:

```sh
mkdir -p ~/.config/personal-assistant
install -m 600 /dev/null ~/.config/personal-assistant/llm.env
```

Then put three lines in that file:

```sh
LLM_BASE_URL=http://127.0.0.1:8000/v1
LLM_MODEL=your-model-name
LLM_API_KEY=
```

Check it with `pa doctor --llm`. It makes real calls and tests tool calling, streaming and JSON output.

- **Which model?** One that is good at tool calling. Small models often miss the right tool. `LLM_MODEL` must be a name your
  server lists; if you leave it empty, Jarvis asks for `local-model-nothink`.
- **Optional thinking twin.** If your model's name ends in `-nothink` and the server also offers the same name ending in
  `-think`, Jarvis uses the second one for hard advice questions only.
- **Where it may run.** Plain `http` works only for this computer or a private address on your network, so use it
  only on a network you trust. A public host is refused until you set `llm_allow_public_https = true` in `config.toml`,
  because your prompts would leave your network.

## Voice

Install with `--native-audio` (you may also need your distribution's PortAudio, for example `sudo apt install libportaudio2`).

```sh
pa doctor --voice                         # checks the microphone, speakers and models
pa voice                                  # the voice service, in the foreground
pa voice set mode push-to-talk            # or: hands-free
pa ptt toggle                             # bind this to a keyboard shortcut
```

- **Wake phrase.** In hands-free mode Jarvis listens for `hey jarvis` by checking the recognised text on your computer.
  Change it with `pa voice set wake-phrase "hey computer"`.
- **Optional wake model, not included.** openWakeWord's trained "hey jarvis" model is licensed **CC BY-NC-SA 4.0, for
  non-commercial use only**, so it is neither bundled nor downloaded by default. If that licence suits you:
  `pa models fetch wake-hey-jarvis`, then `pa voice set wake-engine acoustic`. You can also use your own model:
  `pa voice set wake-model /absolute/path/model.onnx`.
- **Talking over it** needs headphones: `pa voice set headphones on`. On speakers the microphone is closed while Jarvis talks.
- **Names it should expect:** `pa speech vocab add "Priya"`. The list stays on your computer.
- **Pause everything:** `pa pause`, and `pa resume`.

## Connect your apps

Jarvis works alone, and each app also works without Jarvis. Connect the ones you want.

| App | Why connect it | Port |
|---|---|---|
| [Momentum](https://github.com/chandraprvkvsh/momentum) (productivity) | ask what is due, add and finish tasks, snooze reminders | 8765 |
| [Vitalis](https://github.com/chandraprvkvsh/vitalis) (health logbook, not medical advice) | log sleep, food, symptoms and activity, and ask about them | 8766 |
| [Project Wellbeing](https://github.com/chandraprvkvsh/project-wellbeing) (wellbeing advisor, not professional advice) | cited research, and your saved memories and notes in answers | 3000 |
| [Jarvis Computer Use Agent](https://github.com/chandraprvkvsh/jarvis-computer-use-agent) | open apps and sites, switch windows | none |
| [TraceFence](https://github.com/chandraprvkvsh/tracefence) | audit an AI agent's tool log, offline | none |

Get the ones you want, next to this folder:

```sh
cd ..
git clone https://github.com/chandraprvkvsh/momentum.git
git clone https://github.com/chandraprvkvsh/vitalis.git
git clone https://github.com/chandraprvkvsh/project-wellbeing.git
git clone https://github.com/chandraprvkvsh/tracefence.git
```

The console also lists Work, Business Hub, Focus Shield, Daybook and Voicelog. These are optional add-ons with no public
release: they are not included, and Jarvis works without them.

### Momentum and Vitalis

1. Install them into the environment that runs Jarvis (keep the `-e`):

   ```sh
   ~/.local/share/personal-assistant/venv/bin/python -m pip install -e ./momentum -e ./vitalis
   ```

   No pip there? Use `uv pip install --python ~/.local/share/personal-assistant/venv/bin/python -e ./momentum -e ./vitalis`.
2. Give each app your model: put `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY` (as in
   [Bring your own model](#bring-your-own-model)) in `~/.config/momentum/llm.env` and `~/.config/vitalis/llm.env`, mode 600.
3. Start them:

   ```sh
   pa console up planner       # Momentum on 8765
   pa console up reminders     # Momentum's reminder clock, which makes reminders fire
   pa console up vitalis       # Vitalis on 8766
   ```

   Already run them yourself? Use those two ports (`vitalis serve --port 8766`) and Jarvis finds them.

4. Check: `pa status`, then ask "what's due today?".

A reminder you ask Jarvis for arrives in Momentum as a proposal: accept it there.
Jarvis reads both databases read-only and makes changes through the apps' own web forms on `127.0.0.1`.

### Project Wellbeing

1. Start it with Docker, as its README says (set `PW_DB_PASSWORD` and your model in `.env`, then `docker compose up -d --build`).
2. Tell Jarvis its port in `~/.config/personal-assistant/config.toml`, then restart `pa serve`:

   ```toml
   [ports]
   wellbeing = 3000
   ```

3. Run `pa advice setup` to choose whether health and relationship details may be used.
4. Check: `curl -s http://localhost:3000/api/health` shows `"status":"ok"`, then say "ask wellbeing how to compare two job offers".

Your question goes to the model Project Wellbeing is set up with, and with web research on, search words reach public
search engines.

### Jarvis Computer Use Agent

Install it as its README says. Jarvis turns desktop control on when it finds the `jarvis` program on `PATH`, or at
`PA_JARVIS_BIN`. Force it on or off with `PA_DESK=1` or `0`. Restart Jarvis, then say "open the terminal". Jarvis asks
before it acts.

### TraceFence

```sh
~/.local/share/personal-assistant/venv/bin/python -m pip install ./tracefence
```

No pip there? Use `uv pip install --python ~/.local/share/personal-assistant/venv/bin/python ./tracefence`.

Say "scan this trace file /absolute/path/trace.jsonl" and approve the card. The file is checked on your computer. Jarvis
finds the `tracefence` program on `PATH`, or at `PA_TRACEFENCE_BIN`.

`pa doctor` checks everything. Apps you have not installed show as not running, which is expected.

## Web search (optional)

Off by default. It runs [SearXNG](https://docs.searxng.org/) in Docker, on this computer only:

```sh
pa sources web on
pa console up searxng
```

Your search words then go from your computer to the search engines SearXNG uses. See
[deploy/searxng/README.md](deploy/searxng/README.md).

## Start at login

Both commands only preview the unit file until you add `--write`:

```sh
pa install-service --write
systemctl --user enable --now personal-assistant.service

pa voice install-service --write                  # only if you use voice
systemctl --user enable --now jarvis-console-voice.service
```

`pa app install-desktop` adds Jarvis to your applications menu.

## Settings

Most settings are on the Settings page. A few live in `~/.config/personal-assistant/config.toml`:

| What | How |
|---|---|
| Port | `[ports] assistant = 8780`, or `PA_PORT` |
| An app's port | `[ports] momentum = 9001`, or `PA_PORT_MOMENTUM` |
| Time zone | Settings page, or `PA_TIMEZONE`; otherwise your computer's zone |
| Assistant's name | `assistant_name = "Jarvis"` |
| Allow a public model host | `llm_allow_public_https = true` |
| Pronunciation | `lexicon.toml` in the same folder, table `[entries]` |

**Plug-ins.** Copy a folder from `src/personal_assistant/plugins/examples/` into `~/.config/personal-assistant/plugins/`, read
its code, then run `pa plugins list`, `pa plugins trust NAME` and `pa plugins enable NAME`. `health_import` summarises an Apple
Health export and `runway` works out cash runway from a CSV file. A trusted plug-in runs as you, so trust only code you have read.

## Folder map

| Path | What is in it |
|---|---|
| `install.sh`, `constraints.txt` | the installer and its pinned versions |
| `models.toml` | speech models it can download, pinned by checksum |
| `deploy/searxng/` | settings for the optional search container |
| `scripts/` | lint, test and secret-scan helpers |
| `src/personal_assistant/agent/` | understanding a message: router, planner, crisis check, approval policy |
| `.../tools/` | the actions Jarvis can take, each with a risk level |
| `.../adapters/` | connections to the other apps |
| `.../security/` | login, consent, prompt-injection guard, encryption, limits |
| `.../voice/` | speech recognition, voice, wake phrase, microphone service |
| `.../web/`, `.../api/` | the browser interface and the local JSON API |
| `.../console/`, `.../services/`, `.../appshell/` | starting and watching apps, the desktop window |
| `.../data/`, `.../memory/` | the SQLite database, notes search, memories |
| `.../rituals/`, `.../proactive/`, `.../announce/` | reviews, the daily digest, reminders said aloud |
| `.../plugins/`, `.../importer/`, `.../switchover/` | plug-ins, and tools for moving from older installs |
| `tests/` | the test suite; `tests/safety_ratchet/` guards the safety rules |

## Privacy

- **On your computer:** chats, notes, settings and memories are in `~/.local/share/personal-assistant/`; settings files are in
  `~/.config/personal-assistant/`. The folders are private to your user. Use disk encryption to protect them.
- **To your model server:** your message, the conversation, and the data needed to answer. If that server is not yours, its owner
  can read all of it. Health and relationship details stay out until you allow them for that host with `pa advice setup`.
- **To the internet:** nothing by default, except packages and models when you install. Web search sends your search words.
- **No telemetry,** no account and no cloud copy.
- **Audio** is processed on your computer and is not kept. Transcripts of voice chats are, for 30 days by default (`pa purge`).
- **Backups are yours to make.** Stop the apps, then copy the folders above.

## Troubleshooting

Start with `pa status` (one screen, with a fix for each problem), then `pa doctor` (checks everything).

| Problem | Try |
|---|---|
| `pa: command not found` | add it to your `PATH` (step 2 of [Quick start](#quick-start)) |
| Only fixed commands work, or the model fails | `pa doctor --llm` |
| Voice does not hear or speak | `pa doctor --voice`; install PortAudio (see [Voice](#voice)) |
| Reminders never fire | `pa console up reminders` |
| The browser asks you to log in | `pa open`, while `pa serve` is running |
| No desktop control | check that `jarvis` is on your `PATH`, then restart |

## Honest limits

- **Health answers pass a rule-based gate,** in this app, before and after the model. It holds back diagnoses, doses, medicine changes
  and crisis texts. If the gate cannot run, health answers are withheld. Rules miss things: it reduces risk, it does not remove it.
- **Not medical advice, and not a crisis service.** A pattern check shows a fixed help card for crisis wording before any model
  is called. It misses many phrasings. In danger, call your local emergency number.
- **Models make mistakes.** Jarvis checks numbers and claims in code, and wrong answers still get through. Read a card before
  you approve it.
- **Speech recognition** is weaker with background noise and with mixed Hindi and English.
- **`pa services`** (one unit that runs every app) expects a wider set of apps. Use `pa console` unless you want to edit its catalogue.
- **Tested on** Ubuntu with GNOME. The Project Wellbeing connection is tested against its request format; try a question
  to confirm your setup. This repository is for Linux; macOS has
  [its own](https://github.com/chandraprvkvsh/jarvis-personal-assistant-macos).

## Uninstall

```sh
systemctl --user disable --now personal-assistant.service jarvis-console-voice.service
pa app uninstall
```

Then delete `~/.local/share/personal-assistant` (this **deletes your data**), `~/.config/personal-assistant`, the two unit files
in `~/.config/systemd/user/`, and this folder.

## Contributing

Bug reports, tests, documentation and fixes are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) first.

```sh
python3.12 -m venv .venv && . .venv/bin/activate
pip install -c constraints.txt -e '.[dev,vault]'
scripts/check.sh
```

The threat model, and how to report a vulnerability, are in [SECURITY.md](SECURITY.md).

## Licence

[MIT](LICENSE). Packages and models have their own licences, and two need care: the voice extra installs GPL-3.0 components, and the
optional wake model is non-commercial. Details: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

"Jarvis" is only this project's name. It is not affiliated with any company or product of that name.
