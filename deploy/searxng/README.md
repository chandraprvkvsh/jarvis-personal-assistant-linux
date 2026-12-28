# Jarvis's own SearXNG

Web search for the assistant (`web.search`), in its own container, on **127.0.0.1:28888** only. It does not depend on,
share anything with, or touch Project Wellbeing's SearXNG (`project-wellbeing-searxng-1` on 8888).

## Start and stop

The console does everything with `docker compose -p jarvis-searxng` (no other project name is accepted):

```bash
pa console up searxng       # first run: creates the secret, pulls the image if needed, waits for the healthcheck
pa console status searxng
pa console logs searxng     # docker compose logs --tail 200
pa console down searxng     # docker compose down (no volumes exist)
```

`pa console up all` starts it with the core apps once web search is on (Settings: "Allow web search", or the `web`
source).

By hand (what the console runs):

```bash
SECRET_FILE="${XDG_DATA_HOME:-$HOME/.local/share}/personal-assistant/searxng/secret_key"
SEARXNG_SECRET="$(cat "$SECRET_FILE")" JARVIS_SEARXNG_PORT=28888 \
  docker compose -p jarvis-searxng -f deploy/searxng/docker-compose.yml up -d --wait
```

## Which instance web search uses

1. `PA_PORT_SEARXNG` or `[ports] searxng = N` in config.toml, when set.
2. Else Jarvis's own on 28888, when `GET /healthz` answers.
3. Else the shared one on 8888, with a warning in the log and in `pa doctor` ("web search" row).

## What is in the container

| Setting | Value | Why |
|---|---|---|
| Image | `docker.io/searxng/searxng@sha256:8bdd9aa1...` (release 2026.10.17-1c10abe2d) | official image, pinned; `JARVIS_SEARXNG_IMAGE` overrides |
| Port | `127.0.0.1:${JARVIS_SEARXNG_PORT:-28888}` -> 8080 | loopback only; 8888 is refused by the console |
| User | 977:977 (the image's `searxng` user) | the image has no USER line and would run as root |
| Filesystem | read-only root; tmpfs `/tmp`, `/etc/searxng`, `/var/cache/searxng`; settings.yml bind-mounted read-only | nothing persists; `down` leaves nothing behind |
| Privileges | `cap_drop: [ALL]`, `no-new-privileges`, `privileged: false`, `init` | |
| Limits | 1 CPU, 512 MB, 128 pids | keeps the machine cool and responsive |
| Health | `wget http://127.0.0.1:8080/healthz` every 15 s | |
| Restart | `unless-stopped` | always on in the background and back after a reboot; `pa console down searxng` removes it |
| Secret | `SEARXNG_SECRET` env, from a 0600 file created on first use (above) | never in git; `docker inspect` shows it to Docker-group users |

settings.yml: `limiter: false` (loopback, one user; the limiter also needs valkey), `public_instance: false`,
`image_proxy: false`, `formats: [html, json]`, `safe_search: 1` (moderate), `autocomplete: ""`,
`request_timeout: 5.0`, `enable_metrics: false`. Engines (no API keys): duckduckgo web, mojeek, seznam
(weight 0.8, 3 s), bing (weight 0.3), wikipedia, ddg definitions, currency; news: bing news, duckduckgo
news, mojeek news, yahoo news, wikinews. Why these: they answered in a small test (10 queries per engine from one home connection). yandex answered well and is left off on purpose (settings.yml says why).

**After changing settings.yml the container must be recreated** (it reads the file at start):
`pa console down searxng && pa console up searxng`, or the `docker compose -p jarvis-searxng ... up -d --wait
--force-recreate` line above.

Sources: docs.searxng.org/admin/installation-docker.html, docs.searxng.org/admin/settings/,
github.com/searxng/searxng (container/Dockerfile, container/entrypoint.sh, searx/settings.yml), and the image itself
(`searx/settings_defaults.py`: `secret_key` reads `SEARXNG_SECRET`; `webapp.py`: exits when the key is `ultrasecretkey`).

## When engines block (CAPTCHA, 429, "access denied")

Engines that see too many queries from one IP answer with a CAPTCHA or 429; SearXNG then suspends that engine
(image defaults, `search.suspended_times`: CAPTCHA 3600 s, access denied and too many requests 180 s) and returns results from the others. In one
test from a home connection (10 queries per engine: duckduckgo
web, seznam, bing and, in bursts, mojeek for web; bing news / duckduckgo news / yahoo news / mojeek news / wikinews for
news; duckduckgo's html endpoint, brave, google, startpage, qwant, yahoo and wikidata were blocked). SearXNG asks every enabled engine at once and merges what comes back, so there is no
order to tune: what matters is that at least two independent engines answer. If too few engines answer:

1. Swap engines under `keep_only` in settings.yml (startpage, qwant, google, yahoo need no key but blocked here), then
   `pa console down searxng && pa console up searxng` (a restart also clears the suspensions).
2. Shorten suspensions (`search.suspended_times` in settings.yml) only if you accept more blocked requests.
3. Spread load: the shared 8888 instance and this one leave from the same IP, so heavy use of one blocks both.
4. Leave the limiter off: it limits clients of this instance (only you), not the engines.
5. Fallback order for the assistant: Jarvis's own instance (28888), then the shared one on 8888 (with a notice), then a
   plain "web search is not reachable" answer. The two instances share one IP, so a block usually hits both.
