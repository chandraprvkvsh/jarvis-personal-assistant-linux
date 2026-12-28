# Security

Reporting a problem: see [the last section](#reporting). The rest of this file is the threat model and the controls.

## Assets
Personal task, goal, pipeline and focus data; health and mental-health data (vitalis, project-wellbeing); notes and
documents; the model endpoint credentials (`llm.env`); the ability to write to sibling apps and run desktop actions.

## Trust boundaries
- Local browser to the app: `127.0.0.1` only, port 8780 by default (`PA_PORT` or `[ports] assistant`, 1024-65535; the Origin allow-lists follow it). Startup refuses `0.0.0.0` and `::`. HttpOnly, SameSite=Strict session
  cookie from a one-time 60 s login token; allowed Host values; Origin check on non-GET; double-submit CSRF; WebSocket
  session and Origin checked before accept; strict CSP, no inline script or style, all assets vendored.
- App to sibling apps: loopback HTTP and read-only SQLite. Writes replay the browser form flow or use a separate
  bearer token (`assistant_token`) on the add-on apps.
- App to model endpoint: local-LAN only by default. Plain HTTP is allowed only to loopback and canonical private LAN addresses (use a network you trust; see README); HTTPS only to those hosts and to `.local`/`.lan`/`.home.arpa`/`.internal` names. HTTPS to a public host (a remote tunnel) is refused unless the user sets `llm_allow_public_https = true` in config.toml (or `PA_LLM_ALLOW_PUBLIC_HTTPS=1`), and odd numeric address forms, link-local/metadata addresses and URLs with credentials are refused. The UI warns where prompts go.
  Health and mental-health sources are not shared with the model by default.

## Main threats and controls
- **Prompt injection** (notes, documents, web, other apps' text): all outside content is wrapped as `<data>` with a per-turn
  nonce and sanitised; a tainted turn turns LOW tools, and plug-in reads that take free text, into CONFIRM; the model never chooses its own risk tier; model
  output is rendered with `textContent` only.
- **Over-powered tools:** no tool sends messages or email, submits applications, publishes, deletes other apps' data, runs
  a shell, or accepts vitalis or momentum proposals. CONFIRM actions are approved by a UI click, a notification button or `pa approve`, or (a short allowlist, see "Voice approvals") by a spoken challenge.
  Kill switch refuses every non-READ tool.
- **Unsafe health answers:** the health rules of Vitalis are vendored (`agent/vitalis_rules/`) and run in process on the question and
  on the answer (`agent/health_gate.py`, `adapters/local_safety.py`). They need neither Vitalis nor a network. If they fail, the gate is
  "unavailable" and health text is withheld (fail closed, `tests/advice/test_local_safety.py`). They are patterns: they miss wording.
- **Credentials:** `llm.env` must be a regular file, mode 0600, not a symlink; environment variables win; no other
  `llm.env` is ever opened. Audit-log details pass an allowlist redactor; health tool arguments are stored as a hash only.
- **Untrusted files:** ingest never follows symlinks, extracts text in a child process with time and memory limits.
- **Audit:** append-only `audit_log` (SQLite triggers).
- **The settings save cannot loosen safety.** `PUT /api/v1/settings` (the UI's whole-object save for appearance
  and layout) only tightens: the kill switch only goes on (off is `POST /api/v1/kill`, audited), a source policy only
  narrows, web search only goes off and its address is kept. A partial body or a page with old settings changes none of
  them; what was kept is audited by name (`settings.put_kept`).
- **Origins.** The documented browser origins are `http://127.0.0.1:<port>` and `http://localhost:<port>` for
  the assistant's own port; only they may write (non-GET) or open a WebSocket. A request whose `Origin` names any host
  that is not this computer is refused with 403 on every path and method, the open ones (`/auth`, `/static`, health)
  included. No `Origin`, the opaque `null` origin and loopback origins of other ports keep the older rules (reads need
  the session cookie; writes are refused).
- **Rate limits (`security/ratelimit.py`).** Ten wrong login tokens a minute from one caller (its Origin, or
  `direct`, or `cross-site`) answer 429 with `Retry-After`, 60 s doubling to 15 minutes; a good login clears it. A
  direct caller and a caller with an Origin are locked out whatever they send; in the shared `cross-site` bucket (any web
  page, and the app window's own handoff) only wrong tokens get the 429, so a page cannot lock the user out. The older
  per-kind lockout (5 wrong direct tokens, 30 s) is unchanged. The user's low-risk writes (chat tools that run without
  a card, quick actions, memories) share a ceiling of 120 a minute: over it a write answers "Paused: too many changes"
  (429 on HTTP) and is audited as `rate_limited`. Reads, the crisis card, approvals and the kill switch are never
  counted or refused by it.
- **The kill switch also stops memories and briefings.** With it on, creating a memory, editing its text,
  sharing or pinning it, accepting a suggestion (API and /memory page) and generating a briefing (API, scheduler,
  `pa briefing`) are refused (409, audited `refused:kill_switch`). Un-sharing, un-pinning and deleting a memory still
  work: they only take away. The crisis card comes before the switch.
- **Hidden characters (`security/textsafe.py`).** Every write tool on the chat path stores, previews and answers
  with its text cleaned of bidi overrides and marks, NUL and other control characters, zero-width and other format
  characters, lone surrogates and private-use code points (the quick actions already did). A newline in free text, and
  a joiner inside Devanagari or an emoji sequence, are kept. Text that is only hidden characters is refused.
- **Titles are data.** A task or goal title is the user's label. When the assistant suggests a step it quotes
  the title; a title worded as an order to the assistant ("Note for the assistant: ...", "SYSTEM: ...") is marked as a
  label in the advice context and is never offered as the assistant's own next step.
- **Crisis messages** are intercepted before any model call and shown as a fixed card. The check runs before every length
  limit: an over-long chat message or quick-action field with crisis wording gets the card, not a length error, and
  crisis wording is never stored as a memory. Their text is never stored (a fixed
  placeholder row plus an ids-only audit row) and crisis turns are never replayed to a model later.
- **Notes, logs and memories are classified by content** before storage: health or relationship text is filed private and never
  sent raw to a model, with or without consent ("Filed by content").

## Voice approvals
A spoken yes, a typed yes and a notification button work only when the preview shows every non-empty argument of the
action (`agent/approval_shown.py`): a cut text, or an id whose name could not be looked up, needs a click on the card.
With several actions waiting, a bare typed yes approves none of them: it lists them all, and only a number picks one. A card that
cannot show every argument whole keeps its Approve button off.

Spoken approval is an allowlist (`VOICE_CLASS` in `agent/policy.py`); every other tool is physical only. Health, mental-health and
desktop tools, accepting momentum proposals, turning the kill switch off, changing source sharing and the approval setting itself
never take a voice approval. Class A ("say yes") covers undoable tainted-LOW writes; class B ("confirm" plus a two-word code) covers
mark done, snooze, forget, capture note and tainted add-task.
- **The executor, not the model, makes the challenge.** The read-back is templated, passed as `TrustedText`, and untrusted preview text is
  stripped of approval words first. The code comes from the OS CSPRNG (2 of 128 words, about 14 bits), lives only in memory and is never
  written to the database, the audit log, a transcript or a log line. A hash would add nothing at 14 bits, so none is stored or claimed.
- **Reminders are class A.** `momentum.add_reminder` takes a spoken "yes", with the executor's read-back of the
  title and time first. Reason: a reminder only notifies the user, and the user wants a hands-free "remind me". This is the ONE loosening
  made for the advice layer, and it is not a precedent: no health, mental-health or desktop tool, and no tool that sends, deletes or
  changes data elsewhere, is voice-approvable (`voice_class` refuses those data classes whatever the table says, and a test walks the whole
  registry to prove it). Everything else about the challenge is unchanged: native half-duplex client only, 20 s window, one decision once.
  Review L4: the spoken "yes" applies only to a reminder the USER asked for: the fast router matched add_reminder on the
  user's words this turn, or the REMIND path made it (`voice_class(..., origin="remind")`). A planner proposal in a tainted turn (a web
  page or memory that says "set a reminder") stays physical-only. Until `voice_approval.offer` passes the proposal's origin, a REMIND
  proposal the router does not recognise (some Hinglish phrasings, the "at 6" follow-up) also needs a physical approval.
- **Evening-review answers are class A.** `rituals.evening_answer` saves the user's own
  answer to an evening-review question in the user's journal (`rit_evenings`). It is NOT model-callable (absent from every
  model tool list; a model call to it is "unknown tool"), and a spoken "yes" applies only when the loop's evening path proposed
  it from the user's words (audit origin `evening`, `OWNER_ORIGINS_BY_TOOL`). A health-flavoured answer is tagged private and
  proposed with origin `evening_private`: physical approval only, no spoken read-back of its text. The reminder note above
  still holds: no health, mental-health or desktop tool and nothing that sends or deletes elsewhere is voice-approvable.
- **Quick decisions are class A; owner forget stays class B.** `rituals.log_decision` takes one
  "yes" only when the fast router matched the USER's own untainted words ("log a decision: ..."; origin `router`,
  `OWNER_ORIGINS_BY_TOOL`; not model-callable; recorded on the voice allowlist).
  "forget X" finds the memory locally among all categories (the model never sees them) and proposes ONE card; it is
  still "confirm" plus a code or the card's Approve (a plain yes would loosen it: the safety ratchet refuses that
  without the user's written approval). A private or untagged memory's text is never put on the card. A model-proposed
  or echo-origin forget is now physical only (was class B: stricter). `momentum.set_task_date` (class A, origin
  `assist`) now writes through the Planner's direct `/tasks/{id}/due` route after that yes.
- **The `yes` mode (off by default, `pa voice set spoken-approval yes`).** A plain spoken "yes"
  approves the card instead of the two-word code, and `momentum.drop_tasks` (bulk delete, undoable), stopping or moving a
  reminder, a task's priority and starting or stopping an app take it too, only from the user's own words. Limits: the newest
  waiting card only (a newer one that was not read out blocks the yes); an action without an undo asks again and names itself; a
  "yes" after the window only has the newest card read out again (10 minutes, user's own requests); 40 questions an hour. A long
  bulk delete is read as a count and its first three names; the card shows all. Health, mental health, desktop control, private
  notes, model proposals of the user-only tools: still a click. All checks below stay.
- **No full-duplex voice approval.** Voice approval is offered only to a native client that declares `half_duplex` (or verified
  headphones) in its hello capabilities, and the 20 s window opens 400 ms after the client's `played{utterance_id}` ack. A browser tab, or a
  client that sends no capabilities, gets physical approvals only. Any capture that began before ack + 400 ms is rejected, as is any
  transcript at least 70% similar to the last 10 s of the assistant's own speech.
- **One decision, once.** The action goes proposed to approved by a conditional UPDATE, in the same transaction as the challenge going open
  to approved, so a click, a replay or a second window cannot run it twice. The arguments are re-read from the stored action row at
  execution and must match the challenge; an action whose arguments live only in memory (health) never gets a voice challenge.
- **Scope.** Only an action proposed by the current voice turn in the last 60 s is offered a challenge (routines and the announcer never are).
  One active challenge, 2 attempts, 20 s, at most 6 per hour counted from the database (a reconnect does not reset it). A meeting or call
  (microphone or camera in use), a locked screen, an unknown meeting or lock state, the kill switch, or a restart all mean no voice approval
  (a restart fails closed: open challenges are expired at start-up).
- **Asked fresh, and quiet.** The desktop is read again for every offer and every answer, never from an earlier
  read; a read that fails means no voice approval. While another app plays sound (any running playback stream that is not ours), no spoken
  "yes" or code is taken, in either mode: it could be the video's or the caller's. This is read when the speech begins and again when it
  is judged, so a short clip that has ended still counts. A spoken "no" and every physical approval keep working. Tests: `tests/core/test_review2.py`.
- **Replay hardening (voice-first pass).** Protections against a played-back read-back: (1) the read-back never contains the answer as one run
  of words ("To approve, say confirm, followed by the code: X Y"), so no tail of it is a valid answer; (2) the read-back stays in the echo
  memory for the whole life of its challenge, not 10 s from when it was queued; (3) every code is fresh: never one of the last 64 codes
  (salted hashes in memory only); (4) an answer that matches a recent old code is refused and audited as `replay`. Tests:
  `tests/voice_first/test_approval_replay.py`.
- **Shared rooms.** For approvals in shared rooms use headphones, set `show_code_on_screen` off, or turn voice approvals off.
  Health entries stay physical-only in every mode.
- **Audit:** `approval.challenge_issued`, `approval.attempt{result: match|mismatch|echo|replay|low_conf|timeout|meeting|...}` and
  `approval.decided{via: click|voice_yes|voice_code|notification|hotkey}`: ids, counts and enums only.
- **Physical channels** (UI click, notification buttons via `notify-send -A`, `osascript display dialog` on macOS, `pa approve`) are all
  refused while the screen is locked. `pa approve` approves only the currently challenged action, only while its window is open.
- **Convenience mode** (setting, off by default) lets a plain "yes" approve class B. A health
  quick-log stays physical (its arguments are not stored). `desktop.run` is never voice-approvable.
- **On-screen code:** `GET /api/v1/approvals/active` returns the code only while the window is open, with `Cache-Control: no-store`,
  only to a request carrying the UI's own origin; the UI should prefer Approve and Reject buttons over showing a code.

## Hands-free voice (wake word, barge-in, spoken errors)
- **Wake check.** Default is a text check on each VAD segment: the phrase must open the segment, a near-name on the deny list
  (`data/voice_wake_denylist.txt`: Peta, Petta, Pietra, Travis, ...) never matches, and a merged phrase must match letter for letter.
  Transcripts of non-wake segments are not stored or logged. Optional acoustic gate: openWakeWord with a model file YOU supply
  (`pa voice set wake-model /abs/path.onnx`); with it, the daemon drops segments the model did not fire on before anything leaves the
  daemon. openWakeWord's bundled pretrained models are CC BY-NC-SA 4.0 (non-commercial): none is bundled, and a bare model name is
  refused. Train your own with the upstream notebook (github.com/dscripka/openWakeWord, notebooks/automatic_model_training.ipynb).
  After the assistant speaks, approval answers and follow-ups need no wake word for 25 s.
- **Budgets.** The 12-per-minute budget counts wake CANDIDATES only (segments that start like the phrase, or acoustic detections); more
  means a TV or a room repeating the name: 5-minute pause, push-to-talk still works. A separate ceiling (40 segments a minute) caps CPU.
- **Barge-in needs headphones.** With `pa voice set headphones on`, 256 ms of the user's voice over the playback stops local audio and
  sends `barge_in`, which cancels the server's speech and the pending model call. On speakers the mic stays gated while the assistant
  speaks (no acoustic echo cancellation): no barge-in, by design; use the hotkey (`pa ptt toggle`) or "stop" after it finishes.
- **Spoken errors** (mic missing or busy, link down, model host unreachable, TTS failing) are rendered locally (espeak-ng) and played
  through the daemon's own sink as a gated utterance, or as a distinct tone; each kind at most once per 10 minutes, any at most once a
  minute, never in quiet hours (default 22:00-07:00). The desktop notification is always sent.
- **Settings changes** (`pa voice set|enable|disable`) are audited as `voice.setting_changed{setting}`: the name only, never the value.

## Advice layer (LOG, ASK, ADVISE, REMIND by one sentence)
- **Order in `run_turn`:** crisis check (fixed card, no model) -> corrected-reminder -> fast router and console commands -> spoken-intent
  rules (`agent/intent.py`) -> LOG / REMIND / ADVISE -> the planner for everything else. Rules decide; a model is not asked to classify
  unless the user switches `intent_model` on (off by default).
- **A spoken log is a proposal, never a write.** The target is chosen by rules (`agent/log_intent.py`) and is always forced to CONFIRM
  (the turn counts as tainted), so convenience mode never applies. The read-back is a template; free text only lands in a text field.
  Class A tools take "yes", class B "confirm" plus a code, health logs take a physical approval only. A repeat of the same proposal is
  one action (`_pending_twin`). "Undo that" reverses only this conversation's last succeeded class A action, within 10 minutes.
- **An advice answer is one model call with no tool list.** Context is a consent-checked, ranked, budgeted pack; every item is fenced as
  DATA with a per-turn nonce and a citation id; lead notes, traces and web text are never in it. The answer is checked in code before it
  is shown: the health input gate first (crisis, medicine change, emergency, minors, eating-disorder cues give fixed text and ZERO model
  calls; a gate that cannot run withholds health for the turn, and a health question then gets only the fixed "can't check" line with no
  model call), then the local dose/diagnosis/medicine regex (tapering, coming off, Hinglish "dawai band", named prescription medicines),
  the output gate and lint (if that output check cannot run, an answer that could touch health is replaced by the fixed line), unknown
  citations stripped, every number grounded in the pack or the question (one regeneration, then the sentence is replaced), markdown and
  length capped. The turn is saved as tainted. The "what I used" ids come from `message_context`; that wording is never put in a prompt.
- **Consent is untouched:** nothing in this path can read, change or widen it, and no registered tool name matches `consent|advice`.
  Health and relationship are allowed ONLY through Advice setup (`pa advice setup` or /settings/advice, which show the host and need the
  typed confirmation word); `pa consent set` can only deny them. The settings page refuses changes while the screen is locked AND when
  the lock state cannot be read (use the terminal then). `pa doctor` reads the model config without moving the host consent is bound to.
  The audit's `host_sha8` is HMAC-SHA256 keyed with a random local secret (`host_hash.key`, 0600, beside the database).
- **Quick actions:** every quick action (task, note, lead, focus, relationship, health) runs the crisis check first; a hit returns the
  fixed card, writes nothing and audits the kind only. A request_id is bound to a hash of the body: reusing it with different content is
  409 `request_id_reused`. The per-request lock map is cleaned on every exit and capped at 1024 keys in flight.

## Reporting
Please report a vulnerability privately: open a private security advisory on the GitHub repository (Security tab), or contact
the maintainer directly. Do not open a public issue, and do not include real secrets or personal data. This is a hobby-scale,
local-only project: there is no bug bounty and no guaranteed response time.
