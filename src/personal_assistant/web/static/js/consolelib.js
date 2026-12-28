// Pure helpers for the Console page (no DOM, no network), so they can be unit-tested with `node --test`.

export const GROUPS = [
  { kind: "core", title: "Core apps" },
  { kind: "optional", title: "Optional" },
  { kind: "tool", title: "Tools" },
  { kind: "desk", title: "Desktop" },
];

// Plain-words descriptions by service id. An id this table does not know gets a sentence for its group instead.
const DESCRIPTIONS = {
  planner: "Your tasks, time blocks, reminders and weekly balance.",
  vitalis: "Your health log and trends. Private: it stays on this computer.",
  work: "Focus sessions and the pipeline (leads and follow-ups).",
  wellbeing: "The wellbeing journal app.",
  searxng: "The private web search the assistant uses.",
  "model-harness": "Checks the model on the other laptop and runs agent tests.",
  tracefence: "Scans an AI agent's trace file for risky behaviour.",
  "jarvis-computer-use-agent": "Lets the assistant click and type on this screen, only with your approval.",
  voicelog: "A voice journal you can open in the browser.",
  assistant: "This assistant's own desk app.",
};
const KIND_FALLBACK = {
  core: "One of your main apps.",
  optional: "An extra app.",
  tool: "A command-line tool the console can check.",
  desk: "Controls something on this computer's screen.",
};

export function describe(svc) {
  return DESCRIPTIONS[svc.id] || KIND_FALLBACK[svc.kind] || "A local app or tool.";
}

/** "Planner (momentum)" -> "Planner": the part in brackets is jargon; the id is shown in small print instead. */
export function friendlyName(title) {
  const t = String(title || "").replace(/\s*\([^)]*\)\s*$/, "").trim();
  return t || String(title || "");
}

// state text from the console service -> words, a tone, and an icon from the sprite. Never colour alone: an icon and words.
const STATES = {
  running: { label: "Running", tone: "ok", icon: "ok" },
  starting: { label: "Starting", tone: "warn", icon: "clock" },
  stopped: { label: "Stopped", tone: "quiet", icon: "stop" },
  unreachable: { label: "Not reachable", tone: "warn", icon: "warn" },
  unhealthy: { label: "Not answering", tone: "warn", icon: "warn" },
  "not installed": { label: "Not installed", tone: "quiet", icon: "info" },
  "port busy (not ours)": { label: "Port used by something else", tone: "bad", icon: "bad" },
  disabled: { label: "Switched off", tone: "quiet", icon: "info" },
  refused: { label: "Refused: protected port", tone: "bad", icon: "bad" },
  unknown: { label: "Cannot verify it is private", tone: "warn", icon: "warn" },
  error: { label: "Setting problem", tone: "bad", icon: "bad" },
};

// "refused" has several reasons; only a live app's port is a protected port. `detail` is the service's own sentence.
export function stateView(state, detail) {
  if (state === "refused" && detail && !/live app/.test(detail)) {
    const label = /kill switch/.test(detail) ? "Refused: the kill switch is on" : "Refused";
    return { ...STATES.refused, label };
  }
  return STATES[state] || { label: String(state || "Unknown"), tone: "quiet", icon: "info" };
}

/** What the tile's buttons may do right now, and why not (shown as text, because a disabled button says nothing). */
export function actions(svc, killOn) {
  const st = svc.state;
  const live = st === "running" || st === "starting" || st === "unhealthy" || st === "unknown";
  if (svc.self) return { start: false, stop: false, why: "This is the app you are using right now." };
  if (st === "error") return { start: false, stop: false, why: "" };
  if (svc.managed === "external") {
    return { start: false, stop: false, why: "Runs in its own container: manage it with docker compose. The console only checks it." };
  }
  if (!svc.startable) {
    return { start: false, stop: false, why: "You start this one yourself. The console only checks it." };
  }
  if (st === "not installed" || st === "disabled" || st === "refused" || st === "port busy (not ours)") {
    return { start: false, stop: false, why: "" };
  }
  if (killOn && !live) return { start: false, stop: false, why: "Kill switch is on, so starting is paused." };
  return { start: st === "stopped", stop: live, why: "" };
}

/** An address the Open link may use: http(s) on this computer only. */
export function loopbackUrl(url) {
  try {
    const u = new URL(String(url));
    if (u.protocol !== "http:" && u.protocol !== "https:") return null;
    if (u.hostname !== "127.0.0.1" && u.hostname !== "localhost" && u.hostname !== "[::1]") return null;
    return u.href;
  } catch { return null; }
}

/** Seconds between status checks: 5 s, then doubling after each failed request, never more than 60 s. */
export function nextDelay(failures, base = 5000, cap = 60000) {
  if (!failures) return base;
  return Math.min(cap, base * 2 ** Math.min(failures, 10));
}

export function visibleServices(rows) {
  return (Array.isArray(rows) ? rows : []).filter((r) => r && r.enabled !== false && typeof r.id === "string");
}

export function clock(date = new Date()) {
  const p = (n) => String(n).padStart(2, "0");
  return `${p(date.getHours())}:${p(date.getMinutes())}:${p(date.getSeconds())}`;
}

/** Overview lines from /ui/tracker and /ui/status. Plain strings only. */
export function overviewLines(tracker, status) {
  const out = [];
  const pending = status && Array.isArray(status.pending) ? status.pending.length : null;
  if (pending !== null) out.push(["Waiting for you", pending === 0 ? "Nothing to approve" : pending + (pending === 1 ? " approval" : " approvals")]);
  if (tracker && Array.isArray(tracker.timeline)) {
    const n = (k) => tracker.timeline.filter((x) => x.kind === k).length;
    const parts = [];
    const tasks = n("task"), blocks = n("block"), rem = n("reminder");
    if (tasks) parts.push(tasks + (tasks === 1 ? " task" : " tasks"));
    if (blocks) parts.push(blocks + (blocks === 1 ? " time block" : " time blocks"));
    if (rem) parts.push(rem + (rem === 1 ? " reminder" : " reminders"));
    out.push(["Today", parts.length ? parts.join(", ") : "A clear day"]);
    const next = tracker.timeline.find((x) => x.start);
    if (next) out.push(["Next up", `${next.start} ${String(next.title || "").slice(0, 80)}`]);
  }
  if (tracker && Array.isArray(tracker.pace) && tracker.pace.length) {
    const p = tracker.pace[0];
    out.push(["Focus this week", `${p.done} of ${p.target} ${String(p.key || "").slice(0, 40)}`.trim()]);
  }
  return out;
}

/** The models panel, from GET /api/v1/console/models (or null when the request failed). */
export function modelView(res) {
  if (!res) return { tone: "warn", icon: "warn", label: "Could not check", model: null, ms: null, note: "The console service did not answer." };
  const note = typeof res.reason === "string" ? res.reason.slice(0, 240) : "";
  const ms = Number.isFinite(res.latency_ms) ? res.latency_ms : null;
  const model = typeof res.model === "string" && res.model ? res.model : null;
  switch (res.status) {
    case "ok": return { tone: "ok", icon: "ok", label: "Reachable", model, ms, note: "" };
    case "paused": return { tone: "warn", icon: "power", label: "Paused", model: null, ms: null, note: note || "The kill switch is on." };
    case "not_installed": return { tone: "quiet", icon: "info", label: "Not set up", model: null, ms: null, note };
    case "refused": return { tone: "bad", icon: "bad", label: "Refused", model: null, ms, note };
    default: return { tone: "bad", icon: "bad", label: res.reachable ? "Reachable, model missing" : "Not reachable", model, ms, note };
  }
}

export const EXAMPLES = ["What is running?", "Start the Planner", "Check the model on the other laptop"];

// ------------------------------------------------------------------ the one interface: quick actions, Today, advice, what-I-used, voice
const clip = (v, n) => String(v === undefined || v === null ? "" : v).slice(0, n);

/** The seven quick kinds. Fields: name, label, type, max, required. `focus` is distraction-only: there is no win option. */
export const QUICK_KINDS = {
  task: { label: "Task", endpoint: "task", button: "Add task", notice: "Goes to the Planner as a new task.", fields: [
    { name: "title", label: "What needs doing", type: "text", max: 200, required: true },
    { name: "due", label: "Due date (optional)", type: "date" },
  ] },
  reminder: { label: "Reminder", endpoint: "reminder", button: "Set reminder", notice: "Sets a reminder in the Planner at that time. Pressing the button is your approval.", fields: [
    { name: "text", label: "Remind me to", type: "text", max: 200, required: true },
    { name: "when", label: "When", type: "datetime-local", required: true },
  ] },
  note: { label: "Note", endpoint: "note", button: "Save note", notice: "Sent to the Planner. It turns into suggestions you review there.", fields: [
    { name: "text", label: "Your note", type: "textarea", max: 2000, required: true },
  ] },
  focus: { label: "Focus: log a distraction", endpoint: "focus", button: "Log distraction", notice: "Logs a distraction in Focus Shield. Only distractions can be logged here.", fields: [
    { name: "note", label: "What pulled you away (optional)", type: "text", max: 200 },
    { name: "minutes", label: "Minutes lost", type: "number", min: 1, max: 600, value: "5", required: true },
    { name: "category", label: "Category (optional)", type: "text", max: 60 },
  ] },
  lead: { label: "Lead", endpoint: "lead", button: "Add lead note", notice: "This works only for an organisation that already has an open deal in Business Hub. Otherwise it is refused and nothing is saved.", fields: [
    { name: "org", label: "Organisation (must have an open deal)", type: "text", max: 120, required: true },
    { name: "note", label: "Note", type: "textarea", max: 1000, required: true },
    { name: "next_followup", label: "Follow-up date (optional)", type: "date" },
  ] },
  health: { label: "Health", endpoint: "health", button: "Send to health log", notice: "This text goes only to your health log, as a proposal. Nothing is saved until you confirm it there. This page does not keep it.", fields: [
    { name: "text", label: "What to record", type: "textarea", max: 2000, required: true, sensitive: true },
  ] },
  relationship: { label: "Relationship note", endpoint: "relationship", button: "Save private note", notice: "A private note. It stays on this computer and is never shared with the model.", fields: [
    { name: "text", label: "Private note", type: "textarea", max: 500, required: true, sensitive: true },
  ] },
};

/** The words shown after a quick action succeeded: the fixed message, plus a Planner warning when there is one (a note
 * saved without parsing because the Planner has no model, D2). Plain text only (textContent). */
export function quickResultText(d) {
  const msg = clip((d && (d.message || d.reply)) || "Done.", 300);
  const warn = d && typeof d.warning === "string" ? clip(d.warning, 300) : "";
  return warn ? msg + " " + warn : msg;
}

/** The JSON the server expects (and nothing else). Every write says `confirm: true` and carries the request id. */
export function quickBody(kind, v, requestId) {
  const k = QUICK_KINDS[kind];
  if (!k) return null;
  const s = (name) => String((v && v[name]) ?? "").trim();
  const body = {};
  const put = (name) => { if (s(name)) body[name] = s(name); };
  switch (kind) {
    case "task": put("title"); put("due"); break;
    case "reminder": put("text"); put("when"); break;
    case "note": case "health": case "relationship": put("text"); break;
    case "focus": body.kind = "distraction"; put("note"); body.minutes = Number.parseInt(s("minutes"), 10); put("category"); break;
    case "lead": put("org"); put("note"); put("next_followup"); break;
    default: return null;
  }
  body.request_id = requestId;
  body.confirm = true;
  return body;
}

/** Plain words for a failed quick write. */
export function quickErrorText(status, data) {
  const said = data && typeof data.error === "string" ? clip(data.error, 300) : "";
  if (status === 0) return "Console could not be reached. Nothing was saved.";
  if (status === 403) return "This page was open too long. Reload it and try again.";
  if (said) return said;
  if (status === 503) return "That app is not running: start it from the Console (or, if it runs in its own container, with docker compose), then try again.";
  return "That did not work (" + status + "). Nothing was saved.";
}

const APPS = { momentum: ["planner", "Planner"], vitalis: ["vitalis", "Vitalis"], work: ["work", "Work"] };
const SECTION_APP = { tasks: "planner", reminders: "planner", balance: "planner", pipeline: "work", focus: "work", health: "vitalis" };
const APP_NAME = { planner: "Planner", vitalis: "Vitalis", work: "Work" };
const sec = (o, k) => (o && typeof o === "object" && o[k] && typeof o[k] === "object" ? o[k] : null);
const secData = (o, k) => { const s = sec(o, k); return s && s.status === "ok" && s.data && typeof s.data === "object" ? s.data : null; };
const num = (v) => (Number.isFinite(Number(v)) ? String(Number(v)) : "0");

/** View models for the Today card. Each section is independent; a failed one says which app to start. */
export function todaySections(ov) {
  const states = new Map();
  const ss = secData(ov, "service_state");
  if (ss && Array.isArray(ss.services)) for (const r of ss.services) if (r && typeof r.id === "string") states.set(r.id, String(r.state));
  const down = (id, title, why) => {
    const app = SECTION_APP[id];
    const name = APP_NAME[app];
    const st = states.get(app);
    const running = st === "running";
    const message = running ? `${name} is running but did not answer: ${clip(why || "no reason given", 120)}` : `${name} is not running: start it.`;
    return { id, title, status: "down", app, appName: name, message, startable: !running };
  };
  const out = [];

  const t = secData(ov, "tasks"), r = secData(ov, "reminders");
  if (t || r) {
    const items = [];
    for (const x of (t && Array.isArray(t.tasks) ? t.tasks : []).slice(0, 8)) if (x) items.push({ text: clip(x.title, 120), note: x.overdue ? "overdue" : x.due_date ? "due " + clip(x.due_date, 10) : "" });
    for (const x of (r && Array.isArray(r.reminders) ? r.reminders : []).slice(0, 8)) if (x) items.push({ text: clip(x.title, 120), note: "reminder" });
    out.push({ id: "tasks", title: "Tasks and reminders", status: "ok", items, empty: "Nothing due today." });
  } else out.push(down("tasks", "Tasks and reminders", (sec(ov, "tasks") || {}).reason));

  const bal = secData(ov, "balance");
  if (bal && bal.areas && typeof bal.areas === "object") {
    const titles = [["personal_life", "Personal life"], ["love_life", "Relationships"], ["startup", "Startup"]];
    const groups = titles.map(([key, title]) => {
      const rows = (Array.isArray(bal.areas[key]) ? bal.areas[key] : []).map((x) => [clip(x && x.label, 60), x && x.available === false ? "no data yet" : `${num(x && x.done)} of ${num(x && x.target)}`]);
      return { title, rows };
    });
    const extra = [];
    if (Number.isFinite(bal.days_left)) extra.push(`${bal.days_left} ${bal.days_left === 1 ? "day" : "days"} left this week`);
    if (bal.warning) extra.push(clip(bal.warning, 200));
    out.push({ id: "balance", title: "Balance this week", status: "ok", groups, extra });
  } else out.push(down("balance", "Balance this week", (sec(ov, "balance") || {}).reason));

  const pl = secData(ov, "pipeline");
  if (pl) {
    const rows = [["Open deals", num(pl.open_deals)], ["Follow-ups due", num(pl.followups_due)], ["Stale deals", num(pl.stale_deals)], ["Deadlines in 14 days", num(pl.deadlines_14d)]];
    if (pl.stages && typeof pl.stages === "object" && !Array.isArray(pl.stages)) for (const [k, v] of Object.entries(pl.stages).slice(0, 8)) rows.push([clip(k, 30), num(v)]);
    out.push({ id: "pipeline", title: "Pipeline", status: "ok", rows });
  } else out.push(down("pipeline", "Pipeline", (sec(ov, "pipeline") || {}).reason));

  const fo = secData(ov, "focus");
  if (fo) out.push({ id: "focus", title: "Focus", status: "ok", rows: [["Distraction time today", `${num(fo.minutes_today)} min`], ["Categories over their limit", `${num(fo.over_limit)} of ${num(fo.categories)}`]] });
  else out.push(down("focus", "Focus", (sec(ov, "focus") || {}).reason));

  const h = secData(ov, "health"); // counts only: the server never sends titles and this view never reads any
  if (h) out.push({ id: "health", title: "Health log", status: "ok", rows: [["Unread notifications", num(h.unread_notifications)], ["Reminders due", num(h.due_reminders)], ["Proposals waiting for you", num(h.proposals_pending)]] });
  else out.push(down("health", "Health log", (sec(ov, "health") || {}).reason));

  if (ss && Array.isArray(ss.services)) {
    const apps = ss.services.filter((x) => x && typeof x.id === "string" && x.state !== "disabled").map((x) => ({ id: x.id, name: friendlyName(clip(x.title, 80)), up: x.state === "running", state: String(x.state) }));
    out.push({ id: "apps", title: "Apps", status: "ok", apps });
  } else out.push({ id: "apps", title: "Apps", status: "down", app: null, message: "The list of apps is not available right now.", startable: false });
  return out;
}

/** The advice chip's words, from GET /api/v1/advice/status. */
export function adviceView(st) {
  if (!st || typeof st !== "object" || typeof st.badge !== "string" || !st.badge) return { available: false, text: "Advice mode status is not available right now.", needsSetup: false, banner: "" };
  return { available: true, text: clip(st.badge, 120), needsSetup: st.needs_setup === true, banner: typeof st.banner === "string" ? clip(st.banner, 300) : "" };
}

const PRIVATE_CATEGORIES = new Set(["health", "relationship"]);
const SOURCE_WORDS = { momentum: "planner", business_hub: "work pipeline", focus_shield: "focus shield", vitalis: "health log", balance: "balance", memory: "memories", notes: "notes", profile: "profile" };

/** The "What I used" panel, from GET /api/v1/messages/{id}/context. Never item text; private categories show no reference. */
export function contextView(status, data) {
  if (status === 404) return { state: "none", summary: "Nothing was recorded for this reply.", used: [], withheld: [] };
  if (status !== 200 || !data || !Array.isArray(data.used) || (data.withheld !== undefined && (typeof data.withheld !== "object" || data.withheld === null))) {
    return { state: "error", summary: "What I used could not be loaded.", used: [], withheld: [] };
  }
  const used = data.used.filter((x) => x && typeof x === "object").slice(0, 60).map((x) => ({
    id: clip(x.cid, 40),
    source: clip(SOURCE_WORDS[x.source] || x.source, 40),
    ref: PRIVATE_CATEGORIES.has(x.category) ? "" : clip(x.ref, 60),
  }));
  const withheld = Object.entries(data.withheld || {}).filter(([, n]) => Number(n) > 0).sort((a, b) => (a[0] < b[0] ? -1 : 1)).map(([c, n]) => `${num(n)} ${clip(c, 30)} ${Number(n) === 1 ? "item" : "items"} withheld`);
  return { state: "ok", summary: typeof data.owner_view === "string" ? clip(data.owner_view, 300) : "", used, withheld };
}

/** The listening-state placeholder. `voice` may be a state word or {state}. Absent means not connected. */
export function voiceView(v) {
  const state = typeof v === "string" ? v : v && typeof v === "object" && typeof v.state === "string" ? v.state : "";
  const s = clip(state.trim(), 30);
  if (!s) return { connected: false, state: "not connected", text: "Voice: not connected" };
  return { connected: true, state: s, text: "Voice: " + s };
}

/** Whether this poll should also refresh Today: every 6th poll, and slower while the overview keeps failing. */
export function overviewDue(tick, failures) {
  return tick % (6 * 2 ** Math.min(failures, 3)) === 0;
}

/** A link target the page may follow: a path on this site, or an http(s) address on this computer. */
export function safeLink(url) {
  if (typeof url !== "string" || !url) return null;
  if (url.startsWith("/") && !url.startsWith("//") && !url.includes("\\")) return url;
  return loopbackUrl(url);
}

// ---- the quick crisis card's follow-up: "Do you want me to keep talking?" answered with a button. The server
// returns fixed words (agent/crisis.py stay_reply); console.js shows them with textContent only.
export const STAY_ANSWERS = [{ answer: "yes", label: "Yes, keep talking" }, { answer: "no", label: "No, thanks" }];

export function stayView(res) {
  const d = res && res.data && typeof res.data === "object" ? res.data : null;
  if (res && res.ok && d && d.crisis === true && d.card && typeof d.card.title === "string") return { kind: "card", card: d.card };
  if (res && res.ok && d && typeof d.reply === "string") return { kind: "reply", text: clip(d.reply, 1000) };
  if (!res || res.status === 0) return { kind: "error", text: "Console could not be reached. The numbers on the card still work." };
  const said = d && typeof d.error === "string" ? clip(d.error, 300) : "That did not work.";
  return { kind: "error", text: said + " The numbers on the card still work." };
}
