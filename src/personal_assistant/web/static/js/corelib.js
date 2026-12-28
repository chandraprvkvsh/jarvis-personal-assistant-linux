// Pure helpers for the Console's look: which state the reactor core shows, and the side cards. No DOM, no network.
// The core only mirrors what the page already knows; it never decides anything. A card is built from real values in the
// overview or left out: a missing number is never shown as 0.
import { todaySections } from "./consolelib.js";

const LISTENING = new Set(["listening", "recording", "followup"]);
const THINKING = new Set(["thinking", "transcribing"]);

/** {state, label} for the core. `voice` is the word the page shows after "Voice: ". */
export function coreState({ kill = false, paused = false, busy = false, talking = false, voice = "" } = {}) {
  if (kill) return { state: "off", label: "Kill switch on" };
  if (talking) return { state: "listening", label: "Listening" };
  if (voice === "speaking") return { state: "speaking", label: "Speaking" };
  if (busy || THINKING.has(voice)) return { state: "thinking", label: "Thinking" };
  if (paused) return { state: "off", label: "Paused" };
  if (LISTENING.has(voice)) return { state: "listening", label: "Listening" };
  if (voice === "muted") return { state: "idle", label: "Muted" };
  if (voice === "error" || voice === "paused-by-budget") return { state: "off", label: voice === "error" ? "Voice problem" : "Voice resting" };
  return { state: "idle", label: "Ready" };
}

/** The overview's voice object with the newer state on top. No live state (no provider, a failed check): the overview's. */
export function mergeVoice(overview, live) {
  if (!live || typeof live !== "object" || typeof live.state !== "string" || !live.state) return overview;
  const base = overview && typeof overview === "object" ? overview : {};
  return { ...base, state: live.state, ...(typeof live.muted === "boolean" ? { muted: live.muted } : {}) };
}

/** Milliseconds to the next check: about a second while the voice service runs, slower when it is off or not answering. */
export function voiceDelay(live) {
  return live && typeof live.state === "string" && live.state && live.state !== "off" ? 1000 : 5000;
}

const has = (v) => typeof v === "number" && Number.isFinite(v);
const data = (ov, id) => (ov && ov[id] && ov[id].status === "ok" && ov[id].data && typeof ov[id].data === "object" ? ov[id].data : null);
const rowsOf = (pairs, src) => pairs.filter(([, key]) => has(src[key]) && src[key] > 0).map(([label, key, unit]) => ({ label, value: String(src[key]) + (unit || "") }));

/** The side cards: {left, right}, each a list of {id, title, rows: [{label, value, warn?, done?, target?}]}. */
export function glanceCards(ov, today = "") {
  const left = [], right = [];
  const add = (side, id, title, rows) => { if (rows.length) side.push({ id, title, rows }); };

  const tasks = todaySections(ov).find((s) => s.id === "tasks");
  const items = tasks && tasks.status === "ok" ? tasks.items : [];
  add(left, "today", "Today", items.slice(0, 6).map((i) => ({ label: i.text, value: today && i.note === "due " + today ? "today" : i.note, warn: i.note === "overdue" })));

  const bal = data(ov, "balance");
  const areas = bal && bal.areas && typeof bal.areas === "object" ? Object.values(bal.areas) : [];
  const aims = areas.flatMap((a) => (Array.isArray(a) ? a : [])).filter((x) => x && x.available !== false && typeof x.label === "string" && has(x.done) && has(x.target) && x.target > 0);
  add(left, "week", "This week", aims.slice(0, 5).map((x) => ({ label: x.label.slice(0, 60), value: `${x.done} of ${x.target}`, done: x.done, target: x.target })));

  const fo = data(ov, "focus"), pl = data(ov, "pipeline"), he = data(ov, "health");
  if (fo) add(right, "focus", "Focus", rowsOf([["Distraction time today", "minutes_today", " min"], ["Categories over limit", "over_limit"]], fo));
  if (pl) add(right, "pipeline", "Pipeline", rowsOf([["Open deals", "open_deals"], ["Follow-ups due", "followups_due"], ["Stale deals", "stale_deals"], ["Deadlines in 14 days", "deadlines_14d"]], pl));
  if (he) add(right, "health", "Health log", rowsOf([["Unread notifications", "unread_notifications"], ["Reminders due", "due_reminders"], ["Proposals waiting", "proposals_pending"]], he)); // counts only, as in Today
  return { left, right };
}
