// Pure view models for the Console's read-only "Settings at a glance" panel. Input is the {ok, status, data} that api() returns.
// Nothing here can change a setting: consent, plug-in trust and voice approvals are changed on their own pages or in `pa`.
import { adviceView } from "./consolelib.js";

const clip = (v, n) => String(v === undefined || v === null ? "" : v).slice(0, n);
const obj = (v) => (v && typeof v === "object" && !Array.isArray(v) ? v : null);
const good = (r) => !!r && r.ok === true && obj(r.data) !== null;
const failWords = (r, what, notRunning) => {
  const s = r ? r.status : 0;
  if (s === 501 || s === 404) return notRunning;
  if (s === 401) return "Your sign-in has ended: run `pa open` to sign in again.";
  return `${what} could not be loaded. Try Refresh.`;
};
const err = (message) => ({ state: "error", rows: [], items: [], note: "", warning: "", message });

const MODE = { ptt: "Push to talk", handsfree: "Hands-free" };

export function voiceBox(settingsRes, voice) {
  if (!good(settingsRes) || !obj(settingsRes.data.voice)) return err(failWords(settingsRes, "Voice settings", "Settings are not available here."));
  const s = settingsRes.data.voice;
  const hp = voice && typeof voice === "object" && typeof voice.headphones === "boolean" ? (voice.headphones ? "Yes" : "No") : "Not reported: the voice service has not said";
  const phrase = typeof s.wake_phrase === "string" && s.wake_phrase.trim() ? clip(s.wake_phrase, 60) : "Not set";
  return { state: "ok", rows: [["Mode", MODE[s.mode] || clip(s.mode, 30) || "Unknown"], ["Wake phrase", phrase], ["Headphones", hp], ["Voice name", clip(s.voice, 60) || "Default"]], items: [], note: "", warning: "", message: "" };
}

export function proactiveBox(res) {
  if (!good(res) || !obj(res.data.settings) || !obj(res.data.digest)) return err(failWords(res, "Proactive settings", "Proactive messages are not running."));
  const d = res.data, s = d.settings;
  const rows = [
    ["Daily digest", d.digest.enabled === true ? `On, at ${clip(d.digest.time || s.digest_time, 5)}` : "Off"],
    ["Spoken messages today", `${Number(d.used_today) || 0} of ${Number(s.budget_per_day) || 0} used`],
    ["Held for the digest", String(Number(d.held_for_digest) || 0)],
  ];
  const q = obj(d.quiet_hours);
  if (q && q.start && q.end) rows.push(["Quiet hours", `${clip(q.start, 5)} to ${clip(q.end, 5)}`]);
  return { state: "ok", rows, items: [], note: "To change these, use `pa proactive` in a terminal.", warning: "", message: "" };
}

export function ritualsBox(res) {
  if (!good(res) || !Array.isArray(res.data.prompts)) return err(failWords(res, "Rituals", "Rituals are not running."));
  const items = res.data.prompts.filter((p) => p && typeof p.text === "string").slice(0, 8).map((p) => ({ text: clip(p.text, 200), note: "" }));
  if (!items.length) return { state: "empty", rows: [], items: [], note: "", warning: "", message: "Nothing is due today." };
  return { state: "ok", rows: [], items, note: "Manage rituals with `pa rituals` in a terminal.", warning: "", message: "" };
}

const PLUGIN_STATE = { ready: "Ready.", untrusted: "Not trusted yet.", changed: "Changed since you trusted it: it will not run.", disabled: "Switched off.", invalid: "Invalid: it will not run." };

export function pluginsBox(res) {
  if (!good(res) || !Array.isArray(res.data.plugins)) return err(failWords(res, "Plug-ins", "Plug-ins are not running."));
  const d = res.data;
  const warn = typeof d.warning === "string" ? clip(d.warning, 200) : "";
  if (!d.plugins.length) return { state: "empty", rows: [], items: [], note: warn, warning: "", message: "No plug-ins are installed." };
  const items = d.plugins.filter((p) => p && typeof p.id === "string").slice(0, 12).map((p) => ({
    text: clip(p.title || p.id, 80),
    note: `${PLUGIN_STATE[p.status] || clip(p.status, 40) + "."} ${p.trusted === true ? "Trusted." : "Not trusted."}`,
  }));
  const manage = typeof d.manage === "string" && d.manage ? "Manage with `" + clip(d.manage, 80) + "`." : "";
  return { state: "ok", rows: [], items, note: [warn, manage].filter(Boolean).join(" "), warning: "", message: "" };
}

const LAN_WARNING = "This model is reached over plain http on your LAN: prompts, replies and the key cross the network in clear text. That is acceptable on a LAN you control; use https if it is shared or untrusted.";
const HTTPS_WARNING = "This model is a remote host: your prompts and any context you allow leave this computer.";
const REMOTE_WARNING = "This model is on another computer: prompts travel over the network.";

export function modelBox(statusRes, adviceRes) {
  if (!good(statusRes) || !obj(statusRes.data.model)) return err(failWords(statusRes, "The model status", "The model status is not available."));
  const m = statusRes.data.model;
  const cls = good(adviceRes) ? adviceRes.data.host_class : null;
  const reach = m.ok === true ? "Yes" : m.ok === false ? "No: the last check failed" : "Not checked yet";
  const host = typeof m.host === "string" && m.host ? clip(m.host, 80) : "No model is set up";
  const rows = [["Host", host], ["Model", typeof m.model === "string" && m.model ? clip(m.model, 80) : "None"], ["Reachable", reach]];
  let warning = "";
  if (cls === "lan") warning = LAN_WARNING;
  else if (cls === "https") warning = HTTPS_WARNING;
  else if (cls === null && m.remote === true) warning = REMOTE_WARNING;
  return { state: "ok", rows, items: [], note: "", warning, message: "" };
}

export function adviceBox(res) {
  const v = adviceView(good(res) ? res.data : null);
  if (!v.available) return err(failWords(res, "Advice status", "Advice mode is not available here."));
  const d = res.data;
  const cats = Array.isArray(d.categories) && d.categories.length ? d.categories.slice(0, 8).map((c) => clip(c, 30)).join(", ") : "None";
  return { state: "ok", rows: [["Status", v.text], ["Allowed categories", cats], ["Needs setup", v.needsSetup ? "Yes" : "No"]], items: [], note: v.banner, warning: "", message: "" };
}

// ---- plug-in last results (protocol 1.1 owner_text): the user's eyes only, never the model. The text is kept as a plain
// string and reaches the page ONLY as textContent (el's `text`); nothing here parses or builds markup.
const MAX_RESULT_CHARS = 2000;

export function lastResultItems(pid, res) {
  if (!good(res) || !obj(res.data.tools)) return [];
  const rows = Object.entries(res.data.tools).filter(([name, r]) => typeof name === "string" && obj(r)).slice(0, 16);
  rows.sort((a, b) => String(b[1].utc || "").localeCompare(String(a[1].utc || "")));
  return rows.map(([tool, r]) => {
    const body = typeof r.owner_text === "string" && r.owner_text ? r.owner_text : typeof r.error === "string" && r.error ? r.error : "No text.";
    const when = typeof r.utc === "string" ? clip(r.utc, 25) : "time unknown";
    return { pid: clip(pid, 64), tool: clip(tool, 64), text: clip(body, MAX_RESULT_CHARS), note: r.ok === true ? `Last run ${when}.` : `Last run ${when} failed${typeof r.code === "string" ? " (" + clip(r.code, 30) + ")" : ""}.` };
  });
}

/** The nodes for one plug-in's last results, built with the given `el` (common.js); every plug-in string goes in `text`. */
export function lastResultNodes(el, title, items) {
  if (!Array.isArray(items) || !items.length) return null;
  const kids = [el("p", { class: "small", text: "Last results from " + clip(title, 80) + " (only you see these):" })];
  for (const i of items) kids.push(el("p", { class: "set-result", text: i.tool + ": " + i.text }), el("p", { class: "muted small", text: i.note }));
  return el("div", { class: "set-results" }, ...kids);
}
