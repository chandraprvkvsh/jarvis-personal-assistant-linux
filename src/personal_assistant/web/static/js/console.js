// Jarvis Console page: service tiles, Today, quick actions, the model panel and the page's status. The conversation lives in
// consolechat.js and the read-only settings summary in consolesettings.js. Plain ES module. Every piece of service text goes in
// with textContent (el() below), never as HTML; there are no inline handlers.
import { api, el, icon } from "/static/js/common.js";
import { describe, friendlyName, stateView, actions, loopbackUrl, nextDelay, visibleServices, clock, overviewLines, modelView, QUICK_KINDS, quickBody, quickErrorText, quickResultText, todaySections, adviceView, overviewDue, safeLink, STAY_ANSWERS, stayView } from "/static/js/consolelib.js";
import { initChat } from "/static/js/consolechat.js";
import { initSettings } from "/static/js/consolesettings.js";
import { initVoiceMode } from "/static/js/voicemode.js";
import { initCore, paintGlance } from "/static/js/core.js";
import { mergeVoice, voiceDelay } from "/static/js/corelib.js";

const $ = (id) => document.getElementById(id);
const root = $("console");
const live = $("console-live");
const announce = (text) => { live.textContent = ""; setTimeout(() => { live.textContent = text; }, 50); };

let chat = null, settingsPanel = null;
const S = { kill: root.dataset.kill === "1", tiles: new Map(), failures: 0, timer: null, inflight: false, tick: 0, seen: false, ovFail: 0, todayBusy: false, todayShown: false, quickBusy: false };

// ------------------------------------------------------------------ tiles
function badge(view) {
  const b = el("span", { class: "badge badge-" + view.tone });
  b.append(icon(view.icon), el("span", { text: view.label }));
  return b;
}

function buildTile(svc) {
  const name = friendlyName(svc.title);
  const li = el("li", { class: "tile", "data-id": svc.id });
  const h = el("h3", { text: name });
  const top = el("div", { class: "tile-top" });
  top.append(h, el("span", { class: "tile-id", text: svc.id }));
  const status = el("div", { class: "tile-status" });
  const desc = el("p", { class: "tile-desc", text: describe(svc) });
  const detail = el("p", { class: "tile-detail", hidden: true });
  const kv = el("dl", { class: "kv" });
  const portV = el("dd"), checkedV = el("dd");
  kv.append(el("dt", { text: "Port" }), portV, el("dt", { text: "Last checked" }), checkedV);
  const why = el("p", { class: "muted small", hidden: true });

  const row = el("div", { class: "actions-row" });
  const sr = (t) => el("span", { class: "sr-only", text: " " + t });
  const startB = el("button", { class: "btn btn-primary", type: "button" });
  startB.append(icon("play"), el("span", { text: "Start" }), sr(name));
  const stopB = el("button", { class: "btn btn-danger", type: "button" });
  stopB.append(icon("stop"), el("span", { text: "Stop" }), sr(name));
  const openA = el("a", { class: "btn", target: "_blank", rel: "noopener noreferrer", hidden: true });
  openA.append(icon("external"), el("span", { text: "Open" }), sr(name + " (opens in a new tab)"));
  const openOff = el("button", { class: "btn", type: "button", disabled: true });
  openOff.append(icon("external"), el("span", { text: "Open" }), sr(name + " (not available: it is not running)"));
  row.append(startB, stopB, openA, openOff);

  const confirm = el("div", { class: "confirm", role: "group", "aria-label": "Confirm stop " + name, hidden: true });
  const yes = el("button", { class: "btn btn-danger", type: "button" });
  yes.append(el("span", { text: "Yes, stop it" }), sr(name));
  const no = el("button", { class: "btn", type: "button", text: "Keep it running" });
  const crow = el("div", { class: "actions-row" });
  crow.append(yes, no);
  confirm.append(el("p", { text: `Stop ${name}? Anything you have open in it will close.` }), crow);

  const msg = el("p", { class: "tile-msg small", role: "status" });
  li.append(top, status, desc, detail, why, kv, row, confirm, msg);

  const t = { svc, name, li, status, detail, why, portV, checkedV, startB, stopB, openA, openOff, confirm, msg, row, state: null, busy: false };
  startB.addEventListener("click", () => act(t, "start"));
  stopB.addEventListener("click", () => { confirm.hidden = false; row.hidden = true; yes.focus(); });
  no.addEventListener("click", () => { confirm.hidden = true; row.hidden = false; stopB.focus(); });
  yes.addEventListener("click", () => { confirm.hidden = true; row.hidden = false; act(t, "stop"); });
  return t;
}

function paint(t, svc, when, stale) {
  const prev = t.state;
  t.svc = svc;
  t.state = svc.state;
  const view = stateView(svc.state, svc.detail);
  t.status.replaceChildren(badge(view));
  t.li.dataset.state = svc.state;
  t.li.dataset.stale = stale ? "1" : "0";
  const problem = ["not installed", "refused", "port busy (not ours)", "unhealthy", "unknown", "error", "unreachable"].includes(svc.state);
  t.detail.textContent = (problem || svc.self) && svc.detail ? svc.detail : "";
  t.detail.hidden = !t.detail.textContent;
  t.portV.textContent = svc.port ? String(svc.port) : "none";
  t.checkedV.textContent = when;
  const a = actions(svc, S.kill);
  t.startB.disabled = t.busy || !a.start;
  t.stopB.disabled = t.busy || !a.stop;
  t.startB.hidden = t.stopB.hidden = !svc.startable;
  const url = svc.state === "running" ? loopbackUrl(svc.url) : null;
  t.openA.hidden = !url;
  if (url) t.openA.href = url;
  t.openOff.hidden = !!url;
  t.why.textContent = a.why;
  t.why.hidden = !a.why;
  if (S.seen && prev !== null && prev !== svc.state) announce(`${t.name}: ${view.label}`);
}

function ensureTile(svc) {
  let t = S.tiles.get(svc.id);
  if (t) return t;
  const host = $("tiles-" + svc.kind) || $("tiles-tool");
  t = buildTile(svc);
  S.tiles.set(svc.id, t);
  host.append(t.li);
  return t;
}

function render(rows) {
  const when = clock();
  const ids = new Set();
  for (const svc of visibleServices(rows)) {
    ids.add(svc.id);
    paint(ensureTile(svc), svc, when, false);
  }
  for (const [id, t] of S.tiles) if (!ids.has(id)) { t.li.remove(); S.tiles.delete(id); }
  $("groups").setAttribute("aria-busy", "false");
  S.seen = true;
}

async function act(t, verb) {
  if (t.busy) return;
  t.busy = true;
  t.startB.disabled = t.stopB.disabled = true;
  t.msg.textContent = verb === "start" ? "Starting..." : "Stopping...";
  const res = await api(`/api/v1/console/services/${encodeURIComponent(t.svc.id)}/${verb}`, { method: "POST", timeout: 40000 });
  t.busy = false;
  if (res.ok && res.data && res.data.service) {
    t.msg.textContent = String(res.data.message || "Done.").slice(0, 300);
    paint(t, res.data.service, clock(), false);
  } else {
    const d = res.data && typeof res.data.detail === "string" ? res.data.detail : res.status === 403 ? "This page was open too long. Reload it and try again." : res.status ? "That did not work (" + res.status + ")." : "Console could not be reached.";
    t.msg.textContent = d.slice(0, 300);
    paint(t, t.svc, t.checkedV.textContent, false);
  }
  announce(`${t.name}: ${t.msg.textContent}`);
  schedule(true);
  loadToday();
}

// ------------------------------------------------------------------ polling
function banner(on, why) {
  $("unreachable").hidden = !on;
  if (why) $("unreachable-why").textContent = why;
  for (const t of S.tiles.values()) t.li.dataset.stale = on ? "1" : "0";
}

function killState(on) {
  S.kill = on;
  root.dataset.kill = on ? "1" : "0";
  const node = $("kill-state");
  node.className = "badge " + (on ? "badge-bad" : "badge-ok");
  node.querySelector("span").textContent = "Kill switch is " + (on ? "ON: starting apps is paused" : "off");
}

async function poll() {
  if (S.inflight) return;
  S.inflight = true;
  try {
    const [svc, st] = await Promise.all([api("/api/v1/console/services"), api("/ui/status")]);
    if (st.ok && st.data && typeof st.data.kill_switch === "boolean" && st.data.kill_switch !== S.kill) { killState(st.data.kill_switch); announce("Kill switch is " + (S.kill ? "on" : "off")); }
    if (svc.ok && Array.isArray(svc.data)) {
      if (S.failures) announce("Console is reachable again");
      S.failures = 0;
      banner(false);
      render(svc.data);
    } else {
      S.failures += 1;
      const why = svc.status === 401 ? "Your sign-in has ended: click Jarvis in your app menu again (or run `pa app`) to sign in again." : svc.status ? `It answered with an error (${svc.status}).` : "Nothing answered.";
      if (S.failures === 1) announce("Console cannot reach its own service");
      banner(true, why);
    }
    if (chat && st.ok && st.data && Array.isArray(st.data.pending)) chat.syncPending(st.data.pending);
    S.tick += 1;
    if (S.tick % 12 === 1) { loadOverview(st.ok ? st.data : null); loadAdvice(); }
    if (overviewDue(S.tick, S.ovFail)) loadToday();
  } finally {
    S.inflight = false;
  }
}

function schedule(now = false) {
  clearTimeout(S.timer);
  S.timer = null;
  if (document.hidden) return; // paused while the tab is hidden; resumed by visibilitychange
  S.timer = setTimeout(async () => { await poll(); schedule(); }, now ? 0 : nextDelay(S.failures));
}

document.addEventListener("visibilitychange", () => { if (document.hidden) { clearTimeout(S.timer); S.timer = null; } else schedule(true); });
$("retry-now").addEventListener("click", () => schedule(true));

// ------------------------------------------------------------------ overview (read-only, shown to the user only)
async function loadOverview(status) {
  const list = $("overview");
  const tr = await api("/ui/tracker");
  const lines = overviewLines(tr.ok ? tr.data : null, status);
  list.replaceChildren();
  if (!lines.length) { list.append(el("li", { class: "muted small", text: "The overview is not available right now." })); return; }
  for (const [k, v] of lines) list.append(el("li", {}, el("span", { class: "ov-k", text: k }), el("span", { class: "ov-v", text: v })));
}

// ------------------------------------------------------------------ models panel
async function checkModel() {
  const btn = $("mod-refresh"), body = $("mod-body");
  btn.disabled = true;
  body.setAttribute("aria-busy", "true");
  body.replaceChildren(el("p", { class: "muted small", text: "Checking the other laptop. This can take up to a minute." }));
  const res = await api("/api/v1/console/models", { timeout: 60000 });
  const v = modelView(res.ok ? res.data : null);
  const wrap = el("div");
  const b = el("span", { class: "badge badge-" + v.tone });
  b.append(icon(v.icon), el("span", { text: v.label }));
  wrap.append(b);
  const kv = el("dl", { class: "kv" });
  if (v.model) kv.append(el("dt", { text: "Model" }), el("dd", { text: v.model }));
  if (v.ms !== null) kv.append(el("dt", { text: "Took" }), el("dd", { text: v.ms + " ms" }));
  if (kv.children.length) wrap.append(kv);
  if (v.note) wrap.append(el("p", { class: "muted small", text: v.note }));
  body.replaceChildren(wrap);
  body.setAttribute("aria-busy", "false");
  btn.disabled = false;
}
$("mod-refresh").addEventListener("click", checkModel);

// ------------------------------------------------------------------ Today (GET /api/v1/console/overview; each section degrades alone)
function kvList(rows) {
  const dl = el("dl", { class: "kv" });
  for (const [k, v] of rows) dl.append(el("dt", { text: k }), el("dd", { text: v }));
  return dl;
}

async function startApp(appId) {
  const t = S.tiles.get(appId);
  if (t) { await act(t, "start"); return; }
  await api(`/api/v1/console/services/${encodeURIComponent(appId)}/start`, { method: "POST", timeout: 40000 });
  announce("Start requested");
  schedule(true);
  loadToday();
}

function sectionEl(s) {
  const box = el("section", { class: "today-sec", "data-sec": s.id, "data-status": s.status, "aria-labelledby": "ts-" + s.id });
  box.append(el("h3", { id: "ts-" + s.id, text: s.title }));
  if (s.status === "down") {
    box.append(el("p", { class: "today-down", text: s.message }));
    if (s.app && s.startable) {
      const t = S.tiles.get(s.app);
      const a = t ? actions(t.svc, S.kill) : { start: !S.kill, why: S.kill ? "Kill switch is on, so starting is paused." : "" };
      const b = el("button", { class: "btn btn-sm", type: "button" });
      b.append(icon("play"), el("span", { text: "Start " + s.appName }));
      b.disabled = !a.start;
      b.addEventListener("click", () => { b.disabled = true; startApp(s.app); });
      box.append(b);
      if (a.why) box.append(el("p", { class: "muted small", text: a.why }));
    }
    return box;
  }
  if (s.items) {
    if (!s.items.length) box.append(el("p", { class: "muted", text: s.empty }));
    else {
      const ul = el("ul", { class: "today-list" });
      for (const i of s.items) ul.append(el("li", {}, el("span", { text: i.text }), i.note ? el("span", { class: "today-note", text: " (" + i.note + ")" }) : null));
      box.append(ul);
    }
  }
  if (s.groups) {
    for (const g of s.groups) {
      box.append(el("h4", { text: g.title }));
      box.append(g.rows.length ? kvList(g.rows) : el("p", { class: "muted small", text: "No targets set." }));
    }
    for (const x of s.extra) box.append(el("p", { class: "muted small", text: x }));
  }
  if (s.rows) box.append(kvList(s.rows));
  if (s.apps) {
    const ul = el("ul", { class: "today-apps" });
    for (const a of s.apps) {
      const li = el("li", {}, el("span", { text: a.name }));
      li.append(badge(stateView(a.state)));
      ul.append(li);
    }
    box.append(ul);
  }
  return box;
}

let voiceSeen, voiceLive = null, voiceTimer = null;
function paintVoice() {
  const v = mergeVoice(voiceSeen, voiceLive);
  if (chat) chat.setVoice(v);
  if (settingsPanel) settingsPanel.setVoice(v);
}

async function loadToday() {
  if (S.todayBusy) return;
  S.todayBusy = true;
  const body = $("today-body");
  try {
    const res = await api("/api/v1/console/overview", { timeout: 25000 });
    if (res.ok && res.data && typeof res.data === "object" && !Array.isArray(res.data)) {
      S.ovFail = 0;
      const grid = el("div", { class: "today-grid" });
      for (const s of todaySections(res.data)) grid.append(sectionEl(s));
      body.replaceChildren(grid);
      S.todayShown = true;
      voiceSeen = res.data.voice;
      paintVoice();
      paintGlance(res.data);
    } else {
      S.ovFail += 1;
      paintGlance(null);
      const why = res.status === 401 ? "Your sign-in has ended." : res.status ? `It answered with an error (${res.status}).` : "Nothing answered.";
      const note = el("p", { class: "today-down", role: "status", text: "Today could not be loaded. " + why + " It will try again." });
      if (S.todayShown) body.prepend(...(body.querySelector(".today-down") ? [] : [note]));
      else body.replaceChildren(note);
    }
  } finally {
    body.setAttribute("aria-busy", "false");
    S.todayBusy = false;
  }
}

// The voice state between two overviews: one word from a small read-only route, so the core follows a spoken turn.
async function pollVoice() {
  clearTimeout(voiceTimer);
  if (document.hidden) return; // resumed by visibilitychange
  const res = await api("/api/v1/voice/state", { timeout: 4000 });
  const next = res.ok && res.data ? res.data : null;
  const changed = JSON.stringify(next) !== JSON.stringify(voiceLive);
  voiceLive = next;
  if (changed) paintVoice();
  clearTimeout(voiceTimer);
  voiceTimer = setTimeout(pollVoice, voiceDelay(voiceLive));
}
document.addEventListener("visibilitychange", () => { if (!document.hidden) pollVoice(); });

// ------------------------------------------------------------------ advice state (read-only; consent is changed only on the Advice settings page)
async function loadAdvice() {
  const res = await api("/api/v1/advice/status");
  const v = adviceView(res.ok ? res.data : null);
  const box = $("advice-state");
  box.dataset.state = !v.available ? "unknown" : v.needsSetup ? "warn" : "ok";
  $("advice-text").textContent = v.text;
  box.querySelector(".status-banner")?.remove();
  if (v.banner) $("advice-text").after(el("span", { class: "status-banner muted", text: " " + v.banner }));
}

// ------------------------------------------------------------------ quick actions
function crisisCard(card) {
  const box = el("section", { class: "crisis", role: "alert" });
  box.append(el("strong", { text: card.title }), el("p", { text: card.body }));
  if (card.lines && card.lines.length) { const ul = el("ul"); card.lines.forEach((l) => ul.append(el("li", { text: String(l) }))); box.append(ul); }
  if (card.link && /^https?:\/\//i.test(card.link)) box.append(el("a", { href: card.link, rel: "noopener noreferrer", target: "_blank", text: "More help" }));
  return box;
}

// The card's "Do you want me to keep talking?": two buttons; the server answers with fixed words (no model).
function stayButtons() {
  const box = el("div", { class: "quick-stay", role: "group", "aria-label": "Do you want me to keep talking?" });
  const out = el("p", { class: "quick-stay-reply", role: "status" });
  for (const a of STAY_ANSWERS) {
    const b = el("button", { type: "button", class: "btn btn-sm", text: a.label });
    b.addEventListener("click", async () => {
      box.querySelectorAll("button").forEach((x) => { x.disabled = true; });
      const v = stayView(await api("/api/v1/console/quick/stay", { method: "POST", body: { answer: a.answer }, timeout: 15000 }));
      if (v.kind === "card") out.replaceChildren(crisisCard(v.card));
      else out.textContent = v.text;
      announce(out.textContent);
    });
    box.append(b);
  }
  box.append(out);
  return box;
}

const qKind = $("quick-kind"), qFields = $("quick-fields"), qSend = $("quick-send"), qStatus = $("quick-status"), qExtra = $("quick-extra");

function buildQuick(kind) {
  const k = QUICK_KINDS[kind];
  qFields.replaceChildren();
  for (const f of k.fields) {
    const id = "qf-" + f.name;
    const wrap = el("div", { class: "field" });
    wrap.append(el("label", { for: id, text: f.label }));
    const attrs = { id, name: f.name, autocomplete: "off" };
    if (f.type === "textarea") Object.assign(attrs, { rows: "3", maxlength: String(f.max) });
    else Object.assign(attrs, { type: f.type });
    if (f.type === "text") attrs.maxlength = String(f.max);
    if (f.type === "number") Object.assign(attrs, { min: String(f.min), max: String(f.max), inputmode: "numeric" });
    if (f.value) attrs.value = f.value;
    if (f.sensitive) Object.assign(attrs, { spellcheck: "false", autocapitalize: "off", autocorrect: "off" });
    wrap.append(el(f.type === "textarea" ? "textarea" : "input", attrs));
    qFields.append(wrap);
  }
  $("quick-notice").textContent = k.notice;
  qSend.querySelector("span").textContent = k.button;
  qStatus.textContent = "";
  qStatus.removeAttribute("data-tone");
  qExtra.replaceChildren();
}

function quickSay(text, tone) {
  qStatus.textContent = text;
  qStatus.dataset.tone = tone;
}

qKind.addEventListener("change", () => buildQuick(qKind.value));
$("quick-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (S.quickBusy) return;
  const kind = qKind.value, k = QUICK_KINDS[kind];
  const values = {};
  for (const f of k.fields) values[f.name] = $("qf-" + f.name).value;
  const missing = k.fields.find((f) => f.required && !String(values[f.name]).trim());
  if (missing) { quickSay("Please fill in: " + missing.label + ".", "bad"); $("qf-" + missing.name).focus(); return; }
  S.quickBusy = true;
  qSend.disabled = true;
  qSend.setAttribute("aria-busy", "true");
  qExtra.replaceChildren();
  quickSay("Sending...", "info");
  let body = quickBody(kind, values, crypto.randomUUID());
  const sensitive = k.fields.some((f) => f.sensitive);
  if (sensitive) { for (const f of k.fields) $("qf-" + f.name).value = ""; for (const key of Object.keys(values)) values[key] = ""; } // gone from the page before the request leaves
  const res = await api("/api/v1/console/quick/" + k.endpoint, { method: "POST", body, timeout: 30000 });
  body = null;
  S.quickBusy = false;
  qSend.disabled = false;
  qSend.removeAttribute("aria-busy");
  const d = res.data;
  if (res.ok && d && d.crisis === true && d.card && typeof d.card.title === "string") {
    quickSay("Please read this first. Nothing was sent to your health log.", "warn");
    qExtra.append(crisisCard(d.card), stayButtons());
  } else if (res.ok && d) {
    const link = typeof d.link === "string" ? safeLink(d.link) : null;
    if (link) qExtra.append(el("a", { href: link, class: "btn btn-sm", target: link.startsWith("/") ? null : "_blank", rel: "noopener noreferrer", text: "Open it" }));
    if (!sensitive) buildQuick(kind);
    quickSay(quickResultText(d), d.warning ? "warn" : "ok");
    loadToday();
  } else {
    quickSay(quickErrorText(res.status, d) + (sensitive ? " Your text was cleared from this page: type it again to retry." : ""), "bad");
  }
  announce(qStatus.textContent);
});

// ------------------------------------------------------------------ go
chat = initChat({ announce, onActivity: () => { schedule(true); loadToday(); } });
settingsPanel = initSettings({ announce });
initVoiceMode({ announce }); // header switch: Wake phrase / Push-to-talk / Muted
initCore();
pollVoice();
buildQuick(qKind.value);
loadToday();
loadAdvice();
schedule(true);
checkModel();
