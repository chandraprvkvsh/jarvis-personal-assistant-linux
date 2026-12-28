// Tracker dashboard: server-rendered ops cards plus chart widgets built from /ui/tracker. Panels can be reordered,
// hidden and refreshed one by one; quick actions are optimistic and undoable. Layout is kept in this browser.
import { api, debounce, el, icon, iconButton, linkEl, store, toast, errorState, emptyState } from "/static/js/common.js";
import { funnel, paceBars, sparkline, ring, heatStrip, goalBar } from "/static/js/charts.js";
import { setAppearance, registerCommands } from "/static/js/palette.js";
import { runCommand, approve, undoAction } from "/static/js/chatlink.js";
import { translate } from "/static/js/slash.js";

const REFRESH_MS = 60000;
const panelsEl = document.getElementById("panels");
const DEFAULT_ORDER = ["w-today", "w-fellowship", "w-pace", "w-funnel", "w-distraction", "w-goals", "w-habits", "c-assistant", "c-reminders", "c-health", "c-wellbeing", "c-today", "c-goals", "c-pipeline", "c-fellowship", "c-focus"];
const DEFAULT_HIDDEN = ["c-today", "c-goals", "c-pipeline", "c-fellowship", "c-focus"]; // the widgets above already show these
let T = null; // latest tracker data
const optimistic = { tasks: [], distraction: 0 };

// ------------------------------------------------------------------ layout
const panels = () => [...panelsEl.querySelectorAll(".panel")];
const titleOf = (p) => p.querySelector("h2")?.textContent.trim() || p.dataset.panel;

function readLayout() {
  const saved = store("pa.layout") || {};
  const all = panels().map((p) => p.dataset.panel);
  const base = saved.order || DEFAULT_ORDER;
  const order = [...base.filter((id) => all.includes(id)), ...all.filter((id) => !base.includes(id))];
  return { order, hidden: saved.hidden || DEFAULT_HIDDEN };
}

function applyLayout(layout) {
  const byId = new Map(panels().map((p) => [p.dataset.panel, p]));
  for (const id of layout.order) { const p = byId.get(id); if (p) { panelsEl.append(p); p.hidden = layout.hidden.includes(id); } }
  drawHidden(layout);
}

// Layout is kept in this browser. If the backend's settings ever carry an `ui_layout` field ({order, hidden}),
// it is read at start and written on every change, so the layout follows you across browsers.
let serverSettings = null;
const pushLayout = debounce(async (layout) => {
  if (!serverSettings || !("ui_layout" in serverSettings)) return;
  serverSettings = { ...serverSettings, ui_layout: layout };
  await api("/api/v1/settings", { method: "PUT", body: serverSettings });
}, 600);
function saveLayout(layout) { store("pa.layout", layout); pushLayout(layout); }

function drawHidden(layout) {
  const box = document.getElementById("hidden-list");
  box.replaceChildren();
  if (!layout.hidden.length) { box.append(el("span", { class: "muted small", text: "No hidden panels." })); return; }
  for (const id of layout.hidden) {
    const p = panelsEl.querySelector(`[data-panel="${id}"]`);
    if (!p) continue;
    const b = el("button", { class: "chip-btn", type: "button" });
    b.append(icon("eye"), "Show " + titleOf(p));
    b.addEventListener("click", () => { const l = readLayout(); l.hidden = l.hidden.filter((x) => x !== id); saveLayout(l); applyLayout(l); });
    box.append(b);
  }
}

function setCustomize(on) {
  document.getElementById("customize").setAttribute("aria-pressed", on ? "true" : "false");
  document.getElementById("customize-bar").hidden = !on;
  panelsEl.dataset.customize = on ? "1" : "0";
  panels().forEach((p) => {
    p.querySelector(".panel-tools")?.remove();
    if (!on) return;
    const id = p.dataset.panel;
    const tools = el("div", { class: "panel-tools", role: "group", "aria-label": "Arrange " + titleOf(p) });
    const move = (dir) => {
      const l = readLayout();
      const visible = l.order.filter((x) => !l.hidden.includes(x));
      const i = visible.indexOf(id), j = i + dir;
      if (j < 0 || j >= visible.length) return;
      const a = l.order.indexOf(visible[i]), b = l.order.indexOf(visible[j]);
      [l.order[a], l.order[b]] = [l.order[b], l.order[a]];
      saveLayout(l); applyLayout(l);
      panelsEl.querySelector(`[data-panel="${id}"] [data-move="${dir}"]`)?.focus();
    };
    const up = iconButton("arrow-up", "Move " + titleOf(p) + " earlier", () => move(-1)); up.dataset.move = "-1";
    const down = iconButton("arrow-down", "Move " + titleOf(p) + " later", () => move(1)); down.dataset.move = "1";
    const hide = iconButton("eye-off", "Hide " + titleOf(p), () => { const l = readLayout(); if (!l.hidden.includes(id)) l.hidden.push(id); saveLayout(l); applyLayout(l); document.getElementById("customize").focus(); });
    tools.append(up, down, hide);
    p.prepend(tools);
  });
}

document.getElementById("customize").addEventListener("click", (e) => setCustomize(e.currentTarget.getAttribute("aria-pressed") !== "true"));
document.getElementById("layout-reset").addEventListener("click", () => { store("pa.layout", null); applyLayout(readLayout()); setCustomize(true); toast("Layout reset.", { kind: "ok", ms: 2000 }); });

// ------------------------------------------------------------------ density
function drawDensity() {
  const cur = document.documentElement.dataset.density;
  document.getElementById("dens-comfortable").setAttribute("aria-pressed", String(cur !== "compact"));
  document.getElementById("dens-compact").setAttribute("aria-pressed", String(cur === "compact"));
}
for (const d of ["comfortable", "compact"]) document.getElementById("dens-" + d).addEventListener("click", async () => { if (await setAppearance({ density: d })) drawDensity(); });

// ------------------------------------------------------------------ cards (server rendered)
async function refreshCard(card, force) {
  const inner = card.querySelector(".panel-inner");
  const url = card.dataset.cardUrl + (force ? "?refresh=1" : "");
  card.setAttribute("aria-busy", "true");
  try {
    const resp = await fetch(url, { headers: { Accept: "text/html" }, credentials: "same-origin" });
    if (!resp.ok) throw new Error(String(resp.status));
    const doc = new DOMParser().parseFromString(await resp.text(), "text/html");
    inner.replaceChildren(...doc.body.childNodes);
    card.dataset.state = inner.querySelector(".badge-ok") ? "ok" : "problem";
  } catch {
    if (!inner.querySelector(".fetch-error")) inner.append(el("p", { class: "muted small fetch-error", text: "Could not refresh this card. Showing the last data." }));
  } finally { card.removeAttribute("aria-busy"); }
}

panelsEl.addEventListener("click", (e) => {
  const card = e.target.closest("[data-card-url]");
  if (card && e.target.closest("[data-refresh]")) refreshCard(card, true);
  if (e.target.closest("[data-refresh-widgets]")) loadTracker(true);
});

// ------------------------------------------------------------------ widgets
const body = (name) => panelsEl.querySelector(`[data-widget="${name}"]`);
const FRIENDLY = { today: "Today's tasks", reminders: "Reminders", goals: "Goals", pipeline: "Pipeline", focus: "Focus pace", fellowship: "Countdown" };
const problem = (...ids) => { for (const id of ids) { const s = T?.states?.[id]; if (s && s.state !== "ok") return { id, ...s }; } return null; };
const cardNote = (...ids) => {
  const s = problem(...ids);
  return s ? el("p", { class: "note", role: "note" }, icon("warn"), `${FRIENDLY[s.id] || s.id} is ${s.state}${s.reason ? ": " + s.reason : ""}. Showing what is available.`) : null;
};
// An empty panel is "nothing here" only when the source answered; otherwise say the source did not answer.
const emptyOr = (ids, icn, title, text) => { const s = problem(...ids); return s ? emptyState("warn", (FRIENDLY[s.id] || s.id) + " did not answer", s.reason || "The app is not reachable right now.") : emptyState(icn, title, text); };
const fill = (name, ...nodes) => { const b = body(name); b.replaceChildren(...nodes.filter(Boolean)); b.removeAttribute("aria-busy"); };

function nowHHMM() { const d = new Date(); return String(d.getHours()).padStart(2, "0") + ":" + String(d.getMinutes()).padStart(2, "0"); }

function timelineRow(r, pending) {
  const kinds = { block: ["clock", "Time block"], reminder: ["bell", "Reminder"], task: ["check-square", "Task"], proposal: ["warn", "Proposal"] };
  const [ic, label] = kinds[r.kind] || ["chevron-right", "Item"];
  const li = el("li", { class: "tl-row", "data-kind": r.kind, "data-pending": pending ? "1" : null });
  li.append(el("span", { class: "tl-time", text: r.start ? (r.end ? `${r.start}-${r.end}` : r.start) : "anytime" }));
  const main = el("span", { class: "tl-main" });
  main.append(icon(ic), el("span", { class: "sr-only", text: label + ": " }));
  main.append(r.link ? linkEl(r.link, r.title) : el("span", { text: r.title }));
  const sub = [r.detail && r.kind !== "proposal" ? r.detail : null, r.due && r.due !== "today" ? "due " + r.due : r.due ? "due today" : null, r.kind === "proposal" && r.detail ? r.detail + " waiting" : null].filter(Boolean).join(" / ");
  if (sub) main.append(el("span", { class: "muted small", text: sub }));
  if (pending) main.append(el("span", { class: "badge badge-quiet", text: pending }));
  li.append(main);
  return li;
}

function drawToday() {
  const rows = [...(T.timeline || []), ...optimistic.tasks.map((t) => ({ kind: "task", title: t.title, start: null, due: null, _pending: t.state }))];
  if (!rows.length) { fill("today", emptyOr(["today", "reminders"], "calendar", "A clear day", "No tasks, time blocks or reminders. Add a task above, or enjoy it.")); return; }
  const list = el("ol", { class: "timeline", "aria-label": "Today, in time order" });
  const now = nowHHMM();
  let placed = false;
  for (const r of rows) {
    if (!placed && r.start && r.start > now) { list.append(el("li", { class: "tl-now", "aria-label": "Now " + now }, el("span", { text: "now " + now }))); placed = true; }
    list.append(timelineRow(r, r._pending));
  }
  const counts = { task: 0, block: 0, reminder: 0 };
  rows.forEach((r) => { if (r.kind in counts) counts[r.kind]++; });
  fill("today", cardNote("today", "reminders"), list, el("p", { class: "muted small", text: `${counts.task} tasks, ${counts.block} time blocks, ${counts.reminder} reminders.` }));
}

function drawYc() {
  const fellowship = T.fellowship;
  if (!fellowship) { fill("fellowship", emptyOr(["fellowship"], "calendar", "No countdown set", "Set a date in Settings to see it here.")); return; }
  const wrap = el("div", { class: "fellowship" });
  wrap.append(ring(fellowship.days, 120));
  const txt = el("div", {});
  txt.append(el("p", { class: "fellowship-label", text: fellowship.label }), el("p", { class: "muted small", text: fellowship.date ? fellowship.date + " (" + Intl.DateTimeFormat().resolvedOptions().timeZone + ")" : "" }));
  wrap.append(txt);
  fill("fellowship", wrap);
}

function drawPace() {
  if (!T.pace?.length) { fill("pace", emptyOr(["focus"], "target", "No pace data", "Focus-shield has no targets to report this week.")); return; }
  fill("pace", cardNote("focus"), paceBars(T.pace));
}

function drawFunnel() {
  const st = T.pipeline?.stages || [];
  if (!st.length) { fill("funnel", emptyOr(["pipeline"], "data", "No pipeline yet", "Business-hub has no stages to report.")); return; }
  const facts = (T.pipeline.facts || []).map((f) => el("span", { class: "badge badge-quiet", text: `${f.label}: ${f.value}` }));
  fill("funnel", cardNote("pipeline"), funnel(st), facts.length ? el("div", { class: "actions-row" }, ...facts) : null);
}

function drawDistraction() {
  if (!T.distraction) { fill("distraction", emptyState("clock", "No history yet", "The assistant does not receive daily distraction history from Focus-shield yet. Log minutes above and they will show in Focus-shield.")); return; }
  const vals = [...T.distraction];
  vals[vals.length - 1] += optimistic.distraction;
  fill("distraction", sparkline(vals, "min"));
}

function drawGoals() {
  const g = T.goals || [];
  if (!g.length) { fill("goals", emptyOr(["goals"], "target", "No goals", "Add a goal in Momentum and it appears here with its target date.")); return; }
  const wrap = el("div", { class: "goals" });
  g.forEach((x) => wrap.append(goalBar(x)));
  fill("goals", cardNote("goals"), wrap);
}

function drawHabits() {
  if (!T.habits?.length) { fill("habits", emptyState("flame", "No streak data yet", "Habit history is not available from your apps yet.")); return; }
  const wrap = el("div", { class: "habits" });
  for (const h of T.habits) {
    const s = heatStrip(h.name, h.days);
    const row = el("div", { class: "habit" });
    row.append(el("span", { class: "habit-name", text: h.name }), s.svg, el("span", { class: "habit-meta" }, icon("flame"), `${s.streak} day streak`, el("span", { class: "muted small", text: ` ${s.done}/${s.total}` })));
    wrap.append(row);
  }
  fill("habits", wrap);
}

function drawAll() { drawToday(); drawYc(); drawPace(); drawFunnel(); drawDistraction(); drawGoals(); drawHabits(); }

let loading = false;
async function loadTracker(force) {
  if (loading) return;
  loading = true;
  const res = await api("/ui/tracker" + (force ? "?refresh=1" : ""));
  loading = false;
  if (!res.ok || !res.data) {
    if (!T) for (const w of ["today", "fellowship", "pace", "funnel", "distraction", "goals", "habits"]) fill(w, errorState("this panel", () => loadTracker(true)));
    return;
  }
  T = res.data;
  drawAll();
}

document.getElementById("refresh-all").addEventListener("click", async () => {
  panels().filter((p) => p.dataset.cardUrl && !p.hidden).forEach((c) => refreshCard(c, true));
  await loadTracker(true);
  toast("Refreshed.", { kind: "ok", ms: 1500 });
});
setInterval(() => { if (!document.hidden) { panels().filter((p) => p.dataset.cardUrl && !p.hidden).forEach((c) => refreshCard(c, false)); loadTracker(false); } }, REFRESH_MS);

// ------------------------------------------------------------------ quick actions (optimistic, undoable)
function busy(form, on) { form.querySelectorAll("button, input").forEach((n) => { n.disabled = on; }); }

function undoer(id, rollback) {
  return { label: "Undo", run: async () => { const u = await undoAction(id); rollback(); toast(u.ok ? "Undone." : "Could not undo that one: use the Actions page.", { kind: u.ok ? "ok" : "warn" }); } };
}

async function viaAssistant(sentence, { optimisticDraw, rollback, okMessage }) {
  optimisticDraw();
  const out = await runCommand(sentence);
  if (out.status === "done") {
    toast(okMessage || out.summary, { kind: "ok", action: out.actionId ? undoer(out.actionId, rollback) : null });
    document.dispatchEvent(new CustomEvent("pa:status-refresh"));
    return true;
  }
  if (out.status === "approval") {
    toast("Waiting for your approval: " + out.summary, {
      kind: "warn", ms: 20000,
      action: {
        label: "Approve",
        run: async () => {
          const r = await approve(out.actionId);
          if (r.ok) toast("Approved. " + (r.data?.result?.summary || ""), { kind: "ok", action: undoer(out.actionId, rollback) });
          else { rollback(); toast("Could not approve it. Try the Approvals page.", { kind: "bad" }); }
          document.dispatchEvent(new CustomEvent("pa:status-refresh"));
        },
      },
    });
    return true;
  }
  rollback();
  toast((out.status === "failed" ? "That did not work: " : "Could not do that: ") + out.summary, { kind: "bad" });
  return false;
}

document.getElementById("qa-task").addEventListener("submit", async (e) => {
  e.preventDefault();
  const form = e.currentTarget, input = document.getElementById("qa-task-in");
  const t = translate("/task " + input.value);
  if (!t.ok) { toast(t.error, { kind: "warn" }); return; }
  const title = input.value.trim();
  const item = { title, state: "adding..." };
  busy(form, true);
  const ok = await viaAssistant(t.send, {
    optimisticDraw: () => { optimistic.tasks.push(item); if (T) drawToday(); },
    rollback: () => { optimistic.tasks = optimistic.tasks.filter((x) => x !== item); if (T) drawToday(); },
    okMessage: `Task added: ${title}`,
  });
  if (ok) { item.state = "added"; input.value = ""; setTimeout(() => loadTracker(true), 600); }
  busy(form, false);
  input.focus();
});

document.getElementById("qa-log").addEventListener("submit", async (e) => {
  e.preventDefault();
  const form = e.currentTarget;
  const min = document.getElementById("qa-log-min"), what = document.getElementById("qa-log-what");
  const gym = /^(gym|girlfriend)\b/i.test(what.value.trim());
  const t = translate(gym ? `/log ${what.value.trim().split(/\s+/)[0]} ${min.value}` : `/log ${min.value} ${what.value}`);
  if (!t.ok) { toast(t.error, { kind: "warn" }); return; }
  const n = Number(min.value);
  busy(form, true);
  const ok = await viaAssistant(t.send, {
    optimisticDraw: () => { if (!gym) { optimistic.distraction += n; if (T) drawDistraction(); } },
    rollback: () => { if (!gym) { optimistic.distraction = Math.max(0, optimistic.distraction - n); if (T) drawDistraction(); } },
    okMessage: `Logged ${n} min of ${what.value.trim()}.`,
  });
  if (ok) { min.value = ""; what.value = ""; optimistic.distraction = 0; setTimeout(() => loadTracker(true), 600); }
  busy(form, false);
  min.focus();
});

document.getElementById("qa-note").addEventListener("submit", async (e) => {
  e.preventDefault();
  const form = e.currentTarget, input = document.getElementById("qa-note-in");
  const text = input.value.trim();
  if (!text) return;
  busy(form, true);
  const res = await api("/api/v1/memories", { method: "POST", body: { text, kind: "fact" } });
  if (res.ok && res.data?.id !== undefined) {
    toast("Saved to memory.", { kind: "ok", action: { label: "Undo", run: async () => { const d = await api("/api/v1/memories/" + res.data.id, { method: "DELETE" }); toast(d.ok ? "Removed." : "Could not remove it. Use the Memory page.", { kind: d.ok ? "ok" : "bad" }); } } });
    input.value = "";
  } else if (res.ok && res.data?.crisis && res.data.card) { // crisis wording is not stored; the fixed card's words stay up
    const c = res.data.card;
    toast([c.title, c.body, ...(Array.isArray(c.lines) ? c.lines : [])].filter((x) => typeof x === "string").join(" "), { kind: "bad", ms: 0 });
    input.value = "";
  } else toast("Could not save the note" + (res.status === 0 ? " (offline)." : "."), { kind: "bad" });
  busy(form, false);
  input.focus();
});

registerCommands([
  { id: "tracker-refresh", label: "Tracker: refresh everything", icon: "refresh", run: () => document.getElementById("refresh-all").click(), hint: "tracker" },
  { id: "tracker-customize", label: "Tracker: customize layout", icon: "layout", run: () => document.getElementById("customize").click(), hint: "tracker" },
  { id: "tracker-task", label: "Tracker: add a task", icon: "check-square", run: () => document.getElementById("qa-task-in").focus(), hint: "tracker" },
]);

// ------------------------------------------------------------------ start
applyLayout(readLayout());
drawDensity();
loadTracker(false);
api("/api/v1/settings").then((res) => {
  if (!res.ok || !res.data) return;
  serverSettings = res.data;
  const remote = res.data.ui_layout;
  if (remote && Array.isArray(remote.order)) { store("pa.layout", remote); applyLayout(readLayout()); }
});
