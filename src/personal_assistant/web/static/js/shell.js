// App shell: collapsible sidebar, mobile drawer, top-bar status (model, kill switch, voice, bell), theme button,
// offline bar, g-then-letter shortcuts, first-run banner. Loaded on every page.
import { api, apiX, el, icon, store, toast } from "/static/js/common.js";
import { open as openPalette, setAppearance } from "/static/js/palette.js";
import "/static/js/approvalbanner.js";

const shell = document.getElementById("shell");
const collapseBtn = document.getElementById("collapse-btn");
const navOpen = document.getElementById("nav-open");
const scrim = document.getElementById("scrim");

// ---- sidebar
function setCollapsed(on) {
  shell.dataset.sidebar = on ? "collapsed" : "expanded";
  collapseBtn?.setAttribute("aria-expanded", on ? "false" : "true");
  collapseBtn?.setAttribute("aria-label", on ? "Expand sidebar" : "Collapse sidebar");
  store("pa.sidebar", on ? "collapsed" : "expanded");
}
setCollapsed(store("pa.sidebar") === "collapsed");
collapseBtn?.addEventListener("click", () => setCollapsed(shell.dataset.sidebar !== "collapsed"));

function setDrawer(open) {
  shell.dataset.mobileNav = open ? "open" : "closed";
  scrim.hidden = !open;
  navOpen?.setAttribute("aria-expanded", open ? "true" : "false");
  if (open) document.querySelector(".nav a")?.focus(); else if (document.activeElement?.closest("#sidebar")) navOpen?.focus();
}
navOpen?.addEventListener("click", () => setDrawer(shell.dataset.mobileNav !== "open"));
scrim?.addEventListener("click", () => setDrawer(false));

// ---- pop-over (notification bell)
const bellBtn = document.getElementById("bell-btn");
const bellPop = document.getElementById("bell-pop");
function setBell(open) {
  bellPop.hidden = !open;
  bellBtn.setAttribute("aria-expanded", open ? "true" : "false");
  if (open) bellPop.querySelector("a, button")?.focus();
}
bellBtn?.addEventListener("click", () => setBell(bellPop.hidden));
document.addEventListener("click", (e) => { if (!bellPop.hidden && !e.target.closest(".pop-wrap")) setBell(false); });
document.addEventListener("keydown", (e) => {
  if (e.key !== "Escape") return;
  if (!bellPop.hidden) { setBell(false); bellBtn.focus(); }
  if (shell.dataset.mobileNav === "open") setDrawer(false);
});

// ---- status chips
const modelChip = document.getElementById("model-chip");
const killChip = document.getElementById("kill-chip");
const voiceChip = document.getElementById("voice-chip");
const bellCount = document.getElementById("bell-count");
const bellList = document.getElementById("bell-list");

function chip(node, state, text, sr) {
  node.dataset.state = state;
  const dot = node.querySelector(".dot-s");
  if (dot) dot.dataset.state = state;
  const t = node.querySelector(".chip-text");
  if (t) t.textContent = text;
  if (sr) { const s = node.querySelector(".sr-only"); if (s) s.textContent = sr; }
}

export function applyStatus(s) {
  if (!s) return;
  const m = s.model || {};
  if (m.reported === false) chip(modelChip, "", "Model ?", "model status not reported");
  else if (m.ok === false) chip(modelChip, "bad", "Model down", "model not reachable");
  else chip(modelChip, m.remote ? "warn" : "ok", m.remote ? "Model remote" : "Model ready", m.remote ? "model is on a remote host" : "model reachable, on this computer");
  const on = !!s.kill_switch;
  document.body.dataset.kill = on ? "1" : "0";
  killChip.dataset.state = on ? "bad" : "ok";
  killChip.querySelector(".chip-text").textContent = "Kill switch " + (on ? "ON" : "off");
  const pending = s.pending || [];
  bellCount.textContent = String(pending.length);
  bellCount.hidden = pending.length === 0;
  document.querySelectorAll("[data-pending-count]").forEach((n) => { n.textContent = String(pending.length); });
  bellList.replaceChildren();
  if (!pending.length) bellList.append(el("li", { class: "muted small", text: "Nothing is waiting for you." }));
  pending.slice(0, 6).forEach((p) => {
    const a = el("a", { href: "/approvals" });
    a.append(icon("warn"), el("span", { text: p.tool + ": " + p.preview }));
    bellList.append(el("li", {}, a));
  });
  if (pending.length > 6) bellList.append(el("li", { class: "muted small", text: "and " + (pending.length - 6) + " more" }));
  document.getElementById("offline-bar").hidden = true;
}

let failures = 0;
async function pollStatus() {
  const res = await api("/ui/status", { timeout: 6000 });
  if (res.ok) { failures = 0; applyStatus(res.data); document.dispatchEvent(new CustomEvent("pa:pending", { detail: res.data })); }
  else if (++failures >= 2) document.getElementById("offline-bar").hidden = false;
}
// ---- model queue (/api/v1/queue) and memory suggestions (/api/v1/memory/suggestions)
const queueChip = document.getElementById("queue-chip");
async function pollQueue() {
  const res = await api("/api/v1/queue", { timeout: 5000 });
  if (!res.ok || !res.data) return;
  const waiting = res.data.waiting || 0;
  queueChip.hidden = !(res.data.busy || waiting);
  document.getElementById("queue-text").textContent = waiting ? `Model busy: ${waiting} waiting` : "Model busy";
  document.dispatchEvent(new CustomEvent("pa:queue", { detail: res.data }));
}
async function pollSuggestions() {
  const res = await apiX("/memory/suggestions", { fixture: true });
  const n = res.ok && Array.isArray(res.data) ? res.data.length : 0;
  document.querySelectorAll("[data-suggest-count]").forEach((b) => { b.textContent = String(n); b.hidden = n === 0; });
}
document.addEventListener("pa:suggestions-refresh", pollSuggestions);
document.addEventListener("pa:status-refresh", pollQueue);
pollQueue(); pollSuggestions();
setInterval(() => { if (!document.hidden) pollQueue(); }, 5000);
setInterval(() => { if (!document.hidden) pollSuggestions(); }, 60000);

document.addEventListener("pa:status-refresh", pollStatus);
document.addEventListener("pa:status", (e) => applyStatus({ ...(e.detail || {}) }));
pollStatus();
setInterval(() => { if (!document.hidden) pollStatus(); }, 20000);
window.addEventListener("online", pollStatus);
window.addEventListener("offline", () => { document.getElementById("offline-bar").hidden = false; });

// Voice chip: the chat page tells us what the voice client is doing.
document.addEventListener("pa:voice", (e) => {
  const st = e.detail?.state || "idle";
  const map = { idle: ["", "Voice idle"], listening: ["busy", "Listening"], speaking: ["busy", "Speaking"], unavailable: ["", "Voice off"], error: ["bad", "Voice error"] };
  const [state, text] = map[st] || map.idle;
  chip(voiceChip, state, text);
});

// ---- theme button cycles light, dark, high contrast
const ORDER = ["light", "dark", "high_contrast", "auto"];
const themeBtn = document.getElementById("theme-btn");
themeBtn?.addEventListener("click", async () => {
  const now = document.documentElement.dataset.theme;
  const next = ORDER[(ORDER.indexOf(now) + 1) % ORDER.length];
  if (await setAppearance({ theme: next })) toast("Theme: " + next.replace("_", " "), { kind: "ok", ms: 2500 });
});

// ---- g then a letter jumps to a page; [ toggles the sidebar; ? opens the palette
let chord = 0;
const GO = { c: "/", t: "/ops", b: "/briefing", s: "/search", a: "/approvals", l: "/actions", r: "/routines", m: "/memory", d: "/data", e: "/settings" };
document.addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const t = e.target;
  if (t instanceof HTMLElement && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName))) return;
  if (document.getElementById("palette")?.open) return;
  const k = e.key;
  if (chord && Date.now() - chord < 1200 && GO[k]) { chord = 0; location.href = GO[k]; return; }
  chord = k === "g" ? Date.now() : 0;
  if (k === "[") collapseBtn?.click();
  if (k === "?") { e.preventDefault(); openPalette(); }
});

// ---- first-run banner (the wizard is optional)
const banner = document.getElementById("setup-banner");
if (banner && !store("pa.onboarded") && location.pathname !== "/onboarding") {
  banner.hidden = false;
  document.getElementById("setup-dismiss")?.addEventListener("click", () => { store("pa.onboarded", true); banner.hidden = true; });
}
