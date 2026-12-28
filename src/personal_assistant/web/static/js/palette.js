// Command palette (Ctrl/Cmd+K): jump to pages and run common actions. Pages add commands with registerCommands().
import { el, icon, api, toast } from "/static/js/common.js";

const extra = [];
export function registerCommands(list) { extra.push(...list); }

const dlg = document.getElementById("palette");
const input = document.getElementById("palette-input");
const list = document.getElementById("palette-list");
let shown = [];
let selected = 0;
let returnFocus = null;

const THEMES = [["light", "Light"], ["dark", "Dark"], ["high_contrast", "High contrast"], ["auto", "Follow my system"]];

export async function setAppearance(patch) {
  const cur = await api("/api/v1/settings");
  if (!cur.ok || !cur.data) { toast("Could not read settings.", { kind: "bad" }); return false; }
  const body = { ...cur.data, appearance: { ...cur.data.appearance, ...patch } };
  const res = await api("/api/v1/settings", { method: "PUT", body });
  if (!res.ok) { toast("Could not save the setting.", { kind: "bad" }); return false; }
  const a = res.data?.appearance || body.appearance;
  const root = document.documentElement;
  root.dataset.theme = a.theme; root.dataset.density = a.density; root.dataset.text = a.text_size;
  root.dataset.motion = a.reduced_motion ? "reduced" : "full";
  return true;
}

export async function setKill(on) {
  const res = await api("/api/v1/kill", { method: "POST", body: { on } });
  if (!res.ok) { toast("Could not change the kill switch.", { kind: "bad" }); return; }
  document.body.dataset.kill = on ? "1" : "0";
  document.dispatchEvent(new CustomEvent("pa:status-refresh"));
  toast(on ? "Kill switch ON: the assistant will not act." : "Kill switch off.", { kind: on ? "warn" : "ok" });
}

function go(path) { return () => { location.href = path; }; }

function baseCommands() {
  const cmds = [];
  document.querySelectorAll(".nav a").forEach((a) => {
    const label = a.getAttribute("title") || a.textContent.trim();
    cmds.push({ id: "go-" + a.getAttribute("href"), label: "Go to " + label, icon: a.querySelector("use")?.getAttribute("href")?.split("#i-")[1] || "chevron-right", run: go(a.getAttribute("href")), hint: "page" });
  });
  cmds.push(
    { id: "new-chat", label: "New chat", icon: "plus", run: go("/?new=1"), hint: "chat" },
    { id: "task", label: "Add a task", icon: "check-square", run: go("/?cmd=" + encodeURIComponent("/task ")), hint: "/task" },
    { id: "log", label: "Log minutes (distraction or gym)", icon: "clock", run: go("/?cmd=" + encodeURIComponent("/log ")), hint: "/log" },
    { id: "note", label: "Remember a note", icon: "memory", run: go("/?cmd=" + encodeURIComponent("/note ")), hint: "/note" },
    { id: "ask-notes", label: "Ask my notes", icon: "search", run: go("/search"), hint: "/ask-notes" },
    { id: "briefing", label: "Generate today's briefing", icon: "briefing", run: go("/briefing?generate=1"), hint: "briefing" },
    { id: "kill", label: document.body.dataset.kill === "1" ? "Turn kill switch off" : "Turn kill switch on", icon: "power", run: () => setKill(document.body.dataset.kill !== "1"), hint: "safety" },
    { id: "sidebar", label: "Collapse or expand the sidebar", icon: "sidebar", run: () => document.getElementById("collapse-btn")?.click(), hint: "[" },
    { id: "density", label: "Toggle compact density", icon: "layout", run: async () => { const next = document.documentElement.dataset.density === "compact" ? "comfortable" : "compact"; if (await setAppearance({ density: next })) toast("Density: " + next, { kind: "ok" }); }, hint: "view" },
    { id: "setup", label: "Open the setup wizard", icon: "sparkle", run: go("/onboarding"), hint: "setup" },
    { id: "momentum", label: "Open Momentum (tasks, goals)", icon: "external", run: () => window.open("http://127.0.0.1:8765/", "_blank", "noopener"), hint: "app" },
  );
  for (const [key, label] of THEMES) cmds.push({ id: "theme-" + key, label: "Theme: " + label, icon: key === "dark" ? "moon" : "sun", run: async () => { if (await setAppearance({ theme: key })) toast("Theme: " + label, { kind: "ok" }); }, hint: "theme" });
  return cmds;
}

function score(cmd, q) {
  if (!q) return 1;
  const label = cmd.label.toLowerCase();
  const query = q.toLowerCase();
  if (label.startsWith(query)) return 100;
  if (label.includes(query)) return 50;
  let i = 0;
  for (const ch of label) if (ch === query[i]) i++;
  return i === query.length ? 10 : 0;
}

function draw() {
  const q = input.value.trim();
  const all = [...baseCommands(), ...extra];
  shown = all.map((c) => [score(c, q), c]).filter(([s]) => s > 0).sort((a, b) => b[0] - a[0]).map(([, c]) => c).slice(0, 12);
  if (selected >= shown.length) selected = Math.max(0, shown.length - 1);
  list.replaceChildren();
  if (!shown.length) list.append(el("li", { class: "muted", role: "option", "aria-selected": "false", text: "No matching command" }));
  shown.forEach((c, i) => {
    const li = el("li", { role: "option", id: "pal-" + i, "aria-selected": i === selected ? "true" : "false" });
    li.append(icon(c.icon || "chevron-right"), el("span", { text: c.label }), el("span", { class: "hint", text: c.hint || "" }));
    li.addEventListener("click", () => run(c));
    li.addEventListener("mousemove", () => { selected = i; mark(); });
    list.append(li);
  });
  input.setAttribute("aria-activedescendant", shown.length ? "pal-" + selected : "");
}

function mark() {
  list.querySelectorAll("li").forEach((li, i) => li.setAttribute("aria-selected", i === selected ? "true" : "false"));
  input.setAttribute("aria-activedescendant", "pal-" + selected);
  list.querySelector('[aria-selected="true"]')?.scrollIntoView({ block: "nearest" });
}

function run(cmd) { close(); Promise.resolve(cmd.run()).catch(() => toast("That command failed.", { kind: "bad" })); }

export function open() {
  if (!dlg || dlg.open) return;
  returnFocus = document.activeElement;
  input.value = ""; selected = 0;
  dlg.showModal();
  draw();
  input.focus();
}
export function close() { if (dlg?.open) dlg.close(); }

if (dlg) {
  dlg.addEventListener("close", () => { if (returnFocus && document.contains(returnFocus)) returnFocus.focus(); });
  dlg.addEventListener("click", (e) => { if (e.target === dlg) close(); });
  input.addEventListener("input", () => { selected = 0; draw(); });
  input.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") { e.preventDefault(); selected = Math.min(shown.length - 1, selected + 1); mark(); }
    else if (e.key === "ArrowUp") { e.preventDefault(); selected = Math.max(0, selected - 1); mark(); }
    else if (e.key === "Enter") { e.preventDefault(); if (shown[selected]) run(shown[selected]); }
  });
}
document.getElementById("palette-btn")?.addEventListener("click", open);
document.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") { e.preventDefault(); dlg?.open ? close() : open(); }
});
