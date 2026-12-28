// Briefing page on the real endpoints: GET /api/v1/briefing, POST /briefing/generate, GET/PUT /briefing/settings.
// Shape: {exists, date, generated_utc, summary_lines[5], summary_source:"llm"|"template", sections:{due,reminders,deadlines,pace,followups,wins,pipeline:[{text,source}]}, unavailable[], notified_utc}
import { apiX, el, icon, linkEl, ago, errorState, skeleton, toast, emptyState, notAvailable } from "/static/js/common.js";

const box = document.getElementById("brief"), meta = document.getElementById("brief-meta"), gen = document.getElementById("generate");
const TITLES = { due: "Due today", reminders: "Reminders", deadlines: "Deadlines", pace: "Pace", followups: "Follow-ups", wins: "Recent wins", pipeline: "Pipeline" };
const APPS = { momentum: "http://127.0.0.1:8765/", business_hub: "http://127.0.0.1:8767/", focus_shield: "http://127.0.0.1:8768/", settings: "/settings" };
const NAMES = { momentum: "Momentum", business_hub: "Business-hub", focus_shield: "Focus-shield", settings: "Settings", vitalis: "Vitalis" };

function draw(b) {
  box.replaceChildren();
  if (!b || b.exists === false) {
    meta.textContent = "Not generated yet.";
    box.append(emptyState("briefing", "No briefing yet", "Press Generate now to build today's briefing from your apps. It also runs by itself at the time set below."));
    return;
  }
  meta.textContent = `Generated ${ago(b.generated_utc)} for ${b.date}.`;
  const top = el("section", { class: "card", "aria-labelledby": "sum-h" });
  top.append(el("div", { class: "card-head" }, el("h2", { id: "sum-h", text: "In five lines" }), el("span", { class: "badge badge-quiet", text: b.summary_source === "llm" ? "written by the model" : "template summary" })));
  const ol = el("ol", { class: "brief-list numbered" });
  (b.summary_lines || []).forEach((l) => ol.append(el("li", { text: String(l) })));
  top.append(ol);
  if (b.notified_utc) top.append(el("p", { class: "muted small", text: "Notification sent " + ago(b.notified_utc) + "." }));
  box.append(top);
  if (b.unavailable?.length) box.append(el("p", { class: "note", role: "note" }, icon("warn"), "Not included because they did not answer: " + b.unavailable.map((n) => NAMES[n] || n).join(", ") + "."));
  const grid = el("div", { class: "brief-sections" });
  for (const [key, items] of Object.entries(b.sections || {})) {
    if (!Array.isArray(items) || !items.length) continue;
    const card = el("section", { class: "card" });
    card.append(el("h2", { text: TITLES[key] || key }));
    const ul = el("ul", { class: "brief-list" });
    for (const it of items) {
      const li = el("li");
      li.append(icon("chevron-right"), el("span", { text: String(it.text) }));
      if (it.source) li.append(APPS[it.source] ? linkEl(APPS[it.source], NAMES[it.source] || it.source, "src") : el("span", { class: "muted small", text: it.source }));
      ul.append(li);
    }
    card.append(ul);
    grid.append(card);
  }
  box.append(grid);
}

async function load() {
  box.replaceChildren(skeleton(4));
  const res = await apiX("/briefing");
  if (res.status === 404 || res.status === 501) { meta.textContent = ""; gen.disabled = true; box.replaceChildren(notAvailable("The daily briefing")); return; }
  if (!res.ok) { box.replaceChildren(errorState("the briefing", load)); return; }
  gen.disabled = false;
  draw(res.data);
}

gen.addEventListener("click", async () => {
  gen.disabled = true; meta.textContent = "Generating... (the model may take a few seconds)";
  const res = await apiX("/briefing/generate?force=true&notify=false", { method: "POST", timeout: 60000 });
  gen.disabled = false;
  if (res.ok) { toast("Briefing updated.", { kind: "ok" }); draw(res.data); } else { toast("Could not generate the briefing.", { kind: "bad" }); load(); }
});
document.getElementById("print").addEventListener("click", () => window.print());

// ---- schedule settings
const sForm = document.getElementById("brief-settings");
async function loadSettings() {
  const res = await apiX("/briefing/settings");
  if (!res.ok) { sForm.hidden = true; return; }
  sForm.hidden = false;
  document.getElementById("bs-enabled").checked = !!res.data.enabled;
  document.getElementById("bs-time").value = String(res.data.time || "07:30").padStart(5, "0");
  document.getElementById("bs-notify").checked = !!res.data.notify;
}
sForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const body = { enabled: document.getElementById("bs-enabled").checked, time: document.getElementById("bs-time").value, notify: document.getElementById("bs-notify").checked };
  const res = await apiX("/briefing/settings", { method: "PUT", body });
  toast(res.ok ? "Briefing schedule saved." : "Could not save: " + (res.data?.detail || "check the time"), { kind: res.ok ? "ok" : "bad" });
});

if (new URLSearchParams(location.search).get("generate") === "1") gen.click(); else load();
loadSettings();
