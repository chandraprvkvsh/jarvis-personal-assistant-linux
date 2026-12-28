// Jarvis settings page: services (start/stop), reminders (snooze/done) and the voice sample. Text only: every value from
// the server goes into textContent via el(), never into markup. POSTs carry the X-CSRF-Token header (api()).
import { api, csrfToken, el } from "/static/js/common.js";

const $ = (id) => document.getElementById(id);

function note(list, text) {
  list.replaceChildren(el("li", { class: "muted", text }));
}

async function loadServices() {
  const list = $("svc-list");
  if (!list) return;
  const res = await api(list.dataset.api);
  if (!res.ok || !Array.isArray(res.data)) return note(list, "Could not read the services.");
  const rows = res.data.filter((s) => s && s.startable && !s.self);
  if (!rows.length) return note(list, "No services to start or stop here.");
  list.replaceChildren(...rows.map((s) => {
    const running = s.state === "running";
    const btn = el("button", { class: "btn btn-sm", type: "button", text: running ? "Stop" : "Start" });
    btn.addEventListener("click", async () => {
      btn.disabled = true;
      const verb = running ? "stop" : "start";
      const r = await api(`/api/v1/console/services/${encodeURIComponent(s.id)}/${verb}`, { method: "POST", timeout: 60000 });
      if (!r.ok) btn.textContent = "Not changed";
      await loadServices();
    });
    return el("li", {}, el("span", { text: `${s.title}: ${s.state}` }), " ", btn);
  }));
}

function when(r) {
  if (r.due_local) return String(r.due_local);
  if (typeof r.due_utc === "number") return new Date(r.due_utc * 1000).toLocaleString();
  return "";
}

async function loadReminders() {
  const list = $("rem-list");
  if (!list) return;
  const res = await api(list.dataset.api);
  if (!res.ok || !res.data) return note(list, "Could not read the reminders.");
  if (!res.data.reminders.length) return note(list, res.data.reason || "No reminders today or tomorrow.");
  list.replaceChildren(...res.data.reminders.map((r) => {
    const act = (path, body) => async (ev) => {
      ev.target.disabled = true;
      const out = await api(`/api/v1/console/reminders/${encodeURIComponent(r.id)}/${path}`, { method: "POST", body });
      if (!out.ok) ev.target.textContent = "Not changed";
      await loadReminders();
    };
    const snooze = el("button", { class: "btn btn-sm", type: "button", text: "Snooze 1 hour" });
    snooze.addEventListener("click", act("snooze", { option: "1h" }));
    const done = el("button", { class: "btn btn-sm", type: "button", text: "Done" });
    done.addEventListener("click", act("done", {}));
    return el("li", {}, el("span", { text: `${when(r)} ${r.title || ""}`.trim() }), " ", snooze, " ", done);
  }));
}

let playing = null;
async function sample() {
  const sel = $("v-name");
  const out = $("v-sample-note");
  if (!sel || !out) return;
  out.textContent = "Preparing the sample";
  try {
    const resp = await fetch("/api/v1/console/voice/sample", {
      method: "POST",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json", "X-CSRF-Token": csrfToken() },
      body: JSON.stringify({ voice: sel.value }),
    });
    if (!resp.ok) {
      let msg = "Could not make a sample.";
      try { msg = (await resp.json()).detail || msg; } catch { /* keep the plain message */ }
      out.textContent = String(msg);
      return;
    }
    const url = URL.createObjectURL(await resp.blob());
    if (playing) playing.pause();
    playing = new Audio(url);
    playing.addEventListener("ended", () => URL.revokeObjectURL(url));
    await playing.play();
    out.textContent = "";
  } catch {
    out.textContent = "Could not play the sample.";
  }
}

$("v-sample")?.addEventListener("click", sample);
loadServices();
loadReminders();
