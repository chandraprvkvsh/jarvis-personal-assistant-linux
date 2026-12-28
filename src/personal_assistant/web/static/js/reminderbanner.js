// a toast with Done / Snooze 10 min for every reminder that fires while the console is open.
// Self-contained; included by templates/console.html. Polls the authenticated GET /api/v1/reminders/fired every 20 s; text only, never HTML.
import { api } from "/static/js/common.js";
import { firedKey, newlyFired, toastText, actionCall } from "/static/js/reminderlib.js";

const POLL_MS = 20000;
const shown = new Set();

function host() {
  return document.getElementById("toasts") || document.body;
}

function card(item) {
  const box = document.createElement("div");
  box.className = "toast";
  box.dataset.kind = "info";
  box.setAttribute("role", "status");
  const text = document.createElement("span");
  text.textContent = toastText(item);
  box.append(text);
  const buttons = [];
  const lock = (on) => buttons.forEach((x) => { x.disabled = on; });
  for (const [kind, label] of [["done", "Done"], ["snooze", "Snooze 10 min"]]) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "btn btn-sm";
    b.textContent = label;
    b.addEventListener("click", async () => {
      const call = actionCall(kind, item);
      if (!call) return;
      lock(true); // one answer at a time: a Snooze after Done would bring the reminder back
      const res = await api(call.path, { method: "POST", body: call.body });
      if (res && res.ok) box.remove();
      else { lock(false); text.textContent = toastText(item) + " (could not reach the Planner; try again)"; }
    });
    buttons.push(b);
    box.append(b);
  }
  return box;
}

async function poll() {
  const res = await api("/api/v1/reminders/fired", { timeout: 8000 });
  if (!res || !res.ok || !res.data) return;
  for (const item of newlyFired(res.data.items, shown)) {
    shown.add(firedKey(item));
    host().append(card(item));
  }
}

if (typeof document !== "undefined") {
  poll();
  setInterval(poll, POLL_MS);
}
