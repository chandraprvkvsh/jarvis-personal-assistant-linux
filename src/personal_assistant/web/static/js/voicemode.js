// The header's voice switch. Reads GET /api/v1/voice/mode every 10 s (and after each click); a click POSTs the new
// mode through api() (session cookie + CSRF header). The page never starts the voice service: when it is not running
// it shows the command for the user to run. All text is set with textContent.
import { api, el } from "/static/js/common.js";
import { viewModel, changeMessage, moveFocus, pauseView } from "/static/js/voicemodelib.js";

const POLL_MS = 10000;

export function initVoiceMode({ announce } = {}) {
  const box = document.getElementById("voice-mode");
  if (!box) return null;
  const note = document.getElementById("voice-mode-note");
  const buttons = Array.from(box.querySelectorAll("button[data-mode]"));
  const pauseBtn = document.getElementById("pause-jarvis");
  let last = null;
  let busy = false;
  let timer = null;

  function paintPause() {
    if (!pauseBtn) return;
    const p = pauseView(last, busy);
    pauseBtn.textContent = p.label;
    pauseBtn.disabled = p.disabled;
    document.getElementById("pause-row").dataset.paused = p.paused ? "1" : "0";
    const n = document.getElementById("pause-note");
    if (n.textContent !== p.note) n.textContent = p.note;
  }

  function paint() {
    paintPause();
    const v = viewModel(last, busy);
    box.dataset.state = !v.available ? "unknown" : v.running ? v.current || "unknown" : "off";
    v.buttons.forEach((b, i) => {
      const btn = buttons[i];
      if (!btn) return;
      btn.setAttribute("aria-pressed", b.pressed ? "true" : "false");
      btn.disabled = b.disabled;
      btn.title = b.title;
    });
    const parts = [];
    for (const n of v.notes) parts.push(el("span", { class: "vm-line", text: n }));
    if (v.command) {
      const code = el("code", { class: "vm-cmd", text: v.command });
      const copy = el("button", { class: "btn btn-sm btn-quiet", type: "button", text: "Copy" });
      copy.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(v.command);
          copy.textContent = "Copied";
        } catch {
          copy.textContent = "Select and copy";
        }
      });
      parts.push(el("span", { class: "vm-line", text: v.commandLabel + " " }, code, " ", copy));
    }
    if (!v.available) parts.push(el("span", { class: "vm-line", text: "Voice status unavailable." }));
    note.replaceChildren(...parts);
  }

  async function load() {
    const res = await api("/api/v1/voice/mode", { timeout: 8000 });
    last = res.ok ? res.data : null;
    paint();
  }

  async function choose(mode) {
    if (busy) return;
    busy = true;
    paint();
    const res = await api("/api/v1/voice/mode", { method: "POST", body: { mode }, timeout: 10000 });
    busy = false;
    if (res.ok && res.data) last = res.data;
    paint();
    const msg = changeMessage(res, mode);
    if (announce) announce(msg);
    if (!res.ok) await load();
  }

  async function togglePause() {
    if (busy) return;
    busy = true;
    const paused = !pauseView(last).paused;
    paint();
    const res = await api("/api/v1/voice/pause", { method: "POST", body: { paused }, timeout: 20000 });
    busy = false;
    if (res.ok && res.data) last = res.data;
    paint();
    if (announce) announce(res.ok && res.data ? String(res.data.message || "").slice(0, 200) : res.status === 409 && res.data ? String(res.data.detail || "").slice(0, 200) : "Could not change that. Nothing changed.");
    if (!res.ok) await load();
  }
  if (pauseBtn) pauseBtn.addEventListener("click", togglePause);
  document.addEventListener("pa:voice-changed", () => load());

  // Silence now; the microphone, the mode and everything already done stay as they are.
  async function stopTalking() {
    const res = await api("/api/v1/voice/stop", { method: "POST", body: {}, timeout: 5000 });
    if (announce) announce(res.ok && res.data && res.data.stopped ? "Stopped talking." : "The voice service is not running.");
  }
  const stopBtn = document.getElementById("stop-talking");
  if (stopBtn) stopBtn.addEventListener("click", stopTalking);
  document.addEventListener("pa:stop-talking", stopTalking);

  buttons.forEach((btn, i) => {
    btn.addEventListener("click", () => choose(btn.dataset.mode));
    btn.addEventListener("keydown", (e) => {
      const j = moveFocus(e.key, i, buttons.length);
      if (j === null) return;
      e.preventDefault();
      buttons[j].focus();
    });
  });

  function schedule() {
    clearTimeout(timer);
    timer = setTimeout(async () => {
      if (!document.hidden) await load();
      schedule();
    }, POLL_MS);
  }

  paint();
  load();
  schedule();
  return { reload: load };
}
