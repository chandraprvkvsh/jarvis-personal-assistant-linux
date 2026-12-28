// Pure view model for the header's voice switch (Wake phrase / Push-to-talk / Muted). No DOM here: tested with node.
// Input: GET|POST /api/v1/voice/mode. Every string shown goes through textContent in voicemode.js, never innerHTML.

export const MODES = ["wake", "ptt", "muted"];
export const LABELS = { wake: "Wake phrase", ptt: "Push-to-talk", muted: "Muted" };
const HINTS = {
  wake: "Listens for your wake phrase, hands-free",
  ptt: "Listens only while you hold the talk key or button",
  muted: "The microphone is off for Jarvis",
};
const COMMAND = /^(systemctl --user (start|restart) [a-z0-9.-]+\.service|pa voice)$/;

function str(v, max = 200) {
  return typeof v === "string" ? v.slice(0, max) : "";
}

/** What the switch shows. `busy` disables it while a change is on its way. */
export function viewModel(data, busy = false) {
  const off = { available: false, running: false, current: null, saved: null, notes: [], command: "", commandLabel: "",
    status: "Voice: status unavailable", buttons: MODES.map((m) => ({ mode: m, label: LABELS[m], title: HINTS[m], pressed: false, disabled: true })) };
  if (!data || typeof data !== "object" || Array.isArray(data) || typeof data.running !== "boolean") return off;
  const running = data.running;
  const current = running && MODES.includes(data.mode) ? data.mode : null;
  const saved = data.saved_mode === "wake" || data.saved_mode === "ptt" ? data.saved_mode : null;
  const notes = Array.isArray(data.notes) ? data.notes.map((n) => str(n && n.text)).filter(Boolean).slice(0, 4) : [];
  // running but slow to answer: a mute is still sent, so its button stays usable
  const slow = !running && Array.isArray(data.notes) && data.notes.some((n) => n && n.code === "busy");
  const cmd = slow ? "" : str(data.start_command, 80);
  const command = COMMAND.test(cmd) ? cmd : "";
  const buttons = MODES.map((m) => ({
    mode: m,
    label: LABELS[m],
    title: m === "muted" && !running && !slow ? "Start the voice service first" : HINTS[m],
    pressed: current === m,
    // not running: wake/ptt can still be saved for the next start; there is no microphone to mute
    disabled: busy || (m === "muted" && !running && !slow),
  }));
  let status;
  if (slow) status = "Voice: busy" + (saved ? ` (saved: ${LABELS[saved]})` : "");
  else if (!running) status = "Voice: not running" + (saved ? ` (saved: ${LABELS[saved]})` : "");
  else status = "Voice: " + (current ? LABELS[current] : "unknown");
  return {
    available: true,
    running,
    current,
    saved,
    notes,
    command,
    commandLabel: command ? (running ? "To switch now, run:" : "Start it yourself with:") : "",
    status,
    buttons,
  };
}

/** The Pause / Resume button. It works whether or not the voice service runs.*/
export function pauseView(data, busy = false) {
  const known = !!data && typeof data === "object" && typeof data.paused === "boolean";
  const paused = known && data.paused;
  if (paused && data.freefall_on === true) {
    return {
      paused,
      label: "Turn Jarvis on (stops Freefall)",
      disabled: busy,
      note: "Freefall is on, so Jarvis is off: its microphone is closed and it stays silent. Reminders still appear as notifications.",
    };
  }
  return {
    paused,
    label: paused ? "Resume Jarvis" : "Pause Jarvis",
    disabled: busy || !known,
    note: !known ? "" : paused
      ? "Jarvis is paused: the microphone is off and Jarvis stays silent. Reminders still appear as notifications."
      : "Turns the microphone off and keeps Jarvis silent.",
  };
}

/** The sentence for screen readers after a click. */
export function changeMessage(res, mode) {
  if (res && res.ok && res.data && typeof res.data.message === "string") return str(res.data.message);
  if (res && res.status === 429) return "Too many changes; wait a minute and try again.";
  if (res && res.status === 409 && res.data && typeof res.data.detail === "string") return str(res.data.detail);
  if (res && res.status === 401) return "Your sign-in has ended. Sign in again to change the voice mode.";
  return `Could not switch to ${LABELS[mode] || "that mode"}. Nothing changed.`;
}

/** Arrow keys move between the three buttons (wraps); returns the index to focus, or null. */
export function moveFocus(key, index, count = MODES.length) {
  if (key === "ArrowRight" || key === "ArrowDown") return (index + 1) % count;
  if (key === "ArrowLeft" || key === "ArrowUp") return (index - 1 + count) % count;
  if (key === "Home") return 0;
  if (key === "End") return count - 1;
  return null;
}
