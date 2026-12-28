// The one line of text beside the hold-to-talk button, for the chat page and the Console. Pure: tested with node.
// The microphone counts as on only when the voice client says so (its `mic` event), not when the button goes down.

export const VOICE_LOST = "The voice connection was lost. Hold the button to connect again.";
export const SOUND_BLOCKED = "The browser is blocking Jarvis's voice. Hold the button once to allow sound.";
export const FALLBACK = "Voice could not start. Try again, or type instead.";

export const newVoice = () => ({ down: false, micOpen: false, outputOk: true, partial: "", problem: "" });

/** Only the voice client's own errors carry a code and words meant for the page; anything else is a script error. */
export function problemText(err) {
  const text = err && typeof err.code === "string" && typeof err.message === "string" ? err.message.trim() : "";
  return (text || FALLBACK).slice(0, 200);
}

export function voiceNote(v) {
  if (v.problem) return "Voice problem: " + v.problem;
  if (v.down) {
    if (!v.micOpen) return "Opening the microphone. Wait before you speak.";
    return v.partial ? "Listening: " + v.partial.slice(0, 200) : "Listening. Let go to send.";
  }
  if (v.micOpen) return "The microphone is on.";
  return v.outputOk ? "" : SOUND_BLOCKED;
}

const HOLD_KEYS = new Set([" ", "Enter"]);

/** Hold-to-talk with Space or Enter on `button`. The release is heard on the whole page, because the focus can move away
 *  while the key is held (a finished reply focuses the text box, or Tab); until then its repeats type nothing there. */
export function bindHoldKeys(button, { down, up }, doc = document) {
  let held = ""; // the key that started the hold
  doc.addEventListener("keydown", (e) => {
    if (!HOLD_KEYS.has(e.key)) return;
    if (e.repeat) {
      if (e.key === held) { e.preventDefault(); e.stopPropagation(); }
      return;
    }
    if (e.key === held) held = ""; // its release went to another window
    if (e.target !== button) return;
    e.preventDefault();
    held = e.key;
    down();
  }, true);
  doc.addEventListener("keyup", (e) => {
    if (!held || e.key !== held) return;
    held = "";
    e.preventDefault();
    up();
  }, true);
}
