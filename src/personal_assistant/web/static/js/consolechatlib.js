// Pure helpers for the Console's conversation panel (no DOM, no network), so `node --test` can check them.
// The event shapes are the ones the server already sends (contracts/events.py); nothing here changes the protocol.
import { safeLink, STAY_ANSWERS } from "./consolelib.js";
import { audit, parseMarkdown, plainText } from "./md.js";
import { approvalIncomplete, approvalLines, approvalLeftOut, clipPreview } from "./approvalview.js";

export const CONV = "console-front-door";

/** The two shortcut buttons send sentences the assistant already understands.*/
export const PHRASES = { evening: "what changed", week: "give me a weekly review" };
/** the Evening button starts the evening review itself (its answers are then proposed from this chat).*/
export const EVENING_START = "/api/v1/rituals/evening/start?conversation_id=" + encodeURIComponent(CONV);
export const PHRASE_BUTTONS = [
  { id: "evening", label: "Evening", phrase: "evening review", post: EVENING_START, hint: "Starts your evening review: three short questions, each saved after you say yes." },
  { id: "week", label: "Week", phrase: PHRASES.week, hint: "Asks for your weekly review." },
];

/** One-click questions: a press sends the sentence as if it had been typed. */
export const SUGGESTIONS = ["Brief me", "What should I do now?", "What do you know about me?"];

/** The web addresses an answer links to, each once and in order. md.js keeps http and https only. */
export function answerLinks(text) {
  return [...new Set(audit(parseMarkdown(text)).hrefs)].slice(0, 20);
}

/** What the Copy button copies: the answer as written, without the "[c5]" marks that mean nothing outside this page. */
export function copyableAnswer(text) {
  return String(text || "").replace(/[ \t]?\[c\d{1,3}(?:[ ]?[,;/][ ]?c\d{1,3}){0,7}\]/gi, "").trim();
}

/** Plain keys only. None of these is a shell shortcut (g then a letter, [, ?, Ctrl+K) or a browser default while not typing. */
export const SHORTCUTS = [
  { key: "/", does: "Go to the message box" },
  { key: "v", does: "Hold to talk (push to talk)" },
  { key: "n", does: "Go to the next approval that is waiting" },
  { key: "1", does: "Send Evening" },
  { key: "2", does: "Send Week" },
  { key: "Escape", does: "Stop talking, and stop the reply that is being written" },
];

const TYPING = /^(INPUT|TEXTAREA|SELECT)$/;
const typing = (t) => !!t && (TYPING.test(String(t.tagName || "")) || t.isContentEditable === true);

/** Esc also silences the voice, whatever else it does (not while a dialog is open: there it closes the dialog). */
export const silences = (e, ctx = {}) => !!e && e.key === "Escape" && !e.ctrlKey && !e.metaKey && !e.altKey && !ctx.dialogOpen;

/** What a key press means on this page, or null. `ctx`: {busy, dialogOpen}. */
export function shortcutAction(e, ctx = {}) {
  if (!e || e.ctrlKey || e.metaKey || e.altKey) return null;
  if (ctx.dialogOpen) return null;
  if (e.key === "Escape") return ctx.busy ? "stop" : null;
  if (typing(e.target)) return null;
  switch (e.key) {
    case "/": return "focus-input";
    case "v": case "V": return e.repeat ? null : "talk";
    case "n": case "N": return "next-approval";
    case "1": return "evening";
    case "2": return "week";
    default: return null;
  }
}
export const isTalkKey = (e) => !!e && (e.key === "v" || e.key === "V") && !e.ctrlKey && !e.metaKey && !e.altKey;

// ------------------------------------------------------------------ approvals
const clip = (v, n) => String(v === undefined || v === null ? "" : v).slice(0, n);

/** Health, mental-health and desktop actions are never approvable by voice (agent/policy.py: only a click, the notification
 * button or `pa approve`). The page does not guess more than that: any other action is asked of the server (/approvals/active). */
export function isHealthTool(tool) {
  const t = String(tool || "");
  return /^(vitalis|wellbeing)\./.test(t) || /health/i.test(t.split(".")[0]);
}
const PHYSICAL_PREFIX = /^(vitalis|wellbeing|desktop|console)\./;

const CODE_RE = /^[A-Za-z]{2,14}( [A-Za-z]{2,14}){0,3}$/;

/** GET /api/v1/approvals/active, narrowed to this one card: {open, code}. A code is kept only if it is a few plain words. */
export function parseActive(data, actionId) {
  if (!data || typeof data !== "object" || typeof data.action_id !== "string" || data.action_id !== actionId) return { open: false, code: null };
  const code = data.code_visible_on_screen === true && typeof data.code === "string" && CODE_RE.test(data.code) ? data.code : null;
  return { open: true, code };
}

/** The line under an approval card. The code travels in its own field so the page can keep it out of live regions and logs. */
export function approvalGuide(tool, active) {
  if (isHealthTool(tool)) {
    return { kind: "health", text: "This is a health action, so it can only be approved with a click: the Approve button here, the notification button, or `pa approve`. It cannot be approved by voice." };
  }
  if (PHYSICAL_PREFIX.test(String(tool || ""))) {
    return { kind: "buttons", text: "This kind of action can only be approved with a click: the Approve button here, the notification button, or `pa approve`." };
  }
  if (active && active.open && active.code) {
    return { kind: "code", code: active.code, text: "Spoken approval is open. Say “confirm” and then the two words below. The words are shown only on this screen." };
  }
  if (active && active.open) {
    return { kind: "spoken", text: "Spoken approval is open: answer the way the assistant asked, or use the buttons." };
  }
  return { kind: "buttons", text: "Use Approve or Reject. No spoken approval is open for this action." };
}

// ------------------------------------------------------------------ tool labels and chips
const APPS = { momentum: "Planner", vitalis: "Health", business_hub: "Work pipeline", focus_shield: "Focus", notes: "Notes", memory: "Memory", web: "Web", time: "Clock", briefing: "Briefing", desktop: "Desktop", console: "Console", ops: "Tracker", models: "Model", wellbeing: "Wellbeing" };

export function toolLabel(tool) {
  const t = clip(tool, 80);
  if (!t) return "A tool";
  const [app, ...rest] = t.split(".");
  const name = APPS[app] || (app ? app.charAt(0).toUpperCase() + app.slice(1) : "Tool");
  const fn = rest.join(".").replace(/_/g, " ").trim();
  return fn ? `${name}: ${fn}` : name;
}

// ------------------------------------------------------------------ the event reducer
const MAX_TEXT = 20000;
const isId = (v) => typeof v === "string" && v.length > 0 && v.length <= 64;

export function newTurn() {
  return { id: null, text: "", sentences: [], chips: new Map(), approvals: [], crisis: null, error: null, retryable: false, done: false, messageId: null, status: "Console is thinking...", elapsed: 0, slow: false };
}

function chip(turn, id, patch) {
  const c = turn.chips.get(id) || { id, label: "A tool", state: "running", text: "", link: null };
  Object.assign(c, patch);
  turn.chips.set(id, c);
  return c;
}

/** Folds one ChatEvent into the turn model and says what changed: "status", "text", "chip", "approval", "crisis", "error", "done". */
export function applyEvent(turn, ev) {
  if (!ev || typeof ev !== "object") return [];
  switch (ev.type) {
    case "turn_started": if (isId(ev.turn_id)) turn.id = ev.turn_id; turn.status = "Console is thinking..."; return ["status"];
    case "thinking": {
      turn.elapsed = Number.isFinite(ev.elapsed_s) ? Math.max(0, Math.round(ev.elapsed_s)) : 0;
      if ((ev.phase === "slow" || ev.phase === "still") && typeof ev.note === "string" && ev.note.trim()) {
        // a slow tool call (Project Wellbeing, a web search): the assistant's fixed acknowledgement is the status line.
        // "slow" is reported once: the page then parks the reply and frees the input for other commands
        const first = !turn.slow;
        turn.slow = true;
        turn.status = clip(ev.note.trim(), 200);
        return first ? ["status", "slow"] : ["status"];
      }
      if (turn.slow) return []; // a plain tick never replaces the acknowledgement
      turn.status = (ev.queued ? "Waiting for the model... " : "Console is thinking... ") + turn.elapsed + " s";
      return ["status"];
    }
    case "text_delta": {
      if (typeof ev.text !== "string" || !ev.text) return [];
      if (turn.text.length >= MAX_TEXT) return [];
      turn.text = (turn.text + ev.text).slice(0, MAX_TEXT);
      const s = plainText(parseMarkdown(ev.text)).replace(/\s+/g, " ").trim(); // the live region reads words, never markdown (12c)
      if (s) turn.sentences.push(clip(s, 600));
      return ["text"];
    }
    case "tool_started": {
      const a = ev.action;
      if (!a || !isId(a.id) || typeof a.tool !== "string") return [];
      chip(turn, a.id, { label: toolLabel(a.tool), state: "running", text: "working" });
      return ["chip"];
    }
    case "approval_required": {
      const a = ev.action;
      if (!a || !isId(a.id) || typeof a.tool !== "string") return [];
      chip(turn, a.id, { label: toolLabel(a.tool), state: "waiting", text: "waiting for your approval" });
      if (turn.approvals.some((x) => x.id === a.id)) return ["chip"];
      const lines = approvalLines(a.tool, a.args); // plain words, no reference numbers
      const leftOut = approvalLeftOut(a.args);
      turn.approvals.push({ id: a.id, tool: clip(a.tool, 80), preview: clipPreview(a.preview), tier: clip(a.tier || "confirm", 20), lines, ...(leftOut.length ? { leftOut } : {}), ...(approvalIncomplete(a.tool, a.args) ? { incomplete: true } : {}) });
      return ["chip", "approval"];
    }
    case "tool_result": {
      if (!isId(ev.action_id)) return [];
      chip(turn, ev.action_id, { state: ev.ok ? "ok" : "failed", text: clip(ev.summary, 200), link: safeLink(ev.link) });
      return ["chip"];
    }
    case "crisis": {
      const c = ev.card;
      if (!c || typeof c.title !== "string" || typeof c.body !== "string") return [];
      turn.crisis = { title: clip(c.title, 200), body: clip(c.body, 1000), lines: (Array.isArray(c.lines) ? c.lines : []).filter((l) => typeof l === "string").slice(0, 10).map((l) => clip(l, 300)), link: typeof c.link === "string" && /^https?:\/\//i.test(c.link) ? c.link : null, late: ev.late === true };
      return ["crisis"];
    }
    case "error": turn.error = clip(ev.message || "Something went wrong.", 500); turn.retryable = ev.retryable === true; return ["error"];
    case "turn_done": turn.done = true; if (Number.isInteger(ev.message_id) && ev.message_id > 0) turn.messageId = ev.message_id; return ["done"];
    default: return [];
  }
}

// ------------------------------------------------------------------ the listening-state widget
const MODE_WORDS = { push_to_talk: "Push to talk", ptt: "Push to talk", wake_word: "Wake word", hands_free: "Hands-free", handsfree: "Hands-free" };
const STATE_RE = /^[a-z][a-z0-9_ -]{0,29}$/;

/** `voice` is the `voice` object of GET /api/v1/console/overview (absent = not connected). `local` is this page's own talk state. */
export function widgetView(voice, local) {
  if (local === "listening") return { state: "listening", detail: "Listening in this browser tab. Let go of the button to send.", talking: true };
  if (typeof local === "string" && STATE_RE.test(local) && local !== "idle") return { state: local, detail: "This browser tab is " + local + ".", talking: false };
  const v = voice && typeof voice === "object" ? voice : null;
  const state = v && typeof v.state === "string" && STATE_RE.test(v.state) ? v.state : "";
  if (!state) return { state: "not connected", detail: "The voice service is not connected. Start it with `pa voice`, or type below.", talking: false };
  const bits = [];
  if (typeof v.mode === "string" && MODE_WORDS[v.mode]) bits.push(MODE_WORDS[v.mode] + ".");
  if (typeof v.headphones === "boolean") bits.push("Headphones: " + (v.headphones ? "yes" : "no") + ".");
  if (v.muted === true) bits.push("Microphone is muted.");
  return { state, detail: bits.join(" "), talking: false };
}

/** The chat crisis card's keep-talking buttons: the quick card's two fixed answers, sent as a chat turn. The
 * server answers from its own state (the card note), and nothing of it is ever replayed to the model.*/
export function chatStayChoices() {
  return STAY_ANSWERS.map((a) => ({ label: a.label, text: a.answer }));
}

// ---------------------------------------------------------------- message limits and close codes
export const MAX_CHARS = 4000; // api/ws_chat.py MAX_TEXT
export const MAX_FRAME_BYTES = 8192; // api/ws_chat.py MAX_BYTES (the whole JSON frame)
export const SIGNED_OUT = "You are signed out: the assistant restarted. Reload the page to sign in again.";
const FRAME_OVERHEAD = 160; // {"type":"user_message","conversation_id":...,"client_msg_id":<uuid>} around the text

/** {ok, warn}: whether the text can be sent, and a visible warning when it is near or over a limit (never a silent cut). */
export function messageCheck(text) {
  const s = String(text || "");
  const chars = [...s].length;
  const bytes = new TextEncoder().encode(JSON.stringify(s)).length + FRAME_OVERHEAD;
  if (chars > MAX_CHARS) return { ok: false, warn: `This message has ${chars} characters; the limit is ${MAX_CHARS}. Shorten it or split it into parts.` };
  if (bytes > MAX_FRAME_BYTES) return { ok: false, warn: "This message is too big to send (over 8 KiB, which non-Latin text reaches sooner). Shorten it or split it into parts." };
  if (chars > MAX_CHARS - 400) return { ok: true, warn: `${MAX_CHARS - chars} characters left.` };
  return { ok: true, warn: "" };
}

/** Plain words for a /ws/chat close code, or "" when the code says nothing useful. */
export function closeReason(code) {
  if (code === 1009) return "That message is too big to send (over 8 KiB). Shorten it or split it into parts.";
  if (code === 1008) return SIGNED_OUT;
  return "";
}
