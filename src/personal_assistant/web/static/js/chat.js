// Chat cockpit: streaming replies over /ws/chat with safe markdown, thinking timer, Stop / Regenerate / Edit last,
// conversation list with search and rename/delete, slash commands, quick-action chips from the ops board, inline
// approval cards with a diff-style preview, source chips for tool results, and message feedback.
// Voice: optional module from the voice package (/static/voice/voice-client.js); a missing or different API only hides the button.
import { api, el, forgetLine, icon, iconButton, store, toast, debounce, isFake } from "/static/js/common.js";
import { renderInto } from "/static/js/mdview.js";
import { plainText, parseMarkdown } from "/static/js/md.js";
import { COMMANDS, matching, translate } from "/static/js/slash.js";
import { deriveChips, SUGGESTED } from "/static/js/chips.js";
import { registerCommands } from "/static/js/palette.js";
import { INCOMPLETE, WILL_DO, approvalIncomplete, approvalLines, approvalLeftOut } from "/static/js/approvalview.js";
import { SIGNED_OUT, silences } from "/static/js/consolechatlib.js";
import { decisionMessage } from "/static/js/activelib.js";
import { bindHoldKeys, newVoice, problemText, voiceNote, VOICE_LOST } from "/static/js/voicenote.js";

const $ = (id) => document.getElementById(id);
const root = $("chat"), log = $("log"), form = $("composer"), input = $("msg");
const sendBtn = $("send"), stopBtn = $("stop"), micBtn = $("mic"), micNote = $("mic-note");
const connBadge = $("conn"), thinking = $("thinking"), convosEl = $("convos"), titleEl = $("convo-title");
const srLive = $("sr-live"), jump = $("jump"), chipsEl = $("chips");

document.addEventListener("pa:queue", (e) => { S.waiting = e.detail?.waiting || 0; });
const S = { ws: null, retry: 0, turn: null, conv: null, convos: [], timer: null, editing: false, last: null, stick: true, queue: null };

const announce = (text) => { srLive.textContent = ""; setTimeout(() => { srLive.textContent = text; }, 50); };

// ------------------------------------------------------------------ conversations
const titles = () => store("pa.convo-titles") || {};
const hidden = () => store("pa.convo-hidden") || [];
const known = () => store("pa.convos") || {};

function newId() { return crypto.randomUUID().replace(/-/g, ""); }

function remember(id, patch = {}) {
  const all = known();
  all[id] = { ...(all[id] || { id, updated: Date.now() / 1000 }), ...patch };
  store("pa.convos", all);
}

function convTitle(c) {
  return titles()[c.id] || c.title || (c.updated_utc || c.updated ? "Chat " + new Date((c.updated_utc || c.updated) * 1000).toLocaleDateString(undefined, { month: "short", day: "numeric" }) : "New chat");
}

async function loadConversations() {
  const merged = new Map();
  for (const c of Object.values(known())) merged.set(c.id, { id: c.id, title: c.title || null, updated_utc: c.updated });
  const res = await api("/api/v1/conversations");
  if (res.ok && Array.isArray(res.data)) for (const c of res.data) merged.set(c.id, { id: c.id, title: c.title || merged.get(c.id)?.title || null, updated_utc: c.updated_utc });
  const gone = new Set(hidden());
  S.convos = [...merged.values()].filter((c) => !gone.has(c.id)).sort((a, b) => (b.updated_utc || 0) - (a.updated_utc || 0));
  drawConvos();
}

function drawConvos() {
  const q = $("convo-q").value.trim().toLowerCase();
  convosEl.replaceChildren();
  const rows = S.convos.filter((c) => !q || convTitle(c).toLowerCase().includes(q));
  if (!rows.length) convosEl.append(el("li", { class: "muted small", text: q ? "No chats match." : "No earlier chats yet." }));
  for (const c of rows) {
    const li = el("li", { "aria-current": c.id === S.conv ? "true" : null });
    const open = el("button", { class: "c-open", type: "button", text: convTitle(c) });
    open.addEventListener("click", () => openConversation(c.id));
    const tools = el("span", { class: "c-tools" });
    tools.append(
      iconButton("edit", "Rename " + convTitle(c), () => rename(c, li)),
      iconButton("trash", "Delete " + convTitle(c), () => remove(c)),
    );
    li.append(open, tools);
    convosEl.append(li);
  }
}

function rename(c, li) {
  const field = el("input", { type: "text", maxlength: "60", value: convTitle(c), "aria-label": "Chat name" });
  li.replaceChildren(field);
  field.focus(); field.select();
  const done = async (save) => {
    const name = field.value.trim().slice(0, 60);
    if (save && name) {
      const t = titles(); t[c.id] = name; store("pa.convo-titles", t);
      const res = await api("/api/v1/conversations/" + c.id, { method: "PATCH", body: { title: name } });
      if (!res.ok) toast("Renamed on this page only: the assistant has no rename yet.", { kind: "info" });
      if (c.id === S.conv) titleEl.textContent = name;
    }
    drawConvos();
  };
  field.addEventListener("keydown", (e) => { if (e.key === "Enter") done(true); else if (e.key === "Escape") done(false); });
  field.addEventListener("blur", () => done(true));
}

async function remove(c) {
  const name = convTitle(c);
  const res = await api("/api/v1/conversations/" + c.id, { method: "DELETE" });
  const h = hidden(); h.push(c.id); store("pa.convo-hidden", h);
  const k = known(); delete k[c.id]; store("pa.convos", k);
  S.convos = S.convos.filter((x) => x.id !== c.id);
  if (c.id === S.conv) startNew();
  drawConvos();
  toast(res.ok ? `Deleted "${name}".` : `Hidden "${name}" on this page: the assistant keeps its copy until delete is supported.`, {
    kind: res.ok ? "ok" : "info",
    action: { label: "Undo", run: async () => { store("pa.convo-hidden", hidden().filter((x) => x !== c.id)); if (res.ok) toast("Deleted chats cannot be restored.", { kind: "warn" }); await loadConversations(); } },
  });
}

function setConversation(id) {
  S.conv = id;
  store("pa.conversation", id);
  const c = S.convos.find((x) => x.id === id);
  titleEl.textContent = c ? convTitle(c) : (titles()[id] || "New chat");
  const u = new URL(location.href); u.searchParams.delete("new"); u.searchParams.delete("cmd"); u.searchParams.set("c", id);
  history.replaceState(null, "", u);
  drawConvos();
}

function startNew() {
  const id = newId();
  remember(id, { updated: Date.now() / 1000 });
  setConversation(id);
  log.replaceChildren();
  S.last = null;
  welcome();
  input.focus();
}

async function openConversation(id) {
  if (S.turn) { toast("Wait for the reply to finish, or press Stop first.", { kind: "warn" }); return; }
  setConversation(id);
  log.replaceChildren();
  const res = await api("/api/v1/conversations/" + encodeURIComponent(id) + "/messages");
  const rows = res.ok && Array.isArray(res.data) ? res.data : (store("pa.msgs." + id) || []);
  if (!rows.length) welcome();
  for (const m of rows) {
    if (m.role !== "user" && m.role !== "assistant") continue;
    const node = addMessage(m.role, m.content);
    if (m.role === "assistant") for (const it of m.citations || []) node.querySelector(".sources")?.append(citationChip(it));
  }
  markLast();
  scrollDown(true);
  if (window.matchMedia("(max-width: 56rem)").matches) root.dataset.side = "closed";
}

function cacheMessages() {
  if (!isFake()) return; // real conversations live in the assistant's own database, not in the browser
  const rows = [...log.querySelectorAll(".msg")].map((m) => ({ role: m.dataset.role, content: m.dataset.raw || "" })).slice(-50);
  store("pa.msgs." + S.conv, rows);
}

// ------------------------------------------------------------------ rendering
function nearBottom() { return log.scrollHeight - log.scrollTop - log.clientHeight < 80; }
function scrollDown(force) { if (force || S.stick) log.scrollTop = log.scrollHeight; }
log.addEventListener("scroll", () => { S.stick = nearBottom(); jump.hidden = S.stick; });
jump.addEventListener("click", () => { S.stick = true; scrollDown(true); jump.hidden = true; });

function welcome() {
  const box = el("div", { class: "welcome", id: "welcome" });
  box.append(icon("sparkle", "icon-xl"), el("h2", { text: "What are we working on?" }), el("p", { class: "muted", text: "Ask about your day, pipeline or focus. Anything that changes data waits for your approval." }));
  const grid = el("div", { class: "suggest" });
  for (const s of SUGGESTED) {
    const b = el("button", { type: "button" });
    b.append(el("span", { class: "t" }, icon(s.icon), s.title), el("span", { class: "x", text: s.text.trim() }));
    b.addEventListener("click", () => { if (s.fill) { input.value = s.text; input.focus(); onInput(); } else submit(s.text); });
    grid.append(b);
  }
  box.append(grid);
  log.append(box);
}

function addMessage(role, text) {
  $("welcome")?.remove();
  const node = el("article", { class: "msg msg-" + role, "data-role": role, "aria-label": role === "user" ? "You said" : role === "error" ? "Error" : "Assistant said" });
  node.dataset.raw = text || "";
  const bubble = el("div", { class: "bubble" });
  if (role === "assistant") renderInto(bubble, text || ""); else bubble.textContent = text || "";
  node.append(bubble);
  if (role === "error") node.setAttribute("role", "alert");
  if (role === "assistant") node.append(el("div", { class: "sources" }));
  log.append(node);
  if (role !== "error") node.append(toolbar(node));
  scrollDown();
  return node;
}

function markLast() {
  log.querySelectorAll(".msg[data-last]").forEach((m) => m.removeAttribute("data-last"));
  const ms = [...log.querySelectorAll(".msg[data-role]")].filter((m) => m.dataset.role !== "error");
  const lastA = [...ms].reverse().find((m) => m.dataset.role === "assistant");
  const lastU = [...ms].reverse().find((m) => m.dataset.role === "user");
  [lastA, lastU].forEach((m) => m && (m.dataset.last = "1"));
  S.last = { user: lastU, assistant: lastA };
}

function toolbar(node) {
  const bar = el("div", { class: "msg-tools", role: "group", "aria-label": "Message actions" });
  const role = node.dataset.role;
  bar.append(iconButton("copy", "Copy message", async () => {
    try { await navigator.clipboard.writeText(node.dataset.raw || ""); toast("Copied.", { kind: "ok", ms: 1200 }); } catch { toast("Your browser did not allow copying.", { kind: "warn" }); }
  }));
  if (role === "assistant") {
    bar.append(iconButton("rotate", "Regenerate this reply", () => regenerate(node)));
    const fb = store("pa.feedback") || {};
    for (const [val, name, label] of [[1, "thumbs-up", "Good answer"], [-1, "thumbs-down", "Poor answer"]]) {
      const b = iconButton(name, label, () => {
        const all = store("pa.feedback") || {}; const key = node.dataset.mid || node.dataset.raw.slice(0, 40);
        const on = b.getAttribute("aria-pressed") !== "true";
        bar.querySelectorAll("[data-fb]").forEach((x) => x.setAttribute("aria-pressed", "false"));
        b.setAttribute("aria-pressed", on ? "true" : "false");
        if (on) all[key] = val; else delete all[key];
        store("pa.feedback", all);
        toast(on ? "Thanks. Feedback is kept in this browser only." : "Feedback removed.", { kind: "info", ms: 2200 });
      });
      b.dataset.fb = String(val); b.setAttribute("aria-pressed", fb[node.dataset.mid || node.dataset.raw.slice(0, 40)] === val ? "true" : "false");
      bar.append(b);
    }
  } else if (role === "user") bar.append(iconButton("edit", "Edit this message", () => editLast()));
  return bar;
}

function setBubbleText(node, text) {
  node.dataset.raw = text;
  const bubble = node.querySelector(".bubble");
  if (node.dataset.role === "assistant") renderInto(bubble, text); else bubble.textContent = text;
}

// ------------------------------------------------------------------ turn state
function setConn(text, kind) { connBadge.textContent = text; connBadge.className = "badge badge-" + kind; }

const sendBusy = () => log.getAttribute("aria-busy") === "true"; // also between sending and turn_started
function setBusy(busy) {
  stopBtn.hidden = !busy;
  sendBtn.disabled = busy && !input.value.trim(); // a message can be sent during a turn (sendAside)
  log.setAttribute("aria-busy", busy ? "true" : "false");
  if (!busy) {
    thinking.hidden = true;
    clearInterval(S.timer); S.timer = null;
    S.turn = null;
    document.dispatchEvent(new CustomEvent("pa:voice", { detail: { state: micBtn.getAttribute("aria-pressed") === "true" ? "listening" : "idle" } }));
  }
}

function startTimer(offset, queued) {
  const base = Date.now() - offset * 1000;
  clearInterval(S.timer);
  const draw = () => {
    const secs = Math.max(0, Math.round((Date.now() - base) / 1000));
    // a slow tool call (Wellbeing, a web search) shows the assistant's own acknowledgement in place of "Thinking"
    thinking.textContent = (S.turn?.note ? S.turn.note + " " : queued ? "Waiting for the model " : "Thinking ") + secs + " s" + (S.waiting ? ` (${S.waiting} ahead in the queue)` : "");
  };
  draw();
  thinking.hidden = false;
  S.timer = setInterval(draw, 1000);
}

function typingDots() { const t = el("span", { class: "typing", role: "img", "aria-label": "Assistant is typing" }); t.append(el("i"), el("i"), el("i")); return t; }

function ensureAssistant() {
  if (S.turn?.node) return S.turn.node;
  const node = addMessage("assistant", "");
  node.querySelector(".bubble").replaceChildren(typingDots());
  node.dataset.pending = "1";
  S.turn.node = node;
  return node;
}

const APP_LINKS = { momentum: "http://127.0.0.1:8765/", vitalis: "http://127.0.0.1:8766/", business_hub: "http://127.0.0.1:8767/", focus_shield: "http://127.0.0.1:8768/", notes: "/search", memory: "/memory", ops: "/ops" };
const APP_NAMES = { momentum: "Momentum", vitalis: "Vitalis", business_hub: "Business-hub", focus_shield: "Focus-shield", notes: "Notes", memory: "Memory", ops: "Tracker", web: "Web", time: "Clock", briefing: "Briefing", desktop: "Jarvis" };

function citationChip(c) {
  const term = c.heading || String(c.doc).split("/").pop().replace(/\.[a-z]+$/, "");
  const node = el("a", { class: "src", href: "/search?q=" + encodeURIComponent(term) + "&chunk=" + encodeURIComponent(c.chunk_id), title: String(c.snippet || "").slice(0, 200) });
  node.append(icon("briefing"), "Note: " + (c.heading ? c.heading + " (" + c.doc.split("/").pop() + ")" : c.doc.split("/").pop()));
  return node;
}

function sourceChip(tool, summary, link, ok) {
  const app = String(tool || "").split(".")[0];
  const href = link || APP_LINKS[app] || null;
  const label = (APP_NAMES[app] || app || "Tool") + (summary ? ": " + summary : "");
  const kids = [icon(ok ? "ok" : "bad"), label];
  const node = href ? el("a", { class: "src", href, "data-ok": ok ? "1" : "0" }) : el("span", { class: "src", "data-ok": ok ? "1" : "0" });
  if (href && /^https?:/i.test(href)) { node.rel = "noopener noreferrer"; node.target = "_blank"; }
  if (href && !/^(https?:\/\/|\/)/i.test(href)) return el("span", { class: "src", text: label });
  kids.forEach((k) => node.append(k));
  return node;
}

// ------------------------------------------------------------------ approval cards
function diffLines(tool, args) {
  const box = el("div", { class: "diff", role: "group", "aria-label": "Proposed change" });
  for (const line of approvalLines(tool, args)) box.append(el("div", { class: "add", text: line })); // plain words, no reference numbers
  for (const line of approvalLeftOut(args)) box.append(el("div", { class: "ctx", text: line }));
  if (!box.children.length) box.append(el("div", { class: "ctx", text: "(nothing extra)" }));
  return box;
}

function approvalCard(action) {
  $("welcome")?.remove();
  const card = el("section", { class: "approval", role: "group", "aria-label": "Approval needed", "data-state": "open" });
  const head = el("header");
  const headText = el("span", { text: "Needs your approval: " + action.tool });
  head.append(icon("warn"), headText, el("span", { class: "badge badge-warn", text: action.tier || "confirm" }));
  const body = el("div", { class: "body" });
  body.append(el("strong", { text: WILL_DO }), el("p", { text: action.preview }));
  const forgets = forgetLine(action);
  if (forgets) body.append(forgets);
  body.append(diffLines(action.tool, action.args));
  const row = el("div", { class: "actions-row" });
  const status = el("span", { class: "muted small", role: "status" });
  const buttons = [];
  const incomplete = approvalIncomplete(action.tool, action.args); // some argument cannot be shown here: never approves
  const enable = () => buttons.forEach((b, i) => { b.disabled = i === 0 && incomplete; }); // the first button is Accept
  const decide = async (verb) => {
    if (verb === "approve" && incomplete) return;
    buttons.forEach((b) => { b.disabled = true; });
    const res = await api("/api/v1/approvals/" + action.id + "/" + verb, { method: "POST" });
    if (res.ok) {
      card.dataset.state = verb === "approve" ? "done" : "rejected";
      headText.textContent = (verb === "approve" ? "Approved: " : "Rejected: ") + action.tool;
      const sum = res.data?.result?.summary;
      status.textContent = verb === "approve" ? "Approved. " + (sum || "") : "Rejected. Nothing was done.";
      buttons.forEach((b) => b.remove());
      announce(status.textContent);
      document.dispatchEvent(new CustomEvent("pa:status-refresh"));
      const undo = res.data?.result?.undo;
      if (verb === "approve" && undo) toast(sum || "Done.", { kind: "ok", action: { label: "Undo", run: async () => { const u = await api("/api/v1/actions/" + action.id + "/undo", { method: "POST" }); toast(u.ok ? "Undone." : "Could not undo.", { kind: u.ok ? "ok" : "bad" }); } } });
    } else {
      status.textContent = decisionMessage(verb, res.status);
      enable();
    }
  };
  const mk = (cls, name, label, fn) => { const b = el("button", { class: cls, type: "button" }); b.append(icon(name), el("span", { text: label })); b.addEventListener("click", fn); buttons.push(b); return b; };
  row.append(
    mk("btn btn-primary", "ok", "Approve", () => decide("approve")),
    mk("btn btn-danger", "bad", "Reject", () => decide("reject")),
    mk("btn btn-quiet", "eye", "Always ask", () => {
      const m = store("pa.always-ask") || {}; m[action.tool] = true; store("pa.always-ask", m);
      toast(`Noted: ${action.tool} will keep asking. The assistant's policy already asks every time for this kind of action.`, { kind: "info" });
    }),
    status,
  );
  if (incomplete) { enable(); status.textContent = INCOMPLETE; }
  body.append(row);
  card.append(head, body);
  log.append(card);
  announce("Approval needed: " + action.preview);
  scrollDown();
  return card;
}

function crisisCard(card) {
  const box = el("section", { class: "crisis", role: "alert" });
  box.append(el("strong", { text: card.title }), el("p", { text: card.body }));
  if (card.lines?.length) { const ul = el("ul"); card.lines.forEach((l) => ul.append(el("li", { text: l }))); box.append(ul); }
  if (card.link && /^https?:\/\//i.test(card.link)) box.append(el("a", { href: card.link, rel: "noopener noreferrer", target: "_blank", text: "More help" }));
  log.append(box);
  scrollDown();
}

// the safety check answered after this reply was shown (the late card says so in words too)
function notReviewed(node, ids) {
  const nodes = new Set(node && node.dataset.pending !== "1" ? [node] : []);
  for (const id of Array.isArray(ids) ? ids : []) {
    if (Number.isInteger(id)) log.querySelectorAll('[data-mid="' + id + '"]').forEach((n) => nodes.add(n));
  }
  nodes.forEach((n) => {
    if (n.dataset.notReviewed) return;
    n.dataset.notReviewed = "1";
    n.append(el("p", { class: "not-reviewed", text: "Not reviewed: sent before the safety check finished." }));
  });
}

// ------------------------------------------------------------------ events
let paint = 0;
function schedulePaint() {
  if (paint) return;
  paint = requestAnimationFrame(() => {
    paint = 0;
    const t = S.turn;
    if (t?.node) { renderInto(t.node.querySelector(".bubble"), t.text); t.node.dataset.raw = t.text; scrollDown(); }
  });
}

export function handleEvent(ev) {
  switch (ev.type) {
    case "turn_started":
      S.turn = { id: ev.turn_id, text: "", node: null, steps: new Map() };
      setBusy(true); startTimer(0, false);
      announce("Assistant is thinking");
      document.dispatchEvent(new CustomEvent("pa:voice", { detail: { state: "speaking" } }));
      ensureAssistant();
      break;
    case "thinking":
      if (!S.turn) S.turn = { id: ev.turn_id, text: "", node: null, steps: new Map() };
      if ((ev.phase === "slow" || ev.phase === "still") && typeof ev.note === "string" && ev.note) { S.turn.note = ev.note.slice(0, 200); announce(S.turn.note); break; }
      if (S.turn.note) break; // a plain tick never replaces the acknowledgement
      startTimer(ev.elapsed_s || 0, ev.queued); break;
    case "text_delta":
      if (!S.turn) S.turn = { id: ev.turn_id, text: "", node: null, steps: new Map() };
      thinking.hidden = true;
      ensureAssistant(); S.turn.node.dataset.pending = "0";
      S.turn.text += ev.text; schedulePaint();
      break;
    case "tool_started": {
      if (!S.turn) break;
      const n = ensureAssistant();
      S.turn.steps.set(ev.action.id, ev.action.tool);
      n.querySelector(".sources").append(el("span", { class: "steps", text: "Running " + ev.action.tool + "..." }));
      scrollDown();
      break;
    }
    case "approval_required":
      approvalCard(ev.action); break;
    case "tool_result": {
      if (!S.turn) break;
      const n = ensureAssistant();
      const box = n.querySelector(".sources");
      box.querySelectorAll(".steps").forEach((x) => x.remove());
      box.append(sourceChip(S.turn.steps.get(ev.action_id), ev.summary, ev.link, ev.ok));
      break;
    }
    case "citations": {
      if (!S.turn) break;
      const box = ensureAssistant().querySelector(".sources");
      for (const it of ev.items || []) box.append(citationChip(it));
      break;
    }
    case "turn_done": {
      const t = S.turn;
      if (t?.node) {
        if (!t.text) t.node.remove();
        else { renderInto(t.node.querySelector(".bubble"), t.text); t.node.dataset.mid = String(ev.message_id); t.node.dataset.raw = t.text; announce("Assistant replied: " + plainText(parseMarkdown(t.text)).slice(0, 300)); }
        t.node?.querySelectorAll(".steps").forEach((x) => x.remove());
      }
      setBusy(false); markLast(); cacheMessages();
      remember(S.conv, { updated: Date.now() / 1000 });
      loadConversations();
      if (micBtn.getAttribute("aria-pressed") !== "true") input.focus(); // not while the talk button is held
      break;
    }
    case "error": {
      S.turn?.node?.dataset.pending === "1" && S.turn.node.remove();
      const retry = ev.retryable ? " You can try again." : "";
      const n = addMessage("error", ev.message + retry);
      if (ev.retryable && S.last?.user) {
        const b = el("button", { class: "btn btn-sm", type: "button", text: "Try again" });
        b.addEventListener("click", () => { n.remove(); resend(S.last.user.dataset.raw); });
        n.append(b);
      }
      setBusy(false);
      break;
    }
    case "crisis":
      if (ev.late === true) notReviewed(S.turn?.node, ev.not_reviewed);
      crisisCard(ev.card); break;
    case "state":
      document.dispatchEvent(new CustomEvent("pa:status-refresh"));
      if (ev.kill_switch) setConn("Kill switch on", "bad");
      else setConn(ev.model_ok ? "Connected" : "Model not reachable", ev.model_ok ? "ok" : "warn");
      break;
    default: break;
  }
}

function connect() {
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(scheme + "://" + location.host + root.dataset.wsPath);
  S.ws = ws;
  ws.addEventListener("open", () => { S.retry = 0; setConn("Connected", "ok"); });
  ws.addEventListener("message", (m) => { try { handleEvent(JSON.parse(m.data)); } catch { /* a malformed frame is ignored */ } });
  ws.addEventListener("close", () => {
    if (S.turn) {
      S.turn.node?.dataset.pending === "1" && S.turn.node.remove();
      addMessage("error", "The connection dropped while the assistant was working.");
      setBusy(false);
    }
    const wait = Math.min(15000, 1000 * 2 ** S.retry++);
    setConn("Offline, retrying", "warn");
    setTimeout(connect, wait);
  });
}

// ------------------------------------------------------------------ sending
function wsSend(text) {
  if (!S.ws || S.ws.readyState !== WebSocket.OPEN) { toast("Not connected yet. Your message was not sent.", { kind: "bad" }); return false; }
  S.ws.send(JSON.stringify({ type: "user_message", conversation_id: S.conv, text, client_msg_id: crypto.randomUUID() }));
  S.stick = true;
  setBusy(true); startTimer(0, false);
  return true;
}

// A message typed while an answer runs goes out at once on a socket of its own: the server queues an ordinary one behind the
// running answer and answers crisis wording straight away. Its events never touch the running turn (S.turn).
function sendAside(outgoing) {
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  let ws, node = null, text = "", over = false;
  const fail = (why) => { if (!over) { over = true; node?.remove(); addMessage("error", why); } };
  try { ws = new WebSocket(scheme + "://" + location.host + root.dataset.wsPath); } catch { fail("Not connected. Your message was not sent."); return; }
  ws.addEventListener("open", () => ws.send(JSON.stringify({ type: "user_message", conversation_id: S.conv, text: outgoing, client_msg_id: crypto.randomUUID() })));
  ws.addEventListener("close", () => fail("The connection dropped before this message was answered."));
  ws.addEventListener("message", (m) => {
    let ev;
    try { ev = JSON.parse(m.data); } catch { return; }
    if (ev.type === "text_delta") {
      text += ev.text;
      node ||= addMessage("assistant", "");
      renderInto(node.querySelector(".bubble"), text);
      node.dataset.raw = text;
      scrollDown();
    } else if (ev.type === "crisis") crisisCard(ev.card);
    else if (ev.type === "approval_required") approvalCard(ev.action);
    else if (ev.type === "error") { fail(ev.message); ws.close(); }
    else if (ev.type === "turn_done") {
      over = true;
      if (node) { node.dataset.mid = String(ev.message_id); announce("Assistant replied: " + plainText(parseMarkdown(text)).slice(0, 300)); }
      ws.close();
    }
  });
}

function submit(raw) {
  const text = raw.trim();
  if (!text) return false;
  const aside = !!S.turn || sendBusy();
  const slash = translate(text);
  if (slash.ok === false) { toast(slash.error, { kind: "warn" }); return false; }
  const outgoing = slash.ok ? slash.send : text;
  if (aside) { addMessage("user", text); sendAside(outgoing); return true; }
  if (S.editing && S.last?.user) {
    S.last.assistant?.remove(); S.last.user.remove();
    endEdit();
  }
  const shown = addMessage("user", text);
  if (slash.ok) shown.querySelector(".bubble").title = "Sent as: " + outgoing;
  if (!S.convos.find((c) => c.id === S.conv)?.title && !titles()[S.conv]) { const t = titles(); t[S.conv] = text.replace(/^\//, "").slice(0, 40); store("pa.convo-titles", t); titleEl.textContent = t[S.conv]; }
  remember(S.conv, { updated: Date.now() / 1000 });
  markLast();
  if (!wsSend(outgoing)) { shown.remove(); return false; }
  return true;
}

function resend(text) { if (text && !S.turn) { if (wsSend(text)) { /* the user message is already on the page */ } } }

function regenerate(node) {
  if (S.turn) return;
  const user = S.last?.user;
  if (!user) return;
  if (node !== S.last.assistant) { toast("Only the last reply can be regenerated.", { kind: "info" }); return; }
  node.remove();
  markLast();
  resend(user.dataset.raw);
}

function editLast() {
  if (S.turn || !S.last?.user) return;
  S.editing = true;
  $("edit-banner").hidden = false;
  input.value = S.last.user.dataset.raw;
  input.focus(); autosize();
}
function endEdit() { S.editing = false; $("edit-banner").hidden = true; }
$("edit-cancel").addEventListener("click", () => { endEdit(); input.value = ""; input.focus(); });

form.addEventListener("submit", (e) => {
  e.preventDefault();
  if (submit(input.value)) { input.value = ""; sendBtn.disabled = sendBusy(); autosize(); hideSlash(); }
});

function autosize() { input.style.height = "auto"; input.style.height = Math.min(input.scrollHeight, 224) + "px"; }

// ------------------------------------------------------------------ slash palette
let slashIdx = 0, slashRows = [];
const slashBox = $("slash"), slashList = $("slash-list");
function hideSlash() { slashBox.hidden = true; slashRows = []; }
function drawSlash() {
  slashRows = matching(input.value);
  if (!slashRows.length) { hideSlash(); return; }
  slashIdx = Math.min(slashIdx, slashRows.length - 1);
  slashList.replaceChildren();
  slashRows.forEach((c, i) => {
    const b = el("button", { type: "button", role: "option", "aria-selected": i === slashIdx ? "true" : "false" });
    b.append(el("strong", { text: c.name }), el("span", { class: "muted", text: c.help }), el("span", { class: "a", text: c.args }));
    b.addEventListener("click", () => pickSlash(c));
    slashList.append(el("li", {}, b));
  });
  slashBox.hidden = false;
}
function pickSlash(c) { input.value = c.name + " "; hideSlash(); input.focus(); autosize(); }
function onInput() { autosize(); sendBtn.disabled = sendBusy() && !input.value.trim(); slashIdx = 0; drawSlash(); }
input.addEventListener("input", onInput);
input.addEventListener("keydown", (e) => {
  if (!slashBox.hidden && slashRows.length) {
    if (e.key === "ArrowDown") { e.preventDefault(); slashIdx = (slashIdx + 1) % slashRows.length; drawSlash(); return; }
    if (e.key === "ArrowUp") { e.preventDefault(); slashIdx = (slashIdx + slashRows.length - 1) % slashRows.length; drawSlash(); return; }
    if (e.key === "Tab" || (e.key === "Enter" && !e.shiftKey)) { e.preventDefault(); pickSlash(slashRows[slashIdx]); return; }
    if (e.key === "Escape") { e.preventDefault(); hideSlash(); return; }
  }
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); form.requestSubmit(); }
  else if (e.key === "ArrowUp" && !input.value) { e.preventDefault(); editLast(); }
  else if (e.key === "Escape" && S.turn) stopBtn.click();
});
document.addEventListener("keydown", (e) => {
  // the same as on the Console page: Esc also silences the voice (not while a dialog is open: there it closes the dialog)
  if (silences(e, { dialogOpen: !!document.getElementById("palette")?.open })) api("/api/v1/voice/stop", { method: "POST", body: {}, timeout: 5000 });
  if (e.key === "/" && !e.ctrlKey && !e.metaKey && !/^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement?.tagName || "") && !document.getElementById("palette")?.open) { e.preventDefault(); input.focus(); }
});

stopBtn.addEventListener("click", () => {
  if (S.ws?.readyState === WebSocket.OPEN && S.turn) S.ws.send(JSON.stringify({ type: "cancel", turn_id: S.turn.id }));
  if (S.turn?.node) {
    S.turn.node.dataset.pending = "0";
    if (!S.turn.text) S.turn.node.remove(); else { S.turn.node.querySelector(".bubble").append(el("p", { class: "muted small", text: "(stopped)" })); }
  }
  toast("Stopped.", { kind: "info", ms: 1500 });
  setBusy(false); markLast(); input.focus();
});

// ------------------------------------------------------------------ header controls, chips
$("new-chat").addEventListener("click", () => { if (!S.turn) startNew(); });
$("convo-q").addEventListener("input", debounce(drawConvos, 120));
$("chats-toggle").addEventListener("click", () => {
  const open = root.dataset.side !== "open";
  root.dataset.side = open ? "open" : "closed";
  $("chats-toggle").setAttribute("aria-expanded", String(open));
  $("chats-toggle").setAttribute("aria-label", open ? "Hide conversation list" : "Show conversation list");
});

async function loadChips() {
  const [t, s] = await Promise.all([api("/ui/tracker"), api("/ui/status")]);
  chipsEl.replaceChildren();
  for (const c of deriveChips(t.ok ? t.data : null, s.ok ? s.data : null)) {
    const node = c.href ? el("a", { class: "chip-btn", href: c.href }) : el("button", { class: "chip-btn", type: "button" });
    node.append(icon(c.icon), c.label);
    if (c.prompt) node.addEventListener("click", () => { if (!S.turn) submit(c.prompt); });
    chipsEl.append(node);
  }
}

registerCommands([
  { id: "chat-focus", label: "Focus the message box", icon: "chat", run: () => input.focus(), hint: "/" },
  ...COMMANDS.map((c) => ({ id: "slash-" + c.name, label: "Slash: " + c.name + " " + c.args, icon: "chevron-right", run: () => { input.value = c.name + " "; input.focus(); onInput(); }, hint: "chat" })),
]);

// ------------------------------------------------------------------ voice (optional)
/** The voice connection ended: no more events will come for a spoken turn, so the page stops waiting for its answer. */
function endVoiceTurn() {
  if (!S.turn?.voice) return;
  if (S.turn.node?.dataset.pending === "1") S.turn.node.remove();
  addMessage("error", VOICE_LOST);
  setBusy(false);
}

async function setupVoice() {
  let mod;
  try { mod = await import("/static/voice/voice-client.js"); } catch { document.dispatchEvent(new CustomEvent("pa:voice", { detail: { state: "unavailable" } })); return; }
  const Client = mod.VoiceClient;
  if (typeof Client !== "function") return;
  let client = null;
  const V = newVoice();
  const paint = () => { const text = voiceNote(V); if (micNote.textContent !== text) micNote.textContent = text; micNote.hidden = !text; };
  const chip = (state) => document.dispatchEvent(new CustomEvent("pa:voice", { detail: { state } }));
  const problem = (text) => { V.problem = text; V.down = false; micBtn.setAttribute("aria-pressed", "false"); paint(); chip("error"); client?.pttUp?.(); }; // the button no longer looks held, so the microphone closes too
  const listen = (name, fn) => {
    if (typeof client.on === "function") client.on(name, fn);
    else if (typeof client.addEventListener === "function") client.addEventListener(name, (e) => fn(e.detail ?? e));
  };
  const ensure = () => {
    if (client) return client;
    client = new Client({ conversationId: S.conv, mode: "ptt" });
    listen("transcript", (t) => { if (t.final && t.text) addMessage("user", t.text); else { V.partial = t.text || ""; paint(); } });
    const onEvent = (ev) => { const before = S.turn; handleEvent(ev); if (S.turn && S.turn !== before) S.turn.voice = true; };
    listen("event", onEvent);
    listen("chat_event", onEvent);
    listen("mic", (m) => { V.micOpen = !!m.open; paint(); });
    listen("output", (o) => { V.outputOk = !!o.ok; paint(); });
    listen("error", (err) => { if (err?.code !== "cancelled") problem(problemText(err)); });
    listen("close", (c) => { if (c?.lost) { if (!V.problem) problem(VOICE_LOST); endVoiceTurn(); } });
    return client;
  };
  micBtn.hidden = false;
  const down = async () => {
    if (V.down) return;
    V.down = true; V.problem = ""; V.partial = "";
    micBtn.setAttribute("aria-pressed", "true");
    paint(); chip("listening");
    try { const c = ensure(); await (c.pttDown || c.startTalking || c.start).call(c); } catch (err) { console.debug("voice:", err); problem(problemText(err)); }
  };
  const up = async () => {
    if (!V.down) return; // also after a problem, whose text stays until the next press
    V.down = false;
    micBtn.setAttribute("aria-pressed", "false");
    paint(); chip("idle");
    try { const c = ensure(); await (c.pttUp || c.stopTalking || c.stop).call(c); } catch (err) { console.debug("voice:", err); }
  };
  micBtn.addEventListener("pointerdown", down);
  micBtn.addEventListener("pointerup", up);
  micBtn.addEventListener("pointerleave", up);
  micBtn.addEventListener("pointercancel", up);
  window.addEventListener("blur", up); // the release would go to another window: do not keep the microphone open
  bindHoldKeys(micBtn, { down, up });
}

// ------------------------------------------------------------------ an ended session: common.js reports it once
window.addEventListener("pa:signed-out", () => {
  const b = el("button", { class: "btn btn-sm", type: "button", text: "Reload" });
  b.addEventListener("click", () => location.reload());
  addMessage("error", SIGNED_OUT).append(b);
});

// ------------------------------------------------------------------ start
async function start() {
  if (window.matchMedia("(max-width: 56rem)").matches) { root.dataset.side = "closed"; $("chats-toggle").setAttribute("aria-expanded", "false"); }
  const params = new URLSearchParams(location.search);
  await loadConversations();
  const wanted = params.get("c") || store("pa.conversation");
  if (params.get("new") === "1" || !wanted) startNew();
  else await openConversation(wanted);
  if (params.get("cmd")) { input.value = params.get("cmd"); onInput(); input.focus(); }
  connect();
  loadChips();
  setupVoice();
  autosize();
}
start();
