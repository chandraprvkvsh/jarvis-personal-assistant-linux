// The Console's conversation panel: streamed replies (the server sends one sentence per text_delta), inline approval cards,
// tool chips, "What I used", a text box, push to talk, the Evening and Week buttons and the keyboard shortcuts.
// It uses the existing protocols only: /ws/chat (user_message and the ChatEvents), the approvals API, /api/v1/approvals/active
// and the browser voice client. Every dynamic string is set with textContent (el() and renderInto()), never as markup.
import { api, el, forgetLine, icon } from "/static/js/common.js";
import { renderInto } from "/static/js/mdview.js";
import { copyText } from "/static/js/mdview.js";
import { approve, reject } from "/static/js/chatlink.js";
import { EXAMPLES, contextView } from "/static/js/consolelib.js";
import { CONV, PHRASE_BUTTONS, SUGGESTIONS, answerLinks, copyableAnswer, messageCheck, closeReason, SIGNED_OUT, shortcutAction, silences, isTalkKey, newTurn, applyEvent, approvalGuide, parseActive, isHealthTool, widgetView, chatStayChoices } from "/static/js/consolechatlib.js";
import { INCOMPLETE, WILL_DO, approvalIncomplete, approvalLeftOut, approvalLines, approvalOutcome, attachApprovals, clipPreview } from "/static/js/approvalview.js";
import { toolLabel } from "/static/js/consolechatlib.js";
import { decisionMessage } from "/static/js/activelib.js";
import { bindHoldKeys, newVoice, problemText, voiceNote, VOICE_LOST } from "/static/js/voicenote.js";

const $ = (id) => document.getElementById(id);
const logEl = $("ask-log"), input = $("ask-input"), sendB = $("ask-send"), stopB = $("ask-stop"), busyEl = $("ask-busy");
const micB = $("mic"), micNote = $("mic-note"), emptyEl = $("conv-empty"), liveEl = $("conv-live");
const waitBox = $("approvals-waiting"), waitList = $("waiting-list");
const GUIDE_MS = 2000, GUIDE_FOR_MS = 90000, TURN_MS = 120000;

export function initChat({ announce, onActivity }) {
  const S = { turn: null, voiceTurn: null, voiceSlow: new Map(), voiceActs: new Map(), cards: new Map(), lastText: "", local: null, voiceObj: undefined, down: false, client: null, guideTimer: null };

  // ---------------------------------------------------------------- small helpers
  const trim = () => { while (logEl.children.length > 60) logEl.firstElementChild.remove(); };
  const scrollEnd = () => { logEl.scrollTop = logEl.scrollHeight; };
  const hideEmpty = () => { emptyEl.hidden = true; };
  function liveSentence(text) {
    liveEl.append(el("p", { text }));
    while (liveEl.children.length > 8) liveEl.firstElementChild.remove();
  }
  const busyNow = () => !!(S.turn || S.voiceTurn);
  const shouldRefocus = () => {
    if (S.down) return false; // the talk button is held
    const a = document.activeElement;
    return !a || a === document.body || a === input || a === sendB || a === stopB || !!a.closest("#ask-chips, #ask-suggest, .conv-tools");
  };

  // ---------------------------------------------------------------- the listening-state widget
  function paintWidget() {
    const v = widgetView(S.voiceObj, S.local);
    const node = $("voice-state");
    const text = "Voice: " + v.state;
    node.dataset.connected = v.state === "not connected" ? "0" : "1";
    if (node.textContent !== text) node.textContent = text; // a live region: only announced when it changes
    $("voice-detail").textContent = v.detail;
  }
  function setVoice(v) { S.voiceObj = v; paintWidget(); }
  function setLocal(state) {
    S.local = state;
    paintWidget();
    document.dispatchEvent(new CustomEvent("pa:voice", { detail: { state: state || "idle" } }));
  }

  // ---------------------------------------------------------------- chips
  function chipNode(c) {
    const words = { running: "working", waiting: "waiting for your approval", ok: "", failed: "did not work", denied: "rejected" };
    const body = c.text || words[c.state] || "";
    const kids = [icon(c.state === "ok" ? "ok" : c.state === "failed" ? "bad" : c.state === "waiting" ? "warn" : c.state === "denied" ? "stop" : "clock"), `${c.label}${body ? ": " + body : ""}`];
    const node = c.link && c.state === "ok" ? el("a", { class: "src", href: c.link }) : el("span", { class: "src" });
    node.dataset.state = c.state;
    if (c.link && c.state === "ok" && /^https?:/i.test(c.link)) { node.rel = "noopener noreferrer"; node.target = "_blank"; }
    kids.forEach((k) => node.append(k));
    return node;
  }
  function paintChips(view) {
    view.sources.replaceChildren(...[...view.model.chips.values()].map(chipNode));
  }

  // ---------------------------------------------------------------- crisis card (fixed words from the server, shown as text)
  function crisisCard(c) {
    const box = el("section", { class: "crisis", role: "alert" });
    box.append(el("strong", { text: c.title }), el("p", { text: c.body }));
    if (c.lines.length) { const ul = el("ul"); c.lines.forEach((l) => ul.append(el("li", { text: l }))); box.append(ul); }
    if (c.link) box.append(el("a", { href: c.link, rel: "noopener noreferrer", target: "_blank", text: "More help" }));
    // the card's "Do you want me to keep talking?": the same two buttons as the quick card, sent as a chat turn
    const stay = el("div", { class: "quick-stay", role: "group", "aria-label": "Do you want me to keep talking?" });
    for (const c of chatStayChoices()) {
      const b = el("button", { type: "button", class: "btn btn-sm", text: c.label });
      b.addEventListener("click", () => {
        if (busyNow()) return;
        stay.querySelectorAll("button").forEach((x) => { x.disabled = true; });
        ask(c.text);
      });
      stay.append(b);
    }
    box.append(stay);
    return box;
  }

  // ---------------------------------------------------------------- approval cards
  function guideText(ctl, active) {
    const g = approvalGuide(ctl.tool, active);
    if (g.kind === "buttons" && ctl.hadWindow && !(active && active.open)) return { kind: "buttons", text: "The spoken window has closed. Use Approve or Reject." };
    return g;
  }
  function paintGuide(ctl, g) {
    const key = g.kind + "|" + (g.code || "") + "|" + g.text;
    if (ctl.shown === key) return;
    ctl.shown = key;
    ctl.guide.dataset.kind = g.kind;
    ctl.guide.replaceChildren(el("span", { text: g.text }));
    if (g.kind === "code" && g.code) {
      ctl.guide.append(" ", el("strong", { class: "approval-code", text: g.code }));
      if (!ctl.announcedCode) { ctl.announcedCode = true; announce("Spoken approval is open. The code words are on the approval card."); }
    }
  }
  async function guideTick() {
    const open = [...S.cards.values()].filter((c) => !c.decided && !c.health && Date.now() - c.born < GUIDE_FOR_MS);
    if (!open.length) { clearInterval(S.guideTimer); S.guideTimer = null; return; }
    if (document.hidden) return;
    const res = await api("/api/v1/approvals/active", { timeout: 5000 });
    for (const ctl of open) {
      if (ctl.decided) continue;
      const active = parseActive(res.ok ? res.data : null, ctl.id);
      if (active.open) ctl.hadWindow = true;
      paintGuide(ctl, guideText(ctl, active));
    }
  }
  function ensureGuideTimer() {
    if (!S.guideTimer) S.guideTimer = setInterval(guideTick, GUIDE_MS);
    setTimeout(guideTick, 0);
  }

  function approvalCard(a, { host, focus, chipUpdate }) {
    const health = isHealthTool(a.tool);
    const card = el("section", { class: "approval", role: "group", "aria-label": "Approval needed", "data-state": "open", "data-action-id": a.id, tabindex: "-1" });
    const head = el("header");
    const headText = el("span", { text: "Needs your approval: " + toolLabel(a.tool) });
    head.append(icon("warn"), headText, el("span", { class: "badge badge-warn", text: a.tier || "confirm" }));
    const body = el("div", { class: "body" });
    const diff = el("div", { class: "diff", role: "group", "aria-label": "What will happen" });
    for (const line of a.lines) diff.append(el("div", { class: "add", text: line }));
    for (const line of a.leftOut || []) diff.append(el("div", { class: "ctx", text: line }));
    if (!diff.children.length) diff.append(el("div", { class: "ctx", text: a.lines.length === 0 && a.detailsElsewhere ? "(details are on the Approvals page)" : "(nothing extra)" }));
    const guide = el("p", { class: "approval-guide small" });
    const row = el("div", { class: "actions-row" });
    const status = el("span", { class: "muted small", role: "status" });
    const buttons = [];
    const ctl = { id: a.id, tool: a.tool, card, guide, health, decided: false, hadWindow: false, born: Date.now(), shown: "", announcedCode: false };
    let detailed = !a.detailsElsewhere;
    let incomplete = a.incomplete === true; // some argument cannot be shown here: this card never approves
    const enable = () => buttons.forEach((b, i) => { b.disabled = i === 0 && incomplete; }); // the first button is Approve
    // a card without its arguments (made elsewhere, or redrawn after a reload): the first Approve shows them, and only
    // a second one approves. When they cannot be read, this card does not approve at all.
    const showDetails = async () => {
      const res = await api("/api/v1/approvals", { timeout: 5000 });
      const full = res.ok && Array.isArray(res.data) ? res.data.find((x) => x && x.id === a.id) : null;
      if (!full || !full.args || typeof full.args !== "object") return false;
      const lines = [...approvalLines(full.tool, full.args), ...approvalLeftOut(full.args)];
      diff.replaceChildren(...(lines.length ? lines : ["(nothing extra)"]).map((text) => el("div", { class: "add", text })));
      incomplete = approvalIncomplete(full.tool, full.args);
      return true;
    };
    const decide = async (verb) => {
      if (verb === "approve" && incomplete) return;
      if (verb === "approve" && !detailed) {
        buttons.forEach((b) => { b.disabled = true; });
        detailed = await showDetails();
        enable();
        status.textContent = incomplete ? INCOMPLETE : detailed ? "Check the details above, then press Approve again." : "The details could not be loaded. Approve this on the Approvals page.";
        announce(status.textContent);
        return;
      }
      buttons.forEach((b) => { b.disabled = true; });
      const res = await (verb === "approve" ? approve : reject)(a.id);
      if (res.ok) {
        ctl.decided = true;
        card.dataset.state = verb === "approve" ? "done" : "rejected";
        card.setAttribute("aria-label", verb === "approve" ? "Approved" : "Rejected");
        headText.textContent = (verb === "approve" ? "Approved: " : "Rejected: ") + toolLabel(a.tool); // not "Needs your approval" any more
        const sum = res.data && res.data.result && res.data.result.summary;
        status.textContent = verb === "approve" ? "Approved. " + (typeof sum === "string" ? sum.slice(0, 200) : "") : "Rejected. Nothing was done.";
        buttons.forEach((b) => b.remove());
        guide.hidden = true;
        if (chipUpdate) chipUpdate(verb === "approve" ? { state: "ok", text: typeof sum === "string" ? sum.slice(0, 200) : "approved" } : { state: "denied", text: "rejected" });
        announce(status.textContent);
        document.dispatchEvent(new CustomEvent("pa:status-refresh"));
        card.focus();
        onActivity();
      } else {
        status.textContent = decisionMessage(verb, res.status);
        enable();
      }
    };
    for (const [cls, name, label, verb] of [["btn btn-primary", "ok", "Approve", "approve"], ["btn btn-danger", "bad", "Reject", "reject"]]) {
      const b = el("button", { class: cls, type: "button" });
      b.append(icon(name), el("span", { text: label }), el("span", { class: "sr-only", text: " " + a.tool }));
      b.addEventListener("click", () => decide(verb));
      buttons.push(b);
      row.append(b);
    }
    if (incomplete) { enable(); status.textContent = INCOMPLETE; }
    row.append(status);
    body.append(el("strong", { text: WILL_DO }), el("p", { text: a.preview }));
    const forgets = forgetLine(a);
    if (forgets) body.append(forgets);
    body.append(diff, guide, row);
    card.append(head, body);
    host.append(card);
    S.cards.set(a.id, ctl);
    paintGuide(ctl, health ? approvalGuide(a.tool, null) : { kind: "checking", text: "Checking whether you can also approve by voice..." });
    if (!health) ensureGuideTimer();
    announce("Approval needed: " + a.preview);
    if (focus) card.focus();
    return ctl;
  }

  /** an approval from before a reload, with what became of it (or its buttons, if it still waits).*/
  function historyCard(a, host) {
    const out = approvalOutcome(a.status, a.summary);
    if (!out) {
      if (S.cards.has(a.id)) return; // already shown in the waiting list
      approvalCard({ id: a.id, tool: a.tool, preview: a.preview, tier: a.tier, lines: [], detailsElsewhere: true }, { host, focus: false });
      return;
    }
    const card = el("section", { class: "approval", role: "group", "aria-label": out.head, "data-state": out.state, "data-action-id": a.id });
    const head = el("header");
    head.append(icon(out.state === "done" ? "ok" : "bad"), el("span", { text: out.head + ": " + toolLabel(a.tool) }));
    const body = el("div", { class: "body" });
    body.append(el("p", { text: a.preview }), el("span", { class: "muted small", text: out.text }));
    card.append(head, body);
    host.append(card);
  }

  /** Approvals waiting in the assistant that this page did not create (for example from the voice service). */
  function syncPending(list) {
    const rows = (Array.isArray(list) ? list : []).filter((x) => x && typeof x.id === "string" && typeof x.tool === "string").slice(0, 10);
    const ids = new Set(rows.map((x) => x.id));
    for (const x of rows) {
      if (S.cards.has(x.id)) continue;
      approvalCard({ id: x.id, tool: String(x.tool).slice(0, 80), preview: clipPreview(x.preview), tier: "confirm", lines: [], detailsElsewhere: true }, { host: waitList, focus: false });
      S.cards.get(x.id).polled = true;
    }
    for (const [id, ctl] of S.cards) {
      if (ctl.polled && !ids.has(id)) { ctl.card.remove(); S.cards.delete(id); }
    }
    waitBox.hidden = !waitList.children.length;
  }
  function nextApproval() {
    const open = [...document.querySelectorAll("#conversation .approval[data-state='open']")];
    if (!open.length) { announce("No approval is waiting."); return; }
    const i = open.indexOf(document.activeElement);
    open[(i + 1) % open.length].focus();
  }

  // ---------------------------------------------------------------- one reply on the page
  function addUser(text) {
    hideEmpty();
    const n = el("div", { class: "ask-you", text });
    logEl.append(n);
    return n;
  }
  function startReply(text) {
    if (text !== null) addUser(text);
    const reply = el("div", { class: "ask-reply", role: "group", "aria-label": "Console reply" });
    const bubble = el("div", { class: "bubble" });
    const sources = el("div", { class: "sources" });
    reply.append(bubble, sources);
    logEl.append(reply);
    trim(); scrollEnd();
    return { reply, bubble, sources, model: newTurn(), shownApprovals: new Set(), errEl: null };
  }
  function render(view, fx) {
    const m = view.model;
    if (fx.includes("text")) { renderInto(view.bubble, m.text); liveSentence(m.sentences[m.sentences.length - 1]); }
    if (fx.includes("chip")) paintChips(view);
    if (fx.includes("approval")) {
      for (const a of m.approvals) {
        if (view.shownApprovals.has(a.id)) continue;
        view.shownApprovals.add(a.id);
        approvalCard(a, { host: view.reply, focus: true, chipUpdate: (patch) => { Object.assign(m.chips.get(a.id) || {}, patch); paintChips(view); } });
      }
    }
    if (fx.includes("crisis") && m.crisis && !view.crisisShown) {
      view.crisisShown = true;
      // the safety check answered after the reply above was shown (the late card says so in words too)
      if (m.crisis.late && m.text) view.reply.append(el("p", { class: "not-reviewed", text: "Not reviewed: sent before the safety check finished." }));
      view.reply.append(crisisCard(m.crisis));
    }
    if (fx.includes("status")) { if (view.slowWords) view.slowWords.textContent = m.status; else busyEl.textContent = m.status; }
    if (fx.includes("text")) unpark(view); // the answer has started: the waiting line and its Stop button go
    scrollEnd();
  }
  // A slow tool call (Project Wellbeing, a web search): the reply is parked. The assistant's acknowledgement and a Stop
  // button sit in the reply itself, the input is free for other commands, and the answer fills this reply when it comes.
  function park(view, stop) {
    if (view.slowEl) return;
    const words = el("span", { text: view.model.status });
    const b = el("button", { class: "btn btn-sm", type: "button", text: "Stop" });
    b.addEventListener("click", () => { b.disabled = true; stop(); });
    view.slowEl = el("p", { class: "muted small", role: "status" });
    view.slowEl.append(words, " ", b);
    view.slowWords = words;
    view.reply.append(view.slowEl);
    announce(view.model.status);
    scrollEnd();
  }
  function unpark(view) {
    if (!view.slowEl) return;
    view.slowEl.remove();
    view.slowEl = view.slowWords = null;
  }
  function usedPanel(messageId) {
    const d = el("details", { class: "used" });
    d.append(el("summary", { text: "What I used" }));
    const body = el("div", { class: "used-body", "aria-live": "polite" });
    d.append(body);
    let loaded = false;
    d.addEventListener("toggle", async () => {
      if (!d.open || loaded) return;
      loaded = true;
      body.replaceChildren(el("p", { class: "muted small", text: "Loading..." }));
      const res = await api(`/api/v1/messages/${messageId}/context`);
      const v = contextView(res.status, res.data);
      if (v.state === "error") loaded = false; // allow another try
      body.replaceChildren();
      if (v.summary) body.append(el("p", { class: "small", text: v.summary }));
      if (v.used.length) {
        const ul = el("ul", { class: "used-list" });
        for (const u of v.used) ul.append(el("li", { text: u.ref ? `${u.source}: ${u.ref}` : u.source }, u.id ? el("span", { class: "muted", text: ` (id ${u.id})` }) : null));
        body.append(ul);
      }
      if (v.withheld.length) {
        const ul = el("ul", { class: "used-list" });
        for (const w of v.withheld) ul.append(el("li", { text: w }));
        body.append(ul);
      }
    });
    return d;
  }
  /** Under a finished answer: Copy, and the full address of every page it links to. */
  function answerTools(reply, text) {
    if (!copyableAnswer(text)) return;
    const row = el("div", { class: "answer-tools" });
    const b = el("button", { class: "btn btn-quiet btn-sm", type: "button", "aria-label": "Copy answer" });
    b.append(icon("copy"), el("span", { class: "copy-label", text: "Copy" }));
    b.addEventListener("click", () => copyText(copyableAnswer(text), b));
    row.append(b);
    const links = answerLinks(text);
    if (links.length) {
      const d = el("details", { class: "src-links" });
      d.append(el("summary", { text: `Full source links (${links.length})` }));
      const ul = el("ul");
      for (const href of links) ul.append(el("li", {}, el("a", { href, rel: "noopener noreferrer", target: "_blank", text: href })));
      d.append(ul);
      row.append(d);
    }
    reply.append(row);
  }
  function showError(view, text, retryText) {
    view.reply.classList.add("ask-err");
    view.errEl = el("p", { class: "ask-error", role: "alert", text });
    view.reply.append(view.errEl);
    if (retryText) {
      const b = el("button", { class: "btn btn-sm", type: "button", text: "Try again" });
      b.addEventListener("click", () => {
        if (busyNow()) return;
        const before = view.reply.previousElementSibling;
        view.reply.remove();
        if (before && before.classList.contains("ask-you")) before.remove(); // ask() shows the sentence again
        ask(retryText, { fromInput: true });
      });
      view.reply.append(b);
    }
    announce(text);
  }
  function endView(view, { error, retryText, stopped }) {
    unpark(view);
    if (error) showError(view, error, retryText);
    else if (stopped) view.reply.append(el("p", { class: "muted small", text: "(stopped)" }));
    else if (!view.model.text && !view.model.chips.size && !view.reply.querySelector(".approval, .crisis")) view.bubble.textContent = "(No reply.)";
    answerTools(view.reply, view.model.text);
    if (!error && !stopped && view.model.messageId !== null) view.reply.append(usedPanel(view.model.messageId));
  }

  // ---------------------------------------------------------------- the typed turn: one /ws/chat socket per turn
  // The message box stays usable during a turn: Send is off only while there is nothing to send.
  function paintSend() { sendB.disabled = !!S.locked && !input.value.trim(); }
  function setBusy(on, text = "") {
    S.locked = on;
    paintSend();
    for (const b of document.querySelectorAll(".conv-tools button, #ask-suggest button")) b.disabled = on;
    stopB.hidden = !on;
    busyEl.hidden = !on;
    busyEl.textContent = text;
    logEl.setAttribute("aria-busy", on ? "true" : "false");
  }
  // `aside`: typed while another answer runs. It is sent at once on its own socket: the server queues an ordinary message
  // behind the running answer and answers crisis wording straight away. It never takes over the busy state.
  function ask(text, { fromInput = false, aside = false } = {}) {
    if (busyNow() && !aside) return;
    S.lastText = text;
    const view = startReply(text);
    const turn = { view, ws: null, done: false, timer: null };
    if (aside) {
      view.model.status = "Sent. Waiting for the answer before this one.";
      park(view, () => {
        const id = view.model.id;
        if (id) { try { turn.ws.send(JSON.stringify({ type: "cancel", turn_id: id })); } catch { /* socket already closed */ } }
        announce("Stopped.");
        turn.finish({ stopped: true });
      });
    } else {
      S.turn = turn;
      setBusy(true, "Console is thinking...");
    }
    turn.finish = (opts = {}) => {
      if (turn.done) return;
      turn.done = true;
      const front = S.turn === turn; // false for a parked (slow) turn: another turn may own the input by now
      if (front) S.turn = null;
      clearTimeout(turn.timer);
      try { turn.ws.close(); } catch { /* already closed */ }
      endView(view, { ...opts, retryText: opts.retry ? text : "" });
      if (front) {
        setBusy(false);
        if (fromInput && shouldRefocus()) input.focus(); // a shortcut or button keeps focus where it was, so the next one works
      }
      onActivity();
    };
    turn.timer = setTimeout(() => turn.finish({ error: "Console did not answer in time. Try again.", retry: true }), aside ? 3 * TURN_MS : TURN_MS);
    const scheme = location.protocol === "https:" ? "wss" : "ws";
    let ws;
    try { ws = new WebSocket(scheme + "://" + location.host + "/ws/chat"); } catch { turn.finish({ error: "Could not reach the assistant.", retry: true }); return; }
    turn.ws = ws;
    ws.addEventListener("open", () => ws.send(JSON.stringify({ type: "user_message", conversation_id: CONV, text, client_msg_id: crypto.randomUUID() })));
    ws.addEventListener("error", () => turn.finish({ error: "Could not reach the assistant.", retry: true }));
    ws.addEventListener("close", (ce) => {
      const why = closeReason(ce.code);
      if (why === SIGNED_OUT) { signedOut(); turn.finish({ error: why }); return; }
      if (why) { turn.finish({ error: why }); return; }
      turn.finish(view.model.text || view.model.chips.size || view.model.approvals.length ? {} : { error: "The assistant closed the connection.", retry: true });
    });
    ws.addEventListener("message", (m) => {
      let ev;
      try { ev = JSON.parse(m.data); } catch { return; }
      const fx = applyEvent(view.model, ev);
      render(view, fx);
      if (fx.includes("slow") && S.turn === turn) {
        // slow tool call: park this reply (its own Stop cancels the call) and give the input back
        park(view, () => {
          const id = view.model.id;
          if (id) { try { ws.send(JSON.stringify({ type: "cancel", turn_id: id })); } catch { /* socket already closed */ } }
          announce("Stopped.");
          turn.finish({ stopped: true });
        });
        S.turn = null;
        setBusy(false);
        if (fromInput && shouldRefocus()) input.focus();
      }
      if (fx.includes("error")) turn.finish(ev.code === "cancelled" ? { stopped: true } : { error: view.model.error + (view.model.retryable ? " You can try again." : ""), retry: view.model.retryable });
      else if (fx.includes("done")) turn.finish({});
    });
  }
  function stopTurn() {
    const t = S.turn;
    if (!t) return;
    const id = t.view.model.id;
    if (id) { try { t.ws.send(JSON.stringify({ type: "cancel", turn_id: id })); } catch { /* socket already closed */ } }
    announce("Stopped.");
    t.finish({ stopped: true });
  }

  // ---------------------------------------------------------------- a spoken turn (events arrive from the voice client)
  function voiceEvent(ev) {
    if (!ev || typeof ev !== "object") return;
    // a parked slow turn (Wellbeing, a web search): its later events arrive between other spoken turns; they go to its own
    // reply, found by turn id (tool results by their action; an error carries no id, so it goes to the only parked turn)
    const tid = typeof ev.turn_id === "string" ? ev.turn_id : ev.action && typeof ev.action.turn_id === "string" ? ev.action.turn_id : S.voiceActs.get(ev.action_id);
    const slow = tid ? S.voiceSlow.get(tid) : !S.voiceTurn && ev.type === "error" && S.voiceSlow.size === 1 ? [...S.voiceSlow.values()][0] : null;
    if (slow) {
      if (ev.action && typeof ev.action.id === "string") S.voiceActs.set(ev.action.id, slow.model.id);
      const fx = applyEvent(slow.model, ev);
      render(slow, fx);
      if (fx.includes("error") || fx.includes("done")) {
        S.voiceSlow.delete(slow.model.id);
        for (const [k, v] of S.voiceActs) if (v === slow.model.id) S.voiceActs.delete(k);
        endView(slow, ev.code === "cancelled" || slow.stopped ? { stopped: true } : fx.includes("error") ? { error: slow.model.error } : {});
      }
      return;
    }
    if (!S.voiceTurn) {
      if (ev.type !== "turn_started" && ev.type !== "text_delta" && ev.type !== "approval_required") return;
      S.voiceTurn = { view: startReply(null), done: false }; // the transcript already added the user's words
    }
    const t = S.voiceTurn, view = t.view;
    const fx = applyEvent(view.model, ev);
    render(view, fx);
    if (fx.includes("slow") && view.model.id) {
      // the spoken turn waits on a slow tool: park its reply (Stop ends the call) so the next spoken or typed command
      // gets its own reply and nothing is blocked
      S.voiceSlow.set(view.model.id, view);
      S.voiceTurn = null;
      park(view, () => { view.stopped = true; try { S.client && S.client.stopSpeaking(); } catch { /* ignored */ } announce("Stopped."); });
      return;
    }
    if (fx.includes("error") || fx.includes("done")) {
      S.voiceTurn = null;
      endView(view, fx.includes("error") ? { error: view.model.error } : {});
    }
  }

  /** The connection ended: no more events will come, so open spoken replies end here and the text box is free again. */
  function endVoiceTurns(error) {
    const views = [...S.voiceSlow.values()];
    if (S.voiceTurn) views.push(S.voiceTurn.view);
    S.voiceTurn = null;
    S.voiceSlow.clear(); S.voiceActs.clear();
    for (const view of views) endView(view, view.stopped ? { stopped: true } : { error });
  }

  // ---------------------------------------------------------------- push to talk (optional: the browser voice client)
  const noVoice = (why) => {
    micB.setAttribute("aria-disabled", "true");
    micNote.textContent = (why ? why + " " : "") + "Use the voice daemon to talk: run `pa voice` in a terminal. You can always type below.";
  };
  async function setupVoice() {
    let mod;
    try { mod = await import("/static/voice/voice-client.js"); } catch { noVoice("Voice in the browser is not installed on this page."); return; }
    const Client = mod && mod.VoiceClient;
    if (typeof Client !== "function") { noVoice("Voice in the browser is not available."); return; }
    const why = typeof Client.unsupportedReason === "function" ? Client.unsupportedReason() : "";
    if (why) { noVoice(String(why).slice(0, 200)); return; }
    micB.removeAttribute("aria-disabled");
    const V = newVoice();
    const paint = () => { const text = voiceNote(V); if (micNote.textContent !== text) micNote.textContent = text; };
    const problem = (text) => { S.down = V.down = false; V.problem = text; micB.setAttribute("aria-pressed", "false"); setLocal(null); paint(); announce(micNote.textContent); if (S.client && S.client.pttUp) S.client.pttUp(); };
    const ensure = () => {
      if (S.client) return S.client;
      const c = new Client({ conversationId: CONV, mode: "ptt" });
      c.on("transcript", (t) => {
        if (!t || typeof t.text !== "string") return;
        if (t.final && t.text.trim()) { addUser(t.text.trim().slice(0, 4000)); V.partial = ""; paint(); }
        else if (S.down) { V.partial = t.text; paint(); }
      });
      c.on("event", voiceEvent);
      c.on("state", (s) => { const st = typeof s === "string" ? s : s && s.state; if (!S.down) setLocal(st === "transcribing" || st === "speaking" || st === "thinking" ? st : null); });
      c.on("mic", (m) => { V.micOpen = !!(m && m.open); paint(); });
      c.on("output", (o) => { V.outputOk = !!(o && o.ok); paint(); });
      c.on("error", (err) => { if (!err || err.code !== "cancelled") problem(problemText(err)); });
      c.on("close", (d) => { if (d && d.lost) { if (!V.problem) problem(VOICE_LOST); endVoiceTurns(VOICE_LOST); } });
      S.client = c;
      return c;
    };
    const down = async () => {
      if (S.down) return;
      S.down = V.down = true;
      V.problem = V.partial = "";
      micB.setAttribute("aria-pressed", "true");
      paint();
      setLocal("listening");
      try { const c = ensure(); await (c.pttDown || c.startTalking || c.start).call(c); } catch (e) { console.debug("voice:", e); problem(problemText(e)); }
    };
    const up = async () => {
      if (!S.down) return;
      S.down = V.down = false;
      micB.setAttribute("aria-pressed", "false");
      paint();
      setLocal(null);
      try { const c = ensure(); await (c.pttUp || c.stopTalking || c.stop).call(c); } catch { /* ignored */ }
    };
    S.talk = { down, up };
    micB.addEventListener("pointerdown", (e) => { e.preventDefault(); down(); });
    micB.addEventListener("pointerup", up);
    micB.addEventListener("pointerleave", up);
    micB.addEventListener("pointercancel", up);
    bindHoldKeys(micB, { down, up });
  }
  micB.addEventListener("click", () => { if (micB.getAttribute("aria-disabled") === "true") announce(micNote.textContent); });

  // ---------------------------------------------------------------- the Evening button: the evening review's own API
  async function startRitual(b) {
    if (busyNow()) return;
    const view = startReply(b.label);
    const res = await api(b.post, { method: "POST" });
    if (res.status === 401) { signedOut(); endView(view, { error: SIGNED_OUT }); return; }
    if (!res.ok || !res.data || typeof res.data.say !== "string") { endView(view, { error: "Could not start the evening review." }); return; }
    renderInto(view.bubble, res.data.say);
    announce(res.data.say);
    scrollEnd();
  }

  // ---------------------------------------------------------------- an expired session (the assistant restarted): say it once
  let signedOutShown = false;
  function signedOut() {
    if (signedOutShown) return;
    signedOutShown = true;
    const p = el("p", { class: "ask-error", role: "alert", text: SIGNED_OUT });
    const b = el("button", { class: "btn btn-sm", type: "button", text: "Reload" });
    b.addEventListener("click", () => location.reload());
    p.append(" ", b);
    logEl.append(p);
    announce(SIGNED_OUT);
    scrollEnd();
  }

  // ---------------------------------------------------------------- earlier messages of this conversation
  async function loadHistory() {
    const [res, appr] = await Promise.all([
      api(`/api/v1/conversations/${encodeURIComponent(CONV)}/messages`),
      api(`/api/v1/conversations/${encodeURIComponent(CONV)}/approvals`),
    ]);
    if (res.status === 401) { signedOut(); return; }
    const rows = (res.ok && Array.isArray(res.data) ? res.data : []).filter((m) => m && (m.role === "user" || m.role === "assistant") && typeof m.content === "string").slice(-12);
    if (!rows.length) return;
    hideEmpty();
    // approvals asked for in these turns come back with their outcome (approved, denied, expired)
    const placed = attachApprovals(rows, appr.ok && Array.isArray(appr.data) ? appr.data : []);
    for (const [i, m] of rows.entries()) {
      if (m.role === "user") { logEl.append(el("div", { class: "ask-you", text: m.content.slice(0, 4000) })); continue; }
      const reply = el("div", { class: "ask-reply", role: "group", "aria-label": "Console reply" });
      const bubble = el("div", { class: "bubble" });
      renderInto(bubble, m.content.slice(0, 20000));
      reply.append(bubble);
      answerTools(reply, m.content.slice(0, 20000));
      for (const a of placed.byRow.get(i) || []) historyCard(a, reply);
      if (Number.isInteger(m.id)) reply.append(usedPanel(m.id)); // "What I used" survives a reload (fetched on open)
      logEl.append(reply);
    }
    if (placed.tail.length) {
      const reply = el("div", { class: "ask-reply", role: "group", "aria-label": "Console reply" });
      for (const a of placed.tail) historyCard(a, reply);
      if (reply.children.length) logEl.append(reply);
    }
    scrollEnd();
  }

  // ---------------------------------------------------------------- wiring
  $("ask").addEventListener("submit", (e) => {
    e.preventDefault();
    const text = input.value.trim();
    if (!text) return;
    const chk = messageCheck(text);
    if (!chk.ok) {
      // kept in the box, never cut. It is still sent: the server refuses the length but answers crisis wording in it
      limitEl.textContent = chk.warn;
      announce(chk.warn);
      ask(text, { aside: busyNow() });
      return;
    }
    input.value = "";
    limitEl.textContent = "";
    ask(text, { fromInput: true, aside: busyNow() });
    paintSend();
  });
  const limitEl = $("ask-limit");
  input.addEventListener("input", () => { paintSend(); limitEl.textContent = messageCheck(input.value).warn; });
  stopB.addEventListener("click", stopTurn);
  for (const b of PHRASE_BUTTONS) $("ph-" + b.id).addEventListener("click", () => (b.post ? startRitual(b) : ask(b.phrase)));
  for (const text of SUGGESTIONS) {
    const b = el("button", { class: "chip-btn", type: "button", text });
    b.addEventListener("click", () => ask(text, { aside: busyNow() }));
    $("ask-suggest").append(b);
  }
  const chips = $("ask-chips");
  for (const text of EXAMPLES) {
    const b = el("button", { class: "chip-btn", type: "button", text });
    b.addEventListener("click", () => { input.value = text; input.focus(); });
    chips.append(b);
  }
  // Esc and the Stop talking button also silence a reply this tab itself is speaking (voicemode.js stops the voice service)
  const quietTab = () => { try { if (S.client) S.client.stopSpeaking(); } catch { /* nothing was playing */ } };
  document.addEventListener("pa:stop-talking", quietTab);
  $("stop-talking")?.addEventListener("click", quietTab);
  document.addEventListener("keydown", (e) => {
    const ctx = { busy: busyNow(), dialogOpen: !!document.getElementById("palette")?.open };
    if (silences(e, ctx)) document.dispatchEvent(new CustomEvent("pa:stop-talking"));
    const act = shortcutAction(e, ctx);
    if (!act) return;
    if (act === "focus-input") { e.preventDefault(); input.focus(); }
    else if (act === "talk") { e.preventDefault(); if (S.talk) S.talk.down(); else announce(micNote.textContent || "Voice is not available."); }
    else if (act === "next-approval") { e.preventDefault(); nextApproval(); }
    else if (act === "evening" || act === "week") { e.preventDefault(); if (!busyNow()) { const b = PHRASE_BUTTONS.find((x) => x.id === act); if (b.post) startRitual(b); else ask(b.phrase); } }
    else if (act === "stop") { e.preventDefault(); stopTurn(); }
  });
  document.addEventListener("keyup", (e) => { if (isTalkKey(e) && S.talk) S.talk.up(); });
  window.addEventListener("blur", () => { if (S.talk) S.talk.up(); });

  window.addEventListener("pa:signed-out", signedOut);
  paintWidget();
  loadHistory();
  setupVoice();
  return { setVoice, syncPending, busy: busyNow };
}
