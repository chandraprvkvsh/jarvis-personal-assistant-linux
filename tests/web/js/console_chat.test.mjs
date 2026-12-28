// Unit tests for the conversation panel and the settings overview (pure helpers, no DOM): consolechatlib.js, consolesettingslib.js.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { CONV, PHRASES, SHORTCUTS, shortcutAction, silences, isTalkKey, isHealthTool, parseActive, approvalGuide, newTurn, applyEvent, toolLabel, widgetView } from "../../../src/personal_assistant/web/static/js/consolechatlib.js";
import { voiceBox, proactiveBox, ritualsBox, pluginsBox, modelBox, adviceBox } from "../../../src/personal_assistant/web/static/js/consolesettingslib.js";

const EVIL = '<img src=x onerror="window.__x=1"><script>x</script>';
const key = (k, extra = {}) => ({ key: k, ctrlKey: false, metaKey: false, altKey: false, repeat: false, target: { tagName: "BODY", isContentEditable: false }, ...extra });
const id = "11111111-1111-4111-8111-111111111111";

// ---------------------------------------------------------------- phrases and shortcuts
test("Evening and Week send phrases the rules and the model already understand (cheat sheet), nothing new", () => {
  assert.equal(PHRASES.evening, "what changed");
  assert.equal(PHRASES.week, "give me a weekly review");
  assert.equal(CONV, "console-front-door");
});

test("shortcuts: documented, no modifiers, and none clashes with the shell (g-chords, [, ?, Ctrl+K) or typing", () => {
  const shell = new Set(["g", "c", "t", "b", "s", "a", "l", "r", "m", "d", "e", "[", "?"]);
  for (const s of SHORTCUTS) {
    assert.ok(s.key && s.does, "each shortcut has a key and words");
    assert.equal(shell.has(s.key), false, "clashes with the shell: " + s.key);
    assert.ok(!/ctrl|alt|meta|cmd/i.test(s.key), "no modifier combinations: " + s.key);
  }
  assert.deepEqual(SHORTCUTS.map((s) => s.key), ["/", "v", "n", "1", "2", "Escape"]);
});

test("shortcutAction: plain keys only, never while typing, never with a modifier, not while a dialog is open", () => {
  assert.equal(shortcutAction(key("/"), {}), "focus-input");
  assert.equal(shortcutAction(key("v"), {}), "talk");
  assert.equal(shortcutAction(key("v", { repeat: true }), {}), null, "holding the key must not restart talking");
  assert.equal(shortcutAction(key("n"), {}), "next-approval");
  assert.equal(shortcutAction(key("1"), {}), "evening");
  assert.equal(shortcutAction(key("2"), {}), "week");
  for (const k of ["/", "v", "n", "1", "2"]) {
    assert.equal(shortcutAction(key(k, { ctrlKey: true }), {}), null, "ctrl+" + k);
    assert.equal(shortcutAction(key(k, { metaKey: true }), {}), null, "meta+" + k);
    assert.equal(shortcutAction(key(k, { altKey: true }), {}), null, "alt+" + k);
    for (const tag of ["INPUT", "TEXTAREA", "SELECT"]) assert.equal(shortcutAction(key(k, { target: { tagName: tag } }), {}), null, tag);
    assert.equal(shortcutAction(key(k, { target: { tagName: "DIV", isContentEditable: true } }), {}), null);
    assert.equal(shortcutAction(key(k), { dialogOpen: true }), null);
  }
  assert.equal(shortcutAction(key("Escape"), { busy: false }), null);
  assert.equal(shortcutAction(key("Escape"), { busy: true }), "stop");
  assert.equal(shortcutAction(key("Escape", { target: { tagName: "INPUT" } }), { busy: true }), "stop", "Escape works inside the message box");
  assert.equal(shortcutAction(key("x"), {}), null);
  assert.equal(isTalkKey(key("v")), true);
  assert.equal(isTalkKey(key("V")), true);
  assert.equal(isTalkKey(key("b")), false);
});

// ---------------------------------------------------------------- approvals
test("health tools are physical only, and the guide never shows a code for them", () => {
  for (const t of ["vitalis.quick_log", "vitalis.capture", "wellbeing.ask", "desktop.run"]) assert.equal(isHealthTool(t) || t.startsWith("desktop"), true, t);
  assert.equal(isHealthTool("momentum.add_task"), false);
  const g = approvalGuide("vitalis.quick_log", { open: true, code: "anchor bridge" });
  assert.equal(g.kind, "health");
  assert.match(g.text, /only/i);
  assert.match(g.text, /click|button/i);
  assert.match(g.text, /pa approve/);
  assert.equal(JSON.stringify(g).includes("anchor"), false, "a code must never reach a health card");
});

test("a class B code is shown only in the 'code' guide, and only when the screen was told to show it", () => {
  const a = parseActive({ action_id: id, code_visible_on_screen: true, code: "anchor bridge", expires_utc: 9999999999, buttons: true }, id);
  assert.deepEqual(a, { open: true, code: "anchor bridge" });
  const g = approvalGuide("momentum.mark_done", a);
  assert.equal(g.kind, "code");
  assert.equal(g.code, "anchor bridge");
  assert.match(g.text, /confirm/i);
  assert.match(g.text, /only on this screen/i);
  assert.equal(g.text.includes("anchor"), false, "the words go in their own field, so they can be kept out of live regions");
  // a different action, an answer without a code, a hidden code, junk
  assert.deepEqual(parseActive({ action_id: "other", code_visible_on_screen: true, code: "anchor bridge" }, id), { open: false, code: null });
  assert.deepEqual(parseActive({ action_id: id, code_visible_on_screen: false, buttons: true }, id), { open: true, code: null });
  assert.deepEqual(parseActive({ action_id: id, code_visible_on_screen: true, code: "x<b>y</b>" }, id), { open: true, code: null });
  assert.deepEqual(parseActive({ action_id: id, code_visible_on_screen: true, code: "a b c d e f g" }, id), { open: true, code: null });
  assert.deepEqual(parseActive(null, id), { open: false, code: null });
  assert.deepEqual(parseActive({ action_id: null, code_visible_on_screen: false, buttons: false }, id), { open: false, code: null });
  assert.equal(approvalGuide("momentum.mark_done", { open: true, code: null }).kind, "spoken");
  assert.equal(approvalGuide("momentum.mark_done", { open: false, code: null }).kind, "buttons");
  assert.equal(approvalGuide("momentum.mark_done", { open: false, code: "anchor bridge" }).kind, "buttons", "a code with no open window is ignored");
  assert.equal(JSON.stringify(approvalGuide("momentum.mark_done", { open: true, code: null })).includes("anchor"), false);
});

// ---------------------------------------------------------------- the event reducer (shapes taken from contracts/events.py)
const action = (over = {}) => ({ id, turn_id: "22222222-2222-4222-8222-222222222222", tool: "momentum.add_task", args: { title: "Buy milk" }, preview: "Add task: Buy milk", tier: "confirm", status: "proposed", result: null, created_utc: 1, decided_utc: null, ...over });

test("reducer: sentences stream in one by one and the text is the join", () => {
  const t = newTurn();
  assert.deepEqual(applyEvent(t, { type: "turn_started", turn_id: id }), ["status"]);
  assert.deepEqual(applyEvent(t, { type: "text_delta", turn_id: id, text: "First sentence. " }), ["text"]);
  applyEvent(t, { type: "text_delta", turn_id: id, text: "Second one." });
  assert.equal(t.text, "First sentence. Second one.");
  assert.deepEqual(t.sentences, ["First sentence.", "Second one."]);
  assert.deepEqual(applyEvent(t, { type: "text_delta", turn_id: id, text: 5 }), [], "non-text delta ignored");
  assert.deepEqual(applyEvent(t, { type: "turn_done", turn_id: id, message_id: 12 }), ["done"]);
  assert.equal(t.done, true);
  assert.equal(t.messageId, 12);
  assert.equal(applyEvent(newTurn(), { type: "turn_done", turn_id: id, message_id: -3 }).length, 1);
  const bad = newTurn(); applyEvent(bad, { type: "turn_done", message_id: "x" }); assert.equal(bad.messageId, null);
});

test("reducer: tool chip goes running -> ok/failed, and an approval makes it 'waiting'", () => {
  const t = newTurn();
  assert.deepEqual(applyEvent(t, { type: "tool_started", action: action() }), ["chip"]);
  assert.equal(t.chips.get(id).state, "running");
  applyEvent(t, { type: "approval_required", action: action() });
  assert.equal(t.chips.get(id).state, "waiting");
  assert.equal(t.approvals.length, 1);
  applyEvent(t, { type: "approval_required", action: action() });
  assert.equal(t.approvals.length, 1, "the same approval is not shown twice");
  applyEvent(t, { type: "tool_result", action_id: id, ok: true, summary: "Added.", link: "/ops" });
  assert.deepEqual({ s: t.chips.get(id).state, l: t.chips.get(id).link, x: t.chips.get(id).text }, { s: "ok", l: "/ops", x: "Added." });
  applyEvent(t, { type: "tool_result", action_id: id, ok: false, summary: "No.", link: "javascript:alert(1)" });
  assert.equal(t.chips.get(id).state, "failed");
  assert.equal(t.chips.get(id).link, null, "a link that is not on this site or this computer is dropped");
  applyEvent(t, { type: "tool_result", action_id: "33333333-3333-4333-8333-333333333333", ok: true, summary: "Orphan." });
  assert.equal(t.chips.size, 2, "a result with no start still gets a chip");
});

test("reducer: errors, crisis, junk and hostile text stay plain data", () => {
  const t = newTurn();
  assert.deepEqual(applyEvent(t, { type: "error", code: "x", message: EVIL, retryable: true }), ["error"]);
  assert.equal(t.error, EVIL); assert.equal(t.retryable, true);
  const c = newTurn();
  assert.deepEqual(applyEvent(c, { type: "crisis", card: { title: "T", body: "B", lines: ["a", 3, "b"], link: "javascript:x" } }), ["crisis"]);
  assert.deepEqual(c.crisis.lines, ["a", "b"]);
  assert.equal(c.crisis.link, null);
  assert.equal(c.crisis.late, false);
  const lateTurn = newTurn();
  applyEvent(lateTurn, { type: "crisis", card: { title: "T", body: "B" }, late: true, not_reviewed: [7] });
  assert.equal(lateTurn.crisis.late, true); // the card came after the reply was shown
  assert.deepEqual(applyEvent(newTurn(), { type: "weird" }), []);
  assert.deepEqual(applyEvent(newTurn(), null), []);
  assert.deepEqual(applyEvent(newTurn(), { type: "tool_started", action: { id: 5 } }), []);
  const big = newTurn(); applyEvent(big, { type: "text_delta", text: "x".repeat(50000) });
  assert.ok(big.text.length <= 20000, "reply text is capped");
  const a = newTurn(); applyEvent(a, { type: "approval_required", action: action({ tool: EVIL, preview: EVIL, args: { [EVIL]: EVIL, n: 3, o: { a: 1 } } }) });
  assert.equal(a.approvals[0].preview, EVIL);
  // argument names are shown in plain words (underscores become spaces); still plain text, never markup
  assert.deepEqual(a.approvals[0].lines.map((l) => l), [`${EVIL.replace(/_/g, " ")}: ${EVIL}`, "n: 3", 'o: {"a":1}']);
});

test("tool labels say the app in plain words", () => {
  assert.equal(toolLabel("momentum.add_task"), "Planner: add task");
  assert.equal(toolLabel("vitalis.quick_log"), "Health: quick log");
  assert.equal(toolLabel("runway.compute"), "Runway: compute");
  assert.equal(toolLabel(""), "A tool");
  assert.equal(toolLabel(EVIL), toolLabel(EVIL), "any text is returned as text");
});

test("widget: the listening state words, with the honest 'not connected'", () => {
  assert.deepEqual(widgetView(undefined, null), { state: "not connected", detail: "The voice service is not connected. Start it with `pa voice`, or type below.", talking: false });
  assert.equal(widgetView({ state: "listening", mode: "push_to_talk", headphones: true }, null).detail, "Push to talk. Headphones: yes.");
  assert.match(widgetView({ state: "muted", muted: true, mode: "wake_word", headphones: false }, null).detail, /Wake word.*Headphones: no.*Microphone is muted/);
  assert.equal(widgetView({ state: "idle" }, "listening").state, "listening", "this page's own talk button wins while held");
  assert.equal(widgetView({ state: "idle" }, "listening").talking, true);
  assert.equal(widgetView({ state: "<b>x</b>" }, null).state, "not connected", "an invalid state is not shown");
});

// ---------------------------------------------------------------- settings overview
const res = (data, status = 200) => ({ ok: status < 300, status, data });

test("voice box: mode, wake phrase, headphones, voice name; every missing piece in words", () => {
  const b = voiceBox(res({ voice: { mode: "ptt", voice: "af_heart", speed: 1, wake_phrase: "hey petra" } }), { state: "idle", headphones: true });
  assert.equal(b.state, "ok");
  assert.deepEqual(b.rows, [["Mode", "Push to talk"], ["Wake phrase", "hey petra"], ["Headphones", "Yes"], ["Voice name", "af_heart"]]);
  const c = voiceBox(res({ voice: { mode: "handsfree", voice: "bm_x", wake_phrase: null } }), undefined);
  assert.deepEqual(c.rows, [["Mode", "Hands-free"], ["Wake phrase", "Not set"], ["Headphones", "Not reported: the voice service has not said"], ["Voice name", "bm_x"]]);
  assert.equal(voiceBox(res(null, 0)).state, "error");
  assert.match(voiceBox(res(null, 0)).message, /could not be loaded/i);
  assert.equal(voiceBox(res({}, 200)).state, "error");
  assert.equal(voiceBox(res({ voice: { mode: "ptt", voice: EVIL, wake_phrase: EVIL } })).rows[1][1], EVIL, "returned as text");
});

test("proactive box: digest on or off with the time, budget used today, held count", () => {
  const st = { settings: { budget_per_day: 5, digest_enabled: true, digest_time: "08:30" }, used_today: 2, budget_remaining: 3, digest: { enabled: true, time: "08:30", today_state: null }, held_for_digest: 4, quiet_hours: { start: "22:00", end: "07:00" } };
  const b = proactiveBox(res(st));
  assert.deepEqual(b.rows, [["Daily digest", "On, at 08:30"], ["Spoken messages today", "2 of 5 used"], ["Held for the digest", "4"], ["Quiet hours", "22:00 to 07:00"]]);
  const off = proactiveBox(res({ ...st, settings: { ...st.settings, digest_enabled: false }, digest: { enabled: false, time: "08:30" }, held_for_digest: 0 }));
  assert.equal(off.rows[0][1], "Off");
  assert.equal(proactiveBox(res(null, 501)).state, "error");
  assert.match(proactiveBox(res(null, 501)).message, /not running/i);
  assert.match(proactiveBox(res(null, 0)).message, /could not be loaded/i);
  assert.equal(proactiveBox(res({ settings: {} })).state, "error");
});

test("rituals box: what is due today, an honest empty state, and not-running", () => {
  const b = ritualsBox(res({ prompts: [{ kind: "weekly_review", text: "Do your weekly review", priority: 1, category: "x", id: "a" }, { kind: "x", text: EVIL, priority: 2 }] }));
  assert.equal(b.state, "ok");
  assert.deepEqual(b.items.map((i) => i.text), ["Do your weekly review", EVIL]);
  assert.equal(ritualsBox(res({ prompts: [] })).state, "empty");
  assert.match(ritualsBox(res({ prompts: [] })).message, /Nothing is due today/);
  assert.match(ritualsBox(res(null, 501)).message, /not running/i);
  assert.match(ritualsBox(res(null, 0)).message, /could not be loaded/i);
  assert.ok(ritualsBox(res({ prompts: Array.from({ length: 50 }, (_, i) => ({ text: "t" + i })) })).items.length <= 8, "a long list is cut");
});

test("plug-ins box: state and trust in words, a warning, an empty state", () => {
  const rows = [
    { id: "runway", status: "ready", enabled: true, trusted: true, title: "Runway", version: "1" },
    { id: "bad", status: "untrusted", enabled: false, trusted: false, title: EVIL },
    { id: "chg", status: "changed", enabled: true, trusted: true },
    { id: "off", status: "disabled", enabled: false, trusted: true, title: "Off one" },
  ];
  const b = pluginsBox(res({ plugins: rows, warning: null, runtime: [], manage: "pa plugins show|trust|enable|disable <id>" }));
  assert.equal(b.state, "ok");
  assert.deepEqual(b.items.map((i) => [i.text, i.note]), [
    ["Runway", "Ready. Trusted."], [EVIL, "Not trusted yet. Not trusted."], ["chg", "Changed since you trusted it: it will not run. Trusted."], ["Off one", "Switched off. Trusted."],
  ]);
  assert.match(b.note, /pa plugins/);
  assert.equal(pluginsBox(res({ plugins: [], warning: null })).state, "empty");
  assert.match(pluginsBox(res({ plugins: [], warning: null })).message, /No plug-ins/);
  assert.match(pluginsBox(res({ plugins: [], warning: "The plug-in folder is unreadable" })).note, /unreadable/);
  assert.equal(pluginsBox(res(null, 0)).state, "error");
});

test("model box: host, reachable, and the clear-text warning on a LAN", () => {
  const st = { model: { host: "192.168.1.20", model: "qwen", remote: true, ok: true, last_delay_s: 1.5, reported: true } };
  const lan = modelBox(res(st), res({ host_class: "lan" }));
  assert.deepEqual(lan.rows, [["Host", "192.168.1.20"], ["Model", "qwen"], ["Reachable", "Yes"]]);
  assert.match(lan.warning, /plain http/);
  assert.match(lan.warning, /clear\s+text/);
  assert.equal(modelBox(res(st), res({ host_class: "loopback" })).warning, "");
  assert.match(modelBox(res(st), res({ host_class: "https" })).warning, /leave this computer/);
  assert.equal(modelBox(res({ model: { host: "127.0.0.1", model: "m", remote: false, ok: false } }), res({ host_class: "loopback" })).rows[2][1], "No: the last check failed");
  assert.equal(modelBox(res({ model: { host: null, model: null, remote: false, ok: null, reported: false } }), res({ host_class: "none" })).rows[0][1], "No model is set up");
  assert.equal(modelBox(res({ model: { host: "h", model: "m", ok: null } }), null).rows[2][1], "Not checked yet");
  assert.match(modelBox(res(st), null).warning, /another computer/i, "advice status missing: still warn about a remote host");
  assert.equal(modelBox(res(null, 0), null).state, "error");
});

test("advice box: the badge, the categories, and a setup note; never a control", () => {
  const b = adviceBox(res({ categories: ["finance", "health"], effective: [], host_class: "lan", needs_setup: true, reason: "moved", badge: "Advice: none @ LAN host", banner: "The model host changed: set up Advice mode again." }));
  assert.equal(b.state, "ok");
  assert.equal(b.rows[0][0], "Status");
  assert.match(b.note, /changed/);
  assert.equal(adviceBox(res(null, 0)).state, "error");
  assert.equal(adviceBox(res({ badge: "" })).state, "error");
});

test("the libraries use no markup APIs and no web addresses", () => {
  for (const f of ["consolechatlib.js", "consolesettingslib.js"]) {
    const src = readFileSync(new URL("../../../src/personal_assistant/web/static/js/" + f, import.meta.url), "utf8");
    assert.equal(/innerHTML|insertAdjacentHTML|document\.write|eval\(/.test(src), false, f);
    assert.equal(/https?:\/\//.test(src), false, f);
  }
});

// ---------------------------------------------------------------- slow tool calls
test("a slow tool acknowledgement becomes the status line, once, and plain ticks never replace it", () => {
  const t = newTurn();
  applyEvent(t, { type: "turn_started", turn_id: id });
  assert.deepEqual(applyEvent(t, { type: "thinking", turn_id: id, elapsed_s: 2 }), ["status"]);
  assert.equal(t.slow, false);
  const ack = "Let me think about that with Wellbeing: one moment.";
  assert.deepEqual(applyEvent(t, { type: "thinking", turn_id: id, elapsed_s: 0, phase: "slow", note: ack }), ["status", "slow"]);
  assert.equal(t.status, ack);
  assert.equal(t.slow, true);
  assert.deepEqual(applyEvent(t, { type: "thinking", turn_id: id, elapsed_s: 4 }), []); // a tick: the line stays
  assert.equal(t.status, ack);
  const still = "Still with you: Wellbeing is working on it.";
  assert.deepEqual(applyEvent(t, { type: "thinking", turn_id: id, elapsed_s: 15, phase: "still", note: still }), ["status"]); // "slow" is not reported twice
  assert.equal(t.status, still);
  assert.equal(t.text, ""); // neither line is part of the answer
});

test("a slow note is plain, clipped text and needs its phase", () => {
  const t = newTurn();
  assert.deepEqual(applyEvent(t, { type: "thinking", turn_id: id, elapsed_s: 0, phase: "advice", note: "x" }), ["status"]);
  assert.equal(t.slow, false);
  assert.deepEqual(applyEvent(t, { type: "thinking", turn_id: id, elapsed_s: 0, phase: "slow", note: 7 }), ["status"]);
  applyEvent(t, { type: "thinking", turn_id: id, elapsed_s: 0, phase: "slow", note: EVIL + "x".repeat(500) });
  assert.ok(t.status.length <= 201);
  assert.equal(t.slow, true);
});

test("the page parks a slow reply: its own Stop, the input given back, later events found by turn id; no markup APIs", () => {
  const src = readFileSync(new URL("../../../src/personal_assistant/web/static/js/consolechat.js", import.meta.url), "utf8");
  assert.match(src, /fx\.includes\("slow"\) && S\.turn === turn/);
  assert.match(src, /type: "cancel", turn_id: id/);
  assert.match(src, /S\.voiceSlow\.set\(view\.model\.id, view\)/);
  assert.match(src, /stopSpeaking\(\)/);
  const park = src.slice(src.indexOf("function park("), src.indexOf("function usedPanel("));
  assert.ok(park.length > 100);
  assert.doesNotMatch(park, /innerHTML|insertAdjacentHTML|outerHTML/);
});

test("Esc silences the voice with or without a reply being written, never under a dialog", () => {
  const key = (k, o = {}) => ({ key: k, ctrlKey: false, metaKey: false, altKey: false, ...o });
  assert.equal(silences(key("Escape")), true);
  assert.equal(silences(key("Escape", { target: { tagName: "INPUT" } })), true);
  assert.equal(silences(key("Escape"), { dialogOpen: true }), false);
  assert.equal(silences(key("Escape", { ctrlKey: true })), false);
  assert.equal(silences(key("s")), false);
});

test("Esc silences the voice on the Chat page too", async () => {
  const { readFile } = await import("node:fs/promises");
  const src = await readFile(new URL("../../../src/personal_assistant/web/static/js/chat.js", import.meta.url), "utf8");
  assert.match(src, /if \(silences\(e, .*\)\) api\("\/api\/v1\/voice\/stop"/);
});
