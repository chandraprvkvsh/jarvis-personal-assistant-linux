// Real-Chrome check of Console (conversation panel + Settings overview).
// Usage: node console_check_2.mjs <playwright-dir> <screenshot-dir> <port>
// Server: tests/web/browser/serve_console_one.py on 127.0.0.1:<port> (28400-28499 only). The chat socket, the voice client and
// the settings endpoints are mocked inside the page (route / routeWebSocket), so no model, voice service or owner app is touched.
import { createRequire } from "node:module";
const [, , pwDir, shotDir, portArg] = process.argv;
const port = Number(portArg);
if (!(port >= 28400 && port <= 28499)) { console.error("port must be in 28400-28499"); process.exit(2); }
const require = createRequire(pwDir.replace(/\/?$/, "/"));
const { chromium } = require("playwright");
const base = `http://127.0.0.1:${port}`;
const fail = [];
const check = (ok, msg) => { if (!ok) { fail.push(msg); console.error("FAIL: " + msg); } };
const b = await chromium.launch({ channel: "chrome", headless: true });
const ctx = await b.newContext({ viewport: { width: 1100, height: 900 }, colorScheme: "light" });
const p = await ctx.newPage();
const errors = [], external = [];
p.on("pageerror", (e) => errors.push(e.message));
p.on("dialog", (d) => { fail.push("dialog: " + d.message()); d.dismiss(); });
await ctx.route("**/*", (route) => { const u = route.request.url; if (!u.startsWith(base + "/") && !u.startsWith(`ws://127.0.0.1:${port}/`) && !u.startsWith("data:")) { external.push(u); return route.abort; } return route.continue; });
const shot = (n) => p.screenshot({ path, fullPage, true }).catch( => {});
const textOf = (sel) => p.textContent(sel).then((t) => (t || "").replace(/\s+/g, " ").trim);
const EVIL = '<img src=x onerror="window.__x=1"><script>window.__x=1</script>';
const U = (n) => `00000000-0000-4000-8000-${String(n).padStart(12, "0")}`;
const ACT = U(1), TURN = U(9);
const action = (over = {}) => ({ id: ACT, turn_id: TURN, tool: "momentum.mark_done", args: { task: "Send invoice" }, preview: "Mark done: Send invoice", tier: "confirm", status: "proposed", result: null, created_utc: 1, decided_utc: null, ...over });
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const deferred =  => { let resolve; const promise = new Promise((r) => { resolve = r; }); return { promise, resolve }; };

// ---- mocks -----------------------------------------------------------------------------------------------------
const sent = [], cancels = [], approvalCalls = [];
let activeAnswer = { action_id: null, code_visible_on_screen: false, expires_utc: null, buttons: false };
let activeHits = 0;
let gate = deferred;
let pending = [];
const history = [{ role: "user", content: "earlier question" }, { role: "assistant", content: "earlier **answer**" }];
const SCEN = {
  async plain(ws) { ws.send(JSON.stringify({ type: "turn_started", turn_id: TURN })); ws.send(JSON.stringify({ type: "text_delta", turn_id: TURN, text: "All good. " })); ws.send(JSON.stringify({ type: "turn_done", turn_id: TURN, message_id: 5 })); },
  async stream(ws) {
    ws.send(JSON.stringify({ type: "turn_started", turn_id: TURN }));
    ws.send(JSON.stringify({ type: "thinking", turn_id: TURN, elapsed_s: 1, queued: false }));
    ws.send(JSON.stringify({ type: "text_delta", turn_id: TURN, text: "First sentence. " }));
    await gate.promise;
    ws.send(JSON.stringify({ type: "tool_started", action: action({ tool: "momentum.add_task", id: U(2) }) }));
    ws.send(JSON.stringify({ type: "text_delta", turn_id: TURN, text: "Second sentence." }));
    await gate.promise;
    ws.send(JSON.stringify({ type: "tool_result", action_id: U(2), ok: true, summary: "Task added.", link: "/ops" }));
    ws.send(JSON.stringify({ type: "turn_done", turn_id: TURN, message_id: 6 }));
  },
  async approve(ws) {
    ws.send(JSON.stringify({ type: "turn_started", turn_id: TURN }));
    ws.send(JSON.stringify({ type: "text_delta", turn_id: TURN, text: "I need your OK. " }));
    ws.send(JSON.stringify({ type: "tool_started", action: action }));
    ws.send(JSON.stringify({ type: "approval_required", action: action }));
    ws.send(JSON.stringify({ type: "turn_done", turn_id: TURN, message_id: 7 }));
  },
  async health(ws) {
    ws.send(JSON.stringify({ type: "turn_started", turn_id: TURN }));
    ws.send(JSON.stringify({ type: "approval_required", action: action({ id: U(3), tool: "vitalis.quick_log", args: { text: "slept 6h" }, preview: "Log to health: slept 6h" }) }));
    ws.send(JSON.stringify({ type: "turn_done", turn_id: TURN, message_id: 8 }));
  },
  async evil(ws) {
    ws.send(JSON.stringify({ type: "turn_started", turn_id: TURN }));
    ws.send(JSON.stringify({ type: "text_delta", turn_id: TURN, text: EVIL + " " }));
    ws.send(JSON.stringify({ type: "tool_started", action: action({ id: U(4), tool: "momentum.add_task" }) }));
    ws.send(JSON.stringify({ type: "tool_result", action_id: U(4), ok: false, summary: EVIL, link: "javascript:window.__x=1" }));
    ws.send(JSON.stringify({ type: "approval_required", action: action({ id: U(5), tool: "plug." + EVIL, args: { [EVIL]: EVIL }, preview: EVIL }) }));
    ws.send(JSON.stringify({ type: "crisis", card: { title: EVIL, body: EVIL, lines: [EVIL], link: "javascript:window.__x=1" } }));
    ws.send(JSON.stringify({ type: "error", code: "x", message: EVIL, retryable: false }));
  },
  async boom(ws) { ws.send(JSON.stringify({ type: "turn_started", turn_id: TURN })); ws.send(JSON.stringify({ type: "error", code: "model_down", message: "The model did not answer.", retryable: true })); },
  async hang(ws) { ws.send(JSON.stringify({ type: "turn_started", turn_id: TURN })); ws.send(JSON.stringify({ type: "text_delta", turn_id: TURN, text: "Working on it. " })); },
  async drop(ws) { ws.close({ code: 1011, reason: "x" }); },
};
let wsMode = "mock";
await p.routeWebSocket(/\/ws\/chat$/, (ws) => {
  if (wsMode === "refuse") { ws.close({ code: 1008, reason: "no" }); return; }
  ws.onMessage(async (raw) => {
    const m = JSON.parse(String(raw));
    if (m.type === "cancel") { cancels.push(m); return; }
    sent.push(m);
    const name = (m.text.match(/^(plain|stream|approve|health|evil|boom|hang|drop|card)\b/) || [])[1] || "plain";
    await SCEN[name](ws, m);
  });
});
const json = (data, status = 200) => ({ status, contentType: "application/json", body: JSON.stringify(data) });
const SETTINGS = { voice: { mode: "ptt", voice: "af_heart", speed: 1, wake_phrase: "hey petra" }, kill_switch: false };
const PROACTIVE = { settings: { budget_per_day: 5, digest_enabled: true, digest_time: "08:30" }, quiet_hours: { start: "22:00", end: "07:00" }, used_today: 2, budget_remaining: 3, digest: { enabled: true, time: "08:30", today_state: null }, held_for_digest: 1, rituals_bound: true };
const RITUALS = { prompts: [{ kind: "weekly_review", text: "Do your weekly review", priority: 1, category: "x", id: "a" }, { kind: "x", text: EVIL, priority: 2, category: "y", id: "b" }] };
const PLUGINS = { plugins: [{ id: "runway", status: "ready", enabled: true, trusted: true, title: "Runway", version: "1" }, { id: "evil", status: "untrusted", enabled: false, trusted: false, title: EVIL }], warning: null, runtime: [], manage: "pa plugins show|trust|enable|disable <id>" };
const ADVICE = { categories: ["finance"], effective: [], host_class: "lan", needs_setup: false, reason: "ok", badge: "Advice: finance @ LAN host", banner: "" };
const STATUS =  => ({ model: { host: "192.168.1.20", model: "qwen-" + EVIL, remote: true, ok: true, last_delay_s: 1.2, reported: true }, kill_switch: false, pending, voice: { mode: "ptt" }, fake: true, generated_utc: 1 });
const mocks = { settings:  => json(SETTINGS), proactive:  => json(PROACTIVE), rituals:  => json(RITUALS), plugins:  => json(PLUGINS), advice:  => json(ADVICE), status:  => json(STATUS) };
const hits = { settings: 0, proactive: 0, rituals: 0, plugins: 0, advice: 0 };
async function install(page) {
  await page.route("**/api/v1/settings", (r) => { hits.settings++; r.fulfill(mocks.settings()); });
  await page.route("**/api/v1/proactive/status", (r) => { hits.proactive++; r.fulfill(mocks.proactive()); });
  await page.route("**/api/v1/rituals/due", (r) => { hits.rituals++; r.fulfill(mocks.rituals()); });
  await page.route("**/api/v1/plugins", (r) => { hits.plugins++; r.fulfill(mocks.plugins()); });
  await page.route("**/api/v1/advice/status", (r) => { hits.advice++; r.fulfill(mocks.advice()); });
  await page.route("**/ui/status", (r) => r.fulfill(mocks.status()));
  await page.route("**/api/v1/approvals/active", (r) => { activeHits++; r.fulfill({ ...json(activeAnswer), headers: { "cache-control": "no-store" } }); });
  await page.route(/\/api\/v1\/approvals\/[^/]+\/(approve|reject)$/, (r) => { const u = r.request().url().split("/"); approvalCalls.push({ id: u.at(-2), verb: u.at(-1), method: r.request().method(), csrf: !!r.request().headers()["x-csrf-token"] }); r.fulfill(json({ ok: true, result: { summary: "Marked done." } })); });
  await page.route("**/api/v1/conversations/console-front-door/messages", (r) => r.fulfill(json(history)));
  await page.route(/\/api\/v1\/messages\/\d+\/context$/, (r) => r.fulfill(json({ message_id: 1, used: [{ cid: "c1", source: "momentum", ref: "task:12", category: "general" }], withheld: {}, owner_view: "I used: 1 task." })));
  await page.route("**/static/voice/voice-client.js", (r) => r.fulfill({ contentType: "text/javascript", body: `
export class VoiceClient extends EventTarget {
  static unsupportedReason() { return window.__voiceUnsupported || ""; }
  static isSupported() { return !VoiceClient.unsupportedReason(); }
  constructor(o) { super(); window.__voice = this; this.calls = []; this.opts = o; }
  on(name, fn) { this.addEventListener(name, (e) => fn(e.detail)); return this; }
  async pttDown() { this.calls.push("down"); this.emit("mic", { open: true, sending: true }); }
  pttUp() { this.calls.push("up"); this.emit("mic", { open: false, sending: false }); }
  emit(name, detail) { this.dispatchEvent(new CustomEvent(name, { detail })); }
}` }));
}
await install(p);
const ready = async () => { await p.goto(base + "/console"); await p.waitForSelector('.tile[data-id="planner"]'); await p.waitForSelector('#today-body[aria-busy="false"]'); await p.waitForSelector('#set-model-body:not([aria-busy="true"])'); };
const send = async (text) => { await p.fill("#ask-input", text); await p.keyboard.press("Enter"); };
const idle = () => p.waitForFunction(() => !document.getElementById("ask-send").disabled, null, { timeout: 15000 });
const lastReply = () => p.locator("#ask-log .ask-reply").last();

await ready();

// 1. layout: conversation first; empty state and history; focus order starts in the conversation
check((await p.locator("#console h2").first().textContent()).trim().length > 0 && (await p.locator("#console h2").first().getAttribute("id")) === "conv-h", "conversation is the first panel");
await p.waitForSelector("#ask-log .ask-you");
check(/earlier question/.test(await textOf("#ask-log")) && /earlier answer/.test(await textOf("#ask-log")), "earlier messages shown: " + await textOf("#ask-log"));
check(await p.locator("#conv-empty").isHidden(), "empty note hidden once there is history");
check((await p.locator("#ask-log strong").first().textContent()) === "answer", "history rendered with the safe markdown renderer");
await shot("1-first-view");

// 1b. empty history -> plain-words empty state
await p.route("**/api/v1/conversations/console-front-door/messages", (r) => r.fulfill(json([])));
await ready();
check(await p.locator("#conv-empty").isVisible() && /No messages yet/.test(await textOf("#conv-empty")), "empty state: " + await textOf("#conv-empty"));
await p.route("**/api/v1/conversations/console-front-door/messages", (r) => r.fulfill(json(null, 500)));
await ready();
check(await p.locator("#conv-empty").isVisible(), "history failure falls back to the empty state, quietly");
await p.unroute("**/api/v1/conversations/console-front-door/messages");
await p.route("**/api/v1/conversations/console-front-door/messages", (r) => r.fulfill(json([])));

// 2. streaming: sentence by sentence, chips, status, live region gets each sentence once
await send("stream please");
await p.waitForFunction(() => /First sentence\./.test(document.querySelector("#ask-log .ask-reply:last-child .bubble")?.textContent || ""));
check(!/Second sentence/.test(await textOf("#ask-log .ask-reply:last-child .bubble")), "second sentence arrived before it was sent");
check((await p.locator("#ask-send").isDisabled()) && (await p.locator("#ask-stop").isVisible()), "busy: Send disabled, Stop shown");
check((await p.getAttribute("#ask-log", "aria-busy")) === "true", "log aria-busy while streaming");
gate.resolve(); gate = deferred();
await p.waitForSelector('#ask-log .ask-reply:last-child .src[data-state="running"]');
check(/Planner: add task/.test(await textOf("#ask-log .ask-reply:last-child .src")), "running chip text: " + await textOf("#ask-log .ask-reply:last-child .src"));
await p.waitForFunction(() => /Second sentence\./.test(document.querySelector("#ask-log .ask-reply:last-child .bubble").textContent));
const live1 = await p.locator("#conv-live p").allTextContents();
check(live1.includes("First sentence.") && live1.includes("Second sentence."), "live region sentences: " + JSON.stringify(live1));
check(new Set(live1).size === live1.length, "a sentence was announced twice");
gate.resolve(); gate = deferred();
await p.waitForSelector('#ask-log .ask-reply:last-child .src[data-state="ok"]');
const okChip = p.locator("#ask-log .ask-reply:last-child .src").first();
check(/Task added\./.test(await okChip.textContent()) && (await okChip.evaluate((n) => n.tagName)) === "A" && (await okChip.getAttribute("href")) === "/ops", "ok chip is a link to /ops");
await idle();
check(await p.locator("#ask-stop").isHidden() && (await p.getAttribute("#ask-log", "aria-busy")) === "false", "idle again");
check(await p.evaluate(() => document.activeElement.id === "ask-input"), "focus returns to the message box when the reply ends");
await p.waitForSelector("#ask-log .ask-reply:last-child details.used");
await shot("2-streamed");

// 3. approval card inline: focus moves to it, polite announcement, Approve/Reject, physical hint when no spoken window
activeAnswer = { action_id: null, code_visible_on_screen: false, expires_utc: null, buttons: false };
await send("approve this");
await p.waitForSelector("#ask-log .approval");
check(await p.evaluate(() => document.activeElement.classList.contains("approval")), "focus did not move to the approval card: " + await p.evaluate(() => document.activeElement.outerHTML.slice(0, 80)));
check((await p.getAttribute("#ask-log .approval", "tabindex")) === "-1", "card is focusable programmatically only");
await p.waitForFunction(() => /Approval needed/.test(document.getElementById("console-live").textContent), null, { timeout: 3000 }).catch(() => {});
check(/Approval needed/.test(await textOf("#console-live")), "polite announcement: " + await textOf("#console-live"));
check((await p.getAttribute("#console-live", "aria-live")) === "polite", "live region is polite");
check(await p.locator("#ask-log .approval").getByRole("button", { name: /^Approve/ }).isVisible() && await p.locator("#ask-log .approval").getByRole("button", { name: /^Reject/ }).isVisible(), "Approve and Reject buttons");
await p.waitForSelector('#ask-log .approval .approval-guide[data-kind="buttons"]');
check(/No spoken approval is open/.test(await textOf("#ask-log .approval .approval-guide")), "buttons-only hint: " + await textOf("#ask-log .approval .approval-guide"));
check(await p.locator("#ask-log .approval .approval-code").count() === 0, "a code is shown without a spoken window");
check(await p.locator('#ask-log .src[data-state="waiting"]').count() === 1, "chip says waiting for approval");
check(await p.locator("#ask-send").isEnabled(), "a waiting approval must not block the message box");
await shot("3-approval-buttons");

// 4. class B: the code shows only on the card, never in a live region or the log text outside the card
activeAnswer = { action_id: ACT, code_visible_on_screen: true, code: "anchor bridge", expires_utc: 9999999999, buttons: true };
await p.waitForSelector("#ask-log .approval .approval-code", { timeout: 8000 });
check((await textOf("#ask-log .approval .approval-code")) === "anchor bridge", "code words");
check(/Say .?confirm.? and then/.test(await textOf("#ask-log .approval .approval-guide")) && /only on this screen/.test(await textOf("#ask-log .approval .approval-guide")), "class B line: " + await textOf("#ask-log .approval .approval-guide"));
check(!/anchor|bridge/.test(await textOf("#console-live") + await textOf("#conv-live")), "the code reached a live region");
check(await p.evaluate(() => !JSON.stringify({ ...localStorage }).includes("anchor") && !JSON.stringify({ ...sessionStorage }).includes("anchor")), "the code was stored");
check(await p.evaluate(() => { for (let n = document.querySelector(".approval-code"); n; n = n.parentElement) { const v = n.getAttribute("aria-live"); if (v && v !== "off") return false; if (n.getAttribute("role") === "status" || n.getAttribute("role") === "alert") return false; } return true; }), "the code sits inside a live region");
await shot("4-approval-code");
// the window closes: the code goes away and the page says so
activeAnswer = { action_id: null, code_visible_on_screen: false, expires_utc: null, buttons: false };
await p.waitForFunction(() => !document.querySelector(".approval .approval-code"), null, { timeout: 8000 });
check(/closed|No spoken approval/.test(await textOf("#ask-log .approval .approval-guide")), "guide after the window closes: " + await textOf("#ask-log .approval .approval-guide"));
// approve: existing endpoint, CSRF header, card shows the result, focus stays on the card
await p.locator("#ask-log .approval").getByRole("button", { name: /^Approve/ }).click();
await p.waitForSelector('#ask-log .approval[data-state="done"]');
check(approvalCalls.length === 1 && approvalCalls[0].id === ACT && approvalCalls[0].verb === "approve" && approvalCalls[0].method === "POST" && approvalCalls[0].csrf, "approve call: " + JSON.stringify(approvalCalls));
check(/Approved\. Marked done\./.test(await textOf("#ask-log .approval")), "approved text: " + await textOf("#ask-log .approval"));
check(await p.locator("#ask-log .approval button").count() === 0, "buttons removed after the decision");
check(await p.evaluate(() => document.activeElement.classList.contains("approval")), "focus kept on the decided card");
await p.waitForFunction(() => /Approved/.test(document.getElementById("console-live").textContent), null, { timeout: 3000 }).catch(() => {});
check(/Approved/.test(await textOf("#console-live")), "decision announced");
await idle();

// 4b. deny
activeHits = 0;
await send("approve again");
await p.waitForSelector("#ask-log .ask-reply:last-child .approval");
await p.locator("#ask-log .ask-reply:last-child .approval").getByRole("button", { name: /^Reject/ }).click();
await p.waitForSelector('#ask-log .ask-reply:last-child .approval[data-state="rejected"]');
check(approvalCalls.at(-1).verb === "reject" && /Rejected\. Nothing was done\./.test(await textOf("#ask-log .ask-reply:last-child .approval")), "deny: " + JSON.stringify(approvalCalls.at(-1)));
await idle();

// 5. health approvals are physical only, with a clear note, and the server is never asked for a code
activeHits = 0;
activeAnswer = { action_id: U(3), code_visible_on_screen: true, code: "should never show", expires_utc: 9999999999, buttons: true };
await send("health log");
const HC = `#ask-log .approval[data-action-id="${U(3)}"]`;
await p.waitForSelector(HC + ' .approval-guide[data-kind="health"]');
check(/can only be approved with a click/.test(await textOf(HC + " .approval-guide")) && /pa approve/.test(await textOf(HC + " .approval-guide")), "health note: " + await textOf(HC + " .approval-guide"));
await wait(2600);
const cardsDump = await p.evaluate(() => [...document.querySelectorAll(".approval")].map((c) => c.dataset.actionId.slice(-2) + "/" + c.dataset.state + "/" + c.querySelector(".approval-guide")?.textContent.slice(0, 40)).join(" | "));
// (the shell's own approval banner, outside #conversation, polls the same endpoint and may show a code: that is not this panel)
check(!/should never show/.test(await p.evaluate(() => document.getElementById("conversation").innerText)), "a health card showed a code: " + cardsDump);
await shot("5-health");
await p.locator(HC).getByRole("button", { name: /^Reject/ }).click();
await idle();
activeAnswer = { action_id: null, code_visible_on_screen: false, expires_utc: null, buttons: false };

// 6. Evening and Week send exactly the existing phrases
sent.length = 0;
await p.click("#ph-evening"); await idle();
await p.click("#ph-week"); await idle();
check(JSON.stringify(sent.map((m) => m.text)) === JSON.stringify(["what changed", "give me a weekly review"]), "phrases sent: " + JSON.stringify(sent.map((m) => m.text)));
check(sent.every((m) => m.type === "user_message" && m.conversation_id === "console-front-door" && /^[0-9a-f-]{36}$/.test(m.client_msg_id)), "frame shape: " + JSON.stringify(sent[0]));
check(/what changed/.test(await textOf("#ask-log")), "the sentence appears as the owner's message");
await p.fill("#ask-input", "half-typed text");
await p.click("#ph-evening"); await idle();
check((await p.inputValue("#ask-input")) === "half-typed text", "a shortcut button must not eat what is being typed");

// 7. keyboard shortcuts
await p.fill("#ask-input", "");
await p.locator("body").click({ position: { x: 1, y: 1 } });
await p.keyboard.press("/");
check(await p.evaluate(() => document.activeElement.id === "ask-input"), "/ focuses the message box");
await p.keyboard.type("1 and 2 and v and n");
check((await p.inputValue("#ask-input")) === "1 and 2 and v and n" && sent.length === 3, "typing shortcut keys in the box must only type: " + sent.length + " / " + await p.inputValue("#ask-input"));
await p.fill("#ask-input", "");
await p.locator("body").click({ position: { x: 1, y: 1 } });
sent.length = 0;
await p.keyboard.press("1"); await idle();
await p.keyboard.press("2"); await idle();
check(JSON.stringify(sent.map((m) => m.text)) === JSON.stringify(["what changed", "give me a weekly review"]), "1 and 2 send Evening and Week: " + JSON.stringify(sent.map((m) => m.text)));
await p.keyboard.press("Control+1");
await p.waitForTimeout(200);
check(sent.length === 2, "Ctrl+1 must stay with the browser");
// Escape stops a running reply and sends a cancel frame
cancels.length = 0;
await send("hang on");
await p.waitForFunction(() => /Working on it/.test(document.querySelector("#ask-log .ask-reply:last-child .bubble")?.textContent || ""));
await p.keyboard.press("Escape");
await idle();
check(cancels.length === 1 && cancels[0].turn_id === TURN, "cancel frame: " + JSON.stringify(cancels));
check(/stopped/i.test(await textOf("#ask-log .ask-reply:last-child")), "stopped note");
// Stop button does the same
await send("hang again");
await p.waitForSelector("#ask-stop:not([hidden])");
await p.click("#ask-stop"); await idle();
check(cancels.length === 2, "Stop button sends cancel");
// n jumps to a waiting approval
await send("approve once more");
await p.waitForSelector("#ask-log .ask-reply:last-child .approval");
await p.locator("#ask-input").focus();
await p.locator("body").click({ position: { x: 1, y: 1 } });
await p.keyboard.press("n");
check(await p.evaluate(() => document.activeElement.classList.contains("approval")), "n goes to the waiting approval");
await p.locator("#ask-log .ask-reply:last-child .approval").getByRole("button", { name: /^Reject/ }).click();
await idle();
// shortcuts are written on the page
await p.locator("#shortcuts summary").click();
const kbds = await p.locator("#shortcuts kbd").allTextContents();
check(JSON.stringify(kbds) === JSON.stringify(["/", "v", "n", "1", "2", "Escape"]), "documented shortcuts: " + JSON.stringify(kbds));
await shot("7-shortcuts");

// 8. errors in plain words
await send("boom now");
await p.waitForSelector("#ask-log .ask-err");
check(/The model did not answer\. You can try again\./.test(await textOf("#ask-log .ask-err")), "retryable error: " + await textOf("#ask-log .ask-err"));
sent.length = 0;
await p.locator("#ask-log .ask-err").getByRole("button", { name: "Try again" }).click();
await p.waitForFunction(() => document.querySelectorAll("#ask-log .ask-err").length >= 1 && !document.getElementById("ask-send").disabled);
check(sent.length === 1 && /^boom now/.test(sent[0].text), "Try again re-sends the same sentence: " + JSON.stringify(sent.map((m) => m.text)));
await send("drop connection");
await p.waitForFunction(() => /connection|reach/i.test(document.querySelector("#ask-log .ask-reply:last-child")?.textContent || ""));
check(/closed the connection|Could not reach/.test(await textOf("#ask-log .ask-reply:last-child")), "dropped connection text: " + await textOf("#ask-log .ask-reply:last-child"));
wsMode = "refuse";
await send("plain after refuse");
await p.waitForFunction(() => /connection|reach/i.test(document.querySelector("#ask-log .ask-reply:last-child")?.textContent || ""));
await idle();
wsMode = "mock";
await shot("8-errors");

// 9. XSS: every field of the conversation stays text
await send("evil words");
await p.waitForSelector("#ask-log .ask-reply:last-child .crisis");
await idle();
check(await p.evaluate(() => window.__x === undefined), "model text ran as markup");
check(await p.locator("#ask-log .ask-reply:last-child img, #ask-log .ask-reply:last-child script").count() === 0, "an element was created from model text");
check((await textOf("#ask-log .ask-reply:last-child")).includes("<img src=x"), "hostile text should be visible as text");
check(await p.locator("#ask-log .ask-reply:last-child a[href^='javascript']").count() === 0, "javascript: link kept");
await shot("9-xss-conversation");

// 10. voice: unsupported -> says to use the voice daemon; supported -> hold to talk drives the client; events feed the same panel
await p.addInitScript(() => { window.__voiceUnsupported = "no mic here"; });
await ready();
await p.waitForFunction(() => /voice daemon/i.test(document.getElementById("mic-note").textContent));
check(/pa voice/.test(await textOf("#mic-note")), "unsupported note: " + await textOf("#mic-note"));
check((await p.getAttribute("#mic", "aria-disabled")) === "true", "mic is marked unavailable, not silently dead");
await p.route("**/static/voice/voice-client.js", (r) => r.fulfill({ status: 404, body: "" }));
await p.reload(); await p.waitForSelector('#today-body[aria-busy="false"]');
await p.waitForFunction(() => /voice daemon/i.test(document.getElementById("mic-note").textContent));
check(true, "missing voice module handled");
await p.unroute("**/static/voice/voice-client.js");
await install(p);
await p.addInitScript(() => { window.__voiceUnsupported = ""; });
await ready();
await p.waitForFunction(() => document.getElementById("mic").getAttribute("aria-disabled") !== "true");
const mic = p.locator("#mic");
await mic.dispatchEvent("pointerdown");
await p.waitForFunction(() => window.__voice && window.__voice.calls.includes("down"));
check((await mic.getAttribute("aria-pressed")) === "true", "pressed while held");
check((await textOf("#voice-state")) === "Voice: listening", "widget follows the button: " + await textOf("#voice-state"));
check(/Listening/.test(await textOf("#mic-note")), "mic note while listening");
await shot("10-listening");
await mic.dispatchEvent("pointerup");
await p.waitForFunction(() => window.__voice.calls.includes("up"));
check((await mic.getAttribute("aria-pressed")) === "false", "released");
await p.evaluate(() => { const v = window.__voice; v.emit("transcript", { final: true, text: "what is on today" }); v.emit("event", { type: "turn_started", turn_id: "00000000-0000-4000-8000-000000000009" }); v.emit("event", { type: "text_delta", turn_id: "00000000-0000-4000-8000-000000000009", text: "Two tasks today. " }); v.emit("event", { type: "turn_done", turn_id: "00000000-0000-4000-8000-000000000009", message_id: 21 }); });
await p.waitForFunction(() => /Two tasks today\./.test(document.querySelector("#ask-log .ask-reply:last-child .bubble")?.textContent || ""));
check(/what is on today/.test(await textOf("#ask-log .ask-you:nth-last-child(2)")) || /what is on today/.test(await textOf("#ask-log")), "spoken words shown as the owner's message");
await p.evaluate(() => { document.getElementById("ask-input").blur(); document.body.focus(); });
await p.keyboard.down("v");
await p.waitForFunction(() => window.__voice.calls.filter((c) => c === "down").length === 2);
await p.keyboard.up("v");
await p.waitForFunction(() => window.__voice.calls.filter((c) => c === "up").length === 2);
check(true, "v held talks");
await p.evaluate(() => window.__voice.emit("error", { code: "permission_denied", message: "Microphone permission was denied." }));
await p.waitForFunction(() => /permission was denied/i.test(document.getElementById("mic-note").textContent));
check(/Voice problem/.test(await textOf("#mic-note")), "voice errors in words: " + await textOf("#mic-note"));
await p.evaluate(() => window.__voice.emit("event", { type: "approval_required", action: { id: "00000000-0000-4000-8000-0000000000aa", turn_id: "00000000-0000-4000-8000-000000000009", tool: "momentum.add_task", args: {}, preview: "Add task: x", tier: "confirm", status: "proposed", created_utc: 1 } }));
await p.waitForSelector('#ask-log .approval[data-action-id="00000000-0000-4000-8000-0000000000aa"]');
check(true, "an approval from a spoken turn shows as a card");
await p.locator('#ask-log .approval[data-action-id="00000000-0000-4000-8000-0000000000aa"]').getByRole("button", { name: /^Reject/ }).click();

// 11. the voice widget from the real `voice` object of the overview
await p.unroute("**/api/v1/console/overview").catch(() => {});
await p.route("**/api/v1/console/overview", async (r) => { const res = await r.fetch(); const j = await res.json(); j.voice = { state: "speaking", mode: "wake_word", headphones: true, muted: false }; r.fulfill({ response: res, json: j }); });
await p.addInitScript(() => { window.__voiceUnsupported = "x"; });
await ready();
await p.waitForFunction(() => document.getElementById("voice-state").textContent === "Voice: speaking", null, { timeout: 8000 });
check(/Wake word\. Headphones: yes\./.test(await textOf("#voice-detail")), "voice detail: " + await textOf("#voice-detail"));
check((await textOf("#set-voice-body")).includes("Yes"), "headphones row in the voice box: " + await textOf("#set-voice-body"));
await shot("11-voice-widget");
await p.unroute("**/api/v1/console/overview");

// 12. Settings overview: values, links, read-only, XSS
check(/Push to talk/.test(await textOf("#set-voice-body")) && /hey petra/.test(await textOf("#set-voice-body")) && /af_heart/.test(await textOf("#set-voice-body")), "voice box: " + await textOf("#set-voice-body"));
check(/On, at 08:30/.test(await textOf("#set-proactive-body")) && /2 of 5 used/.test(await textOf("#set-proactive-body")), "proactive box: " + await textOf("#set-proactive-body"));
check(/Do your weekly review/.test(await textOf("#set-rituals-body")) && (await textOf("#set-rituals-body")).includes("<img src=x"), "rituals box: " + await textOf("#set-rituals-body"));
check(/Runway/.test(await textOf("#set-plugins-body")) && /Ready\. Trusted\./.test(await textOf("#set-plugins-body")) && /Not trusted yet\./.test(await textOf("#set-plugins-body")) && (await textOf("#set-plugins-body")).includes("<img src=x"), "plug-ins box: " + await textOf("#set-plugins-body"));
check(/192\.168\.1\.20/.test(await textOf("#set-model-body")) && /Reachable.*Yes/.test(await textOf("#set-model-body")) && /plain http/.test(await textOf("#set-model-body")) && /clear text/.test(await textOf("#set-model-body")), "model box: " + await textOf("#set-model-body"));
check(await p.locator("#set-model-body .set-warning").count() === 1, "the clear-text warning is its own element");
check(/Advice: finance @ LAN host/.test(await textOf("#set-advice-body")), "advice box: " + await textOf("#set-advice-body"));
check(await p.evaluate(() => window.__x === undefined) && await p.locator("#settings-overview img, #settings-overview script").count() === 0, "settings text ran as markup");
const hrefs = await p.locator("#settings-overview a.set-link").evaluateAll((n) => n.map((a) => a.getAttribute("href")));
check(JSON.stringify(hrefs.sort()) === JSON.stringify(["/settings#ann-h", "/settings#model-h", "/settings#voice-h", "/settings/advice"].sort()), "links: " + hrefs);
check(await p.locator("#settings-overview input, #settings-overview select, #settings-overview textarea, #settings-overview form").count() === 0, "controls in the read-only overview");
check(await p.locator("#settings-overview button").count() === 1, "only the Refresh button: " + await p.locator("#settings-overview button").count());
await shot("12-settings");
// refresh re-reads; one box failing does not take the others down
const before = { ...hits };
mocks.proactive = () => ({ status: 501, contentType: "application/json", body: "{}" });
mocks.rituals = () => json({ prompts: [] });
mocks.plugins = () => json({ plugins: [], warning: null, runtime: [], manage: "pa plugins show|trust|enable|disable <id>" });
mocks.settings = () => ({ status: 0, body: "" });
await p.click("#set-refresh");
await p.waitForFunction(() => /not running/i.test(document.getElementById("set-proactive-body").textContent));
check(hits.proactive === before.proactive + 1 && hits.settings === before.settings + 1, "refresh re-reads the endpoints");
check(/Proactive messages are not running/.test(await textOf("#set-proactive-body")), "501 in words: " + await textOf("#set-proactive-body"));
check(/Nothing is due today/.test(await textOf("#set-rituals-body")), "rituals empty state");
check(/No plug-ins are installed/.test(await textOf("#set-plugins-body")), "plug-ins empty state");
check(/could not be loaded|not available/.test(await textOf("#set-voice-body")), "voice box error: " + await textOf("#set-voice-body"));
check(/Advice: finance/.test(await textOf("#set-advice-body")) && /192\.168/.test(await textOf("#set-model-body")), "the healthy boxes kept working");
await shot("12b-settings-degraded");
mocks.settings = () => json(SETTINGS); mocks.proactive = () => json(PROACTIVE);

// 13. polled approvals (from the voice daemon's own session) show as cards without stealing focus
pending = [{ id: U(77), tool: "momentum.add_task", preview: "Add task: from the voice daemon" }];
await ready();
await p.focus("#ask-input");
await p.waitForSelector(`#approvals-waiting .approval[data-action-id="${U(77)}"]`, { timeout: 15000 });
check(await p.evaluate(() => document.activeElement.id === "ask-input"), "a polled approval stole focus");
check(/from the voice daemon/.test(await textOf("#approvals-waiting")), "polled approval text");
check(await p.locator("#approvals-waiting .approval").getByRole("button", { name: /^Approve/ }).isVisible(), "polled approval has buttons");
await shot("13-polled-approval");
pending = [];
await p.waitForFunction(() => !document.querySelector("#approvals-waiting .approval"), null, { timeout: 20000 });
check(true, "a decided elsewhere approval disappears");

// 14. 360 px, both themes, with an approval card and the settings panel: no sideways scroll; contrast >= 4.5
const lum = (c) => { const f = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }; return 0.2126 * f(c[0]) + 0.7152 * f(c[1]) + 0.0722 * f(c[2]); };
activeAnswer = { action_id: ACT, code_visible_on_screen: true, code: "anchor bridge", expires_utc: 9999999999, buttons: true };
await ready();
await send("approve layout");
await p.waitForSelector("#ask-log .approval .approval-code", { timeout: 8000 });
await send("evil layout");
await p.waitForSelector("#ask-log .ask-reply:last-child .crisis");
await idle();
for (const theme of ["light", "dark"]) {
  await p.evaluate((t) => { document.documentElement.dataset.theme = t; }, theme);
  await p.setViewportSize({ width: 360, height: 800 });
  const o = await p.evaluate(() => ({ sw: document.documentElement.scrollWidth, cw: document.documentElement.clientWidth, wide: [...document.querySelectorAll("body *")].filter((n) => n.getBoundingClientRect().right > document.documentElement.clientWidth + 1 && n.offsetParent).slice(0, 4).map((n) => n.tagName + "#" + n.id + "." + n.className) }));
  check(o.sw <= o.cw, `360px ${theme}: scrollWidth ${o.sw} > ${o.cw}: ${o.wide.join(" | ")}`);
  const small = await p.evaluate(() => [...document.querySelectorAll("#conversation button, #conversation a.btn, #conversation input, #settings-overview button")].filter((n) => n.offsetParent && (n.getBoundingClientRect().height < 40 || n.getBoundingClientRect().width < 40) && n.id !== "ask-chips").map((n) => (n.id || n.textContent.trim().slice(0, 12)) + ":" + Math.round(n.getBoundingClientRect().width) + "x" + Math.round(n.getBoundingClientRect().height)));
  check(small.length === 0, `touch targets under 40px at 360 (${theme}): ${small.join(", ")}`);
  await shot("14-360-" + theme);
  await p.setViewportSize({ width: 1100, height: 900 });
  await p.waitForTimeout(300);
  const items = await p.evaluate(() => {
    const parse = (s) => { const m = s.match(/rgba?\(([^)]+)\)/); if (!m) return null; const [r, g, b, a = 1] = m[1].split(/[ ,/]+/).filter(Boolean).map(Number); return [r, g, b, a]; };
    const bg = (n) => { for (let x = n; x; x = x.parentElement) { const c = parse(getComputedStyle(x).backgroundColor); if (c && c[3] > 0.95) return c; } return [255, 255, 255, 1]; };
    const out = [];
    for (const n of document.querySelectorAll("#conversation *, #settings-overview *, #voice-state, #voice-detail")) {
      if (!n.offsetParent || n.classList.contains("sr-only") || n.closest("svg")) continue;
      const own = [...n.childNodes].some((c) => c.nodeType === 3 && c.textContent.trim());
      if (!own && !(n.value && n.value.trim())) continue;
      const f = parse(getComputedStyle(n).color), g = bg(n);
      out.push({ t: (n.textContent || n.value).trim().slice(0, 30), f, g });
    }
    return out;
  });
  check(items.length > 40, `too few elements measured (${theme}): ${items.length}`);
  for (const x of items) { const a = lum(x.f), c = lum(x.g), r = (Math.max(a, c) + 0.05) / (Math.min(a, c) + 0.05); if (r < 4.5) check(false, `contrast ${r.toFixed(2)} in ${theme}: "${x.t}"`); }
  await shot("14-wide-" + theme);
}
await p.evaluate(() => { document.documentElement.dataset.theme = "light"; });

// 15. keyboard: focus rings on every new control, order follows the page, no positive tabindex
await p.locator("body").click({ position: { x: 1, y: 1 } });
const stops = [];
for (let i = 0; i < 70; i++) {
  await p.keyboard.press("Tab");
  const s = await p.evaluate(() => { const n = document.activeElement; if (!n || n === document.body) return null; const r = n.getBoundingClientRect(); const cs = getComputedStyle(n); return { id: n.id || n.textContent.trim().slice(0, 20), top: Math.round(r.top + scrollY), ring: cs.outlineStyle !== "none" && parseFloat(cs.outlineWidth) >= 2, main: !!n.closest("#console") }; });
  if (s) stops.push(s);
}
const inMain = stops.filter((s) => s.main);
check(inMain.length > 8 && inMain.every((s) => s.ring), "a focus stop has no ring: " + JSON.stringify(inMain.filter((s) => !s.ring)));
const order = inMain.map((s) => s.id);
check(order.indexOf("ph-evening") > -1 && order.indexOf("ask-input") > order.indexOf("ph-evening") && order.indexOf("ask-input") < order.indexOf("quick-kind"), "the conversation comes first by keyboard: " + order);
check(order.indexOf("mic") === order.indexOf("ask-input") + 1 && order.indexOf("ask-send") === order.indexOf("mic") + 1, "box, talk, send in a row: " + order);
check(await p.evaluate(() => [...document.querySelectorAll("[tabindex]")].every((n) => Number(n.getAttribute("tabindex")) <= 0)), "positive tabindex");

// 16. reduced motion: nothing animates; with motion allowed the listening dot pulses
await p.emulateMedia({ reducedMotion: "no-preference" });
await p.evaluate(() => { document.getElementById("mic").setAttribute("aria-pressed", "true"); });
const anim = await p.evaluate(() => getComputedStyle(document.querySelector("#mic .mic-dot")).animationName);
check(anim !== "none", "listening dot should pulse when motion is allowed: " + anim);
await p.emulateMedia({ reducedMotion: "reduce" });
const anim2 = await p.evaluate(() => ({ dot: getComputedStyle(document.querySelector("#mic .mic-dot")).animationName, reply: getComputedStyle(document.querySelector("#ask-log .ask-reply")).animationName }));
check(anim2.dot === "none" && anim2.reply === "none", "reduced motion still animates: " + JSON.stringify(anim2));
await p.evaluate(() => { document.getElementById("mic").setAttribute("aria-pressed", "false"); });
await p.emulateMedia({ reducedMotion: "no-preference" });

// 16b. typing during a turn: the message goes out at once and its crisis card shows while the first answer still runs
SCEN.card = async (ws) => {
  ws.send(JSON.stringify({ type: "turn_started", turn_id: U(20) }));
  ws.send(JSON.stringify({ type: "crisis", card: { title: "You matter", body: "Help is here.", lines: ["112"], link: null } }));
  ws.send(JSON.stringify({ type: "turn_done", turn_id: U(20), message_id: 21 }));
};
gate = deferred();
await send("stream while typing");
await p.waitForFunction(() => /First sentence\./.test(document.querySelector("#ask-log .ask-reply:last-child .bubble")?.textContent || ""));
await p.fill("#ask-input", "card please");
check(!(await p.locator("#ask-send").isDisabled()), "Send works during a turn once something is typed");
await p.click("#ask-send");
await p.waitForSelector("#ask-log .ask-reply:last-child .crisis");
check(await p.locator("#ask-stop").isVisible(), "the first answer is still running when the card shows");
check(await p.locator("#ask-send").isDisabled(), "Send is off again with an empty box");
gate.resolve(); gate = deferred();
await wait(100); gate.resolve(); gate = deferred();
await idle();
check((await p.locator("#ask-log .ask-reply").nth(-2).textContent()).includes("Second sentence."), "the first answer finished in its own reply");

// 17. dark mode screenshot of the full page, then clean up
await p.evaluate(() => { document.documentElement.dataset.theme = "dark"; });
await shot("17-dark-full");
await p.evaluate(() => { document.documentElement.dataset.theme = "light"; });

check(external.length === 0, "external requests: " + external.join(", "));
check(errors.length === 0, "page errors: " + errors.join("; "));
await b.close();
if (fail.length) { console.error(fail.length + " problem(s)"); process.exit(1); }
console.log("console check OK");
