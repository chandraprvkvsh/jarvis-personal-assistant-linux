// Real-backend UI flow. Usage: node real.mjs <playwright-dir> <login-token> <notes-folder> <screenshot-dir>
// The server is a real `pa serve` on throwaway data with a mock model; this script only drives the browser.
import { createRequire } from "node:module";
const [, , pwDir, token, notesDir, shotDir] = process.argv;
const require = createRequire(pwDir.replace(/\/?$/, "/"));
const { chromium } = require("playwright");
const base = "http://127.0.0.1:8780";
const fail = [];
const check = (ok, msg) => { if (!ok) { fail.push(msg); console.error("FAIL: " + msg); } };
const b = await chromium.launch({ channel: "chrome", headless: true });
const ctx = await b.newContext({ viewport: { width: 1280, height: 900 } });
const p = await ctx.newPage();
const pageErrors = [];
p.on("pageerror", (e) => pageErrors.push(e.message));
const shot = (name) => p.screenshot({ path: `${shotDir}/real-${name}.png` }).catch(() => {});
const step = async (name, fn) => { try { await fn(); } catch (e) { fail.push(name + ": " + String(e.message).split("\n")[0]); console.error("FAIL " + name + ": " + e.message.split("\n")[0]); await shot("fail-" + name.replace(/\W+/g, "-")); } };
const waitIdle = () => p.waitForSelector("#send:not([disabled])", { timeout: 20000 });
const say = async (text) => { await p.fill("#msg", text); await p.keyboard.press("Enter"); };

// 1. login: no session, no access; the one-time token gives a session; it cannot be reused
await step("login", async () => {
  const anon = await b.newContext();
  const r = await anon.request.get(base + "/ops", { maxRedirects: 0 });
  check(r.status() !== 200, "unauthenticated /ops answered " + r.status());
  const r2 = await anon.request.get(base + "/auth?t=wrong-token", { maxRedirects: 0 });
  check(r2.status() !== 200 || !(r2.headers()["set-cookie"] || "").includes("pa_session"), "wrong token created a session");
  await anon.close();
  await p.goto(base + "/auth?t=" + token);
  await p.goto(base + "/");
  await p.waitForSelector("#msg", { timeout: 10000 });
  const reuse = await b.newContext();
  const r3 = await reuse.request.get(base + "/auth?t=" + token, { maxRedirects: 0 });
  check(!(r3.headers()["set-cookie"] || "").includes("pa_session"), "login token worked twice");
  await reuse.close();
});

// 2. chat: a fast-path write that cannot reach its app says so in plain words (no siblings are running)
await step("chat-add-task", async () => {
  await say("add task buy milk");
  await waitIdle();
  await p.waitForSelector(".msg-assistant .bubble, .msg-error", { timeout: 15000 });
  const text = await p.innerText("#log");
  check(!/Traceback|Exception|KeyError/.test(text), "internals leaked in chat: " + text.slice(0, 200));
  check(/milk|approval|momentum|reach|available|couldn/i.test(text), "no sensible answer to add task: " + text.slice(0, 200));
  await shot("chat-add-task");
});

// 3. chat: a local write runs, shows a source chip, and appears in Actions with Undo
await step("chat-remember-and-undo", async () => {
  await say("remember: the test fact is blue");
  await waitIdle();
  await p.waitForSelector(".msg-assistant .src, .msg-assistant .bubble", { timeout: 15000 });
  await p.goto(base + "/actions");
  const undo = p.locator("form[action$='/undo'] button").first();
  await undo.waitFor({ timeout: 10000 });
  await undo.click();
  await p.waitForSelector(".badge:has-text('undone')", { timeout: 10000 });
  await shot("actions-undone");
});

// 4. a message that makes the model ask to forget something: approval card in chat, approve on the Approvals page
await step("approval", async () => {
  await p.goto(base + "/");
  await p.waitForSelector("#msg");
  await say("remember: the test fact is green");
  await waitIdle();
  await say("please forget the test fact");
  await p.waitForSelector(".approval", { timeout: 20000 });
  check((await p.innerText(".approval")).includes("memory.forget"), "approval card does not name the tool");
  await shot("approval-card");
  await p.goto(base + "/approvals");
  const btn = p.locator("form[action$='/approve'] button").first();
  await btn.waitFor({ timeout: 10000 });
  await btn.click();
  await p.waitForSelector(".flash", { timeout: 10000 });
});

// 5. memory suggestion: a preference stated in chat is offered, accepted, and then remembered
await step("memory-suggestion", async () => {
  await p.goto(base + "/");
  await p.waitForSelector("#msg");
  await say("I prefer short replies in the morning");
  await waitIdle();
  await p.goto(base + "/memory");
  await p.waitForSelector("#suggest-list li", { timeout: 15000 });
  check((await p.locator("[data-suggest-count]").first().innerText()) !== "", "nav badge empty");
  await shot("memory-suggestions");
  await p.click("#suggest-list li .btn-primary");
  await p.waitForLoadState("load");
  await p.waitForSelector("text=Prefer short replies", { timeout: 10000 });
});

// 6. notes: add a folder on the Data page, scan it, keyword search finds it with the term highlighted
await step("notes-search", async () => {
  await p.goto(base + "/data");
  await p.fill("input[name='path']", notesDir);
  await p.click("form[action='/data/sources'] button[type=submit]");
  await p.waitForSelector("form[action$='/scan'] button", { timeout: 10000 });
  await p.click("form[action$='/scan'] button");
  await p.waitForSelector(".flash", { timeout: 20000 });
  await p.goto(base + "/search?q=pricing");
  await p.waitForSelector(".result mark", { timeout: 15000 });
  check((await p.innerText("#mode-badge")) === "keyword", "search mode badge is not keyword");
  check((await p.innerText("#results")).includes("pricing.md"), "result does not name the document");
  await shot("search");
});

// 7. briefing: the mock model is down, so the template summary is used; five lines and a schedule form
await step("briefing", async () => {
  await p.goto(base + "/briefing");
  await p.waitForSelector("#generate:not([disabled])", { timeout: 10000 });
  await p.click("#generate");
  await p.waitForSelector(".numbered li", { timeout: 60000 });
  check((await p.$$(".numbered li")).length === 5, "briefing is not five lines");
  check((await p.innerText(".badge")).length > 0 && (await p.innerText("main")).includes("template summary"), "template fallback not shown");
  check(!/Traceback/.test(await p.innerText("main")), "traceback on briefing");
  await p.fill("#bs-time", "08:15");
  await p.click("#brief-settings button[type=submit]");
  await p.waitForSelector(".toast:has-text('saved')", { timeout: 10000 });
  await shot("briefing");
});

// 8. routines: build one, dry run it, save it (switched off), run it now
await step("routine", async () => {
  await p.goto(base + "/routines");
  await p.waitForSelector("#new-routine:not([disabled])", { timeout: 10000 });
  await p.click("#new-routine");
  await p.fill("#rf-name", "UI test routine");
  await p.selectOption("#rf-tool", "time.now");
  await p.click("#rf-dryrun");
  await p.waitForSelector("#rf-dry:not([hidden]) li", { timeout: 5000 });
  await p.click("#routine-form button[type=submit]");
  const card = p.locator(".routine", { hasText: "UI test routine" });
  await card.waitFor({ timeout: 10000 });
  check((await card.innerText()).includes("off"), "new routine is not switched off");
  await card.getByRole("button", { name: "Run now" }).click();
  await p.waitForSelector(".toast", { timeout: 15000 });
  await p.waitForFunction(() => [...document.querySelectorAll(".routine")].some((r) => r.innerText.includes("UI test routine") && /Runs so far: 1/.test(r.innerText)), null, { timeout: 15000 });
  await shot("routines");
});

// 9. the top bar and the queue endpoint on the real app
await step("shell", async () => {
  await p.goto(base + "/ops");
  await p.waitForSelector("[data-widget='today'] > *", { timeout: 15000 });
  const q = await p.evaluate(async () => (await fetch("/api/v1/queue")).json());
  check(typeof q.waiting === "number" && "sources" in q, "queue shape unexpected");
  await shot("tracker");
});

check(pageErrors.length === 0, "page errors: " + pageErrors.join("; "));
await b.close();
if (fail.length) { console.error("\n" + fail.length + " failure(s)"); process.exit(1); }
console.log("real backend flow ok");
