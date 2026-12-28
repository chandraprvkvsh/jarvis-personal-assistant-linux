// Real-browser check of the "one interface" Console. Usage: node console_one_check.mjs <playwright-dir> <screenshot-dir> <port>
// Server: tests/web/browser/serve_console_one.py on 127.0.0.1:<port> (28400-28499 only). Overview and quick writes are canned there.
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
const errors = [], external = [], quick = [];
p.on("pageerror", (e) => errors.push(e.message));
p.on("dialog", (d) => { fail.push("dialog: " + d.message()); d.dismiss(); });
await ctx.route("**/*", (route) => { const u = route.request().url(); if (!u.startsWith(base + "/") && !u.startsWith(`ws://127.0.0.1:${port}/`) && !u.startsWith("data:")) { external.push(u); return route.abort(); } return route.continue(); });
p.on("request", (r) => { if (r.method() === "POST" && r.url().includes("/api/v1/console/quick/")) quick.push({ url: r.url().split("/quick/")[1], body: JSON.parse(r.postData() || "{}") }); });
const shot = (n) => p.screenshot({ path: `${shotDir}/one-${n}.png`, fullPage: true }).catch(() => {});
const ready = async () => { await p.goto(base + "/console"); await p.waitForSelector('.tile[data-id="planner"]'); await p.waitForSelector('#today-body[aria-busy="false"]'); };
const textOf = (sel) => p.textContent(sel).then((t) => (t || "").replace(/\s+/g, " ").trim());
const RID = /^[A-Za-z0-9_-]{8,64}$/;
const EVIL = '<img src=x onerror="window.__x=1">';

await ready();

// 1. Today card: sections degrade alone, hostile text is inert, health shows counts only
check(await p.locator("#today h2").first().textContent() === "Today", "Today heading");
const secs = await p.locator("#today .today-sec").evaluateAll((n) => n.map((x) => x.dataset.sec));
check(JSON.stringify(secs) === JSON.stringify(["tasks", "balance", "pipeline", "focus", "health", "apps"]), "sections: " + secs);
check((await textOf('.today-sec[data-sec="tasks"]')).includes(EVIL), "hostile task title not shown literally");
check(await p.evaluate(() => window.__x === undefined), "hostile markup ran");
check((await p.locator("#today img, #today script").count()) === 0, "element created from data");
check(/Send invoice.*overdue/.test(await textOf('.today-sec[data-sec="tasks"]')), "overdue is said in words");
check(/Personal life/.test(await textOf('.today-sec[data-sec="balance"]')) && /Relationships/.test(await textOf('.today-sec[data-sec="balance"]')) && /Startup/.test(await textOf('.today-sec[data-sec="balance"]')), "balance groups");
check(/2 of 3/.test(await textOf('.today-sec[data-sec="balance"]')), "balance numbers");
const pipe = p.locator('.today-sec[data-sec="pipeline"]');
check(/Work is not running: start it\./.test(await textOf('.today-sec[data-sec="pipeline"]')), "pipeline degraded message");
check(await pipe.getByRole("button", { name: /^Start/ }).isVisible(), "Start button in the degraded section");
check(/Open deals/.test(await textOf('.today-sec[data-sec="tasks"]')) === false, "sections leaked into each other");
const health = await textOf('.today-sec[data-sec="health"]');
check(/Unread notifications/.test(health) && /2/.test(health), "health counts: " + health);
check(/Planner/.test(await textOf('.today-sec[data-sec="apps"]')) && /Running/.test(await textOf('.today-sec[data-sec="apps"]')) && /Stopped/.test(await textOf('.today-sec[data-sec="apps"]')), "apps up/down in words");
check((await p.locator('.today-sec[data-sec="tasks"] .today-down').count()) === 0, "a healthy section shows a degraded note");

// 2. Start from a degraded section works through the normal start endpoint
const startReq = p.waitForRequest((r) => r.url().endsWith("/api/v1/console/services/work/start") && r.method() === "POST");
await pipe.getByRole("button", { name: /^Start/ }).click();
await startReq;
await p.waitForSelector('.tile[data-id="work"][data-state="running"]', { timeout: 30000 });

// 3. Advice state, with a link, and no consent controls on this page
await p.waitForSelector("#advice-text:not(:empty)");
const adv = await textOf("#advice-state");
check(/Advice/i.test(adv), "advice state text: " + adv);
const link = p.locator("#advice-state a");
check((await link.textContent()) === "Change on the Advice settings page" && (await link.getAttribute("href")) === "/settings/advice", "advice link");
check((await p.locator("#console input[type=checkbox], #console input[type=radio]").count()) === 0, "consent-like control on the page");

// 4. Voice placeholder: absent -> not connected; present -> words, in a polite live region
check((await textOf("#voice-state")) === "Voice: not connected", "voice default: " + await textOf("#voice-state"));
check((await p.getAttribute("#voice-state", "aria-live")) === "polite", "voice aria-live");
const ov = await (await ctx.request.get(base + "/api/v1/console/overview")).json().catch(() => null);
await p.route("**/api/v1/console/overview", async (r) => { const res = await r.fetch(); const j = await res.json(); j.voice = { state: "listening" }; r.fulfill({ response: res, json: j }); });
await p.reload();
await p.waitForSelector('#today-body[aria-busy="false"]');
await p.waitForFunction(() => document.getElementById("voice-state").textContent === "Voice: listening", null, { timeout: 8000 }).catch(() => {});
check((await textOf("#voice-state")) === "Voice: listening", "voice state shown: " + await textOf("#voice-state"));
await p.unroute("**/api/v1/console/overview");

// 5. Quick actions: right JSON, confirm + unique request_id, per-kind form and notices
await ready();
const kinds = await p.locator("#quick-kind option").evaluateAll((n) => n.map((x) => x.value));
check(JSON.stringify(kinds) === JSON.stringify(["task", "note", "focus", "lead", "health", "relationship"]), "kinds: " + kinds);
check(!(await p.locator("#quick-form").innerText()).toLowerCase().includes("win"), "a win option is offered");
const submit = async () => { await p.click("#quick-send"); await p.waitForFunction(() => !document.getElementById("quick-send").disabled, null, { timeout: 8000 }); };
const pick = (k) => p.selectOption("#quick-kind", k);
await pick("task");
await p.fill("#qf-title", `Buy "milk" ${EVIL}`);
await p.fill("#qf-due", "2027-01-31");
await submit();
check(quick.length === 1 && quick[0].url === "task", "task request: " + JSON.stringify(quick));
check(quick[0].body.confirm === true && RID.test(quick[0].body.request_id) && quick[0].body.title.includes(EVIL) && quick[0].body.due === "2027-01-31", "task body: " + JSON.stringify(quick[0]?.body));
check(/Task added/.test(await textOf("#quick-status")), "task success: " + await textOf("#quick-status"));
check((await p.inputValue("#qf-title")) === "", "form not cleared after success");
await pick("note"); await p.fill("#qf-text", "A thought"); await submit();
await pick("focus");
check(/distraction/i.test(await textOf("#quick-notice")) || /distraction/i.test(await textOf("#quick-fields")), "focus says distraction");
await p.fill("#qf-minutes", "25"); await p.fill("#qf-category", "Social"); await submit();
await pick("lead");
check(/open deal/.test(await textOf("#quick-notice")), "lead notice: " + await textOf("#quick-notice"));
await p.fill("#qf-org", "Acme"); await p.fill("#qf-note", "Called them"); await submit();
await pick("relationship");
check(/private/i.test(await textOf("#quick-notice")), "relationship private notice");
await p.fill("#qf-text", "Likes tea"); await submit();
const kindsSent = quick.map((x) => x.url);
check(JSON.stringify(kindsSent) === JSON.stringify(["task", "note", "focus", "lead", "relationship"]), "sent kinds: " + kindsSent);
check(quick.every((x) => x.body.confirm === true && RID.test(x.body.request_id)), "every body has confirm and a request_id");
check(new Set(quick.map((x) => x.body.request_id)).size === quick.length, "request ids are not unique");
check(quick[2].body.kind === "distraction" && quick[2].body.minutes === 25, "focus body: " + JSON.stringify(quick[2].body));
check(quick[3].body.org === "Acme" && !("next_followup" in quick[3].body), "lead body: " + JSON.stringify(quick[3].body));
await shot("quick-done");

// 6. Health: plain notice, text leaves the page at submit, nothing left in the DOM
await pick("health");
const nh = await textOf("#quick-notice");
check(/health log/.test(nh) && /proposal/.test(nh) && /confirm/.test(nh), "health notice: " + nh);
await p.fill("#qf-text", "SECRETHEALTHWORDS my knee hurts");
await p.click("#quick-send");
check((await p.inputValue("#qf-text")) === "", "health text still in the field right after submit");
await p.waitForFunction(() => !document.getElementById("quick-send").disabled);
check(await p.evaluate(() => !document.documentElement.outerHTML.includes("SECRETHEALTHWORDS") && ![...document.querySelectorAll("*")].some((n) => n.value && String(n.value).includes("SECRETHEALTHWORDS"))), "health text is still in the DOM");
check(quick.at(-1).url === "health" && quick.at(-1).body.confirm === true, "health sent");
check(/Vitalis|health/i.test(await textOf("#quick-status")), "health reply: " + await textOf("#quick-status"));
// crisis card from the server is shown in words
await p.route("**/api/v1/console/quick/health", (r) => r.fulfill({ status: 200, json: { ok: true, crisis: true, card: { title: "You are not alone", body: "Please reach out now.", lines: ["Call 000"], link: "https://help.example/" } } }));
await p.fill("#qf-text", "x"); await submit();
check(/You are not alone/.test(await textOf("#quick-extra")) && /Call 000/.test(await textOf("#quick-extra")), "crisis card");
check(await p.locator('#quick-extra [role="alert"]').count() === 1, "crisis card needs role=alert");
await p.unroute("**/api/v1/console/quick/health");
await shot("health-crisis");

// 7. Double click sends once
await pick("task"); quick.length = 0;
await p.fill("#qf-title", "Once only");
await p.dblclick("#quick-send");
await p.waitForFunction(() => !document.getElementById("quick-send").disabled, null, { timeout: 8000 });
check(quick.length === 1, "double-click sent " + quick.length);
// Enter key twice quickly as well
await p.fill("#qf-title", "Once only 2"); quick.length = 0;
await p.focus("#qf-title"); await p.keyboard.press("Enter"); await p.keyboard.press("Enter");
await p.waitForFunction(() => !document.getElementById("quick-send").disabled, null, { timeout: 8000 });
check(quick.length === 1, "Enter twice sent " + quick.length);

// 8. 503, 422, offline: plain words, form kept, button back
await p.route("**/api/v1/console/quick/note", (r) => r.fulfill({ status: 503, json: { error: `Planner is not running: start it from the Console (or, if it runs in its own container, with docker compose). ${EVIL}` } }));
await pick("note"); await p.fill("#qf-text", "keep me");
await submit();
check(/Planner is not running: start it from the Console \(or, if it runs in its own container, with docker compose\)\./.test(await textOf("#quick-status")), "503 text: " + await textOf("#quick-status"));
check((await p.inputValue("#qf-text")) === "keep me", "text lost on failure");
check((await p.locator("#quick-status img").count()) === 0 && await p.evaluate(() => window.__x === undefined), "error text ran as markup");
check(await p.locator("#quick-send").isEnabled(), "button stays disabled after an error");
await p.unroute("**/api/v1/console/quick/note");
await p.route("**/api/v1/console/quick/note", (r) => r.abort());
await submit();
check(/could not be reached/.test(await textOf("#quick-status")), "offline text: " + await textOf("#quick-status"));
await p.unroute("**/api/v1/console/quick/note");
await shot("quick-error");

// 9. What I used, under a reply that has a message id
await p.route(/\/api\/v1\/messages\/\d+\/context$/, (r) => r.fulfill({ status: 200, json: { message_id: 1, used: [{ cid: "c1", source: "momentum", ref: "task:12", category: "general" }, { cid: "c2", source: "balance", ref: "sleep", category: "health" }], withheld: { health: 4 }, owner_view: `I used: 1 task, your sleep summary; withheld: 4 health items ${EVIL}` } }));
await p.fill("#ask-input", "what is running?");
await p.keyboard.press("Enter");
await p.waitForSelector("#ask-log .ask-reply details.used", { timeout: 20000 });
const det = p.locator("#ask-log .ask-reply details.used").first();
check((await det.locator("summary").textContent()).trim() === "What I used", "summary text");
check(!(await det.evaluate((d) => d.open)), "What I used should start closed");
await det.locator("summary").click();
await p.waitForFunction(() => document.querySelector("details.used .used-body li"), null, { timeout: 8000 });
const used = await det.innerText();
check(/planner/.test(used) && /task:12/.test(used) && /4 health items withheld/.test(used), "what I used content: " + used);
check(!/sleep/.test(await det.locator("li").allInnerTexts().then((x) => x.join(" "))), "private reference shown");
check(await p.evaluate(() => window.__x === undefined) && (await det.locator("img").count()) === 0, "context text ran as markup");
await shot("what-i-used");
await p.unroute(/\/api\/v1\/messages\/\d+\/context$/);

// 10. External-managed service has no Start/Stop, and says why
const ext = p.locator('.tile[data-id="ext"]');
check((await ext.getByRole("button", { name: /^(Start|Stop)/ }).count()) === 0 || !(await ext.getByRole("button", { name: /^(Start|Stop)/ }).first().isVisible()), "external service shows Start/Stop");

// 11. Overview offline: Today degrades alone, tiles keep working
await p.route("**/api/v1/console/overview", (r) => r.abort());
await p.reload();
await p.waitForSelector('.tile[data-id="planner"]');
await p.waitForSelector('#today-body[aria-busy="false"]', { timeout: 15000 });
check(/Today could not be loaded/.test(await textOf("#today")), "overview offline text: " + (await textOf("#today")).slice(0, 200));
check(await p.locator(".tile").count() >= 3, "tiles vanished");
await p.unroute("**/api/v1/console/overview");

// 12. 360 px, both themes, every kind of form: no sideways scroll
await ready();
for (const theme of ["light", "dark"]) {
  await p.setViewportSize({ width: 360, height: 800 });
  await p.evaluate((t) => { document.documentElement.dataset.theme = t; }, theme);
  for (const k of ["task", "focus", "lead", "health"]) {
    await pick(k);
    const o = await p.evaluate(() => ({ sw: document.documentElement.scrollWidth, cw: document.documentElement.clientWidth, wide: [...document.querySelectorAll("body *")].filter((n) => n.getBoundingClientRect().right > document.documentElement.clientWidth + 1 && n.offsetParent).slice(0, 4).map((n) => n.tagName + "#" + n.id + "." + n.className) }));
    check(o.sw <= o.cw, `360px ${theme}/${k}: scrollWidth ${o.sw} > ${o.cw}: ${o.wide.join(" | ")}`);
  }
  await shot("360-" + theme);
}
await p.setViewportSize({ width: 1100, height: 900 });

// 13. contrast, light and dark, on every text element of the new parts
const lum = (c) => { const f = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }; return 0.2126 * f(c[0]) + 0.7152 * f(c[1]) + 0.0722 * f(c[2]); };
for (const theme of ["light", "dark"]) {
  await p.evaluate((t) => { document.documentElement.dataset.theme = t; }, theme);
  await pick("lead");
  await p.waitForTimeout(400);
  const items = await p.evaluate(() => {
    const parse = (s) => { const m = s.match(/rgba?\(([^)]+)\)/); if (!m) return null; const [r, g, b, a = 1] = m[1].split(/[ ,/]+/).filter(Boolean).map(Number); return [r, g, b, a]; };
    const bg = (n) => { for (let x = n; x; x = x.parentElement) { const c = parse(getComputedStyle(x).backgroundColor); if (c && c[3] > 0.95) return c; } return [255, 255, 255, 1]; };
    const out = [];
    for (const n of document.querySelectorAll("#console h1, #console h2, #console h3, #console p, #console dt, #console dd, #console li, #console label, #console summary, #console legend, #console a, #console .badge span, #console button:not(:disabled) span, #console input, #console select, #console textarea, #console .tile-id")) {
      if (!n.offsetParent || !n.textContent.trim() && !n.value || n.classList.contains("sr-only")) continue;
      if (n.children.length && !["A", "SUMMARY", "LABEL", "H1", "H2", "H3", "P", "LI", "DD", "DT"].includes(n.tagName)) continue;
      const f = parse(getComputedStyle(n).color), g = bg(n);
      out.push({ t: (n.textContent || n.value).trim().slice(0, 30), f, g });
    }
    return out;
  });
  check(items.length > 40, "too few elements measured: " + items.length);
  for (const x of items) {
    const a = lum(x.f), c = lum(x.g), r = (Math.max(a, c) + 0.05) / (Math.min(a, c) + 0.05);
    if (r < 4.5) check(false, `contrast ${r.toFixed(2)} in ${theme}: "${x.t}"`);
  }
  await shot("contrast-" + theme);
}
await p.evaluate(() => { document.documentElement.dataset.theme = "light"; });

// 14. keyboard: order follows the page, rings visible, conversation before Today before quick actions
await ready();
await p.locator("body").click({ position: { x: 1, y: 1 } });
const stops = [];
for (let i = 0; i < 60; i++) {
  await p.keyboard.press("Tab");
  const s = await p.evaluate(() => { const n = document.activeElement; if (!n || n === document.body) return null; const r = n.getBoundingClientRect(); const cs = getComputedStyle(n); return { id: n.id || n.textContent.trim().slice(0, 20), top: Math.round(r.top + scrollY), ring: cs.outlineStyle !== "none" && parseFloat(cs.outlineWidth) >= 2, main: !!n.closest("#console") }; });
  if (s) stops.push(s);
}
const inMain = stops.filter((s) => s.main);
check(inMain.every((s) => s.ring), "a focus stop has no ring: " + JSON.stringify(inMain.filter((s) => !s.ring)));
check(inMain.every((s, i) => i === 0 || s.top >= inMain[i - 1].top - 100), "focus order jumps backwards: " + JSON.stringify(inMain.map((s) => [s.id, s.top])));
const order = inMain.map((s) => s.id);
check(order.indexOf("ask-input") > -1 && order.indexOf("ask-input") < order.indexOf("quick-kind"), "the conversation comes before the quick actions: " + order);
check(await p.evaluate(() => [...document.querySelectorAll("[tabindex]")].every((n) => Number(n.getAttribute("tabindex")) <= 0)), "positive tabindex");

// 15. polling is visibility-aware for the overview too
let ovPolls = 0;
p.on("request", (r) => { if (r.url().endsWith("/api/v1/console/overview")) ovPolls++; });
await p.evaluate(() => { Object.defineProperty(document, "hidden", { configurable: true, get: () => true }); document.dispatchEvent(new Event("visibilitychange")); });
await p.waitForTimeout(500); ovPolls = 0;
await p.waitForTimeout(6000);
check(ovPolls === 0, "overview polled while hidden: " + ovPolls);

// leave nothing running: stop the app the Today card started
await ready();
await p.locator('.tile[data-id="work"]').getByRole("button", { name: /^Stop/ }).click();
await p.locator('.tile[data-id="work"]').getByRole("button", { name: /Yes, stop/ }).click();
await p.waitForSelector('.tile[data-id="work"][data-state="stopped"]', { timeout: 20000 });

check(external.length === 0, "external requests: " + external.join(", "));
check(errors.length === 0, "page errors: " + errors.join("; "));
await b.close();
if (fail.length) { console.error(fail.length + " problem(s)"); process.exit(1); }
console.log("console one-interface check OK");
