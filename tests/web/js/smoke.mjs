// Browser smoke test (critical interactions only). Usage: node smoke.mjs <playwright-dir>
import { createRequire } from "node:module";
const require = createRequire(process.argv[2].replace(/\/?$/, "/"));
const { chromium } = require("playwright");
const base = "http://127.0.0.1:8780";
const fail = [];
const check = (ok, msg) => { if (!ok) fail.push(msg); };
const b = await chromium.launch({ channel: "chrome", headless: true });
const ctx = await b.newContext({ viewport: { width: 1280, height: 800 } });
const p = await ctx.newPage();
const errors = [];
p.on("pageerror", (e) => errors.push(e.message));
p.on("dialog", (d) => { fail.push("dialog opened: " + d.message()); d.dismiss(); });

// 1. XSS corpus through the real renderer
await p.goto(base + "/");
await p.waitForSelector("#msg");
const bad = await p.evaluate(async () => {
  const { renderInto } = await import("/static/js/mdview.js");
  const corpus = [
    "<script>window.__x=1</script>", "<img src=x onerror=window.__x=1>", "[a](javascript:window.__x=1)", "[a](data:text/html,<script>window.__x=1</script>)",
    "<svg onload=window.__x=1>", "![i](javascript:1)", "[[n](javascript:1)](javascript:2)", "<iframe src=javascript:1>", "**<b onclick=1>x</b>**",
    "| a |\n|---|\n| <img src=x onerror=1> |", "```\n<script>1</script>\n```", "[x](http://ok.example) and https://ok.example/y",
  ];
  const host = document.createElement("div"); document.body.append(host);
  const problems = [];
  for (const src of corpus) {
    renderInto(host, src);
    if (host.querySelector("script,iframe,img,svg:not(.icon),object,embed,style,form,input,link,meta")) problems.push("element in: " + src);
    for (const n of host.querySelectorAll("*")) for (const a of n.attributes) if (a.name.startsWith("on") || a.name === "style") problems.push("attr " + a.name + " in: " + src);
    for (const a of host.querySelectorAll("a")) if (!/^https?:\/\//.test(a.getAttribute("href") || "")) problems.push("href " + a.getAttribute("href"));
  }
  if (window.__x) problems.push("script ran");
  return problems;
});
check(bad.length === 0, "xss: " + bad.join("; "));

// 2. chat: markdown renders, code copy button, unsafe link is not a link
await p.fill("#msg", "Plan my day");
await p.keyboard.press("Enter");
await p.waitForSelector(".msg-assistant .code-block .btn", { timeout: 15000 });
await p.waitForSelector("#send:not([disabled])", { timeout: 15000 });
check((await p.$$(".msg-assistant a[href^='javascript']")).length === 0, "javascript link rendered");
check((await p.$$(".msg-assistant h4")).length >= 1, "heading not rendered");
check((await p.$$(".src")).length >= 1, "no source chips");

// 3. approval card: Accept
await p.fill("#msg", "add task deck");
await p.keyboard.press("Enter");
await p.waitForSelector(".approval .btn-primary", { timeout: 15000 });
await p.click(".approval .btn-primary");
await p.waitForSelector(".approval[data-state='done']", { timeout: 10000 });

// 4. slash palette
await p.fill("#msg", "/ta");
check(await p.isVisible("#slash"), "slash palette not shown");
await p.fill("#msg", "");

// 5. command palette jumps to a page
await p.keyboard.press("Control+k");
await p.waitForSelector("#palette[open]");
await p.fill("#palette-input", "tracker");
await p.keyboard.press("Enter");
await p.waitForURL("**/ops");

// 6. tracker: widgets load, hide a panel, it stays hidden after reload
await p.waitForSelector("[data-widget='today'] .timeline");
await p.click("#customize");
await p.click("[data-panel='w-habits'] [aria-label^='Hide']");
await p.reload();
await p.waitForSelector("[data-widget='today'] .timeline");
check(await p.isHidden("[data-panel='w-habits']"), "layout not remembered");

// 7. new pages show data (fixtures in fake mode, same shapes as the real API)
await p.goto(base + "/briefing");
await p.waitForSelector(".brief-sections .card", { timeout: 10000 });
check((await p.$$(".numbered li")).length === 5, "briefing summary is not five lines");
await p.goto(base + "/search?q=pricing");
await p.waitForSelector(".result mark", { timeout: 10000 });
await p.goto(base + "/memory");
await p.waitForSelector("#suggest-list li", { timeout: 10000 });
await p.click("#suggest-list li .btn-primary");
await p.waitForLoadState("load");

// 8. routine builder: new routine, dry run, saved switched off
await p.goto(base + "/routines");
await p.waitForSelector(".routine", { timeout: 10000 });
await p.click("#new-routine");
await p.fill("#rf-name", "Smoke routine");
await p.selectOption("#rf-tool", "ops.snapshot");
await p.click("#rf-dryrun");
await p.waitForSelector("#rf-dry:not([hidden]) li");
await p.click("#routine-form button[type=submit]");
await p.waitForFunction(() => [...document.querySelectorAll(".routine h3")].some((h) => h.textContent.includes("Smoke routine") && h.textContent.includes("off")), null, { timeout: 10000 });
check(errors.length === 0, "page errors: " + errors.join("; "));
await b.close();
if (fail.length) { console.error(fail.join("\n")); process.exit(1); }
console.log("smoke ok");
