// Real-browser check of the Console page. Usage: node console_check.mjs <playwright-dir> <screenshot-dir>
// Server: tests/web/browser/serve_console_synthetic.py on 127.0.0.1:<port> (default 28780, never a live port).
import { createRequire } from "node:module";
const [, , pwDir, shotDir, portArg = "28780"] = process.argv;
const require = createRequire(pwDir.replace(/\/?$/, "/"));
const { chromium } = require("playwright");
const base = `http://127.0.0.1:${portArg}`;
const fail = [];
const check = (ok, msg) => { if (!ok) { fail.push(msg); console.error("FAIL: " + msg); } };
const b = await chromium.launch({ channel: "chrome", headless: true });
const ctx = await b.newContext({ viewport: { width: 1100, height: 900 }, colorScheme: "light" });
const p = await ctx.newPage();
const errors = [], external = [];
p.on("pageerror", (e) => errors.push(e.message));
p.on("dialog", (d) => { fail.push("dialog: " + d.message()); d.dismiss(); });
await ctx.route("**/*", (route) => { const u = route.request().url(); if (!u.startsWith(base + "/") && !u.startsWith(`ws://127.0.0.1:${portArg}/`) && !u.startsWith("data:")) { external.push(u); return route.abort(); } return route.continue(); });
const shot = (n) => p.screenshot({ path: `${shotDir}/console-${n}.png`, fullPage: true }).catch(() => {});
const tile = (id) => p.locator(`.tile[data-id="${id}"]`);

await p.goto(base + "/console");
await p.waitForSelector('.tile[data-id="planner"]');
await p.waitForSelector("#mod-body .badge");

// 1. groups, names without jargon, ids in small print, states in words
check((await p.locator("#tiles-core .tile").count()) === 3, "core tiles: " + await p.locator("#tiles-core .tile").count());
check((await p.locator(".tile[data-id='legacy']").count()) === 0, "a switched-off entry is shown");
check((await tile("planner").locator("h3").textContent()) === "Planner", "planner name");
check((await tile("planner").locator(".tile-id").textContent()) === "planner", "id small print");
check(/Stopped/.test(await tile("planner").textContent()), "planner stopped");
check(/Not installed/.test(await tile("work").textContent()) && /Install Work/.test(await tile("work").textContent()), "not installed + hint");
check(/yourself/.test(await tile("wellbeing").textContent()), "external service says you start it yourself");
check(/model-synthetic/.test(await p.textContent("#mod-body")) && /321 ms/.test(await p.textContent("#mod-body")) && /Reachable/.test(await p.textContent("#mod-body")), "model panel");

// 2. hostile text is shown as text, never run
check(await p.evaluate(() => window.__x === undefined), "hostile script ran");
const hostile = await tile("hostile").locator("h3").textContent();
check(hostile.includes("<script>") && hostile.includes('"quoted"'), "hostile title not shown literally");
check((await tile("hostile").locator("script, img").count()) === 0, "element created from service data");

// 3. start by keyboard, then Stop asks to confirm
const start = tile("planner").getByRole("button", { name: /^Start/ });
await start.focus();
await p.keyboard.press("Enter");
await p.waitForSelector('.tile[data-id="planner"][data-state="running"]', { timeout: 20000 });
check(await tile("planner").getByRole("link", { name: /^Open/ }).isVisible(), "Open link after start");
const open = tile("planner").getByRole("link", { name: /^Open/ });
check((await open.getAttribute("href")) === `http://127.0.0.1:${portArg === "28780" ? 28851 : Number(portArg) + 11}/` && (await open.getAttribute("target")) === "_blank" && /noopener/.test(await open.getAttribute("rel")), "open link attrs");
await tile("planner").getByRole("button", { name: /^Stop/ }).click();
check(await tile("planner").locator(".confirm").isVisible(), "stop must ask first");
check(/running/.test(await tile("planner").getAttribute("data-state")), "stopped without confirming");
await tile("planner").getByRole("button", { name: /Keep it running/ }).click();
check(await tile("planner").getByRole("button", { name: /^Stop/ }).evaluate((n) => n === document.activeElement), "focus returns to Stop");
check((await tile("planner").getAttribute("data-state")) === "running", "kept running");
await shot("running-light");
await tile("planner").getByRole("button", { name: /^Stop/ }).click();
await tile("planner").getByRole("button", { name: /Yes, stop/ }).click();
await p.waitForSelector('.tile[data-id="planner"][data-state="stopped"]', { timeout: 20000 });

// 4. command box uses the normal chat
await p.fill("#ask-input", "what is running?");
await p.keyboard.press("Enter");
await p.waitForSelector("#ask-log .ask-reply .bubble:not(:empty)", { timeout: 20000 });
await p.waitForSelector("#ask-send:not([disabled])", { timeout: 20000 });
check(/what is running\?/.test(await p.textContent("#ask-log")), "command not echoed");

// 5. layout at 360 px, both themes: no sideways scroll
for (const theme of ["light", "dark"]) {
  await p.setViewportSize({ width: 360, height: 800 });
  await p.evaluate((t) => { document.documentElement.dataset.theme = t; }, theme);
  await p.waitForTimeout(400);
  const o = await p.evaluate(() => ({ sw: document.documentElement.scrollWidth, cw: document.documentElement.clientWidth, wide: [...document.querySelectorAll("body *")].filter((n) => n.getBoundingClientRect().right > document.documentElement.clientWidth + 1 && n.offsetParent).slice(0, 4).map((n) => n.tagName + "#" + n.id + "." + n.className) }));
  check(o.sw <= o.cw, `360px ${theme}: scrollWidth ${o.sw} > ${o.cw}: ${o.wide.join(' | ')}`);
  await shot("360-" + theme);
}
await p.setViewportSize({ width: 1100, height: 900 });

// 6. contrast of every visible text element against its real background, light and dark
const lum = (c) => { const f = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }; return 0.2126 * f(c[0]) + 0.7152 * f(c[1]) + 0.0722 * f(c[2]); };
for (const theme of ["light", "dark"]) {
  await p.evaluate((t) => { document.documentElement.dataset.theme = t; }, theme);
  await p.waitForTimeout(400); // let the button colour transitions finish before measuring
  const bad = await p.evaluate(() => {
    const parse = (s) => { const m = s.match(/rgba?\(([^)]+)\)/); if (!m) return null; const [r, g, b, a = 1] = m[1].split(/[ ,/]+/).filter(Boolean).map(Number); return [r, g, b, a]; };
    const bg = (n) => { for (let x = n; x; x = x.parentElement) { const c = parse(getComputedStyle(x).backgroundColor); if (c && c[3] > 0.95) return c; } return [255, 255, 255, 1]; };
    const out = [];
    for (const n of document.querySelectorAll("#console h1, #console h2, #console h3, #console p, #console dt, #console dd, #console .badge span, #console .btn:not(:disabled) span, #console .ov-k, #console .ov-v, #console .tile-id")) {
      if (!n.offsetParent || !n.textContent.trim() || n.classList.contains("sr-only")) continue;
      const f = parse(getComputedStyle(n).color), g = bg(n);
      out.push({ t: n.textContent.trim().slice(0, 30), f, g });
    }
    return out;
  });
  for (const x of bad) {
    const a = lum(x.f), c = lum(x.g), r = (Math.max(a, c) + 0.05) / (Math.min(a, c) + 0.05);
    if (r < 4.5) check(false, `contrast ${r.toFixed(2)} in ${theme}: "${x.t}"`);
  }
  await shot("contrast-" + theme);
}
await p.evaluate(() => { document.documentElement.dataset.theme = "light"; });

// 7. keyboard: tab order follows the page, never positive tabindex, every stop shows a focus ring
check(await p.evaluate(() => [...document.querySelectorAll("[tabindex]")].every((n) => Number(n.getAttribute("tabindex")) <= 0)), "positive tabindex");
await p.goto(base + "/console");
await p.waitForSelector('.tile[data-id="planner"]');
await p.locator("body").click({ position: { x: 1, y: 1 } });
const stops = [];
for (let i = 0; i < 40; i++) {
  await p.keyboard.press("Tab");
  const s = await p.evaluate(() => { const n = document.activeElement; if (!n || n === document.body) return null; const r = n.getBoundingClientRect(); const cs = getComputedStyle(n); return { id: n.id || n.textContent.trim().slice(0, 20), top: Math.round(r.top + scrollY), ring: cs.outlineStyle !== "none" && parseFloat(cs.outlineWidth) >= 2, main: !!n.closest("#console") }; });
  if (s) stops.push(s);
}
const inMain = stops.filter((s) => s.main);
check(inMain.length >= 8, "too few focus stops in the page: " + inMain.length);
check(inMain.every((s) => s.ring), "a focus stop has no visible ring: " + JSON.stringify(inMain.filter((s) => !s.ring)));
check(inMain.every((s, i) => i === 0 || s.top >= inMain[i - 1].top - 2), "focus order jumps backwards on the page");
check(inMain.map((x) => x.id).includes("ask-input"), "the command box is not reachable by keyboard");

// 8. cannot reach its own service: banner, last answer kept, recovery
await p.route("**/api/v1/console/services", (r) => r.abort());
await p.click("#retry-now").catch(() => {});
await p.evaluate(() => document.dispatchEvent(new Event("visibilitychange")));
await p.waitForSelector("#unreachable:not([hidden])", { timeout: 15000 });
check(/cannot reach its own service/.test(await p.textContent("#unreachable")), "banner text");
check(await p.locator(".tile").count() > 0, "tiles vanished");
await shot("banner");
await p.unroute("**/api/v1/console/services");
await p.click("#retry-now");
await p.waitForSelector("#unreachable[hidden]", { state: "attached", timeout: 15000 });

// 9. polling pauses while the tab is hidden
let polls = 0;
p.on("request", (r) => { if (r.url().endsWith("/api/v1/console/services")) polls++; });
await p.evaluate(() => { Object.defineProperty(document, "hidden", { configurable: true, get: () => true }); document.dispatchEvent(new Event("visibilitychange")); });
await p.waitForTimeout(500); polls = 0;
await p.waitForTimeout(7000);
check(polls === 0, "polled while hidden: " + polls);
await p.evaluate(() => { Object.defineProperty(document, "hidden", { configurable: true, get: () => false }); document.dispatchEvent(new Event("visibilitychange")); });
await p.waitForTimeout(1500);
check(polls >= 1, "did not resume when visible");

check(external.length === 0, "external requests: " + external.join(", "));
check(errors.length === 0, "page errors: " + errors.join("; "));
await b.close();
if (fail.length) { console.error(fail.length + " problem(s)"); process.exit(1); }
console.log("console check OK");
