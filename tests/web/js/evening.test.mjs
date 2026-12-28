// UI helpers: the plug-in last-result view (owner-only text, rendered with textContent only) and the quick crisis
// card's "keep talking" yes/no follow-up. Pure helpers plus a recording fake `el`, so no browser is needed.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { lastResultItems, lastResultNodes } from "../../../src/personal_assistant/web/static/js/consolesettingslib.js";
import { stayView, STAY_ANSWERS } from "../../../src/personal_assistant/web/static/js/consolelib.js";

const EVIL = '<img src=x onerror="window.__x=1"><script>window.__x=1</script>';
const res = (data, status = 200) => ({ ok: status === 200 && data !== null, status, data });

test("last-result items keep the plug-in's text as plain text, newest tools first, clipped", () => {
  const items = lastResultItems("runway", res({ tools: {
    forecast: { utc: "2026-12-22T09:00:00Z", ok: true, code: null, owner_text: EVIL, error: null },
    sync: { utc: "2026-12-22T10:00:00Z", ok: false, code: "timeout", owner_text: null, error: "took too long" },
    big: { utc: "2026-12-21T10:00:00Z", ok: true, code: null, owner_text: "x".repeat(5000), error: null },
  } }));
  assert.deepEqual(items.map((i) => i.tool), ["sync", "forecast", "big"]);
  assert.equal(items[1].text, EVIL); // unchanged string: it is only ever put into textContent
  assert.match(items[0].text, /took too long/);
  assert.match(items[0].note, /failed/);
  assert.ok(items[2].text.length <= 2000);
  assert.deepEqual(lastResultItems("runway", res(null, 404)), []);
  assert.deepEqual(lastResultItems("runway", res({ tools: "nope" })), []);
});

test("last-result nodes are built with the text attribute only (textContent), never markup", () => {
  const made = [];
  const el = (tag, attrs = {}, ...kids) => { const n = { tag, attrs, kids }; made.push(n); return n; };
  const items = lastResultItems("p1", res({ tools: { t: { utc: null, ok: true, code: null, owner_text: EVIL, error: null } } }));
  const root = lastResultNodes(el, "Runway", items);
  assert.ok(root);
  const withEvil = made.filter((n) => Object.values(n.attrs).some((v) => String(v).includes("<img")));
  assert.ok(withEvil.length >= 1);
  for (const n of withEvil) {
    assert.deepEqual(Object.keys(n.attrs).filter((k) => String(n.attrs[k]).includes("<img")), ["text"], JSON.stringify(n.attrs));
  }
  assert.equal(lastResultNodes(el, "Runway", []), null);
});

test("the settings panel paints last results through the helper, with no markup API", () => {
  const src = readFileSync(new URL("../../../src/personal_assistant/web/static/js/consolesettings.js", import.meta.url), "utf8");
  assert.match(src, /lastResultNodes\(/);
  assert.match(src, /\/last-result/);
  assert.equal(/innerHTML|insertAdjacentHTML|outerHTML|document\.write|eval\(/.test(src), false);
});

test("quick crisis card: the yes/no answers and the fixed reply as plain text", () => {
  assert.deepEqual(STAY_ANSWERS.map((a) => a.answer), ["yes", "no"]);
  assert.deepEqual(stayView(res({ ok: true, reply: "Okay. I'm right here with you." })), { kind: "reply", text: "Okay. I'm right here with you." });
  const card = { title: "You may need urgent help", body: "b", lines: [], link: null };
  assert.deepEqual(stayView(res({ ok: true, crisis: true, card })), { kind: "card", card });
  assert.equal(stayView(res({ error: "There is no recent card to answer." }, 409)).kind, "error");
  assert.match(stayView(res(null, 0)).text, /could not be reached/);
  assert.equal(stayView(res({ ok: true, reply: EVIL })).text, EVIL); // shown with textContent by console.js
});

test("console.js wires the follow-up to the quick stay endpoint without markup APIs", () => {
  const src = readFileSync(new URL("../../../src/personal_assistant/web/static/js/console.js", import.meta.url), "utf8");
  assert.match(src, /\/api\/v1\/console\/quick\/stay/);
  assert.match(src, /stayView\(/);
  assert.equal(/innerHTML|insertAdjacentHTML|outerHTML|document\.write|eval\(/.test(src), false);
});
