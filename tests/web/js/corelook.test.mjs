// The Console's look: the reactor core mirrors the page's own state, and the side cards hold real values only.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { coreState, glanceCards, mergeVoice, voiceDelay } from "../../../src/personal_assistant/web/static/js/corelib.js";

const WEB = new URL("../../../src/personal_assistant/web/", import.meta.url);
const read = (p) => readFileSync(new URL(p, WEB), "utf8");
const ok = (data) => ({ status: "ok", data });

test("core: listening, thinking, speaking and rest come from the page's state", () => {
  assert.equal(coreState().label, "Ready");
  assert.equal(coreState({ talking: true }).state, "listening");
  assert.equal(coreState({ voice: "listening" }).state, "listening");
  assert.equal(coreState({ busy: true }).state, "thinking");
  assert.equal(coreState({ busy: true, voice: "speaking" }).state, "speaking");
  assert.equal(coreState({ voice: "transcribing" }).state, "thinking");
  assert.equal(coreState({ voice: "muted" }).label, "Muted");
  assert.equal(coreState({ voice: "not connected" }).state, "idle");
});

test("core: the kill switch and a pause are never shown as listening", () => {
  assert.deepEqual(coreState({ kill: true, talking: true, voice: "speaking" }), { state: "off", label: "Kill switch on" });
  assert.deepEqual(coreState({ paused: true, voice: "listening" }), { state: "off", label: "Paused" });
});

test("cards: nothing without data, and a missing number is not a 0", () => {
  for (const ov of [null, undefined, {}, [], { tasks: { status: "unavailable" }, focus: { status: "unavailable" } }]) assert.deepEqual(glanceCards(ov), { left: [], right: [] });
  const g = glanceCards({ tasks: ok({ tasks: [] }), focus: ok({}), health: ok({ unread_notifications: 0, due_reminders: null }), pipeline: ok({ open_deals: "3" }), balance: ok({ areas: { startup: [{ label: "Deep work", available: false, done: 0, target: 4 }, { label: "Calls", done: null, target: 3 }] } }) });
  assert.deepEqual(g, { left: [], right: [] });
});

test("cards: real values, shown as they are", () => {
  const g = glanceCards({
    tasks: ok({ tasks: [{ title: "Deck", due_date: "2026-12-28" }, { title: "Invoice", overdue: true }] }),
    balance: ok({ areas: { startup: [{ label: "Deep work", done: 4, target: 10 }] } }),
    focus: ok({ minutes_today: 25, over_limit: 0 }), health: ok({ due_reminders: 1 }),
  }, "2026-12-28");
  assert.deepEqual(g.left.map((c) => c.id), ["today", "week"]);
  assert.deepEqual(g.left[0].rows.map((r) => [r.label, r.value, r.warn]), [["Deck", "today", false], ["Invoice", "overdue", true]]);
  assert.equal(g.left[1].rows[0].value, "4 of 10");
  assert.deepEqual(g.right.map((c) => [c.id, c.rows.map((r) => r.value)]), [["focus", ["25 min"]], ["health", ["1"]]]);
});

test("the look only watches: no request, no markup from data; a failed overview clears the cards", () => {
  const js = read("static/js/core.js") + read("static/js/corelib.js");
  assert.doesNotMatch(js, /\bapi\(|fetch\(|WebSocket|innerHTML|insertAdjacentHTML|\.click\(/);
  assert.match(read("static/js/console.js"), /S\.ovFail \+= 1;\s*paintGlance\(null\)/);
});

test("the core is hidden from screen readers, blue in every state, and still under reduced motion", () => {
  const html = read("templates/console.html"), css = read("static/css/console.css");
  assert.match(html, /<svg id="core"[^>]*aria-hidden="true"/);
  for (const rule of css.match(/\.core\[data-state[^{]*\{[^}]*\}/g)) assert.doesNotMatch(rule, /--(ok|warn|bad)\b/);
  const outside = css.replace(/@media \(prefers-reduced-motion: no-preference\) \{[\s\S]*?\n\}/, "");
  assert.doesNotMatch(outside, /animation: core-/);
});

test("an approval is amber on every page", () => {
  assert.match(read("static/css/app.css"), /\.approval \.btn-primary, \.approval-banner \.btn-primary \{ background: var\(--warn\)/);
});

test("the live voice state wins over an older overview, and never invents one", () => {
  const ov = { state: "listening", muted: false, mode: "hands_free", headphones: true };
  assert.deepEqual(mergeVoice(ov, { state: "speaking", muted: false }), { ...ov, state: "speaking" });
  assert.deepEqual(mergeVoice(ov, { state: null, muted: null }), ov);
  assert.equal(mergeVoice(undefined, null), undefined);
  assert.deepEqual(mergeVoice(undefined, { state: "idle", muted: true }), { state: "idle", muted: true });
  assert.deepEqual([voiceDelay({ state: "idle" }), voiceDelay({ state: "off" }), voiceDelay(null)], [1000, 5000, 5000]);
});
