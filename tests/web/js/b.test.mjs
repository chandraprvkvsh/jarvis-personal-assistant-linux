// UI helpers (fresh-install E2E): the quick Reminder kind and the quick success view that shows a
// Planner warning instead of hiding it. Pure helpers, no browser.
import test from "node:test";
import assert from "node:assert/strict";
import { QUICK_KINDS, quickBody, quickResultText } from "../../../src/personal_assistant/web/static/js/consolelib.js";

test("the quick form has a Reminder kind with text and a local date-time", () => {
  const k = QUICK_KINDS.reminder;
  assert.ok(k, "reminder kind missing");
  assert.equal(k.endpoint, "reminder");
  assert.deepEqual(k.fields.map((f) => [f.name, f.type, !!f.required]), [["text", "text", true], ["when", "datetime-local", true]]);
  const body = quickBody("reminder", { text: " call the CA ", when: "2027-01-05T09:30" }, "rid-1234567");
  assert.deepEqual(body, { text: "call the CA", when: "2027-01-05T09:30", request_id: "rid-1234567", confirm: true });
});

test("a success with a Planner warning shows the warning, not only 'Done'", () => {
  const t = quickResultText({ ok: true, message: "Note saved in the Planner.", warning: "Saved to Planner without parsing, because Planner has no model configured." });
  assert.match(t, /Note saved/);
  assert.match(t, /no model configured/);
  assert.equal(quickResultText({ ok: true, message: "Task added to the Planner." }), "Task added to the Planner.");
  assert.equal(quickResultText({ ok: true }), "Done.");
});

// ---------------------------------------------------------------- D9 quick wins
import { EVENING_START, CONV as CONV_ID, messageCheck, closeReason, SIGNED_OUT, PHRASE_BUTTONS as BUTTONS } from "../../../src/personal_assistant/web/static/js/consolechatlib.js";
import { readFileSync } from "node:fs";

test("the Evening button starts the evening review over its API, for this chat", () => {
  assert.equal(EVENING_START, "/api/v1/rituals/evening/start?conversation_id=" + CONV_ID);
  assert.equal(BUTTONS.find((b) => b.id === "evening").post, EVENING_START);
  assert.doesNotMatch(BUTTONS.find((b) => b.id === "evening").hint, /what changed/);
});

test("a long message is flagged before sending, never cut silently", () => {
  assert.deepEqual(messageCheck("hi"), { ok: true, warn: "" });
  const long = messageCheck("x".repeat(4001));
  assert.equal(long.ok, false);
  assert.match(long.warn, /4000/);
  const hindi = messageCheck("न".repeat(3000)); // 3 bytes each: over 8 KiB on the wire though under 4000 characters
  assert.equal(hindi.ok, false);
  assert.match(hindi.warn, /8 KiB/);
  assert.match(messageCheck("x".repeat(3700)).warn, /characters left/); // a warning near the limit, still sendable
  assert.equal(messageCheck("x".repeat(3700)).ok, true);
});

test("close codes become plain words; an expired session says to reload", () => {
  assert.match(closeReason(1009), /too big/);
  assert.equal(closeReason(1008), SIGNED_OUT);
  assert.match(SIGNED_OUT, /reload/i);
  assert.equal(closeReason(1000), "");
});

test("the page has no silent 4000-character cut and reloads keep 'What I used'", () => {
  const html = readFileSync(new URL("../../../src/personal_assistant/web/templates/console.html", import.meta.url), "utf8");
  assert.doesNotMatch(html, /id="ask-input"[^>]*maxlength="4000"/);
  const js = readFileSync(new URL("../../../src/personal_assistant/web/static/js/consolechat.js", import.meta.url), "utf8");
  const hist = js.slice(js.indexOf("async function loadHistory"), js.indexOf("// ---------------------------------------------------------------- wiring"));
  assert.match(hist, /usedPanel\(/);
});
