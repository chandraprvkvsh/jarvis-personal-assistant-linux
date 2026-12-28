// the fired-reminder toast helpers. Pure functions and source checks, no browser.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { firedKey, newlyFired, toastText, actionCall } from "../../../src/personal_assistant/web/static/js/reminderlib.js";

const JS = new URL("../../../src/personal_assistant/web/static/js/", import.meta.url);

test("each fired reminder is shown once, oldest first", () => {
  const items = [{ instance_id: 9, due_utc: 20, title: "b" }, { instance_id: 4, due_utc: 10, title: "a" }];
  assert.deepEqual(newlyFired(items, new Set()).map((i) => i.instance_id), [4, 9]);
  assert.deepEqual(newlyFired(items, new Set([firedKey(items[1])])).map((i) => i.instance_id), [9]);
  assert.deepEqual(newlyFired(null, new Set()), []);
  assert.deepEqual(newlyFired([{ instance_id: "x" }], new Set()), []);
});

test("a snoozed reminder shows again at its new time; being picked up does not repeat it", () => {
  const first = { instance_id: null, reminder_id: 3, due_utc: 100, title: "a" };
  const shown = new Set([firedKey(first)]);
  assert.deepEqual(newlyFired([first], new Set()), [first]);
  assert.deepEqual(newlyFired([{ ...first, instance_id: 9 }], shown), []);
  assert.equal(newlyFired([{ ...first, instance_id: 9, due_utc: 700 }], shown).length, 1);
});

test("a reminder with no instance is answered by its reminder id", () => {
  const item = { instance_id: null, reminder_id: 3 };
  assert.deepEqual(actionCall("done", item), { path: "/api/v1/reminders/unpicked/3/done", body: {} });
  assert.deepEqual(actionCall("snooze", item), { path: "/api/v1/reminders/unpicked/3/snooze", body: { option: "10m" } });
  assert.equal(actionCall("done", { instance_id: null }), null);
});

test("toast text is plain, short and carries the local time", () => {
  assert.equal(toastText({ title: "call   the bank", due_local: "2026-12-23 16:30" }), "Reminder: call the bank (16:30)");
  assert.equal(toastText({ title: "" }), "Reminder: A reminder");
  assert.ok(toastText({ title: "x".repeat(500) }).length < 140);
});

test("Done and Snooze 10 min map to the authenticated API", () => {
  assert.deepEqual(actionCall("done", { instance_id: 7 }), { path: "/api/v1/reminders/7/done", body: {} });
  assert.deepEqual(actionCall("snooze", { instance_id: 7 }), { path: "/api/v1/reminders/7/snooze", body: { option: "10m" } });
  assert.equal(actionCall("done", { instance_id: -1 }), null);
  assert.equal(actionCall("delete", { instance_id: 7 }), null);
});

test("the banner never writes HTML and uses the CSRF-carrying api() helper", () => {
  const src = readFileSync(new URL("reminderbanner.js", JS), "utf8");
  assert.ok(!/innerHTML|insertAdjacentHTML|outerHTML/.test(src));
  assert.ok(src.includes('import { api } from "/static/js/common.js"'));
  assert.ok(src.includes("/api/v1/reminders/fired"));
});
