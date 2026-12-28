import test from "node:test";
import assert from "node:assert/strict";
import { byDay, savedWith, undoMessage } from "../../../src/personal_assistant/web/static/js/loglib.js";

const E = [{ date: "2026-12-14", batch_id: "a" }, { date: "2026-12-16", batch_id: "a" }, { date: "2026-12-16", batch_id: "b" }];

test("days are newest first and keep their entries", () => {
  assert.deepEqual(byDay(E).map(([d, es]) => [d, es.length]), [["2026-12-16", 2], ["2026-12-14", 1]]);
});

test("the confirm step lists the whole save", () => { assert.equal(savedWith(E, "a").length, 2); });

test("an undo names every app that still holds a copy", () => {
  assert.equal(undoMessage({ undone: 1, copies: [{ app: "focus_shield", state: "undone" }] }), "Undone: 1 entry.");
  const m = undoMessage({ undone: 2, copies: [{ app: "vitalis", state: "left" }, { app: "vitalis", state: "left" }, { app: "planner_balance", state: "waiting" }] });
  assert.equal(m, "Undone: 2 entries. Still in Vitalis: remove it there. Not yet removed from Planner: it is tried again with your next log.");
});
