import test from "node:test";
import assert from "node:assert/strict";
import { buildRoutine, describeTrigger, describeAction, coerce, dryRun, describeDays } from "../../../src/personal_assistant/web/static/js/routinelib.js";

const base = { name: "Morning", kind: "clock", at: "07:45", days: ["mon", "tue", "wed", "thu", "fri"], tool: "ops.snapshot", args: {}, notify: true };

test("new routines are switched off and use the API's spec shapes", () => {
  const r = buildRoutine(base);
  assert.equal(r.ok, true);
  assert.equal(r.body.enabled, false);
  assert.deepEqual(r.body.trigger, { kind: "time", spec: { at: "07:45", days: ["mon", "tue", "wed", "thu", "fri"] } });
  assert.deepEqual(buildRoutine({ ...base, kind: "interval", every: "30" }).body.trigger, { kind: "time", spec: { every_minutes: 30 } });
  assert.deepEqual(buildRoutine({ ...base, kind: "event", event: "action_succeeded", eventTool: "momentum.add_task" }).body.trigger, { kind: "event", spec: { event: "action_succeeded", tool: "momentum.add_task" } });
  assert.deepEqual(buildRoutine({ ...base, days: [] }).body.trigger.spec, { at: "07:45" });
});

test("bad forms explain themselves", () => {
  assert.equal(buildRoutine({ ...base, name: " " }).ok, false);
  assert.equal(buildRoutine({ ...base, tool: "" }).ok, false);
  assert.equal(buildRoutine({ ...base, at: "" }).ok, false);
  assert.equal(buildRoutine({ ...base, kind: "interval", every: "5" }).ok, false);
  assert.equal(buildRoutine({ ...base, kind: "event", event: "nope" }).ok, false);
});

test("plain-language descriptions", () => {
  assert.equal(describeDays(["mon", "tue", "wed", "thu", "fri"]), "on weekdays");
  assert.equal(describeTrigger({ kind: "time", spec: { at: "07:45", days: ["fri"] } }), "At 07:45 on Friday");
  assert.equal(describeTrigger({ kind: "time", spec: { every_minutes: 60 } }), "Every 60 minutes");
  assert.match(describeTrigger({ kind: "event", spec: { event: "briefing_generated" } }), /briefing/);
  assert.match(describeAction({ tool: "notes.search", args: { query: "pricing" }, notify: true }, [{ name: "notes.search", description: "Search notes." }]), /Search notes \(query "pricing"\), then notify me/);
});

test("argument fields are coerced and range checked", () => {
  assert.deepEqual(coerce({ name: "limit", type: "integer", minimum: 1, maximum: 10 }, "5"), { value: 5 });
  assert.ok(coerce({ name: "limit", type: "integer", minimum: 1, maximum: 10 }, "50").error);
  assert.ok(coerce({ name: "q", type: "string", required: true }, "").error);
  assert.deepEqual(coerce({ name: "q", type: "string" }, ""), { value: "" });
});

test("dry run says what would happen and never claims a change", () => {
  const routine = buildRoutine(base).body;
  const lines = dryRun(routine, { name: "ops.snapshot", description: "Read the ops board.", tier: "read" }, { killOn: true });
  const text = lines.join("\n");
  assert.match(text, /kill switch is ON/i);
  assert.match(text, /switched off/);
  assert.match(text, /only reads data/);
  assert.match(dryRun(routine, null).join(" "), /refused/);
  assert.match(dryRun(routine, { name: "momentum.add_task", description: "Add a task.", tier: "low" }).join(" "), /until you approve it/);
});
