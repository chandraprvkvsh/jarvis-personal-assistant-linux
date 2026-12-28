import test from "node:test";
import assert from "node:assert/strict";
import { translate, matching } from "../../../src/personal_assistant/web/static/js/slash.js";
import { deriveChips } from "../../../src/personal_assistant/web/static/js/chips.js";

test("slash commands become instant-path sentences", () => {
  assert.deepEqual(translate("/task Send the deck for tomorrow"), { ok: true, send: "add task Send the deck for tomorrow" });
  assert.deepEqual(translate("/log 20 youtube"), { ok: true, send: "log 20 min of youtube" });
  assert.deepEqual(translate("/log 20 min of reddit"), { ok: true, send: "log 20 min of reddit" });
  assert.deepEqual(translate("/log gym 30"), { ok: true, send: "gym 30 min" });
  assert.deepEqual(translate("/note buy milk"), { ok: true, send: "remember: buy milk" });
  assert.deepEqual(translate("/remember I prefer short answers"), { ok: true, send: "remember: I prefer short answers" });
  assert.equal(translate("/ask-notes what did I decide about pricing").ok, true);
});

test("bad or unknown commands explain themselves and plain text passes through", () => {
  assert.equal(translate("/task").ok, false);
  assert.equal(translate("/log twenty youtube").ok, false);
  assert.equal(translate("/rm -rf").ok, false);
  assert.equal(translate("hello").ok, null);
});

test("the palette lists matching commands only while the command word is being typed", () => {
  assert.deepEqual(matching("/t").map((c) => c.name), ["/task"]);
  assert.equal(matching("/").length, 5);
  assert.deepEqual(matching("/task buy"), []);
  assert.deepEqual(matching("hello"), []);
});

test("chips come from the ops data", () => {
  const chips = deriveChips(
    { timeline: [{ kind: "task" }], pace: [{ key: "outreach", done: 11, target: 20, pace: "behind" }], pipeline: { facts: [{ label: "Follow-ups due", value: "4" }] }, fellowship: { label: "Fellowship", days: 67 } },
    { pending: [{}, {}] },
  );
  const labels = chips.map((c) => c.label);
  assert.ok(labels.includes("Review 2 approvals") && labels.some((l) => l.startsWith("outreach is behind")) && labels.includes("67 days to Fellowship"));
  assert.ok(deriveChips(null, null).length >= 1);
});
