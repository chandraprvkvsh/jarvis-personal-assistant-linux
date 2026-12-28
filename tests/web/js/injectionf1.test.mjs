// Injection audit F1: an approval card names what approvalLines leaves out, and never approves unseen arguments.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { approvalIncomplete, approvalLeftOut, approvalLines } from "../../../src/personal_assistant/web/static/js/approvalview.js";

test("reference numbers a person must check are listed; batch ids are not", () => {
  assert.deepEqual(approvalLeftOut({ deal_id: 3, summary: "x", org_id: null }), ["deal number: 3"]);
  assert.deepEqual(approvalLeftOut({ batch_id: "01a2a1ff-148f-7573-a14e-2f48c8a46525", entry_ids: [] }), []);
  assert.deepEqual(approvalLeftOut({ sha256: "ab".repeat(32) }), []);
  assert.equal(approvalLeftOut(Object.fromEntries(Array.from({ length: 13 }, (_, i) => ["k" + i, "v"]))).length, 1);
  assert.deepEqual(approvalLeftOut(null), []);
});

test("a value that only looks like a reference number is still listed", () => {
  const hex = "ab".repeat(16), uuid = "01a2a1ff-148f-7573-a14e-2f48c8a46525";
  assert.deepEqual(approvalLeftOut({ text: hex }), ["text: " + hex]);
  assert.deepEqual(approvalLeftOut({ text: uuid }), ["text: " + uuid]);
  assert.deepEqual(approvalLeftOut({ tags: [uuid] }), [`tags: ["${uuid}"]`]);
  assert.deepEqual(approvalLeftOut({ deal_id: uuid }), ["deal number: " + uuid]);
});

test("a card that cannot show every argument whole does not approve", () => {
  const many = (n) => Object.fromEntries(Array.from({ length: n }, (_, i) => ["k" + i, "v"]));
  assert.equal(approvalIncomplete("x.y", many(12)), false);
  assert.equal(approvalIncomplete("x.y", many(13)), true);
  assert.equal(approvalIncomplete("x.y", { text: "a".repeat(4000) }), false);
  assert.equal(approvalIncomplete("x.y", { text: "a".repeat(4001) }), true);
  assert.equal(approvalIncomplete("x.y", null), true);
  assert.equal(approvalIncomplete("x.y", {}), false);
  assert.equal(approvalIncomplete("vitalis.quick_log", { sha256: "ab".repeat(32) }), false);
  for (const f of ["chat.js", "consolechat.js"]) {
    const src = readFileSync(new URL("../../../src/personal_assistant/web/static/js/" + f, import.meta.url), "utf8");
    assert.match(src, /verb === "approve" && incomplete\) return/);
    assert.match(src, /b\.disabled = i === 0 && incomplete/);
    assert.doesNotMatch(src, /b\.disabled = false/);
  }
});

test("a long text is shown whole", () => {
  const text = "a".repeat(1900) + " hidden payload";
  assert.deepEqual(approvalLines("notes.quick_note", { text }), ["text: " + text]);
});

test("a card without its details loads them before it can approve", () => {
  const src = readFileSync(new URL("../../../src/personal_assistant/web/static/js/consolechat.js", import.meta.url), "utf8");
  assert.match(src, /let detailed = !a\.detailsElsewhere/);
  assert.match(src, /verb === "approve" && !detailed/);
});
