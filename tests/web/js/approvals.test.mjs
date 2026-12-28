// approval cards say what will happen in plain words, and keep their outcome after a reload.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { approvalLines, approvalOutcome, attachApprovals, cleanApproval, clipPreview, HEALTH_HIDDEN } from "../../../src/personal_assistant/web/static/js/approvalview.js";
import { newTurn, applyEvent } from "../../../src/personal_assistant/web/static/js/consolechatlib.js";

const JS = new URL("../../../src/personal_assistant/web/static/js/", import.meta.url);
const BATCH = "01a2a1ff-148f-7573-a14e-2f48c8a46525", ENTRY = "01a2a1ff-1490-7c17-a442-8d4949501003";

test("a life-log approval shows counts and how it was confirmed, never batch or entry ids (the QA card)", () => {
  const lines = approvalLines("daybook.log", { batch_id: BATCH, entry_ids: [ENTRY], corrections: [], channel: "typed_yes" });
  assert.deepEqual(lines, ["1 entry from the read-back above", "Confirmed by your typed yes"]);
  assert.ok(!lines.join(" ").includes(BATCH) && !lines.join(" ").includes(ENTRY));
  assert.deepEqual(approvalLines("daybook.log", { batch_id: null, entry_ids: [ENTRY, ENTRY], corrections: [{ entry_id: ENTRY, changes: { qty: 3 } }], channel: "voice_yes" }),
    ["2 entries from the read-back above", "1 correction to earlier entries", "Confirmed by your spoken yes"]);
});

test("health arguments (a hash only) become one plain sentence", () => {
  assert.deepEqual(approvalLines("daybook.log_health", { sha256: "5b7d7e71741731b3c159a5bc511f31846926e303b63422a61abe487acfd7e05a" }), [HEALTH_HIDDEN]);
  assert.deepEqual(approvalLines("vitalis.quick_log", { sha256: "ab".repeat(32) }), [HEALTH_HIDDEN]);
});

test("ordinary arguments stay readable; reference numbers and empty values are dropped", () => {
  assert.deepEqual(approvalLines("momentum.add_reminder", { title: "stretch my legs", when: "2026-12-23T13:40" }), ["title: stretch my legs", "when: 2026-12-23T13:40"]);
  assert.deepEqual(approvalLines("momentum.complete_task", { task_id: 42, due_date: "2026-12-24", note: "", tags: [] }), ["due date: 2026-12-24"]);
  assert.deepEqual(approvalLines("x.y", { ref: BATCH, name: "A" }), ["name: A"]);
  assert.deepEqual(approvalLines("x.y", null), []);
  assert.deepEqual(approvalLines("x.y", "<script>"), []);
  assert.equal(approvalLines("x.y", Object.fromEntries(Array.from({ length: 40 }, (_, i) => ["k" + i, "v"]))).length, 12);
});

test("the live card uses the plain lines", () => {
  const t = newTurn();
  applyEvent(t, { type: "approval_required", action: { id: "a1", tool: "daybook.log", preview: "Log 1 life-log entry", tier: "confirm", args: { batch_id: BATCH, entry_ids: [ENTRY], corrections: [], channel: "typed_yes" } } });
  assert.deepEqual(t.approvals[0].lines, ["1 entry from the read-back above", "Confirmed by your typed yes"]);
});

test("every stored status has a heading and a status line; an open one has none", () => {
  assert.equal(approvalOutcome("proposed"), null);
  assert.deepEqual(approvalOutcome("succeeded", "Reminder set in the Planner for 2026-12-23 at 13:40."), { state: "done", head: "Approved", text: "Approved. Reminder set in the Planner for 2026-12-23 at 13:40." });
  assert.equal(approvalOutcome("rejected").text, "Rejected. Nothing was done.");
  assert.equal(approvalOutcome("expired").head, "Expired");
  assert.equal(approvalOutcome("failed", "The Planner is not running.").state, "failed");
  assert.equal(approvalOutcome("running").state, "done");
  assert.equal(approvalOutcome("undone").head, "Undone");
  assert.equal(approvalOutcome("something-new").head, "Closed");
  for (const s of ["approved", "running", "succeeded", "failed", "rejected", "expired", "undone", "zzz"]) assert.ok(!/needs your approval/i.test(approvalOutcome(s).head));
});

test("earlier approvals are put under the reply that closed their turn", () => {
  const rows = [{ role: "user", created_utc: 100 }, { role: "assistant", created_utc: 103 }, { role: "user", created_utc: 200 }, { role: "assistant", created_utc: 204 }];
  const ap = (id, t, status = "succeeded") => ({ id, tool: "momentum.add_reminder", preview: "p", status, created_utc: t });
  const { byRow, tail } = attachApprovals(rows, [ap("late", 300, "proposed"), ap("b", 202), ap("a", 101), ap("old", 50), { nope: 1 }]);
  assert.deepEqual([...byRow.entries()].map(([i, l]) => [i, l.map((x) => x.id)]), [[1, ["a"]], [3, ["b"]]]);
  assert.deepEqual(tail.map((x) => x.id), ["late"]);
  assert.deepEqual(attachApprovals([], [ap("x", 5)]).tail.map((x) => x.id), ["x"]);
});

test("a malformed approval is dropped and long fields are cut", () => {
  assert.equal(cleanApproval({ id: 5, tool: "t", status: "s" }), null);
  assert.equal(cleanApproval({ id: "x".repeat(65), tool: "t", status: "s" }), null);
  assert.equal(cleanApproval({ id: "a", tool: "t".repeat(200), status: "succeeded", preview: "p".repeat(999) }).preview.length, 300);
});

test("the Console page redraws outcomes from the server and changes the heading when you decide", () => {
  const src = readFileSync(new URL("consolechat.js", JS), "utf8");
  assert.match(src, /\/approvals`/);                       // GET /api/v1/conversations/<id>/approvals on load
  assert.match(src, /approvalOutcome\(/);
  assert.match(src, /attachApprovals\(/);
  assert.match(src, /headText\.textContent = /);           // "Needs your approval" does not stay after a decision
  assert.doesNotMatch(src, /innerHTML/);
  const chat = readFileSync(new URL("chat.js", JS), "utf8");
  assert.match(chat, /approvalLines\(/);
  assert.match(chat, /headText\.textContent = /);
});

test("cut values and hidden fields are said out loud, never dropped silently", () => {
  const long = approvalLines("x.y", { body: "a".repeat(4001) }); // up to 4000 is shown whole; past that Approve is off (injectionf1)
  assert.equal(long[0], "body: " + "a".repeat(4000) + "... (cut short; see the Approvals page)");
  const many = approvalLines("x.y", Object.fromEntries(Array.from({ length: 40 }, (_, i) => ["k" + i, "v"])));
  assert.equal(many.length, 12);
  assert.match(many[11], /^29 more fields are not shown here/);
});

test("both approval cards say what will happen, offer Approve and Reject, and insert text safely", () => {
  for (const name of ["chat.js", "consolechat.js"]) {
    const src = readFileSync(new URL(name, JS), "utf8");
    assert.match(src, /el\("strong", \{ text: WILL_DO \}\)/);
    assert.match(src, /"Approve"/);
    assert.match(src, /"Reject"/);
    assert.ok(!/innerHTML|insertAdjacentHTML/.test(src), name);
  }
});

test("the Approvals page says what will happen, with a marked Reject button", () => {
  const src = readFileSync(new URL("../../templates/approvals.html", JS), "utf8");
  assert.match(src, /If you approve, Jarvis will do this:/);
  assert.match(src, /class="btn btn-danger" type="submit">\{\{ icon\('bad'\)/);
});

test("the heading comes before the preview, so it never introduces nothing", () => {
  assert.deepEqual(approvalLines("momentum.complete_task", { task_id: "7f3a9c1e-1111-4222-8333-944455556666" }), []);
  for (const name of ["chat.js", "consolechat.js"]) {
    const src = readFileSync(new URL(name, JS), "utf8");
    assert.match(src, /el\("strong", \{ text: WILL_DO \}\), el\("p", \{ text: (?:action|a)\.preview \}\)/, name);
  }
});

test("a cut preview says so and stays within 300 characters", () => {
  assert.equal(clipPreview("p".repeat(300)), "p".repeat(300));
  const cut = clipPreview("p".repeat(301));
  assert.equal(cut.length, 300);
  assert.ok(cut.endsWith("... (cut short; see the Approvals page)"));
});
