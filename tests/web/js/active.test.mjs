import test from "node:test";
import assert from "node:assert/strict";
import { secondsLeft, viewModel, announcement, decisionMessage, staleMessage } from "../../../src/personal_assistant/web/static/js/activelib.js";

const now = 1_000_000_000;
const data = { action_id: "a1", code_visible_on_screen: true, code: "amber falcon", expires_utc: now / 1000 + 20, buttons: true };

test("the code is shown only when the server sent it", () => {
  assert.equal(viewModel(data, now).code, "amber falcon");
  assert.equal(viewModel({ ...data, code_visible_on_screen: false, code: undefined }, now).code, null);
  assert.equal(viewModel({ ...data, code_visible_on_screen: false }, now).code, null); // a stray code is ignored
  assert.equal(viewModel({ ...data, code_visible_on_screen: true, code: undefined }, now).code, null);
});

test("no challenge, no banner; an expired window hides it", () => {
  assert.equal(viewModel({ action_id: null, buttons: false, expires_utc: null }, now), null);
  assert.equal(viewModel(null, now), null);
  assert.equal(viewModel({ ...data, expires_utc: now / 1000 - 1 }, now), null);
  assert.equal(secondsLeft(now / 1000 + 12.2, now), 13);
  assert.equal(secondsLeft("x", now), 0);
});

test("buttons follow the buttons field", () => {
  assert.equal(viewModel({ ...data, buttons: false }, now).buttons, false);
  assert.equal(viewModel(data, now).buttons, true);
});

test("screen readers are told at the start and at 10 s and 5 s only", () => {
  assert.doesNotMatch(announcement(null, 20, "amber falcon"), /amber|falcon/);
  assert.match(announcement(null, 20, "amber falcon"), /on screen/);
  assert.match(announcement(null, 20, null), /^Approval waiting\. 20 seconds/);
  assert.equal(announcement(20, 19, null), null);
  assert.match(announcement(11, 10, null), /10 seconds/);
  assert.match(announcement(6, 5, null), /5 seconds/);
  assert.equal(announcement(5, 4, null), null);
});

test("a decision that did not go through is explained in words, never as a status number", () => {
  assert.equal(decisionMessage("approve", 200), "Approved.");
  assert.equal(decisionMessage("reject", 200), "Rejected. Nothing was done.");
  assert.match(decisionMessage("approve", 0), /may not have arrived/); // no answer is not proof that nothing happened
  assert.match(decisionMessage("approve", 401), /sign-in has ended/);
  assert.match(decisionMessage("approve", 409), /no longer waiting/);
  for (const s of [0, 401, 403, 404, 409, 500]) assert.doesNotMatch(decisionMessage("approve", s), /\d|^Approved/);
  assert.match(staleMessage(0), /lost/);
  assert.match(staleMessage(401), /sign-in has ended/);
});
