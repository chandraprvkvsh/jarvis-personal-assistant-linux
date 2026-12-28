// The Console's one-click questions, the Copy button's text and the full source links (pure parts).
import test from "node:test";
import assert from "node:assert/strict";
import { SUGGESTIONS, answerLinks, copyableAnswer } from "../../../src/personal_assistant/web/static/js/consolechatlib.js";

test("the three one-click questions", () => {
  assert.deepEqual(SUGGESTIONS, ["Brief me", "What should I do now?", "What do you know about me?"]);
});
test("full links: once each, in order, web addresses only, brackets in an address kept", () => {
  const t = "Fits best [1].\n\n**Sources**\n- [1] [en.wikipedia.org](https://en.wikipedia.org/wiki/Falcon_(bird)) Falcon (read just now)\n- [2] [b.example](https://b.example/x?y=1) B\n- [b](https://b.example/x?y=1) [z](javascript:alert(1)) [d](data:text/html,x)";
  assert.deepEqual(answerLinks(t), ["https://en.wikipedia.org/wiki/Falcon_(bird)", "https://b.example/x?y=1"]);
  assert.deepEqual(answerLinks("no links here"), []);
});
test("a long unclosed address does not stall the parser", () => {
  const t0 = Date.now();
  answerLinks("[a](https://x/" + "(a)".repeat(3000));
  answerLinks("[a](https://x/" + "(".repeat(3000));
  assert.ok(Date.now() - t0 < 2000);
});
test("copied text keeps the words and links, not the [c5] marks", () => {
  assert.equal(copyableAnswer("Rest first [c1, c2]. See [a](https://a.example).\n"), "Rest first. See [a](https://a.example).");
  assert.equal(copyableAnswer(null), "");
});
