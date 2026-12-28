// the CHAT crisis card offers the same keep-talking buttons as the quick card. A button sends the fixed
// answer ("yes" / "no") as an ordinary chat message; the server answers it from its own state (the card note), never
// from stored crisis text, and nothing of it is replayed to the model. Shown with textContent only.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { chatStayChoices } from "../../../src/personal_assistant/web/static/js/consolechatlib.js";
import { STAY_ANSWERS } from "../../../src/personal_assistant/web/static/js/consolelib.js";

const SRC = readFileSync(new URL("../../../src/personal_assistant/web/static/js/consolechat.js", import.meta.url), "utf8");

test("chat stay choices are the quick card's two fixed answers", () => {
  const got = chatStayChoices();
  assert.deepEqual(got, STAY_ANSWERS.map((a) => ({ label: a.label, text: a.answer })));
  assert.deepEqual(got.map((c) => c.text), ["yes", "no"]);
});

test("the chat crisis card carries the keep-talking buttons and sends the answer as a chat turn", () => {
  const card = SRC.slice(SRC.indexOf("function crisisCard"), SRC.indexOf("// ---------------------------------------------------------------- approval cards"));
  assert.match(card, /chatStayChoices\(\)/);
  assert.match(card, /aria-label": "Do you want me to keep talking\?"/);
  assert.match(card, /ask\(c\.text\)/);
  assert.doesNotMatch(card, /innerHTML|insertAdjacentHTML|outerHTML/);
});
