// planner replies with markdown were read out raw (asterisks, #, backticks) by the screen reader's live
// sentence, and the Evening button's tooltip still said "Asks: what changed". Pure helpers and source checks, no browser.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { applyEvent, newTurn } from "../../../src/personal_assistant/web/static/js/consolechatlib.js";
import { parseMarkdown, audit } from "../../../src/personal_assistant/web/static/js/md.js";

const JS = new URL("../../../src/personal_assistant/web/static/js/", import.meta.url);
const HTML = new URL("../../../src/personal_assistant/web/templates/console.html", import.meta.url);

test("the live sentence of a markdown reply is plain words", () => {
  const t = newTurn();
  applyEvent(t, { type: "text_delta", turn_id: "x", text: "## Plan\n**Finish** the `deck` first, then *review* PRs." });
  const s = t.sentences[t.sentences.length - 1];
  assert.doesNotMatch(s, /[*#`]/, s);
  assert.match(s, /Plan Finish the deck first, then review PRs\./);
  assert.equal(t.text, "## Plan\n**Finish** the `deck` first, then *review* PRs."); // the screen keeps the markdown to render
});

test("console chat renders replies with the safe markdown view (stream and history), never as HTML", () => {
  const src = readFileSync(new URL("consolechat.js", JS), "utf8");
  assert.match(src, /import \{ renderInto \} from "\/static\/js\/mdview\.js"/);
  assert.match(src, /renderInto\(view\.bubble, m\.text\)/);
  assert.match(src, /renderInto\(bubble, m\.content/);
  assert.doesNotMatch(src, /innerHTML|insertAdjacentHTML|outerHTML/);
  const tree = parseMarkdown("# Today\n- **deck** due Monday\n- `review`");
  assert.deepEqual([...audit(tree).types].sort(), ["code", "heading", "list", "paragraph", "strong", "text"]);
});

test("the Evening button says it starts the evening review", () => {
  const html = readFileSync(HTML, "utf8");
  assert.match(html, /id="ph-evening" title="Starts the evening review"/);
  assert.doesNotMatch(html, /Asks: what changed/);
});
