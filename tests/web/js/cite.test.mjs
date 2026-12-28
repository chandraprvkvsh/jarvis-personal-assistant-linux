// "[c5]" context tags were shown raw in the chat window. The parser now makes them a
// "cite" node (a small source number in mdview.js); the text read to a screen reader has no tag at all.
import test from "node:test";
import assert from "node:assert/strict";
import { parseInline, parseMarkdown, plainText, audit } from "../../../src/personal_assistant/web/static/js/md.js";

const ANSWER = 'The one thing due is "pay the electricity bill" tomorrow [c5], so clear that first. Your balance targets are all at zero [c1][c2] [c3, c4].';

test("a context tag becomes a source number, not raw text", () => {
  const nodes = parseInline(ANSWER);
  const cites = nodes.filter((n) => n.type === "cite");
  assert.deepEqual(cites.map((c) => c.ids), [[5], [1], [2], [3, 4]]);
  const shown = nodes.filter((n) => n.type === "text").map((n) => n.text).join("");
  assert.ok(!/\[\s*c\d/i.test(shown), shown);
  assert.ok(shown.includes('tomorrow, so clear that first'), shown); // no space left in front of the comma
});

test("the spoken / copied plain text has no tag and no number", () => {
  const plain = plainText(parseMarkdown(ANSWER));
  assert.ok(!/c\d/.test(plain) && !plain.includes("["), plain);
});

test("other brackets are left alone", () => {
  for (const t of ["see [chapter 5] and [c] and [cat5]", "array[c1x]", "[click](https://example.org/c5)", "use `[c5]` in code"]) {
    assert.ok(!audit(parseInline(t)).types.has("cite"), t);
  }
  assert.equal(audit(parseInline("[c5](https://example.org/)")).hrefs.length, 1); // a real link stays a link
});

test("a cite node carries numbers only", () => {
  for (const n of parseInline("x [c12] y [C3; c4]").filter((x) => x.type === "cite")) {
    assert.deepEqual(Object.keys(n).sort(), ["ids", "type"]);
    assert.ok(n.ids.every((i) => Number.isInteger(i)));
  }
});
