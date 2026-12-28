// Unit tests for the markdown parser and its sanitising guarantees. Run with: node --test tests/web/js
import test from "node:test";
import assert from "node:assert/strict";
import { parseMarkdown, parseInline, audit, safeHref, plainText } from "../../../src/personal_assistant/web/static/js/md.js";

const BLOCK_TYPES = new Set(["heading", "paragraph", "code", "list", "quote", "hr", "table"]);
const INLINE_TYPES = new Set(["text", "code", "strong", "em", "del", "link", "br"]);
const ALLOWED = new Set([...BLOCK_TYPES, ...INLINE_TYPES]);

const XSS = [
  "<script>alert(1)</script>",
  "<img src=x onerror=alert(1)>",
  "[click](javascript:alert(1))",
  "[click](JaVaScRiPt:alert(1))",
  "[click]( javascript:alert(1))",
  "[click](java\tscript:alert(1))",
  "[x](data:text/html;base64,PHNjcmlwdD5hbGVydCgxKTwvc2NyaXB0Pg==)",
  "[x](vbscript:msgbox(1))",
  "[x](//evil.example/x)",
  "[x](/relative/path)",
  "![img](javascript:alert(1))",
  "<svg onload=alert(1)><script>alert(2)</script></svg>",
  "<iframe src=javascript:alert(1)></iframe>",
  "**<b onclick=alert(1)>bold</b>**",
  "[[nested](javascript:alert(1))](javascript:alert(2))",
  "[a](http://ok.example) [b](javascript:alert(1))",
  "> <script>alert(1)</script>",
  "- <a href=javascript:alert(1)>x</a>",
  "| a | b |\n|---|---|\n| <img src=x onerror=1> | [x](javascript:1) |",
  "```html\n<script>alert(1)</script>\n```",
  "<a href=\"javascript:alert(1)\">x</a>",
  "&#106;avascript:alert(1)",
  "[x](http://evil.example\" onmouseover=\"alert(1))",
  "[x](<javascript:alert(1)>)",
  "javascript:alert(1)",
  "data:text/html,<script>alert(1)</script>",
  "***<script>***_<img src=x onerror=alert(1)>_",
];

test("every output node type is on the allow-list and every link is http(s)", () => {
  for (const src of XSS) {
    const found = audit(parseMarkdown(src));
    for (const t of found.types) assert.ok(ALLOWED.has(t), `${t} from ${src}`);
    for (const h of found.hrefs) assert.match(h, /^https?:\/\//, `${h} from ${src}`);
  }
});

test("dangerous links keep their label as text and never become links", () => {
  for (const src of ["[click](javascript:alert(1))", "[x](data:text/html,hi)", "[x](vbscript:1)", "[x](//evil.example)", "[x](/relative)", "[x](java\tscript:1)", "[x](<javascript:alert(1)>)"]) {
    const found = audit(parseMarkdown(src));
    assert.equal(found.hrefs.length, 0, src);
  }
  assert.ok(plainText(parseMarkdown("[click](javascript:alert(1))")).startsWith("click"));
});

test("raw html is text, not nodes", () => {
  const tree = parseMarkdown("<script>alert(1)</script>");
  assert.equal(tree[0].type, "paragraph");
  assert.equal(tree[0].children[0].type, "text");
  assert.equal(tree[0].children[0].text, "<script>alert(1)</script>");
});

test("good links pass, with the normalised href", () => {
  assert.equal(safeHref("http://127.0.0.1:8765/"), "http://127.0.0.1:8765/");
  assert.equal(safeHref("https://example.com/a b"), null);
  assert.equal(safeHref("ftp://example.com"), null);
  assert.equal(safeHref("https://"), null);
  const found = audit(parseMarkdown("see [Momentum](http://127.0.0.1:8765/) and https://example.com/x."));
  assert.deepEqual(found.hrefs, ["http://127.0.0.1:8765/", "https://example.com/x"]);
});

test("headings, emphasis, lists and code", () => {
  const t = parseMarkdown("# Title\n\nSome **bold**, *it* and `code`.\n\n- a\n- b\n  - nested\n\n1. one\n2. two\n\n```py\nprint(1)\n```");
  assert.deepEqual(t.map((b) => b.type), ["heading", "paragraph", "list", "list", "code"]);
  assert.equal(t[2].items.length, 2);
  assert.equal(t[2].items[1].children[1].type, "list");
  assert.equal(t[3].ordered, true);
  assert.equal(t[4].lang, "py");
  assert.equal(t[4].text, "print(1)");
});

test("an unclosed fence (a reply still streaming) is code until the end", () => {
  const t = parseMarkdown("text\n\n```js\nconst a = 1;");
  assert.equal(t[1].type, "code");
  assert.equal(t[1].text, "const a = 1;");
});

test("code spans keep markup as text", () => {
  const n = parseInline("`<b>x</b> **y**`");
  assert.deepEqual(n, [{ type: "code", text: "<b>x</b> **y**" }]);
});

test("tables, quotes and rules", () => {
  const t = parseMarkdown("| a | b |\n|---|---|\n| 1 | 2 |\n\n> quote\n\n---");
  assert.deepEqual(t.map((b) => b.type), ["table", "quote", "hr"]);
  assert.equal(t[0].rows.length, 1);
});

test("hostile and huge input does not hang or throw", () => {
  const start = process.cpuUsage(); // CPU time: a busy machine must not fail this
  parseMarkdown("*".repeat(5000));
  parseMarkdown("[".repeat(5000) + "](x)");
  parseMarkdown("> ".repeat(2000) + "x");
  parseMarkdown("- ".repeat(2000) + "x");
  parseMarkdown("_a ".repeat(3000));
  parseMarkdown("x".repeat(300000));
  parseMarkdown(null);
  const used = process.cpuUsage(start);
  assert.ok((used.user + used.system) / 1000 < 8000, "parser too slow");
});
