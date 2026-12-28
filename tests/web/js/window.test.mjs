// the app window reports its size and position; D10 layout rules. Pure functions and source checks.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { isAppWindow, geometry, sameGeometry } from "../../../src/personal_assistant/web/static/js/windowmemlib.js";

const STATIC = new URL("../../../src/personal_assistant/web/static/", import.meta.url);
const win = (o) => ({ outerWidth: 1240, outerHeight: 860, screenX: 180, screenY: 30, ...o });

test("only the app window (display-mode standalone) reports", () => {
  assert.equal(isAppWindow({ matchMedia: (q) => ({ matches: q === "(display-mode: standalone)" }) }), true);
  assert.equal(isAppWindow({ matchMedia: () => ({ matches: false }) }), false);
  assert.equal(isAppWindow({}), false);
  assert.equal(isAppWindow({ matchMedia: () => { throw new Error("x"); } }), false);
});

test("geometry is four whole numbers", () => {
  assert.deepEqual(geometry(win({})), { w: 1240, h: 860, x: 180, y: 30 });
  assert.deepEqual(geometry(win({ outerWidth: 1240.6 })), { w: 1241, h: 860, x: 180, y: 30 });
});

test("a missing or negative position keeps the size only", () => {
  assert.deepEqual(geometry(win({ screenX: -4 })), { w: 1240, h: 860 });
  assert.deepEqual(geometry(win({ screenX: undefined })), { w: 1240, h: 860 });
});

test("a collapsed, huge or non-numeric window reports nothing", () => {
  for (const o of [{ outerWidth: 0 }, { outerHeight: 100 }, { outerWidth: 99999 }, { outerWidth: NaN }, { outerWidth: "1200" }]) {
    assert.equal(geometry(win(o)), null);
  }
  assert.equal(geometry(null), null);
});

test("an unchanged window is not reported twice", () => {
  assert.equal(sameGeometry({ w: 1, h: 2, x: 3, y: 4 }, { w: 1, h: 2, x: 3, y: 4 }), true);
  assert.equal(sameGeometry({ w: 1, h: 2, x: 3, y: 4 }, { w: 1, h: 2, x: 3, y: 5 }), false);
  assert.equal(sameGeometry({ w: 1, h: 2 }, null), false);
});

test("the page script sends the CSRF header, only in the app window, and never builds HTML", () => {
  const src = readFileSync(new URL("js/windowmem.js", STATIC), "utf8");
  assert.match(src, /X-CSRF-Token/);
  assert.match(src, /isAppWindow\(window\)/);
  assert.match(src, /\/api\/v1\/console\/window/);
  assert.doesNotMatch(src, /innerHTML|document\.write|eval\(/);
});

test("the top bar cannot widen the page: chips shrink, labels drop on a narrow desktop window", () => {
  const css = readFileSync(new URL("css/app.css", STATIC), "utf8");
  assert.match(css, /\.top-actions \{[^}]*min-width: 0/);
  assert.match(css, /\.top-actions > \.status-chip \{[^}]*flex: 0 1 auto[^}]*overflow: hidden/);
  assert.match(css, /\.top-actions > \.status-chip \.chip-text \{[^}]*text-overflow: ellipsis/);
  assert.match(css, /@media \(max-width: 76rem\) \{[^}]*\n\s*#palette-btn \.btn-text, #kill-chip \.chip-text \{ display: none; \}/);
  const chat = readFileSync(new URL("css/chat.css", STATIC), "utf8");
  assert.match(chat, /\.convos \{[^}]*grid-template-columns: minmax\(0, 1fr\)[^}]*overflow-x: hidden/);
  const tracker = readFileSync(new URL("css/tracker.css", STATIC), "utf8");
  assert.match(tracker, /\.card-head-r \.badge \{[^}]*white-space: normal/);
});
