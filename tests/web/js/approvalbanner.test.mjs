// The approval banner with a small fake page: when a check fails it cannot be answered, and a failed click is explained.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const JS = new URL("../../../src/personal_assistant/web/static/js/", import.meta.url);
const realTimeout = globalThis.setTimeout;
const settle = () => new Promise((r) => setImmediate(r));

class Node extends EventTarget {
  constructor() { super(); Object.assign(this, { hidden: false, disabled: false, textContent: "", dataset: {}, children: [] }); }
  append(...n) { this.children.push(...n); }
  remove() {}
  setAttribute() {}
  querySelectorAll() { return []; }
  click() { if (!this.disabled) this.dispatchEvent(new Event("click")); }
}

test("a failed check disables both buttons, a good one enables them, and a failed click says so", async () => {
  const nodes = {};
  const doc = new EventTarget();
  Object.assign(doc, {
    hidden: false, body: { dataset: {} }, querySelector: () => null,
    getElementById: (id) => (nodes[id] ||= new Node()),
    createElement: () => new Node(), createElementNS: () => new Node(),
  });
  let answer, posts = 0;
  const reply = (status, data) => ({ ok: status < 300, status, json: async () => data });
  const waiting = () => reply(200, { action_id: "a1", buttons: true, expires_utc: Date.now() / 1000 + 60 });
  Object.assign(globalThis, {
    document: doc, window: new EventTarget(),
    setTimeout: (fn, ms) => realTimeout(fn, ms).unref(), // an open toast must not keep the test process alive
    setInterval: () => 0, clearInterval: () => {}, // the test asks for each check itself
    fetch: async (_url, init) => { if (init.method === "POST") posts++; return answer(init); },
  });
  const check = async () => { doc.dispatchEvent(new Event("pa:status-refresh")); for (let i = 0; i < 5; i++) await settle(); };

  answer = waiting;
  const src = readFileSync(new URL("approvalbanner.js", JS), "utf8").replaceAll('"/static/js/', '"' + JS.href);
  await import("data:text/javascript," + encodeURIComponent(src));
  await check();
  const approve = nodes["ab-approve"], reject = nodes["ab-reject"], stale = nodes["ab-stale"];
  assert.equal(nodes["approval-banner"].hidden, false);
  assert.equal(approve.disabled || reject.disabled, false);

  answer = () => { throw new TypeError("network"); };
  await check();
  assert.equal(approve.disabled && reject.disabled, true);
  assert.match(stale.textContent, /lost/);
  approve.dispatchEvent(new Event("click")); // even a click that gets through sends nothing
  await check();
  assert.equal(posts, 0);

  answer = waiting;
  await check();
  assert.equal(approve.disabled || reject.disabled, false);
  assert.equal(stale.hidden, true);

  answer = (init) => { if (init.method === "POST") throw new TypeError("network"); return waiting(); };
  approve.click();
  await check();
  assert.equal(posts, 1);
  const shown = nodes.toasts.children.at(-1).children[0].textContent;
  assert.match(shown, /may not have arrived/);
  assert.equal(approve.disabled, false); // the next check worked, so it can be answered again
});
