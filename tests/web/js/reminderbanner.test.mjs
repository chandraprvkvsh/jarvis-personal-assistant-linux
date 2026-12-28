// The fired-reminder toast with a small fake page: one card per reminder, and one answer at a time per card.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const JS = new URL("../../../src/personal_assistant/web/static/js/", import.meta.url);
const settle = async () => { for (let i = 0; i < 5; i++) await new Promise((r) => setImmediate(r)); };

class Node extends EventTarget {
  constructor() { super(); Object.assign(this, { disabled: false, textContent: "", dataset: {}, children: [], removed: false }); }
  append(...n) { this.children.push(...n); }
  remove() { this.removed = true; }
  setAttribute() {}
  click() { if (!this.disabled) this.dispatchEvent(new Event("click")); }
}

test("a reminder shows once; Done and Snooze cannot both be sent; a failure re-enables them", async () => {
  const host = new Node();
  const posts = [];
  let poll, release;
  const reply = (ok, data) => ({ ok, status: ok ? 200 : 502, json: async () => data });
  const items = [{ instance_id: 7, due_utc: 1, title: "call the bank", due_local: "2026-12-23 16:30" }];
  Object.assign(globalThis, {
    document: { getElementById: () => host, createElement: () => new Node(), querySelector: () => null },
    window: new EventTarget(),
    setInterval: (fn) => { poll = fn; return 0; },
    fetch: async (url, init) => {
      if (init.method !== "POST") return reply(true, { items });
      posts.push(url);
      return new Promise((r) => { release = (ok) => r(reply(ok, {})); });
    },
  });
  const src = readFileSync(new URL("reminderbanner.js", JS), "utf8").replaceAll('"/static/js/', '"' + JS.href);
  await import("data:text/javascript," + encodeURIComponent(src));
  await settle();
  poll();
  await settle();
  assert.equal(host.children.length, 1);

  const [box] = host.children;
  const [text, done, snooze] = box.children;
  done.click();
  snooze.click();
  done.click();
  await settle();
  assert.deepEqual(posts, ["/api/v1/reminders/7/done"]);

  release(false);
  await settle();
  assert.equal(done.disabled || snooze.disabled, false);
  assert.equal(box.removed, false);
  assert.match(text.textContent, /try again/);

  snooze.click();
  await settle();
  release(true);
  await settle();
  assert.equal(posts[1], "/api/v1/reminders/7/snooze");
  assert.equal(box.removed, true);

  items[0] = { ...items[0], due_utc: 601 }; // it fires again after the snooze
  poll();
  await settle();
  assert.equal(host.children.length, 2);
});
