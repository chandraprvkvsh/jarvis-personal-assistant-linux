// api(): a 2xx answer that is not readable JSON is a failure, so pages never read fields of null.
import test from "node:test";
import assert from "node:assert/strict";
import { api } from "../../../src/personal_assistant/web/static/js/common.js";

globalThis.document = { querySelector: () => null, body: { dataset: {} } };
globalThis.window = { dispatchEvent() {} };
const answer = (body, init) => { globalThis.fetch = async () => new Response(body, init); };

test("an HTML page with status 200 is not ok", async () => {
  answer("<!doctype html><p>hi</p>", { status: 200 });
  assert.deepEqual(await api("/x"), { ok: false, status: 200, data: null });
});

test("a body cut off by the timeout is not ok", async () => {
  globalThis.fetch = async (_url, init) => ({
    ok: true, status: 200,
    json: () => new Promise((_, reject) => init.signal.addEventListener("abort", () => reject(new Error("aborted")))),
  });
  assert.deepEqual(await api("/x", { timeout: 10 }), { ok: false, status: 200, data: null });
});

test("204 has no body and stays ok; JSON answers are unchanged", async () => {
  answer(null, { status: 204 });
  assert.deepEqual(await api("/x", { method: "DELETE" }), { ok: true, status: 204, data: null });
  answer('{"a":1}', { status: 200 });
  assert.deepEqual(await api("/x"), { ok: true, status: 200, data: { a: 1 } });
  answer('{"detail":"no"}', { status: 409 });
  assert.deepEqual(await api("/x"), { ok: false, status: 409, data: { detail: "no" } });
  answer("oops", { status: 500 });
  assert.deepEqual(await api("/x"), { ok: false, status: 500, data: null });
});
