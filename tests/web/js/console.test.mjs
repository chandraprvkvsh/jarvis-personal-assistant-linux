import test from "node:test";
import assert from "node:assert/strict";
import { friendlyName, stateView, actions, loopbackUrl, nextDelay, visibleServices, overviewLines, modelView, describe, GROUPS } from "../../../src/personal_assistant/web/static/js/consolelib.js";

test("jargon in brackets moves out of the name", () => {
  assert.equal(friendlyName("Planner (momentum)"), "Planner");
  assert.equal(friendlyName("Work (focus-shield + business-hub)"), "Work");
  assert.equal(friendlyName("Voicelog"), "Voicelog");
  assert.equal(friendlyName("(x)"), "(x)");
});

test("every console state has words, a tone and an icon (never colour alone)", () => {
  for (const s of ["running", "starting", "stopped", "unhealthy", "not installed", "port busy (not ours)", "disabled", "refused", "something new"]) {
    const v = stateView(s);
    assert.ok(v.label && v.tone && v.icon, s);
  }
  assert.match(stateView("refused").label, /protected port/);
  assert.match(stateView("refused", "port 8765 belongs to a live app; set ...").label, /protected port/);
  assert.match(stateView("refused", "PA_CONSOLE_PORT_OFFSET=1 would point it at vitalis on port 8766, a live app's port; not started").label, /protected port/);
  // the same state has other reasons; naming a protected port for them sent the user looking at ports
  assert.equal(stateView("refused", "the kill switch is on; nothing starts until it is turned off").label, "Refused: the kill switch is on");
  assert.equal(stateView("refused", "its start command picks its own port, which cannot be moved").label, "Refused");
  assert.equal(stateView("running").tone, "ok");
});

test("buttons follow the state, and the kill switch pauses starting but never stopping", () => {
  const svc = (state, startable = true) => ({ state, startable });
  assert.deepEqual(actions(svc("stopped"), false), { start: true, stop: false, why: "" });
  assert.deepEqual(actions(svc("running"), false), { start: false, stop: true, why: "" });
  assert.equal(actions(svc("running"), true).stop, true);
  assert.equal(actions(svc("stopped"), true).start, false);
  assert.match(actions(svc("stopped"), true).why, /Kill switch/);
  assert.equal(actions(svc("not installed"), false).start, false);
  assert.equal(actions(svc("refused"), false).start, false);
  assert.match(actions(svc("stopped", false), false).why, /yourself/);
});

test("Open only ever points at this computer over http(s)", () => {
  assert.equal(loopbackUrl("http://127.0.0.1:8765/"), "http://127.0.0.1:8765/");
  assert.equal(loopbackUrl("http://localhost:3000/x"), "http://localhost:3000/x");
  for (const bad of ["https://evil.example/", "javascript:alert(1)", "data:text/html,x", "http://127.0.0.1.evil.example/", "//x", "", null, undefined]) assert.equal(loopbackUrl(bad), null, String(bad));
});

test("back-off doubles after each failure and stops at 60 s", () => {
  assert.equal(nextDelay(0), 5000);
  assert.deepEqual([1, 2, 3, 4, 5, 20].map((n) => nextDelay(n)), [10000, 20000, 40000, 60000, 60000, 60000]);
});

test("switched-off and malformed rows are not shown", () => {
  assert.deepEqual(visibleServices([{ id: "a", enabled: true }, { id: "b", enabled: false }, null, { title: "x" }]).map((r) => r.id), ["a"]);
  assert.deepEqual(visibleServices(null), []);
});

test("descriptions are plain words and there are four groups", () => {
  assert.equal(describe({ id: "planner", kind: "core" }).includes("momentum"), false);
  assert.ok(describe({ id: "unknown", kind: "tool" }).length > 5);
  assert.deepEqual(GROUPS.map((g) => g.title), ["Core apps", "Optional", "Tools", "Desktop"]);
});

test("overview lines are plain strings and survive missing data", () => {
  const t = { timeline: [{ kind: "task", title: "Deck" }, { kind: "block", title: "Deep work", start: "10:00" }, { kind: "reminder", title: "Call" }], pace: [{ key: "focus hours", done: 3, target: 10 }] };
  const lines = overviewLines(t, { pending: [{}, {}] });
  assert.deepEqual(lines.map((l) => l[0]), ["Waiting for you", "Today", "Next up", "Focus this week"]);
  assert.equal(lines[0][1], "2 approvals");
  assert.deepEqual(overviewLines(null, null), []);
  assert.equal(overviewLines({ timeline: [] }, null)[0][1], "A clear day");
});

test("models panel: reachable, not reachable, not set up, paused, and a failed request", () => {
  assert.deepEqual([modelView({ status: "ok", model: "m", latency_ms: 12 }).label, modelView({ status: "ok", model: "m", latency_ms: 12 }).ms], ["Reachable", 12]);
  assert.equal(modelView({ status: "fail", reachable: false }).label, "Not reachable");
  assert.equal(modelView({ status: "fail", reachable: true }).label, "Reachable, model missing");
  assert.equal(modelView({ status: "not_installed", reason: "x" }).label, "Not set up");
  assert.equal(modelView({ status: "paused" }).label, "Paused");
  assert.equal(modelView(null).tone, "warn");
  assert.equal(modelView({ status: "ok", model: 5, latency_ms: "x" }).model, null);
});

test("this app's own tile has no start or stop, and the new states have words", () => {
  const me = { id: "assistant", state: "running", startable: false, self: true };
  assert.deepEqual(actions(me, false), { start: false, stop: false, why: "This is the app you are using right now." });
  assert.equal(stateView("unknown").tone, "warn");
  assert.equal(stateView("error").tone, "bad");
  assert.equal(actions({ state: "error", startable: true }, false).start, false);
});

test("externally managed services: no start or stop, a plain explanation, an unreachable state", () => {
  for (const state of ["running", "unreachable"]) {
    const a = actions({ id: "planner", state, startable: false, managed: "external" }, false);
    assert.equal(a.start, false);
    assert.equal(a.stop, false);
    assert.match(a.why, /own container/);
    assert.match(a.why, /docker compose/);
  }
  assert.equal(stateView("unreachable").label, "Not reachable");
  assert.equal(stateView("unreachable").tone, "warn");
  // a normal service keeps its old explanation
  assert.match(actions({ id: "x", state: "stopped", startable: false }, false).why, /You start this one yourself/);
});
