// Unit tests for the "one interface" additions in consolelib.js: Today sections, quick actions, advice, what-I-used, voice.
import test from "node:test";
import assert from "node:assert/strict";
import { QUICK_KINDS, quickBody, quickErrorText, todaySections, adviceView, contextView, voiceView, overviewDue, safeLink } from "../../../src/personal_assistant/web/static/js/consolelib.js";

const ok = (data) => ({ status: "ok", data });
const down = (reason) => ({ status: "unavailable", reason });
const OV = {
  tasks: ok({ tasks: [{ id: 1, title: "File taxes", due_date: "2026-12-22", overdue: false }, { id: 2, title: "Old thing", overdue: true }] }),
  reminders: ok({ reminders: [{ id: 3, title: "Call mum", due_utc: 1, status: "pending" }] }),
  health: ok({ unread_notifications: 2, due_reminders: 1, proposals_pending: 0 }),
  balance: ok({ areas: { personal_life: [{ label: "Exercise", done: 2, target: 3, met: false, available: true }], love_life: [{ label: "Date night", done: 1, target: 1, met: true, available: true }], startup: [{ label: "Deep work", done: 0, target: 5, met: false, available: false }] }, days_left: 3, warning: "" }),
  pipeline: ok({ stages: { lead: 2, won: 1 }, open_deals: 2, outreach: { done: 1 }, followups_due: 1, stale_deals: 0, deadlines_14d: 3 }),
  focus: ok({ categories: 2, over_limit: 1, minutes_today: 40 }),
  service_state: ok({ services: [{ id: "planner", title: "Planner (momentum)", state: "running" }, { id: "vitalis", title: "Vitalis (health)", state: "stopped" }, { id: "x", title: "Off", state: "disabled" }] }),
};

test("quick kinds: six plus the reminder, focus has no win option", () => {
  assert.deepEqual(Object.keys(QUICK_KINDS), ["task", "reminder", "note", "focus", "lead", "health", "relationship"]);
  assert.equal(JSON.stringify(QUICK_KINDS).includes("win"), false);
  assert.match(QUICK_KINDS.lead.notice, /open deal/);
  assert.match(QUICK_KINDS.health.notice, /health log/);
  assert.match(QUICK_KINDS.health.notice, /confirm/);
  assert.match(QUICK_KINDS.relationship.notice, /private/i);
});

test("every submit carries confirm:true and the request id, and only the fields the server allows", () => {
  assert.deepEqual(quickBody("task", { title: " Buy milk ", due: "" }, "rid-12345678"), { title: "Buy milk", request_id: "rid-12345678", confirm: true });
  assert.deepEqual(quickBody("task", { title: "x", due: "2027-01-31" }, "rid-12345678").due, "2027-01-31");
  assert.deepEqual(quickBody("note", { text: "hi" }, "rid-12345678"), { text: "hi", request_id: "rid-12345678", confirm: true });
  assert.deepEqual(quickBody("focus", { note: "", minutes: "25", category: "Social" }, "rid-12345678"), { kind: "distraction", minutes: 25, category: "Social", request_id: "rid-12345678", confirm: true });
  assert.equal(quickBody("focus", { minutes: "5" }, "rid-12345678").kind, "distraction");
  assert.deepEqual(quickBody("lead", { org: "Acme", note: "Called", next_followup: "" }, "rid-12345678"), { org: "Acme", note: "Called", request_id: "rid-12345678", confirm: true });
  assert.deepEqual(quickBody("health", { text: "knee hurts" }, "rid-12345678"), { text: "knee hurts", request_id: "rid-12345678", confirm: true });
  assert.deepEqual(quickBody("relationship", { text: "likes tea" }, "rid-12345678"), { text: "likes tea", request_id: "rid-12345678", confirm: true });
  assert.equal(quickBody("bogus", {}, "rid-12345678"), null);
});

test("errors are plain words; a 503 names the app and says to start it", () => {
  assert.equal(quickErrorText(503, { error: "Planner is not running: start it from the Console (or, if it runs in its own container, with docker compose)." }), "Planner is not running: start it from the Console (or, if it runs in its own container, with docker compose).");
  assert.match(quickErrorText(503, null), /not running/);
  assert.match(quickErrorText(0, null), /could not be reached/);
  assert.match(quickErrorText(403, null), /Reload/);
  assert.match(quickErrorText(409, { error: "The kill switch is on, so changes are paused." }), /kill switch/);
  assert.match(quickErrorText(422, { error: "title must not be empty", field: "title" }), /title must not be empty/);
  assert.match(quickErrorText(500, { error: "x".repeat(900) }).slice(0, 400), /x+/);
  assert.ok(quickErrorText(500, { error: "x".repeat(900) }).length <= 301);
  assert.match(quickErrorText(502, null), /did not work/);
});

test("Today: each section stands alone, with counts for health and no titles", () => {
  const s = Object.fromEntries(todaySections(OV).map((x) => [x.id, x]));
  assert.deepEqual(Object.keys(s), ["tasks", "balance", "pipeline", "focus", "health", "apps"]);
  assert.equal(s.tasks.status, "ok");
  assert.deepEqual(s.tasks.items.map((i) => i.text), ["File taxes", "Old thing", "Call mum"]);
  assert.equal(s.tasks.items[1].note, "overdue");
  assert.equal(s.balance.groups.length, 3);
  assert.equal(s.balance.groups[0].title, "Personal life");
  assert.equal(s.balance.groups[1].title, "Relationships");
  assert.equal(s.balance.groups[2].title, "Startup");
  assert.deepEqual(s.balance.groups[0].rows[0], ["Exercise", "2 of 3"]);
  assert.deepEqual(s.balance.groups[2].rows[0], ["Deep work", "no data yet"]);
  assert.ok(s.pipeline.rows.some((r) => r[0] === "Open deals" && r[1] === "2"));
  assert.ok(s.focus.rows.some((r) => /40 min/.test(r[1])));
  assert.deepEqual(s.health.rows.map((r) => r[1]), ["2", "1", "0"]);
  assert.equal(JSON.stringify(s.health.rows).includes("blood"), false);
  assert.deepEqual(Object.keys(s.health).sort(), ["id", "rows", "status", "title"]);
  assert.deepEqual(s.apps.apps.map((a) => [a.id, a.up]), [["planner", true], ["vitalis", false]]);
  assert.equal(s.apps.apps[0].name, "Planner");
});

test("Today: one app down degrades only its own sections, with a plain message and a start target", () => {
  const stopped = ok({ services: [{ id: "planner", title: "Planner (momentum)", state: "stopped" }, { id: "vitalis", title: "Vitalis (health)", state: "stopped" }, { id: "work", title: "Work", state: "stopped" }] });
  const ov = { ...OV, tasks: down("connection refused"), reminders: down("connection refused"), balance: down("x"), service_state: stopped };
  const s = Object.fromEntries(todaySections(ov).map((x) => [x.id, x]));
  assert.equal(s.tasks.status, "down");
  assert.equal(s.tasks.app, "planner");
  assert.equal(s.tasks.message, "Planner is not running: start it.");
  assert.equal(s.balance.status, "down");
  assert.equal(s.pipeline.status, "ok");
  assert.equal(s.health.status, "ok");
  const f = Object.fromEntries(todaySections({ ...OV, service_state: stopped, pipeline: down("n"), focus: down("n"), health: down("n") }).map((x) => [x.id, x]));
  assert.equal(f.pipeline.app, "work");
  assert.equal(f.focus.app, "work");
  assert.equal(f.health.app, "vitalis");
  assert.equal(f.health.message, "Vitalis is not running: start it.");
});

test("Today: a section that is running but failed says what happened instead of 'start it'", () => {
  const ov = { ...OV, pipeline: { status: "unavailable", reason: "did not answer in time" } };
  const s = todaySections(ov).find((x) => x.id === "pipeline");
  assert.equal(s.status, "down");
  assert.match(s.message, /Work/);
});

test("Today survives garbage and missing sections", () => {
  for (const bad of [null, undefined, {}, [], "x", { tasks: 5, health: { status: "ok", data: null } }]) {
    const out = todaySections(bad);
    assert.ok(Array.isArray(out));
    assert.ok(out.every((x) => x.id && x.title && (x.status === "ok" || x.status === "down")));
  }
  assert.equal(todaySections({}).find((x) => x.id === "tasks").status, "down");
});

test("hostile text stays text: nothing in the view models is markup-processed", () => {
  const evil = '<img src=x onerror="window.__x=1"> "q"';
  const ov = { ...OV, tasks: ok({ tasks: [{ title: evil }] }), service_state: ok({ services: [{ id: "p", title: evil, state: "running" }] }) };
  const s = todaySections(ov);
  assert.equal(s.find((x) => x.id === "tasks").items[0].text, evil);
  assert.equal(s.find((x) => x.id === "apps").apps[0].name.includes("<img"), true);
});

test("advice view: badge words, needs-setup flag, never throws", () => {
  assert.deepEqual(adviceView({ badge: "Advice: ready", needs_setup: false, banner: "", effective: "on", reason: "" }), { available: true, text: "Advice: ready", needsSetup: false, banner: "" });
  const w = adviceView({ badge: "Advice: setup needed", needs_setup: true, banner: "Advice mode needs setup." });
  assert.equal(w.needsSetup, true);
  assert.equal(w.banner, "Advice mode needs setup.");
  assert.equal(adviceView(null).available, false);
  assert.equal(adviceView({}).available, false);
  assert.ok(adviceView({ badge: "x".repeat(500) }).text.length <= 120);
});

test("what-I-used: ids and sources, withheld counts by category, never item text", () => {
  const v = contextView(200, { message_id: 5, used: [{ cid: "c1", source: "momentum", ref: "task:12", category: "general" }, { cid: "c2", source: "vitalis", ref: "x", category: "health" }, { cid: "c3", source: "balance", ref: "sleep", category: "health" }], withheld: { health: 4, relationship: 1 }, owner_view: "I used: 1 task; withheld: 4 health items" });
  assert.equal(v.state, "ok");
  assert.equal(v.summary, "I used: 1 task; withheld: 4 health items");
  assert.deepEqual(v.used[0], { id: "c1", source: "planner", ref: "task:12" });
  assert.equal(v.used[1].ref, "", "private categories show no reference");
  assert.equal(v.used[2].ref, "");
  assert.deepEqual(v.withheld, ["4 health items withheld", "1 relationship item withheld"]);
  assert.equal(contextView(404, null).state, "none");
  assert.match(contextView(404, null).summary, /Nothing was recorded/);
  assert.equal(contextView(0, null).state, "error");
  assert.equal(contextView(500, { used: "x" }).state, "error");
  assert.equal(contextView(200, { used: [], withheld: {} }).used.length, 0);
});

test("voice: absent means not connected; present is shown in words; unknown is shown plainly", () => {
  assert.deepEqual(voiceView(undefined), { connected: false, state: "not connected", text: "Voice: not connected" });
  assert.equal(voiceView(null).text, "Voice: not connected");
  assert.equal(voiceView("listening").text, "Voice: listening");
  assert.equal(voiceView({ state: "speaking" }).text, "Voice: speaking");
  assert.equal(voiceView({ state: "wake word armed" }).connected, true);
  assert.equal(voiceView({}).text, "Voice: not connected");
  assert.equal(voiceView(42).text, "Voice: not connected");
  assert.ok(voiceView({ state: "x".repeat(200) }).text.length <= 40);
  assert.equal(voiceView({ state: "<b>hi</b>" }).text, "Voice: <b>hi</b>"); // shown as text by textContent
});

test("overview refresh is visibility-friendly: every 6 polls, slower after failures", () => {
  assert.equal(overviewDue(0, 0), true);
  assert.equal(overviewDue(1, 0), false);
  assert.equal(overviewDue(6, 0), true);
  assert.equal(overviewDue(6, 1), false);
  assert.equal(overviewDue(12, 1), true);
  assert.equal(overviewDue(48, 9), true);
});

test("safe links: only same-site paths or loopback http", () => {
  assert.equal(safeLink("/settings/advice"), "/settings/advice");
  assert.equal(safeLink("http://127.0.0.1:8851/p"), "http://127.0.0.1:8851/p");
  for (const bad of ["//evil.example", "https://evil.example", "javascript:alert(1)", "", null, 5]) assert.equal(safeLink(bad), null, String(bad));
});
