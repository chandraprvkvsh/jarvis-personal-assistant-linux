// A3: the header's voice switch (Wake phrase / Push-to-talk / Muted). Pure view model plus static checks of the page.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { viewModel, changeMessage, moveFocus, pauseView, LABELS } from "../../../src/personal_assistant/web/static/js/voicemodelib.js";

const base = new URL("../../../src/personal_assistant/web/", import.meta.url); // independent of the working folder

test("live mode is pressed; the others are not", () => {
  const v = viewModel({ running: true, mode: "ptt", saved_mode: "ptt", notes: [], start_command: null });
  assert.equal(v.current, "ptt");
  assert.deepEqual(v.buttons.map((b) => b.pressed), [false, true, false]);
  assert.ok(v.buttons.every((b) => !b.disabled));
  assert.equal(v.status, "Voice: Push-to-talk");
});

test("not running: honest status, start command shown, mute disabled, nothing auto-started", () => {
  const v = viewModel({ running: false, mode: null, saved_mode: "wake", notes: [{ code: "not_running", text: "Voice service not running." }], start_command: "systemctl --user start jarvis-console-voice.service" });
  assert.equal(v.status, "Voice: not running (saved: Wake phrase)");
  assert.deepEqual(v.notes, ["Voice service not running."]);
  assert.equal(v.command, "systemctl --user start jarvis-console-voice.service");
  assert.equal(v.commandLabel, "Start it yourself with:");
  assert.equal(v.buttons.find((b) => b.mode === "muted").disabled, true);
  assert.equal(v.buttons.find((b) => b.mode === "wake").disabled, false);
});

test("notes pass through as text; an unexpected command is never shown", () => {
  const v = viewModel({ running: true, mode: "wake", saved_mode: "wake", notes: [{ text: "Another app is using the mic (Vocalinux) so hands-free is paused." }, { text: "No wake model: using spoken phrase detection (slower)." }], start_command: "rm -rf ~" });
  assert.equal(v.notes.length, 2);
  assert.equal(v.command, "");
});

test("garbage in: switch disabled, no throw", () => {
  for (const d of [null, undefined, "x", [], { running: "yes" }]) {
    const v = viewModel(d);
    assert.equal(v.available, false);
    assert.ok(v.buttons.every((b) => b.disabled));
  }
  const v = viewModel({ running: true, mode: "<b>", notes: "x" });
  assert.equal(v.current, null);
  assert.deepEqual(v.notes, []);
});

test("a busy voice service can still be muted and is not called stopped", () => {
  const v = viewModel({ running: false, mode: null, saved_mode: "wake", notes: [{ code: "busy", text: "The voice service is busy and did not answer." }], start_command: "systemctl --user start jarvis-console-voice.service" });
  assert.equal(v.status, "Voice: busy (saved: Wake phrase)");
  assert.equal(v.buttons.find((b) => b.mode === "muted").disabled, false);
  assert.equal(v.command, "");
});

test("busy disables every button", () => {
  assert.ok(viewModel({ running: true, mode: "wake", notes: [] }, true).buttons.every((b) => b.disabled));
});

test("messages after a click", () => {
  assert.equal(changeMessage({ ok: true, data: { message: "Muted." } }, "muted"), "Muted.");
  assert.match(changeMessage({ ok: false, status: 429 }, "muted"), /wait a minute/);
  assert.match(changeMessage({ ok: false, status: 409, data: { detail: "Voice service not running: x" } }, "muted"), /not running/);
  assert.match(changeMessage({ ok: false, status: 0 }, "wake"), /Nothing changed/);
  assert.equal(LABELS.ptt, "Push-to-talk");
});

test("arrow keys wrap", () => {
  assert.equal(moveFocus("ArrowRight", 2), 0);
  assert.equal(moveFocus("ArrowLeft", 0), 2);
  assert.equal(moveFocus("Home", 2), 0);
  assert.equal(moveFocus("End", 0), 2);
  assert.equal(moveFocus("a", 1), null);
});

test("page: the switch is in the header, a labelled group of real buttons", () => {
  const html = readFileSync(new URL("templates/console.html", base), "utf8");
  assert.match(html, /id="voice-mode"[^>]*role="group"[^>]*aria-label="Voice mode"/);
  for (const m of ["wake", "ptt", "muted"]) assert.match(html, new RegExp(`<button[^>]*data-mode="${m}"[^>]*aria-pressed="false"`));
  assert.match(html, /id="voice-mode-note"[^>]*aria-live="polite"/);
});

test("script: text only, POST through the CSRF helper, no auto-start", () => {
  const js = readFileSync(new URL("static/js/voicemode.js", base), "utf8");
  assert.doesNotMatch(js, /innerHTML|outerHTML|insertAdjacentHTML|document\.write/);
  assert.match(js, /api\("\/api\/v1\/voice\/mode", \{ method: "POST"/);
  assert.doesNotMatch(js, /systemctl|\/start"/); // the page only shows the command; it never runs one
  const main = readFileSync(new URL("static/js/console.js", base), "utf8");
  assert.match(main, /initVoiceMode\(/);
});

test("the Pause button: one control, honest state, works with the voice service off", () => {
  assert.deepEqual([pauseView(null).disabled, pauseView({ paused: "yes" }).disabled], [true, true]);
  const on = pauseView({ running: false, paused: false });
  assert.equal(on.label, "Pause Jarvis");
  assert.equal(on.disabled, false);
  const off = pauseView({ running: true, paused: true });
  assert.equal(off.label, "Resume Jarvis");
  assert.match(off.note, /microphone is off/);
  assert.equal(pauseView({ paused: true }, true).disabled, true);
  const ff = pauseView({ running: true, paused: true, freefall_on: true });
  assert.equal(ff.label, "Turn Jarvis on (stops Freefall)");
  assert.match(ff.note, /Freefall is on, so Jarvis is off/);
  const html = readFileSync(new URL("templates/console.html", base), "utf8");
  assert.match(html, /id="pause-jarvis"/);
});
