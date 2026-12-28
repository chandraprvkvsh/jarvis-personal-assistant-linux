// The line beside the hold-to-talk button says what the microphone really does, and errors stay readable.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { bindHoldKeys, FALLBACK, SOUND_BLOCKED, newVoice, problemText, voiceNote } from "../../../src/personal_assistant/web/static/js/voicenote.js";

const note = (patch) => voiceNote({ ...newVoice(), ...patch });

test("it says listening only when the microphone is open", () => {
  assert.equal(note({}), "");
  assert.doesNotMatch(note({ down: true }), /Listening/);
  assert.match(note({ down: true, micOpen: true }), /^Listening/);
  assert.match(note({ down: true, micOpen: true, partial: "add a" }), /add a$/);
  assert.match(note({ micOpen: true }), /microphone is on/);
});

test("a problem stays after the button is released; blocked sound is explained", () => {
  assert.equal(note({ problem: "No microphone." }), "Voice problem: No microphone.");
  assert.equal(note({ outputOk: false }), SOUND_BLOCKED);
});

test("script errors are not shown raw", () => {
  assert.equal(problemText(new TypeError("x is not a function")), FALLBACK);
  assert.equal(problemText(new DOMException("Unable to load a worklet's module", "AbortError")), FALLBACK);
  assert.equal(problemText({ code: "no_microphone", message: "No microphone was found." }), "No microphone was found.");
  assert.equal(problemText(undefined), FALLBACK);
});

/** A page with a talk button and a text box; `send` delivers a key event to the page's listeners. */
function page() {
  const on = { keydown: [], keyup: [] }, calls = [], button = {}, input = {};
  const doc = { addEventListener: (type, fn, capture) => { assert.equal(capture, true); on[type].push(fn); } };
  bindHoldKeys(button, { down: () => calls.push("pttDown"), up: () => calls.push("pttUp") }, doc);
  const send = (type, key, target, repeat = false) => {
    const e = { key, target, repeat, prevented: false, preventDefault() { this.prevented = true; }, stopPropagation() {} };
    for (const fn of on[type]) fn(e);
    return e;
  };
  return { button, input, calls, send };
}

for (const key of [" ", "Enter"]) {
  test(`the microphone closes when ${JSON.stringify(key)} is released after the focus moved to the text box`, () => {
    const p = page();
    p.send("keydown", key, p.button);
    assert.deepEqual(p.calls, ["pttDown"]);
    assert.equal(p.send("keydown", key, p.input, true).prevented, true); // held: not typed, not sent
    assert.equal(p.send("keyup", key, p.input).prevented, true);
    assert.deepEqual(p.calls, ["pttDown", "pttUp"]);
  });
}

test("typing in the text box never touches the microphone", () => {
  const p = page();
  assert.equal(p.send("keydown", " ", p.input).prevented, false);
  assert.equal(p.send("keydown", " ", p.input, true).prevented, false);
  assert.equal(p.send("keyup", " ", p.input).prevented, false);
  assert.deepEqual(p.calls, []);
});

test("another key does not end the hold, and a release lost to another window does not block typing", () => {
  const p = page();
  p.send("keydown", " ", p.button);
  p.send("keyup", "Tab", p.input);
  p.send("keyup", "Enter", p.input);
  assert.deepEqual(p.calls, ["pttDown"]);
  assert.equal(p.send("keydown", " ", p.input).prevented, false); // a new press: the old release was never seen
  assert.equal(p.send("keydown", " ", p.input, true).prevented, false);
});

test("both pages use the shared key handling and leave the focus alone while the button is held", () => {
  const read = (name) => readFileSync(new URL("../../../src/personal_assistant/web/static/js/" + name, import.meta.url), "utf8");
  const chat = read("chat.js"), con = read("consolechat.js");
  assert.match(chat, /bindHoldKeys\(micBtn, \{ down, up \}\)/);
  assert.match(con, /bindHoldKeys\(micB, \{ down, up \}\)/);
  const done = chat.slice(chat.indexOf('case "turn_done"'), chat.indexOf('case "error"'));
  assert.match(done, /if \(micBtn\.getAttribute\("aria-pressed"\) !== "true"\) input\.focus\(\)/);
  assert.match(con, /shouldRefocus = \(\) => \{\s*if \(S\.down\) return false;/);
});

test("a lost voice connection ends the spoken turn on the chat page, and only that one", () => {
  const chat = readFileSync(new URL("../../../src/personal_assistant/web/static/js/chat.js", import.meta.url), "utf8");
  assert.match(chat, /c\?\.lost\) \{[^\n]*endVoiceTurn\(\)/);
  assert.match(chat, /S\.turn !== before\) S\.turn\.voice = true/);
  const src = chat.slice(chat.indexOf("function endVoiceTurn"), chat.indexOf("async function setupVoice"));
  const run = (turn) => {
    const S = { turn }, calls = [];
    new Function("S", "addMessage", "setBusy", "VOICE_LOST", src + "endVoiceTurn();")(S, (k) => calls.push(k), (b) => calls.push(b), "lost");
    return calls;
  };
  let removed = 0;
  assert.deepEqual(run({ voice: true, node: { dataset: { pending: "1" }, remove: () => removed++ } }), ["error", false]);
  assert.equal(removed, 1);
  assert.deepEqual(run({ node: null }), []);
  assert.deepEqual(run(null), []);
});
