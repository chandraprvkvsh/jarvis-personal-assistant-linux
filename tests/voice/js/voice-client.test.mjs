// Contract test for VoiceClient with fake browser globals. Run: node voice-client.test.mjs
import assert from 'node:assert/strict';

const sockets = [];
class FakeWS {
  static OPEN = 1;
  constructor(url) { this.url = url; this.readyState = 0; this.sent = []; sockets.push(this); queueMicrotask(() => { this.readyState = 1; this.onopen?.(); }); }
  send(d) { this.sent.push(d); }
  close(code) { this.readyState = 3; this.onclose?.({ code }); }
  server(obj) { this.onmessage?.({ data: JSON.stringify(obj) }); }
}
class FakeNode { constructor() { this.port = { postMessage() {}, onmessage: null }; } connect() {} }
class FakeCtx {
  static beeps = 0;
  constructor() { this.state = 'running'; this.audioWorklet = { addModule: async () => {} }; this.destination = {}; }
  createMediaStreamSource() { return { connect() {} }; }
  resume() { this.state = 'running'; this.onstatechange?.(); return Promise.resolve(); }
  get currentTime() { return 0; }
  createOscillator() { FakeCtx.beeps++; return { frequency: {}, connect() {}, start() {}, stop() {} }; }
  createGain() { return { gain: { setValueAtTime() {}, exponentialRampToValueAtTime() {} }, connect() {} }; }
  close() { return Promise.resolve(); }
}
const track = { stop() {} };
function setup({ secure = true, getUserMedia } = {}) {
  sockets.length = 0;
  Object.defineProperty(globalThis, 'isSecureContext', { value: secure, configurable: true });
  Object.defineProperty(globalThis, 'navigator', { value: { mediaDevices: { getUserMedia: getUserMedia || (async () => ({ getTracks: () => [track] })) } }, configurable: true });
  Object.defineProperty(globalThis, 'location', { value: { protocol: 'http:', host: '127.0.0.1:8780' }, configurable: true });
  globalThis.AudioContext = FakeCtx; globalThis.AudioWorkletNode = FakeNode; globalThis.WebSocket = FakeWS;
}

const { VoiceClient, VoiceError } = await import('../../../src/personal_assistant/web/static/voice/voice-client.js');

// isSupported
setup();
assert.equal(VoiceClient.isSupported(), true);
setup({ secure: false });
assert.equal(VoiceClient.isSupported(), false);
assert.match(VoiceClient.unsupportedReason(), /secure page/);
setup(); delete globalThis.AudioWorkletNode;
assert.match(VoiceClient.unsupportedReason(), /cannot do voice/);

// permission denied -> error event, state error, readable message
setup({ getUserMedia: async () => { const e = new Error('x'); e.name = 'NotAllowedError'; throw e; } });
{
  const v = new VoiceClient({ conversationId: 'c1' });
  const errors = []; v.on('error', (d) => errors.push(d));
  await assert.rejects(() => v.pttDown(), (e) => e instanceof VoiceError && e.code === 'permission_denied' && /permission was denied/.test(e.message));
  assert.equal(errors[0].code, 'permission_denied'); assert.equal(v.state, 'error');
}
// insecure context
setup({ secure: false });
{
  const v = new VoiceClient({ conversationId: 'c1' });
  await assert.rejects(() => v.pttDown(), (e) => e.code === 'insecure_context');
}

// full flow, both listener forms, aliases
setup();
{
  const v = new VoiceClient({ conversationId: 'conv-1', mode: 'ptt' });
  const states = [], viaOn = [], viaAdd = [], events = [], levels = [], chat = [];
  v.on('state', (s) => states.push(s));
  v.on('transcript', (t) => viaOn.push(t));
  v.addEventListener('transcript', (e) => viaAdd.push(e.detail));
  v.on('event', (e) => events.push(e.type)); v.on('chat', (e) => chat.push(e.type));
  v.on('level', (l) => levels.push(l));
  const down = v.startTalking();           // alias; connects lazily, like the chat page expects
  await new Promise((r) => setTimeout(r, 5));
  const ws = sockets[0];
  assert.equal(ws.url, 'ws://127.0.0.1:8780/ws/voice');
  assert.deepEqual(JSON.parse(ws.sent[0]), { type: 'hello', mode: 'ptt', conversation_id: 'conv-1', sample_rate: 16000 });
  ws.server({ type: 'ready', mode: 'ptt', output_sample_rate: 24000 });
  await down;
  assert.equal(v.state, 'listening');
  assert.equal(JSON.parse(ws.sent.at(-1)).type, 'ptt_down');
  v.stopTalking();
  assert.equal(v.state, 'transcribing'); assert.equal(JSON.parse(ws.sent.at(-1)).type, 'ptt_up');
  ws.server({ type: 'transcript', text: 'add a task', final: true });
  assert.equal(v.state, 'thinking');
  assert.deepEqual(viaOn, [{ text: 'add a task', final: true }]); assert.deepEqual(viaAdd, viaOn);
  ws.server({ type: 'text_delta', turn_id: 't', text: 'ok' });
  assert.deepEqual(events, ['text_delta']); assert.deepEqual(chat, ['text_delta']);   // passthrough, once
  ws.server({ type: 'tts_begin', utterance_id: 1, sample_rate: 24000 });
  assert.equal(v.state, 'speaking');
  // a late audio frame of a cancelled utterance is dropped
  ws.server({ type: 'tts_cancel', utterance_id: 1 });
  const frame = new ArrayBuffer(12); new DataView(frame).setUint32(0, 1, true);
  const pushed = []; v.player = { port: { postMessage: (m) => pushed.push(m) } };
  ws.onmessage({ data: frame });
  assert.equal(pushed.filter((m) => m.type === 'push').length, 0);
  v._onMicFrame({ pcm: new ArrayBuffer(640), rms: 0.1 });
  assert.ok(levels.length === 1 && levels[0] >= 0 && levels[0] <= 1);
  assert.ok(['idle', 'listening', 'transcribing', 'thinking', 'speaking', 'error'].includes(v.state));
  assert.equal(typeof v.isSupported(), 'boolean');
  // the user said "stop": what is queued here is dropped at once, late frames too
  ws.server({ type: 'tts_begin', utterance_id: 2, sample_rate: 24000 });
  ws.server({ type: 'stop_heard' });
  assert.equal(v.state, 'idle'); assert.equal(pushed.at(-1).type, 'flush');
  new DataView(frame).setUint32(0, 2, true); ws.onmessage({ data: frame });
  assert.equal(pushed.filter((m) => m.type === 'push').length, 0);
  v.stop();
  assert.equal(v.state, 'idle');
}

// playback acks, output_ok, honest mic indicator, earcons
setup();
{
  const v = new VoiceClient({ conversationId: 'conv-2' });
  const mics = [], outs = [];
  v.on('mic', (m) => mics.push(m)); v.on('output', (o) => outs.push(o));
  FakeCtx.beeps = 0;
  const down = v.pttDown();
  await new Promise((r) => setTimeout(r, 5));
  const ws = sockets[0];
  ws.server({ type: 'ready', mode: 'ptt', output_sample_rate: 24000 });
  await down;
  const sent = () => ws.sent.filter((x) => typeof x === 'string').map((x) => JSON.parse(x));
  assert.deepEqual(sent().find((m) => m.type === 'output_ok'), { type: 'output_ok', ok: true });
  assert.deepEqual(outs.at(-1), { ok: true });
  assert.ok(mics.some((m) => m.open && !m.sending) && mics.at(-1).open && mics.at(-1).sending);   // open, then sending
  assert.equal(FakeCtx.beeps, 1);                                                                 // listen-start earcon
  v.pttUp(); assert.equal(FakeCtx.beeps, 2); assert.equal(mics.at(-1).sending, false);
  // utterance 5: two chunks arrive, tts_end, then the worklet finishes them: only then `played` is sent
  ws.server({ type: 'tts_begin', utterance_id: 5, sample_rate: 24000 });
  const frame = (n) => { const b = new ArrayBuffer(12); new DataView(b).setUint32(0, 5, true); new DataView(b).setUint32(4, n, true); return b; };
  v.player = { port: { postMessage() {} } };
  ws.onmessage({ data: frame(0) }); ws.onmessage({ data: frame(1) });
  ws.server({ type: 'tts_end', utterance_id: 5 });
  assert.equal(sent().filter((m) => m.type === 'played').length, 0);       // server finished sending, audio still playing
  v._done.set(5, 1); v._checkPlayed(5); assert.equal(sent().filter((m) => m.type === 'played').length, 0);
  v._done.set(5, 2); v._checkPlayed(5);
  assert.deepEqual(sent().filter((m) => m.type === 'played'), [{ type: 'played', utterance_id: 5 }]);
  // a cancelled utterance is never reported as played
  ws.server({ type: 'tts_begin', utterance_id: 6, sample_rate: 24000 });
  ws.onmessage({ data: (() => { const b = new ArrayBuffer(12); new DataView(b).setUint32(0, 6, true); return b; })() });
  ws.server({ type: 'tts_cancel', utterance_id: 6 }); ws.server({ type: 'tts_end', utterance_id: 6 });
  assert.equal(sent().filter((m) => m.type === 'played' && m.utterance_id === 6).length, 0);
  // suspended output (background tab) is reported as output_ok false
  v.outCtx.state = 'suspended'; v.outCtx.onstatechange();
  assert.deepEqual(sent().filter((m) => m.type === 'output_ok').at(-1), { type: 'output_ok', ok: false });
  v.stop();
  assert.equal(mics.at(-1).open, false);
  // earcons can be muted
  const quiet = new VoiceClient({ conversationId: 'c', earcons: false }); FakeCtx.beeps = 0; quiet.outCtx = new FakeCtx(); quiet._beep(880);
  assert.equal(FakeCtx.beeps, 0);
}
// push-to-talk: the microphone is open only while the button is held; the connection stays
{
  let opened = 0, stopped = 0, grant = null;
  const stream = () => ({ getTracks: () => [{ stop() { stopped++; } }] });
  const tick = () => new Promise((r) => setTimeout(r, 5));
  setup({ getUserMedia: async () => { opened++; return stream(); } });
  const v = new VoiceClient({ conversationId: 'conv-3' });
  const closes = [], errors = [], events = []; let mic = {};
  v.on('mic', (m) => { mic = m; }); v.on('close', (c) => closes.push(c)); v.on('error', (e) => errors.push(e)); v.on('event', (e) => events.push(e));
  const down = v.pttDown(); await tick();
  const ws = sockets[0]; ws.server({ type: 'ready' }); await down;
  const types = () => ws.sent.filter((x) => typeof x === 'string').map((x) => JSON.parse(x).type);
  assert.deepEqual(mic, { open: true, sending: true });
  v.pttUp();
  assert.deepEqual(mic, { open: false, sending: false }); assert.equal(stopped, 1);
  assert.equal(v.stream, null); assert.equal(v.micCtx, null); assert.equal(v.ws, ws); assert.ok(v.outCtx);
  // the next press opens it again on the same connection
  await v.pttDown();
  assert.equal(opened, 2); assert.equal(sockets.length, 1); assert.equal(mic.open, true);
  v.pttUp(); assert.equal(stopped, 2);
  // released while the browser is still opening it: closed as soon as it arrives, and nothing is sent
  navigator.mediaDevices.getUserMedia = () => new Promise((r) => { grant = () => r(stream()); });
  const before = types().length;
  const late = v.pttDown(); v.pttUp(); grant(); await late;
  assert.equal(stopped, 3); assert.equal(mic.open, false); assert.equal(v.stream, null); assert.equal(v.state, 'idle');
  assert.equal(types().length, before);
  // technical server errors are put in plain words
  const debug = console.debug; console.debug = () => {};
  ws.server({ type: 'error', code: 'voice_error', message: 'Voice turn failed: KeyError' });
  console.debug = debug;
  assert.doesNotMatch(errors.at(-1).message, /KeyError/); assert.doesNotMatch(events.at(-1).message, /KeyError/);
  // a dropped connection is reported as lost; stop() is not
  ws.close(1006);
  assert.deepEqual(closes.at(-1), { code: 1006, lost: true }); assert.equal(v.ws, null);
  navigator.mediaDevices.getUserMedia = async () => stream();
  const again = v.pttDown(); await tick(); sockets[1].server({ type: 'ready' }); await again;
  v.stop();
  assert.equal(closes.at(-1).lost, false); assert.equal(mic.open, false);
}
console.log('ok');
