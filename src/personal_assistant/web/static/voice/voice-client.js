// VoiceClient: microphone capture, /ws/voice transport and gapless playback with cancel.
// Plain ES module, no build step, no inline script (strict CSP: script-src 'self', worker-src 'self').
//
// STABLE API (the chat page uses both the `on` and the `addEventListener` forms, and pttDown/pttUp):
//
//   import { VoiceClient } from '/static/voice/voice-client.js';
//   VoiceClient.isSupported()            -> boolean; VoiceClient.unsupportedReason() -> string ('' when supported)
//   const v = new VoiceClient({ conversationId, mode: 'ptt' | 'handsfree', url? });
//   v.on(name, fn) / v.off(name, fn)     fn receives the event detail         (returns v)
//   v.addEventListener(name, (e) => e.detail)                                  (standard EventTarget)
//   await v.start()                      connect (hands-free also opens the microphone); pttDown() calls it when needed
//   await v.pttDown(); v.pttUp()         aliases: startTalking() / stopTalking()
//   v.bargeIn(); v.stopSpeaking(); await v.setMode(mode); v.stop()  (stop = disconnect)
//
// Besides events, the client tells the server `played{utterance_id}` when an utterance has really finished playing and
// `output_ok{ok}` when output availability changes. Earcons (short tones) mark listen start and stop; pass earcons:false to mute.
// Events (detail in parentheses):
//   state       'idle' | 'listening' | 'transcribing' | 'thinking' | 'speaking' | 'error'
//   transcript  {text, final}           (the server sends final transcripts; `final:false` is reserved for partials)
//   event       a ChatEvent from the assistant (turn_started, text_delta, tool_started, approval_required, tool_result,
//               turn_done, error, crisis, state). The same object is also emitted as 'chat'.
// In push-to-talk the microphone is open only while the button is held: pttDown() opens it, pttUp() closes it. The socket
// and the audio output stay, so the reply can still be heard.
//   mic         {open, sending}         honest microphone indicator: `open` = the capture stream is live, `sending` = audio is
//                                       being sent to the server right now (show the mic as active only when both are true)
//   output      {ok}                    false when the output AudioContext is not running (for example a background tab)
//   level       number 0..1, smoothed microphone level (drive an orb animation with it)
//   tts_begin / tts_end / tts_cancel    {utterance_id, ...}
//   vad         {speaking}              (hands-free)
//   ready       {mode, output_sample_rate}
//   error       {code, message}         codes: insecure_context, unsupported, permission_denied, no_microphone,
//                                       mic_failed, mic_lost, audio_failed, socket_error, voice_unavailable, plus server error codes
//   close       {code, lost}            `lost` = a working connection ended without stop() being called
import { FRAME_SAMPLES, INPUT_RATE, OUTPUT_RATE, UtteranceGate, parseAudioFrame } from './protocol.js';

const CHAT_TYPES = new Set([
  'turn_started', 'thinking', 'text_delta', 'tool_started', 'approval_required',
  'tool_result', 'turn_done', 'error', 'crisis', 'state',
]);

const MESSAGES = {
  insecure_context: 'Voice needs a secure page. Open the assistant from its usual address on this computer, or type instead.',
  unsupported: 'This browser cannot do voice here. Use an up-to-date Chrome, Edge or Firefox, or type instead.',
  permission_denied: 'Microphone permission was denied. Allow the microphone for this site in the browser, then try again.',
  no_microphone: 'No microphone was found. Connect one and try again, or type instead.',
  mic_failed: 'The microphone could not be opened. Close other apps that use it and try again, or type instead.',
  mic_lost: 'The microphone stopped. Check that it is connected and allowed for this site, then try again.',
  audio_failed: 'Voice could not start on this page. Reload the page and try again, or type instead.',
  socket_error: 'Could not connect to voice. Check that Jarvis is running and try again, or type instead.',
};

// Server errors whose text is technical (an exception name or an engine message): the page shows these words instead.
const SERVER_MESSAGES = {
  voice_unavailable: 'Voice is not available right now. You can type instead.',
  voice_error: 'Something went wrong with that spoken request. Try again, or type it.',
  tts_failed: 'Jarvis could not say the reply aloud. Read it on the page.',
};
const inPlainWords = (msg) => {
  if (msg.type !== 'error' || !Object.hasOwn(SERVER_MESSAGES, msg.code)) return msg;
  console.debug('voice:', msg.code, msg.message);
  return { ...msg, message: SERVER_MESSAGES[msg.code] };
};

export class VoiceError extends Error {
  constructor(code, message) { super(message || MESSAGES[code] || code); this.code = code; }
}

export class VoiceClient extends EventTarget {
  static unsupportedReason(env = globalThis) {
    if (!env.isSecureContext) return MESSAGES.insecure_context;
    const ok = env.navigator?.mediaDevices?.getUserMedia && env.AudioContext && env.AudioWorkletNode && env.WebSocket;
    return ok ? '' : MESSAGES.unsupported;
  }
  static isSupported(env = globalThis) { return VoiceClient.unsupportedReason(env) === ''; }

  constructor({ conversationId, mode = 'ptt', url = null, earcons = true } = {}) {
    super();
    this.earcons = earcons;
    this._pushed = new Map(); this._done = new Map(); this._ended = new Set();
    this._outOk = null; this._micOpen = false;
    this.conversationId = conversationId;
    this.mode = mode;
    this.url = url || `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/voice`;
    this.gate = new UtteranceGate();
    this.lastUtterance = 0;
    this.ws = null;
    this.micCtx = null;
    this.outCtx = null;
    this.player = null;
    this.stream = null;
    this.state = 'idle';
    this._sending = false; // microphone frames are sent only while the button is held (ptt) or in hands-free mode
    this._starting = null;
    this._level = 0;
    this._timer = null;
    this._speaking = false;
    this._held = false;
    this._pending = [];
    this._press = 0; // the latest button press; an older pttDown() that is still waiting gives way to it
    this._micGen = 0; // changes when the microphone is closed, so an opening that is still waiting closes itself
    this._draining = null;
  }

  get sending() { return this._sending; }
  set sending(v) { if (v !== this._sending) { this._sending = v; this._emitMic(); } }
  _emitMic() { this._emit('mic', { open: this._micOpen, sending: this._sending }); }

  isSupported() { return VoiceClient.isSupported(); }

  // -- playback acks and earcons ----------------------------------------------------------------------------
  _reportOutput() {
    const ok = !!this.outCtx && this.outCtx.state === 'running';
    if (ok === this._outOk) return;
    this._outOk = ok;
    this._emit('output', { ok });
    this._send({ type: 'output_ok', ok });
  }
  _checkPlayed(utt) {
    if (!this._ended.has(utt)) return;
    if ((this._done.get(utt) || 0) < (this._pushed.get(utt) || 0)) return;
    this._ended.delete(utt); this._pushed.delete(utt); this._done.delete(utt);
    this._send({ type: 'played', utterance_id: utt });
  }
  _forget(utt) { this._ended.delete(utt); this._pushed.delete(utt); this._done.delete(utt); }
  _beep(freq) {
    if (!this.earcons || !this.outCtx || this.outCtx.state !== 'running') return;
    const t = this.outCtx.currentTime;
    const osc = this.outCtx.createOscillator(); const g = this.outCtx.createGain();
    osc.frequency.value = freq; g.gain.setValueAtTime(0.0001, t);
    g.gain.exponentialRampToValueAtTime(0.06, t + 0.01); g.gain.exponentialRampToValueAtTime(0.0001, t + 0.09);
    osc.connect(g); g.connect(this.outCtx.destination); osc.start(t); osc.stop(t + 0.1);
  }

  // -- events -----------------------------------------------------------------------------------------------
  on(name, fn) {
    const wrapped = (e) => fn(e.detail);
    (this._listeners ||= new Map()).set(fn, [name, wrapped]);
    this.addEventListener(name, wrapped);
    return this;
  }
  off(name, fn) {
    const entry = this._listeners?.get(fn);
    if (entry && entry[0] === name) { this.removeEventListener(name, entry[1]); this._listeners.delete(fn); }
    return this;
  }
  _emit(name, detail) { this.dispatchEvent(new CustomEvent(name, { detail })); }
  _setState(s) {
    clearTimeout(this._timer);
    if (s !== this.state) { this.state = s; this._emit('state', s); }
    // Safety nets: an empty transcript or a turn without speech must not leave the UI stuck.
    if (s === 'transcribing') this._timer = setTimeout(() => this._setState('idle'), 8000);
  }
  _fail(code, message) {
    const err = new VoiceError(code, message);
    this._emit('error', { code: err.code, message: err.message });
    this._setState('error');
    return err;
  }

  // -- connect ----------------------------------------------------------------------------------------------
  async start() {
    if (this._starting) return this._starting; // first: the socket exists before the server is ready
    if (this.ws) return;
    this._starting = this._start().finally(() => { this._starting = null; });
    return this._starting;
  }

  _check() {
    if (!globalThis.isSecureContext) throw this._fail('insecure_context');
    if (VoiceClient.unsupportedReason()) throw this._fail('unsupported');
  }

  // -- microphone -------------------------------------------------------------------------------------------
  /** Opens the microphone. False when it was released (or opened again) while the browser was still opening it. */
  async _openMic() {
    if (this.stream && this._micOpen) return true;
    this._check();
    this._closeMic(); // an opening that is still waiting, or a microphone that was unplugged
    const gen = this._micGen;
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
    } catch (e) {
      const name = e?.name || '';
      if (name === 'NotAllowedError' || name === 'SecurityError') throw this._fail('permission_denied');
      if (name === 'NotFoundError' || name === 'OverconstrainedError') throw this._fail('no_microphone');
      console.debug('voice: microphone', e);
      throw this._fail('mic_failed');
    }
    if (gen !== this._micGen) { stream.getTracks().forEach((t) => t.stop()); return false; }
    this.stream = stream;
    try {
      const ctx = this.micCtx = new AudioContext({ latencyHint: 'interactive' });
      await ctx.audioWorklet.addModule(new URL('./mic-worklet.js', import.meta.url));
      if (gen !== this._micGen) return false; // _closeMic() already stopped this stream
      const mic = new AudioWorkletNode(ctx, 'pa-mic');
      mic.port.onmessage = (e) => { if (gen === this._micGen) this._onMicFrame(e.data); };
      ctx.createMediaStreamSource(stream).connect(mic); // not connected to the destination: no mic monitoring
    } catch (e) {
      if (gen !== this._micGen) return false;
      this._closeMic();
      console.debug('voice: microphone audio', e);
      throw this._fail('audio_failed');
    }
    stream.getTracks().forEach((t) => { t.onended = () => { if (gen === this._micGen) { this._closeMic(); this._fail('mic_lost'); } }; });
    this._micOpen = true; this._emitMic();
    return true;
  }

  _closeMic() {
    this._micGen++;
    this.stream?.getTracks().forEach((t) => t.stop());
    this.micCtx?.close().catch(() => {});
    this.stream = null; this.micCtx = null;
    this._level = 0;
    if (this._micOpen) { this._micOpen = false; this._emitMic(); }
  }

  async _start() {
    this._check();
    if (this.mode === 'handsfree' && !(await this._openMic())) return; // stopped meanwhile
    try {
      const out = this.outCtx = new AudioContext({ sampleRate: OUTPUT_RATE, latencyHint: 'interactive' });
      await out.audioWorklet.addModule(new URL('./playback-worklet.js', import.meta.url));
      if (this.outCtx !== out) return; // stop() was called meanwhile
      this.player = new AudioWorkletNode(out, 'pa-playback');
      this.player.connect(out.destination);
      this.player.port.onmessage = (e) => {
        if (e.data.type === 'idle' && this._speaking) { this._speaking = false; this._setState('idle'); }
        else if (e.data.type === 'chunk_done') { this._done.set(e.data.utt, (this._done.get(e.data.utt) || 0) + 1); this._checkPlayed(e.data.utt); }
      };
      out.onstatechange = () => { if (this.outCtx === out) this._reportOutput(); };
      await this._open();
    } catch (e) {
      this._teardown(false);
      if (e instanceof VoiceError) { this._setState('idle'); throw e; }
      console.debug('voice: audio output', e);
      throw this._fail('audio_failed');
    }
    if (this.state !== 'listening') this._setState('idle');
    if (this.mode === 'handsfree') this.sending = true;
  }

  _open() {
    return new Promise((resolve, reject) => {
      const ws = new WebSocket(this.url);
      ws.binaryType = 'arraybuffer';
      this.ws = ws;
      let opened = false;
      let failure = null; // a server error sent just before it closed the socket
      ws.onopen = () => ws.send(JSON.stringify({
        type: 'hello', mode: this.mode, conversation_id: this.conversationId, sample_rate: INPUT_RATE,
      }));
      ws.onmessage = (e) => {
        if (typeof e.data === 'string') {
          const msg = inPlainWords(JSON.parse(e.data));
          if (msg.type === 'ready') { opened = true; this._outOk = null; this._reportOutput(); resolve(); }
          else if (!opened && msg.type === 'error') failure = new VoiceError(msg.code, msg.message);
          this._onJson(msg);
        } else {
          this._onAudio(e.data);
        }
      };
      ws.onerror = () => { if (!opened) reject(new VoiceError('socket_error')); };
      ws.onclose = (e) => {
        const current = this.ws === ws; // false after stop(): a late close must not end a newer connection
        this._emit('close', { code: e.code, lost: current && opened });
        if (!opened) reject(failure || new VoiceError('socket_error'));
        if (current) this._teardown(true);
      };
    });
  }

  _onJson(msg) {
    switch (msg.type) {
      case 'ready': this._emit('ready', msg); break;
      case 'vad':
        this._emit('vad', { speaking: !!msg.speaking });
        if (this.mode === 'handsfree') this._setState(msg.speaking ? 'listening' : 'transcribing');
        break;
      case 'transcript':
        this._emit('transcript', { text: msg.text, final: !!msg.final });
        if (msg.final) this._setState('thinking');
        break;
      case 'tts_begin':
        this.lastUtterance = Math.max(this.lastUtterance, msg.utterance_id);
        this._speaking = true;
        if (this.outCtx?.state === 'suspended') this.outCtx.resume().then(() => this._reportOutput()).catch(() => {});
        this._reportOutput();
        this._setState('speaking');
        this._emit('tts_begin', msg);
        break;
      case 'tts_end': this._emit('tts_end', msg);
        if (!this.gate.cancelled.has(msg.utterance_id)) { this._ended.add(msg.utterance_id); this._checkPlayed(msg.utterance_id); }
        break;
      case 'stop_heard': // the user said "stop": also what is already here and not played yet
        this._flushLocal();
        this._setState('idle');
        break;
      case 'tts_cancel':
        this.gate.cancel(msg.utterance_id);
        this._forget(msg.utterance_id);
        this.player?.port.postMessage({ type: 'cancel', utt: msg.utterance_id });
        this._emit('tts_cancel', msg);
        break;
      default:
        if (CHAT_TYPES.has(msg.type)) {
          if (msg.type === 'error') this._emit('error', { code: msg.code, message: msg.message });
          this._emit('event', msg);
          this._emit('chat', msg);
          if (msg.type === 'turn_done' && this.state === 'thinking') {
            clearTimeout(this._timer);
            this._timer = setTimeout(() => this._setState('idle'), 3000); // unless speech starts
          }
        }
    }
  }

  _onAudio(buffer) {
    const f = parseAudioFrame(buffer);
    if (!f || !this.gate.accepts(f.utteranceId)) return; // malformed or from a cancelled utterance: drop
    this.lastUtterance = Math.max(this.lastUtterance, f.utteranceId);
    this._pushed.set(f.utteranceId, (this._pushed.get(f.utteranceId) || 0) + 1);
    this._emit('audio', { utterance_id: f.utteranceId, seq: f.seq, samples: f.samples.length });
    this.player.port.postMessage({ type: 'push', utt: f.utteranceId, samples: f.samples }, [f.samples.buffer]);
    if (this.outCtx.state === 'suspended') this.outCtx.resume();
  }

  _onMicFrame({ pcm, rms }) {
    this._level = Math.min(1, this._level * 0.6 + Math.min(1, rms * 5) * 0.4);
    this._emit('level', this._level);
    if (this._held && !this.sending) {
      if (this._pending.length < 500) this._pending.push(pcm); // connecting or catching up (see pttDown)
    } else if (this.sending && this.ws && this.ws.readyState === WebSocket.OPEN && pcm.byteLength === FRAME_SAMPLES * 2) {
      this.ws.send(pcm);
    }
  }

  _send(obj) { if (this.ws && this.ws.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify(obj)); }

  _flushLocal() {
    // Silence at once, without waiting for the server round trip; late frames of these utterances are dropped.
    this.gate.cancelUpTo(this.lastUtterance);
    this.player?.port.postMessage({ type: 'flush' });
    this._pushed.clear(); this._done.clear(); this._ended.clear();
    this._speaking = false;
  }

  // -- controls ---------------------------------------------------------------------------------------------
  async pttDown() {
    // The microphone opens first. Frames spoken while the connection is still being set up (engine load) are kept
    // and sent right after the socket is ready, so the start of the first sentence is not lost.
    const press = ++this._press;
    const pending = this._pending = [];
    this._held = true;
    this._setState('listening');
    const heard = await this._openMic();
    if (press !== this._press) return; // pressed again meanwhile: that press does the work
    if (!heard) { this._setState('idle'); return; } // released before the microphone was open: nothing was recorded
    if (this.micCtx?.state === 'suspended') await this.micCtx.resume();
    await this.start();
    while (this._draining) await this._draining; // an earlier press may still be sending its last words
    if (!this.ws) return; // the connection ended meanwhile
    if (!pending.length && (!this._held || press !== this._press)) {
      if (press === this._press) this._setState('idle');
      return;
    }
    if (this.outCtx?.state === 'suspended') this.outCtx.resume().catch(() => {}); // a press may unblock the sound
    this._flushLocal();
    this._send({ type: 'ptt_down' });
    this._beep(880);
    this._draining = this._drain(pending); // paced and coalesced: the server allows 60 messages/s of up to 4096 bytes
    await this._draining;
    this._draining = null;
    if (!this.ws) return;
    const current = press === this._press;
    if (current && this._held) { this.sending = true; return; }
    this._send({ type: 'ptt_up' }); // released while connecting
    if (current) this._setState('transcribing');
  }
  async _drain(pending) {
    // 6 x 640 bytes = 3840 bytes per message, one message per 30 ms: catches up at 3x real time, ~33 messages/s.
    while (pending.length && this.ws && this.ws.readyState === WebSocket.OPEN) {
      const group = pending.splice(0, 6);
      const out = new Uint8Array(group.reduce((n, f) => n + f.byteLength, 0));
      let at = 0;
      for (const f of group) { out.set(new Uint8Array(f), at); at += f.byteLength; }
      this.ws.send(out.buffer);
      await new Promise((r) => setTimeout(r, 30));
    }
  }
  pttUp() {
    this._held = false;
    const wasSending = this.sending;
    this.sending = false;
    if (this.mode !== 'handsfree') this._closeMic(); // also while still connecting: no recording after the release
    if (!this.ws || !wasSending) return; // still connecting: pttDown() finishes the job
    this._send({ type: 'ptt_up' });
    this._beep(587);
    this._setState('transcribing');
  }
  startTalking() { return this.pttDown(); }
  stopTalking() { return this.pttUp(); }
  bargeIn() { this._flushLocal(); this._send({ type: 'barge_in' }); this._setState('idle'); }
  stopSpeaking() { this._flushLocal(); this._send({ type: 'stop' }); this._setState('idle'); }
  async setMode(mode) {
    this.mode = mode;
    if (mode === 'handsfree') { if (!(await this._openMic())) return; } else if (!this._held) this._closeMic();
    await this.start();
    this.sending = mode === 'handsfree' && !!this.ws;
    if (mode === 'handsfree' && this.micCtx?.state === 'suspended') await this.micCtx.resume();
    this._send({ type: 'hello', mode, conversation_id: this.conversationId, sample_rate: INPUT_RATE });
  }

  _teardown(announce) {
    this.sending = false;
    this._held = false;
    clearTimeout(this._timer);
    this._closeMic();
    this._outOk = null;
    this.outCtx?.close().catch(() => {});
    const ws = this.ws;
    this.ws = null; this.outCtx = null; this.player = null;
    if (ws && ws.readyState <= WebSocket.OPEN) ws.close(1000);
    if (announce && this.state !== 'error') this._setState('idle');
  }

  stop() { try { this._send({ type: 'stop' }); } finally { this._teardown(true); } }
}
