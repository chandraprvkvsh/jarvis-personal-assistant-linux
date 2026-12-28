// Playback AudioWorklet: a queue of Float32 chunks tagged with an utterance id, with cancel and flush.
// Messages in: {type:'push', utt, samples}, {type:'cancel', utt}, {type:'flush'}. Messages out: {type:'idle'}, {type:'chunk_done', utt} (one per chunk fully played).
class PlaybackProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = []; // {utt, samples, pos}
    this.playing = false;
    this.port.onmessage = (e) => {
      const m = e.data;
      if (m.type === 'push') this.queue.push({ utt: m.utt, samples: m.samples, pos: 0 });
      else if (m.type === 'cancel') this.queue = this.queue.filter((c) => c.utt !== m.utt);
      else if (m.type === 'flush') this.queue = [];
    };
  }
  process(_inputs, outputs) {
    const out = outputs[0][0];
    let i = 0;
    while (i < out.length && this.queue.length) {
      const c = this.queue[0];
      const n = Math.min(out.length - i, c.samples.length - c.pos);
      out.set(c.samples.subarray(c.pos, c.pos + n), i);
      c.pos += n; i += n;
      if (c.pos >= c.samples.length) { this.queue.shift(); this.port.postMessage({ type: 'chunk_done', utt: c.utt }); }
    }
    for (; i < out.length; i++) out[i] = 0;
    const active = this.queue.length > 0;
    if (this.playing && !active) this.port.postMessage({ type: 'idle' });
    this.playing = active;
    return true;
  }
}
registerProcessor('pa-playback', PlaybackProcessor);
