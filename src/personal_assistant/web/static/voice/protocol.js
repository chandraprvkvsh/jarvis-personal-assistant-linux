// Pure helpers for the /ws/voice protocol. No DOM, no audio APIs: importable from node tests.

export const INPUT_RATE = 16000;
export const OUTPUT_RATE = 24000;
export const FRAME_SAMPLES = 320; // 20 ms at 16 kHz = 640 bytes (limit is 4096 bytes, 60 frames per second)

/** Parse a server binary frame: u32 LE utterance_id, u32 LE seq, then PCM16 LE mono. Returns null when malformed. */
export function parseAudioFrame(buffer) {
  if (!(buffer instanceof ArrayBuffer) || buffer.byteLength < 8 || (buffer.byteLength - 8) % 2 !== 0) return null;
  const view = new DataView(buffer);
  const utteranceId = view.getUint32(0, true);
  const seq = view.getUint32(4, true);
  const n = (buffer.byteLength - 8) / 2;
  const samples = new Float32Array(n);
  for (let i = 0; i < n; i++) samples[i] = view.getInt16(8 + i * 2, true) / 32768;
  return { utteranceId, seq, samples };
}

/** Float32 [-1, 1] to PCM16 little-endian bytes. */
export function floatToPcm16(samples) {
  const out = new ArrayBuffer(samples.length * 2);
  const view = new DataView(out);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(i * 2, Math.round(s * 32767), true);
  }
  return out;
}

/** Streaming box-filter downsampler from `inRate` to 16 kHz. Call push() with blocks; it returns finished samples. */
export class Downsampler {
  constructor(inRate, outRate = INPUT_RATE) {
    this.ratio = inRate / outRate;
    this.acc = 0;
    this.count = 0;
    this.pos = 0; // fractional position inside the current output sample
  }
  push(input) {
    const out = [];
    for (let i = 0; i < input.length; i++) {
      this.acc += input[i];
      this.count += 1;
      this.pos += 1;
      if (this.pos >= this.ratio) {
        out.push(this.acc / this.count);
        this.pos -= this.ratio;
        this.acc = 0;
        this.count = 0;
      }
    }
    return Float32Array.from(out);
  }
}

/** Tracks which utterances were cancelled so late binary frames can be dropped. */
export class UtteranceGate {
  constructor() {
    this.cancelled = new Set();
    this.floor = 0; // frames of utterances <= floor are dropped
  }
  cancel(id) { this.cancelled.add(id); }
  cancelUpTo(id) { this.floor = Math.max(this.floor, id); }
  accepts(id) { return id > this.floor && !this.cancelled.has(id); }
}
