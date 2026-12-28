// Microphone AudioWorklet: downsample to 16 kHz and post 20 ms PCM16 frames (640 bytes) to the main thread.
// Loaded with audioWorklet.addModule(); the module cannot import (worklet scope), so the resampler is repeated.
class MicProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000; // sampleRate is a worklet global
    this.acc = 0; this.count = 0; this.pos = 0;
    this.frame = new Int16Array(320);
    this.filled = 0;
    this.sumSq = 0;
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    for (let i = 0; i < ch.length; i++) {
      this.acc += ch[i]; this.count += 1; this.pos += 1;
      if (this.pos >= this.ratio) {
        const v = Math.max(-1, Math.min(1, this.acc / this.count));
        this.frame[this.filled++] = Math.round(v * 32767);
        this.sumSq += v * v;
        this.pos -= this.ratio; this.acc = 0; this.count = 0;
        if (this.filled === 320) {
          const rms = Math.sqrt(this.sumSq / 320);
          const buf = this.frame.buffer.slice(0);
          this.port.postMessage({ pcm: buf, rms }, [buf]);
          this.filled = 0; this.sumSq = 0;
        }
      }
    }
    return true;
  }
}
registerProcessor('pa-mic', MicProcessor);
