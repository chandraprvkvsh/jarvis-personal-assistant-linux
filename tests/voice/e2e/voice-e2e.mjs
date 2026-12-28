// Headless Chrome with a fake microphone against `pa serve --fake`. Usage: node voice-e2e.mjs <playwright-dir>
// Chrome plays the WAV given in PA_E2E_WAV as the microphone; the page uses VoiceClient (push-to-talk).
import { createRequire } from 'node:module';
const require = createRequire(process.argv[2].replace(/\/?$/, '/'));
const { chromium } = require('playwright');
const wav = process.env.PA_E2E_WAV;
const base = process.env.PA_E2E_BASE || 'http://127.0.0.1:8780'; // the test passes a free port
const browser = await chromium.launch({
  channel: 'chrome', headless: true,
  args: ['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream', `--use-file-for-fake-audio-capture=${wav}%noloop`, '--autoplay-policy=no-user-gesture-required'],
});
const ctx = await browser.newContext();
await ctx.grantPermissions(['microphone'], { origin: base });
const page = await ctx.newPage();
const errors = [];
page.on('pageerror', (e) => errors.push(e.message));
const wsLog = [];
page.on('console', (m) => wsLog.push('console: ' + m.text().slice(0, 200)));
page.on('websocket', (w) => { if (!w.url().includes('/ws/voice')) return; wsLog.push('open ' + w.url());
  const show = (d, f) => wsLog.push(typeof f.payload === 'string' ? d + ' ' + f.payload.slice(0, 160) : d + ' binary ' + f.payload.length);
  w.on('framesent', (f) => show('sent', f)); w.on('framereceived', (f) => show('recv', f));
  w.on('close', () => wsLog.push('closed')); w.on('socketerror', (e) => wsLog.push('socketerror ' + e)); });
process.on('uncaughtException', (e) => { console.error(String(e)); console.error(wsLog.join('\n')); process.exit(1); });
await page.addInitScript(() => { const c = WebSocket.prototype.close; WebSocket.prototype.close = function (...a) { console.log('WS.close ' + a.join(',') + ' ' + new Error().stack.split('\n').slice(1, 5).join(' | ')); return c.apply(this, a); }; });
await page.goto(base + '/');
const hold = Number(process.env.PA_E2E_HOLD_MS || 6000);
const result = await page.evaluate(async ({ holdMs, waitMs }) => {
  const { VoiceClient } = await import('/static/voice/voice-client.js');
  const out = { supported: VoiceClient.isSupported(), states: [], transcripts: [], events: [], audioFrames: 0, audioSamples: 0, maxLevel: 0, errors: [] };
  const c = new VoiceClient({ conversationId: 'e2e-1', mode: 'ptt' });
  c.on('state', (s) => out.states.push(s));
  c.on('transcript', (t) => out.transcripts.push(t));
  c.on('event', (e) => out.events.push(e.type + (e.text ? ':' + e.text : '')));
  c.on('audio', (a) => { out.audioFrames += 1; out.audioSamples += a.samples; });
  c.on('level', (l) => { out.maxLevel = Math.max(out.maxLevel, l); });
  c.on('error', (e) => out.errors.push(e));
  const until = (cond, ms) => new Promise((res) => { const t0 = Date.now(); const i = setInterval(() => { if (cond() || Date.now() - t0 > ms) { clearInterval(i); res(); } }, 100); });
  const t0 = Date.now(); out.trace = [];
  await c.pttDown(); out.trace.push('down ' + (Date.now() - t0) + ' held=' + c._held + ' sending=' + c.sending + ' ws=' + !!c.ws);
  await new Promise((r) => setTimeout(r, holdMs)); out.trace.push('held ' + (Date.now() - t0) + ' sending=' + c.sending + ' state=' + c.state);
  c.pttUp(); out.trace.push('up state=' + c.state);
  await until(() => out.transcripts.some((t) => t.final), waitMs);
  await until(() => out.audioFrames > 0, waitMs);
  await new Promise((r) => setTimeout(r, 1500));
  c.stop();
  return out;
}, { holdMs: hold, waitMs: Number(process.env.PA_E2E_WAIT_MS || 60000) });
await browser.close();
console.log(JSON.stringify({ result, pageErrors: errors, wsLog }));
