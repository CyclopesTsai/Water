// Development harness (not used by the page): serves the repo root to a headless Chrome, takes screenshots,
// measures frame time and compositor memory. Needs Node 22+ and Google Chrome on macOS.
//   node tools/shot.mjs <page> [--w 1440 --h 810] [--dsf 2] [--shot out.png] [--perf] [--mem] [--wait ms]
//                              [--profile srgb|display-p3-d65] [--css "rules"] [--eval "js"]
// --dsf sets the real scale factor of the window. Without it the size is emulated (--dpr), which changes media
// queries and the screenshot but NOT what the compositor draws: frame times and memory then describe a 1x screen.
import { spawn } from 'node:child_process';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
const SCRATCH = process.env.SEA_SCRATCH || os.tmpdir();
const TYPES = { '.html': 'text/html', '.css': 'text/css', '.png': 'image/png', '.webp': 'image/webp', '.svg': 'image/svg+xml', '.js': 'text/javascript', '.json': 'application/json' };

export async function session({ w = 1440, h = 810, dpr = 2, flags = [], emulate = true } = {}) {
  const srv = http.createServer((q, r) => {
    const f = path.join(ROOT, decodeURIComponent(q.url.split('?')[0]));
    if (!f.startsWith(ROOT) || !fs.existsSync(f) || fs.statSync(f).isDirectory()) { r.writeHead(404); return r.end(); }
    r.writeHead(200, { 'content-type': TYPES[path.extname(f)] || 'application/octet-stream', 'cache-control': 'no-store' });
    fs.createReadStream(f).pipe(r);
  });
  await new Promise(r => srv.listen(0, '127.0.0.1', r));
  const port = srv.address().port;
  fs.mkdirSync(SCRATCH, { recursive: true });
  const prof = fs.mkdtempSync(path.join(SCRATCH, 'chrome-prof-'));
  const p = spawn('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', ['--headless=new', '--remote-debugging-port=0',
    '--user-data-dir=' + prof, '--no-first-run', '--no-default-browser-check', '--disable-extensions', '--disable-sync',
    '--disable-background-networking', '--disable-component-update', '--hide-scrollbars', `--window-size=${w},${h}`, ...flags, 'about:blank'],
    { stdio: ['ignore', 'ignore', 'pipe'] });
  // never leave the browser behind, whatever way this process ends
  const reap = () => { try { p.kill('SIGKILL'); } catch {} };
  process.on('exit', reap);
  for (const sig of ['SIGINT', 'SIGTERM', 'SIGHUP']) process.on(sig, () => { reap(); process.exit(1); });
  const ws = await new Promise((res, rej) => { let b = ''; p.stderr.on('data', d => { b += d; const m = b.match(/ws:\/\/\S+/); if (m) res(m[0]); }); setTimeout(() => rej(new Error(b)), 15000); });
  const s = new WebSocket(ws); await new Promise(r => s.onopen = r);
  let id = 0; const pend = new Map(), ev = [];
  s.onmessage = m => { const d = JSON.parse(m.data); if (d.id) { const q = pend.get(d.id); pend.delete(d.id); d.error ? q[1](new Error(JSON.stringify(d.error))) : q[0](d.result); } else ev.forEach(f => f(d)); };
  const raw = (method, params = {}, sid) => new Promise((a, b) => { const i = ++id; pend.set(i, [a, b]); s.send(JSON.stringify({ id: i, method, params, sessionId: sid })); });
  const { targetId } = await raw('Target.createTarget', { url: 'about:blank' });
  const { sessionId } = await raw('Target.attachToTarget', { targetId, flatten: true });
  const c = (m, a) => raw(m, a, sessionId);
  await c('Page.enable'); await c('Runtime.enable');
  if (emulate) await c('Emulation.setDeviceMetricsOverride', { width: w, height: h, deviceScaleFactor: dpr, mobile: false });
  const sleep = t => new Promise(r => setTimeout(r, t));
  const trace = async (config, during) => {
    const got = []; let done; const fin = new Promise(r => done = r);
    const f = d => { if (d.method === 'Tracing.dataCollected') got.push(...d.params.value); if (d.method === 'Tracing.tracingComplete') done(); };
    ev.push(f);
    await c('Tracing.start', { transferMode: 'ReportEvents', traceConfig: config });
    await during();
    await c('Tracing.end'); await fin; ev.splice(ev.indexOf(f), 1);
    return got;
  };
  return {
    c, raw, ev, sleep, base: `http://127.0.0.1:${port}/`,
    shot: async (f, clip) => { const r = await c('Page.captureScreenshot', { format: 'png', ...(clip ? { clip: { ...clip, scale: 1 } } : {}) }); fs.writeFileSync(f, Buffer.from(r.data, 'base64')); },
    perf: async (ms = 2500) => {
      const got = await trace({ includedCategories: ['cc', 'viz', 'gpu'] }, () => sleep(ms));
      const n = got.filter(e => e.name === 'Display::DrawAndSwap' && e.ph === 'X').map(e => e.ts).sort((a, b) => a - b);
      const gaps = n.slice(1).map((t, i) => (t - n[i]) / 1000).sort((a, b) => a - b);
      return { frames: n.length, msPerFrame: +((n.at(-1) - n[0]) / 1000 / (n.length - 1)).toFixed(2), p95: +gaps[Math.floor(gaps.length * .95)]?.toFixed(2) };
    },
    mem: async () => {
      const got = await trace({ includedCategories: ['disabled-by-default-memory-infra'], excludedCategories: ['*'], memoryDumpConfig: { triggers: [] } },
        async () => { try { await c('Tracing.requestMemoryDump', { levelOfDetail: 'detailed' }); } catch (e) { console.log('dump', e.message); } });
      const sum = {};
      for (const e of got) {
        const al = e.args?.dumps?.allocators; if (!al) continue;
        for (const [k, v] of Object.entries(al)) {
          // the totals only: the entries below them repeat the same bytes
          if (!['cc/tile_memory', 'cc/image_memory', 'gpu/shared_images', 'skia/gpu_resources'].includes(k)) continue;
          const sz = v.attrs?.size?.value; if (sz) sum[k] = (sum[k] || 0) + parseInt(sz, 16);
        }
      }
      return Object.fromEntries(Object.entries(sum).map(([k, v]) => [k, Math.round(v / 1e6) + ' MB']));
    },
    close: async () => { try { await raw('Browser.close'); } catch { } srv.close(); s.close(); await new Promise(r => { p.on('exit', r); setTimeout(r, 3000); }); fs.rmSync(prof, { recursive: true, force: true }); },
  };
}

if (process.argv[1] === new URL(import.meta.url).pathname) {
  const a = process.argv.slice(2); const page = a[0];
  const opt = k => { const i = a.indexOf('--' + k); return i < 0 ? undefined : a[i + 1]; };
  const has = k => a.includes('--' + k);
  const w = +(opt('w') || 1440), h = +(opt('h') || 810), dpr = +(opt('dpr') || 2);
  const flags = [];
  if (has('perf')) flags.push('--disable-frame-rate-limit', '--disable-gpu-vsync');
  if (opt('profile')) flags.push('--force-color-profile=' + opt('profile'));
  if (opt('dsf')) flags.push('--force-device-scale-factor=' + opt('dsf'));      // real scale factor of the headless window, no emulation
  const s = await session({ w, h, dpr, flags, emulate: !opt('dsf') });
  setTimeout(() => { console.log('HARD TIMEOUT'); process.exit(1); }, 150000).unref();
  try {
    // --css: extra rules present from the first paint (rules added later leave stale tiles behind and skew memory)
    if (opt('css')) await s.c('Page.addScriptToEvaluateOnNewDocument', { source: `document.addEventListener('DOMContentLoaded', () => { const st = document.createElement('style'); st.textContent = ${JSON.stringify(opt('css'))}; document.head.append(st); });` });
    await s.c('Page.navigate', { url: s.base + page });
    await s.sleep(+(opt('wait') || 3500));
    if (opt('eval')) console.log('eval', JSON.stringify((await s.c('Runtime.evaluate', { expression: opt('eval'), awaitPromise: true, returnByValue: true })).result.value));
    if (has('perf')) console.log('perf', JSON.stringify(await s.perf()));
    if (has('mem')) console.log('mem', JSON.stringify(await s.mem()));
    if (opt('seq')) { const [n, ms, pre] = opt('seq').split(','); for (let i = 0; i < +n; i++) { await s.shot(`${pre}${i}.png`); await s.sleep(+ms); } }
    if (opt('shot')) await s.shot(opt('shot'));
  } catch (e) { console.log('ERR', e.message); }
  await s.close(); process.exit(0);
}
