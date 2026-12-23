// Turns stage.html into assets/intro.mp4, frame by frame, in headless Microsoft Edge.
//
//   node render.mjs WORK FFMPEG            the whole video, plus the still picture assets/intro.webp
//   node render.mjs WORK FFMPEG 3.2 14.5   only these seconds, as WORK/shot-003.200.jpg ..., to look at
//   node render.mjs WORK FFMPEG still      only assets/intro.webp
//
// WORK is the folder voice.mjs wrote voice.wav and timing.json to.
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { spawn, spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const [WORK, FFMPEG, ...only] = process.argv.slice(2), root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..'), work = path.resolve(WORK);
const EDGE = process.env.EDGE || 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe', FPS = 30, HANDS = 4;
const wait = ms => new Promise(r => setTimeout(r, ms)), start = Date.now(), since = () => Math.round((Date.now() - start) / 1000) + ' s';
const type = { '.js': 'text/javascript', '.html': 'text/html; charset=utf-8', '.json': 'application/json; charset=utf-8' };
const server = http.createServer((q, r) => {
  const u = decodeURIComponent(q.url.split('?')[0]), f = u === '/timing.json' ? path.join(work, 'timing.json') : path.join(root, u);
  if (!(f.startsWith(root) || u === '/timing.json') || !fs.existsSync(f) || !fs.statSync(f).isFile()) { r.statusCode = 404; return r.end(); }
  r.setHeader('content-type', type[path.extname(f)] || 'application/octet-stream'); r.end(fs.readFileSync(f));
}).listen(0, '127.0.0.1');
await new Promise(r => server.on('listening', r));
const run = args => { const r = spawnSync(FFMPEG, ['-hide_banner', '-loglevel', 'error', '-y', ...args], { encoding: 'utf8' }); if (r.status) throw new Error(r.stderr); };

/* A browser of its own for every worker: pages in the background are not drawn */
const browsers = [];
async function open() {
  const profile = fs.mkdtempSync(path.join(work, 'edge-')), edge = spawn(EDGE, ['--headless=new', '--remote-debugging-port=0', '--user-data-dir=' + profile, '--no-first-run', '--hide-scrollbars', '--force-color-profile=srgb', 'about:blank'], { stdio: 'ignore' });
  let port; for (let i = 0; i < 100 && !port; i++) { await wait(100); try { port = fs.readFileSync(path.join(profile, 'DevToolsActivePort'), 'utf8').split('\n')[0]; } catch { } }
  browsers.push({ edge, port });
  const tab = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find(t => t.type === 'page'), ws = new WebSocket(tab.webSocketDebuggerUrl);
  await new Promise(r => ws.onopen = r);
  let id = 0; const asked = new Map();
  ws.onmessage = m => { const d = JSON.parse(m.data), q = d.id && asked.get(d.id); if (q) { asked.delete(d.id); d.error ? q[1](new Error(d.error.message)) : q[0](d.result); } };
  const send = (method, params = {}) => new Promise((a, b) => { asked.set(++id, [a, b]); ws.send(JSON.stringify({ id, method, params })); });
  const js = async e => { const r = await send('Runtime.evaluate', { expression: e, awaitPromise: true, returnByValue: true }); if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text); return r.result.value; };
  await send('Page.enable'); await send('Runtime.enable');
  await send('Emulation.setDeviceMetricsOverride', { width: 1920, height: 1080, deviceScaleFactor: 1, mobile: false });
  await send('Page.navigate', { url: `http://127.0.0.1:${server.address().port}/tools/video/stage.html?timing=/timing.json` });
  for (let i = 0; ; i++) { await wait(100); const s = await js('typeof READY === "undefined" ? "" : window.FAILED || (window.seek ? "ok" : "")').catch(() => ''); if (s === 'ok') break; if (s) throw new Error(s); if (i > 300) throw new Error('the stage did not get ready'); }
  const shot = async (format = 'jpeg') => Buffer.from((await send('Page.captureScreenshot', { format, ...(format === 'jpeg' ? { quality: 97 } : {}) })).data, 'base64');
  return { info: await js('READY'), js, shot, frame: async n => { await js(`seek(${n})`); return shot(); } };
}
const many = async f => { const pages = await Promise.all(Array.from({ length: HANDS }, open)); await Promise.all(pages.map(f)); return pages[0].info.frames; };

let code = 0;
try {
  if (!only.length || only[0] === 'still') {
    const p = await open(); await p.js('still()'); fs.writeFileSync(path.join(work, 'still.png'), await p.shot('png'));
    run(['-i', path.join(work, 'still.png'), '-vf', 'scale=1280:-1', '-c:v', 'libwebp', '-quality', '84', '-compression_level', '6', path.join(root, 'assets/intro.webp')]);
    console.log('assets/intro.webp', Math.round(fs.statSync(path.join(root, 'assets/intro.webp')).size / 1e3), 'KB');
  }
  if (only.length && only[0] !== 'still') {
    const at = only.map(Number).sort((a, b) => a - b), share = Math.ceil(at.length / HANDS);
    const all = await many(async (p, k) => { for (const s of at.slice(k * share, (k + 1) * share)) fs.writeFileSync(path.join(work, `shot-${s.toFixed(3).padStart(7, '0')}.jpg`), await p.frame(Math.round(s * FPS))); });
    console.log(at.length, 'pictures of', all, 'frames in', since());
  } else if (!only.length) {
    const part = k => path.join(work, `part${k}.mp4`);
    const all = await many(async (p, k) => {
      const enc = spawn(FFMPEG, ['-hide_banner', '-loglevel', 'error', '-y', '-f', 'image2pipe', '-framerate', String(FPS), '-c:v', 'mjpeg', '-i', '-', '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '6', '-pix_fmt', 'yuv444p', part(k)], { stdio: ['pipe', 'inherit', 'inherit'] });
      const ended = new Promise((ok, no) => enc.on('close', c => c ? no(new Error('ffmpeg stopped')) : ok())), n = p.info.frames;
      for (let i = Math.round(n * k / HANDS); i < Math.round(n * (k + 1) / HANDS); i++) { if (!enc.stdin.write(await p.frame(i))) await new Promise(r => enc.stdin.once('drain', r)); }
      enc.stdin.end(); await ended;
    });
    console.log(all, 'frames drawn in', since());
    fs.writeFileSync(path.join(work, 'parts.txt'), Array.from({ length: HANDS }, (_, k) => `file 'part${k}.mp4'`).join('\n'));
    run(['-f', 'concat', '-safe', '0', '-i', path.join(work, 'parts.txt'), '-i', path.join(work, 'voice.wav'), '-map', '0:v', '-map', '1:a',
      '-vf', 'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p', '-c:v', 'libx264', '-preset', 'slow', '-tune', 'animation', '-crf', '24', '-profile:v', 'high', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-g', '90',
      '-c:a', 'aac', '-b:a', '128k', '-ac', '1', '-movflags', '+faststart', '-metadata', 'title=Thomas Venkateshan - Introduction', '-metadata', 'comment=The voice is computer-generated (Kokoro).', '-shortest', path.join(root, 'assets/intro.mp4')]);
    console.log('assets/intro.mp4', (fs.statSync(path.join(root, 'assets/intro.mp4')).size / 1e6).toFixed(1), 'MB, after', since());
  }
} catch (e) { console.error(e.stack || e); code = 1; }
for (const { edge, port } of browsers) {
  try { const b = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json(), ws = new WebSocket(b.webSocketDebuggerUrl); await new Promise((r, no) => { ws.onopen = r; ws.onerror = no; }); ws.send('{"id":1,"method":"Browser.close"}'); } catch { }
  setTimeout(() => edge.kill(), 700);
}
server.close(); await wait(900);
process.exit(code);
