// Makes the model small enough for the site: node pack.mjs in.glb out.glb
// Points are reordered and compressed with meshoptimizer (EXT_meshopt_compression). The library is loaded from a CDN into a
// headless Edge window, so nothing has to be installed. The model itself stays on this computer.
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';

const [input, output] = process.argv.slice(2);
const EDGE = process.env.EDGE || 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe';
const LIBRARY = 'https://cdn.jsdelivr.net/npm/meshoptimizer@1.3.0/meshopt_encoder.js';

async function pack(library) {
  const { MeshoptEncoder: E } = await import(library);
  await E.ready;
  const file = new Uint8Array(await (await fetch('/in')).arrayBuffer()), head = new DataView(file.buffer);
  const jsonSize = head.getUint32(12, true), gltf = JSON.parse(new TextDecoder().decode(file.subarray(20, 20 + jsonSize)));
  const bin = file.subarray(28 + jsonSize), views = gltf.bufferViews, acc = gltf.accessors;
  const bytes = i => { const v = views[i]; return bin.slice(v.byteOffset || 0, (v.byteOffset || 0) + v.byteLength); };
  const data = views.map((v, i) => bytes(i)), kind = views.map(() => null);
  const width = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 }, size = { 5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4 };
  // better order: neighbours next to each other, for the graphics card and for the compression
  const done = new Set();
  for (const mesh of gltf.meshes) for (const p of mesh.primitives) {
    const a = acc[p.indices], wide = a.componentType === 5125, raw = data[a.bufferView];
    const idx = Uint32Array.from(wide ? new Uint32Array(raw.buffer) : new Uint16Array(raw.buffer));
    const [remap, unique] = E.reorderMesh(idx, true, true);
    data[a.bufferView] = new Uint8Array((wide ? idx : Uint16Array.from(idx)).buffer);
    kind[a.bufferView] = { mode: 'TRIANGLES', count: a.count, stride: wide ? 4 : 2 };
    for (const n of [...Object.values(p.attributes), ...(p.targets || []).flatMap(t => Object.values(t))]) {
      const b = acc[n], v = b.bufferView;
      if (done.has(v)) throw new Error('two meshes share a view');
      done.add(v);
      const stride = views[v].byteStride || width[b.type] * size[b.componentType], old = data[v], now = new Uint8Array(unique * stride);
      for (let i = 0; i < b.count; i++) if (remap[i] !== 0xffffffff) now.set(old.subarray(i * stride, (i + 1) * stride), remap[i] * stride);
      data[v] = now; b.count = unique; views[v].byteStride = stride;
      kind[v] = { mode: 'ATTRIBUTES', count: unique, stride };
    }
  }
  // clips: times and turns
  for (const a of gltf.animations || []) for (const s of a.samplers) for (const n of [s.input, s.output]) {
    const b = acc[n], stride = width[b.type] * size[b.componentType];
    if (!kind[b.bufferView] && stride % 4 === 0) kind[b.bufferView] = { mode: 'ATTRIBUTES', count: b.count, stride };
  }
  const chunks = []; let at = 0, plain = 0, before = 0, after = 0;
  const put = d => { const o = at; chunks.push(d); at += d.length; const pad = -at & 3; if (pad) { chunks.push(new Uint8Array(pad)); at += pad; } return o; };
  views.forEach((v, i) => {
    const k = kind[i];
    if (!k) { v.byteOffset = put(data[i]); v.byteLength = data[i].length; return; }
    const small = E.encodeGltfBuffer(data[i], k.count, k.stride, k.mode, 0);
    before += data[i].length; after += small.length;
    v.extensions = { EXT_meshopt_compression: { buffer: 0, byteOffset: put(small), byteLength: small.length, byteStride: k.stride, count: k.count, mode: k.mode } };
    v.buffer = 1; v.byteOffset = plain; v.byteLength = data[i].length; plain += data[i].length + (-data[i].length & 3);
  });
  gltf.buffers = [{ byteLength: at }, { byteLength: plain, extensions: { EXT_meshopt_compression: { fallback: true } } }];
  for (const k of ['extensionsUsed', 'extensionsRequired']) gltf[k] = [...new Set([...(gltf[k] || []), 'EXT_meshopt_compression'])].sort();
  let json = new TextEncoder().encode(JSON.stringify(gltf));
  json = new Uint8Array([...json, ...new Array(-json.length & 3).fill(32)]);
  const out = new Uint8Array(28 + json.length + at), w = new DataView(out.buffer);
  [0x46546c67, 2, out.length, json.length, 0x4e4f534a].forEach((n, i) => w.setUint32(i * 4, n, true));
  out.set(json, 20); w.setUint32(20 + json.length, at, true); w.setUint32(24 + json.length, 0x004e4942, true);
  let o = 28 + json.length; for (const c of chunks) { out.set(c, o); o += c.length; }
  await fetch('/out', { method: 'POST', body: out });
  return `${(file.length / 1e6).toFixed(2)} MB -> ${(out.length / 1e6).toFixed(2)} MB (geometry ${(before / 1e6).toFixed(2)} -> ${(after / 1e6).toFixed(2)} MB)`;
}

const wait = ms => new Promise(r => setTimeout(r, ms));
const server = http.createServer((q, r) => {
  if (q.url === '/in') return r.end(fs.readFileSync(input));
  if (q.url === '/out') { const c = []; q.on('data', d => c.push(d)); q.on('end', () => { fs.writeFileSync(output, Buffer.concat(c)); r.end('ok'); }); return; }
  r.setHeader('content-type', 'text/html'); r.end('<!doctype html><title>pack</title>');
}).listen(0, '127.0.0.1');
await new Promise(r => server.on('listening', r));
const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'pack-'));
const edge = spawn(EDGE, ['--headless=new', '--remote-debugging-port=0', '--user-data-dir=' + profile, '--no-first-run', 'about:blank'], { stdio: 'ignore' });
let code = 1;
try {
  let port;
  for (let i = 0; i < 100 && !port; i++) { await wait(100); try { port = fs.readFileSync(path.join(profile, 'DevToolsActivePort'), 'utf8').split('\n')[0]; } catch {} }
  const tab = await (await fetch(`http://127.0.0.1:${port}/json/new?http://127.0.0.1:${server.address().port}/`, { method: 'PUT' })).json();
  const ws = new WebSocket(tab.webSocketDebuggerUrl), open = new Map(); let id = 0;
  await new Promise(r => ws.onopen = r);
  ws.onmessage = m => { const d = JSON.parse(m.data); open.get(d.id)?.(d.error ? { exceptionDetails: { text: d.error.message } } : d.result); open.delete(d.id); };
  const send = (method, params = {}) => new Promise(r => { open.set(++id, r); ws.send(JSON.stringify({ id, method, params })); });
  // the page has to be there first: work started earlier is lost when it loads
  const ready = async () => (await send('Runtime.evaluate', { expression: `document.title === 'pack' && document.readyState === 'complete'` })).result?.value;
  for (let i = 0; i < 100 && !await ready(); i++) await wait(100);
  const r = await send('Runtime.evaluate', { expression: `(${pack})(${JSON.stringify(LIBRARY)})`, awaitPromise: true, returnByValue: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
  console.log(path.basename(output) + ':', r.result.value);
  code = 0;
  send('Browser.close'); await wait(300);
} catch (e) { console.error('FAILED', e.message); }
edge.kill(); server.close();
for (let i = 0; i < 8; i++) { try { fs.rmSync(profile, { recursive: true, force: true }); break; } catch { await wait(200); } }
process.exit(code);
