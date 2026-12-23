// Reads script.json aloud with Kokoro (Apache 2.0), offline, and notes when every word and sound is spoken.
//
//   node voice.mjs VOICE WORK FFMPEG
//
// VOICE   folder with node_modules/kokoro-js and the model in model/ (config, tokenizer and onnx/model.onnx)
// WORK    folder outside git; gets voice.wav and timing.json
// FFMPEG  the ffmpeg program. Writes assets/intro.mp3 and assets/intro.vtt as well.
import fs from 'node:fs';
import path from 'node:path';
import { createHash } from 'node:crypto';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { execFileSync, spawnSync } from 'node:child_process';

const [VOICE, WORK, FFMPEG] = process.argv.slice(2), here = path.dirname(fileURLToPath(import.meta.url)), assets = path.join(here, '../../assets');
const S = JSON.parse(fs.readFileSync(path.join(here, 'script.json'), 'utf8')), lib = p => import(pathToFileURL(path.join(VOICE, 'node_modules', p)).href);
/* The library hides errors behind its own source code; show them plainly */
const stop = e => { console.error(e?.stack || e); process.exit(1); };
try {
const { env } = await lib('@huggingface/transformers/dist/transformers.node.mjs');
env.allowRemoteModels = false; env.localModelPath = path.resolve(VOICE) + '/';
const { KokoroTTS } = await lib('kokoro-js/dist/kokoro.js');
const tts = await KokoroTTS.from_pretrained('model', { dtype: 'fp32', device: 'cpu' });
const RATE = 24000, UNIT = 600;                               // the model counts time in steps of 25 ms

/* The library turns text into sounds; names are put right in between */
const model = tts.model, tokenizer = tts.tokenizer, speak = tts.generate_from_ids.bind(tts);
let sounds = '', out = null, silent = false;
tts.tokenizer = (p, o) => { for (const [a, b] of Object.entries(S.sounds)) p = p.replaceAll(a, b); sounds = p; const r = tokenizer(p, o); if (!silent && r.input_ids.dims.at(-1) !== p.length + 2) throw new Error('sounds the model does not know in: ' + p); return r; };
tts.model = async i => out = await model(i);
tts.generate_from_ids = (ids, o) => silent ? null : speak(ids, o);
for (const s of S.scenes) s.text = s.say.replace(/\s*\|\s*/g, ' ');
const spoken = t => Object.entries(S.spelling).reduce((s, [a, b]) => s.replaceAll(a, b), t);
async function say(text, speed) {
  const key = createHash('sha1').update(JSON.stringify([spoken(text), S.voice, S.sounds, speed])).digest('hex').slice(0, 16), file = path.join(WORK, 'cache', key);
  if (fs.existsSync(file + '.json')) { const b = fs.readFileSync(file + '.f32'); return { audio: new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)), ...JSON.parse(fs.readFileSync(file + '.json', 'utf8')) }; }
  silent = false; const a = await tts.generate(spoken(text), { voice: S.voice, speed }), more = { sounds, lengths: [...out.durations.data].map(Number) };
  fs.mkdirSync(path.join(WORK, 'cache'), { recursive: true }); fs.writeFileSync(file + '.f32', Buffer.from(a.audio.buffer, a.audio.byteOffset, a.audio.byteLength)); fs.writeFileSync(file + '.json', JSON.stringify(more));
  return { audio: a.audio, ...more };
}
async function read(text) { silent = true; sounds = ''; await tts.generate(spoken(text), { voice: S.voice }); return sounds; }
const steps = (lengths, speed = 1) => lengths.map(d => Math.max(1, Math.round(d / speed)));
const total = a => a.reduce((s, v) => s + v, 0);

/* Every sound lasts at least one step, so asking for 1.25 gives less. Find the setting that really is 1.25 times as fast */
const normal = [];
for (const s of S.scenes) normal.push(await say(s.text, 1));
const speech = a => a.slice(1, -2), base = total(normal.flatMap(n => speech(steps(n.lengths))));
let ask = S.speed;
for (let v = S.speed; v < S.speed * 1.4; v += .005) { ask = v; if (total(normal.flatMap(n => speech(steps(n.lengths, v)))) <= base / S.speed) break; }

/* Which letters of the whole sentence belong to which word: match the words read one by one with the sentence read as a whole */
const LETTER = /[^\s;:,.!?¡¿—…"«»“”(){}[\]ˈˌː]/;
async function words(text, whole) {
  const list = text.split(/\s+/), a = [], b = [];
  for (const [i, w] of list.entries()) for (const c of await read(w)) if (LETTER.test(c)) a.push([c, i]);
  [...whole].forEach((c, i) => { if (LETTER.test(c)) b.push([c, i]); });
  const n = a.length, m = b.length, L = Array.from({ length: n + 1 }, () => new Int32Array(m + 1));
  for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--) L[i][j] = a[i][0] === b[j][0] ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
  const owner = new Array(m).fill(-1);
  for (let i = 0, j = 0; i < n && j < m;) { if (a[i][0] === b[j][0]) { owner[j++] = a[i++][1]; } else if (L[i + 1][j] >= L[i][j + 1]) i++; else j++; }
  for (let j = 0; j < m; j++) if (owner[j] < 0) {             // a letter without a partner joins the word it touches
    const space = [...whole].slice(j ? b[j - 1][1] : 0, b[j][1]).some(c => /\s/.test(c));
    owner[j] = !space && j ? owner[j - 1] : owner.slice(j).find(o => o >= 0) ?? owner[j - 1];
  }
  return { list, owner, at: b.map(x => x[1]), matched: L[0][0] / Math.max(n, m) };
}

const pieces = [], scenes = [], mouth = [];
let clock = S.before, fast = 0;
const quiet = s => pieces.push(new Float32Array(Math.round(s * RATE)));
quiet(S.before);
for (const [k, s] of S.scenes.entries()) {
  const v = await say(s.text, ask), t = [0]; for (const d of steps(v.lengths)) t.push(t.at(-1) + d);
  if (t.at(-1) * UNIT !== v.audio.length) throw new Error('timing does not match the sound in ' + s.id);
  fast += total(speech(steps(v.lengths)));
  const T = i => t[i + 1] * UNIT / RATE, whole = v.sounds;    // time at which letter i starts (one more entry in front)
  const last = [...whole].findLastIndex(c => LETTER.test(c)), from = Math.max(0, T(0) - .06), to = Math.min(v.audio.length / RATE, T(last + 1) + .16);
  const cut = v.audio.slice(Math.round(from * RATE), Math.round(to * RATE)), fade = Math.round(.02 * RATE);
  for (let i = 0; i < fade; i++) { cut[i] *= i / fade; cut[cut.length - 1 - i] *= i / fade; }
  const shift = clock - from, w = await words(s.text, whole);
  const spans = w.list.map((word, i) => { const mine = w.at.filter((_, j) => w.owner[j] === i); return mine.length ? [T(mine[0]) + shift, T(mine.at(-1) + 1) + shift, word] : [NaN, NaN, word]; });
  spans.forEach((p, i) => { if (Number.isNaN(p[0])) p[0] = p[1] = spans[i - 1]?.[1] ?? clock; });
  let stress = 0;
  [...whole].forEach((c, i) => { if (c === 'ˈ') { stress = 2; return; } if (c === 'ˌ') { stress = 1; return; } mouth.push([+(T(i) + shift).toFixed(4), +(T(i + 1) + shift).toFixed(4), c, stress]); if (/[aæɑɐʌəɚɛeɪiɜɔoʊu]/.test(c)) stress = 0; });
  scenes.push({ id: s.id, from: +clock.toFixed(3), to: +(clock + cut.length / RATE).toFixed(3), words: spans.map(p => [+p[0].toFixed(3), +p[1].toFixed(3), p[2]]) });
  console.log(`${s.id.padEnd(10)} ${(cut.length / RATE).toFixed(2)} s, ${w.list.length} words, sounds matched ${(100 * w.matched).toFixed(0)}%  ${whole}`);
  pieces.push(cut); clock += cut.length / RATE;
  const rest = k < S.scenes.length - 1 ? S.gap : S.after; quiet(rest); clock += rest;
}

/* Captions: one line at a time, broken at the | marks of the script */
const cues = scenes.flatMap((s, k) => {
  let at = 0;
  return S.scenes[k].say.split('|').map(part => { const n = part.trim().split(/\s+/).length, ws = s.words.slice(at, at += n); return { from: ws[0][0], to: ws.at(-1)[1] + .25, words: ws }; });
});
cues.forEach((c, i) => { const next = cues[i + 1]; if (next) c.to = next.from - c.to < .45 ? next.from : Math.min(c.to, next.from); });
const stamp = t => new Date(Math.round(t * 1000)).toISOString().slice(11, 23);
/* The video shows its captions at the bottom, so the ones a player can add sit at the top right */
fs.writeFileSync(path.join(assets, 'intro.vtt'), 'WEBVTT\n\n' + cues.map(c => `${stamp(c.from)} --> ${stamp(c.to)} line:4% position:97% align:right\n${c.words.map(w => w[2]).join(' ')}\n`).join('\n'));

/* Sound file, brought to an even loudness */
const all = new Float32Array(pieces.reduce((n, p) => n + p.length, 0)); let o = 0; for (const p of pieces) { all.set(p, o); o += p.length; }
fs.mkdirSync(WORK, { recursive: true });
const wav = Buffer.alloc(44 + all.length * 2); wav.write('RIFF', 0); wav.writeUInt32LE(36 + all.length * 2, 4); wav.write('WAVEfmt ', 8);
[[16, 16, 4], [20, 1, 2], [22, 1, 2], [24, RATE, 4], [28, RATE * 2, 4], [32, 2, 2], [34, 16, 2]].forEach(([at, v, n]) => wav.writeUIntLE(v, at, n));
wav.write('data', 36); wav.writeUInt32LE(all.length * 2, 40); all.forEach((v, i) => wav.writeInt16LE(Math.round(Math.max(-1, Math.min(1, v)) * 32767), 44 + i * 2));
const raw = path.join(WORK, 'raw.wav'), even = path.join(WORK, 'voice.wav'), run = a => execFileSync(FFMPEG, ['-hide_banner', '-y', ...a], { stdio: ['ignore', 'pipe', 'pipe'] });
fs.writeFileSync(raw, wav);
const goal = 'loudnorm=I=-16:TP=-1.5:LRA=11';
const m = JSON.parse(spawnSync(FFMPEG, ['-hide_banner', '-i', raw, '-af', goal + ':print_format=json', '-f', 'null', '-'], { encoding: 'utf8' }).stderr.match(/\{[^{}]*"input_i"[^{}]*\}/)[0]);
run(['-i', raw, '-af', `${goal}:measured_I=${m.input_i}:measured_TP=${m.input_tp}:measured_LRA=${m.input_lra}:measured_thresh=${m.input_thresh}:offset=${m.target_offset}:linear=true`, '-ar', '48000', even]);
run(['-i', even, '-codec:a', 'libmp3lame', '-b:a', '128k', '-ac', '1', '-metadata', 'title=Thomas Venkateshan - Introduction', '-metadata', 'comment=The voice is computer-generated (Kokoro).', path.join(assets, 'intro.mp3')]);

fs.writeFileSync(path.join(WORK, 'timing.json'), JSON.stringify({ duration: +(all.length / RATE).toFixed(3), scenes, cues, mouth }));
const now = scenes.reduce((n, s) => n + s.words.length, 0);
console.log(`asked for ${ask.toFixed(3)}; speech ${(fast * UNIT / RATE).toFixed(1)} s, at normal speed ${(base * UNIT / RATE).toFixed(1)} s: ${(base / fast).toFixed(3)} times as fast; ${now} words, ${cues.length} caption lines, whole recording ${(all.length / RATE).toFixed(1)} s`);
} catch (e) { stop(e); }
