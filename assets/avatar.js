/* The 3D guide: loads assets/avatar.glb and plays it on a canvas. index.html decides what it does and says.
   Clips move the body; face, gaze and mouth are driven here. tools/avatar builds the model. */
import * as T from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';

const GROUP = /^(basics|legs|suit|lab|site|hoodie|hike|grad|props)_(.*)$/;
const ease = (a, b, rate, dt) => a + (b - a) * (1 - Math.exp(-rate * dt));
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const swing = x => x * x * (3 - 2 * x);
/* How each clip is staged: body turn in degrees, sideways step in metres, width and height the picture must hold,
   frame of the still picture, loops before resting. `side` is -1 when the text is on the viewer's left; it mirrors
   turn and step. */
const STAGE = {
  idle: { turn: 12, still: 1 }, wave: { turn: 4, wide: 1.12, still: .1, loops: 2 }, talk: { turn: 14, still: .95 },
  point: { turn: 4, step: -.17, wide: 1.2, still: .5 }, walk: { turn: 58, still: .1 }, type: { turn: 52, step: -.19, wide: 1.16, still: 1 },
  celebrate: { turn: 4, tall: 2.24, still: 1.5, loops: 2 }, invite: { turn: 8, still: .1, loops: 2 }
};
const FADE = .5;
/* Mouth shapes a sentence runs through when there is no recording to follow */
const MOUTHS = [{ open: .5 }, { wide: .55, open: .22 }, { round: .7, open: .2 }, { open: .34, smile: .2 }, { press: .8 }, { wide: .4, open: .34 }, { fv: .7 }, { open: .62 }, { round: .45, open: .38 }];

export async function load(canvas, { url = new URL('avatar.glb', import.meta.url).href, light = false, side = -1 } = {}) {
  const renderer = new T.WebGLRenderer({ canvas, alpha: true, antialias: true, powerPreference: light ? 'default' : 'high-performance' });
  renderer.toneMapping = T.NeutralToneMapping; renderer.debug.checkShaderErrors = false;
  renderer.shadowMap.enabled = !light;
  renderer.shadowMap.type = T.PCFSoftShadowMap;
  /* Loading takes a while, so it works in small portions: `rest` lets the page react when it is time to, and `caught`
     waits until the graphics card is done without holding the page up */
  const gl = renderer.getContext(), breath = () => new Promise(done => setTimeout(done));
  let since = performance.now(); const rest = async () => { if (performance.now() - since > 10) { await breath(); since = performance.now(); } };
  const caught = () => new Promise(done => {
    const mark = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0); gl.flush();
    (function ask() { if (gl.isContextLost() || !mark || gl.getSyncParameter(mark, gl.SYNC_STATUS) === gl.SIGNALED) { gl.deleteSync(mark); since = performance.now(); done(); } else setTimeout(ask, 5); })();
  });
  const helpers = n => { if (MeshoptDecoder.supported) MeshoptDecoder.useWorkers(n); }; helpers(2);
  const loader = new GLTFLoader(); loader.setMeshoptDecoder(MeshoptDecoder);
  const file = loader.loadAsync(url); file.catch(() => {});       // on its way while the lights are set up

  const scene = new T.Scene(), room = new RoomEnvironment(), pm = new T.PMREMGenerator(renderer);
  { const look = renderer.toneMapping, spare = new T.WebGLRenderTarget(4, 4, { type: T.HalfFloatType });       // its shaders, as pm will need them
    renderer.toneMapping = T.NoToneMapping; renderer.setRenderTarget(spare); const ready = renderer.compileAsync(room, new T.PerspectiveCamera());
    renderer.setRenderTarget(null); renderer.toneMapping = look; await ready; spare.dispose(); }
  await breath(); scene.environment = pm.fromScene(room, .04).texture; scene.environmentIntensity = .5; pm.dispose(); room.dispose();
  const lamp = (colour, power, x, y, z) => { const l = new T.DirectionalLight(colour, power); l.position.set(x, y, z); scene.add(l); return l; };
  const key = lamp('#fff5ec', 2.15, -1.1, 3, 2.6);
  lamp('#cfe0ff', .8, 2.5, 1.6, 2.2); lamp('#7fdcff', 2.6, 1.8, 2.4, -2.4); lamp('#a58bff', 2.2, -2, 2.2, -2.2);
  if (!light) {
    key.castShadow = true; key.shadow.mapSize.set(1024, 1024); key.shadow.bias = -.0004; key.shadow.normalBias = .012; key.shadow.radius = 4;
    Object.assign(key.shadow.camera, { left: -1, right: 1, top: 1.6, bottom: -1.6, near: .5, far: 7 }); key.target.position.set(0, .85, 0); scene.add(key.target);
  }

  await caught();
  const gltf = await file.finally(() => helpers(0)), man = gltf.scene, extras = gltf.parser.json.scenes[0].extras, WEAR = extras.wear;
  await breath();
  const turner = new T.Group(); turner.add(man); scene.add(turner);
  const joint = {}, faces = {}, clothes = [], hats = [];
  man.traverse(n => {
    joint[n.name] = n;
    if (!n.isMesh) return;
    n.receiveShadow = !light; n.castShadow = !light && !/^(hand|nails)/.test(n.name); n.frustumCulled = false;   // shadows of fingers look like stains
    if (n.material.alphaTest > 0) {                           // hair: soft edges that never let the page shine through the head
      const m = n.material; n.renderOrder = 1; m.alphaToCoverage = true; m.blending = T.CustomBlending;
      m.blendSrc = T.SrcAlphaFactor; m.blendDst = T.OneMinusSrcAlphaFactor; m.blendSrcAlpha = T.OneFactor; m.blendDstAlpha = T.OneMinusSrcAlphaFactor;
    }
    for (const k in n.morphTargetDictionary || {}) k === 'hat' ? hats.push([n, n.morphTargetDictionary.hat]) : (faces[k] ||= []).push([n, n.morphTargetDictionary[k]]);
    const g = GROUP.exec(n.name);
    if (g) clothes.push({ n, group: g[1], part: g[2], plain: n.material, dyed: {} });
  });
  for (const q of clothes) for (const w in WEAR) { const d = (WEAR[w].dye || {})[q.part]; if (d && WEAR[w].show.includes(q.group)) { q.dyed[w] = q.plain.clone(); q.dyed[w].color.set(d); } }

  /* A lit disc to stand on; its dashes run while walking */
  const dash = new T.InstancedMesh(new T.PlaneGeometry(.035, .16), new T.MeshBasicMaterial({ color: '#3DD6FF', transparent: true, opacity: 0, depthWrite: false }), 5);
  dash.rotation.x = -Math.PI / 2; dash.position.y = .003;
  const path = new T.Group(); path.add(dash); turner.add(path);
  const disc = (() => {
    const c = document.createElement('canvas'); c.width = c.height = 128; const x = c.getContext('2d'), g = x.createRadialGradient(64, 64, 4, 64, 64, 64);
    g.addColorStop(0, 'rgba(2,6,22,.75)'); g.addColorStop(.34, 'rgba(8,24,80,.6)'); g.addColorStop(.7, 'rgba(31,91,255,.35)'); g.addColorStop(.9, 'rgba(61,214,255,.3)'); g.addColorStop(1, 'rgba(61,214,255,0)');
    x.fillStyle = g; x.fillRect(0, 0, 128, 128);
    const m = new T.Mesh(new T.PlaneGeometry(1.04, 1.04), new T.MeshBasicMaterial({ map: new T.CanvasTexture(c), transparent: true, depthWrite: false })); m.rotation.x = -Math.PI / 2; m.position.y = .001; m.renderOrder = -1; scene.add(m); return m;
  })();
  const halo = new T.Mesh(new T.TorusGeometry(.46, .012, 8, 48), new T.MeshBasicMaterial({ color: '#9beaff', transparent: true, opacity: 0, depthWrite: false })); halo.rotation.x = Math.PI / 2; scene.add(halo);

  const camera = new T.PerspectiveCamera(20, 1, .1, 30), mixer = new T.AnimationMixer(man), actions = {};
  for (const c of gltf.animations) if (c.name !== 'blink') actions[c.name] = mixer.clipAction(c);
  let fading = [], wide = 1.02, tall = 2, aspect = 1;
  let clip = 'idle', wear = '', change = null, still = false, running = false, raf = 0, last = 0, clock = 0, action = null, until = Infinity;
  let lips = null, turn = 0, step = 0, desk = 0, pace = 0, blinkAt = 2, blink = 0, speech = null, gaze = [0, 0], seen = [0, 0], moods = { smile: .45, brow: 0 };
  const held = ['neck', 'head', 'eyeL', 'eyeR'].map(k => ({ b: joint[k], q: joint[k].quaternion.clone() })), E = new T.Euler(), Q = new T.Quaternion(), M4 = new T.Matrix4();
  const real = name => name === 'point' ? (side < 0 ? 'pointR' : 'pointL') : name;
  const set = (k, v) => { for (const [m, i] of faces[k] || []) m.morphTargetInfluences[i] = v; };

  function dress(name) {
    wear = name; const w = WEAR[name];
    for (const q of clothes) { if (q.group !== 'props') q.n.visible = w.show.includes(q.group); q.n.material = q.dyed[name] || q.plain; }
    for (const [m, i] of hats) m.morphTargetInfluences[i] = w.hat || 0;
  }
  /* The old clip fades out from whatever weight it has, so a change of mind halfway never makes the body jump */
  function start(name, now = false) {
    const a = actions[real(name)], s = STAGE[name];
    clip = name; until = s.loops && !still ? clock + a.getClip().duration * s.loops - .2 : Infinity;
    if (a !== action) {
      if (action) fading.push({ a: action, from: share(), t: 0 });
      const i = fading.findIndex(f => f.a === a);
      if (i < 0) a.reset().play(); else fading.splice(i, 1);
      action = a;
    }
    if (now || still) { for (const f of fading) f.a.stop(); fading = []; }
  }
  const left = f => f.from * (1 - swing(f.t)), share = () => 1 - fading.reduce((sum, f) => sum + left(f), 0);
  function blend(dt) {
    fading = fading.filter(f => { f.t += dt / FADE; if (f.t < 1) return true; f.a.stop(); return false; });
    for (const f of fading) f.a.setEffectiveWeight(left(f));
    action.setEffectiveWeight(share());
  }
  function aim() {
    const far = tall / 2 / Math.tan(Math.PI / 18); camera.position.set(0, 1.12, far); camera.lookAt(0, tall / 2 - .06, 0);
  }
  function frame(dt) {
    clock += dt;
    if (clock > until) start('idle');
    blend(dt);
    if (change) {                                             // a quick turn hides the change of clothes
      change.t = Math.min(1, change.t + dt / .75);
      if (change.t > .5 && wear !== change.to) dress(change.to);
    }
    const spin = change ? swing(change.t) * Math.PI * 2 * -side : 0, up = change ? change.t : 0;
    halo.material.opacity = change ? Math.sin(Math.PI * up) * .9 : 0; halo.position.set(step, .05 + 1.75 * up, 0);
    if (change && change.t === 1) change = null;

    for (const h of held) h.b.quaternion.copy(h.q);
    actions.walk.setEffectiveTimeScale(.35 + .65 * pace);
    mixer.update(dt);
    for (const h of held) h.q.copy(h.b.quaternion);

    const s = STAGE[clip], quick = still ? 1e3 : 1;
    turn = ease(turn, side * s.turn * Math.PI / 180, 5 * quick, dt); step = ease(step, side * (s.step || 0), 5 * quick, dt); desk = ease(desk, clip === 'type' ? 1 : 0, 9 * quick, dt);
    wide = ease(wide, s.wide || 1.02, 4 * quick, dt); tall = ease(tall, Math.max(s.tall || 1.98, wide / aspect), 4 * quick, dt); aim();
    turner.rotation.y = turn + spin; turner.position.x = step; disc.position.x = step * .3;
    joint.props.scale.setScalar(Math.max(desk, .001)); joint.props.position.z = .38 * (1 - desk); joint.props.visible = desk > .02;
    for (const q of clothes) if (q.group === 'props') q.n.visible = desk > .02;

    /* Dashes on the ground pass at walking speed, so the feet stay where they step */
    const go = clip === 'walk' ? 1 : 0; dash.material.opacity = ease(dash.material.opacity, go * .7, 5 * quick, dt); path.visible = dash.material.opacity > .02;
    if (path.visible) { path.userData.z = ((path.userData.z || 0) + extras.walk * dt * (.35 + .65 * pace)) % .3; for (let i = 0; i < 5; i++) { const z = .6 - i * .3 - path.userData.z; dash.setMatrixAt(i, M4.makeScale(1, Math.max(0, 1 - Math.abs(z) / .68), 1).setPosition(0, -z, 0)); } dash.instanceMatrix.needsUpdate = true; }

    /* Gaze: the eyes lead, the head follows. Clips that already turn the head keep most of it */
    const keep = clip === 'point' || clip === 'type' ? .15 : clip === 'walk' ? .45 : 1;
    seen[0] = ease(seen[0], (gaze[0] * .55 - turn * .8) * keep, 4 * quick, dt); seen[1] = ease(seen[1], gaze[1] * .28 * keep, 4 * quick, dt);
    const yaw = clamp(seen[0], -.75, .75), nod = -seen[1];
    for (const [i, part] of [[0, .4], [1, .6]]) held[i].b.quaternion.multiply(Q.setFromEuler(E.set(nod * part, yaw * part, 0, 'YXZ')));
    const ey = clamp((gaze[0] * .55 - turn * .8) * keep - yaw, -.3, .3) + (still ? 0 : .02 * Math.sin(clock * .9) * Math.sin(clock * 2.3)), ex = clamp(nod * .3 + (clip === 'type' ? .22 : 0), -.2, .3);
    for (const i of [2, 3]) held[i].b.quaternion.multiply(Q.setFromEuler(E.set(ex, ey, 0, 'YXZ')));

    /* Face */
    if (!still && clock > blinkAt) { blink += dt / .19; if (blink >= 1) { blink = 0; blinkAt = clock + (Math.random() < .15 ? .12 : 2 + Math.random() * 3.4); } }
    const lid = blink ? Math.sin(Math.PI * Math.min(1, blink * 1.05)) ** .7 : 0; set('blinkL', lid); set('blinkR', lid);
    const want = { open: 0, wide: 0, round: 0, press: 0, fv: 0, smile: { celebrate: .95, wave: .8, invite: .7, type: .2 }[clip] ?? .45, brow: clip === 'celebrate' || clip === 'wave' ? .45 : 0 };
    if (clip === 'celebrate') want.open = .35;
    if (speech) {
      const t = clock - speech.from;
      if (t > speech.long) speech = null;
      else if (!still) { const i = Math.floor(t / .115), m = MOUTHS[(i * 7 + speech.seed + (i % 5) * (i % 3)) % MOUTHS.length], calm = i % 17 > 14 ? 0 : 1; for (const k in m) want[k] = (k === 'smile' ? want.smile : 0) + m[k] * calm; want.smile *= .6; want.brow += .35 * Math.max(0, Math.sin(t * 2.1 + speech.seed)); }
    }
    if (lips) Object.assign(want, lips);
    for (const k in want) set(k, moods[k] = ease(moods[k] || 0, want[k], (k === 'smile' || k === 'brow' ? 5 : lips ? 1e3 : 22) * quick, dt));
  }
  /* A device that cannot keep up gets fewer pixels, then no shadows */
  let spent = 0, count = 0, ratio = 1, full = 1, w0 = 0, h0 = 0;
  function measure(ms) {
    if (ms > 250) return; spent += ms; if (++count < 90) return;
    if (spent / count > 24 && ratio > .75) { ratio = Math.max(.75, ratio * .75); renderer.setPixelRatio(ratio); if (ratio <= 1 && key.castShadow) key.castShadow = false; }
    spent = count = 0;
  }
  function draw(now) {
    raf = requestAnimationFrame(draw); measure(now - last);
    const dt = clamp((now - last) / 1000, 0, .05); last = now;
    frame(dt); renderer.render(scene, camera);
  }
  function once() {                                           // the still picture
    action.time = STAGE[clip].still; action.paused = true; frame(1e-4); action.paused = false; renderer.render(scene, camera);
  }
  function play(yes) { running = yes; cancelAnimationFrame(raf); if (!yes) return; if (still) once(); else { last = performance.now(); raf = requestAnimationFrame(draw); } }

  dress('suit'); start('idle', true);
  /* Prepare every material and shape now, so that nothing stutters later */
  const all = [], known = new Set(); man.traverse(n => { if (n.isMesh) { n.visible = true; all.push(n); } });
  renderer.setSize(8, 8, false); await breath();
  for (const n of all) { renderer.compile(n, camera, scene); await rest(); }
  await renderer.compileAsync(scene, camera);
  for (const n of all) n.visible = false;
  for (const n of all) {
    n.visible = true; renderer.render(scene, camera); n.visible = false;
    const program = renderer.properties.get(n.material).currentProgram; await (known.has(program) ? rest() : caught()); known.add(program);
  }
  for (const n of all) n.visible = true;
  dress('suit'); turn = side * STAGE.idle.turn * Math.PI / 180;

  return {
    clips: gltf.animations.map(c => c.name),
    /* What to wear and do. `ms` is how long the mouth moves */
    act(name, { clothes: to = wear, ms = 0 } = {}) {
      if (to !== (change ? change.to : wear)) { if (still) dress(to); else change = { to, t: 0 }; }
      start(name); speech = ms ? { from: clock, long: ms / 1000, seed: Math.floor(Math.random() * 90) } : null;
      if (running && still) once();
    },
    rest() { if (clip !== 'idle') start('idle'); },
    get doing() { return clip; },
    /* -1 to 1: where to look, right and up */
    look(x, y) { gaze = [x, y]; },
    pace(v) { pace = v; },
    place(s) { if (s !== side) { side = s; start(clip, true); turn = side * STAGE[clip].turn * Math.PI / 180; } },
    size(w, h, want) {
      if (w === w0 && h === h0 && want === full) return;
      if (want !== full) { full = ratio = want; renderer.setPixelRatio(ratio); }
      w0 = w; h0 = h; renderer.setSize(w, h, false); aspect = w / h; tall = Math.max(STAGE[clip].tall || 1.98, wide / aspect);
      camera.aspect = aspect; camera.updateProjectionMatrix(); aim(); if (running) still ? once() : renderer.render(scene, camera);
    },
    /* One step of time for tools/video, with the shape of the lips given from outside */
    step(dt, mouth, show = true) { lips = mouth; frame(dt); if (show) renderer.render(scene, camera); },
    play, still(yes) { still = yes; if (yes) { change = null; until = Infinity; } if (running) play(true); },
    info: () => ({ ratio, shadows: key.castShadow,  calls: renderer.info.render.calls, triangles: renderer.info.render.triangles, wear, clip, turn, spinning: !!change })
  };
}
