"""Everything above the collar: skin, eyes, mouth, ears, beard and hair, as parts ready for the model file.
A part is a dict: name, mat, p, faces, and optionally uv or uvs, color, morphs, joint or weights."""
import math
import numpy as np
import ao
import ear
import eyes
import face
import fuzz
import hair
import head
import shapes
import skin
from meshlib import mix, normals, smooth, unit

SIZE = 1024
WARM = np.array([1.9, 1.6, 1.5])                            # raised tufts catch more light than hair painted on the skin


def surface(H):
    """The head skin with fine faces where the detail is, coarse ones elsewhere, nothing under the hair."""
    ref = H['ref']
    d = ref.apply(H['cage'])
    one = ref.steps[0]                                        # faces after one step: each has four children in the next
    n = len(H['cage'])

    def flag(rings):
        f = np.zeros(n)
        for r in rings:
            f[r] = 1
        return ref.apply(f)[:one.count]
    cav = flag(H['inside'][2:] + [[max(H['inside'][-1]) + 1]])
    lin = flag([r for e in H['eyes'].values() for r in e['rings'][3:]])
    step2 = ref.steps[1]
    faces, inner = [], []
    hidden = hair.dense(d[:one.count] - [0, 1.3, 0])
    fine = np.zeros(len(one.faces), bool)
    for i, f in enumerate(one.faces):
        q = d[list(f)].mean(0)
        x, y, z = abs(q[0]), q[1], q[2]
        fine[i] = z > -1.5 and ((abs(x - 3.5) < 2.0 and -2.0 < y < .9) or (x < 3.4 and -10.2 < y < -3.4))
    edge_id = {tuple(sorted(e)): one.count + k for k, e in enumerate(step2.edges.tolist())}
    use = {}
    for i, f in enumerate(one.faces):
        for a, b in zip(f, f[1:] + f[:1]):
            use.setdefault(tuple(sorted((a, b))), []).append(i)
    seam = {e: edge_id[e] for e, who in use.items() if len(who) == 2 and fine[who[0]] != fine[who[1]]}        # where fine meets coarse, both sides share the middle point
    nf = one.count + len(step2.edges)
    for i, f in enumerate(one.faces):
        f = tuple(f)
        a, b = cav[list(f)].mean(), lin[list(f)].mean()
        if min(hidden[list(f)]) > .97:
            continue
        if fine[i]:
            k = [(f[j], edge_id[tuple(sorted((f[j], f[(j + 1) % 4])))], nf + i, edge_id[tuple(sorted((f[j - 1], f[j])))]) for j in range(4)]
        else:
            g, start = [], 0
            for j in range(4):
                g.append(f[j])
                m = seam.get(tuple(sorted((f[j], f[(j + 1) % 4]))))
                if m is not None:
                    start = len(g)                            # triangles fan out from the shared point
                    g.append(m)
            k = [tuple(g[start:] + g[:start])]
        (inner if a >= .5 or b >= .45 else faces).extend(k)
    return d, faces, inner


def calm(d, N):
    """Below the jaw the skin follows the exact shape of the neck, without the small waves of the coarse mesh."""
    y, z = d[:, 1], d[:, 2]
    k = np.maximum.reduce([smooth(0, -3, y) * smooth(-7.2, -9.5, z), smooth(-7.5, -10.5, y) * smooth(-5, -7.5, z), smooth(-14.5, -16.5, y)])[:, None]
    e = .15
    grad = lambda p: unit(np.stack([head.skull(p + np.eye(3)[a] * e) - head.skull(p - np.eye(3)[a] * e) for a in range(3)], -1))
    q = d.copy()
    for _ in range(4):
        q = q - grad(q) * head.skull(q)[:, None] * k
    return q, unit(mix(N, grad(q), k))


def unwrap(H, deltas):
    """Positions, normals, photo coordinates and every expression, written into the texture layout."""
    d, F = H['ref'].apply(H['cage']), H['ref'].faces
    n = len(H['cage'])
    known = np.zeros(n)
    known[:468] = 1
    known[face.OVAL] = 0
    cav = np.zeros(n)
    for r in H['inside'][2:]:
        cav[r] = 1
    cav[max(H['inside'][-1]) + 1] = 1
    lin = np.zeros(n)
    for e in H['eyes'].values():
        for r in e['rings'][3:]:
            lin[r] = 1
    cv, ln = H['ref'].apply(cav), H['ref'].apply(lin)
    keep = [f for f in F if cv[list(f)].mean() < .5 and ln[list(f)].mean() < .45]
    px = head.spread(H, H['src']['px'][:468])
    vals = [d, px, H['ref'].apply(known)[:, None], normals(d, F)] + [deltas[k] for k in deltas]
    ras, hit = skin.rasterize(keep, skin.uv_corners(d, keep), np.concatenate(vals, 1), SIZE)
    ras = ras.astype(np.float32)
    out = dict(pos=ras[..., :3].astype(float), px=ras[..., 3:5].astype(float), known=np.clip(ras[..., 5], 0, 1) * hit, nrm=unit(ras[..., 6:9].astype(float)), hit=hit)
    out['delta'] = {k: ras[..., 9 + i * 3:12 + i * 3] for i, k in enumerate(deltas)}
    return out


def read_photo(B, path):
    img = skin.photo(path).mean(2)
    K = smooth(.35, .9, B['known']) * smooth(-5.2, -3.6, B['pos'][..., 2])
    ref, _, _, f = skin.read(img, B['px'], B['pos'], K)
    return mix(1, ref, K), f


def paint(H, B, ref, f, look, seed=5):
    """The finished skin texture (linear colour) and the hair densities used for the raised tufts."""
    rng = np.random.default_rng(seed)
    pos, nrm, hit = B['pos'], B['nrm'], B['hit']
    D = fuzz.density(ref, pos, f, H['src'])
    c = skin.paint(ref, pos, nrm, hit, f, look, rng)
    P = H['points']
    c = c * (1 - skin.lids(pos, eyes.spline(P[eyes.UPPER], 25), eyes.spline(P[eyes.LOWER], 25)))[..., None] ** np.array([.80, 1., 1.06])      # skin in shadow keeps its warmth
    c = c * (1 + .20 * skin.blob(skin.front_x(pos), pos[..., 1], 3.2, -1.9, 1.7, .62, -.05, .8))[..., None]       # no tired shadow under the eyes
    dark = skin.linear(np.array(look['hair']) / 255.)
    x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]

    matt = np.zeros(hit.shape)

    def ink(a, k=1.):
        nonlocal c, matt
        a = np.clip(a * k, 0, 1)
        c = mix(c, dark, a[..., None])
        matt = 1 - (1 - matt) * (1 - a)
    # a soft shadow under the hair, then the hairs themselves
    chin = skin.blob(np.abs(x), y, 0, -12.0, 4.6, 2.6, 0, .5)
    ink(np.maximum.reduce([skin.blur(D['tache'], 3) * .56, skin.blur(D['jaw'], 6) * mix(.46, .62, chin), skin.blur(D['soul'], 4) * .50, skin.blur(D['brow'], 2.2) * .50]))
    args = (pos, nrm, hit)
    ink(fuzz.strokes(rng, 'jaw', D['jaw'], *args, 6200, (.32, .75), (.026, .044), (.6, 1.), .34))
    ink(fuzz.strokes(rng, 'jaw', D['soul'], *args, 620, (.3, .6), (.026, .042), (.6, 1.), .34))
    mouth = skin.blob(np.abs(x), y, 0, -8.45, 2.6, 1.0, 0, .25)
    ink(fuzz.strokes(rng, 'tache', D['tache'], *args, 1500, (.45, .85), (.024, .040), (.6, 1.), .3) * (1 - .85 * mouth))
    ink(fuzz.strokes(rng, 'brow', D['brow'], *args, 850, (.45, .85), (.022, .036), (.6, 1.), .20))
    # hairline: strands thin out over the last centimetre
    cv = hair.cover(pos)
    lift = [hair.cover(pos + [0, k, 0]) for k in (.35, .8, 1.3)]
    band = np.clip(sum(lift) / 3 - cv * .8, 0, 1) * smooth(-7.5, -6.6, z) * (y > -6)
    band = band * np.maximum(smooth(2.4, 3.2, y), smooth(-3.0, -3.8, z))         # none loose beside the brows
    front = smooth(-4.4, -3.2, z)
    ink(skin.blur(hair.cover(pos + [0, .25, 0]), 9) ** 1.4 * .96)
    ink(fuzz.strokes(rng, 'line', band * front, *args, 1500, (.5, 1.3), (.022, .036), (.35, .85), .5))
    near = hair.cover(pos + [0, .45, 0]) * (1 - front) * smooth(4, 2, y) * smooth(-13.5, -11.5, z)      # the nape itself gets raised hair only
    ink(fuzz.strokes(rng, 'side', near, *args, 4200, (.4, .9), (.026, .042), (.5, .95), .22))
    x, y = skin.front_x(pos), pos[..., 1]
    gloss = .10 * skin.blob(x, y, 0, -3.4, 1.7, 3.4, 0, .8) + .07 * skin.blob(x, y, 0, 4., 4.2, 2.2, 0, .8) + .16 * skin.blob(x, y, 0, -8.35, 2.5, 1.1, 0, .4)      # nose, forehead and lips shine a little more
    rough = np.clip(.60 - gloss + .5 * skin.blur(matt, 2.5) ** .7, .3, 1)
    return skin.bleed(c, hit), D, skin.bleed(rough[..., None], hit)[..., 0]


PLAIN = (0., 2.8)                                            # an even patch of forehead: ears and hands borrow its colour


def plain_uv(n):
    u, v = fuzz.unwrap(np.array([PLAIN[0], PLAIN[1], 2.2]))
    return np.tile([[float(u), float(v)]], (n, 1))


def tuft_part(name, sets, B, mat, color):
    P, F, UV, Sh, T, o = [], [], [], [], [], 0
    for q in sets:
        P.append(q['p'])
        F += [tuple(v + o for v in k) for k in q['faces']]
        UV.append(q['uv'])
        Sh.append(q['shade'])
        T.append(q['texel'])
        o += len(q['p'])
    P, T = np.concatenate(P), np.concatenate(T)
    m = {k: d.reshape(-1, 3)[T].astype(float) for k, d in B['delta'].items()}
    m = {k: d for k, d in m.items() if np.abs(d).max() > .01}
    N = np.concatenate([q['n'] for q in sets])
    return dict(name=name, mat=mat, p=P, faces=F, uv=np.concatenate(UV), color=np.clip(np.asarray(color)[None] * np.concatenate(Sh)[:, None], 0, 1), morphs=m, normal=N, joint='head')


def follow(make, H, deltas, only):
    """Rebuild something that hangs on the skin for every expression, and return its movement."""
    d = H['ref'].apply(H['cage'])
    base = make(d)
    out = {}
    for k in only:
        q = make(d + deltas[k])
        if np.abs(q - base).max() > .004:
            out[k] = q - base
    return base, out


def build(H, B, D, deltas, look, hairdata, light, seed=7, tris=1.):
    """All head parts. light is the photo as linear brightness. tris scales the number of hair cards."""
    rng = np.random.default_rng(seed)
    parts = []
    d, faces, inner = surface(H)
    d, N = calm(d, normals(d, H['ref'].faces))
    S = deltas
    sh = hair.shell(H['src'], hairdata['mask'])
    bp, bf = hair.base_mesh(sh)
    ep, ef = ear.build(faces=1100)
    ears = [(ear.place(ep, s), [q if s > 0 else q[::-1] for q in ef]) for s in (1, -1)]
    solids = [(d, faces), (bp, bf)] + ears
    used = np.unique(np.concatenate([np.array(f) for f in faces]))
    shade = np.ones(len(d))
    shade[used] = ao.bake(d[used], N[used], solids)
    parts.append(dict(name='face', mat='skin', p=d, faces=faces, uvs=skin.uv_corners(d, faces), normal=N, live=True, color=tint(shade, look), morphs=S, skin='neck'))
    m = {k: v for k, v in S.items() if k not in ('brow', 'frown')}
    parts.append(dict(name='mouth', mat='mouth', p=d, faces=inner, normal=N, live=True, morphs=m, joint='head'))
    for s, (q, f) in zip('LR', ears):
        n = normals(q, f)
        a = ao.bake(q, n, solids, reach=3.)
        thin = smooth(.3, .9, a)[:, None]
        parts.append(dict(name='ear' + s, mat='skin', p=q, faces=f, normal=n, uv=plain_uv(len(q)), color=tint(a, look) * mix(np.array([.92, .72, .66]), np.array([1., .93, .90]), thin), joint='head'))
    # eyes
    eb, ebf, euv = eyes.ball()
    gaze = float(np.arcsin(np.clip((H['iris'][0] - H['eye'][0]) / head.EYE, -1, 1)))
    for s, side in (('L', 1), ('R', -1)):
        a = gaze * side * .92
        R = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
        parts.append(dict(name='eye' + s, mat='eye', p=eb @ R.T + H['eye'] * [side, 1, 1], faces=ebf, uv=euv, joint='eye' + s))
        lids = ['blink' + s, 'smile', 'brow']
        q, m = follow(lambda v: eyes.shade(H, v, side)[0], H, deltas, lids)
        _, f, dark = eyes.shade(H, d, side)
        parts.append(dict(name='eyeshade' + s, mat='shade', p=q, faces=f, morphs=m, color=np.c_[np.tile(skin.linear(np.array(look['shade']) / 255.) * .10, (len(q), 1)), dark], joint='head'))
        q, m = follow(lambda v: eyes.lashes(H, v, side)[0], H, deltas, lids)
        parts.append(dict(name='lash' + s, mat='lash', p=q, faces=eyes.lashes(H, d, side)[1], morphs=m, joint='head'))
    # teeth and tongue: the lower ones move with the jaw
    hinge = lambda q, a: np.c_[q[:, 0], shapes.HINGE[1] + (q[:, 1] - shapes.HINGE[1]) * math.cos(a) - (q[:, 2] - shapes.HINGE[2]) * math.sin(a), shapes.HINGE[2] + (q[:, 2] - shapes.HINGE[2]) * math.cos(a) + (q[:, 1] - shapes.HINGE[1]) * math.sin(a)]
    q, f, c = eyes.teeth(H)
    parts.append(dict(name='teeth', mat='teeth', p=q, faces=f, color=c, joint='head'))
    q, f, c = eyes.teeth(H, lower=True)
    q = q - [0, .95, .22]
    j = math.radians(11.5)
    parts.append(dict(name='teethlow', mat='teeth', p=q, faces=f, color=c, morphs=dict(open=hinge(q, j) - q), joint='head'))
    q, f = eyes.tongue(H)
    parts.append(dict(name='tongue', mat='tongue', p=q, faces=f, morphs=dict(open=(hinge(q, j) - q) * .85), joint='head'))
    # beard and brows
    args = (B['pos'], B['nrm'], B['hit'])
    pos = B['pos']
    ax, y = np.abs(pos[..., 0]), pos[..., 1]
    chin = np.clip(D['jaw'] * skin.blob(ax, y, 0, -12.3, 4.5, 2.5, 0, .5), 0, 1)
    tip = chin * smooth(-12.0, -12.9, y) * skin.blob(ax, y, 0, -12.9, 3.0, 2., 0, .6)        # longer hair under the chin
    edge = np.clip(D['jaw'] * smooth(.30, .75, D['jaw']), 0, 1) * smooth(-7, -9.5, y)      # up at the ears the painted hair is enough
    k = lambda n: int(n * tris)
    beard = [fuzz.tufts(rng, 'jaw', edge, *args, k(360), (.38, .70), (.22, .36), (.0, .02), (.01, .06), power=2.2),
             fuzz.tufts(rng, 'jaw', chin * smooth(-10.7, -11.9, y), *args, k(520), (.60, 1.20), (.26, .42), (.02, .14), (.06, .36), power=1.7),
             fuzz.tufts(rng, 'jaw', tip, *args, k(170), (1.05, 1.75), (.26, .40), (.05, .20), (.10, .42), spread=.34, power=1.2),
             fuzz.tufts(rng, 'jaw', D['soul'], *args, k(80), (.40, .65), (.20, .30), (0, .03), (.03, .10), power=2.2),
             fuzz.tufts(rng, 'tache', D['tache'], *args, k(300), (.45, .75), (.18, .30), (.01, .08), (.03, .14), power=1.9)]
    brows = [fuzz.tufts(rng, 'brow', D['brow'], *args, k(80), (.40, .62), (.11, .19), (.0, .02), (.01, .04), spread=.2, power=1.8)]
    tone = skin.linear(np.array(look['hair']) / 255.)
    parts.append(tuft_part('beard', beard, B, 'tufts', tone * WARM))
    parts.append(tuft_part('brows', brows, B, 'tufts', tone * WARM))
    # hair
    cv = hair.cover(pos)
    z = pos[..., 2]
    side = cv * smooth(3.8, 2.4, y) * np.maximum(smooth(-7.2, -8.4, z), smooth(-3.6, -4.8, z) * smooth(-.6, .4, y)) * smooth(-5.2, -4.2, y)     # behind the ear; the sideburn is painted
    short = fuzz.tufts(rng, 'side', side, *args, k(1300), (.9, 1.5), (.24, .42), (.0, .12), (.03, .14), tint=(.85, 1.1), power=1.3)
    parts.append(tuft_part('sides', [short], B, 'tufts', tone * WARM))
    parts[-1]['morphs'] = {}
    sets = []

    def add(g, temples=-2.5, **a):
        y, z = g[..., 1], g[..., 2]
        low = (z > temples) & (y < hair.hairline(g) - .65)    # nothing may hang over the forehead; the back locks also stay off the temples
        nape = (z < -7) & (y < .2)                            # and none over the short hair at the back
        sets.append(hair.locks(sh, g[~low.any(1) & ~nape.any(1)], rng, **a))
    z = hairdata
    add(hair.front_guides(sh, z, rng, k(80), 32, 24), width=(2.5, 3.3), lift=-.42, tint=(.5, .75), across=5, segments=9, kinds=(0, 1))
    add(hair.front_guides(sh, z, rng, k(140), 22, 22), width=(1.4, 2.2), lift=-.10, tint=(.6, 1.15), segments=9, kinds=(0, 1, 2), loose=.26, puff=.24)
    add(hair.front_guides(sh, z, rng, k(170), 18, 20, out=18), width=(.8, 1.4), lift=.16, tint=(.8, 1.6), segments=8, tip=.38, kinds=(1, 2, 3), loose=.22, puff=.22)
    add(hair.back_guides(sh, z, rng, k(170), 1.9, 1.5), temples=-6.5, width=(2.5, 3.3), lift=-.36, tint=(.5, .75), segments=7, kinds=(0, 1), least=3.2)
    add(hair.back_guides(sh, z, rng, k(380), 1.22, 1.35), temples=-6.5, width=(1.4, 2.2), lift=-.02, tint=(.6, 1.35), segments=6, kinds=(0, 1, 2), loose=.2, puff=.24, least=2.9)
    add(hair.whorl(sh, rng, k(34)), width=(2.0, 2.8), lift=-.25, tint=(.55, 1.0), segments=7, kinds=(0, 1), puff=.2)
    add(hair.whorl(sh, rng, k(26)), width=(1.1, 1.8), lift=.05, tint=(.7, 1.3), segments=7, kinds=(0, 1, 2), puff=.22)
    add(hair.side_guides(sh, rng, k(44)), temples=-3.2, width=(1.5, 2.3), lift=-.30, tint=(.5, .9), segments=6, kinds=(0, 1), loose=.2)
    add(hair.fringe(sh, rng, k(58)), width=(1.6, 2.5), lift=-.02, root=.10, tint=(.6, 1.1), segments=9, kinds=(0, 1, 2), loose=.2)
    add(hair.fringe(sh, rng, k(50)), width=(.8, 1.4), lift=.18, root=.10, tint=(.8, 1.5), segments=9, tip=.35, kinds=(1, 2, 3), loose=.2)
    add(hair.fringe(sh, rng, k(70), low=.35, reach=.45), width=(.35, .8), lift=.02, root=.05, tint=(.8, 1.2), segments=6, across=2, tip=.25, kinds=(2, 3))
    add(hair.flyaway(sh, rng, k(110)), width=(.35, .8), lift=.0, root=.1, tint=(.9, 1.3), segments=6, across=2, kinds=(3,))
    P, F, UV, Sh, o = [], [], [], [], 0
    for q, f, u, s in sets:
        P.append(q)
        F += [tuple(v + o for v in t) for t in f]
        UV.append(u)
        Sh.append(s)
        o += len(q)
    P = np.concatenate(P)

    def flat(p):
        """Under a hat the hair lies close to the head."""
        d = unit(p - hair.HC)
        r, out = hair.look(sh['r'], d), np.linalg.norm(p - hair.HC, axis=-1)
        k = mix(.16, 1., smooth(5.2, 1.0, p[:, 1]))
        return d * ((out - r) * (k - 1) * (out > r))[:, None]
    glow = hair.waves(sh, P, skin.blur(light, 2.2), hairdata['mask'])
    # normals lean towards the hair volume, so light flows over the whole shape instead of every strip
    n = normals(P, F)
    v = hair.shell_normal(sh, P)
    n = np.where((n * v).sum(1, keepdims=True) < 0, -n, n)
    parts.append(dict(name='hair', mat='strands', p=P, faces=F, uv=np.concatenate(UV), color=np.clip(skin.linear(np.array(look['strands']) / 255.) * (np.concatenate(Sh) * glow ** 1.25)[:, None], 0, 1), normal=unit(n * .8 + v * .5), morphs=dict(hat=flat(P)), joint='head'))
    parts.append(dict(name='hairbase', mat='hairbase', p=bp, faces=bf, morphs=dict(hat=flat(bp)), joint='head'))
    return parts, sh


def tint(a, look):
    """Shadow on skin turns warm and dark, not grey."""
    a = np.clip((np.asarray(a) - .12) / .80, 0, 1)[:, None]
    deep = np.array([.40, .22, .16])
    return mix(deep, np.ones(3), a ** .85)


def neck_weights(p):
    """How the head skin is shared between the head, the neck and the chest."""
    y = p[:, 1] + np.clip(-p[:, 2] - 4, 0, 9) * -.25
    h = smooth(-15.5, -10.5, y)
    c = smooth(-16.5, -21.5, p[:, 1])
    return [('head', h), ('neck', (1 - h) * (1 - c)), ('chest', (1 - h) * c)]
