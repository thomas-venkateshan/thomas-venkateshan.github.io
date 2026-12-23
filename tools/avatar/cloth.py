"""Clothes: sheets cast onto the torso, tubes along arms and legs, and flat pieces such as lapels laid on top.
Every function returns parts with weights by joint name, in body space."""
import math
import numpy as np
import form
from meshlib import mix, normals, smooth, unit


def skirt(f, y0, flare=0.):
    """Below y0 the shape keeps its section, widening a little: the lower part of a jacket or coat."""
    def g(p):
        q = np.array(p, float)
        low = np.maximum(y0 - q[..., 1], 0)
        q[..., 1] = np.maximum(q[..., 1], y0)
        return f(q) - low * flare
    return g


def grid(m, n, closed=False):
    k = n if closed else n - 1
    return [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j) for i in range(m - 1) for j in range(k)]


def outward(p, faces, centre):
    """Turn the faces so that they look away from a centre line or point."""
    n = normals(p, faces)
    return faces if ((p - centre) * n).sum() > 0 else [f[::-1] for f in faces]


def body_weights(p, legs=0.):
    """Trunk clothes: hips, spine and chest by height, and a share of the arm near the shoulder. legs: how much the hem follows the thighs."""
    x, y = p[:, 0], p[:, 1]
    ax = np.abs(x)
    c = smooth(98, 110, y)
    h = 1 - smooth(86, 98, y)
    s = 1 - c - h
    out = {'hips': h, 'spine': s, 'chest': c}
    top = smooth(112, 121, y)
    clav = smooth(5.0, 13.5, ax) * top * .75
    arm = smooth(12.8, 18.5, ax) * smooth(106, 117, y) * .55
    leg = legs * smooth(84, 72, y) * smooth(0, 5, ax)
    for k in out:
        out[k] = out[k] * (1 - clav) * (1 - arm) * (1 - leg)
    for side, sign in (('L', 1), ('R', -1)):
        on = (x * sign > 0).astype(float)
        out['clav' + side], out['arm' + side], out['thigh' + side] = clav * (1 - arm) * on, arm * on, leg * on
    return [(k, v) for k, v in out.items() if np.any(v > 0)]


def shell(f, grow, neck, hem, rows=22, cols=48, edge=None, fold=1.6, turn=.45, bend=None, dense=None, ring=lambda a: 7.):
    """A garment around the trunk. f: the body shape. grow(p): room in cm. neck, hem: height by angle (0 is the front).
    edge(y): half width of the front opening, for garments that are open. ring: size of the neck hole at the sides and back, by angle;
    all the way round when there is no neck.
    Returns points, faces and the grid size."""
    A = 192
    th = np.linspace(-math.pi, math.pi, A + 1)[:-1]
    o1 = np.array([0, 114., -1.4])
    fi = np.linspace(math.radians(84), 0, 56)
    end = min(60, min(float(hem(a)) for a in th) - 2)
    low = np.linspace(114, end, 80)[1:]
    O = np.concatenate([np.tile(o1, (len(fi), 1)), np.c_[np.zeros(len(low)), low, np.full(len(low), -1.0)]])
    F = np.r_[fi, np.zeros(len(low))]
    D = np.stack([np.cos(F)[:, None] * np.sin(th), np.sin(F)[:, None] * np.ones(A), np.cos(F)[:, None] * np.cos(th)], -1)
    o = np.broadcast_to(O[:, None], D.shape)
    P = form.cast(o, D, f, 0.)
    P = P + form.slope(P, f) * np.asarray(grow(P))[..., None]
    # follow each line from the neck to the hem
    lines = np.empty((rows, A, 3))
    share = np.linspace(0, 1, rows) if dense is None else np.interp(np.linspace(0, 1, rows), *dense)
    for j in range(A):
        l = P[:, j]
        y = l[:, 1]
        a = float(neck(th[j])) if neck else 0.
        b = float(hem(th[j]))
        i0 = np.argmax((y <= a) & (np.arange(len(y)) > np.argmax(y)))
        i1 = np.argmax((y <= b) & (np.arange(len(y)) > np.argmax(y)))
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(l, axis=0), axis=1))]

        def at(i, v):
            i = max(i, 1)
            t = (y[i - 1] - v) / max(y[i - 1] - y[i], 1e-6)
            return s[i - 1] + np.clip(t, 0, 1) * (s[i] - s[i - 1])
        r = np.hypot(l[:, 0], l[:, 2] + 1.4)
        k = float(smooth(.55, 1.25, abs(th[j]))) if neck else 1. # in front the height decides, at the sides the width
        s0 = at(i0, a) * (1 - k) + float(np.interp(ring(abs(th[j])), r[:60], s[:60])) * k
        q = s0 + (at(i1, b) - s0) * share
        for k in range(3):
            lines[:, j, k] = np.interp(q, s, l[:, k])
    if bend is not None:
        lines = lines + bend(lines)
    if edge is None:
        out = np.empty((rows, cols, 3))
        for i in range(rows):
            out[i] = resample(np.concatenate([lines[i], lines[i, :1]]), cols + 1)[:-1]
        rowsets, closed = [out[i] for i in range(rows)], True
    else:
        rowsets, closed = [], False
        for i in range(rows):
            l = np.roll(lines[i], A // 2, 0)                  # start at the front, go over the left side to the back
            y = l[0, 1]
            half = float(edge(y))
            x = l[:, 0]
            a = np.argmax(x > half) if half > x[0] else 0
            t = (half - x[a - 1]) / max(x[a] - x[a - 1], 1e-6) if a else 0
            start = l[a - 1] + (l[a] - l[a - 1]) * t if a else l[0] + (l[1] - l[0]) * half / max(x[1] - x[0], 1e-6)
            b = len(x) - 1 - np.argmax(x[::-1] < -half)
            nb = l[(b + 1) % A]
            t = (-half - l[b, 0]) / max(nb[0] - l[b, 0], 1e-6)
            end = l[b] + (nb - l[b]) * t
            r = resample(np.concatenate([[start], l[max(a, 1):b + 1], [end]]), cols)
            n = unit(np.cross(np.gradient(r, axis=0), [0, 1., 0]))
            n = n if (n[cols // 2] @ (r[cols // 2] - r.mean(0))) > 0 else -n
            back = lambda k, s: r[k] - n[k] * turn + unit(r[k + s] - r[k]) * fold
            r = np.concatenate([[back(0, 1)], [r[0] - n[0] * turn * .8 + unit(r[1] - r[0]) * .12], r, [r[-1] - n[-1] * turn * .8 + unit(r[-2] - r[-1]) * .12], [back(cols - 1, -1)]])
            rowsets.append(r)
    n = len(rowsets[0])
    # the hem turns inside
    last, prev = rowsets[-1], rowsets[-2]
    c = last.mean(0)
    inn = unit((c - last) * [1, 0, 1])
    rowsets += [last + inn * turn * .7 + [0, -.05, 0], last + inn * (turn + .25) + [0, fold, 0]]
    p = np.concatenate(rowsets)
    faces = grid(len(rowsets), n, closed)
    return p, outward(p, faces, np.array([0, 100., 0])), (len(rowsets), n)


def resample(l, n):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(l, axis=0), axis=1))]
    q = np.linspace(0, s[-1], n)
    return np.stack([np.interp(q, s, l[:, k]) for k in range(3)], 1)


def curve(points, n):
    """Smooth line through points, evenly spaced along its length."""
    p = np.asarray(points, float)
    q = np.concatenate([2 * p[:1] - p[1:2], p, 2 * p[-1:] - p[-2:-1]])
    out = []
    for s in np.linspace(0, len(p) - 1, len(p) * 12):
        i = min(int(s), len(p) - 2)
        t = s - i
        a, b, c, d = q[i:i + 4]
        out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return resample(np.array(out), n)


# sleeves and legs

def arm_line(J):
    """The left arm as a line: shoulder, elbow, wrist, and the length of the upper part."""
    S, E, W = (np.array(J[k][1], float) for k in ('armL', 'foreL', 'handL'))
    return S, E, W, float(np.linalg.norm(E - S)), float(np.linalg.norm(W - E))


def on_arm(J, t):
    """Position and direction at a distance t from the shoulder along the arm."""
    S, E, W, a, b = arm_line(J)
    d0, d1 = unit(E - S), unit(W - E)
    t = np.asarray(t, float)[..., None]
    p = np.where(t < a, S + d0 * t, E + d1 * (t - a))
    k = smooth(a - 3, a + 3, t)
    soft = np.exp(-((t - a) / 2.2) ** 2)
    return p + (d1 - d0) * .5 * soft, unit(mix(d0, d1, k))


def sleeve(J, top, under, side, end, start=-2.5, rows=26, cols=18, folds=.28, seed=1, turn=.35, inside=2.2, straight=False):
    """A sleeve along the left arm. top, under, side: radius by distance from the shoulder, as (distances, values)."""
    _, _, _, a, b = arm_line(J)
    dense = np.r_[np.linspace(start, 8, 9), np.linspace(8, a - 6, 5)[1:], np.linspace(a - 6, a + 6, 9)[1:], np.linspace(a + 6, end, 7)[1:]]
    t = dense if rows == 26 else np.linspace(start, end, rows)
    c, d = on_arm(J, t)
    _, n0, z0 = form.arm_axes()
    lead = smooth(9, start, t)[:, None] * (start < 5)                       # at the shoulder the rings stand upright, like an armhole
    d = unit(mix(d, np.array([1, -.12, .0]), lead * .92))
    z = np.broadcast_to(z0, d.shape)
    n = unit(np.cross(z, d))
    n = np.where((n @ n0)[:, None] < 0, -n, n)
    z = unit(np.cross(d, n))
    z = np.where((z @ z0)[:, None] < 0, -z, z)
    u = np.linspace(0, math.tau, cols + 1)[:-1]
    R = lambda q: np.interp(t, *q)[:, None]
    co, si = np.cos(u)[None], np.sin(u)[None]
    rt = np.where(co > 0, R(top), R(under))
    rng = np.random.default_rng(seed)
    wave = np.zeros((len(t), cols))
    if folds:
        T, U = np.meshgrid(t, u, indexing='ij')
        for at, size, count, tilt, face, width in ((a, 1.0, 3, .55, .25 * math.pi, 5.0), (a + 1, .7, 2, -.5, 1.2 * math.pi, 4.5), (6, .8, 2, .9, math.pi, 6.), (end - 6, .55, 2, .4, .8 * math.pi, 5.)):
            near = np.exp(-((T - at) / width) ** 2) * (.35 + .65 * np.clip(np.cos(U - face), 0, 1))
            wave += size * near * np.sin((T - at) / width * math.pi * count + tilt * 3 * np.sin(U - face) + rng.uniform(0, 6.28))
        wave *= folds
        wave *= smooth(end - .5, end - 3, T) * smooth(start, 3, T)
    P = c[:, None] + n[:, None] * (co * (rt + wave))[..., None] + z[:, None] * (si * (R(side) + wave))[..., None]
    rowsets = [P[i] for i in range(len(t))]
    e, ec = rowsets[-1], c[-1]
    rowsets += [ec + (e - ec) * (1 - turn / 5) + d[-1] * .06, ec + (e - ec) * (1 - (turn + .35) / 5) - d[-1] * inside]
    tt = np.r_[t, end, end - inside]
    p = np.concatenate(rowsets)
    f = grid(len(rowsets), cols, True)
    f = outward(p, f, np.repeat(np.concatenate([c, ec[None], ec[None]]), cols, 0))
    T = np.repeat(tt, cols)
    fore = smooth(a - 4.5, a + 4.5, T)
    up = 1 - (p[:, 1] - 112) / 14                              # the underside of the armhole stays with the chest
    arm = smooth(-3.5, 5.5, T)
    arm = np.clip(arm * mix(1, .75, smooth(.3, 1, up) * (1 - smooth(4, 12, T))), 0, 1)
    w = dict(chest=(1 - arm) * .4, clavL=(1 - arm) * .6, armL=arm * (1 - fore), foreL=fore)
    return p, f, w


def mirrored(p, faces, w):
    """The same piece for the other side of the body."""
    flip = lambda k: k[:-1] + ('R' if k.endswith('L') else 'L') if k[-1] in 'LR' and k not in ('chest',) else k
    return p * [-1, 1, 1], [f[::-1] for f in faces], {flip(k): v for k, v in w.items()}


def both(name, mat, p, faces, w, **extra):
    """Left piece plus its mirror image."""
    q, g, v = mirrored(p, faces, w)
    n = len(p)
    keys = list(dict.fromkeys(list(w) + list(v)))
    zero = np.zeros(n)
    W = [(k, np.r_[w.get(k, zero), v.get(k, zero)]) for k in keys]
    d = dict(name=name, mat=mat, p=np.concatenate([p, q]), faces=list(faces) + [tuple(a + n for a in f) for f in g], weights=W)
    d.update(extra)
    return d


def leg(J, hem=6.6, wide=1., rows=26, cols=22, folds=.35, seed=4, top=91., grow=1.0):
    """One trouser leg. At the top it is half of the hips, so both legs meet along the middle like real trousers."""
    H, K, A = (np.array(J[k][1], float) for k in ('thighL', 'shinL', 'footL'))
    y = np.r_[np.linspace(top, 74, 7), np.linspace(74, 60, 4)[1:], np.linspace(60, 36, 9)[1:], np.linspace(36, hem, 9)[1:]]
    cx = np.interp(y, [hem, A[1], K[1], H[1], top], [A[0], A[0], K[0], H[0] + .1, H[0] - .3])
    cz = np.interp(y, [hem, A[1], 26, K[1], 62, H[1], top], [A[2] + 1.0, A[2] + .5, -.9, K[2] + .2, .6, -.5, -.6])
    rx = np.interp(y, [hem, 12, 26, K[1], 58, 72, 80, top], np.array([5.7, 5.5, 5.9, 6.2, 7.2, 8.3, 8.7, 8.6]) * wide)
    rz = np.interp(y, [hem, 12, 26, K[1], 58, 72, 80, top], np.array([7.0, 6.5, 6.6, 6.6, 7.9, 9.6, 10.6, 10.8]) * wide)
    u = np.linspace(0, math.tau, cols + 1)[:-1]
    Y, U = np.meshgrid(y, u, indexing='ij')
    rng = np.random.default_rng(seed)
    wave = np.zeros_like(Y)
    for at, size, count, tilt, face, width in ((K[1] - 1, .9, 3, .5, math.pi, 6.), (K[1] + 3, .5, 2, -.4, .1, 5.), (15, 1.1, 3, .45, .4, 5.5), (12, .8, 2, -.5, 2.6, 5.), (76, .9, 2, 1.0, .3, 6.)):
        near = np.exp(-((Y - at) / width) ** 2) * (.4 + .6 * np.clip(np.cos(U - face), 0, 1))
        wave += size * near * np.sin((Y - at) / width * math.pi * count + tilt * 3 * np.sin(U - face) + rng.uniform(0, 6.28))
    wave *= folds * smooth(hem, hem + 2.5, Y) * smooth(84, 74, Y)
    crease = .35 * np.exp(-(np.angle(np.exp(1j * U)) / .16) ** 2) + .3 * np.exp(-(np.angle(np.exp(1j * (U - math.pi))) / .16) ** 2)
    k = 1 + (wave + crease) / 7.
    P = np.stack([cx[:, None] + np.sin(U) * rx[:, None] * k, Y - .9 * np.cos(U) * smooth(hem + 5, hem, Y), cz[:, None] + np.cos(U) * rz[:, None] * k], -1)
    hips = skirt(form.torso, 84)
    for i, h in enumerate(y):
        k = float(smooth(66, 82, h))
        if k <= 0:
            break
        o = np.tile([[cx[i], h, cz[i]]], (cols, 1))
        d = np.c_[np.sin(u), np.zeros(cols), np.cos(u)]
        r = np.linalg.norm(form.cast(o, d, hips, grow) - o, axis=1)
        wall = np.where(d[:, 0] < -.02, (cx[i] - .12) / np.maximum(-d[:, 0], .02), 99.)
        r = form.smin(r, wall, 1.2)
        P[i] = P[i] * (1 - k) + (o + d * r[:, None]) * k
    rowsets = [P[i] for i in range(len(y))]
    e = rowsets[-1]
    c = np.array([cx[-1], 0, cz[-1]])
    rowsets += [e + (c - e) * [.05, 0, .05], e + (c - e) * [.09, 0, .09] + [0, 2., 0]]
    p = np.concatenate(rowsets)
    centre = np.concatenate([np.c_[cx, y, cz], np.tile([[cx[-1], hem, cz[-1]]], (2, 1))])
    f = outward(p, grid(len(rowsets), cols, True), np.repeat(centre, cols, 0) * [1, 1, 1])
    Yp = p[:, 1]
    shin = 1 - smooth(K[1] - 5, K[1] + 5, Yp)
    hip = smooth(74, 86, Yp)
    foot = (1 - smooth(6, 13, Yp)) * .35
    w = dict(hips=hip, thighL=(1 - hip) * (1 - shin), shinL=shin * (1 - foot), footL=foot * shin)
    return p, f, w


def seat(f, waist=93., grow=.9, cols=40):
    """The top of the trousers, closed underneath."""
    g = skirt(f, 86, 0.)
    y = np.array([waist, 91, 88, 85, 82, 79])
    th = np.linspace(-math.pi, math.pi, cols + 1)[:-1]
    P = []
    for h in y:
        o = np.tile([[0, h, -.6]], (cols, 1))
        d = np.c_[np.sin(th), np.zeros(cols), np.cos(th)]
        P.append(form.cast(o, d, g, grow - 1.6 * smooth(89, 86, h) - 1.8 * smooth(86, 79, h)))
    for h, k in ((76.8, .82), (75.4, .5), (75.0, .16)):
        P.append(P[5] * [k, 0, k] + [0, h, -.3])
    p = np.concatenate(P)
    faces = outward(p, grid(len(P), cols, True), np.array([0, 86., -.5]))
    h = smooth(74, 80, p[:, 1])
    side = .30 * smooth(84, 76, p[:, 1]) * smooth(1, 7, np.abs(p[:, 0]))
    return p, faces, dict(hips=1 - side, thighL=side * (p[:, 0] > 0), thighR=side * (p[:, 0] < 0))


def shoe(J):
    """One leather shoe with its sole. Returns [(name, points, faces, weights)]."""
    A = np.array(J['footL'][1], float)
    z = np.array([-6.9, -6.5, -5.2, -2.6, .6, 4.0, 7.6, 11.2, 14.4, 16.9, 18.5, 19.1]) + 0.
    w = np.array([.9, 2.0, 2.95, 3.25, 3.20, 3.45, 4.15, 4.65, 4.45, 3.55, 2.2, 1.0])
    h = np.array([5.2, 7.0, 8.6, 9.4, 9.2, 8.0, 6.5, 5.3, 4.5, 3.9, 3.3, 2.7])
    bend = np.array([0, 0, 0, 0, .05, .15, .30, .35, .20, -.10, -.3, -.4])
    n = 18
    u = np.linspace(0, math.tau, n + 1)[:-1]
    P = []
    for a, b, c, s in zip(z, w, h, bend):
        co, si = np.cos(u), np.sin(u)
        x = np.sign(si) * np.abs(si) ** .72 * b
        k = np.where(co > 0, np.abs(co) ** .85 * (c - 2.6) + 2.6, 2.6 - np.abs(co) ** .35 * 1.7)
        P.append(np.c_[x + A[0] + .3 + s, k, np.full(n, a) + A[2] + 1.0 + .0 * co])
    p = np.concatenate(P + [P[0].mean(0)[None], P[-1].mean(0)[None]])
    m = len(z)
    f = grid(m, n, True) + [((j + 1) % n, j, m * n) for j in range(n)] + [((m - 1) * n + j, (m - 1) * n + (j + 1) % n, m * n + 1) for j in range(n)]
    c = np.concatenate([np.repeat(np.array([q.mean(0) for q in P]), n, 0), p[-2:] * [1, 1, 1]])
    c[-2:] = [P[1].mean(0), P[-2].mean(0)]
    f = outward(p, f, c)

    def weigh(q):
        t = smooth(J['toeL'][1][2] - 3, J['toeL'][1][2] + 2.5, q[:, 2])
        return dict(footL=1 - t, toeL=t)
    out = [('shoe', p, f, weigh(p))]
    # sole: the outline a little wider, with a heel
    ring = []
    for side in (1, -1):
        for a, b, s in (list(zip(z, w, bend)) if side > 0 else list(zip(z, w, bend))[::-1]):
            ring.append((side * (b + .28) + A[0] + .3 + s, a * 1.012 + A[2] + 1.0))
    ring = np.array(ring)
    k = len(ring)
    S = []
    for y0, g in ((1.55, 1.), (.95, 1.02), (.12, 1.015), (.0, .97)):
        c2 = ring.mean(0)
        q = c2 + (ring - c2) * g
        S.append(np.c_[q[:, 0], np.full(k, y0), q[:, 1]])
    top = S[0].mean(0)
    q = np.concatenate(S + [top[None], S[-1].mean(0)[None]])
    f = grid(4, k, True) + [(3 * k + (j + 1) % k, 3 * k + j, 4 * k + 1) for j in range(k)]
    f = outward(q, f, np.array([top[0], .8, top[2]]))
    out.append(('sole', q, f, weigh(q)))
    # laces
    L, F, o = [], [], 0
    for i, a in enumerate((3.2, 4.5, 5.8, 7.1)):
        hh = np.interp(a, z, h)
        line = np.array([[x, hh * (1 - .02) - .16 * x * x * .8 + .07, a + A[2] + 1.0 + .10 * abs(x)] for x in np.linspace(-1.35, 1.35, 6)]) + [A[0] + .3 + np.interp(a, z, bend), 0, 0]
        t, g = tube(line, .13, 6)
        L.append(t)
        F += [tuple(v + o for v in q) for q in g]
        o += len(t)
    L = np.concatenate(L)
    out.append(('laces', L, F, weigh(L)))
    return out


def tube(line, r, n=8, caps=True):
    line = np.asarray(line, float)
    r = np.broadcast_to(np.asarray(r, float), (len(line),))
    t = unit(np.gradient(line, axis=0))
    a = unit(np.cross(t, np.array([.31, .95, .12])))
    b = np.cross(t, a)
    u = np.linspace(0, math.tau, n + 1)[:-1]
    P = line[:, None] + (a[:, None] * np.cos(u)[None, :, None] + b[:, None] * np.sin(u)[None, :, None]) * r[:, None, None]
    m = len(line)
    f = grid(m, n, True)
    p = P.reshape(-1, 3)
    if caps:
        f += [tuple(range(n))[::-1], tuple((m - 1) * n + j for j in range(n))]
    return p, outward(p, f, np.repeat(line, n, 0))


# flat pieces laid on the clothes below

def rest(p, f, room):
    """Move points so that they sit exactly room cm above a shape."""
    room = np.asarray(room)
    for _ in range(3):
        p = p + form.slope(p, f) * (room - f(p))[..., None]
    return p


def clear(p, f, room):
    """Push points out only where they are closer than room."""
    for _ in range(3):
        d = f(p)
        p = p + form.slope(p, f) * np.maximum(room - d, 0)[..., None]
    return p


def hole(fold, room):
    """The size of the neck hole for a collar with this fold line: the cloth ends outside it, under the collar. room: cm, or (angles, cm)."""
    q = curve(np.asarray(fold, float), 40)
    a, r = np.arctan2(np.abs(q[:, 0]), q[:, 2] + 1.4), np.hypot(q[:, 0], q[:, 2] + 1.4)
    o = np.argsort(a)
    return lambda t: float(np.interp(t, a[o], r[o])) + (room if np.isscalar(room) else float(np.interp(t, *room)))


def collar(f, fold, edge, room, rows=5, n=33, puff=.35, thick=.22, stand=None):
    """A folded collar. fold and edge: points for the left half, from the front to the middle of the back."""
    def whole(q):
        q = np.asarray(q, float)
        half = curve(np.concatenate([q, (q[-2:-1] * [-1, 1, 1])]), 97)
        k = np.argmin(np.abs(half[:, 0]) + 100 * (np.arange(97) < 40))
        half = resample(half[:k + 1], n // 2 + 1)
        half[-1, 0] = 0
        return np.concatenate([half, half[::-1][1:] * [-1, 1, 1]])
    A, B = whole(fold), whole(edge)
    layers = []
    if stand is not None:
        S = whole(stand)
        layers += [S, mix(S, A, .55) , A - unit(A - S) * .15 + unit((S - A) * [1, 0, 1]) * .22]
    out_ = unit((B - A) * [1, 0, 1])
    layers.append(A + out_ * .10 + [0, .06, 0])
    for t in np.linspace(0, 1, rows)[1:]:
        q = mix(A, B, t)
        q = clear(q, f, room + .18 * (1 - t))
        q = q - form.slope(q, f) * np.maximum(f(q) - room - .12, 0)[..., None] * float(smooth(.25, .85, t))      # the outer part lies on the cloth below
        q = q + form.slope(q, f) * puff * math.sin(math.pi * min(t * .9 + .05, 1)) * .8
        layers.append(q)
    end = layers[-1]
    layers.append(end - form.slope(end, f) * thick)
    layers.append(mix(end, layers[-3], .5) - form.slope(end, f) * thick * 1.2)
    p = np.concatenate(layers)
    faces = grid(len(layers), n)
    o = normals(p, faces)
    k = (len(layers) - 4) * n + n // 2
    faces = faces if o[k] @ np.array([0, .4, -1.]) > 0 else [q[::-1] for q in faces]
    return p, faces, (len(layers), n)


def patch(f, corners, room, m=6, n=5, edge=.18, thick=.25):
    """A four-cornered piece (pocket flap, badge, welt) laid on a shape. corners: (x, y) at top left, top right, bottom right, bottom left."""
    c = np.asarray(corners, float)
    s, t = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, m))
    xy = (c[0] * (1 - s[..., None]) + c[1] * s[..., None]) * (1 - t[..., None]) + (c[3] * (1 - s[..., None]) + c[2] * s[..., None]) * t[..., None]
    top = form.front(xy, f, room)
    p = [top.reshape(-1, 3)]
    faces = grid(m, n)
    ring = [(0, j) for j in range(n)] + [(i, n - 1) for i in range(1, m)] + [(m - 1, j) for j in range(n - 2, -1, -1)] + [(i, 0) for i in range(m - 2, 0, -1)]
    b = np.array([top[i, j] for i, j in ring])
    mid = top.mean((0, 1))
    p.append(b - form.slope(b, f) * thick + unit(b - mid) * .03)
    k = m * n
    q = len(ring)
    faces += [(ring[j][0] * n + ring[j][1], ring[(j + 1) % q][0] * n + ring[(j + 1) % q][1], k + (j + 1) % q, k + j) for j in range(q)]
    p = np.concatenate(p)
    if normals(p, faces)[: m * n, 2].sum() < 0:
        faces = [g[::-1] for g in faces]
    return p, faces


def button(at, n, r=.62, thick=.22, seg=14, holes=True):
    """A round button at a point, facing direction n."""
    n = unit(np.asarray(n, float))
    a = unit(np.cross(n, [0, 1., .01]))
    b = np.cross(n, a)
    u = np.linspace(0, math.tau, seg + 1)[:-1]
    rings = [(r * .98, 0), (r, thick * .55), (r * .90, thick), (r * .72, thick * .80), (r * .30, thick * .72)]
    P = [np.asarray(at) + (a * np.cos(u)[:, None] + b * np.sin(u)[:, None]) * q + n * h for q, h in rings]
    p = np.concatenate(P + [np.asarray(at)[None] + n * thick * .7])
    f = grid(len(rings), seg, True) + [((len(rings) - 1) * seg + j, (len(rings) - 1) * seg + (j + 1) % seg, len(rings) * seg) for j in range(seg)]
    return p, outward(p, f, np.asarray(at) - n)


def only(p, faces, w, keep):
    """Drop the faces that are always hidden under another layer. keep: one flag per point."""
    faces = [f for f in faces if keep[list(f)].any()]
    used = np.unique(np.concatenate([np.array(f) for f in faces]))
    new = np.full(len(p), -1)
    new[used] = np.arange(len(used))
    w = w.items() if isinstance(w, dict) else w
    return p[used], [tuple(int(new[v]) for v in f) for f in faces], [(k, v[used]) for k, v in w]


def merge(items):
    P, F, o = [], [], 0
    for p, f in items:
        P.append(p)
        F += [tuple(v + o for v in q) for q in f]
        o += len(p)
    return np.concatenate(P), F
