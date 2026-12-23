"""Hair: a volume fitted to the outline in the photo, covered in locks that follow the strand directions in the photo.
Behind the camera's view the flow is made up: away from the crown, down and back, with the same waviness."""
import math
import numpy as np
import face
import head
from meshlib import mix, smooth, unit

HC = np.array([0, 3.6, -6.6])          # middle of the hair volume
NT, NP = 96, 192                       # grid of directions: from the top down, and around


def grid():
    t = np.linspace(0, math.pi, NT)[:, None]
    a = np.linspace(-math.pi, math.pi, NP + 1)[None, :-1]
    return np.stack([np.sin(t) * np.sin(a), np.cos(t) * np.ones_like(a), np.sin(t) * np.cos(a)], -1)


def look(table, d):
    """Read a value stored on the grid of directions."""
    t = np.arccos(np.clip(d[..., 1], -1, 1)) / math.pi * (NT - 1)
    a = (np.arctan2(d[..., 0], d[..., 2]) + math.pi) / math.tau * NP
    i = np.clip(t.astype(int), 0, NT - 2)
    j = np.floor(a).astype(int)
    u, v = t - i, a - j
    j0, j1 = j % NP, (j + 1) % NP
    return (table[i, j0] * (1 - v) + table[i, j1] * v) * (1 - u) + (table[i + 1, j0] * (1 - v) + table[i + 1, j1] * v) * u


def camera(src):
    """How the photo was taken: photo pixel = A @ point + b."""
    P = np.c_[src['p'], np.ones(468)]
    sol = np.linalg.lstsq(P, src['px'][:468], rcond=None)[0]
    A, b = sol[:3].T, sol[3]
    v = unit(np.cross(A[0], A[1]))
    if v[2] < 0:
        v = -v
    return A, b, v, float(np.sqrt(np.abs(np.linalg.det(A @ A.T))) ** .5)


def scalp(d, far=30.):
    t = np.zeros(d.shape[:-1])
    for _ in range(80):
        t = np.minimum(t - head.skull(HC + d * t[..., None]) * .9, far)
    return t


def hairline(p):
    """The height where hair starts: the front edge, temples, sideburns, ears and nape."""
    x, z = np.abs(p[..., 0]), p[..., 2]
    front = 6.1 - .012 * x ** 2                                   # hairline over the forehead
    temple = mix(front, 3.2, smooth(3.6, 6.6, x))
    edge = np.where(z > -3.2, temple, mix(3.2, -1.4, smooth(-3.2, -4.6, z)))
    edge = np.where(z < -4.6, mix(-1.4, -5.0, smooth(-4.6, -5.2, z)), edge)      # sideburn
    edge = np.where(z < -6.3, mix(-5.0, .5, smooth(-6.3, -6.9, z)), edge)        # above the ear
    edge = np.where(z < -9.0, mix(.5, -6.6, smooth(-9.0, -11.0, z)), edge)       # behind the ear, down to the nape
    edge = np.where(z < -11.0, mix(-6.6, -8.6, smooth(-11.0, -13.5, z)), edge)
    return edge


def cover(p):
    """1 where hair grows on the skull, 0 on bare skin."""
    return smooth(-.35, .35, p[..., 1] - hairline(p))


def dense(p):
    """1 where the dark base replaces the skin: well inside the hairline, and never on the sideburns, which are painted."""
    y, z = p[..., 1], p[..., 2]
    low = 2.1 * smooth(1.5, -1.5, y) * smooth(-6.6, -7.6, z)       # behind the ears and at the nape the painted hair has to be fully dark first
    return cover(p - np.stack([0 * low, low, 0 * low], -1)) * np.maximum(smooth(.2, 1.4, y), smooth(-6.9, -7.6, z))


def thickness(d, r):
    """A first guess of how far the hair stands off the skull, in cm."""
    p = HC + d * r[..., None]
    y, front = p[..., 1], smooth(-.1, .75, d[..., 2])
    t = np.interp(y, [-9, -4, -1, 1.5, 4.5, 6.5, 9, 12.5], [.25, .35, .5, .95, 1.7, 2.5, 3.1, 3.4])
    back = smooth(.2, -.8, d[..., 2])
    t = mix(t, np.minimum(t, 1.1 + .13 * np.clip(y, 0, 12)), back)
    return t + .5 * front * smooth(5.5, 9, y)


def outline(src, mask):
    """The hair in the photo, stood upright and scaled to centimetres around the middle of the face."""
    px = src['px']
    eye = (px[33] + px[263]) / 2
    up = unit(px[10] - px[152])
    side = np.array([-up[1], up[0]])
    k = face.FACE_WIDTH / np.linalg.norm(px[234] - px[454])
    ys, xs = np.nonzero(mask)
    q = np.c_[xs, ys] - eye
    return np.c_[q @ side * k, q @ up * k + src['p'][[33, 263], 1].mean()]


def shell(src, mask):
    """Grow the volume until its outline from the front matches the outline in the photo."""
    A, b, view, scale = camera(src)
    D = grid()
    r = scalp(D)
    T = thickness(D, r)
    q = outline(src, mask) - HC[:2]
    ang, rad = np.arctan2(q[:, 1], q[:, 0]), np.hypot(q[:, 0], q[:, 1])
    bins = 72
    want = np.zeros(bins)
    np.maximum.at(want, ((ang + math.pi) / math.tau * bins).astype(int) % bins, rad)
    centre = (np.arange(bins) + .5) / bins * math.tau - math.pi
    use = (centre > math.radians(-4)) & (centre < math.radians(184)) & (want > 0)
    side = 1 - np.abs(D[..., 2])
    err = None
    for _ in range(16):
        P = HC + D * (r + T)[..., None]
        q = P[..., :2] - HC[:2]
        a = np.arctan2(q[..., 1], q[..., 0])
        kk = ((a + math.pi) / math.tau * bins).astype(int) % bins
        have = np.zeros(bins)
        np.maximum.at(have, kk.ravel(), np.hypot(q[..., 0], q[..., 1]).ravel())
        delta = np.where(use, want - have, 0)
        err = np.abs(delta[use]).max()
        ext = np.r_[delta[-3:], delta, delta[:3]]
        delta = np.convolve(ext, [.1, .2, .4, .2, .1], 'same')[3:-3]
        add = np.interp(((a + math.pi) / math.tau * bins - .5) % bins, np.arange(bins + 1), np.r_[delta, delta[0]])
        T = np.maximum(T + .8 * add * (.40 + .60 * side) * smooth(-1, 3, P[..., 1]), .2)
    # going down, the hair settles onto the head and never flares out again
    y = (HC + D * (r + T)[..., None])[..., 1]
    for i in range(1, NT):
        T[i] = np.where(y[i] < 3.8, np.minimum(T[i], T[i - 1] + .10 * np.abs(y[i - 1] - y[i])), T[i])
    return dict(A=A, b=b, view=view, scale=scale, r=r, T=T, err=err)


def on_shell(sh, d, lift=0.):
    """Points on the hair volume in direction d. lift is in cm from its surface."""
    return HC + d * (look(sh['r'], d) + look(sh['T'], d) + lift)[..., None]


def from_photo(sh, uv, depth=22.):
    """Where photo pixels fall on the hair volume. Pixels just past the outline get the closest point beside it."""
    A, b, v = sh['A'], sh['b'], sh['view']
    base = (uv - b) @ np.linalg.pinv(A).T
    base = base - (base @ v)[..., None] * v + v * float(HC @ v)

    def gap(t):
        q = base + v * t[..., None] - HC
        e = unit(q)
        return np.linalg.norm(q, axis=-1) - look(sh['r'], e) - look(sh['T'], e)
    shape = uv.shape[:-1]
    a, done, out = np.full(shape, depth), np.zeros(shape, bool), np.zeros(shape)
    fa = gap(a)
    best, at = fa.copy(), a.copy()
    for s in np.linspace(depth, -depth, 80)[1:]:
        c = np.full(shape, s)
        fc = gap(c)
        near = fc < best
        best, at = np.where(near, fc, best), np.where(near, c, at)
        cross = ~done & (fa > 0) & (fc <= 0)
        out = np.where(cross, a + (c - a) * np.where(cross, fa / np.maximum(fa - fc, 1e-9), 0), out)
        done |= cross
        a, fa = c, fc
    return base + v * np.where(done, out, at)[..., None], done


def shell_normal(sh, p, e=.25):
    """Outward direction of the hair volume near a point."""
    g = np.empty(p.shape)
    for k in range(3):
        s = np.zeros(3)
        s[k] = e
        f = []
        for q in (p + s - HC, p - s - HC):
            u = unit(q)
            f.append(np.linalg.norm(q, axis=-1) - look(sh['r'], u) - look(sh['T'], u))
        g[..., k] = f[0] - f[1]
    return unit(g)


def base_mesh(sh, inset=.55):
    """The dark mass under the locks. It sinks into the skin at the hairline so there is no visible edge."""
    D = grid()
    skull = HC + D * sh['r'][..., None]
    c = np.zeros(D.shape[:2])
    for dy in (-1.0, -.5, 0, .5, 1.0):
        c += dense(skull + [0, dy, 0]) / 5
    sink = mix(-.35, -1.1, smooth(-4.5, -7, skull[..., 1]))        # the neck curves inwards here
    lift = mix(sink, np.maximum(sh['T'] - inset, .06), smooth(.35, .95, c))
    P = HC + D * (sh['r'] + lift)[..., None]
    faces, idx = [], lambda i, j: i * NP + j % NP
    rows = list(range(0, 40, 3)) + list(range(40, NT, 2))         # coarse on top, finer near the hairline
    for i, i2 in zip(rows, rows[1:]):
        for j in range(0, NP, 3):
            k = (j + 3) % NP
            if max(c[i, j], c[i2, j], c[i2, k], c[i, k]) > .12:
                faces.append((idx(i, j), idx(i2, j), idx(i2, k), idx(i, k)))
    used = np.unique(np.concatenate([np.array(f) for f in faces]))
    new = np.full(NT * NP, -1)
    new[used] = np.arange(len(used))
    return P.reshape(-1, 3)[used], [tuple(int(new[v]) for v in f) for f in faces]


def scatter(rng, pts, count, gap):
    """Pick well spaced points out of many candidates."""
    order = rng.permutation(len(pts))
    keep, cell = [], {}
    for i in order:
        k = tuple((pts[i] // gap).astype(int))
        near = False
        for off in np.ndindex(*(3,) * pts.shape[1]):
            for j in cell.get(tuple(np.array(k) + np.array(off) - 1), ()):
                if np.linalg.norm(pts[j] - pts[i]) < gap:
                    near = True
                    break
            if near:
                break
        if not near:
            keep.append(i)
            cell.setdefault(k, []).append(i)
            if len(keep) >= count:
                break
    return np.array(keep)


def front_guides(sh, z, rng, count, gap, steps, out=10):
    """Lines that follow the strands in the photo, lifted onto the volume."""
    mask, ang, coh = z['mask'], z['ang'], z['coh']
    h, w = mask.shape
    pts = np.argwhere(mask)[:, ::-1].astype(float)
    pick = scatter(rng, pts, count, gap)
    q0 = pts[pick]
    halves = []
    for s in (1, -1):
        q = q0.copy()
        i, j = q[:, 1].astype(int), q[:, 0].astype(int)
        d = np.c_[np.cos(ang[i, j]), np.sin(ang[i, j])] * s
        line, alive, beyond = [q.copy()], np.ones(len(q), bool), np.zeros(len(q))
        for _ in range(steps):
            i, j = np.clip(q[:, 1].astype(int), 0, h - 1), np.clip(q[:, 0].astype(int), 0, w - 1)
            e = np.c_[np.cos(ang[i, j]), np.sin(ang[i, j])]
            e *= np.where((e * d).sum(1) < 0, -1, 1)[:, None]
            inside = mask[i, j]
            t = np.where(inside, .35 + .3 * coh[i, j], .06)[:, None]
            d = unit(d * (1 - t) + e * t)
            beyond += ~inside
            low = (q[:, 1] > 250) & (np.abs(q[:, 0] - 632) < 200)     # never past the edge over the forehead
            alive &= beyond * 4 <= np.where(low, 0, out)
            q = q + d * 4 * alive[:, None]
            line.append(q.copy())
        halves.append(np.array(line))
    L = np.concatenate([halves[1][::-1], halves[0][1:]]).transpose(1, 0, 2)       # one line per seed
    # roots sit nearer the parting, tips point away from it
    part = np.array([575., 120.])
    flip = np.linalg.norm(L[:, 0] - part, axis=1) > np.linalg.norm(L[:, -1] - part, axis=1)
    L[flip] = L[flip][:, ::-1]
    P, _ = from_photo(sh, L)
    for _ in range(3):
        P[:, 1:-1] = P[:, 1:-1] * .5 + (P[:, 2:] + P[:, :-2]) * .25
    d = unit(P - HC)                                        # beside the face, strands past the outline come back to the hair
    off = np.linalg.norm(P - HC, axis=-1) - look(sh['r'], d) - look(sh['T'], d)
    return P - d * np.maximum(off - mix(.1, .7, np.maximum(smooth(3.5, 7, P[..., 1]), smooth(6.8, 5.6, np.abs(P[..., 0])))), 0)[..., None]


def waves(sh, p, light, mask):
    """How bright the hair is in the photo at each point the camera sees, compared with the middle of the range."""
    q = p @ sh['A'].T + sh['b']
    import skin
    inner = (skin.blur(mask.astype(float), 9) > .97).astype(float)            # nearer the outline the bright background shines through
    v = skin.blur(light * inner, 5) + 1e-3 * light[mask].mean()
    v = skin.sample(v / (skin.blur(inner, 5) + 1e-3), q[:, 0], q[:, 1]) / max(float(np.median(light[mask])), 1e-5)
    i, j = np.clip(q[:, 1].astype(int), 0, mask.shape[0] - 1), np.clip(q[:, 0].astype(int), 0, mask.shape[1] - 1)
    seen = smooth(.05, .45, shell_normal(sh, p) @ sh['view']) * mask[i, j]
    return mix(1., np.clip(v, .40, 3.2) ** .85, seen)


def flyaway(sh, rng, count, steps=9):
    """Single loose strands that break up the outline."""
    a = rng.uniform(-math.pi, math.pi, count)
    e = rng.uniform(.15, 1.25, count)
    d = np.c_[np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)]
    p = on_shell(sh, d, -.2)
    n = shell_normal(sh, p)
    v = flow(p, n, rng.uniform(0, math.tau) + rng.normal(0, .8, count))
    L, h, curl = rng.uniform(1.8, 4.2, count)[:, None], rng.uniform(.35, 1.0, count)[:, None], rng.normal(0, .5, count)[:, None]
    line = []
    for t in np.linspace(0, 1, steps):
        q = on_shell(sh, unit(p + v * L * t + np.cross(n, v) * curl * t * t - HC), -.2)
        line.append(q + shell_normal(sh, q) * h * t ** 1.4)
    return np.array(line).transpose(1, 0, 2)


def fringe(sh, rng, count, steps=12, low=0., reach=1.):
    """Strands that leave the skin along the front hairline, rise, and lean over into the rest of the hair."""
    x = np.linspace(-6.4, 6.4, count) + rng.normal(0, .12, count)
    ax = np.abs(x)
    y = mix(6.1 - .012 * x ** 2, 3.2, smooth(3.6, 6.6, ax)) + rng.uniform(-.25, .5, count) - low
    z = np.interp(ax, [0, 2.2, 4, 5.6, 6.5, 6.9], [1.0, .8, .2, -.9, -2.2, -3.3])
    d = unit(np.c_[x, y, z] - HC)
    L = rng.uniform(4.5, 7.0, count) * reach
    sway = (1.7 + .9 * np.sin(x * .9 + 1.0)) * rng.uniform(.6, 1.3, count) + rng.normal(0, .5, count)
    line = []
    for t in np.linspace(0, 1, steps):
        a = d + np.c_[sway * t ** 1.3 * .085, L * t * .095, -L * t * .030]
        a = unit(a)
        out = look(sh['r'], a) + look(sh['T'], a) * smooth(-.05, .42, t) * rng.uniform(.93, 1.04, count)
        line.append(HC + a * out[:, None])
    return np.array(line).transpose(1, 0, 2)


CROWN = HC + np.array([.6, 9.5, -5.5])


def flow(p, n, wave):
    """Direction of the hair where the photo cannot see it."""
    away = unit(p - CROWN)
    down = np.array([0, -1., -.10])
    low = smooth(8.5, 3.0, p[..., 1])[..., None]
    v = away * (1 - .75 * low) + down * low * 1.1
    side = np.cross(n, unit(v))
    a = np.sin(p[..., 0] * .9 + p[..., 1] * .7 + wave) * .5 + np.sin(p[..., 2] * .8 - p[..., 1] * .5 + wave * 1.7) * .45
    v = v + side * (a * (1 - .7 * low[..., 0]))[..., None]
    return unit(v - (v * n).sum(-1, keepdims=True) * n)


def back_guides(sh, z, rng, count, gap, length, steps=14):
    """Lines for the sides, back and top behind the outline."""
    D = grid().reshape(-1, 3)[::1]
    P = on_shell(sh, D)
    skull, edge = HC + D * look(sh['r'], D)[:, None], rng.uniform(.5, 1.6, len(D))      # edge: how low each lock reaches
    hidden = smooth(.34, .10, (shell_normal(sh, P) @ sh['view']))
    q = P @ sh['A'].T + sh['b']
    i, j = np.clip(q[:, 1].astype(int), 0, z['mask'].shape[0] - 1), np.clip(q[:, 0].astype(int), 0, z['mask'].shape[1] - 1)
    seen = z['mask'][i, j] & (hidden < .5)
    grown = P[:, 1] > 3.3                                   # nothing starts lower: a short lock looks like a ball
    ok = np.where((cover(skull) > .6) & ~seen & grown & ((hidden > .3) | (P[:, 2] < -4)))[0]
    pick = ok[scatter(rng, P[ok], count, gap)]
    p = P[pick]
    wave = rng.uniform(0, math.tau) + rng.normal(0, .35, len(p))
    L = np.minimum(np.interp(p[:, 1], [3, 5, 8, 13], [2.6, 3.1, 4.6, 5.6]) * length * rng.uniform(.8, 1.2, len(p)), (p[:, 1] - edge[pick]) * 1.12)
    line = [p.copy()]
    for _ in range(steps):
        p = p + flow(p, shell_normal(sh, p), wave) * (L / steps)[:, None]
        p = on_shell(sh, unit(p - HC))
        line.append(p.copy())
    return np.array(line).transpose(1, 0, 2)


def side_guides(sh, rng, count, steps=10):
    """Locks above the ears. They lie close to the head and fill the space under the heavy hair."""
    s = np.where(np.arange(count) % 2, 1., -1.) * 6.8
    z, y = -rng.uniform(3.3, 8.8, count), rng.uniform(4.0, 5.8, count)
    end = np.c_[s, np.zeros(count), z - rng.uniform(.2, 1.1, count)]
    end[:, 1] = np.maximum(rng.uniform(.3, 1.5, count), hairline(end) + .15)
    a, b, close = unit(np.c_[s, y, z] - HC), unit(end - HC), rng.uniform(.2, .6, count)
    line = []
    for t in np.linspace(0, 1, steps):
        d = unit(a * (1 - t) + b * t + np.c_[0 * s, 0 * s, .035 * np.sin(t * math.pi + s)])
        line.append(HC + d * (look(sh['r'], d) + look(sh['T'], d) * (1 - close * t))[:, None])
    return np.array(line).transpose(1, 0, 2)


def whorl(sh, rng, count, steps=10):
    """Locks that start at the crown and turn outwards, so no bare star shows from behind."""
    c = on_shell(sh, unit(CROWN - HC)[None])
    n = shell_normal(sh, c)[0]
    e = unit(np.cross(n, [1., 0, 0]))
    f = np.cross(n, e)
    a, r = np.arange(count) * 2.39996 + rng.normal(0, .2, count), .1 + 2.3 * np.sqrt(np.arange(count) / count)
    L, turn = rng.uniform(3.0, 4.6, count), rng.uniform(.7, 1.3, count)
    line = []
    for t in np.linspace(0, 1, steps):
        u = a + turn * t
        p = c + (e * np.cos(u)[:, None] + f * np.sin(u)[:, None]) * (r + L * t)[:, None]
        line.append(on_shell(sh, unit(p - HC)))
    return np.array(line).transpose(1, 0, 2)


def resample(L, n):
    s = np.concatenate([np.zeros((len(L), 1)), np.cumsum(np.linalg.norm(np.diff(L, axis=1), axis=2), 1)], 1)
    out = np.empty((len(L), n, 3))
    for i in range(len(L)):
        for k in range(3):
            out[i, :, k] = np.interp(np.linspace(0, s[i, -1], n), s[i], L[i, :, k])
    return out, s[:, -1]


def locks(sh, guides, rng, width, lift, segments=9, across=3, root=.35, tip=.12, puff=.16, roll=.22, tint=(1., 1.), kinds=(0, 1, 2, 3), loose=.14, least=.35):
    """Turn guide lines into tapered, slightly rounded locks. Returns points, faces, texture coordinates and shade."""
    G, length = resample(guides, segments + 1)
    ok = length > least
    G, length = G[ok], length[ok]
    m = len(G)
    t = np.linspace(0, 1, segments + 1)
    N = shell_normal(sh, G)
    T = unit(np.gradient(G, axis=1))
    lift = rng.uniform(lift - loose, lift + loose, m)
    rise = lift[:, None] - root * (1 - smooth(0, .3, t)) + tip * rng.uniform(.2, 1.3, m)[:, None] * smooth(.6, 1, t)
    G = G + N * rise[..., None]
    a = (rng.normal(0, roll, m)[:, None] + rng.normal(0, roll * .7, m)[:, None] * t)[..., None]
    S_ = unit(np.cross(T, N))
    N2 = unit(np.cross(S_, T))
    side, up = S_ * np.cos(a) + N2 * np.sin(a), N2 * np.cos(a) - S_ * np.sin(a)
    w = rng.uniform(*width, m)[:, None] * np.minimum(1, length / 2.5)[:, None] * (.55 + .45 * smooth(0, .25, t)) * (1 - .55 * smooth(.45, 1, t))
    u = np.linspace(-1, 1, across)
    P = G[:, :, None] + side[:, :, None] * (u * .5)[None, None, :, None] * w[:, :, None, None] + up[:, :, None] * ((1 - u ** 2) * puff)[None, None, :, None] * w[:, :, None, None]
    kind = rng.choice(kinds, m)
    flip = rng.integers(0, 2, m) * 2 - 1
    U = (kind[:, None, None] + .5 + .5 * flip[:, None, None] * u[None, None, :] * .96) / 4
    V = np.broadcast_to(1 - t[None, :, None], (m, segments + 1, across))
    U = np.broadcast_to(U, V.shape)
    crest = np.exp(-((t[None] - rng.uniform(.35, .75, m)[:, None]) / .20) ** 2) * rng.uniform(.2, 1.5, m)[:, None]      # each lock catches the light where it bends
    shade = np.broadcast_to((rng.uniform(*tint, m)[:, None] * (.42 + .38 * smooth(0, .35, t) + .55 * crest))[:, :, None], V.shape)
    faces = []
    n = (segments + 1) * across
    for q in range(m):
        o = q * n
        for i in range(segments):
            for j in range(across - 1):
                k = o + i * across + j
                faces.append((k, k + 1, k + across + 1, k + across))
    return P.reshape(-1, 3), faces, np.stack([U, V], -1).reshape(-1, 2), shade.reshape(-1)


def strand_texture(rng, width=256, height=1024, kinds=4):
    """Painted strands for the locks: brightness, coverage and height, one column per kind. Row 0 is the tip end."""
    W = width * kinds
    val, alpha, bump = np.full((height, W), .35), np.zeros((height, W)), np.zeros((height, W))
    v = np.linspace(0, 1, height)                 # 0 at the root
    X = np.arange(width)[None, :]
    for k in range(kinds):
        sl = slice(k * width, (k + 1) * width)
        n = (34, 30, 24, 14)[k % 4]              # full locks first, then looser ones
        spread_ = (.80, .84, .88, .92)[k % 4]
        a1, f1, p1 = rng.uniform(.02, .06), rng.uniform(.5, 1.1), rng.uniform(0, math.tau)
        for layer in range(2):
            for o in rng.permutation(n):
                c = (o + rng.uniform(.2, .8)) / n * 2 - 1
                edge = abs(c)
                a, f, ph = rng.uniform(.004, .03), rng.uniform(.8, 2.2), rng.uniform(0, math.tau)
                end = 1 - rng.uniform(0, .22) - .30 * edge ** 2 * rng.uniform(.4, 1) - (.0 if layer else .10)
                start = .06 * edge * rng.uniform(0, 1)
                x = c * spread_ * (1 - .42 * smooth(.40, 1, v)) + a1 * np.sin(v * f1 * math.tau + p1) + a * np.sin(v * f * math.tau + ph)
                x = (x * .5 + .5) * (width - 1)
                r = (rng.uniform(3.2, 6.2) if layer == 0 else rng.uniform(1.5, 3.0)) * (1 - .78 * smooth(end - .45, end, v)) * smooth(-.01, .04, v - start)
                r = np.where(v < end, r, 0)[:, None]
                d = (X - x[:, None]) / np.maximum(r, 1e-3)
                m = np.where(r > .35, np.sqrt(np.clip(1 - d ** 2, 0, 1)), 0)
                b = rng.uniform(.35, .95) if layer == 0 else rng.uniform(.7, 1.5)
                hit = m > .05
                val[:, sl] = np.where(hit, b * (.35 + .65 * m), val[:, sl])
                bump[:, sl] = np.where(hit, m * r / 6. + layer * .35, bump[:, sl])
                alpha[:, sl] = np.maximum(alpha[:, sl], np.clip((1 - np.abs(d)) * np.maximum(r, 0), 0, 1))
    return val[::-1], alpha[::-1], bump[::-1]


def normal_map(h, strength):
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * strength
    gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * strength
    n = unit(np.stack([-gx, -gy, np.ones_like(h)], -1))
    return n * .5 + .5
