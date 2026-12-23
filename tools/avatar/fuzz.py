"""Beard, moustache, brows, sideburns and the hairline: fine hairs painted on the skin, with raised tufts where the hair is thick."""
import math
import numpy as np
from meshlib import mix, smooth, unit
from skin import AXIS, TALL, blob, blur, front_x, level, turn

JAW = [454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152]       # ear to chin along the edge of the face, left side


def tuft_texture(rng, width=128, height=256, kinds=4):
    """Short tapering hairs that start at different heights, so a card has no visible edge. Row 0 is the tip end."""
    W = width * kinds
    val, alpha = np.full((height, W), .5), np.zeros((height, W))
    v = np.linspace(0, 1, height)
    X = np.arange(width)[None, :]
    for k in range(kinds):
        sl = slice(k * width, (k + 1) * width)
        n = (8, 7, 6, 4)[k]
        for o in rng.permutation(n):
            c = ((o + rng.uniform(.15, .85)) / n * 2 - 1) * .74
            lean, bend = rng.normal(0, .14) + c * .10, rng.normal(0, .16)
            start, end = rng.uniform(0, .30) + .12 * abs(c), rng.uniform(.66, .99)
            x = ((c + lean * v + bend * v ** 2) * .5 + .5) * (width - 1)
            r = rng.uniform(6.5, 10.) * smooth(start - .02, start + .16, v) * (1 - .80 * smooth(end - .5, end, v)) * (v < end)
            d = (X - x[:, None]) / np.maximum(r[:, None], 1e-3)
            m = np.sqrt(np.clip(1 - d ** 2, 0, 1)) * (r[:, None] > .3)
            val[:, sl] = np.where(m > .05, rng.uniform(.6, 1.25) * (.5 + .5 * m), val[:, sl])
            alpha[:, sl] = np.maximum(alpha[:, sl], np.clip((1 - np.abs(d)) * r[:, None] * .9, 0, 1))
    return val[::-1], alpha[::-1]


def jaw_line(src, n=121):
    """The edge of the jaw as a dense line from the middle of the chin to the ear, and how far along it we are (0 to 1)."""
    p = src['p'][JAW][::-1]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.linspace(0, s[-1], n)
    return np.c_[[np.interp(t, s, p[:, k]) for k in range(3)]].T, t / s[-1]


def brow_line(ax):
    """Middle and half height of the brow, at a distance from the middle of the face, as the portrait shows it."""
    at = [1.2, 1.9, 2.4, 3.5, 4.7, 5.6, 6.3, 6.8]
    return np.interp(ax, at, [.50, .68, .85, 1.27, 1.58, 1.30, .85, .50]), np.interp(ax, at, [.26, .34, .40, .45, .42, .32, .24, .14])


def clean(d):
    """Nothing grows where the density is close to zero, so no stray dots appear on the cheeks."""
    return np.clip(d, 0, 1) * smooth(.05, .16, d)


def density(ref, pos, f, src):
    """Where hair grows and how thickly. Outlines follow the beard, the fine variation comes from the photo."""
    x, y = pos[..., 0], pos[..., 1]
    ax = np.abs(x)
    seen = 1 - smooth(.36, .88, blur(ref, 1.2))
    lit = np.where(x < 0, seen, seen[:, ::-1])                     # the side of the face nearest the light
    both = np.where(x < 0, seen * .75 + seen[:, ::-1] * .25, seen * .35 + seen[:, ::-1] * .65)
    # a strap along the jaw: distance to the jaw line, measured up towards the mouth or down under the jaw
    C, s = jaw_line(src)
    q = np.stack([ax, y, pos[..., 2]], -1).reshape(-1, 3)
    ax = front_x(pos)
    dist, at = np.full(len(q), 99.), np.zeros(len(q), int)
    near = np.where((q[:, 1] < -1) & (q[:, 1] > -18))[0]
    for a in range(0, len(near), 40000):
        k = near[a:a + 40000]
        d = np.linalg.norm(q[k, None] - C[None], axis=2)
        at[k] = d.argmin(1)
        dist[k] = d.min(1)
    s, c = s[at], C[at]
    inner = mix(np.array([0, -7., 3.5]), np.array([5.6, -4., .5]), smooth(.25, .75, s)[:, None])
    up = ((q - c) * unit(inner - c)).sum(1) > 0
    top = np.interp(s, [0, .18, .35, .55, .8, 1], [2.75, 2.45, 1.9, 1.35, 1.0, .85])
    low = np.interp(s, [0, .18, .35, .55, .8, 1], [1.55, 1.45, 1.15, .75, .7, .9])
    band = np.where(up, 1 - smooth(top * .55, top * 1.25, dist), 1 - smooth(low * .45, low * 1.15, dist))
    thick = np.interp(s, [0, .3, .5, .75, 1], [1., .95, .74, .55, .7])
    jaw = (band * thick).reshape(ax.shape)
    side = smooth(-3.2, -4.6, pos[..., 2]) * smooth(-2.0, -3.6, y)   # in front of the ear, where the camera saw little
    jaw = jaw * mix(.45 + .75 * lit, 1., np.maximum(side, smooth(-12.4, -13.4, y)))
    lips = blob(ax, y, 0, -8.35, 2.25, 1.05, 0, .2)
    tache = np.maximum(both, .42) * f['tache'] * smooth(-9.4, -8.7, y) * smooth(4.7, 4.1, ax)
    gap = 1 - .40 * np.exp(-(ax / .42) ** 2) * smooth(-7.6, -6.4, y)  # thinner right under the nose
    soul = np.maximum(both * .9, .75) * blob(ax, y, 0, -10.65, 1.25, .95, 0, .5)
    link = .38 * blob(ax, y, 3.75, -9.6, .75, 1.5, .10, .6) * (.35 + lit)      # faint hair joining moustache and beard
    fine = 1 - smooth(.22, .93, blur(ref, .7))                     # the brows are thin enough for skin to show through
    brow = (fine * .6 + fine[:, ::-1] * .4) * f['brow']
    # in the photo the head leans forward, which brings the brows closer to the eyes than the face mesh has them
    n = len(brow)
    row = np.arange(n)[:, None] + np.interp(ax, [3.4, 4.6, 5.6, 6.3], [.47, .32, .10, 0]) * n / TALL
    i, j = np.clip(row.astype(int), 0, n - 2), np.arange(n)[None]
    brow = mix(brow[i, j], brow[i + 1, j], row - row.astype(int))
    mid, half = brow_line(ax)
    brow = brow * (1 - smooth(half * .75, half * 1.35, np.abs(y - mid))) * smooth(1.15, 1.7, ax) * mix(.22, 1., smooth(1.3, 3.5, ax)) * smooth(7.0, 6.4, ax)
    return dict(tache=clean(tache * 1.3) * gap * (1 - .85 * lips), jaw=clean(np.maximum(jaw, link)) * (1 - lips),
                soul=clean(soul) * (1 - lips), brow=clean(brow * 1.12))


def direction(kind, p, n):
    """Which way the hair grows at each root."""
    x, y = p[:, 0], p[:, 1]
    s, ax = np.sign(x) + (x == 0), np.abs(x)
    zero = np.zeros_like(x)
    if kind == 'tache':
        t = smooth(.5, 3.2, ax)
        v = np.c_[s * mix(.85, .48, t), mix(-.62, -.95, t), zero]
    elif kind == 'brow':
        mid = brow_line(ax)[0]
        t = smooth(1.0, 6.0, ax)
        v = np.c_[s * mix(.62, .95, smooth(1.0, 2.6, ax)), mix(.95, -.55, t) + np.clip(mid - y, -.8, .8) * .55, zero]
    elif kind == 'line':                                          # along the hairline, up and across
        v = np.c_[.35 + .09 * x, np.full_like(x, .9), np.full_like(x, -.2)]
    elif kind == 'side':                                          # short sides and nape: down and a little back
        v = np.c_[zero, np.full_like(x, -1.), np.full_like(x, -.35)]
    else:
        t = smooth(2.5, 6.0, ax)
        v = np.c_[-s * .18 * t + .10 * x / 3 * (1 - t), np.full_like(x, -1.), mix(.30, .10, t)]
    return unit(v - (v * n).sum(1, keepdims=True) * n)


def roots(rng, dens, pos, nrm, hit, count, power=1.1):
    """Random points on the skin, in proportion to the density."""
    a = np.arctan2(pos[..., 0], pos[..., 2] + AXIS) / np.pi
    area = np.where(hit, np.clip(dens, 0, 1) ** power, 0) * np.maximum(np.hypot(pos[..., 0], pos[..., 2] + AXIS), 1) / (1.42 - 1.26 * a * a)      # texels at the back are wider
    c = np.cumsum(area.ravel())
    pick = np.searchsorted(c, (np.arange(count) + rng.uniform(0, 1, count)) / count * c[-1])
    pick = np.minimum(pick, area.size - 1)
    rng.shuffle(pick)
    return pick, pos.reshape(-1, 3)[pick] + rng.normal(0, .02, (count, 3)), nrm.reshape(-1, 3)[pick], dens.ravel()[pick]


def unwrap(p):
    a = np.arctan2(p[..., 0], p[..., 2] + AXIS) / np.pi
    return turn(a), level(p[..., 1])


def strokes(rng, kind, dens, pos, nrm, hit, count, length, width, dark=(.5, .95), spread=.28, power=1.1):
    """Paint hairs into the skin texture. Returns how much each texel is covered. width is in cm."""
    size = dens.shape[0]
    _, p, n, w = roots(rng, dens, pos, nrm, hit, count, power)
    d = direction(kind, p, n)
    side = np.cross(n, d)
    a, bend = rng.normal(0, spread, count)[:, None], rng.normal(0, .35, count)[:, None]
    L = rng.uniform(*length, count) * (.6 + .4 * w)
    m = 22
    t = np.linspace(0, 1, m)
    line = p[:, None] + (d * np.cos(a) + side * np.sin(a))[:, None] * (L[:, None] * t)[..., None] + side[:, None] * (bend * L[:, None] * t ** 2)[..., None]
    u, v = unwrap(line)
    r = rng.uniform(*width, count)[:, None] * size / TALL * smooth(-.05, .12, t) * (1 - .75 * smooth(.45, 1, t))
    ink = rng.uniform(*dark, count)[:, None] * np.ones(m)
    X, Y, r, ink = u.ravel() * size - .5, v.ravel() * size - .5, r.ravel(), ink.ravel()
    i, j = np.round(X).astype(int), np.round(Y).astype(int)
    out = np.zeros(size * size, np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            x, y = i + dx, j + dy
            ok = (x >= 0) & (y >= 0) & (x < size) & (y < size)
            cov = np.clip(r + .5 - np.hypot(x - X, y - Y), 0, 1) * ink
            np.maximum.at(out, (y * size + x)[ok], cov[ok])
    return out.reshape(size, size)


def tufts(rng, kind, dens, pos, nrm, hit, count, length, width, lift, stand, segments=2, tint=(.8, 1.2), spread=.26, power=1.1):
    """Raised cards of hair. Returns points, faces, uv, shade, the texel each point is rooted in, and the skin normal there."""
    pick, p, n, w = roots(rng, dens, pos, nrm, hit, count, power)
    m = len(p)
    d = direction(kind, p, n)
    side = np.cross(n, d)
    a = rng.normal(0, spread, m)[:, None]
    d = d * np.cos(a) + side * np.sin(a)
    side = np.cross(n, d)
    L = rng.uniform(*length, m) * (.6 + .4 * w)
    t = np.linspace(0, 1, segments + 1)
    e = (rng.uniform(*stand, m))[:, None] * t ** 1.4 + rng.uniform(*lift, m)[:, None] * smooth(0, .4, t) - .03
    line = p[:, None] + d[:, None] * (L[:, None] * t)[..., None] + n[:, None] * e[..., None]
    roll = rng.normal(0, .5, m)[:, None]
    sd = side * np.cos(roll) + n * np.sin(roll)
    W = rng.uniform(*width, m)[:, None] * np.interp(t, [0, .4, 1], [.62, 1, .22])        # pointed, so it reads as a lock from far away
    P = np.stack([line - sd[:, None] * W[..., None] / 2, line + sd[:, None] * W[..., None] / 2], 2)
    k = rng.integers(0, 4, m)
    U = np.stack([np.broadcast_to((k[:, None] + .02) / 4, W.shape), np.broadcast_to((k[:, None] + .98) / 4, W.shape)], 2)
    V = np.broadcast_to((1 - t)[None, :, None], U.shape)
    shade = np.broadcast_to(rng.uniform(*tint, m)[:, None, None], U.shape)
    q = (segments + 1) * 2
    faces = [(o * q + i * 2, o * q + i * 2 + 1, o * q + i * 2 + 3, o * q + i * 2 + 2) for o in range(m) for i in range(segments)]
    return dict(p=P.reshape(-1, 3), faces=faces, uv=np.stack([U, V], -1).reshape(-1, 2), shade=shade.reshape(-1), texel=np.repeat(pick, q), n=np.repeat(n, q, 0))
