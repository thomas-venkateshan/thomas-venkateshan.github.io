"""Eyes: painted eyeballs, the shadow under the upper lid, lash line, lashes, and teeth.
Everything that touches the lids is a function of the head surface, so it follows every shape key."""
import math
import numpy as np
import head
from meshlib import mix, smooth, unit

UPPER = [362, 398, 384, 385, 386, 387, 388, 466, 263]      # inner corner to outer corner, the left eye
LOWER = [362, 382, 381, 380, 374, 373, 390, 249, 263]
WIDE = math.radians(78)                                    # how far round the eyeball the texture reaches


def spline(p, n):
    """Smooth line through points: (k, 3) in, (n, 3) out, evenly spaced over the point numbers."""
    q = np.concatenate([2 * p[:1] - p[1:2], p, 2 * p[-1:] - p[-2:-1]])
    s = np.linspace(0, len(p) - 1, n)
    i = np.minimum(s.astype(int), len(p) - 2)
    t = (s - i)[:, None]
    a, b, c, d = q[i], q[i + 1], q[i + 2], q[i + 3]
    return .5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3)


def texture(rng, iris, size=512, light=(-.36, .40)):
    """The visible front of the eyeball. iris: colours as (inner, outer, rim) in 0-255 display values."""
    y, x = np.mgrid[0:size, 0:size]
    x, y = (x + .5) / size * 2 - 1, (y + .5) / size * 2 - 1
    r, a = np.hypot(x, y) * WIDE, np.arctan2(y, x)
    R = math.asin(.67 / head.EYE)                         # iris edge
    k = r / R
    white = np.array([222, 214, 207.])
    pink = np.array([205, 165, 152.])
    c = mix(white, pink, (.55 * smooth(.62, 1.35, r))[..., None])
    # fibres: noise that depends on the angle, slightly on the radius
    fib = np.zeros_like(r)
    for f, g in ((23, .5), (41, .35), (67, .3), (101, .2)):
        fib += g * np.sin(a * f + rng.uniform(0, 6.3) + 2.2 * np.sin(k * 5 + rng.uniform(0, 6.3)))
    inner, outer, rim = (np.array(v, float) for v in iris)
    q = mix(inner, outer, smooth(.42, .85, k)[..., None]) * (1 + .13 * fib * smooth(.35, .6, k))[..., None]
    q = q * mix(.62, 1.42, smooth(.55, -.75, y / math.sin(R) * WIDE))[..., None]      # darker under the lid, glowing at the bottom
    q = mix(q, rim, (smooth(.80, .99, k) * .92)[..., None])
    q = mix(q, np.array([8, 6, 6.]), (1 - smooth(.32, .39, k))[..., None])
    c = mix(q, c, smooth(.965, 1.05, k)[..., None])
    lx, ly = light[0] * R / WIDE, light[1] * R / WIDE
    big = 1 - smooth(.72, 1.15, np.hypot((x - lx) / (.14 * R / WIDE), (y - ly) / (.17 * R / WIDE)))
    small = .30 * (1 - smooth(.5, 1.2, np.hypot((x + lx * 1.05) / (.13 * R / WIDE), (y + ly * 1.1) / (.11 * R / WIDE))))
    c = mix(c, 255., np.clip(np.maximum(big * .95, small), 0, 1)[..., None])
    return np.clip(c / 255., 0, 1)


def ball(rings=12, seg=26):
    """The front of an eyeball looking along +z, in cm, around its own centre."""
    P, uv = [(0, 0, head.EYE)], [(.5, .5)]
    for f in np.linspace(0, WIDE, rings + 1)[1:]:
        for a in np.linspace(0, math.tau, seg + 1)[:-1]:
            P.append((math.sin(f) * math.cos(a) * head.EYE, math.sin(f) * math.sin(a) * head.EYE, math.cos(f) * head.EYE))
            uv.append((.5 + .498 * f / WIDE * math.cos(a), .5 + .498 * f / WIDE * math.sin(a)))
    F = [(0, 1 + j, 1 + (j + 1) % seg) for j in range(seg)]
    F += [(1 + i * seg + j, 1 + (i + 1) * seg + j, 1 + (i + 1) * seg + (j + 1) % seg, 1 + i * seg + (j + 1) % seg) for i in range(rings - 1) for j in range(seg)]
    return np.array(P), F, np.array(uv)


def edge(h, d, side, which, n):
    """The lid edge as a smooth line, read from the dense head surface d."""
    ids = [int(h['mirror'][v]) if side < 0 else v for v in which]
    return spline(d[ids], n)


def grid(m, n):
    return [(i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j) for i in range(m - 1) for j in range(n - 1)]


def shade(h, d, side, n=17):
    """A soft shadow lying on the eyeball under the upper lid. Returns points, faces and how dark each point is."""
    c = h['eye'] * [side, 1, 1]
    up, low = edge(h, d, side, UPPER, n), edge(h, d, side, LOWER, n)
    rows, dark = [], []
    for t, a in ((-.14, .62), (.10, .50), (.30, .22), (.62, 0)):
        q = up + (low - up) * t
        rows.append(c + unit(q - c) * (head.EYE + .022))
        dark.append(np.full(n, a))
    f = grid(4, n)
    return np.concatenate(rows), f if side < 0 else [q[::-1] for q in f], np.concatenate(dark)


def lashes(h, d, side, rng_seed=3, n=33):
    """The dark line along the upper lid and pointed upper lashes. The lower lash line is painted on the skin."""
    c = h['eye'] * [side, 1, 1]
    up = edge(h, d, side, UPPER, n)
    rng = np.random.default_rng(rng_seed)
    t = np.linspace(0, 1, n)[:, None]                      # 0 at the inner corner
    P, F, o = [], [], 0

    def out(q):
        return unit(q - c)
    # upper line, thicker towards the outer corner, ending in a small flick
    w = .020 + .070 * smooth(.05, .8, t) * (1 - .55 * smooth(.9, 1, t))
    a = up + out(up) * .012 - [0, .012, 0]
    b = up + out(up) * .055 + np.array([0, 1., 0]) * w
    e = up + out(up) * .030 + np.array([0, 1., 0]) * (w * 1.35 + .01)
    P += [a, b, e]
    f = grid(3, n)
    F += f if side < 0 else [q[::-1] for q in f]
    o += 3 * n
    # single lashes: two segments, pointed
    m = 13
    s = np.clip((np.arange(m) + .5 + rng.uniform(-.2, .2, m)) / m, 0, 1)
    for k in range(m):
        i = s[k] * (n - 1)
        j = int(min(i, n - 2))
        r = up[j] + (up[j + 1] - up[j]) * (i - j)
        along = unit(up[min(j + 1, n - 1)] - up[max(j - 1, 0)])
        L = (.13 + .19 * float(smooth(.05, .75, s[k]))) * (1 - .25 * float(smooth(.92, 1., s[k])))
        swing = along * mix(-.35, .75, float(smooth(0, 1, s[k])))
        d1 = unit(out(r) * 1.0 + [0, .10, 0] + swing * .8)
        d2 = unit(out(r) * .55 + [0, .85, 0] + swing)
        q0, q1 = r + out(r) * .01, r + d1 * L * .55
        q2 = q1 + d2 * L * .6
        w0 = along * .030
        P += [np.array([q0 - w0, q0 + w0, q1 - w0 * .7, q1 + w0 * .7, q2])]
        g = [(o, o + 1, o + 3, o + 2), (o + 2, o + 3, o + 4)]
        F += g
        o += 5
    return np.concatenate(P), F


def teeth(h, lower=False, n=61, rows=5):
    """One row of teeth on a smooth arch. Gaps between teeth are shallow grooves, darker in colour."""
    x = np.linspace(-1, 1, n)
    a = x * 1.12
    wide, deep = (2.15, 2.55) if not lower else (1.95, 2.25)
    lip = h['src']['p'][13]
    cy, cz = lip[1], lip[2] - .62 - deep
    cx = np.sin(a) * wide
    czs = cz + np.cos(a) * deep
    size = np.interp(np.abs(x), [0, .22, .24, .42, .44, .64, .66, .82, .84, 1], [1, 1, .92, .92, 1, 1, .92, .92, .9, .9])
    cut = np.array([0, .225, .415, .61, .80, .97]) if not lower else np.array([0, .15, .30, .47, .65, .84, .99])
    g = np.min(np.abs(np.abs(x)[:, None] - cut), 1)
    gap = 1 - smooth(0, .035, g)
    P, C = [], []
    s = -1 if lower else 1
    for i in range(rows):
        t = i / (rows - 1)                                # 0 at the biting edge
        y = cy + (s * (.05 if not lower else .20) + s * t * .95) * 1.0
        yy = y - s * .07 * size * (1 - t) * (1 - gap) + s * .10 * gap * (1 - smooth(0, .35, t))
        bulge = .09 * math.sin(math.pi * min(t * .8 + .12, 1)) * (1 - gap) - .05 * gap
        out = np.c_[np.sin(a), np.zeros(n), np.cos(a)]
        P.append(np.c_[cx, np.broadcast_to(yy, (n,)), czs] + out * bulge[:, None])
        gum = smooth(.70, .92, t + .10 * gap)
        base = mix(np.array([.80, .765, .69]), np.array([.36, .10, .09]), np.reshape(gum, (-1, 1)))
        C.append(base * (1 - .45 * gap * (1 - gum))[:, None] * mix(1., .30, smooth(.55, 1, np.abs(x)))[:, None])
    f = grid(rows, n)
    return np.concatenate(P), f if not lower else [q[::-1] for q in f], np.concatenate(C)


def tongue(h, n=13, m=9):
    lip = h['src']['p'][14]
    u, v = np.meshgrid(np.linspace(-1, 1, n), np.linspace(0, 1, m))
    w = 1.35 * np.sqrt(np.clip(1 - np.clip(1 - v / .35, 0, 1) ** 2, 0, 1))
    P = np.stack([u * w, lip[1] - .62 - .22 * u ** 2 + .10 * v - .10 * np.exp(-(u / .16) ** 2), lip[2] - 1.35 - v * 3.2], -1).reshape(-1, 3)
    return P, grid(m, n)
