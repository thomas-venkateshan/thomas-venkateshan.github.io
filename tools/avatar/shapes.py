"""Expressions and mouth shapes, as displacements of the head. Beard, brows, lashes and lids follow because they read the same surface."""
import math
import numpy as np
import eyes
from head import LOWER, UPPER
from meshlib import mix, smooth, unit

OUTER_LOW = [146, 91, 181, 84, 17, 314, 405, 321, 375]
OUTER_TOP = [185, 40, 39, 37, 0, 267, 269, 270, 409]
HINGE = np.array([0, -4.2, -7.0])


def family(h):
    """For the lining of lids and lips: which measured point every extra point grew from."""
    root = np.arange(len(h['cage']))
    for a in sorted(h['child']):
        root[h['child'][a]] = root[a]
    return root


def blink(h, side):
    P, c, M = h['points'], h['eye'] * [side, 1, 1], h['mirror']
    up = [int(M[v]) if side < 0 else v for v in eyes.UPPER]
    low = [int(M[v]) if side < 0 else v for v in eyes.LOWER]

    def angle(q):
        return np.arctan2(q[..., 1] - c[1], q[..., 2] - c[2])
    x = P[up][:, 0] * side
    order = np.argsort(x)
    xs, au, al = x[order], angle(P[up])[order], angle(P[low])[np.argsort(P[low][:, 0] * side)]
    xl = np.sort(P[low][:, 0] * side)
    d = np.zeros_like(P)
    turn = np.zeros(len(P))
    for i in range(468):
        q = P[i] * [side, 1, 1]
        if not (1.0 < q[0] < 6.2 and -2.6 < q[1] < 2.6 and q[2] > -1.6):
            continue
        a = angle(P[i])
        u, l = np.interp(q[0], xs, au), np.interp(q[0], xl, al)
        open_ = max(u - l, 0)
        if a >= (u + l) / 2 - 1e-6:
            turn[i] = -open_ * .90 * (1 - smooth(0, .80, a - u)) * (1 - smooth(.30, .85, q[1]))      # the skin under the brow stays
        else:
            turn[i] = open_ * .10 * (1 - smooth(0, .40, l - a))
    root = family(h)
    for i in range(468, len(P)):
        turn[i] = turn[root[i]] if root[i] in set(up + low) else 0
    r = P - c
    y, z = r[:, 1], r[:, 2]
    co, si = np.cos(turn), np.sin(turn)
    d[:, 1], d[:, 2] = y * co + z * si - y, z * co - y * si - z
    return d


def around(P, at, r):
    """1 at a point on the face, fading to 0 around it."""
    q = (P - np.array(at)) / np.array(r)
    return np.exp(-(q ** 2).sum(1))


def relax(h, amount=.06):
    """At rest the lids hang a little lower than the detector measured them."""
    d = blink(h, 1) + blink(h, -1)
    pin = np.ones(len(d))
    pin[468:h['back'][0][0]] = 0
    h['cage'] = h['cage'] + amount * h['ref'].fit(d, 4, pin)
    h['points'] = h['points'] + amount * d
    return h


def build(h):
    P, root = h['points'], family(h)
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    s, ax = np.sign(x), np.abs(x)
    n = len(P)
    lip_low = np.zeros(n, bool)
    lip_low[LOWER + OUTER_LOW] = True
    lip_top = np.zeros(n, bool)
    lip_top[UPPER + OUTER_TOP] = True
    first_back = h['back'][0][0]
    inner = np.zeros(n, bool)
    for r in h['inside'][1:]:
        inner[r] = True
    inner[h['inside'][-1][-1] + 1 if h['inside'][-1][-1] + 1 < first_back else h['inside'][-1][-1]] = True
    face = (np.arange(n) < 468)
    out = {'blinkL': blink(h, 1), 'blinkR': blink(h, -1)}

    # brows
    up = (around(P, (3.9, 1.7, .8), (3.2, 1.35, 9)) + around(P, (-3.9, 1.7, .8), (3.2, 1.35, 9))) * face
    d = np.zeros_like(P)
    d[:, 1] = .62 * np.clip(up, 0, 1) * smooth(-.6, .9, y)
    out['brow'] = d
    d = np.zeros_like(P)
    k = np.clip(around(P, (1.7, 1.3, 1.6), (1.5, 1.2, 9)) + around(P, (-1.7, 1.3, 1.6), (1.5, 1.2, 9)), 0, 1) * face * smooth(-.4, .8, y)
    d[:, 1], d[:, 0] = -.34 * k, -s * .16 * k
    out['frown'] = d

    # jaw: turn around the hinge in front of the ears
    w = smooth(-6.4, -10.2, y - .10 * np.clip(ax - 2.4, 0, 9)) * face
    w[lip_top], w[lip_low] = 0, 1
    lips = lip_low | lip_top
    corner = smooth(1.4, 2.7, ax)
    w = np.where(lips, mix(w, .42, corner), w)
    near = face & ~lips & (np.abs(y + 8.2) < 2.2) & (ax < 4.6)         # skin around the corners
    w = np.where(near, mix(w, smooth(-6.8, -10.0, y), .7), w)
    below = ~face & ~inner & (y < -8)                                   # under the jaw, easing out down the neck
    w = np.where(below, smooth(-8.0, -1.0, z) * smooth(-21, -14.5, y), w)
    for i in np.where(inner)[0]:
        w[i] = w[root[i]] if root[i] < 468 else .5
    a = math.radians(11.5) * w
    r = P - HINGE
    co, si = np.cos(a), np.sin(a)
    d = np.c_[np.zeros(n), r[:, 1] * co - r[:, 2] * si - r[:, 1], r[:, 2] * co + r[:, 1] * si - r[:, 2]]
    d[:, 0] = -s * .10 * w * np.clip(ax / 2.4, 0, 1) * (np.abs(y + 8.5) < 2.5)
    out['open'] = d

    mouth = (np.exp(-((ax / 3.6) ** 2) - ((y + 8.2) / 2.1) ** 2) * face)
    mouth[lips] = 1
    follow = np.where(inner, 1., 0)
    side_ = np.where(root < 468, root, 0)
    upper = np.isin(root, UPPER + OUTER_TOP).astype(float) * (1 - np.isin(root, [78, 308]))
    lower = np.isin(root, LOWER + OUTER_LOW).astype(float) * (1 - np.isin(root, [78, 308]))
    mid = 1 - smooth(1.2, 2.45, ax)

    def lipmove(cx, cy, cz, top, bottom, forward=0., reach=2.0):
        """Move the corners by (cx, cy, cz), and the middle of each lip up, down or forward."""
        near = np.exp(-(((ax - 2.6) / reach) ** 2) - ((y + 8.1) / (reach * .95)) ** 2 - ((z - 1.0) / 4.0) ** 2) * face
        t = np.where(lips | inner, smooth(0, 2.45, ax) ** 1.15, near)
        d = np.c_[s * cx * t, cy * t, cz * t]
        near_mid = np.exp(-((ax / 1.9) ** 2) - ((y + 8.1) / 1.5) ** 2) * face
        up_ = np.where(lips | inner, upper * mid, near_mid * (y > -8.05))
        lo_ = np.where(lips | inner, lower * mid, near_mid * (y <= -8.05))
        d[:, 1] += top * up_ + bottom * lo_
        d[:, 2] += forward * np.where(lips | inner, 1 - .55 * smooth(.6, 2.5, ax), np.exp(-((ax / 2.4) ** 2) - ((y + 8.1) / 1.7) ** 2) * face)
        return d
    out['open'] = out['open'] + lipmove(0, 0, 0, .24, 0)                # the upper lip rises a little and shows the teeth
    d = lipmove(.50, .46, -.34, .02, .05, reach=2.1)
    cheek = np.clip(around(P, (4.5, -4.3, .8), (2.1, 1.9, 9)) + around(P, (-4.5, -4.3, .8), (2.1, 1.9, 9)), 0, 1) * face
    d += np.c_[s * .10 * cheek, .34 * cheek, .20 * cheek]
    lid = np.clip(around(P, (3.5, -1.5, .5), (1.6, .5, 9)) + around(P, (-3.5, -1.5, .5), (1.6, .5, 9)), 0, 1) * face
    d[:, 1] += .07 * lid
    out['smile'] = d
    out['wide'] = lipmove(.36, .04, -.20, .16, -.26, reach=1.9)
    # rounded: corners come in, lips push forward, a small opening
    d = lipmove(-.62, 0, .24, .03, -.24, .50, reach=1.9)
    out['round'] = d
    # f and v: lower lip under the upper teeth
    d = lipmove(.05, 0, 0, .14, .16)
    d[:, 2] += -.24 * lower * mid
    out['fv'] = d
    # m, b and p: lips pressed together
    d = lipmove(.04, 0, -.04, -.05, .06)
    d[:, 2] += -.13 * (upper + lower) * mid
    out['press'] = d
    pin = np.ones(n)
    pin[468:first_back] = 0
    M = h['mirror']
    dense = {}
    for k, d in out.items():
        if k not in ('blinkL', 'blinkR'):
            d = (d + d[M] * [-1, 1, 1]) / 2
        dense[k] = h['ref'].apply(h['ref'].fit(d, 4, pin))
    return dense
