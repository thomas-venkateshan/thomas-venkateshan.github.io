"""What the avatar wears in each part of the site. Every outfit is a list of parts; shapes come from cloth.py."""
import math
import numpy as np
import cloth
import form
from meshlib import mix, normals, smooth, unit


def part(name, mat, p, faces, w, **k):
    return dict(name=name, mat=mat, p=np.asarray(p, float), faces=faces, weights=list(w.items()) if isinstance(w, dict) else w, **k)


def shoulders(p):
    """The trunk with squarer, padded shoulders, for tailored clothes."""
    q = np.stack([np.abs(p[..., 0]), p[..., 1], p[..., 2]], -1)
    return form.smin(form.torso(p), form.capsule(q, (7, 124.8, -1.9), (13.2, 124.3, -1.9), 3.2, 3.1), 2.)


SHIRT_ROOM = .75


def shirt(J, sleeves=False, open_=True, mat='shirt', under=None):
    """under: half width that shows when a jacket is worn over it."""
    V = 118.2                                                 # where the open collar ends
    f = cloth.skirt(form.torso, 90)
    grow = lambda p: np.full(p.shape[:-1], SHIRT_ROOM)
    neck = lambda a: mix(126.2, 130.6, smooth(.6, 2.4, abs(a)))
    edge = (lambda y: np.interp(y, [90, V, V + 3, V + 6, 126.2, 130], [.15, .15, 1.35, 2.7, 3.7, 4.6])) if open_ else (lambda y: .15)

    def wrinkle(P):
        """Cloth pulls gently towards the waist and the buttons."""
        x, y = P[..., 0], P[..., 1]
        a = np.sin(y * .55 + np.abs(x) * .55 + 1.2) * np.exp(-((y - 101) / 9) ** 2) * .16 + np.sin(y * .9 - np.abs(x) * .4) * np.exp(-((y - 93) / 4.5) ** 2) * .22
        return form.slope(P, f) * a[..., None]
    if open_:
        fold = [(3.7, 127.6, 6.2), (5.3, 130.0, 3.7), (6.3, 131.6, .2), (5.2, 132.8, -4.4), (2.6, 133.3, -6.6), (0, 133.4, -7.1)]
        edge_ = [(4.7, 120.3, 9.6), (7.3, 123.4, 6.8), (8.6, 127.6, .8), (7.0, 129.0, -5.6), (3.6, 129.5, -8.6), (0, 129.6, -9.3)]
        stand = [(3.7, 125.0, 6.6), (5.1, 127.0, 3.5), (5.9, 128.6, .0), (4.9, 129.8, -4.3), (2.5, 130.3, -6.4), (0, 130.4, -6.9)]
    else:
        fold = [(.5, 128.2, 6.0), (3.6, 129.2, 4.9), (6.1, 131.2, .4), (5.2, 132.8, -4.4), (2.6, 133.3, -6.6), (0, 133.4, -7.1)]
        edge_ = [(3.4, 121.6, 9.0), (6.4, 124.4, 6.6), (8.4, 127.8, .6), (7.0, 129.0, -5.6), (3.6, 129.5, -8.6), (0, 129.6, -9.3)]
        stand = [(.2, 125.8, 6.4), (3.4, 126.6, 5.0), (5.8, 128.4, .2), (4.9, 129.8, -4.3), (2.5, 130.3, -6.4), (0, 130.4, -6.9)]
    p, F, _ = cloth.shell(f, grow, neck, lambda a: 91.2, rows=20, cols=40, edge=edge, fold=1.6, turn=.2, bend=wrinkle, ring=cloth.hole(fold, .5))
    w = cloth.body_weights(p)
    if under:
        p, F, w = cloth.only(p, F, w, (np.abs(p[:, 0]) < under) & (p[:, 2] > 0) | (p[:, 1] > 124) | (p[:, 1] > 106) & (p[:, 2] > -2))
    out = [part('shirt', mat, p, F, w)]
    top = V + .4 if open_ else 124.
    c, F = cloth.patch(f, [(1.45, top), (-1.45, top), (-1.45, 93), (1.45, 93)], SHIRT_ROOM + .42, m=14, n=3, thick=.3)
    b = []
    for y in ([116.6] if open_ else [122.3, 116.6]) + [109.6, 102.6, 95.6]:
        q = form.front([.0, y], f, SHIRT_ROOM + .50)
        b.append(cloth.button(q, form.slope(q[None], f)[0], r=.52, thick=.16, seg=12))
    out.append(part('placket', mat, c, F, cloth.body_weights(c)))
    q, F = cloth.merge(b)
    out.append(part('shirtbuttons', 'pearl', q, F, cloth.body_weights(q)))
    # collar: a stand around the neck and leaves folded over it
    body = lambda p: np.minimum(form.torso(p), form.capsule(p, (0, 124, -1.6), (0, 136, .1), 5.45))
    p, F, _ = cloth.collar(body, fold, edge_, SHIRT_ROOM + .30, rows=5, n=35, puff=.25, thick=.18, stand=stand)
    w = cloth.body_weights(p)
    k = .35 * smooth(127, 133, p[:, 1])                       # the collar turns a little with the neck
    w = [(a, v * (1 - k)) for a, v in w] + [('neck', k)]
    out.append(part('collar', mat, p, F, w, seam=True))
    if sleeves:
        r = ([-2.5, 4, 10, 20, 27, 35, 44, 47.4], [4.6, 5.0, 5.1, 4.8, 4.6, 4.4, 3.9, 3.7])
        u = ([-2.5, 4, 10, 20, 27, 35, 44, 47.4], [7.4, 6.4, 5.5, 4.9, 4.6, 4.3, 3.9, 3.7])
        s = ([-2.5, 4, 10, 20, 27, 35, 44, 47.4], [5.8, 5.9, 5.5, 4.9, 4.7, 4.4, 4.0, 3.8])
        p, F, w = cloth.sleeve(J, r, u, s, 47.4, folds=.42, seed=8)
        out.append(cloth.both('shirtsleeve', mat, p, F, w))
    out += cuff(J, mat)
    return out


def cuff(J, mat, start=44.6, end=50.4, r=2.85):
    q = ([start, end], [r, r + .1])
    p, F, w = cloth.sleeve(J, q, q, ([start, end], [r + .65, r + .75]), end, start=start, rows=5, cols=18, folds=0, turn=.28, inside=2.5)
    return [cloth.both('cuff', mat, p, F, w)]


def trousers(J, mat='suit', belt=True, waist=93., under=None):
    out = []
    p, F, w = cloth.seat(form.torso, waist=waist)
    out.append(part('seat', mat, p, F, w))
    p, F, w = cloth.leg(J)
    out.append(cloth.both('leg', mat, p, F, w))
    if belt:
        th = np.linspace(-math.pi, math.pi, 41)[:-1]
        rows = []
        g = cloth.skirt(form.torso, 86)
        for y, r in ((93.4, .95), (93.3, 1.45), (90.0, 1.45), (89.9, .95)):
            o = np.tile([[0, y, -.6]], (40, 1))
            rows.append(form.cast(o, np.c_[np.sin(th), np.zeros(40), np.cos(th)], g, r))
        p = np.concatenate(rows)
        F, w = cloth.outward(p, cloth.grid(4, 40, True), np.array([0, 91.6, -.5])), dict(hips=smooth(96, 90, p[:, 1]), spine=1 - smooth(96, 90, p[:, 1]))
        if under:
            p, F, w = cloth.only(p, F, w, (np.abs(p[:, 0]) < under - 1.6) & (p[:, 2] > 0))
        out.append(part('belt', 'leather', p, F, w))
        c = form.front([[0, 91.65]], g, 1.55)[0]
        a = np.array([[-2.0, -1.55], [2.0, -1.55], [2.0, 1.55], [-2.0, 1.55], [-2.0, -1.55]])
        line = np.c_[a[:, 0], a[:, 1], np.zeros(5)]
        fine = np.concatenate([np.linspace(line[i], line[i + 1], 6)[:-1] for i in range(4)] + [line[:1]]) + c
        p, F = cloth.tube(fine, .24, 6, caps=False)
        out.append(part('buckle', 'metal', p, F, dict(hips=np.full(len(p), .7), spine=np.full(len(p), .3))))
    return out


def shoes(J, upper='shoe', sole='sole'):
    out = []
    for name, p, F, w in cloth.shoe(J):
        out.append(cloth.both(name, dict(shoe=upper, sole=sole, laces='laces')[name], p, F, w))
    return out


def lapels(f, grow, inner, outer, mat, m=15, n=6, name='lapels', lift=(.95, .85, .50)):
    """The folded-back front edges of a jacket. inner: the roll line, outer: the visible edge, as (x, y) from top to bottom."""
    I = cloth.curve(np.c_[np.array(inner, float), np.zeros(len(inner))], m)[:, :2]
    O = cloth.curve(np.c_[np.array(outer, float), np.zeros(len(outer))], m)[:, :2]
    cols = []

    def lay(xy, up):
        p0 = form.front(xy, f, 1.6)
        return form.front(xy, f, grow(p0) + up)
    e = unit(O - I + 1e-6)
    fade = smooth(0, .12, np.linspace(1, 0, m))               # the lapel melts into the front edge at the bottom
    cols.append(lay(I + e * .35, .05 * np.ones(m)))
    cols.append(lay(I - e * .10, .45 * fade + .05))
    for t in np.linspace(0, 1, n):
        up = np.interp(t, [0, .35, 1], lift) * fade + .08
        cols.append(lay(I + (O - I) * t, up))
    cols.append(lay(O + e * .02, .02 * np.ones(m)))
    P = np.stack(cols, 1)
    p = P.reshape(-1, 3)
    F = cloth.grid(m, P.shape[1])
    if normals(p, F)[:, 2].sum() < 0:
        F = [q[::-1] for q in F]
    w = {k: v for k, v in cloth.body_weights(p)}
    return cloth.both(name, mat, p, F, w)


def suit(J):
    """The outfit from the portrait: dark open jacket, white shirt with an open collar."""
    f = cloth.skirt(shoulders, 88, .035)
    room = lambda p: 1.80 - .25 * np.exp(-((p[..., 1] - 99) / 8) ** 2) + .15 * smooth(84, 74, p[..., 1])
    neck = lambda a: mix(127.5, 130.4, smooth(.45, 2.2, abs(a)))
    edge = lambda y: np.interp(y, [70, 74, 80, 88, 96, 105, 115, 122, 130], [10.2, 8.0, 6.7, 6.0, 5.7, 5.6, 5.8, 6.1, 6.4])
    hem = lambda a: 71.5 + 2.2 * math.exp(-((abs(a) - .38) / .22) ** 2) * (abs(a) < 1.2)

    def drape(P):
        x, y, z = P[..., 0], P[..., 1], P[..., 2]
        ax = np.abs(x)
        a = .20 * np.sin(y * .42 + ax * .35) * np.exp(-((y - 97) / 8) ** 2) * smooth(6, 12, ax)
        a += .28 * np.sin(np.arctan2(x, z) * 7) * smooth(86, 72, y)
        return form.slope(P, f) * a[..., None]
    fold = [(6.3, 127.4, 7.0), (7.3, 129.3, 3.0), (7.2, 130.7, -.8), (5.8, 131.9, -5.4), (3.0, 132.4, -7.9), (0, 132.5, -8.5)]
    p, F, _ = cloth.shell(f, room, neck, hem, rows=24, cols=48, edge=edge, fold=1.8, turn=.5, bend=drape, ring=cloth.hole(fold, ([1.0, 1.5, 2.1, 2.7], [2.3, 2.3, 1.7, .5])))
    out = [part('jacket', 'suit', p, F, cloth.body_weights(p, legs=.30))]
    out.append(lapels(f, room, [(6.4, 127.6), (6.15, 122.5), (5.8, 115), (5.6, 107), (5.7, 98.5)], [(10.3, 124.6), (11.7, 121.9), (11.0, 114.5), (8.7, 106.0), (5.9, 98.3)], 'suit'))
    body = lambda q: np.minimum(shoulders(q), form.capsule(q, (0, 124, -1.6), (0, 134, .1), 6.0))
    out_ = [(9.4, 125.5, 6.0), (10.6, 126.0, 2.0), (10.4, 127.0, -3.0), (7.6, 127.8, -8.2), (3.9, 128.0, -10.4), (0, 128.1, -11.0)]
    p, F, _ = cloth.collar(body, fold, out_, 2.1, rows=5, n=35, puff=.14, thick=.34, stand=[(6.9, 126.2, 6.0), (7.0, 127.6, 2.6), (6.8, 128.6, -.8), (5.5, 129.6, -5.1), (2.9, 130.0, -7.4), (0, 130.1, -8.0)])
    out.append(part('jacketcollar', 'suit', p, F, cloth.body_weights(p), seam=True))
    top = ([-2.5, 0, 2, 5, 10, 20, 27, 35, 44, 48.8], [3.3, 5.2, 5.8, 6.1, 5.9, 5.5, 5.3, 5.1, 4.5, 4.3])
    und = ([-2.5, 0, 2, 5, 10, 20, 27, 35, 44, 48.8], [8.8, 8.6, 8.0, 7.2, 6.3, 5.6, 5.3, 5.0, 4.5, 4.3])
    sid = ([-2.5, 0, 2, 5, 10, 20, 27, 35, 44, 48.8], [6.6, 6.9, 7.0, 6.9, 6.4, 5.7, 5.4, 5.1, 4.7, 4.5])
    p, F, w = cloth.sleeve(J, top, und, sid, 48.8)
    out.append(cloth.both('sleeve', 'suit', p, F, w))
    # sleeve buttons on the outer back seam
    b = []
    c, d = cloth.on_arm(J, np.array([44.4, 45.8, 47.2]))
    _, n0, z0 = form.arm_axes()
    v = unit(n0 * .45 - z0 * .9)
    for q in c:
        b.append(cloth.button(q + v * 4.62, v, r=.48, thick=.2, seg=10))
    p, F = cloth.merge(b)
    out.append(cloth.both('sleevebuttons', 'button', p, F, dict(foreL=np.ones(len(p)))))
    # pocket flaps, breast pocket, front buttons on the right side
    p, F = cloth.patch(f, [(8.3, 85.6), (14.6, 84.9), (14.4, 80.4), (8.2, 81.0)], 1.75, m=5, n=6, thick=.35)
    w = {k: v for k, v in cloth.body_weights(p, legs=.30)}
    out.append(cloth.both('flaps', 'suit', p, F, w))
    p, F = cloth.patch(f, [(7.6, 112.2), (13.4, 113.4), (13.4, 111.3), (7.7, 110.2)], 1.95, m=3, n=6, thick=.3)
    out.append(part('welt', 'suit', p, F, cloth.body_weights(p)))
    b = []
    for y in (97.2, 87.6):
        q = form.front([-float(edge(y)) - 1.7, y], f, float(room(np.array([0, y, 0.]))) + .02)
        b.append(cloth.button(q, form.slope(q[None], f)[0], r=.85, thick=.28))
    p, F = cloth.merge(b)
    out.append(part('jacketbuttons', 'button', p, F, cloth.body_weights(p)))
    return out + shirt(J, under=8.) + trousers(J, under=8.) + shoes(J)
