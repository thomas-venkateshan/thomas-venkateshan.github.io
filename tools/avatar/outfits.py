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
        r = ([-2.5, .5, 4, 10, 20, 27, 35, 44, 47.4], [3.85, 4.75, 5.0, 5.1, 4.8, 4.6, 4.4, 3.9, 3.7])   # starts just above the vest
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
    return out


LEGS = ('seat', 'leg')


def basics(J):
    """Shirt and belt as they show under an open coat."""
    return shirt(J, under=8.) + [q for q in trousers(J, under=8.) if q['name'] not in LEGS]


def legs(J):
    return trousers(J, belt=False) + shoes(J)


HEAD = np.array([0, 145.4, 8.0]) + [0, 3.6, -6.6]             # middle of the skull


def behind(f):
    """The same shape seen from the back, for pieces laid on the back."""
    return lambda p: f(p * [1, 1, -1])


def back_patch(f, corners, room, **k):
    p, F = cloth.patch(behind(f), corners, room, **k)
    return p * [1, 1, -1], [q[::-1] for q in F]


def ribbon(line, f, width, room, thick=.35):
    """A strap that lies on a shape."""
    c = cloth.rest(np.asarray(line, float), f, room)
    n, t = form.slope(c, f), unit(np.gradient(c, axis=0))
    s = unit(np.cross(t, n)) * width / 2
    rows = np.stack([c - s - n * thick, c - s * .94, c + s * .94, c + s - n * thick], 1)
    p = rows.reshape(-1, 3)
    return p, cloth.outward(p, cloth.grid(len(c), 4), np.array([0, 112., -1.]))


def box(at, size, power=.35, m=12, n=24, bend=None):
    """A rounded box."""
    v, u = np.meshgrid(np.linspace(-math.pi / 2, math.pi / 2, m), np.linspace(0, math.tau, n + 1)[:-1], indexing='ij')
    g = lambda a: np.sign(a) * np.abs(a) ** power
    p = np.stack([g(np.cos(v)) * g(np.sin(u)), g(np.sin(v)), g(np.cos(v)) * g(np.cos(u))], -1).reshape(-1, 3) * np.array(size) / 2
    p = p + np.array(at)
    return p, cloth.outward(p, cloth.grid(m, n, True), np.array(at, float))


def dome(at, rx, ry, rz, low=0., rows=10, n=36, thick=.4):
    """A cap: half an ellipsoid with an inner side."""
    a, u = np.linspace(math.pi / 2 - .02, math.asin(low), rows), np.linspace(0, math.tau, n + 1)[:-1]
    ring = lambda k, e: np.c_[np.sin(u) * (rx - e) * math.cos(k), np.full(n, (ry - e) * math.sin(k)), np.cos(u) * (rz - e) * math.cos(k)]
    P = [ring(k, 0) for k in a] + [ring(k, thick) for k in a[::-1][:4]]
    p = np.concatenate(P) + np.array(at)
    F = cloth.grid(rows, n, True)
    F = cloth.outward(p[:rows * n], F, np.array(at, float))
    G = cloth.grid(5, n, True)
    s = (rows - 1) * n
    G = cloth.outward(p[s:], G, np.array(at, float) + [0, 0, 0])
    return p, F + [tuple(v + s for v in q[::-1]) for q in G]


def tip(p, turn=9):
    """Tilt a hat towards the forehead."""
    a, q = math.radians(turn), p - HEAD
    return np.c_[q[:, 0], q[:, 1] * math.cos(a) - q[:, 2] * math.sin(a), q[:, 1] * math.sin(a) + q[:, 2] * math.cos(a)] + HEAD


def rigid(name, mat, p, F, joint='head'):
    return dict(name=name, mat=mat, p=p, faces=F, joint=joint)


def drape(f, stiff):
    """Soft upright folds that grow towards the hem."""
    return lambda P: form.slope(P, f) * (stiff * np.sin(np.arctan2(P[..., 0], P[..., 2]) * 9) * smooth(92, 60, P[..., 1]))[..., None]


def coat(J, mat, room, hem, edge, neck=127.5, flare=.05, fold=None, stiff=.28, rows=26, legs=.4, shape=None):
    f = cloth.skirt(shape or shoulders, 88, flare)
    line = lambda a: mix(neck, 130.4, smooth(.45, 2.2, abs(a)))
    fold = fold or [(6.3, 127.4, 7.0), (7.3, 129.3, 3.0), (7.2, 130.7, -.8), (5.8, 131.9, -5.4), (3.0, 132.4, -7.9), (0, 132.5, -8.5)]
    p, F, _ = cloth.shell(f, room, line, lambda a: hem, rows=rows, cols=48, edge=edge, fold=1.6, turn=.45, bend=drape(f, stiff), ring=cloth.hole(fold, ([1.0, 1.5, 2.1, 2.7], [2.3, 2.3, 1.7, .5])))
    return f, p, F, cloth.body_weights(p, legs=legs)


def arms(J, mat, grow=0., end=48.8, name='sleeve', last=None, folds=.28, wide=0.):
    t = [-2.5, 0, 2, 5, 10, 20, 27, 35, 44, end]
    bell = [wide * float(smooth(12, end, a)) for a in t]
    R = lambda *v: (t, [a + grow + b for a, b in zip(v[:-1], bell)] + [last or v[-1] + grow + wide])
    p, F, w = cloth.sleeve(J, R(3.3, 5.2, 5.8, 6.1, 5.9, 5.5, 5.3, 5.1, 4.5, 4.3), R(8.8, 8.6, 8.0, 7.2, 6.3, 5.6, 5.3, 5.0, 4.5, 4.3), R(6.6, 6.9, 7.0, 6.9, 6.4, 5.7, 5.4, 5.1, 4.7, 4.5), end, folds=folds)
    return cloth.both(name, mat, p, F, w)


def lab(J):
    """A white lab coat over shirt and trousers."""
    room = lambda p: 1.9 + .25 * smooth(90, 60, p[..., 1])
    edge = lambda y: np.interp(y, [46, 60, 88, 105, 122, 130], [8.0, 6.9, 5.9, 5.6, 6.1, 6.4])
    f, p, F, w = coat(J, 'coat', room, 47., edge)
    out = [part('body', 'coat', p, F, w), arms(J, 'coat', .1)]
    out.append(lapels(f, room, [(6.4, 127.6), (6.15, 122.5), (5.8, 116), (5.7, 108)], [(10.3, 124.6), (11.4, 121.6), (9.8, 115), (5.9, 107.8)], 'coat'))
    fold = [(6.3, 127.4, 7.0), (7.3, 129.3, 3.0), (7.2, 130.7, -.8), (5.8, 131.9, -5.4), (3.0, 132.4, -7.9), (0, 132.5, -8.5)]
    edge_ = [(9.4, 125.5, 6.0), (10.6, 126.0, 2.0), (10.4, 127.0, -3.0), (7.6, 127.8, -8.2), (3.9, 128.0, -10.4), (0, 128.1, -11.0)]
    body = lambda q: np.minimum(shoulders(q), form.capsule(q, (0, 124, -1.6), (0, 134, .1), 6.0))
    p, F, _ = cloth.collar(body, fold, edge_, 2.2, rows=5, n=35, puff=.14, thick=.34, stand=[(6.9, 126.2, 6.0), (7.0, 127.6, 2.6), (6.8, 128.6, -.8), (5.5, 129.6, -5.1), (2.9, 130.0, -7.4), (0, 130.1, -8.0)])
    out.append(part('collar', 'coat', p, F, cloth.body_weights(p), seam=True))
    p, F = cloth.patch(f, [(9.3, 82), (15.4, 81.6), (15.2, 67.4), (9.5, 67)], 2.15, m=10, n=9, thick=.45)
    p = p + form.slope(p, f) * (.25 * smooth(90, 60, p[:, 1]))[:, None] + drape(f, .28)(p)           # lies on the folds of the coat
    out.append(cloth.both('pockets', 'coat', p, F, dict(cloth.body_weights(p, legs=.4))))
    p, F = cloth.patch(f, [(8.8, 111.6), (14.3, 111.8), (14.1, 103.8), (9.0, 103.6)], 2.55, m=6, n=6, thick=.65)
    out.append(part('pocket', 'coat', p, F, cloth.body_weights(p)))
    pens = []
    for x, h in ((10.4, 114.9), (11.6, 114.3)):
        a, b = form.front([[x, 109.5]], f, 2.2)[0], form.front([[x, h]], f, 2.2)[0]
        pens.append(cloth.tube(np.linspace(a, b, 4), .27, 8))
    p, F = cloth.merge(pens)
    out.append(part('pens', 'accent', p, F, cloth.body_weights(p)))
    b = []
    for y in (104, 92, 80, 68):
        q = form.front([-float(edge(y)) - 1.5, y], f, float(room(np.array([0, y, 0.]))) + .02)
        b.append(cloth.button(q, form.slope(q[None], f)[0], r=.75, thick=.25, seg=10))
    p, F = cloth.merge(b)
    out.append(part('buttons', 'pearl', p, F, cloth.body_weights(p, legs=.4)))
    return out


def site(J):
    """High-visibility vest over a work shirt, and a hard hat."""
    s = shirt(J, sleeves=True, mat='work')
    out = []
    for q in s:
        if q['name'] == 'shirt':
            p, F, w = cloth.only(q['p'], q['faces'], q['weights'], q['p'][:, 1] > 114)
            q = part('shirt', 'work', p, F, w)
        if q['name'] not in ('placket', 'shirtbuttons'):
            out.append(q)
    f = cloth.skirt(form.torso, 86, .02)
    neck = lambda a: mix(117.5, 129.6, smooth(.35, 1.7, abs(a)))
    p, F, _ = cloth.shell(f, lambda p: np.full(p.shape[:-1], 1.75), neck, lambda a: 76., rows=22, cols=48, turn=.4, ring=lambda a: 9.6)
    w = cloth.body_weights(p, legs=.3)
    out.append(part('vest', 'hivis', p, F, w))
    th = np.linspace(-math.pi, math.pi, 49)[:-1]
    for i, y in enumerate((98.5, 86.5)):
        rows = [form.cast(np.tile([[0, h, -1.]], (48, 1)), np.c_[np.sin(th), np.zeros(48), np.cos(th)], f, r) for h, r in ((y + 2.4, 1.5), (y + 2.3, 2.3), (y - 2.3, 2.3), (y - 2.4, 1.5))]
        p = np.concatenate(rows)
        out.append(part('band%d' % i, 'reflect', p, cloth.outward(p, cloth.grid(4, 48, True), np.array([0, y, -1.])), cloth.body_weights(p, legs=.3)))
    p, F = cloth.patch(f, [(7.2, 122.5), (11.0, 121.6), (11.6, 100.6), (7.4, 100.6)], 1.98, m=9, n=4, thick=.3)
    out.append(cloth.both('stripes', 'reflect', p, F, dict(cloth.body_weights(p))))
    p, F = back_patch(f, [(7.2, 122.5), (11.0, 121.6), (11.6, 100.6), (7.4, 100.6)], 1.98, m=9, n=4, thick=.3)
    out.append(cloth.both('backstripes', 'reflect', p, F, dict(cloth.body_weights(p))))
    p, F = cloth.patch(f, [(.35, 117), (-.35, 117), (-.35, 77), (.35, 77)], 1.98, m=14, n=2, thick=.25)
    out.append(part('zip', 'metal', p, F, cloth.body_weights(p, legs=.3)))
    c = HEAD + [0, 1.6, 0]
    a, A = dome(c, 9.9, 9.6, 11.2, rows=11)
    q, Q = cloth.tube(np.array([[math.sin(u) * 10.1, .15, math.cos(u) * 11.4] for u in np.linspace(0, math.tau, 41)]) + c, .42, 6, caps=False)
    u = np.linspace(-1.15, 1.15, 25)
    brim = np.concatenate([np.c_[np.sin(u) * (10.0 + k * e), np.full(25, h - .10 * k), np.cos(u) * (11.2 + k * e)] for k, h, e in ((0, .35, np.cos(u * 1.35)), (1.8, .28, np.cos(u * 1.35)), (3.2, .05, np.cos(u * 1.35)), (3.2, -.35, np.cos(u * 1.35)), (0, -.15, np.cos(u * 1.35)))]) + c
    B = cloth.outward(brim, cloth.grid(5, 25), c + [0, 0, 11.8])
    ridge = np.array([[0, math.cos(v) * 9.75, math.sin(v) * 11.3] for v in np.linspace(-1.25, 1.25, 21)])
    ridges = [cloth.tube(ridge * [1, k, 1] + [x, 0, 0] + c, r, 8) for x, r, k in ((0, .95, 1.), (3.1, .55, .955), (-3.1, .55, .955))]
    p, F = cloth.merge([(a, A), (q, Q), (brim, B)] + ridges)
    out.append(rigid('helmet', 'helmet', tip(p), F))
    return out


def hoodie(J):
    """A hoodie with headphones around the neck."""
    f = cloth.skirt(shoulders, 86, .0)
    room = lambda p: 2.0 + .9 * np.exp(-((p[..., 1] - 84) / 6) ** 2) - .2 * smooth(80, 77, p[..., 1])
    neck = lambda a: mix(125.6, 130.6, smooth(.5, 2.0, abs(a)))

    def drape(P):
        x, y, z = P[..., 0], P[..., 1], P[..., 2]
        a = .32 * np.sin(y * .5 + np.abs(x) * .3) * np.exp(-((y - 90) / 8) ** 2) * smooth(3, 10, np.abs(x))
        return form.slope(P, f) * a[..., None]
    p, F, _ = cloth.shell(f, room, neck, lambda a: 75.5, rows=24, cols=48, turn=.5, bend=drape, ring=lambda a: 7.4)
    out = [part('body', 'fleece', p, F, cloth.body_weights(p, legs=.25)), arms(J, 'fleece', .35, 47.6, last=4.3, folds=.4)]
    q = ([46.6, 51.4], [3.7, 3.3])
    p, F, w = cloth.sleeve(J, q, q, ([46.6, 51.4], [4.2, 3.9]), 51.4, start=46.6, rows=5, cols=18, folds=0, turn=.3, inside=2.5)
    out.append(cloth.both('rib', 'fleece', p, F, w))
    # the hood lies folded behind the neck
    u = np.linspace(0, math.tau, 45)[:-1]
    ring = np.c_[np.sin(u) * 8.1, 127.6 + 3.2 * smooth(1, -.4, np.cos(u)) - 2.6 * smooth(.3, 1, np.cos(u)), -1.6 + np.cos(u) * np.where(np.cos(u) > 0, 8.6, 9.6)]
    ring = np.concatenate([ring, ring[:1]])
    k = smooth(.4, -.9, np.cos(np.r_[u, 0]))
    v = np.linspace(0, math.tau, 13)[:-1]
    out_ = unit((ring - [0, 0, -1.6]) * [1, 0, 1])
    P = ring[:, None] + out_[:, None] * (np.cos(v)[None, :, None] * (1.6 + 2.6 * k)[:, None, None]) + np.array([0, 1., 0]) * (np.sin(v)[None, :] * (1.8 + 2.3 * k)[:, None] - (2.4 * k)[:, None] * np.clip(np.cos(v), 0, 1)[None])[..., None]
    p = P[:-1].reshape(-1, 3)
    n = 12
    F = [(i * n + j, i * n + (j + 1) % n, (i + 1) % 44 * n + (j + 1) % n, (i + 1) % 44 * n + j) for i in range(44) for j in range(n)]
    out.append(part('hood', 'fleece', p, cloth.outward(p, F, np.repeat(ring[:-1], n, 0)), cloth.body_weights(p)))
    cord = [cloth.tube(cloth.curve(np.array([form.front([[s * 2.6, 125.0]], f, 3.6)[0], form.front([[s * 3.3, 120]], f, 2.5)[0], form.front([[s * 3.1, h]], f, 2.45)[0]]), 9), .26, 6) for s, h in ((1, 110), (-1, 108.5))]
    p, F = cloth.merge(cord)
    out.append(part('cords', 'pearl', p, F, cloth.body_weights(p)))
    p, F = cloth.patch(f, [(7.0, 95), (-7.0, 95), (-11.5, 80.5), (11.5, 80.5)], 2.95, m=8, n=12, thick=.5)
    out.append(part('pouch', 'fleece', p, F, cloth.body_weights(p, legs=.25)))
    # headphones
    u = np.linspace(-2.25, 2.25, 33)
    band = np.c_[np.sin(u) * 11.0, 127.6 + 8.6 * smooth(-.6, .9, np.cos(u)), -1.8 - np.cos(u) * 11.4]
    p, F = cloth.tube(band, .75, 10)
    out.append(rigid('band', 'phones', p, F, 'chest'))
    cups = []
    for s in (1, -1):
        c = band[-1 if s > 0 else 0] + [0, .4, 2.0]
        d = unit(np.array([-s * .45, .10, .88]))
        cups.append((c, d))
    p, F = cloth.merge([cloth.button(c - d * .9, d, r=3.7, thick=2.4, seg=22) for c, d in cups])
    out.append(rigid('cups', 'phones', p, F, 'chest'))
    p, F = cloth.merge([cloth.button(c + d * 1.25, d, r=2.3, thick=.35, seg=20) for c, d in cups])
    out.append(rigid('lights', 'accent', p, F, 'chest'))
    return out


def hike(J):
    """A quilted jacket and a backpack."""
    f = cloth.skirt(shoulders, 86, .0)
    room = lambda p: 2.0 - .8 * smooth(10, 8, np.hypot(p[..., 0], p[..., 2] + 1.4)) * smooth(119, 123, p[..., 1])

    def quilt(P):
        a = .75 * np.abs(np.sin((P[..., 1] - 76) / 6.2 * math.pi)) ** .6 - .35
        return form.slope(P, f) * a[..., None]
    p, F, _ = cloth.shell(f, room, None, lambda a: 76., rows=49, cols=40, turn=.5, bend=quilt, ring=lambda a: 1 / math.hypot(math.sin(a) / 7.1, math.cos(a) / 7.8))
    rim = p[:40]
    out = [part('jacket', 'padded', p, F, cloth.body_weights(p, legs=.25)), arms(J, 'padded', .5, 49.4, last=4.3, folds=.5)]
    p, F = cloth.patch(f, [(.45, 126), (-.45, 126), (-.45, 77), (.45, 77)], 2.55, m=18, n=2, thick=.6)
    out.append(part('zip', 'accent', p, F, cloth.body_weights(p, legs=.25)))
    # the edge of the jacket ends inside the standing collar, which starts just below it
    u = np.linspace(0, math.tau, 41)[:-1]
    lift = 3.0 * smooth(.9, -.1, np.cos(u))
    low = np.interp(u, np.arctan2(rim[:, 0], rim[:, 2] + 1.4), rim[:, 1], period=math.tau) - 1.2
    rows = []
    for t, up, r in ((0, 0, 2.0), (.55, 0, 1.65), (1, 0, 1.3), (1, .2, .75), (1, -2.3, .55)):
        y = mix(low, 130.9 + lift, t) + up
        rows.append(np.c_[np.sin(u) * (5.9 + r), y, -1.4 + np.cos(u) * (6.6 + r) - .3 * (y - 126.6 - lift) * np.clip(-np.cos(u), 0, 1)])
    p = np.concatenate(rows)
    out.append(part('collar', 'padded', p, cloth.outward(p[:80], cloth.grid(2, 40, True), np.array([0, 129., -1.4])) + cloth.grid(5, 40, True)[40:], cloth.body_weights(p)))
    g = lambda p: f(p) - 2.3
    line = [(9.0, 126.0, -8.5), (9.4, 128.2, -3.0), (9.2, 126.6, 3.5), (9.6, 121.0, 8.5), (10.8, 113.0, 11.0), (13.0, 105.0, 9.5), (15.8, 99.0, 3.0), (14.5, 96.5, -6.0)]
    p, F = ribbon(cloth.curve(line, 30), f, 4.0, 2.75, .5)
    out.append(cloth.both('straps', 'pack', p, F, dict(cloth.body_weights(p))))
    p, F = cloth.merge([box((0, 111.5, -20.6), (28, 38, 13.5), .42, 14, 28), box((0, 104, -28.0), (21, 18, 6), .45, 10, 20)])
    out.append(rigid('pack', 'pack', p, F, 'chest'))
    p, F = cloth.merge([box((0, 125.0, -20.9), (28.6, 13.5, 14.6), .5, 10, 28), box((0, 111.8, -28.2), (21.4, 2.0, 6.3), .5, 6, 20)])
    out.append(rigid('packtop', 'packtop', p, F, 'chest'))
    p, F = cloth.tube(np.array([[-15.5, 134.0, -20.5], [15.5, 134.0, -20.5]]) @ np.eye(3), 3.3, 14)
    out.append(rigid('mat', 'accent', p, F, 'chest'))
    return out


def grad(J):
    """Graduation gown, stole and cap."""
    room = lambda p: 2.5 + 1.0 * smooth(110, 60, p[..., 1])
    edge = lambda y: np.interp(y, [30, 60, 100, 122, 130], [.12, .12, .12, 4.6, 6.0])
    f, p, F, w = coat(J, 'gown', room, 24., edge, flare=.12, stiff=.75, rows=28, legs=.35)
    out = [part('gown', 'gown', p, F, w), arms(J, 'gown', .7, 47.0, folds=.6, wide=4.6)]
    front = [form.front([[x, y]], f, 2.9)[0] for x, y in ((6.4, 80), (6.6, 92), (6.9, 104), (7.4, 114), (8.2, 121))]
    line = cloth.curve(np.array(front + [(8.9, 126.6, 5.0), (8.9, 129.0, .5), (7.6, 130.0, -4.8), (4.4, 129.2, -9.4), (0, 128.4, -11.0)]), 40)
    g = lambda q: np.minimum(f(q), form.capsule(q, (0, 124, -1.6), (0, 134, .1), 6.0))
    p, F = ribbon(line, g, 4.6, 0, .35)
    p = cloth.rest(p, g, room(p) + .45)
    out.append(cloth.both('stole', 'accent', p, F, dict(cloth.body_weights(p, legs=.35))))
    c = HEAD + [0, 1.6, 0]
    a, A = dome(c, 9.3, 8.6, 10.6, rows=8, n=32)
    th = math.radians(45)
    R = np.array([[math.cos(th), 0, math.sin(th)], [0, 1, 0], [-math.sin(th), 0, math.cos(th)]])
    b, B = box((0, 0, 0), (25, .9, 25), .06, 6, 32)
    top = c + [0, 9.0, 0]
    p, F = cloth.merge([(a, A), (b @ R.T + top, B), cloth.button(top + [0, .4, 0], [0, 1, .001], r=.9, thick=.5, seg=12)])
    out.append(rigid('cap', 'gown', tip(p), F))
    line = cloth.curve(np.array([top + [0, .7, 0], top + [6, .65, 5], top + [11.8, .3, 8.2], top + [12.4, -4, 8.7], top + [12.4, -9, 8.7]]), 18)
    side, rim = np.array([[-12.9, 0, 12.5], [12.9, 0, 12.5]]), []           # a light edge keeps the board visible on a dark page
    for _ in range(4):
        rim.append(cloth.tube(side @ R.T + top, .5, 6))
        side = np.c_[side[:, 2], side[:, 1], -side[:, 0]]
    p, F = cloth.merge([cloth.tube(line, .24, 6), cloth.tube(np.array([[12.4, -8.6, 8.7], [12.4, -9.6, 8.7], [12.4, -13.5, 8.7]]) + top, np.array([.35, .75, .95]), 10)] + rim)
    out.append(rigid('tassel', 'accent', tip(p), F))
    return out


def props(J):
    """A standing desk with a laptop, for typing."""
    y = 98.
    out = [rigid('desk', 'wood', *cloth.merge([box((0, y - 1.4, 37), (92, 2.8, 42), .12, 6, 40)]), joint='props')]
    out.append(rigid('frame', 'metal', *cloth.merge([box((0, y / 2 - 1, 42), (7, y - 4, 5), .2, 8, 16), box((0, 1.4, 38), (56, 2.8, 34), .2, 6, 28)]), joint='props'))
    base, F = box((0, y + .85, 33), (33, 1.5, 23), .1, 6, 32)
    a = math.radians(-20)
    s, G = box((0, 11, 0), (33, 22, .9), .1, 8, 32)
    turn = lambda p: np.c_[p[:, 0], y + 1.6 + p[:, 1] * math.cos(a) + p[:, 2] * math.sin(a), 44.6 - p[:, 1] * math.sin(a) + p[:, 2] * math.cos(a)]
    out.append(rigid('laptop', 'alu', *cloth.merge([(base, F), (turn(s), G)]), joint='props'))
    x = np.array([[-15.6, 1.2, -.52], [15.6, 1.2, -.52], [15.6, 21, -.52], [-15.6, 21, -.52]])
    out.append(rigid('screen', 'screen', turn(x), [(0, 3, 2, 1)], joint='props'))
    k = np.array([[-14.2, 1.66, 24.5], [14.2, 1.66, 24.5], [14.2, 1.66, 36], [-14.2, 1.66, 36]]) + [0, y, 0]
    out.append(rigid('keys', 'phones', k, [(0, 3, 2, 1)] if normals(k, [(0, 3, 2, 1)])[0][1] > 0 else [(0, 1, 2, 3)], joint='props'))
    return out


# what is shown together, and new colours for shared pieces
WEAR = dict(
    suit=dict(show=['suit', 'basics', 'legs']),
    lab=dict(show=['lab', 'basics', 'legs']),
    site=dict(show=['site', 'legs'], hat=1, dye=dict(leg='#2b3a55', seat='#2b3a55', shoe='#5a3d22', sole='#1b1613')),
    hoodie=dict(show=['hoodie', 'legs'], dye=dict(leg='#39435a', seat='#39435a', shoe='#d9dce2', sole='#f1f2f4')),
    hike=dict(show=['hike', 'legs'], dye=dict(leg='#6b6350', seat='#6b6350', shoe='#6a4526', sole='#221a14')),
    grad=dict(show=['grad', 'basics', 'legs'], hat=1),
)
