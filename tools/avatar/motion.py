"""Animations. A pose says where wrists and ankles go; the joints in between are solved from that.

Space: cm, feet on y = 0, facing +z, the avatar's left is +x. Wrist targets move along with the chest unless a
clip says otherwise. The right side is solved as a mirrored left side."""
import math
import numpy as np
import form
from meshlib import mix, smooth, unit

FPS = 30
FLIP = np.diag([-1., 1., 1.])
FINGERS = ('index', 'middle', 'ring', 'pinky')
D, N, T = form.arm_axes()
V = lambda *a: np.array(a, float)


# rotations
def about(axis, degrees):
    a, (x, y, z) = math.radians(degrees), unit(np.asarray(axis, float))
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def turn(v):
    """x nods, y turns to the avatar's left, z leans; in degrees."""
    return about((0, 1, 0), v[1]) @ about((1, 0, 0), v[0]) @ about((0, 0, 1), v[2])


def frame(a, b):
    """Axes from a direction and a second one that need not be square to it."""
    a = unit(a)
    b = unit(b - a * (a @ b))
    return np.stack([a, b, np.cross(a, b)], 1)


def quaternion(R):
    k = np.array([[R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0], [R[0, 1] + R[1, 0], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
                  [R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], R[2, 2] - R[0, 0] - R[1, 1], 0], [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], np.trace(R)]]) / 3
    return np.linalg.eigh(k, 'L')[1][:, -1]


def twist(R, axis):
    """How far a rotation turns around an axis, in degrees."""
    q = quaternion(R)
    a = 2 * math.degrees(math.atan2(q[:3] @ axis, q[3]))
    return (a + 180) % 360 - 180


def limb(R, S, target, pole, u0, f0, a, b):
    """Two bones from S to a target, bending towards pole. Returns both world rotations and the middle joint."""
    w = target - S
    far = np.linalg.norm(w)
    d = min(far, a + b - .05)
    w = w / far
    p = unit(pole - w * (w @ pole))
    x = (a * a - b * b + d * d) / (2 * d)
    E = S + w * x + p * math.sqrt(max(a * a - x * x, 0))
    W = S + w * d
    h0, h = np.cross(u0, f0), np.cross(E - S, W - E)
    return frame(E - S, h) @ frame(u0, h0).T, frame(W - E, h) @ frame(f0, h0).T, E, far - d


REST = dict(
    hips=V(0, 0, 0), hipsr=V(0, 0, 0), spine=V(1, 0, 0), chest=V(-1, 0, 0), neck=V(2, 0, 0), head=V(-2, 0, 0),
    clavL=V(0, 0, 0), clavR=V(0, 0, 0),                       # up, forward
    wristL=V(25.0, 75.6, 3.2), wristR=V(25.0, 75.6, 3.2), elbowL=V(.35, -.1, -1), elbowR=V(.35, -.1, -1),
    fingL=V(.02, -1, .16), fingR=V(.02, -1, .16), palmL=V(-1, 0, -.18), palmR=V(-1, 0, -.18),
    curlL=V(14, 22, 26, 30, 34), curlR=V(14, 22, 26, 30, 34), spreadL=V(0), spreadR=V(0),       # thumb, then index to pinky
    ankleL=V(9.8, 8.6, -1.2), ankleR=V(9.8, 8.6, -1.8), footL=V(0, 9, 0), footR=V(0, 9, 0), toeL=V(0), toeR=V(0),
    follow=V(1),
)


class Body:
    def __init__(self, J):
        self.J = {k: (p, V(*at)) for k, (p, at) in J.items()}
        at = lambda k: self.J[k][1]
        self.arm = [at('armL'), at('foreL'), at('handL')]
        self.leg = [at('thighL'), at('shinL'), at('footL')]

    def solve(self, P):
        """A pose to local rotations, and where things ended up."""
        at = lambda k: self.J[k][1]
        G, X, short = {}, {}, 0.

        def put(name, R):
            parent, p = self.J[name]
            G[name] = R
            X[name] = p + P['hips'] if parent is None else X[parent] + G[parent] @ (p - at(parent))
        put('hips', turn(P['hipsr']))
        for k, parent in (('spine', 'hips'), ('chest', 'spine'), ('neck', 'chest'), ('head', 'neck')):
            put(k, G[parent] @ turn(P[k]))
        for e in 'LR':
            put('eye' + e, G['head'])
        f = float(P['follow'][0])
        for s, M in (('L', np.eye(3)), ('R', FLIP)):
            m = lambda R: M @ R @ M
            up, forward, _ = P['clav' + s]
            put('clav' + s, G['chest'] @ m(about((0, 0, 1), up) @ about((0, 1, 0), -forward)))
            put('arm' + s, np.eye(3))
            C = m(G['chest'])
            c, c1 = at('chest'), M @ X['chest']
            place = lambda p: mix(p, C @ (p - c) + c1, f)
            aim = lambda d: unit(mix(d, C @ d, f))
            u0, f0 = self.arm[1] - self.arm[0], self.arm[2] - self.arm[1]
            A, F, _, miss = limb(None, M @ X['arm' + s], place(P['wrist' + s]), aim(P['elbow' + s]), u0, f0, np.linalg.norm(u0), np.linalg.norm(f0))
            short = max(short, miss)
            H = frame(aim(P['fing' + s]), aim(P['palm' + s])) @ frame(D, -N).T
            a0 = unit(f0)
            F = F @ about(a0, .5 * twist(F.T @ H, a0))        # the forearm shares the turn of the hand
            put('arm' + s, m(A)), put('fore' + s, m(F)), put('hand' + s, m(H))
            thumb, *curls = P['curl' + s]
            t0 = unit(self.J['thumb2L'][1] - self.J['thumb1L'][1])
            axis = np.cross(t0, -N * .55 - T * .8)
            R = H
            for i, k in enumerate((.45, .75, .9)):
                R = R @ about(axis, thumb * k)
                put('thumb%d%s' % (i + 1, s), m(R))
            for j, (name, c_) in enumerate(zip(FINGERS, curls)):
                R = H @ about(N, float(P['spread' + s][0]) * (1.5 - j) / 1.5)
                for i, k in enumerate((.8, 1.15, .7)):
                    R = R @ about(np.cross(D, -N), c_ * k)
                    put('%s%d%s' % (name, i + 1, s), m(R))
            put('thigh' + s, np.eye(3))
            u0, f0 = self.leg[1] - self.leg[0], self.leg[2] - self.leg[1]
            foot = turn(P['foot' + s])
            A, F, _, miss = limb(None, M @ X['thigh' + s], P['ankle' + s], foot @ V(.05, .0, 1) + V(0, .15, 0), u0, f0, np.linalg.norm(u0), np.linalg.norm(f0))
            short = max(short, miss)
            put('thigh' + s, m(A)), put('shin' + s, m(F)), put('foot' + s, m(foot))
            put('toe' + s, m(foot @ about((1, 0, 0), float(P['toe' + s][0]))))
        local = {k: R if self.J[k][0] is None else G[self.J[k][0]].T @ R for k, R in G.items()}
        return local, G, X, short


def keyed(keys, span, t):
    """Smooth curve through (time, value) keys that repeats after span."""
    k = [a for a, _ in keys]
    v = np.array([b for _, b in keys], float)
    n = len(k)
    if n == 1:
        return v[0]
    T_ = np.array([k[-1] - span] + k + [k[0] + span])
    Y = np.concatenate([v[-1:], v, v[:1]])
    g = np.zeros_like(Y)
    for i in range(1, n + 1):                                 # slopes that never overshoot a key
        a, b = (Y[i] - Y[i - 1]) / (T_[i] - T_[i - 1]), (Y[i + 1] - Y[i]) / (T_[i + 1] - T_[i])
        with np.errstate(divide='ignore', invalid='ignore'):
            g[i] = np.where(a * b > 0, 2 * a * b / (a + b), 0)
    g[0], g[-1] = g[n], g[1]
    t = (t - k[0]) % span + k[0]
    i = min(max(int(np.searchsorted(T_, t, 'right')) - 1, 0), n)
    h = T_[i + 1] - T_[i]
    x = (t - T_[i]) / h
    return (2 * x**3 - 3 * x**2 + 1) * Y[i] + (x**3 - 2 * x**2 + x) * h * g[i] + (3 * x**2 - 2 * x**3) * Y[i + 1] + (x**3 - x**2) * h * g[i + 1]


def wave_(t, span, n=1, shift=0.):
    return math.sin(math.tau * (n * t / span + shift))


def breathe(P, t, span, n):
    """Breathing and a slow shift of weight, so that nothing ever stands frozen."""
    b, s = wave_(t, span, n), wave_(t, span, 1)
    P['chest'] = P['chest'] + V(-1.1 * b, 0, 0)
    P['spine'] = P['spine'] + V(.5 * b, 0, -.9 * s)
    P['neck'] = P['neck'] + V(.5 * b, 0, .5 * s)
    P['hips'] = P['hips'] + V(.9 * s, -.25 - .12 * b, 0)
    P['hipsr'] = P['hipsr'] + V(0, 0, .7 * s)
    P['clavL'], P['clavR'] = P['clavL'] + V(.8 * b, 0, 0), P['clavR'] + V(.8 * b, 0, 0)


def clip(span, keys, breaths=1, extra=None, still=False):
    def pose(t):
        P = {k: v.copy() for k, v in REST.items()}
        for k, v in keys.items():
            P[k] = keyed(v, span, t) if isinstance(v, list) else V(*np.atleast_1d(v))
        if not still:
            breathe(P, t, span, breaths)
        if extra:
            extra(P, t)
        return P
    return span, pose


def mirror(c):
    span, pose = c

    def other(t):
        P = pose(t)
        Q = {k: (P[k[:-1] + 'LR'[k[-1] == 'L']] if k[-1] in 'LR' else P[k]) for k in P}
        for k in ('hips',):
            Q[k] = P[k] * [-1, 1, 1]
        for k in ('hipsr', 'spine', 'chest', 'neck', 'head'):
            Q[k] = P[k] * [1, -1, -1]
        return Q
    return span, other


def idle():
    def extra(P, t):
        P['head'] = P['head'] + V(1.2 * wave_(t, 6, 1, .2), 3.0 * wave_(t, 6, 1, .05), 1.0 * wave_(t, 6, 2))
        for s, k in (('L', 0), ('R', .3)):
            P['wrist' + s] = P['wrist' + s] + V(.4 * wave_(t, 6, 1, k), 0, .8 * wave_(t, 6, 1, k + .2))
            P['curl' + s] = P['curl' + s] + 3 * wave_(t, 6, 1, k)
    return clip(6, {}, 2, extra)


def wave():
    span = 2.4

    def extra(P, t):
        a = wave_(t, span, 3)                                 # side to side from the elbow, the hand a little late
        late = wave_(t, span, 3, -.09)
        P['wristR'] = V(31.5 + 4.6 * a, 143.5 - .8 * abs(a), 13.5)
        P['fingR'] = V(.10 + .36 * late, 1, .06)
        P['palmR'] = V(-.12, -.05, 1)
        P['curlR'] = V(4, 5, 6, 8, 10) + 2 * late
        P['head'] = P['head'] + V(0, -3, -3.5 + .8 * a)
        P['chest'] = P['chest'] + V(0, -2, 1.0)
    return clip(span, dict(elbowR=[(0, V(.55, -.8, -.35))], clavR=[(0, V(7, 2, 0))], spreadR=[(0, V(9))]), 1, extra)


def talk():
    """Three beats: open both hands, stress a point with the right, then with the left."""
    lowL, lowR = V(15.5, 97, 19), V(15, 97.5, 19.5)
    k = dict(
        wristL=[(0, lowL), (.9, V(24, 103, 23)), (1.9, V(23, 101, 23)), (2.8, lowL), (5.0, V(15.5, 98, 19.5)), (5.8, V(20, 108, 25)), (6.3, V(20.5, 103, 26.5)), (7.0, V(20, 105, 25))],
        wristR=[(0, lowR), (.95, V(24.5, 103, 23)), (1.9, V(23, 101, 23)), (2.7, V(19, 107, 24)), (3.2, V(20, 102.5, 27)), (3.8, V(20, 107, 25)), (4.3, V(21, 102.5, 27)), (5.2, lowR), (7.0, V(15, 98, 20))],
        fingL=[(0, V(-.55, .12, .85)), (.95, V(.30, .28, 1)), (1.9, V(.25, .22, 1)), (2.9, V(-.5, .12, .9)), (5.0, V(-.5, .12, .9)), (5.9, V(-.05, .55, .85)), (6.4, V(0, .30, 1)), (7.1, V(-.05, .42, .9))],
        fingR=[(0, V(-.55, .12, .85)), (.95, V(.30, .28, 1)), (1.9, V(.25, .22, 1)), (2.7, V(-.05, .55, .85)), (3.25, V(0, .28, 1)), (3.8, V(0, .5, .9)), (4.35, V(.05, .25, 1)), (5.3, V(-.5, .12, .9)), (7.0, V(-.55, .12, .85))],
        palmL=[(0, V(-.75, .45, -.35)), (.95, V(-.45, 1, -.2)), (1.9, V(-.5, 1, -.2)), (2.9, V(-.8, .4, -.3)), (5.0, V(-.8, .4, -.3)), (5.9, V(-1, .15, 0)), (7.1, V(-1, .25, 0))],
        palmR=[(0, V(-.75, .45, -.35)), (.95, V(-.45, 1, -.2)), (1.9, V(-.5, 1, -.2)), (2.7, V(-1, .15, 0)), (4.35, V(-1, .2, 0)), (5.3, V(-.8, .4, -.3)), (7.0, V(-.75, .45, -.35))],
        curlL=[(0, V(14, 22, 26, 30, 32)), (.95, V(4, 8, 11, 14, 16)), (1.9, V(6, 10, 13, 16, 18)), (2.9, V(14, 22, 26, 30, 32)), (5.0, V(14, 22, 26, 30, 32)), (5.9, V(10, 12, 18, 24, 28)), (7.1, V(10, 14, 20, 25, 28))],
        curlR=[(0, V(14, 22, 26, 30, 32)), (.95, V(4, 8, 11, 14, 16)), (1.9, V(6, 10, 13, 16, 18)), (2.8, V(10, 12, 18, 24, 28)), (4.3, V(10, 12, 18, 24, 28)), (5.3, V(14, 22, 26, 30, 32))],
        elbowL=[(0, V(.55, -.75, -.5))], elbowR=[(0, V(.55, -.75, -.5))],
        head=[(0, V(-1, 0, 0)), (.9, V(-3, 0, 2)), (1.9, V(2, 3, 0)), (3.2, V(3, -6, -2)), (4.3, V(1, -5, -2)), (5.3, V(-1, 0, 0)), (6.3, V(3, 6, 2)), (7.1, V(1, 5, 2))],
        chest=[(0, V(-1, 0, 0)), (.9, V(-2, 0, 0)), (3.2, V(1, 4, 0)), (5.2, V(-1, 0, 0)), (6.3, V(1, -4, 0))],
        clavL=[(0, V(1, 0, 0)), (.9, V(4, 1, 0)), (1.9, V(2, 1, 0)), (5.0, V(1, 0, 0)), (5.9, V(3, 2, 0))],
        clavR=[(0, V(1, 0, 0)), (.9, V(4, 1, 0)), (1.9, V(2, 1, 0)), (2.7, V(3, 2, 0)), (5.2, V(1, 0, 0))],
    )
    return clip(8, k, 2)


def point():
    """The left arm points to the avatar's left, the head goes there and back."""
    k = dict(
        wristL=[(0, V(55.0, 122, 17)), (1.0, V(56.5, 123.5, 17)), (2.0, V(55.0, 122, 17)), (3.0, V(56.5, 123.5, 17))],
        fingL=[(0, V(1, .10, .22))], palmL=[(0, V(.10, -.75, .6))], curlL=[(0, V(34, 3, 62, 66, 68))],
        elbowL=[(0, V(.1, -1, -.35))], clavL=[(0, V(5, 1, 0))],
        wristR=[(0, V(20, 93, 17))], fingR=[(0, V(-.75, .10, .75))], palmR=[(0, V(-.55, .3, -.75))], elbowR=[(0, V(.7, -.5, -.6))],
        head=[(0, V(-1, 22, 0)), (1.3, V(-1, 24, 0)), (1.9, V(0, -2, 2)), (3.3, V(0, -3, 2)), (3.9, V(-1, 21, 0))],
        neck=[(0, V(2, 8, 0)), (1.3, V(2, 8, 0)), (1.9, V(2, 0, 0)), (3.3, V(2, 0, 0)), (3.9, V(2, 8, 0))],
        chest=[(0, V(-1, 9, 0))], spine=[(0, V(1, 3, 0))],
    )
    return clip(4, k, 1)


STEP, CYCLE, STANCE = 22., 1.08, .60                          # half a stride in cm, seconds for two steps, part on the ground


def foot_at(x):
    """One foot during a cycle: ankle height and place, pitch of foot and toes. The sole rolls over heel and ball."""
    ref = STEP - 2 * STEP * x / STANCE if x < STANCE else None
    if ref is None:
        q = (x - STANCE) / (1 - STANCE)
        # keeps its speed when it leaves and meets the ground
        v = -2 * STEP * (1 - STANCE) / STANCE
        ref = float((2 * q**3 - 3 * q**2 + 1) * -STEP + (q**3 - 2 * q**2 + q) * v + (3 * q**2 - 2 * q**3) * STEP + (q**3 - q**2) * v)
        up = 5.0 * math.sin(math.pi * q) ** 2
    else:
        up = 0.
    pitch = float(keyed([(0, [-17.]), (.09, [0.]), (.36, [0.]), (STANCE, [34.]), (.74, [24.]), (.90, [-14.])], 1., x)[0])
    a = math.radians(pitch)
    pivot = V(-8.6, 10.6) if pitch > 0 else V(-8.6, -4.6)      # ball and heel as seen from the ankle: y, z
    y0, z0 = pivot
    y, z = y0 * math.cos(a) - z0 * math.sin(a), y0 * math.sin(a) + z0 * math.cos(a)
    return V(8.6 + y0 - y + up, ref + z0 - z), pitch, (-pitch if pitch > 0 and x < STANCE else -pitch * smooth(.78, STANCE, x) if pitch > 0 else 0.)


def walk():
    def extra(P, t):
        x = t / CYCLE % 1
        for s, shift in (('L', 0.), ('R', .5)):
            (y, z), pitch, toe = foot_at((x + shift) % 1)
            P['ankle' + s], P['foot' + s], P['toe' + s] = V(7.6, y, z - 1.5), V(pitch, 5, 0), V(toe)
            c = math.cos(math.tau * (x + shift + .02))         # the arm goes against the leg of the same side
            P['wrist' + s] = V(25.5 - 1.2 * max(-c, 0), 78.5 + 5.0 * max(-c, 0) + 1.2 * max(c, 0), 5.5 - 15 * c)
            P['fing' + s] = V(-.05, -1, .28 - .42 * c)
            P['palm' + s] = V(-1, 0, -.25)
            P['curl' + s] = V(20, 34, 38, 42, 44)
        c, d = math.cos(math.tau * x), math.cos(2 * math.tau * (x - .06))
        P['hips'] = V(1.5 * math.sin(math.tau * (x + .0)), -1.5 - 1.15 * d, 0)
        P['hipsr'] = V(2, -5 * c, -1.8 * math.sin(math.tau * x))
        P['spine'], P['chest'] = V(3.5, 4 * c, 1.4 * math.sin(math.tau * x)), V(0, 6 * c, .6 * math.sin(math.tau * x))
        P['neck'], P['head'] = V(0, -2.5 * c, 0), V(-3 + .6 * d, -2.5 * c, 0)
    return clip(CYCLE, {}, 1, extra, still=True)


def type_():
    """Hands on the laptop of outfits.props."""
    span = 4.

    def extra(P, t):
        for s, seed in (('L', 1), ('R', 2)):
            r = np.random.default_rng(seed)
            P['wrist' + s] = V(9.5 + 1.0 * wave_(t, span, 1, .3 * seed), 104.4 + .25 * wave_(t, span, 7, .4 * seed), 19.6 + .6 * wave_(t, span, 2, .2 * seed))
            taps = [22, 0, 0, 0, 0]
            for i in range(4):
                n, shift = int(r.integers(5, 9)), r.random()
                hit = max(wave_(t, span, n, shift), 0) ** 3 * (.45 + .55 * max(wave_(t, span, 1, r.random()), 0))
                taps[i + 1] = (28, 32, 32, 28)[i] - 8 + 15 * hit
            P['curl' + s] = V(*taps)
        P['head'] = V(12 + 1.0 * wave_(t, span, 1), 1.6 * wave_(t, span, 1, .2), 0)
    return clip(span, dict(follow=0, fingL=[(0, V(-.20, -.06, 1))], fingR=[(0, V(-.20, -.06, 1))], palmL=[(0, V(-.12, -1, -.06))], palmR=[(0, V(-.12, -1, -.06))],
                           elbowL=[(0, V(.75, -.7, -.35))], elbowR=[(0, V(.75, -.7, -.35))], neck=[(0, V(9, 0, 0))], chest=[(0, V(3, 0, 0))], spine=[(0, V(2, 0, 0))], spreadL=4, spreadR=4), 1, extra)


def celebrate():
    """Bend, jump with both arms up, land softly, and cheer."""
    up, top = V(33, 160, 9), V(30, 166, 8)
    k = dict(
        hips=[(0, V(0, -1, 0)), (.35, V(0, -9, -2)), (.62, V(0, 6, 0)), (.76, V(0, 9.5, 0)), (.92, V(0, 4, 0)), (1.12, V(0, -7, -1.5)), (1.5, V(0, -1, 0)), (2.0, V(0, -2.4, 0)), (2.4, V(0, -.8, 0)), (2.8, V(0, -2.4, 0))],
        spine=[(0, V(1, 0, 0)), (.35, V(9, 0, 0)), (.7, V(-4, 0, 0)), (1.12, V(6, 0, 0)), (1.6, V(-2, 0, 0))],
        head=[(0, V(-3, 0, 0)), (.35, V(-4, 0, 0)), (.75, V(-9, 0, 0)), (1.12, V(-2, 0, 0)), (1.6, V(-6, 0, 3)), (2.2, V(-6, 0, -3)), (2.8, V(-5, 0, 2))],
        footL=[(0, V(0, 9, 0)), (.46, V(0, 9, 0)), (.60, V(30, 9, 0)), (.8, V(24, 9, 0)), (.95, V(8, 9, 0)), (1.05, V(0, 9, 0))],
        clavL=[(0, V(8, 0, 0)), (.35, V(0, 0, 0)), (.7, V(16, 0, 0)), (1.15, V(9, 0, 0)), (1.6, V(13, 0, 0))],
        wristL=[(0, V(33, 146, 13)), (.18, V(35, 116, 16)), (.35, V(29, 92, 8)), (.52, V(36, 128, 18)), (.70, top), (1.12, V(33, 150, 12)), (1.5, up), (1.9, V(34, 151, 11)), (2.3, up), (2.7, V(34, 151, 11))],
        fingL=[(0, V(.12, 1, .05)), (.2, V(.2, .3, 1)), (.35, V(.15, -.6, 1)), (.52, V(.2, .6, .8)), (.70, V(.16, 1, 0)), (1.5, V(.14, 1, 0))],
        palmL=[(0, V(-.5, 0, 1)), (.2, V(-1, .1, .2)), (.35, V(-1, 0, 0)), (.52, V(-1, 0, .4)), (.70, V(-.5, 0, 1))],
        curlL=[(0, V(42, 66, 68, 70, 72))], elbowL=[(0, V(.9, -.5, .1)), (.35, V(.7, -.3, -.8)), (.6, V(.9, -.4, .1))],
    )
    for n in ('foot', 'clav', 'wrist', 'fing', 'palm', 'curl', 'elbow'):
        k[n + 'R'] = k[n + 'L']

    def extra(P, t):
        for s in 'LR':
            p = float(P['foot' + s][0])                        # on the ball of the foot, then off the ground
            a = math.radians(p)
            y = -8.6 * math.cos(a) - 10.6 * math.sin(a)
            air = float(keyed([(0, [0.]), (.58, [0.]), (.76, [6.5]), (.95, [0.])], 3.2, t)[0])
            P['ankle' + s] = P['ankle' + s] + V(0, -8.6 - y + air, 10.6 - (-8.6 * math.sin(a) + 10.6 * math.cos(a)))
    return clip(3.2, k, 1, extra, still=True)


def invite():
    """Both hands open towards the visitor, the right one asks to come closer."""
    k = dict(
        wristL=[(0, V(26, 99, 22)), (1.6, V(27.5, 101, 23)), (3.0, V(26, 99, 22))],
        wristR=[(0, V(23, 104, 31)), (.8, V(23, 106, 31)), (1.3, V(20.5, 107.5, 26)), (1.8, V(23, 105, 31)), (2.3, V(20.5, 107.5, 26)), (2.9, V(23, 104.5, 31))],
        fingL=[(0, V(.35, .12, 1))], palmL=[(0, V(-.30, 1, -.1))], curlL=[(0, V(4, 9, 12, 15, 18))],
        fingR=[(0, V(.12, .12, 1)), (.8, V(.12, .18, 1)), (1.3, V(-.05, .62, .9)), (1.8, V(.12, .18, 1)), (2.3, V(-.05, .62, .9)), (2.9, V(.12, .14, 1))],
        palmR=[(0, V(-.25, 1, -.1)), (.8, V(-.25, 1, -.15)), (1.3, V(-.25, .85, -.6)), (1.8, V(-.25, 1, -.15)), (2.3, V(-.25, .85, -.6)), (2.9, V(-.25, 1, -.1))],
        curlR=[(0, V(4, 7, 9, 12, 14)), (.8, V(4, 7, 9, 12, 14)), (1.35, V(10, 34, 38, 42, 44)), (1.8, V(4, 9, 11, 13, 15)), (2.35, V(10, 34, 38, 42, 44)), (2.9, V(4, 7, 9, 12, 14))],
        elbowL=[(0, V(.5, -.8, -.5))], elbowR=[(0, V(.5, -.8, -.5))],
        spine=[(0, V(4, 0, 0))], head=[(0, V(-3, 0, 3)), (1.3, V(1, 0, 4)), (1.8, V(-2, 0, 3)), (2.4, V(1, 0, 4)), (3.2, V(-3, 0, 2))],
    )
    return clip(4, k, 1)


def clips():
    p = point()
    return dict(idle=idle(), wave=wave(), talk=talk(), pointL=p, pointR=mirror(p), walk=walk(), type=type_(), celebrate=celebrate(), invite=invite())


def add(M, J):
    """Put every clip into the model."""
    body = Body(J)
    for name, (span, pose) in clips().items():
        n = round(span * FPS)
        times = np.linspace(0, span, n + 1)
        frames = [body.solve(pose(t if i < n else 0.))[0] for i, t in enumerate(times)]
        turns = {}
        for k in frames[0]:
            q = np.array([quaternion(f[k]) for f in frames])
            for i in range(1, len(q)):
                if q[i] @ q[i - 1] < 0:
                    q[i] = -q[i]
            turns[k] = q
        M.clip(name, times, turns, dict(hips=np.array([pose(t if i < n else 0.)['hips'] for i, t in enumerate(times)])))
    M.blink([0, .07, .11, .24], [0, 1, 1, 0])
    M.j['scenes'][0]['extras']['walk'] = round(2 * STEP / (STANCE * CYCLE) / 100, 4)      # metres per second that keeps the feet still


def check(J, room=2.2):
    """Numbers that show a broken pose: out of reach, hands in the body, jumps, sliding feet."""
    body, trunk = Body(J), form.torso
    for name, (span, pose) in clips().items():
        n = round(span * FPS)
        S = [body.solve(pose(i * span / n)) for i in range(n)]
        reach = max(s[3] for s in S)
        tips = [k for k in S[0][2] if k.startswith(('hand', 'index3', 'middle3', 'pinky3', 'thumb3', 'fore'))]
        near = min((float(trunk((s[1]['chest'].T @ (s[2][k] - s[2]['chest']) + body.J['chest'][1])[None])[0]) - room, k, round(i * span / n, 2)) for i, s in enumerate(S) for k in tips)
        speed = max((np.degrees(np.arccos(np.clip((np.trace(S[i][0][k].T @ S[(i + 1) % n][0][k]) - 1) / 2, -1, 1))) * FPS, k, round(i * span / n, 2)) for i in range(n) for k in S[0][0])
        low = min(min(s[2]['foot' + e][1] + (s[1]['foot' + e] @ v)[1] for v in (V(0, -8.6, 10.6), V(0, -8.6, -4.6))) for s in S for e in 'LR')
        bend = max((np.degrees(np.arccos(np.clip(np.trace(s[0]['hand' + e]) / 2 - .5, -1, 1))), e, round(i * span / n, 2)) for i, s in enumerate(S) for e in 'LR')
        gap = min(float(np.linalg.norm(s[2]['handL'] - s[2]['handR'])) for s in S)
        print('%-10s reach short %.2f | hand to body %5.1f %s %.2f | fastest %4.0f deg/s %s %.2f | sole %.2f | wrist %3.0f deg %s %.2f | hands apart %.0f' % ((name, reach) + near + speed + (low,) + bend + (gap,)))
        if name == 'walk':
            slip = []
            for e in 'LR':
                for i in range(n):
                    a, b = S[i], S[(i + 1) % n]
                    for v in (V(0, -8.6, 10.6), V(0, -8.6, -4.6)):
                        p, q = [s[2]['foot' + e] + s[1]['foot' + e] @ v for s in (a, b)]
                        if p[1] < .15 and q[1] < .15:
                            slip.append((q[2] - p[2]) * n / span + 2 * STEP / (STANCE * CYCLE))
            print('           slide on the ground: at most %.1f cm/s' % max(map(abs, slip)))
