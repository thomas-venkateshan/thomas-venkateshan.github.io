"""The head: the measured face, extended with eyelids, lips, mouth, skull and neck into one smooth surface.
Units are centimetres, the origin sits between the eyes, y is up and the avatar looks along +z."""
import math
import numpy as np
import face
import form
from meshlib import Refine, boundary_loops, mix, normals, smooth, unit

UPPER = [191, 80, 81, 82, 13, 312, 311, 310, 415]
LOWER = [95, 88, 178, 87, 14, 317, 402, 318, 324]
CORNERS = [78, 308]
EYE = 1.60      # eyeball radius, larger than life so it fills the measured opening
LID = 1.665     # radius the lid edges rest on
CENTRE = np.array([0, -.5, -7.6])   # middle of the skull, used to shape everything behind the face
SINK = unit(np.array([0, -1., -.16]))
NECK_END, CHEST_END = -19.5, -36.       # the skin stops under the collar, but runs down the chest in front


def smin(a, b, k):
    h = np.clip(.5 + .5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def ellipsoid(p, c, r):
    q = (p - c) / r
    k0, k1 = np.linalg.norm(q, axis=-1), np.linalg.norm(q / r, axis=-1)
    return k0 * (k0 - 1) / np.maximum(k1, 1e-9)


def neck_axis(y):
    return -8.1 + (y + 12) * .16


def skull(p):
    """Distance to a skull, jaw and neck joined softly together."""
    d = ellipsoid(p, np.array([0, 3.4, -7.9]), np.array([7.7, 8.7, 9.6]))
    d = smin(d, ellipsoid(p, np.array([0, -4.2, -6.0]), np.array([7.15, 7.6, 6.9])), 2.0)
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    top = -8.5                                   # the neck ends inside the skull
    n = np.sqrt((x / 1.03) ** 2 + (z - neck_axis(np.minimum(y, top))) ** 2 + np.maximum(y - top, 0) ** 2) - 5.25
    d = smin(d, n, 2.2)
    w = smooth(-9, -14, y)                       # the shoulders join in gradually, so the neck has no step
    return mix(d, smin(d, form.torso(p + form.EYES), 2.6), w) if np.any(w > 0) else d


def cast(d, far=40.):
    """Where rays from the middle of the skull leave the surface."""
    t = np.zeros(len(d))
    for _ in range(90):
        s = skull(CENTRE + d * t[:, None])
        t = np.minimum(t - s * .9, far)
    return CENTRE + d * t[:, None]


def frame():
    return np.array([[1., 0, 0], unit(np.cross(SINK, [1., 0, 0])), -SINK])


def to_plane(d):
    """Flatten the sphere of directions so that the neck is far away and the face surrounds the origin."""
    F = frame()
    q = d @ F.T
    w = (q[:, 0] + 1j * q[:, 1]) / np.maximum(1 + q[:, 2], 1e-6)
    return w


def from_plane(w):
    F = frame()
    r2 = np.abs(w) ** 2
    q = np.c_[2 * w.real, 2 * w.imag, 1 - r2] / (1 + r2)[:, None]
    return q @ F


CHILD = {}


def ring(p, faces, loop, new):
    """Join a boundary loop to a new ring of the same length, remembering which point grew from which."""
    n = len(loop)
    base = len(p)
    CHILD.update({loop[i]: base + i for i in range(n)})
    p = np.concatenate([p, new])
    faces += [(loop[(i + 1) % n], loop[i], base + i, base + (i + 1) % n) for i in range(n)]
    return p, faces, [base + i for i in range(n)]


def spread(h, values, rounds=5):
    """Carry values known at the 468 measured points over the whole dense head. New points copy the one they grew from."""
    v = np.asarray(values, float)
    full = np.zeros((len(h['cage']),) + v.shape[1:])
    full[:468] = v
    for a in sorted(h['child']):
        full[h['child'][a]] = full[a]
    pin = np.zeros(len(full))
    pin[:468] = 1
    return h['ref'].apply(h['ref'].fit(full, rounds, pin)) if rounds else h['ref'].apply(full)


def eye_centre(p, loop, iris):
    e = p[loop]
    c = np.array([iris[0], iris[1], e[:, 2].mean() - 1.])
    for _ in range(60):                          # best sphere through the lid edges, with the height fixed by the iris
        d = e - c
        l = np.linalg.norm(d, axis=1)
        r = l - LID
        c[[0, 2]] += (d / l[:, None] * r[:, None]).mean(0)[[0, 2]] * .9
    return c


def build(path, levels=2):
    CHILD.clear()
    f = face.load(path)
    p, mirror = f['p'].copy(), f['mirror']
    faces = face.cage(f['tris'], mirror, p)
    tag = {}
    # neutral face: lips resting together
    for a, b in zip(UPPER, LOWER):
        m = (p[a] + p[b]) / 2
        m[1] = p[a][1] * .55 + p[b][1] * .45
        p[a], p[b] = m + [0, .012, 0], m - [0, .012, 0]
    loops = boundary_loops(faces)
    eyes = {}
    iris = f['iris']
    ir = (iris[[0]] * [-1, 1, 1] + iris[[5]])[0] / 2                # the left iris, averaged with the mirrored right
    radius = np.mean([np.linalg.norm(iris[k + 1:k + 5, :2] - iris[k, :2], axis=1).mean() for k in (0, 5)])
    for loop in [l for l in loops if len(l) == 16]:
        s = 1 if p[loop][:, 0].mean() > 0 else -1
        c = eye_centre(p * [s, 1, 1], loop, ir) * [s, 1, 1]
        eyes[s] = dict(c=c, loop=loop)
    c = (eyes[1]['c'] + eyes[-1]['c'] * [-1, 1, 1]) / 2
    # rest the lid edges on the eyeball and carry the skin around them along
    move = np.zeros_like(p)
    for s, e in eyes.items():
        e['c'] = c * [s, 1, 1]
        d = p[e['loop']] - e['c']
        z = np.sqrt(np.maximum(LID ** 2 - d[:, 0] ** 2 - d[:, 1] ** 2, .15)) - d[:, 2]
        for v in range(468):
            q = np.linalg.norm(p[e['loop']] - p[v], axis=1)
            w = np.exp(-(q / .55) ** 2)
            if q.min() < 1.6:
                move[v, 2] += (w @ z) / max(w.sum(), 1e-6) * math.exp(-(q.min() / .75) ** 2)
    p = p + move
    base = len(p)
    # eyelids: a thin edge resting on the eyeball, then a lining tucked behind the lid
    for s, e in eyes.items():
        L, o = e['loop'], p[e['loop']]
        mid = o.mean(0)
        def on_ball(q, r):
            return e['c'] + unit(q - e['c']) * r
        inward = unit((mid - o) * [1, 1, 0])
        a = on_ball(o + inward * .045, LID - .015)
        b = on_ball(o + inward * .075, EYE + .012)
        t = on_ball(o - inward * .20 + [0, 0, -.2], EYE + .035)
        p, faces, r1 = ring(p, faces, L, a)
        p, faces, r2 = ring(p, faces, r1, b)
        p, faces, r3 = ring(p, faces, r2, t)
        e['rings'] = [L, r1, r2, r3]
    # mouth: lips roll in, then a dark cavity
    lip = next(l for l in loops if len(l) == 20)
    o = p[lip]
    up = np.array([1. if v in UPPER else -1. if v in LOWER else 0. for v in lip])[:, None]
    cx = np.array([0, o[:, 1].mean(), 0])
    r1 = o * [.985, 1, 1] + np.c_[up * 0 * .03, up * .03, np.full((20, 1), -.28)]
    r2 = o * [.95, 1, 1] + np.c_[up * 0, up * .42, np.full((20, 1), -.75)]
    r3 = o * [.92, 1, 1] + np.c_[up * 0, up * 1.25, np.full((20, 1), -1.9)]
    r4 = o * [.62, 1, 1] + np.c_[up * 0, up * 1.0, np.full((20, 1), -4.4)]
    r5 = o * [.2, 1, 1] + np.c_[up * 0, up * .3, np.full((20, 1), -5.6)]
    inside, last = [lip], lip
    for r in (r1, r2, r3, r4, r5):
        p, faces, last = ring(p, faces, last, r)
        inside.append(last)
    p = np.concatenate([p, p[last].mean(0)[None]])
    faces += [(last[(i + 1) % 20], last[i], len(p) - 1) for i in range(20)]
    # skull and neck
    outer = next(l for l in loops if len(l) == 36)
    d0 = unit(p[outer] - CENTRE)
    w = to_plane(d0)
    origin = to_plane(unit(np.array([[0, -4., 4.]]) - CENTRE))[0]
    # the neck pole goes to infinity, the middle of the face to zero
    w0 = w - origin
    rho0, psi = np.log(np.abs(w0)), np.unwrap(np.angle(w0))
    lo, hi = rho0.copy(), np.full(36, 9.)
    ahead = smooth(-3.2, -.4, p[outer][:, 2]) * smooth(-7, -11, p[outer][:, 1])          # lines that start under the chin
    stop = mix(NECK_END, CHEST_END, ahead)
    for _ in range(34):                          # follow each line down to the same height on the neck
        m = (lo + hi) / 2
        d = from_plane(np.exp(m + 1j * psi) + origin)
        low = (cast(d)[:, 1] < stop) & (d @ SINK > .5)
        hi, lo = np.where(low, m, hi), np.where(low, lo, m)
    end = hi
    # rings of skin from the edge of the face, over the skull or under the jaw, down to the neck
    RINGS, FINE = 14, 90
    off = p[outer] - cast(d0)
    lines = np.empty((FINE + 1, 36, 3))
    for k, t in enumerate(np.linspace(0, 1, FINE + 1)):
        lines[k] = cast(from_plane(np.exp(mix(rho0, end, t) + 1j * psi) + origin))
    R = np.empty((RINGS, 36, 3))
    for i in range(36):
        l = lines[:, i]
        s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(l, axis=0), axis=1))]
        first = min(1.05, s_[-1] / RINGS)        # start with the same spacing as the face, then widen evenly
        u = np.linspace(0, 1, RINGS + 1)[1:]
        want = s_[-1] * u * (first * RINGS / s_[-1] + (1 - first * RINGS / s_[-1]) * u)
        for axis in range(3):
            R[:, i, axis] = np.interp(want, s_, l[:, axis])
        chin = float(smooth(-7, -12.5, p[outer[i]][1]))
        R[:, i] += off[i] * (1 - smooth(0, mix(6.5, 3.0, chin), want))[:, None]
    back, last = [], outer
    for r in R:
        p, faces, last = ring(p, faces, last, r)
        back.append(last)
    # mirror map for the whole cage
    M = np.arange(len(p))
    M[:468] = mirror
    for a in sorted(CHILD):                      # children are always created after their parents
        M[CHILD[a]] = CHILD[int(M[a])]
    assert np.all(M[M] == np.arange(len(p)))
    p = (p + p[M] * [-1, 1, 1]) / 2
    crease = []
    ref = Refine(faces, len(p), levels, crease)
    pin = np.ones(len(p))
    pin[468:min(back[0])] = 0
    cage = ref.fit(p, 5, pin)
    return dict(cage=cage, points=p, child=dict(CHILD), faces=faces, ref=ref, eyes=eyes, eye=c, iris=ir, iris_r=radius, lip=lip, inside=inside, outer=outer, back=back, mirror=M, src=f)


if __name__ == '__main__':
    import sys
    h = build(sys.argv[1])
    print('coarse', len(h['cage']), 'dense', h['ref'].count, 'openings', [len(l) for l in boundary_loops(h['faces'])])
    print('eye centre', h['eye'].round(2), 'iris', h['iris'].round(2), 'iris radius %.2f' % h['iris_r'])
