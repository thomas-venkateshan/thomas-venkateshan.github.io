"""The face: 468 points measured from the photo, straightened, evened out left to right and scaled to centimetres."""
import json
import math
import numpy as np
from meshlib import boundary_loops, quads_from_triangles, smooth, unit

OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
MIDLINE = [10, 151, 9, 8, 168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 164, 0, 11, 12, 13, 14, 15, 16, 17, 18, 200, 199, 175, 152]
FACE_WIDTH = 14.2  # cm, ear to ear across the face
MOUTH = .075        # the photo shows a slight smile; at rest the mouth is this much narrower
NOSE = .74         # a single photo makes the tip of the nose come out too long
CHIN = .3          # the detector measures to the end of the beard; the skin ends this much higher


def load(path, even=1.0):
    d = json.load(open(path))
    L = np.array(d['lm'])[:478]
    px = L[:, :2] * [d['w'], d['h']]
    p = np.c_[px[:, 0], -px[:, 1], -L[:, 2] * d['w']]
    M = np.array([d['matrix'][k] for k in sorted(d['matrix'], key=int)] if isinstance(d['matrix'], dict) else d['matrix'], float).reshape(4, 4).T
    p = (p - p.mean(0)) @ M[:3, :3]                       # undo the tilt of the head
    # finish the job with the midline: chin under forehead, nose straight ahead
    mid = p[MIDLINE]
    side = unit(np.array([p[454] - p[234], p[263] - p[33], p[291] - p[61], p[389] - p[162]])).mean(0)
    x = unit(side)
    up = p[10] - p[152]
    y = unit(up - x * np.dot(up, x))
    z = np.cross(x, y)
    p = p @ np.array([x, y, z]).T
    p -= [np.mean(p[MIDLINE][:, 0]), 0, 0]
    p *= FACE_WIDTH / np.linalg.norm(p[234] - p[454])
    p -= [0, p[168][1], p[[33, 263, 133, 362]].mean(0)[2]]  # origin: between the eyes, at eye depth
    tris = []
    e = d['tess']
    for i in range(0, len(e), 3):
        t = [e[i][0], e[i][1], e[i + 1][1]]
        tris.append(t)
    tris = np.array(tris, int)
    c = np.cross(p[tris[:, 1]] - p[tris[:, 0]], p[tris[:, 2]] - p[tris[:, 0]])
    if np.sum(c[:, 2]) < 0:
        tris = tris[:, ::-1]
    mirror = pairs(p[:468], tris)
    sym = p.copy()
    q = p[:468][mirror] * [-1, 1, 1]
    sym[:468] = p[:468] + (q - p[:468]) * .5 * even
    z = sym[:468, 2]
    sym[:468, 2] = np.where(z > 3, 3 + (z - 3) * NOSE, z)
    m = np.exp(-((np.abs(sym[:468, 0]) - 2.4) / 1.5) ** 2 - ((sym[:468, 1] + 8.1) / 1.6) ** 2)
    sym[:468, 0] *= 1 - MOUTH * m
    sym[:468, 1] += CHIN * smooth(-9.4, -13.0, sym[:468, 1])
    return dict(p=sym[:468], raw=p, px=px, tris=tris, mirror=mirror, size=(d['w'], d['h']), iris=p[468:478])


def pairs(p, tris):
    """Which point mirrors which: walk the triangles outward from known left/right pairs."""
    n = len(p)
    adj = {}
    for a, b, c in tris:
        for i, j, k in ((a, b, c), (b, c, a), (c, a, b)):
            adj[(int(i), int(j))] = int(k)
    m = np.full(n, -1)
    todo = []

    def put(a, b):
        if m[a] < 0:
            m[a] = b

    # the mirrored copy of edge i->j is edge m(j)->m(i)
    put(10, 10); put(151, 151)
    seen = set()
    e0 = (10, 151) if (10, 151) in adj else (151, 10)
    todo.append(e0)
    while todo:
        i, j = todo.pop()
        if (i, j) in seen or (i, j) not in adj:
            continue
        seen.add((i, j))
        a, b = m[j], m[i]
        if (a, b) not in adj:
            continue
        k, l = adj[(i, j)], adj[(a, b)]
        put(k, l); put(l, k)
        for e in ((j, i), (j, k), (k, j), (k, i), (i, k)):
            todo.append(e)
    # three patches are divided differently on each side of the detector's mesh
    for a, b in ((60, 290), (166, 392), (237, 457), (238, 458), (239, 459), (246, 466), (247, 467)):
        m[a], m[b] = b, a
    assert np.all(m[m] == np.arange(n)), 'left and right points must pair up'
    return m


def cage(tris, mirror, p):
    """Quads for the left half, copied across, so both sides are built identically."""
    half = [t for t in tris if p[t][:, 0].mean() > 0]
    mid = [(a, b) for a, b in zip(MIDLINE, MIDLINE[1:])]
    q = quads_from_triangles(half, p, mid)
    return q + [tuple(int(mirror[v]) for v in reversed(f)) for f in q]


if __name__ == '__main__':
    import sys
    f = load(sys.argv[1])
    p, r, m = f['p'], f['raw'][:468], f['mirror']
    print('triangles', len(f['tris']), 'mirror is its own inverse:', bool(np.all(m[m] == np.arange(468))), 'pairs 33/263', m[33], '61/291', m[61], '234/454', m[234])
    print('largest left/right difference %.2f cm, average %.2f cm' % tuple(g(np.linalg.norm(r - r[m] * [-1, 1, 1], axis=1)) for g in (np.max, np.mean)))
    loops = boundary_loops([tuple(t) for t in f['tris']])
    print('openings', [len(l) for l in loops])
    for n, i in dict(forehead=10, brow=9, bridge=168, nosetip=1, base=2, upperlip=0, lowerlip=17, chin=152, side=454, mouthcorner=291, eyeouter=263, eyeinner=362, wing=358, jaw=397).items():
        print('%-12s x %6.2f  y %6.2f  z %6.2f' % (n, *p[i]))
