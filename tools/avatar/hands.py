"""A hand: a coarse box model with real finger joints, rounded by subdivision, plus nails. Built for the left, mirrored for the right."""
import numpy as np
import form
from meshlib import Refine, mix, normals, smooth, unit

ORDER = ('pinky', 'ring', 'middle', 'index')                 # from the little finger side to the thumb side


def finger(P, F, W, base, J, name, r, bones, names, squash=.92):
    """Grow a finger from a square opening. base: four points (top right, top left, bottom left, bottom right) seen from the tip."""
    L = [np.linalg.norm(J[i + 1] - J[i]) for i in range(3)]
    s = np.cumsum([0] + L)
    spots = [.16 * L[0], .62 * L[0], s[1] - .16 * L[0], s[1] + .16 * L[0], s[1] + .5 * L[1], s[2] - .17 * L[1], s[2] + .16 * L[1], s[2] + .55 * L[2], s[3] - .12 * L[2]]
    wide = [1.05, 1.0, 1.03, 1.03, .95, .97, .95, .93, .62]
    last = base
    for q, w in zip(spots, wide):
        i = min(int(np.searchsorted(s, q, 'right')) - 1, 2)
        d = unit(J[i + 1] - J[i])
        c = J[i] + d * (q - s[i])
        up = unit(np.array([0, 1., 0]) - d * d[1])
        if name == 'thumb':                                  # the thumb is turned towards the palm
            up = unit(np.array([.25, .62, .75]) - d * (d @ np.array([.25, .62, .75])))
        side = np.cross(d, up)
        k = r * w
        ring = [c + side * k + up * k * squash, c - side * k + up * k * squash, c - side * k - up * k * squash, c + side * k - up * k * squash]
        if q == spots[-1]:
            ring = [p - up * r * .10 for p in ring]
        o = len(P)
        P += ring
        row = np.zeros(len(names))
        a = smooth(s[1] - .45, s[1] + .45, q)
        b = smooth(s[2] - .4, s[2] + .4, q)
        row[bones[0]], row[bones[1]], row[bones[2]] = 1 - a, a * (1 - b), b
        W += [row] * 4
        new = [o, o + 1, o + 2, o + 3]
        F += [(last[(j + 1) % 4], last[j], new[j], new[(j + 1) % 4]) for j in range(4)]
        last = new
    F.append(tuple(last[::-1]))
    return last


def build(level=1):
    """Left hand in its own space. Returns points, faces, weights per joint, and the nails."""
    J = form.hand_joints()
    names = ['hand'] + [f + str(i) for f in form.FINGERS for i in (1, 2, 3)] + ['fore']
    at = lambda f: [names.index(f + str(i)) for i in (1, 2, 3)]
    P, F, W = [], [], []
    z = np.array([-4.05, -2.02, 0, 2.02, 4.0])
    # sections of the palm: x, half width scale, thickness above and below, arch across the back
    cuts = [(-3.2, .74, 1.95, -1.75), (-.6, .74, 1.90, -1.75), (1.6, .90, 1.75, -1.95), (4.4, 1.02, 1.55, -1.85), (6.9, 1.02, 1.40, -1.50)]
    grid = []
    for x, w, t, b in cuts:
        row, stay = [], smooth(1.2, -2.6, x)                  # the wrist inside the cuff stays with the forearm when the hand bends
        for side, h in ((1, t), (-1, b)):
            for k in z:
                y = h * (1 - .20 * (k / 4) ** 2) + (.0 if side > 0 else .12 * (k / 4) ** 2)
                row.append(len(P))
                P.append(np.array([x, y, k * w]))
                a = np.zeros(len(names))
                a[0], a[-1] = 1 - stay, stay
                W.append(a)
        grid.append(row)
    # the knuckle line follows the fingers
    row = []
    front = np.interp(z, [-4.05, -2.02, 0, 2.02, 4.0], [7.5, 8.5, 9.3, 9.3, 8.7])
    for side, h in ((1, 1.18), (-1, -1.12)):
        for k, x in zip(z, front):
            row.append(len(P))
            P.append(np.array([x + (.0 if side > 0 else .35), h, k * .99]))
            a = np.zeros(len(names))
            a[0] = 1
            W.append(a)
    grid.append(row)
    skip = (2, 4)                                            # the thumb grows out of the side between these sections
    for i in range(len(grid) - 1):
        a, b = grid[i], grid[i + 1]
        for j in range(4):
            F.append((a[j], a[j + 1], b[j + 1], b[j]))
            F.append((a[5 + j + 1], a[5 + j], b[5 + j], b[5 + j + 1]))
        F.append((a[5], a[0], b[0], b[5]))
        if i != 2:
            F.append((a[4], a[9], b[9], b[4]))
    # thumb
    a, b = grid[2], grid[3]
    q = [a[4], b[4], b[9], a[9]]
    finger(P, F, W, q, J['thumb'], 'thumb', 1.18, at('thumb'), names, .90)
    size = dict(index=.98, middle=1.02, ring=.97, pinky=.84)
    k = grid[-1]
    for j, f in enumerate(ORDER):
        q = [k[j + 1], k[j], k[5 + j], k[5 + j + 1]]
        finger(P, F, W, q, J[f], f, size[f], at(f), names)
    P, W = np.array(P), np.array(W)
    ref = Refine(F, len(P), level + 1)
    p, w = ref.apply(P), np.clip(ref.apply(W), 0, 1)
    if level == 1:                                            # keep the shape of the finer step on the lighter mesh
        n = ref.steps[0].count
        p, w, faces = p[:n], w[:n], ref.steps[0].faces
    else:
        faces = ref.faces
    nails = []
    for f in form.FINGERS:
        nails.append(nail(J[f], f, size.get(f, 1.12), p, names))
    return p, faces, w / w.sum(1, keepdims=True), names, nails


def nail(J, f, r, p, names):
    d = unit(J[3] - J[2])
    up = unit(np.array([0, 1., 0]) - d * d[1])
    if f == 'thumb':
        up = unit(np.array([.25, .62, .75]) - d * (d @ np.array([.25, .62, .75])))
    side = np.cross(d, up)
    L = np.linalg.norm(J[3] - J[2])
    rows, cols = 5, 5
    out = []
    q = p - J[2]
    near = np.linalg.norm(q - np.outer(q @ d, d), axis=1) < r * 1.3                  # points of this finger only
    along, high = (q @ d)[near], (q @ up)[near]
    spots = [L * (.26 + .56 * i / (rows - 1)) for i in range(rows)]
    crown = [high[np.abs(along - s) < .32].max() for s in spots]
    slope, base = np.polyfit(spots, crown, 1)                                       # one straight, even nail
    for i, s in enumerate(spots):
        w = r * .52 * (.86, .97, 1, .98, .84)[i]
        for j in range(cols):
            u = j / (cols - 1) * 2 - 1
            out.append(J[2] + d * s + side * u * w + up * (base + slope * s + .045 - .20 * r * u * u - (.09 if i == 0 else 0)))
    F = [(i * cols + j, i * cols + j + 1, (i + 1) * cols + j + 1, (i + 1) * cols + j) for i in range(rows - 1) for j in range(cols - 1)]
    out = np.array(out)
    n = normals(out, F)
    if (n @ up).sum() < 0:
        F = [q[::-1] for q in F]
    return out, F, names.index(f + '3')


def parts(side, wrist, mat='skin'):
    """The finished hand in the body's space, with weights by joint name."""
    p, faces, w, names, nails = build()
    k = 1 if side == 'L' else -1
    m = np.array([k, 1, 1])

    def world(q):
        return form.place_hand(q, wrist) * m
    flip = lambda fs: [tuple(f) if k > 0 else tuple(f)[::-1] for f in fs]
    n = normals(p, faces)
    q = world(p)
    # make sure the outside is outside
    fs = flip(faces)
    c = q.mean(0)
    if ((normals(q, fs) * (q - c)).sum(1)).mean() < 0:
        fs = [f[::-1] for f in fs]
    out = [dict(name='hand' + side, mat=mat, p=q, faces=fs, weights=[(a + side, w[:, i]) for i, a in enumerate(names)], local=p)]
    P, F, W, o = [], [], [], 0
    for v, f, j in nails:
        P.append(v)
        F += [tuple(a + o for a in t) for t in f]
        z = np.zeros((len(v), len(names)))
        z[:, j] = 1
        W.append(z)
        o += len(v)
    P, W = world(np.concatenate(P)), np.concatenate(W)
    F = flip(F)
    d, up, _ = form.arm_axes()
    if (normals(P, F) @ (up * m)).sum() < 0:
        F = [f[::-1] for f in F]
    out.append(dict(name='nails' + side, mat='nail', p=P, faces=F, weights=[(a + side, W[:, i]) for i, a in enumerate(names)]))
    return out
