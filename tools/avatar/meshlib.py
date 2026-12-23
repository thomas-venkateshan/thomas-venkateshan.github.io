"""Mesh helpers for the avatar build. Plain numpy, so every shape key goes through exactly the same steps."""
import math
import numpy as np

TAU = math.tau


def unit(v, axis=-1):
    return v / np.maximum(np.linalg.norm(v, axis=axis, keepdims=True), 1e-9)


def smooth(a, b, v):
    t = np.clip((np.asarray(v, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    return a + (b - a) * t


class Subdivision:
    """One Catmull-Clark step as a reusable recipe: apply() works on positions, colours, masks or shape keys."""

    def __init__(self, faces, n, crease=()):
        self.n, faces = n, [tuple(f) for f in faces]
        edges, self.faces = {}, []
        crease = {tuple(sorted(e)) for e in crease}
        for fi, f in enumerate(faces):
            for a, b in zip(f, f[1:] + f[:1]):
                edges.setdefault((min(a, b), max(a, b)), []).append(fi)
        self.edges = np.array(list(edges), int)
        index = {e: i for i, e in enumerate(edges)}
        nf, ne = len(faces), len(edges)
        self.fv = np.concatenate([np.array(f) for f in faces])
        self.ff = np.concatenate([np.full(len(f), i) for i, f in enumerate(faces)])
        self.fc = np.array([len(f) for f in faces], float)
        self.inner = np.array([len(v) == 2 and e not in crease for e, v in edges.items()])
        self.ef = np.array([(v + v)[:2] for v in edges.values()], int)
        self.val = np.bincount(self.edges.ravel(), minlength=n).astype(float)
        self.fval = np.maximum(np.bincount(self.fv, minlength=n), 1).astype(float)
        sharp = ~self.inner
        self.sharpdeg = np.bincount(self.edges[sharp].ravel(), minlength=n)
        self.sharpe = self.edges[sharp]
        for f, face in enumerate(faces):
            k = len(face)
            for i in range(k):
                a, b, c = face[i - 1], face[i], face[(i + 1) % k]
                self.faces.append((b, n + index[(min(b, c), max(b, c))], n + ne + f, n + index[(min(a, b), max(a, b))]))
        self.creases = []
        for a, b in crease:
            e = n + index[(a, b)]
            self.creases += [(a, e), (e, b)]
        self.count = n + ne + nf

    def apply(self, p):
        p = np.asarray(p, float)
        flat = p.ndim == 1
        if flat:
            p = p[:, None]
        k = p.shape[1]
        face = np.zeros((len(self.fc), k))
        np.add.at(face, self.ff, p[self.fv])
        face /= self.fc[:, None]
        mid = (p[self.edges[:, 0]] + p[self.edges[:, 1]]) / 2
        edge = np.where(self.inner[:, None], (mid + (face[self.ef[:, 0]] + face[self.ef[:, 1]]) / 2) / 2, mid)
        F = np.zeros((self.n, k))
        np.add.at(F, self.fv, face[self.ff])
        F /= self.fval[:, None]
        R = np.zeros((self.n, k))
        for c in (0, 1):
            np.add.at(R, self.edges[:, c], mid)
        v = np.maximum(self.val, 1)[:, None]
        R /= v
        out = (F + 2 * R + (v - 3) * p) / v
        S = np.zeros((self.n, k))
        for c in (0, 1):
            np.add.at(S, self.sharpe[:, c], p[self.sharpe[:, 1 - c]])
        two = self.sharpdeg == 2
        out[two] = p[two] * .75 + S[two] * .125
        fixed = (self.sharpdeg > 2) | (self.sharpdeg == 1)
        out[fixed] = p[fixed]
        r = np.concatenate([out, edge, face])
        return r[:, 0] if flat else r


class Refine:
    """Several subdivision steps in a row."""

    def __init__(self, faces, n, levels, crease=()):
        self.steps = []
        for _ in range(levels):
            s = Subdivision(faces, n, crease)
            self.steps.append(s)
            faces, n, crease = s.faces, s.count, s.creases
        self.faces, self.count, self.base = faces, n, self.steps[0].n if self.steps else n

    def apply(self, p):
        for s in self.steps:
            p = s.apply(p)
        return p

    def fit(self, target, rounds=6, pin=None):
        """Move the coarse points until the smooth surface passes through the target points."""
        c = np.array(target, float)
        for _ in range(rounds):
            d = target - self.apply(c)[:len(target)]
            if pin is not None:
                d = d * pin[:, None]
            c += d
        return c


def triangles(faces):
    out = []
    for f in faces:
        for i in range(1, len(f) - 1):
            out.append((f[0], f[i], f[i + 1]))
    return np.array(out, int)


def normals(p, faces):
    t = triangles(faces) if not isinstance(faces, np.ndarray) else faces
    n = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    v = np.zeros_like(p)
    for c in range(3):
        np.add.at(v, t[:, c], n)
    return unit(v)


def quads_from_triangles(tris, p, skip=()):
    """Pair up triangles into the squarest quads, so the smooth surface has no star-shaped pinches."""
    skip = {tuple(sorted(e)) for e in skip}
    by_edge = {}
    for i, t in enumerate(tris):
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            by_edge.setdefault((min(a, b), max(a, b)), []).append(i)
    options = []
    for (a, b), fs in by_edge.items():
        if len(fs) != 2 or (a, b) in skip:
            continue
        t0, t1 = tris[fs[0]], tris[fs[1]]
        c = next(v for v in t0 if v not in (a, b))
        d = next(v for v in t1 if v not in (a, b))
        i = list(t0).index(c)
        q = (c, t0[(i + 1) % 3], d, t0[(i + 2) % 3])
        pts = p[list(q)]
        e = np.roll(pts, -1, 0) - pts
        u = unit(e)
        cos = np.abs(np.sum(u * -np.roll(u, 1, 0), 1)).max()
        n0, n1 = np.cross(e[0], e[1]), np.cross(e[2], e[3])
        flat = 1 - float(np.dot(unit(n0), unit(n1)))
        options.append((cos + .6 * flat, fs[0], fs[1], q))
    used, out = set(), []
    for score, a, b, q in sorted(options, key=lambda o: o[0]):
        if score > .92 or a in used or b in used:
            continue
        used |= {a, b}
        out.append(tuple(int(v) for v in q))
    out += [tuple(int(v) for v in t) for i, t in enumerate(tris) if i not in used]
    return out


def boundary_loops(faces):
    seen = {}
    for f in faces:
        for a, b in zip(f, tuple(f[1:]) + tuple(f[:1])):
            seen[(a, b)] = 1
    nxt = {a: b for (a, b) in seen if (b, a) not in seen}
    loops = []
    while nxt:
        s = next(iter(nxt))
        loop = [s]
        c = nxt.pop(s)
        while c != s:
            loop.append(c)
            c = nxt.pop(c)
        loops.append(loop)
    return loops
