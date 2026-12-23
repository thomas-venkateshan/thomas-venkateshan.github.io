"""One ear, built from soft tubes and a hollowed sheet, melted together and simplified."""
import math
import bpy
import numpy as np
from meshlib import smooth, unit


def tube(line, radius, n=10):
    line, radius = np.asarray(line, float), np.asarray(radius, float)
    t = unit(np.gradient(line, axis=0))
    a = unit(np.cross(t, [.3, .2, 1.]))
    b = np.cross(t, a)
    u = np.linspace(0, math.tau, n + 1)[:-1]
    P = line[:, None] + (a[:, None] * np.cos(u)[None, :, None] + b[:, None] * np.sin(u)[None, :, None]) * radius[:, None, None]
    m = len(line)
    f = [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j) for i in range(m - 1) for j in range(n)]
    f += [tuple(range(n))[::-1], tuple((m - 1) * n + j for j in range(n))]
    return P.reshape(-1, 3), f


def curve(points, n=28):
    """Smooth line through a few points."""
    p = np.asarray(points, float)
    q = np.concatenate([2 * p[:1] - p[1:2], p, 2 * p[-1:] - p[-2:-1]])
    out = []
    for s in np.linspace(0, len(p) - 1, n):
        i = min(int(s), len(p) - 2)
        t = s - i
        a, b, c, d = q[i:i + 4]
        out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return np.array(out)


def build(voxel=.075, faces=1500):
    """Ear in its own space: x towards the back of the head, y up, z out from the head. About 6.2 cm tall."""
    parts = []
    # outer rim, from the middle of the ear up, over and down to the lobe
    rim = curve([(-.15, -.35, .15), (-.75, .35, .30), (-.95, 1.35, .50), (-.45, 2.35, .72), (.65, 2.85, .88), (1.65, 2.35, 1.0), (2.05, 1.1, 1.02), (1.85, -.3, .95), (1.35, -1.5, .82), (.75, -2.35, .72)], 44)
    parts.append(tube(rim, np.interp(np.linspace(0, 1, 44), [0, .1, .5, .8, 1], [.16, .24, .27, .24, .26])))
    fold = curve([(.95, 2.05, .62), (1.12, 1.2, .72), (1.10, .2, .80), (.80, -.75, .80), (.25, -1.25, .66)], 26)
    parts.append(tube(fold, np.interp(np.linspace(0, 1, 26), [0, .4, 1], [.22, .30, .26])))
    parts.append(tube(curve([(-.05, 1.75, .45), (.55, 1.5, .60), (1.05, .95, .70)], 14), np.linspace(.18, .26, 14)))
    parts.append(tube(curve([(-.95, .30, .14), (-.92, -.35, .27), (-.80, -1.0, .20)], 12), np.array([.16, .20, .23, .25, .26, .27, .27, .26, .25, .23, .20, .16])))
    parts.append(tube(curve([(.75, -2.2, .66), (.35, -2.65, .55), (-.15, -2.75, .42), (-.55, -2.35, .30), (-.75, -1.6, .22)], 18), np.interp(np.linspace(0, 1, 18), [0, .4, 1], [.36, .40, .26])))
    # hollowed sheet between them
    m, n = 20, 26
    P, T = [], []
    cx, cy = .45, .1
    for side in (0, 1):
        for i in range(m + 1):
            for j in range(n):
                a, r = j / n * math.tau, i / m
                x = cx + r * math.cos(a) * (1.66 if math.cos(a) > 0 else 1.5)
                y = cy + r * math.sin(a) * (2.78 if math.sin(a) > 0 else 2.6)
                bowl = .66 * r ** 2 + .06 + .22 * (x - cx) * .6
                deep = .55 * math.exp(-((x + .05) ** 2 / .55 + (y + .35) ** 2 / .75))
                P.append((x, y, bowl - deep + (0 if side == 0 else -.34)))
    k = (m + 1) * n
    for i in range(m):
        for j in range(n):
            a, b, c, d = i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j
            T += [(a, d, c, b), (k + a, k + b, k + c, k + d)]
    for j in range(n):
        a, b = m * n + j, m * n + (j + 1) % n
        T.append((a, k + a, k + b, b))
    parts.append((np.array(P), T))
    # a root that runs into the head
    parts.append(tube(curve([(-.35, 1.7, -.05), (-.45, .3, -.25), (-.40, -1.7, -.15)], 14), np.interp(np.linspace(0, 1, 14), [0, .5, 1], [.45, .75, .40])))
    V, F, o = [], [], 0
    for p, f in parts:
        V.append(p)
        F += [tuple(v + o for v in q) for q in f]
        o += len(p)
    me = bpy.data.meshes.new('ear')
    me.from_pydata(np.concatenate(V).tolist(), [], F)
    ob = bpy.data.objects.new('ear', me)
    bpy.context.scene.collection.objects.link(ob)
    r = ob.modifiers.new('melt', 'REMESH')
    r.mode, r.voxel_size, r.use_smooth_shade = 'VOXEL', voxel, True
    s = ob.modifiers.new('soft', 'SMOOTH')
    s.factor, s.iterations = .5, 5
    d = ob.modifiers.new('fewer', 'DECIMATE')
    dg = bpy.context.evaluated_depsgraph_get()
    count = len(ob.evaluated_get(dg).data.polygons) * 2
    d.ratio = min(1, faces / max(count, 1))
    dg = bpy.context.evaluated_depsgraph_get()
    e = ob.evaluated_get(dg).to_mesh()
    P = np.empty(len(e.vertices) * 3)
    e.vertices.foreach_get('co', P)
    out = P.reshape(-1, 3), [tuple(p.vertices) for p in e.polygons]
    bpy.data.objects.remove(ob)
    return out


def place(p, side, at=(7.0, -2.7, -7.9), flare=18., tilt=9., scale=1.):
    """Set an ear against the head. side is 1 for the left ear, -1 for the right."""
    a, b = math.radians(flare), math.radians(tilt)
    back = np.array([math.sin(a), 0, -math.cos(a)])
    out = np.array([math.cos(a), 0, math.sin(a)])
    up = np.array([0, 1., 0])
    up, back = up * math.cos(b) + back * math.sin(b) * .8, back * math.cos(b) - up * math.sin(b)
    q = np.array(at) + (p[:, :1] * back + p[:, 1:2] * up + p[:, 2:] * out) * scale
    return q * [side, 1, 1]
