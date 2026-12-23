"""Soft contact shadows, worked out once and stored in the points: how much open sky each point sees."""
import math
import numpy as np
from mathutils.bvhtree import BVHTree
from meshlib import unit


def rays(n):
    """Evenly spread directions over a hemisphere around +z, more of them near the middle."""
    k = np.arange(n) + .5
    r, a = np.sqrt(k / n), k * math.pi * (3 - math.sqrt(5))
    return np.c_[r * np.cos(a), r * np.sin(a), np.sqrt(np.maximum(1 - r * r, 0))]


def bake(p, n, solids, count=36, reach=9., lift=.06):
    """1 in the open, towards 0 in creases. solids: list of (points, faces) that block the light."""
    V, F, o = [], [], 0
    for q, f in solids:
        V.append(np.asarray(q, float))
        F += [tuple(int(v) + o for v in k) for k in f]
        o += len(q)
    tree = BVHTree.FromPolygons(np.concatenate(V).tolist(), F)
    d = rays(count)
    n = unit(np.asarray(n, float))
    t = unit(np.cross(n, np.where(np.abs(n[:, 1:2]) > .9, [[1., 0, 0]], [[0, 1., 0]])))
    b = np.cross(n, t)
    out = np.empty(len(p))
    cast = tree.ray_cast
    for i in range(len(p)):
        a = p[i] + n[i] * lift
        D = d[:, :1] * t[i] + d[:, 1:2] * b[i] + d[:, 2:] * n[i]
        s = 0.
        a = a.tolist()
        for v in D.tolist():
            h = cast(a, v, reach)[3]
            s += 1. if h is None else (h / reach) ** .7
        out[i] = s / count
    return out
