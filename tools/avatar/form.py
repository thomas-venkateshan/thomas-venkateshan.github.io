"""The build: a smooth torso as a distance function, and the skeleton. Centimetres, feet on y = 0, facing +z, the avatar's left is +x.
Clothes are made by casting rays onto the torso with a little extra room, so every layer fits over the one below."""
import math
import numpy as np
from meshlib import unit

EYES = np.array([0, 145.4, 8.0])                             # where the head's own origin (between the eyes) sits
ARM = math.radians(31)                                       # how far the arms stand out from the body at rest


def ellipsoid(p, c, r):
    q = (p - np.array(c, float)) / np.array(r, float)
    k0, k1 = np.linalg.norm(q, axis=-1), np.linalg.norm(q / np.array(r, float), axis=-1)
    return k0 * (k0 - 1) / np.maximum(k1, 1e-9)


def capsule(p, a, b, ra, rb=None):
    a, b = np.array(a, float), np.array(b, float)
    rb = ra if rb is None else rb
    d = b - a
    t = np.clip(((p - a) @ d) / (d @ d), 0, 1)
    return np.linalg.norm(p - a - d * t[..., None], axis=-1) - (ra + (rb - ra) * t)


def smin(a, b, k):
    h = np.clip(.5 + .5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def torso(p):
    """Chest, waist, hips, shoulders and the slope up to the neck, without arms or legs."""
    q = np.stack([np.abs(p[..., 0]), p[..., 1], p[..., 2]], -1)
    d = ellipsoid(q, (0, 111.5, -1.0), (15.6, 18.5, 10.8))
    d = smin(d, ellipsoid(q, (0, 97, .2), (13.8, 16, 9.8)), 5)
    d = smin(d, ellipsoid(q, (0, 84, -.6), (16.2, 13, 11.2)), 5)
    d = smin(d, capsule(q, (0, 121.5, -1.6), (12.4, 122.0, -1.8), 6.0, 4.4), 4)
    d = smin(d, capsule(q, (0, 131.0, -3.0), (13.0, 124.0, -2.4), 3.4, 2.6), 4)
    d = smin(d, ellipsoid(q, (6.2, 115.0, 4.6), (7.0, 6.2, 4.6)), 3)      # chest muscles
    return d


def cast(o, d, f, grow=0., far=70., steps=70):
    """Where rays starting inside the shape leave it. grow makes the shape larger."""
    t = np.zeros(d.shape[:-1])
    for _ in range(steps):
        t = np.minimum(t - (f(o + d * t[..., None]) - grow) * .9, far)
    return o + d * t[..., None]


def front(xy, f=torso, grow=0.):
    """The point on the front of the body at (x, y)."""
    xy = np.asarray(xy, float)
    o = np.stack([xy[..., 0], xy[..., 1], np.full(xy.shape[:-1], 60.)], -1)
    d = np.zeros_like(o)
    d[..., 2] = -1
    t = np.zeros(o.shape[:-1])
    for _ in range(90):
        t = np.minimum(t + (f(o + d * t[..., None]) - grow) * .85, 75)
    return o + d * t[..., None]


def slope(p, f=torso, e=.2):
    """Outward direction of a shape."""
    g = np.stack([f(p + np.eye(3)[k] * e) - f(p - np.eye(3)[k] * e) for k in range(3)], -1)
    return unit(g)


FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')


def arm_axes():
    """Directions of the left arm at rest: along it, out from the back of the hand, and towards the thumb."""
    d = np.array([math.sin(ARM), -math.cos(ARM), 0])
    n = np.array([math.cos(ARM), math.sin(ARM), 0])
    return d, n, np.array([0, 0, 1.])


def skeleton(eye):
    """Every joint: name -> (parent, position)."""
    J = {'hips': (None, (0, 84, 0)), 'spine': ('hips', (0, 94, -.4)), 'chest': ('spine', (0, 107, -1.0)), 'neck': ('chest', (0, 128.0, -1.8)), 'head': ('neck', (0, 136.0, .2))}
    J['eyeL'], J['eyeR'] = ('head', tuple(EYES + eye)), ('head', tuple(EYES + eye * [-1, 1, 1]))
    d, n, t = arm_axes()
    S = np.array([15.8, 123.2, -1.8])
    E = S + d * 26.5
    W = E + unit(d + t * .10) * 23.5
    H = hand_joints()
    for s, k in (('L', 1), ('R', -1)):
        m = np.array([k, 1, 1])
        J['clav' + s] = ('chest', tuple(np.array([2.6, 124.0, 1.0]) * m))
        J['arm' + s], J['fore' + s], J['hand' + s] = ('clav' + s, tuple(S * m)), ('arm' + s, tuple(E * m)), ('fore' + s, tuple(W * m))
        for f in FINGERS:
            parent = 'hand' + s
            for i, q in enumerate(H[f]):
                J[f + str(i + 1) + s] = (parent, tuple(place_hand(q, W) * m))
                parent = f + str(i + 1) + s
        J['thigh' + s] = ('hips', tuple(np.array([8.4, 80, 0]) * m))
        J['shin' + s] = ('thigh' + s, tuple(np.array([9.0, 44.5, .6]) * m))
        J['foot' + s] = ('shin' + s, tuple(np.array([9.4, 8.6, -1.6]) * m))
        J['toe' + s] = ('foot' + s, tuple(np.array([10.2, 2.4, 9.6]) * m))
    return J


HAND = 1.0


def hand_joints():
    """Finger joints in the hand's own space: x along the fingers, y out of the back of the hand, z towards the thumb."""
    out = {}
    for f, z, x0, L, fan in (('index', 2.95, 8.7, 7.3, .06), ('middle', .95, 9.0, 8.1, .01), ('ring', -1.05, 8.6, 7.5, -.04), ('pinky', -2.95, 7.7, 6.0, -.10)):
        a = np.array([x0, .15, z])
        d = unit(np.array([1, -.05, fan]))
        out[f] = [a, a + d * L * .46, a + d * L * .74, a + d * L]
    d = unit(np.array([.70, -.30, .62]))
    a = np.array([2.3, -.55, 2.9])
    b = a + d * 3.7
    e = unit(np.array([.86, -.22, .42]))
    out['thumb'] = [a, b, b + e * 2.7, b + e * 4.9]
    return out


def place_hand(q, wrist):
    """From the hand's own space to the left arm at rest."""
    d, n, t = arm_axes()
    q = np.asarray(q, float) * HAND
    return np.asarray(wrist, float) + q[..., :1] * d + q[..., 1:2] * n + q[..., 2:] * t
