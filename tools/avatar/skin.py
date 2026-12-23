"""Skin colour from the photo: take the light out of it, keep what belongs to the face (brows, beard, lips, creases)."""
import bpy
import numpy as np
from meshlib import mix, normals, smooth, triangles, unit


def image(name, a, path=None, data=False, quality=90):
    """A float array (row 0 at the bottom) as a Blender image. data=True for normals and masks, which are not colours."""
    a = np.clip(a, 0, 1)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, 2)
    im = bpy.data.images.new(name, a.shape[1], a.shape[0], alpha=a.shape[2] == 4)
    if data:
        im.colorspace_settings.name = 'Non-Color'
        im.alpha_mode = 'CHANNEL_PACKED'
    im.pixels.foreach_set(np.concatenate([a[..., :3], np.ones(a.shape[:2] + (1,)) if a.shape[2] == 3 else a[..., 3:]], 2).astype(np.float32).ravel())
    if path:
        im.file_format = 'WEBP' if path.endswith('.webp') else 'PNG'
        im.save(filepath=path, quality=quality)
    im.pack()                                    # otherwise Blender may throw the pixels away
    return im


def photo(path):
    im = bpy.data.images.load(path)
    w, h = im.size
    a = np.empty(w * h * 4, np.float32)
    im.pixels.foreach_get(a)
    return a.reshape(h, w, 4)[::-1, :, :3].astype(float)      # row 0 at the top, like the landmarks


def blur(a, r):
    """Three box passes, close to a Gaussian of radius r."""
    a = np.asarray(a, float)
    n = max(1, int(round(r * .94)))
    for axis in (0, 1):
        for _ in range(3):
            pad = [(0, 0)] * a.ndim
            pad[axis] = (n + 1, n)
            c = np.cumsum(np.pad(a, pad, mode='edge'), axis=axis)
            hi = np.take(c, range(2 * n + 1, c.shape[axis]), axis=axis)
            lo = np.take(c, range(0, c.shape[axis] - 2 * n - 1), axis=axis)
            a = (hi - lo) / (2 * n + 1)
    return a


def sample(img, x, y):
    h, w = img.shape[:2]
    x, y = np.clip(x, 0, w - 1.001), np.clip(y, 0, h - 1.001)
    i, j = x.astype(int), y.astype(int)
    u, v = x - i, y - j
    if img.ndim == 3:
        u, v = u[..., None], v[..., None]
    return (img[j, i] * (1 - u) + img[j, i + 1] * u) * (1 - v) + (img[j + 1, i] * (1 - u) + img[j + 1, i + 1] * u) * v


def linear(v):
    return np.where(v <= .04045, v / 12.92, ((np.maximum(v, 0) + .055) / 1.055) ** 2.4)


def srgb(v):
    v = np.clip(v, 0, 1)
    return np.where(v <= .0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - .055)


AXIS = 4.5      # the unwrap goes around a vertical line this far behind the eyes
BOTTOM, TALL = -23.5, 37.


def level(y):
    """Height in the unwrap. The chest gets little room because it is plain skin."""
    return (np.where(y > -15, y, -15 + (y + 15) * .35) - BOTTOM) / TALL


def turn(a):
    """Across the unwrap: a runs from -1 to 1 around the head. The face gets most of the room."""
    return .5 + .5 * (1.42 * a - .42 * a ** 3)


def uv_corners(p, faces):
    """Unwrap the head like a label around a jar, with most of the room given to the face. The seam is at the back."""
    out = []
    a = np.arctan2(p[:, 0], p[:, 2] + AXIS) / np.pi
    for f in faces:
        f = list(f)
        s = a[f]
        if s.max() - s.min() > 1.0 or (np.abs(p[f, 0]).min() < 1e-6 and p[f, 2].mean() < -AXIS - .5):
            s = np.abs(s) * (1 if p[f, 0].mean() > 0 else -1)
        out.append(np.c_[turn(s), level(p[f, 1])])
    return out


def rasterize(faces, uvs, values, size):
    """Fill the unwrapped texture with per-point values. Row 0 is the bottom. Returns values and coverage."""
    out = np.zeros((size, size, values.shape[1]), np.float32)
    hit = np.zeros((size, size), bool)
    ids, pts = [], []
    for f, uv in zip(faces, uvs):
        for k in range(1, len(f) - 1):
            ids.append((f[0], f[k], f[k + 1]))
            pts.append((uv[0], uv[k], uv[k + 1]))
    ids, P = np.array(ids), np.array(pts) * size - .5
    lo, hi = np.floor(P.min(1)).astype(int), np.ceil(P.max(1)).astype(int)
    span = (hi - lo).max(1) + 1
    det = (P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1]) - (P[:, 2, 0] - P[:, 0, 0]) * (P[:, 1, 1] - P[:, 0, 1])
    done = 0
    for n in (4, 8, 16, 32, 64, 128, 256):       # similar sized triangles are filled together
        pick = np.where((span <= n) & (span > done) & (np.abs(det) > 1e-9))[0]
        done = n
        step = max(1, 400000 // (n * n))
        gy, gx = np.mgrid[0:n, 0:n]
        for s in range(0, len(pick), step):
            t = pick[s:s + step]
            X, Y = lo[t, 0][:, None, None] + gx, lo[t, 1][:, None, None] + gy
            a, b, c = (P[t, q][:, None, None] for q in range(3))
            D = det[t][:, None, None]
            w1 = ((X - a[..., 0]) * (c[..., 1] - a[..., 1]) - (c[..., 0] - a[..., 0]) * (Y - a[..., 1])) / D
            w2 = ((b[..., 0] - a[..., 0]) * (Y - a[..., 1]) - (X - a[..., 0]) * (b[..., 1] - a[..., 1])) / D
            w0 = 1 - w1 - w2
            m = (w0 >= -2e-3) & (w1 >= -2e-3) & (w2 >= -2e-3) & (X >= 0) & (Y >= 0) & (X < size) & (Y < size)
            q = np.nonzero(m)
            v = ids[t][q[0]]
            out[Y[m], X[m]] = w0[m][:, None] * values[v[:, 0]] + w1[m][:, None] * values[v[:, 1]] + w2[m][:, None] * values[v[:, 2]]
            hit[Y[m], X[m]] = True
    return out, hit


def bleed(img, hit, rounds=6):
    """Grow colours a few pixels past their edges so no gaps show when the texture is scaled down."""
    img, hit = img.copy(), hit.copy()
    for _ in range(rounds):
        total, count = np.zeros_like(img), np.zeros(hit.shape)
        for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            total += np.roll(img * hit[..., None], (dy, dx), (0, 1))
            count += np.roll(hit, (dy, dx), (0, 1))
        new = ~hit & (count > 0)
        img[new] = total[new] / count[new][:, None]
        hit |= new
    return img


def blob(x, y, cx, cy, rx, ry, turn=0., soft=.35):
    """Soft ellipse in face centimetres, 1 inside."""
    c, s = np.cos(turn), np.sin(turn)
    u, v = (x - cx) * c + (y - cy) * s, -(x - cx) * s + (y - cy) * c
    return 1 - smooth(1 - soft, 1 + soft, np.sqrt((u / rx) ** 2 + (v / ry) ** 2))


TACHE = [(0., -6.95, .30), (.55, -6.95, .40), (1.2, -6.98, .46), (2.3, -7.08, .50), (3.1, -7.42, .48), (3.65, -7.95, .36), (3.85, -8.35, .20)]      # x, y, half height


def along(x, y, line):
    """Distance from each point to a line of (x, y, ...), and the other columns read off at the nearest place."""
    q = np.asarray(line, float)
    best, extra = np.full(x.shape, 1e9), np.zeros(x.shape + (q.shape[1] - 2,))
    for a, b in zip(q, q[1:]):
        d = b[:2] - a[:2]
        t = np.clip(((x - a[0]) * d[0] + (y - a[1]) * d[1]) / (d @ d), 0, 1)
        r = np.hypot(x - a[0] - d[0] * t, y - a[1] - d[1] * t)
        near = r < best
        best = np.where(near, r, best)
        extra = np.where(near[..., None], a[2:] + (b[2:] - a[2:]) * t[..., None], extra)
    return best, extra


def band(x, y, line, soft):
    """1 inside a strip of changing height around a line."""
    d, h = along(x, y, line)
    return 1 - smooth(-soft, soft, d - h[..., 0])


def front_x(pos):
    """Distance from the middle of the face. Points at the back of the head are sent far away so nothing is painted there."""
    return np.where(pos[..., 2] < -7.5, 99., np.abs(pos[..., 0]))


def features(pos):
    """Where hair, lips and eyes can be, in face centimetres. Everything else is bare skin."""
    x, y = front_x(pos), pos[..., 1]
    brow = np.maximum(blob(x, y, 3.0, 1.35, 1.9, .85, -.05), blob(x, y, 5.1, 1.35, 1.7, .95, -.45))
    eye = blob(x, y, 3.55, -.75, 2.0, 1.05)
    lips = blob(x, y, 0, -8.35, 2.95, 1.55)
    tache = band(x, y, TACHE, .20)
    chin = blob(x, y, 0, -12.6, 4.6, 2.9)
    jaw = smooth(-8.2, -9.6, y - np.clip(x - 4.2, 0, 3) * 1.55 + 1.2 * np.clip(4.2 - x, 0, 9))
    side = smooth(5.9, 6.7, x) * smooth(-1., -3., y)
    return dict(brow=brow, eye=eye, lips=lips, tache=tache, chin=chin, jaw=np.maximum(jaw, side))


def read(img, tex, pos, known):
    """Compare every part of the face with the bare skin around it: 1 is plain skin, near 0 is black hair."""
    lin = blur(linear(img if img.ndim == 2 else img @ [.2126, .7152, .0722]), .8)
    v = sample(lin, tex[..., 0], tex[..., 1])
    f = features(pos)
    bare = known * np.clip(1 - 1.6 * np.maximum.reduce(list(f.values())), 0, 1)
    k = pos.shape[0] / TALL                      # pixels per centimetre
    level, trust = np.full_like(v, np.average(v, weights=bare + 1e-9)), None
    for r in (4., 2., 1.0, .55):                 # from the overall light down to local shading, wherever there is bare skin
        w = blur(bare, r * k)
        l = blur(v * bare, r * k) / np.maximum(w, 1e-4)
        t = smooth(.10, .45, w)
        level = mix(level, l, t)
    return v / np.maximum(level, 1e-3), level, bare, f


def lids(pos, up, low):
    """The fold above the upper lid, the lash line below the eye and the dark outer corner, as one darkness map.
    up and low: the lid edges of the left eye, from the inner to the outer corner."""
    x, y = front_x(pos), pos[..., 1]
    near = (x < 8) & (np.abs(y) < 3.5)
    out = np.zeros(x.shape)
    q, r = x[near], y[near]
    n = len(up)
    s = np.linspace(0, 1, n)
    fold = np.c_[up[:, 0], up[:, 1] + np.interp(s, [0, .12, .45, .8, 1], [.05, .17, .27, .34, .30]), np.interp(s, [0, .15, .5, 1], [.25, .8, 1., .9])]
    end = fold[-1]
    fold = np.concatenate([fold, [[end[0] + .28, end[1] - .12, .7], [end[0] + .62, end[1] - .34, .0]]])
    d, k = along(q, r, fold)
    lid = .58 * np.exp(-(d / .050) ** 2) * k[:, 0] + .16 * np.exp(-(d / .17) ** 2) * k[:, 0]
    line = np.c_[low[:, 0], low[:, 1] - .035, np.interp(s, [0, .25, .7, 1], [.25, .45, .9, 1.])]
    d, k = along(q, r, line)
    lash = .55 * np.exp(-(d / .055) ** 2) * k[:, 0] + .14 * np.exp(-(d / .20) ** 2) * k[:, 0]
    c = (up[-1] + low[-1]) / 2
    corner = .60 * blob(q, r, c[0] + .14, c[1] - .03, .40, .085, -.28, .9)
    out[near] = np.maximum.reduce([lid, lash, corner])
    return out


def paint(ref, pos, nrm, hit, f, look, rng):
    """Bare skin: its tone, the shading that belongs to the features, lips and nostrils. Hair is painted on top later."""
    x, ax, y = pos[..., 0], front_x(pos), pos[..., 1]
    tone, rosy, lipc, under = (linear(np.array(look[k]) / 255.) for k in ('skin', 'rosy', 'lips', 'shade'))
    r = blur(ref, .7)
    r = np.where(x < 0, r * .72 + r[:, ::-1] * .28, r * .28 + r[:, ::-1] * .72)      # trust the lit side more
    hairy = np.clip(np.maximum.reduce([f['brow'], f['tache'], f['chin'], f['jaw']]) * 1.3, 0, 1)
    detail = mix(np.clip(r, .72, 1.10), np.clip(r, .90, 1.06), hairy) ** .8
    lips = blob(ax, y, 0, -8.32, 2.72, 1.22, 0, .26)
    eye = f['eye']
    detail = mix(detail, np.clip(detail, .84, 1.08), np.maximum(eye, lips))
    c = np.broadcast_to(tone, pos.shape).copy()
    n = blur(rng.normal(0, 1, ref.shape), 5)
    c = c * (1 + .035 * n / max(n.std(), 1e-6) * smooth(-11, -6, pos[..., 2]) * smooth(-16, -13, y))[..., None]
    warm = .34 * blob(ax, y, 4.5, -4.2, 2.4, 1.9, 0, .9) + .42 * blob(ax, y, 0, -4.9, 1.7, 1.2, 0, .9) + .30 * blob(ax, y, 2.0, -5.2, .9, .9, 0, .9)
    c = mix(c, rosy, np.clip(warm, 0, 1)[..., None])
    dark = .34 * blob(ax, y, 3.4, -.8, 2.3, 1.5, 0, .8) + .16 * blob(ax, y, 0, 6.2, 9, 1.8, 0, .7) + .20 * smooth(-10, -13, y)
    c = mix(c, under, np.clip(dark, 0, 1)[..., None])
    c = c * detail[..., None]
    c = mix(c, lipc * np.clip(r, .86, 1.12)[..., None], (lips * .80)[..., None])
    part = np.exp(-((y + 8.06 - .10 * (ax / 2.4) ** 2) / .085) ** 2) * smooth(2.7, 2.3, ax)      # the line where the lips meet
    c = c * (1 - .55 * part)[..., None]
    hole = blob(ax, y, .82, -5.72, .55, .34, -.25, .7) * smooth(-.15, -.55, nrm[..., 1])
    c = mix(c, under * .16, np.clip(hole * 1.1, 0, .78)[..., None])
    return c
