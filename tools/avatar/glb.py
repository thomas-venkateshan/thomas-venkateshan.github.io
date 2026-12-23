"""A small glTF (.glb) writer: skinned and rigid meshes with 16-bit positions, shape keys, textures and clips.
Geometry comes in centimetres, y up, facing +z. The file is in metres, as glTF asks for."""
import json
import struct
import numpy as np
from meshlib import unit

CM = .01
FLOAT, U8, I8, U16, I16, U32 = 5126, 5121, 5120, 5123, 5122, 5125
KIND = {FLOAT: np.float32, U8: np.uint8, I8: np.int8, U16: np.uint16, I16: np.int16, U32: np.uint32}
WIDTH = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


def split(faces, uvs):
    """One texture coordinate per corner becomes one per point, repeating points along the seams."""
    v = np.concatenate([np.array(f) for f in faces])
    key = np.c_[v, np.round(np.concatenate(uvs) * 65535).astype(int)]
    first, back = np.unique(key, axis=0, return_index=True, return_inverse=True)[1:]
    back = back.ravel()
    out, k = [], 0
    for f in faces:
        out.append(tuple(back[k:k + len(f)]))
        k += len(f)
    return v[first], out, np.concatenate(uvs)[first]


def fan(faces):
    """Triangles from faces. Four-sided faces are handled together because there are many."""
    n = np.array([len(f) for f in faces])
    q = np.array([f for f in faces if len(f) == 4], int).reshape(-1, 4)
    t = np.array([f for f in faces if len(f) == 3], int).reshape(-1, 3)
    rest = [(f[0], f[i], f[i + 1]) for f in faces if len(f) > 4 for i in range(1, len(f) - 1)]
    assert n.min() >= 3
    return np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]], t, np.array(rest, int).reshape(-1, 3)])


def point_normals(p, tri):
    n = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
    out = np.zeros_like(p)
    for k in range(3):
        for a in range(3):
            out[:, a] += np.bincount(tri[:, k], n[:, a], len(p))
    return unit(out)


class Model:
    def __init__(self, lo=(-110, -5, -80), hi=(110, 215, 80)):
        self.j = dict(asset=dict(version='2.0', generator='tools/avatar'), scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], materials=[], accessors=[], bufferViews=[], buffers=[{}])
        self.bin = bytearray()
        self.used = {'KHR_mesh_quantization'}
        self.mats, self.joints, self.world, self.images = {}, {}, {}, {}
        lo, hi = np.array(lo, float), np.array(hi, float)
        self.off, self.scale = (lo + hi) / 2, float((hi - lo).max() / 2 / 32767)      # shared by all skinned meshes
        self.skin = None
        self.rest = {}                                        # shape keys that are partly on when nothing plays
        self.stats = []

    # raw data
    def view(self, data, stride=None, target=None):
        self.bin += b'\0' * (-len(self.bin) % 4)
        v = dict(buffer=0, byteOffset=len(self.bin), byteLength=len(data))
        if stride:
            v['byteStride'] = stride
        if target:
            v['target'] = target
        self.bin += data
        self.j['bufferViews'].append(v)
        return len(self.j['bufferViews']) - 1

    def accessor(self, a, kind, comp, normalized=False, target=None, bounds=False):
        a = np.asarray(a, KIND[comp]).reshape(-1, WIDTH[kind])
        size = a.itemsize * a.shape[1]
        stride = None
        data = a
        if target == 34962 and size % 4:                      # attributes start on four-byte steps
            pad = (4 - size % 4) // a.itemsize
            data = np.c_[a, np.zeros((len(a), pad), a.dtype)]
            stride = data.itemsize * data.shape[1]
        elif target == 34962:
            stride = size
        d = dict(bufferView=self.view(data.tobytes(), stride, target), componentType=comp, count=len(a), type=kind)
        if normalized:
            d['normalized'] = True
        if bounds:
            d['min'], d['max'] = a.min(0).tolist(), a.max(0).tolist()
        self.j['accessors'].append(d)
        return len(self.j['accessors']) - 1

    # looks
    def image(self, name, data, mime='image/png'):
        if name not in self.images:
            self.j.setdefault('images', []).append(dict(name=name, mimeType=mime, bufferView=self.view(data)))
            if not self.j.get('samplers'):
                self.j['samplers'] = [dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)]
            t = dict(sampler=0, source=len(self.j['images']) - 1)
            if mime == 'image/webp':
                self.used.add('EXT_texture_webp')
                t = dict(sampler=0, extensions=dict(EXT_texture_webp=dict(source=len(self.j['images']) - 1)))
            self.j.setdefault('textures', []).append(t)
            self.images[name] = len(self.j['textures']) - 1
        return self.images[name]

    def material(self, name, color=(1, 1, 1), rough=.6, metal=0., image=None, normal=None, normal_scale=1., cut=None, double=False, glow=None, alpha=None, rough_map=None, shine=None):
        """rough_map: picture whose green channel scales the roughness. shine below 1 weakens reflections, for black hair and cloth."""
        m = dict(name=name, pbrMetallicRoughness=dict(baseColorFactor=[*map(float, color), 1. if alpha is None else alpha], roughnessFactor=rough, metallicFactor=metal))
        if image is not None:
            m['pbrMetallicRoughness']['baseColorTexture'] = dict(index=image)
        if normal is not None:
            m['normalTexture'] = dict(index=normal, scale=normal_scale)
        if rough_map is not None:
            m['pbrMetallicRoughness']['metallicRoughnessTexture'] = dict(index=rough_map)
        if shine is not None:
            m['extensions'] = dict(KHR_materials_specular=dict(specularFactor=shine))
            self.used.add('KHR_materials_specular')
        if cut is not None:
            m['alphaMode'], m['alphaCutoff'] = 'MASK', cut
        if alpha is not None:
            m['alphaMode'] = 'BLEND'
        if double:
            m['doubleSided'] = True
        if glow is not None:
            m['emissiveFactor'] = [*map(float, glow)]
        self.j['materials'].append(m)
        self.mats[name] = len(self.j['materials']) - 1

    # bones
    def joint(self, name, parent, at):
        """A bone with no rotation of its own at rest, so clips turn it around the world axes."""
        at = np.asarray(at, float)
        rel = at - (self.world[parent] if parent else 0)
        self.j['nodes'].append(dict(name=name, translation=(rel * CM).round(6).tolist()))
        i = len(self.j['nodes']) - 1
        self.joints[name], self.world[name] = i, at
        if parent:
            self.j['nodes'][self.joints[parent]].setdefault('children', []).append(i)
        else:
            self.j['scenes'][0]['nodes'].append(i)
        return i

    def bind(self):
        if self.skin is None:
            ibm = []
            for n in self.joints:
                m = np.eye(4)
                m[0, 0] = m[1, 1] = m[2, 2] = self.scale * CM
                m[:3, 3] = (self.off - self.world[n]) * CM
                ibm.append(m.T.ravel())
            self.j['skins'] = [dict(inverseBindMatrices=self.accessor(np.array(ibm), 'MAT4', FLOAT), joints=list(self.joints.values()))]
            self.skin = 0
        return self.skin

    # geometry
    def add(self, name, p, faces, mat, uv=None, uvs=None, color=None, weights=None, joint=None, morphs=None, normal=None, live=False, extras=None):
        """weights: list of (joint name, weight per point). joint: hang the whole mesh on one bone instead.
        live: the given normals follow the shape keys (without it they stay as they are)."""
        p = np.asarray(p, float)
        tri = fan(faces)
        n = point_normals(p, tri) if normal is None else np.asarray(normal, float)
        moved = {k: np.asarray(d, float) for k, d in (morphs or {}).items()}
        still = point_normals(p, tri) if moved else None
        turned = {k: point_normals(p + d, tri) - still if normal is None or live else np.zeros_like(p) for k, d in moved.items()}
        if uvs is not None:
            take, faces, uv = split(faces, uvs)
            tri = fan(faces)
        else:
            take = np.unique(tri)
            back = np.zeros(len(p), int)
            back[take] = np.arange(len(take))
            tri = back[tri]
            uv = None if uv is None else np.asarray(uv, float)[take]
        q, n = p[take], n[take]
        node = dict(name=name)
        if joint:
            lo, hi = q.min(0), q.max(0)
            off, scale = (lo + hi) / 2, max(float((hi - lo).max() / 2 / 32767), 1e-7)
            node['translation'] = ((off - self.world[joint]) * CM).round(7).tolist()
            node['scale'] = [scale * CM] * 3
        else:
            off, scale = self.off, self.scale
            node['skin'] = self.bind()
        attr = dict(POSITION=self.accessor(np.clip(np.round((q - off) / scale), -32767, 32767), 'VEC3', I16, target=34962, bounds=True),
                    NORMAL=self.accessor(np.round(n * 127), 'VEC3', I8, True, 34962))
        if uv is not None:
            top = np.c_[uv[:, 0], 1 - uv[:, 1]]                        # glTF counts from the top of the picture
            attr['TEXCOORD_0'] = self.accessor(np.round(np.clip(top, 0, 1) * 65535), 'VEC2', U16, True, 34962)
        if color is not None:
            c = np.clip(np.asarray(color, float)[take], 0, 1)          # a fourth column means see-through
            attr['COLOR_0'] = self.accessor(np.round(c * 255), 'VEC%d' % c.shape[1], U8, True, 34962)
        if not joint:
            order = list(self.joints)
            W = np.stack([np.asarray(w, float) for _, w in weights], 1)[take]
            idx = np.array([order.index(k) for k, _ in weights])
            top = np.argsort(-W, 1)[:, :4]
            w = np.take_along_axis(W, top, 1)
            if w.shape[1] < 4:
                w, top = np.pad(w, ((0, 0), (0, 4 - w.shape[1]))), np.pad(top, ((0, 0), (0, 4 - top.shape[1])))
            w = w / np.maximum(w.sum(1, keepdims=True), 1e-9)
            b = np.round(w * 255).astype(int)
            b[:, 0] += 255 - b.sum(1)
            attr['JOINTS_0'] = self.accessor(np.where(b > 0, idx[top], 0), 'VEC4', U8, target=34962)
            attr['WEIGHTS_0'] = self.accessor(b, 'VEC4', U8, True, 34962)
        prim = dict(attributes=attr, indices=self.accessor(tri.ravel(), 'SCALAR', U16 if len(q) < 65535 else U32, target=34963), material=self.mats[mat])
        mesh = dict(name=name, primitives=[prim])
        if moved:
            prim['targets'] = []
            for k, d in moved.items():
                prim['targets'].append(dict(POSITION=self.accessor(np.round(d[take] / scale), 'VEC3', I16, target=34962, bounds=True),
                                            NORMAL=self.accessor(np.clip(np.round(turned[k][take] * 127), -127, 127), 'VEC3', I8, True, 34962)))
            mesh['weights'] = [float(self.rest.get(k, 0)) for k in moved]
            mesh['extras'] = dict(targetNames=list(moved))
        self.j['meshes'].append(mesh)
        node['mesh'] = len(self.j['meshes']) - 1
        if extras:
            node['extras'] = extras
        self.j['nodes'].append(node)
        i = len(self.j['nodes']) - 1
        if joint:
            self.j['nodes'][self.joints[joint]].setdefault('children', []).append(i)
        else:
            self.j['scenes'][0]['nodes'].append(i)
        self.stats.append((name, len(q), len(tri)))
        return i

    def clip(self, name, times, turns, moves=None):
        """turns: {joint: quaternions (frames, 4)}, moves: {joint: positions in cm (frames, 3)}."""
        a = dict(name=name, channels=[], samplers=[])
        tc = {}

        def when(t):
            key = tuple(np.round(t, 5))
            if key not in tc:
                tc[key] = self.accessor(np.array(t), 'SCALAR', FLOAT, bounds=True)
            return tc[key]
        for k, q in turns.items():
            q = np.asarray(q, float)
            t = times
            if np.abs(q - q[0]).max() < 1e-5:
                q, t = q[:1], times[:1]
            a['samplers'].append(dict(input=when(t), output=self.accessor(np.round(np.clip(q, -1, 1) * 32767), 'VEC4', I16, True), interpolation='LINEAR'))
            a['channels'].append(dict(sampler=len(a['samplers']) - 1, target=dict(node=self.joints[k], path='rotation')))
        for k, v in (moves or {}).items():
            node = self.j['nodes'][self.joints[k]]
            a['samplers'].append(dict(input=when(times), output=self.accessor(np.asarray(v, float) * CM + node['translation'], 'VEC3', FLOAT), interpolation='LINEAR'))
            a['channels'].append(dict(sampler=len(a['samplers']) - 1, target=dict(node=self.joints[k], path='translation')))
        self.j.setdefault('animations', []).append(a)

    def blink(self, times, amount):
        """The blink is the one clip that moves the face; everything else about the face is up to the page."""
        a = dict(name='blink', channels=[], samplers=[])
        when = self.accessor(np.array(times, float), 'SCALAR', FLOAT, bounds=True)
        for i, node in enumerate(self.j['nodes']):
            mesh = self.j['meshes'][node['mesh']] if 'mesh' in node else {}
            names = mesh.get('extras', {}).get('targetNames', [])
            if 'blinkL' in names:
                v = [[b if k.startswith('blink') else r for k, r in zip(names, mesh['weights'])] for b in amount]
                a['samplers'].append(dict(input=when, output=self.accessor(np.ravel(v).astype(float), 'SCALAR', FLOAT), interpolation='LINEAR'))
                a['channels'].append(dict(sampler=len(a['samplers']) - 1, target=dict(node=i, path='weights')))
        self.j.setdefault('animations', []).append(a)

    def save(self, path):
        self.bin += b'\0' * (-len(self.bin) % 4)
        self.j['buffers'][0] = dict(byteLength=len(self.bin))
        self.j['extensionsUsed'] = sorted(self.used)
        self.j['extensionsRequired'] = sorted(self.used - {'KHR_materials_specular'})
        js = json.dumps(self.j, separators=(',', ':')).encode()
        js += b' ' * (-len(js) % 4)
        with open(path, 'wb') as f:
            f.write(struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(self.bin)))
            f.write(struct.pack('<II', len(js), 0x4E4F534A) + js)
            f.write(struct.pack('<II', len(self.bin), 0x004E4942) + self.bin)
        return 28 + len(js) + len(self.bin)
