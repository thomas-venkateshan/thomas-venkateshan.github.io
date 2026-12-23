"""Builds the avatar. Blender runs this file because it brings Python, numpy and image files; nothing else is needed.

    blender -b --factory-startup -P tools/avatar/build.py -- WORK [options]

WORK is a folder outside git with the photo and what was measured from it: photo.png, face.json and hair.npz.
Finished steps are kept in WORK/cache and only repeated when something they depend on has changed.

    --tone light|medium|deep    skin tone (the portrait is black and white, so this is a choice)
    --step head|body            only fill that part of the cache, so both can run at the same time
    --out FILE                  where to write the model (default WORK/avatar-TONE.glb)
    --png                       lossless pictures instead of WebP
    --list                      print the size of every part

pack.mjs then compresses the model for the site."""
import hashlib
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import numpy as np
import ao
import eyes
import form
import fuzz
import glb
import hair
import hands
import head
import outfits
import person
import shapes
import skin
from meshlib import normals

HAIR = dict(hair=(24, 18, 16), strands=(45, 39, 37), iris=((92, 59, 36), (60, 37, 23), (18, 11, 9)))
TONES = dict(
    light=dict(skin=(204, 158, 124), rosy=(204, 138, 112), lips=(180, 121, 105), shade=(168, 116, 84), nail=(222, 178, 156)),
    medium=dict(skin=(178, 130, 100), rosy=(176, 112, 90), lips=(156, 104, 89), shade=(140, 92, 66), nail=(200, 152, 132)),
    deep=dict(skin=(146, 100, 73), rosy=(146, 86, 66), lips=(128, 80, 68), shade=(110, 70, 49), nail=(174, 126, 106)),
)
MEASURED = ('face.json',)
SHAPE = ('head.py', 'face.py', 'meshlib.py', 'form.py', 'shapes.py', 'eyes.py')
SURFACE = SHAPE + ('skin.py', 'fuzz.py', 'person.py', 'hair.py', 'ear.py', 'ao.py')
CLOTHES = SHAPE + ('hands.py', 'cloth.py', 'outfits.py')
FLAT = ('button', 'nails', 'laces', 'flaps', 'welt', 'buckle', 'placket')      # too small to cast a soft shadow


def linear(*c):
    return skin.linear(np.array(c) / 255.)


class Work:
    def __init__(self, folder):
        self.folder, self.start = folder, time.time()
        os.makedirs(self.path('cache'), exist_ok=True)

    def path(self, *names):
        return os.path.join(self.folder, *names)

    def say(self, *text):
        print('%5.1fs' % (time.time() - self.start), *text, flush=True)

    def keep(self, name, make, code, data=MEASURED, extra=''):
        """The result of make(), from the cache when neither the code, the measurements nor the settings have changed."""
        h = hashlib.sha1(extra.encode())
        for f in [os.path.join(HERE, c) for c in code] + [self.path(d) for d in data]:
            h.update(open(f, 'rb').read())
        file = self.path('cache', '%s.%s.pkl' % (name, h.hexdigest()[:12]))
        if os.path.exists(file):
            return pickle.load(open(file, 'rb'))
        value = make()
        for old in os.listdir(self.path('cache')):
            if old.startswith(name + '.') and old.endswith('.pkl'):
                os.remove(self.path('cache', old))
        with open(file + '.part', 'wb') as f:
            pickle.dump(value, f)
        os.replace(file + '.part', file)
        self.say(name)
        return value


def the_shape(w):
    def make():
        H = shapes.relax(head.build(w.path('face.json')))
        deltas = shapes.build(H)
        return H, deltas, person.unwrap(H, deltas)
    return w.keep('shape', make, SHAPE + ('skin.py', 'person.py', 'fuzz.py'))


def the_head(w, tone):
    look = {**HAIR, **TONES[tone]}

    def make():
        H, deltas, B = the_shape(w)
        photo = w.path('photo.png')
        colour, D, rough = person.paint(H, B, *person.read_photo(B, photo), look)
        parts, _ = person.build(H, B, D, deltas, look, dict(np.load(w.path('hair.npz'))), skin.linear(skin.photo(photo).mean(2)))
        return dict(parts=parts, colour=colour.astype(np.float32), rough=rough.astype(np.float32), eye=H['eye'], look=look)
    return w.keep('head-' + tone, make, SURFACE, MEASURED + ('hair.npz', 'photo.png'), repr(look))


def the_body(w, wear=('suit',)):
    def make():
        J = form.skeleton(the_shape(w)[0]['eye'])
        wrist = np.array(J['handL'][1])
        return dict(hands=hands.parts('L', wrist) + hands.parts('R', wrist), **{name: getattr(outfits, name)(J) for name in wear})
    return w.keep('body', make, CLOTHES, extra=repr(wear))


def materials(M, tex, tone):
    m, c = M.material, linear
    m('skin', rough=1., image=tex['skin'], rough_map=tex['rough'], shine=.8)
    m('mouth', c(60, 16, 15), 1.)
    m('eye', rough=.12, image=tex['eye'])
    m('shade', rough=1, alpha=1.)
    m('lash', c(18, 12, 11), .7, double=True)
    m('teeth', rough=.28)
    m('tongue', c(150, 72, 66), .45)
    m('tufts', rough=1., shine=.12, image=tex['tufts'], cut=.42, double=True)
    m('strands', rough=.58, shine=.5, image=tex['strands'], normal=tex['strandn'], cut=.42, double=True)
    m('hairbase', c(28, 23, 22), 1., shine=.1)
    m('nail', c(*TONES[tone]['nail']), .32, double=True)
    m('suit', c(50, 50, 53), .85, shine=.4, double=True)
    m('shirt', c(196, 194, 190), .75, double=True)
    m('pearl', c(214, 211, 204), .3)
    m('leather', c(30, 24, 22), .45)
    m('metal', c(190, 190, 195), .3, 1.)
    m('shoe', c(26, 22, 22), .32)
    m('sole', c(16, 14, 14), .8)
    m('laces', c(18, 16, 16), .8)
    m('button', c(24, 22, 22), .4)


def pictures(M, w, H, webp=True):
    """Every texture, painted here and stored inside the model."""
    rng = np.random.default_rng(11)
    out = {}
    os.makedirs(w.path('textures'), exist_ok=True)

    def add(name, a, data=False, quality=88):
        file = w.path('textures', name + ('.webp' if webp else '.png'))
        skin.image(name, a, file, data, quality)
        out[name] = M.image(name, open(file, 'rb').read(), 'image/webp' if webp else 'image/png')
    grey = lambda v: skin.srgb(np.repeat(v[..., None], 3, 2))
    add('skin', skin.srgb(H['colour']), quality=90)
    add('eye', eyes.texture(rng, H['look']['iris']))
    value, alpha, bump = hair.strand_texture(rng, 192, 768)
    add('strands', np.concatenate([grey(value / 1.5), alpha[..., None]], 2), quality=84)
    add('strandn', hair.normal_map(bump, 2.6), data=True, quality=86)
    value, alpha = fuzz.tuft_texture(rng)
    add('tufts', np.concatenate([grey(value / 1.25), alpha[..., None]], 2), quality=84)
    r = H['rough'][::2, ::2]
    add('rough', np.stack([np.ones_like(r), r, np.zeros_like(r)], -1), data=True, quality=80)
    return out


def assemble(w, tone, out, webp=True):
    H, body = the_head(w, tone), the_body(w)
    M = glb.Model()
    M.rest = dict(smile=.35)
    for name, (parent, at) in form.skeleton(H['eye']).items():
        M.joint(name, parent, at)
    materials(M, pictures(M, w, H, webp), tone)
    for q in H['parts']:
        q = dict(q)
        weights = person.neck_weights(q['p']) if q.pop('skin', None) else None
        q['p'] = q['p'] + form.EYES
        M.add(weights=weights, **q)
    above = [(q['p'] + form.EYES, q['faces']) for q in H['parts'] if q['name'] in ('face', 'hairbase', 'earL', 'earR')]
    for group, parts in body.items():
        solids = above + [(q['p'], q['faces']) for g in ('hands', group) for q in body[g] if not any(k in q['name'] for k in FLAT)] if group != 'hands' else above + [(q['p'], q['faces']) for q in body['suit'] if q['name'] in ('sleeve', 'cuff')]
        for q in parts:
            q = {k: v for k, v in q.items() if k not in ('local', 'seam')}
            a = ao.bake(q['p'], normals(q['p'], q['faces']), solids, count=28, reach=12.)
            if q['mat'] == 'skin':
                q['uv'], q['color'] = person.plain_uv(len(q['p'])), person.tint(a, H['look'])
            else:
                q['color'] = np.repeat((.28 + .72 * np.clip(a / .85, 0, 1) ** .9)[:, None], 3, 1)
            if group != 'hands':
                q['name'] = group + '_' + q['name']           # the site shows one outfit at a time by this prefix
            M.add(**q)
    size = M.save(out)
    w.say('%s: %.2f MB, %d triangles' % (os.path.basename(out), size / 1e6, sum(s[2] for s in M.stats)))
    return M


def main(args):
    folder = os.path.abspath(args[0])
    opt = lambda name, other=None: args[args.index(name) + 1] if name in args else other
    w, tone, step = Work(folder), opt('--tone', 'medium'), opt('--step')
    if step == 'head':
        the_head(w, tone)
    elif step == 'body':
        the_body(w)
    else:
        M = assemble(w, tone, os.path.abspath(opt('--out', w.path('avatar-%s.glb' % tone))), '--png' not in args)
        if '--list' in args:
            for s in M.stats:
                print('   %-20s points %6d  triangles %6d' % s)


main(sys.argv[sys.argv.index('--') + 1:])
