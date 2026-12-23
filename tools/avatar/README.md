# Avatar

These scripts build `assets/avatar.glb`, the 3D avatar on the site. The site itself needs none of them: `assets/avatar.js` loads the model and moves it.

You need Blender 5 (for its Python and numpy), Node 22 and Microsoft Edge.

    blender -b --factory-startup -P tools/avatar/build.py -- WORK --tone medium
    node tools/avatar/pack.mjs WORK/avatar-medium.glb assets/avatar.glb

`WORK` is a folder outside git that holds the portrait and what was measured from it: `photo.png`, `face.json` (face landmarks) and `hair.npz` (hair mask and strand directions). Keep these out of the repository.

| File | Makes |
|---|---|
| `build.py` | runs every step and writes the model |
| `face.py`, `head.py`, `shapes.py` | head shape and expressions |
| `skin.py`, `fuzz.py`, `hair.py`, `eyes.py`, `ear.py`, `person.py` | skin, beard, hair, eyes, ears |
| `form.py`, `hands.py` | skeleton, body, hands |
| `cloth.py`, `outfits.py` | clothes, hats, desk and laptop; `WEAR` says what is shown together |
| `motion.py` | animations (`build.py -- WORK --motion` checks them) |
| `glb.py`, `pack.mjs` | model file and compression |

Clips in the model: `idle`, `blink`, `wave`, `talk`, `pointL`, `pointR`, `walk`, `type`, `celebrate`, `invite`. All but `blink` move only the body. The page moves the mouth with the shape keys.

`pack.mjs` loads the meshoptimizer library from a CDN. The model stays on your computer.
