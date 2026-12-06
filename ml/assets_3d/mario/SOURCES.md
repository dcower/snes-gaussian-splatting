# Mario 3D Mesh Asset Source & Normalization

## Source
- **File**: `mario.glb` (`6.4 MB`, 19 textured submeshes, 23,331 vertices, 33,100 triangles, full UV PBR textures up to 2048×1024)
- **Origin**: Public GitHub repository [`fchapoulliep/mariodex3d`](https://github.com/fchapoulliep/mariodex3d)
- **Direct Download URL**: `https://raw.githubusercontent.com/fchapoulliep/mariodex3d/main/public/models/Mario%20(High%20Poly)/Mario%20(High%20Poly).glb`
- **Character / Outfit**: Classic high-poly *Super Mario Odyssey* Mario — bright red cap with white circle & red "M" emblem, red shirt, royal-blue overalls with gold buttons, black mustache, expressive blue eyes, white gloves in waving pose, and brown boots.
- **Attribution**: Mario is a trademark/copyright of Nintendo; used strictly for non-commercial educational/research 3D Gaussian Splatting on retro SNES SuperFX hardware.

## Normalization (matching `snes-superfx-3dgs/ml/SPEC.md` v1)
- **Coordinate System**: Right-handed world space in `[-1.0, +1.0]^3` (`+X` right, `+Y` up, `-Z` front facing default `yaw=0, pitch=0` camera at `(0, 0, -2.5)`).
- **Transform Applied** (in `preview_mario.py` / `train_mario.py`):
  1. Apply full glTF scene graph node transforms.
  2. Euler rotation `Rx(-90°) -> Ry(180°)` (converts Blender `+Z`-up / `+Y`-front export into `+Y`-up / `-Z`-front).
  3. Center AABB at `(0, 0, 0)` and uniform-scale to height `1.78` (clamped so `max(|x|,|y|,|z|) <= 0.90`, well inside Q2.14 `[-1.0, +1.0]^3` and `Z_NEAR = 1.0`).
  4. Flip glTF V texture coordinate (`v' = 1 - v`) to match OpenGL image upload orientation.

## Previews
- `mario_preview_256.png`: 4-view (`front`, `3/4`, `side`, `back`) 256×256 textured studio render.
- `mario_preview_160x128.png`: 4-view (`front`, `3/4`, `side`, `back`) 160×128 SNES viewport preview (`FOCAL_PX=128`, `CAM_DIST=2.5`).
