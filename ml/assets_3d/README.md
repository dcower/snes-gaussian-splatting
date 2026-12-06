# External 3D Mesh Sources (Not Checked In)

Third-party character `.glb` meshes are intentionally **not** stored in this repository. To reproduce the Mario and Link 3D Gaussian Splatting training datasets locally, fetch the upstream public meshes with the commands below and verify their SHA-256 checksums.

## 1. Mario (`ml/assets_3d/mario/`)
Source: [`fchapoulliep/mariodex3d`](https://github.com/fchapoulliep/mariodex3d) (details & normalization in [`mario/SOURCES.md`](mario/SOURCES.md))

```bash
mkdir -p ml/assets_3d/mario
curl -L -o ml/assets_3d/mario/mario.glb \
  "https://raw.githubusercontent.com/fchapoulliep/mariodex3d/main/public/models/Mario%20(High%20Poly)/Mario%20(High%20Poly).glb"
echo "cadccb09012d278f75a1b788aa04b3713840eb998cadbb6d8e0c89855c3dc482  ml/assets_3d/mario/mario.glb" | shasum -a 256 -c -
```

Then train & export the SNES SuperFX Mario splats:
```bash
uv run --with torch --with numpy --with pillow --with trimesh --with moderngl --with scipy python ml/mario/train_mario.py
```

## 2. Link (`ml/assets_3d/link/`)
Source: [`yaphi1/botw-link-demo-yb`](https://github.com/yaphi1/botw-link-demo-yb) (details & normalization in [`link/SOURCES.md`](link/SOURCES.md))

```bash
mkdir -p ml/assets_3d/link
curl -L -o ml/assets_3d/link/link_sword_and_shield.glb \
  "https://raw.githubusercontent.com/yaphi1/botw-link-demo-yb/main/public/3d_assets/link_sword_and_shield.glb"
curl -L -o ml/assets_3d/link/sword_and_shield_idle_plain.glb \
  "https://raw.githubusercontent.com/yaphi1/botw-link-demo-yb/main/public/3d_assets/animations/sword_and_shield_idle_plain.glb"
shasum -a 256 -c <<'SHAS'
419e99634bdf6729baa501494bbca91786e05f384493b353d120f16070b9e633  ml/assets_3d/link/link_sword_and_shield.glb
424ab2cdc8488ccc5f70a64f6a40a49f680987d683b568e94c575b71600e7175  ml/assets_3d/link/sword_and_shield_idle_plain.glb
SHAS
```

Then train & export the SNES SuperFX Link splats:
```bash
uv run --with torch --with numpy --with pillow --with trimesh --with moderngl --with scipy python ml/link/train_link.py
```
