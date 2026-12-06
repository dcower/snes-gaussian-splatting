# Link 3D Model Sources & Attribution

## Downloaded Assets

| File | Size | SHA-256 | Source |
| --- | --- | --- | --- |
| `link_sword_and_shield.glb` | 1.9 MB | `419e99634bdf6729baa501494bbca91786e05f384493b353d120f16070b9e633` | [`yaphi1/botw-link-demo-yb`](https://raw.githubusercontent.com/yaphi1/botw-link-demo-yb/main/public/3d_assets/link_sword_and_shield.glb) |
| `sword_and_shield_idle_plain.glb` | 123 KB | `424ab2cdc8488ccc5f70a64f6a40a49f680987d683b568e94c575b71600e7175` | [`yaphi1/botw-link-demo-yb`](https://raw.githubusercontent.com/yaphi1/botw-link-demo-yb/main/public/3d_assets/animations/sword_and_shield_idle_plain.glb) |

## Model Details
- **Subject**: Classic Hero of the Wild **Link** wearing the iconic green tunic & pointed green Hero's cap, blonde hair, elf ears, brown leather belt/straps and boots, wielding the **Master Sword** in his left hand, the **Hylian Shield** (with blue field, silver border, gold Triforce, and crimson Hyrulean crest) in his right hand, and the blue-and-gold Master Sword scabbard across his back.
- **Mesh complexity**: 19 skinned sub-meshes, 16,591 vertices, 15,059 triangles, full embedded PBR UV textures (`Mt_Upper_005`, `Mt_Head_005`, `Mt_Hair_005`, `Mt_Face_001`, `Mt_Shield_030`, `Mt_Sword_070`, `Mt_Sword_070_Blade_001`, `Mt_Sheath_070_001`, etc.).
- **Source repository**: Publicly accessible GitHub repository [`yaphi1/botw-link-demo-yb`](https://github.com/yaphi1/botw-link-demo-yb) (downloaded directly without authentication/paywalls). Character likeness © Nintendo (used strictly for non-commercial retro-hardware ML research & educational demonstration).

## Pose & Coordinate Normalization (Matching `snes-superfx-3dgs/ml/SPEC.md` v1)
1. **Linear-Blend Skinning (LBS)**: Evaluated glTF 2.0 skeleton with `sword_and_shield_idle_plain.glb` animation at `t = 0.50 s` (195 matched bone channels) to place Link in a compact, heroic sword-and-shield battle stance.
2. **Orientation**: Rotated `+220°` around `+Y` so Link stands upright (`+Y` up, `+X` right) facing `-Z` (the default `yaw=0, pitch=0` SuperFX camera), presenting his face, pointed green cap, emerald tunic, Hylian Shield, and raised Master Sword cleanly at `yaw=0`.
3. **Bounding Normalization**: Centered at the 3D bounding-box midpoint and uniformly scaled to height `1.66` world units (clamped within `[-0.95, +0.95]^3`, fitting cleanly inside `SPEC.md` Q2.14 `[-1.0, +1.0]^3` with zero viewport clipping across all 64 orbit views).
4. **UV Sampling**: Standard glTF 2.0 top-left `(0, 0)` UV convention (`texture(u_tex, v_uv)` with top-row-first upload), verified visually in `link_preview_4view.png`.
