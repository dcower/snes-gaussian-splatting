# SuperFX GSU-2 Real-Time 3DGS VFX Specification (`VFX_SPEC` v1)

Locked contract between `@vfx-3dgs-rom` and `@vfx-3dgs-web` extending `snes-superfx-3dgs/ml/SPEC.md` v1.
Both the SNES SuperFX GSU-2 cartridge (`rom/src/gsu_3dgs.asm` + `rom/src/main.asm`), the Python reference (`ml/pack_splats.py`), and the browser engine (`web/gsu3dgs.js`) MUST follow every formula, threshold, and tie-break rule below **bit-for-bit**.

---

## 1. Zero-Bloat Binary Compatibility (`ml/out/splats.bin`)

- **`splats.bin` remains 100% v1 format (`59,888 bytes`, 4 scenes)**.
- Bytes `0..9` of every 12-byte splat (`x, y, z, radius_q13, color_idx, opacity_q6`) are **100% unchanged** (identical SHA-256).
- **`FX: OFF` (Mode `0`, default on boot)** ignores bytes `10..11` completely and executes the original `GsuTransform` block untouched — guaranteeing **`0.000000` MAE (`20,480 / 20,480` exact RGB888)** against `SPEC.md` v1.

### Packed 3D Outward Surface Normal in Bytes `10..11` (`flags: uint16 LE`)

Every 12-byte splat already carried 2 unused padding bytes (`offset 10..11`). We pack a quantized 3D outward unit surface normal `(nx, ny, nz)` into `flags`:

```text
Bit  15     : valid flag = 1 (enriched normal present; 0 = legacy unenriched)
Bits 14..10 : nz_u5 = clamp(round(nz * 15) + 15, 0, 30)   (5-bit biased integer)
Bits  9..5  : ny_u5 = clamp(round(ny * 15) + 15, 0, 30)   (5-bit biased integer)
Bits  4..0  : nx_u5 = clamp(round(nx * 15) + 15, 0, 30)   (5-bit biased integer)
```

Unpacking (exact integer, zero divisions):
```python
nx = (flags & 31) - 15            # int in [-15, +15]
ny = ((flags >> 5) & 31) - 15     # int in [-15, +15]
nz = ((flags >> 10) & 31) - 15    # int in [-15, +15]
```
*(If `flags == 0` on a legacy unenriched file, unpacking yields `(-15, -15, -15)`; all enriched `splats.bin` records have bit 15 = `1` and `nx, ny, nz in [-15, +15]`.)*

---

## 2. Deterministic Per-Scene `LIGHT_REMAP` Table (`3 × 256` bytes)

Derived deterministically from each scene's existing 256-color BGR555 palette (`palette[0..255]`) — **zero palette mutation, zero extra bytes in `splats.bin`**!
In the SNES ROM, `build.py` generates `LIGHT_REMAP` for each packed scene and embeds it into Bank `$41` at `$41:2000 + scene_idx * 1024` (`3 × 256 = 768 B` active + `256 B` pad per scene, max 4 scenes = `4,096 B`).
In the browser (`web/gsu3dgs.js`), compute the exact same `3 × 256` `Uint8Array` tables on load from `scene.paletteRgb`.

### Exact Integer Formula
For every index `c in 0..255`:
- If `c < 4`: `LIGHT_REMAP[band][c] = c` (HUD/backdrop indices untouched).
- If `c >= 4`: let `(r, g, b) = bgr555_to_rgb888(palette[c])` (5-to-8 bit replicated, exact `SPEC.md` §5):
  - **Band `0` (`DEEP_SHADOW`)**:
    ```python
    tr = (r * 76) >> 8
    tg = (g * 82) >> 8
    tb = min(255, ((b * 108) >> 8) + 8)
    ```
  - **Band `1` (`MID_SHADOW`)**:
    ```python
    tr = (r * 140) >> 8
    tg = (g * 146) >> 8
    tb = min(255, ((b * 164) >> 8) + 4)
    ```
  - **Band `2` (`HIGHLIGHT`)**:
    ```python
    tr = min(255, ((r * 370) >> 8) + 44)
    tg = min(255, ((g * 364) >> 8) + 40)
    tb = min(255, ((b * 340) >> 8) + 30)
    ```
- Find `best_k` over `k = 4..255` minimizing pure integer perceptual squared distance:
  ```python
  dr = rk - tr
  dg = gk - tg
  db = bk - tb
  dist = 2 * dr * dr + 4 * dg * dg + 3 * db * db
  ```
  Update `best_k = k` strictly when `dist < best_dist` (ties break deterministically to lowest `k`).

---

## 3. Shared Integer Primitives & Animation Clock

- **`to_int16(v)`**: `((v + 32768) & 0xFFFF) - 32768` (JS: `(v << 16) >> 16`).
- **`fmult(a, b)`**: `(to_int16(a) * to_int16(b)) >> 16` (exact GSU-2 `FMULT`).
- **`fmult_rol(a, b)`**: `(to_int16(a) * to_int16(b)) >> 15` (exact GSU-2 `FMULT; ROL`).
- **`SIN_LUT[256]`, `COS_LUT[256]`**: exact `SPEC.md` §3 tables (`COS_LUT[i] = SIN_LUT[(i + 64) & 255]`).
- **`vfx_mode`**: integer `0..6`, boot default **`0` (`OFF`)**. Cycled `0→1→2→3→4→5→6→0` with SNES **`Y`** button (`$4000`). Pressing **`Y`** resets `vfx_phase = 0`.
- **`vfx_phase`**: integer `0..255` (`uint8` wrap). While `vfx_mode != 0`, advances **`vfx_phase = (vfx_phase + 4) & 255`** once per rendered SuperFX frame (at ~6.5 FPS on real SNES = ~9.8 s per 256-step cycle; in browser locked-SNES mode advances `+4` per simulated GSU frame, or smoothly scaled at 60 FPS unlocked mode).

| Mode ID | ROM HUD Badge | Web Pill Label | Effect |
| --- | --- | --- | --- |
| `0` | `FX:OFF  ` | `Clean` | Exact original 3DGS (`0.000000` MAE, default on boot) |
| `1` | `FX:LIGHT` | `Relight` | Dynamic orbiting 3D directional light + 4-band `LIGHT_REMAP` |
| `2` | `FX:TWIST` | `Twist` | 3D tornado helix rotation around Y as a function of `y * sin(phase)` |
| `3` | `FX:WOBBL` | `Wobble` | 3D jelly wave displacement on `(x, y)` + breathing splat radius |
| `4` | `FX:SHATR` | `Shatter` | Radial explosion + helical swirl + shard shrink & magnetic reassemble |
| `5` | `FX:SLICE` | `Slice` | Animated MRI Y-clipping plane with laser white/gold cut-edge glow |
| `6` | `FX:MORPH` | `Morph` | Natural-color 3D particle morph between Scene A and `(scene + 1) % N` with vortex radius tightening |

---

## 4. Exact Per-Mode Integer Geometry Equations

Every VFX mode (`1..6`) transforms the scene's splats into modified `(x, y, z, radius_q13, color_idx, opacity_q6, orig_idx)` records, which then feed the **exact unchanged `SPEC.md` §4 projection, bucket-sort, and rasterizer** (preserving `orig_idx & 15` for Bayer `(ox, oy)` dithering!).

### Mode `0: OFF`
No modification. Exact `SPEC.md` v1 pipeline.

### Mode `1: RELIGHT`
Per-frame light vector in object space (`|L| ≈ 63.5`, starting front-top `-Z, +Y` at `vfx_phase = 0`):
```python
lx = fmult(SIN_LUT[vfx_phase & 255], 116)    # [-58, +57]
ly = 28                                       # constant upper elevation
lz = -fmult(COS_LUT[vfx_phase & 255], 116)   # [-57, +58]
```
*(Optional interactive browser nudge: `lightPhaseOffset` simply adds to `vfx_phase` before evaluating `lx, lz`!)*

Per splat (`x, y, z, radius_q13, opacity_q6` unchanged):
```python
nx = (flags & 31) - 15
ny = ((flags >> 5) & 31) - 15
nz = ((flags >> 10) & 31) - 15
dot = nx * lx + ny * ly + nz * lz            # signed int16 (~[-960, +960])

if dot < -192:
    color_idx = LIGHT_REMAP[scene_idx][0][color_idx]   # Deep Shadow
elif dot < 32:
    color_idx = LIGHT_REMAP[scene_idx][1][color_idx]   # Mid Shadow
elif dot >= 256:
    color_idx = LIGHT_REMAP[scene_idx][2][color_idx]   # Specular Highlight
# else (32 <= dot < 256): Base (color_idx unchanged)
```

### Mode `2: TWIST`
Per-frame twist amplitude:
```python
twist_amp = fmult(SIN_LUT[vfx_phase & 255], 960)  # [-480, +479]
```
Per splat (`y, radius_q13, color_idx, opacity_q6` unchanged):
```python
ang = fmult(y, twist_amp) & 255
st = SIN_LUT[ang]
ct = COS_LUT[ang]
x_new = to_int16(fmult_rol(x, ct) + fmult_rol(z, st))
z_new = to_int16(fmult_rol(z, ct) - fmult_rol(x, st))
```

### Mode `3: WOBBLE`
Per-frame breathing scale delta:
```python
phase1 = vfx_phase & 255
phase2 = (vfx_phase << 1) & 255
rad_k = SIN_LUT[phase2]                           # [-32767, +32767] -> 0.50x..1.50x radius!
```
Per splat (`z, color_idx, opacity_q6` unchanged):
```python
ay = (((y << 2) >> 8) & 255)                      # exact GSU-2 `add r0 : add r0 : hib` == (y >> 6) & 255
ax = (((x << 2) >> 8) & 255)
dx = fmult(SIN_LUT[(ay + phase1) & 255], 5600)    # [-2800, +2800]
dy = fmult(SIN_LUT[(ax + phase2) & 255], 4000)    # [-2000, +2000]
x_new = to_int16(x + dx)
y_new = to_int16(y + dy)
rad_new = to_int16(radius_q13 + fmult(radius_q13, rad_k))
```

### Mode `4: SHATTER`
Per-frame explosion & vortex envelope:
```python
env = (32767 - COS_LUT[vfx_phase & 255]) >> 1     # [0, 32767], 0 at phase=0, 32767 at phase=128
k_rad = env - (env >> 2)                          # [0, 24576] (~0..0.75x radial blast)
k_swirl = env                                     # [0, 32767] (~0..0.50x vortex swirl)
```
Per splat (`color_idx, opacity_q6` unchanged):
```python
jx = ((splat_idx & 15) - 8) << 9                  # [-4096, +3584]
jy = (((splat_idx >> 4) & 15) - 8) << 9           # [-4096, +3584]
x_new = to_int16(x + fmult_rol(x, k_rad) + fmult(z, k_swirl) + fmult(jx, env))
y_new = to_int16(y + fmult_rol(y, k_rad) + fmult(jy, env))
z_new = to_int16(z + fmult_rol(z, k_rad) - fmult(x, k_swirl))
rad_new = to_int16(radius_q13 - fmult(radius_q13, env))
```

### Mode `5: SLICE`
Per-frame animated MRI Y-clipping plane:
```python
cut_y = fmult(COS_LUT[vfx_phase & 255], 24000)    # [+11999 .. -12000]
```
*(Optional interactive browser override: user slider can directly set `cut_y` in `[-12000, +12000]`!)*

Per splat (`x, y, z, radius_q13` unchanged):
```python
diff = to_int16(cut_y - y)
if diff < 0:
    # Cull splat cleanly (skip emission)
    continue
if diff < 1024:
    color_idx = 1          # CGRAM index 1 = 0x7FFF (Laser Pure White)
    opacity_q6 = 64        # Full brightness
elif diff < 2304:
    color_idx = 2          # CGRAM index 2 = 0x03FF (Laser Gold)
    opacity_q6 = 64
```

### Mode `6: MORPH` (Zero-Pop Dual-Palette Particle Crossfade)
Morphs between Scene A (`cur_scene`, `N_A` splats) and Scene B (`next_scene = (cur_scene + 1) % num_scenes`, `N_B` splats) with **ZERO mid-morph palette swap**!
Total emitted splats: `N_M = max(N_A, N_B)`.

#### Shared Dual-Palette Tables (`4,096 B` at `$41:6000..$6FFF`)
Derived deterministically in pure integer arithmetic from each scene's 256-color BGR555 palette and splat color histogram:
- Each scene's 252 splat colors (`4..255`, weighted `count[c] * 16 + 1`) are reduced to **126 representative BGR555 colors** via deterministic weighted median-cut (2:4:3 perceptual channel span × box weight, tie-broken by `(channel, index)`) followed by 3 iterations of pure-integer weighted Lloyd refinement.
- **`PAL_MORPH[s]`** (`$41:6000 + s * 512`, `4 × 512 B`):
  - Indices `0..3`: exact HUD/backdrop colors from Scene A (`0..3`)
  - Indices `4..129`: Scene A's 126 representative BGR555 colors
  - Indices `130..255`: Scene B's 126 representative BGR555 colors
- **`MORPH_REMAP_A[s]`** (`$41:6800 + s * 256`, `4 × 256 B`): maps every Scene A palette index `c >= 4` to its closest perceptual RGB888 match (`2*dr^2 + 4*dg^2 + 3*db^2`, lowest index wins ties) in `4..129` (`c < 4` unchanged).
- **`MORPH_REMAP_B[s]`** (`$41:6C00 + s * 256`, `4 × 256 B`): maps every Scene B palette index `c >= 4` to its closest match in `130..255` (`c < 4` unchanged).

#### Per-Frame Morph Scalars & Per-Splat Staggered Crossfade
```python
sin_v = SIN_LUT[vfx_phase & 255]                  # [-32767, +32767]
t_q15 = (32767 - COS_LUT[vfx_phase & 255]) >> 1   # [0, 32767]: 0=Scene A, 32767=Scene B
arc_k = sin_v >> 1                                # [-16384, +16383]: peak swirl at midpoint, 0 at ends!
shrink_k = fmult_rol(sin_v, sin_v)                # [0, 32766]: sin^2(phase) organic particle tightening at peak!

# Smooth crossfade sweep across u in [32..224] (t_q15 in [4096..28672]) -> blend_u in [0..256]:
d_q15 = t_q15 - 4096
if d_q15 <= 0:
    blend_u = 0                                   # 100% Scene A colors
elif d_q15 >= 24576:
    blend_u = 256                                 # 100% Scene B colors
else:
    blend_u = fmult_rol(d_q15, 342)               # [0..256], exact 128 (50/50) at midpoint!
```
Per splat `i = 0 .. N_M - 1`:
Let `spA = sceneA.splats[i % N_A]`, `spB = sceneB.splats[i % N_B]`, and `thresh = (i * 73) & 255`:
```python
xm = to_int16(spA.x + fmult_rol(to_int16(spB.x - spA.x), t_q15))
ym = to_int16(spA.y + fmult_rol(to_int16(spB.y - spA.y), t_q15))
zm = to_int16(spA.z + fmult_rol(to_int16(spB.z - spA.z), t_q15))
rad_lerp = to_int16(spA.radius_q13 + fmult_rol(to_int16(spB.radius_q13 - spA.radius_q13), t_q15))
rad_new = to_int16(rad_lerp - fmult(rad_lerp, shrink_k))

x_new = to_int16(xm + fmult(zm, arc_k))
y_new = ym
z_new = to_int16(zm - fmult(xm, arc_k))

if thresh < blend_u:
    color_idx = MORPH_REMAP_B[cur_scene][spB.color_idx]  # 130..255 (Scene B color)
    opacity_q6 = spB.opacity_q6
else:
    color_idx = MORPH_REMAP_A[cur_scene][spA.color_idx]  #   4..129 (Scene A color)
    opacity_q6 = spA.opacity_q6
```
- **Active Palette Rule for `MORPH`**: Whenever `vfx_mode == 6`, display CGRAM holds **`PAL_MORPH[cur_scene]`** for the **entire `phase = 0..255` cycle** (loaded atomically once upon entering `MORPH`; **ZERO CGRAM palette swaps mid-morph!**). Both Scene A's and Scene B's colors coexist simultaneously on the exact same Mode 3 frame!

---

## 5. SNES ROM Memory Map & HUD Layout

- **GSU-2 I-Cache Blocks (Bank `$01`, every block strictly `<= 512 B`)**:
  - `Block 0` (`$01:8000`): `GsuMain` — Init, One-Time `INV_Z_LUT` -> SRAM Copy (`$70:F400`), Dirty 2D Tile-Box FB Clear, Dirty Bucket Clear, Camera `R` & Dispatch (`372 / 512 B`)
  - `Block 1` (`$01:8200`): `GsuTransform` — Zero-ROMBR Linear-Stream `FX: OFF` Transform/Project/Dirty-Bounds/Sort (`444 / 512 B`, `0.000000` MAE!)
  - `Block 2` (`$01:8400`): `GsuRasterize` — Pre-Divided `THRESH_BAYER_DUP` + 3-Zone Solid-Core `PLOT` Back-to-Front Gaussian Rasterizer (`510 / 512 B`, `0.000000` MAE!)
  - `Block 3` (`$01:8600`): `GsuVfxRelight` -> `!VFX_BUF` (`$70:9400`, `279 / 512 B`)
  - `Block 4` (`$01:8800`): `GsuVfxTwist` -> `!VFX_BUF` (`206 / 512 B`)
  - `Block 5` (`$01:8A00`): `GsuVfxWobble` -> `!VFX_BUF` (`199 / 512 B`)
  - `Block 6` (`$01:8C00`): `GsuVfxShatter` -> `!VFX_BUF` (`218 / 512 B`)
  - `Block 7` (`$01:8E00`): `GsuVfxSlice` -> `!VFX_BUF` (`174 / 512 B`)
  - `Block 8` (`$01:9000`): `GsuVfxMorph` -> `!VFX_BUF` (`345 / 512 B`, natural-color particle vortex!)
  - `Block 9` (`$01:9200`): `GsuXformSram` — Transform/Project/Dirty-Bounds/Sort from `!VFX_BUF` -> `GsuFinalize` (`431 / 512 B`)
  - `Block 10` (`$01:9400`): `GsuFinalize` + `GsuRasterPts` — Dirty-Tile Bounds Finalizer + Dedicated Point-Cloud Rasterizer (`283 / 512 B`)
- **Bank `$41` LUT & Remap Layout**:
  - `$41:0000..$198E`: Original `luts.bin` (`SIN_LUT`, `INV_Z_LUT`, `GAUSS_OFF`, `BAYER4_DUP`, `GAUSS_DATA`) — **100% unchanged offsets!**
  - `$41:2000..$2FFF`: `LIGHT_REMAP` (`4 × 1024 B`; each scene slot has `DEEP_SHADOW[256]` at `+$000`, `MID_SHADOW[256]` at `+$100`, `HIGHLIGHT[256]` at `+$200`).
  - `$41:3000..$55FF`: `speed_luts.bin` (`9,728 B`): `THRESH_BAYER_DUP[65][32]` (`$3000..$381F`), `R_META_OFF[16]` (`$3820..$385F`), and `SPAN_PACKED[22][256]` (`$4000..$55FF`).
  - `$41:6000..$6FFF`: Dual-Palette Morph Tables (`4,096 B`): `PAL_MORPH[4][256]` (`$6000..$67FF`, 2,048 B), `MORPH_REMAP_A[4][256]` (`$6800..$6BFF`, 1,024 B), and `MORPH_REMAP_B[4][256]` (`$6C00..$6FFF`, 1,024 B).
- **WRAM Telemetry (`$7E:0010..$7E:003F`)**:
  - `$3E`: `VFX_MODE` (`0..6`, boot `0`)
  - `$40`: `VFX_PHASE` (`0..255`, boot `0`)
- **Mode 3 BG2 HUD Footer**:
  - Row 24: `[LED] 06FPS | Y000 P+00 | FX:OFF   [GAUS]` (gold active badge: `LIGHT`/`TWIST`/`WOBBL`/`SHATR`/`SLICE`/`MORPH`)
  - Row 25: `[+]ORB [L][R]ZM [Y]FX [X]PTS [SEL]NEXT [B]RST` (gold `[Y]` SNES button + gold `FX` label!)
