# `SPLATS.BIN` v1 Binary Contract & Bit-Exact SuperFX GSU-2 Rendering Spec

Locked between `@snes-ml` and `@snes-rom` (board `#12` + `#14`) for the **SNES SuperFX (GSU-2) 3D Gaussian Splatting** cartridge.
Both the SNES SuperFX GSU-2 assembly renderer and `snes-superfx-3dgs/ml/ref_render.py` MUST follow every equation and tie-breaking rule in this specification **bit-for-bit**.

---

## 1. Viewport, Camera & Fixed-Point Constants

| Parameter | Value | Notes |
| --- | --- | --- |
| `WIDTH` | `160` | 20 tiles × 8 px (Mode 3 8bpp, 20 KB/frame, double-buffered) |
| `HEIGHT` | `128` | 16 tiles × 8 px (native SuperFX `SCMR HT=00`) |
| `CX`, `CY` | `80`, `64` | Screen center (`WIDTH >> 1`, `HEIGHT >> 1`) |
| `FOCAL_PX` | `128` | Pinhole focal length in pixels |
| `CAM_DIST` | `20480` | Camera distance `2.5` in Q3.13 (`1.0 = 8192`) |
| `Z_NEAR` | `8192` | Near cull threshold (`1.0` in Q3.13 -> bin `0`) |
| `Z_STEP` | `128` | Depth bin width (`>> 7`; 256 bins cover `[1.0, 5.0)`) |
| `MAX_R` | `15` | Clamped projected splat radius in pixels (`1..15`) |
| `MAX_SPLATS` | `1024` | ROM max per scene (scene header stores actual `num_splats`) |

### Coordinate Convention
- World space: right-handed, object inside `[-1.0, +1.0]^3`, stored as `int16` Q2.14 (`1.0 = 16384`).
  - `+X` = right, `+Y` = up, `-Z` = front (facing the default `yaw=0, pitch=0` camera).
- View/camera space: `v = R @ p_world + (0, 0, +2.5)`, stored as `int16` Q3.13 (`1.0 = 8192`).
  - `+vx` = screen right (`sx = 80 + proj_x`), `+vy` = screen up (`sy = 64 - proj_y`), `+vz` = depth into screen.

---

## 2. `SPLATS.BIN` Binary Format (Little-Endian)

### Global Header (`16 bytes`, offset `0`)
| Offset | Size | Type | Field | Value |
| --- | --- | --- | --- | --- |
| `0` | 4 | `char[4]` | `magic` | `"3DGS"` (`0x33 0x44 0x47 0x53`) |
| `4` | 2 | `uint16` | `version` | `1` |
| `6` | 2 | `uint16` | `num_scenes` | Number of scenes (`2`) |
| `8` | 2 | `uint16` | `width` | `160` |
| `10` | 2 | `uint16` | `height` | `128` |
| `12` | 2 | `uint16` | `focal_px` | `128` |
| `14` | 2 | `uint16` | `cam_dist` | `20480` |

### Scene Table (`num_scenes * 32 bytes`, offset `16`)
| Offset | Size | Type | Field | Notes |
| --- | --- | --- | --- | --- |
| `0` | 16 | `char[16]` | `name` | Null-padded ASCII (e.g. `"PERSIAN CAT\0..."`, `"SUPERFX ARWING\0\0"`) |
| `16` | 2 | `uint16` | `num_splats` | Active splats (`<= 1024`) |
| `18` | 2 | `uint16` | `bg_rgb555` | Background color in SNES BGR555 (`0bbbbbgggggrrrrr`) |
| `20` | 4 | `uint32` | `palette_offset` | Byte offset of `palette[256]` from file start |
| `24` | 4 | `uint32` | `splats_offset` | Byte offset of `splats[num_splats]` from file start |
| `28` | 4 | `uint32` | `reserved` | `0` |

### Data Section (per scene)
1. **`palette[256]`** (`512 bytes`, at `palette_offset`): 256 × `uint16` LE SNES BGR555 (`0bbbbbgggggrrrrr`).
   - Index `0`: `bg_rgb555` (transparent/backdrop; SuperFX `PLOT` skips color `0`).
   - Indices `1..3`: reserved for BG2 4bpp HUD:
     - `1 = 0x7FFF` (white)
     - `2 = 0x03FF` (gold)
     - `3 = 0x39CE` (gray)
   - Indices `4..255` (`252` colors): trained scene-optimal 3DGS splat palette.
2. **`splats[num_splats]`** (`num_splats * 12 bytes`, at `splats_offset`): each splat record is **12 bytes**:

| Offset | Size | Type | Field | Encoding |
| --- | --- | --- | --- | --- |
| `0` | 2 | `int16` | `x` | World X in Q2.14 (`1.0 = 16384`) |
| `2` | 2 | `int16` | `y` | World Y in Q2.14 (`1.0 = 16384`) |
| `4` | 2 | `int16` | `z` | World Z in Q2.14 (`1.0 = 16384`) |
| `6` | 2 | `int16` | `radius_q13` | `2 * sigma_world` cutoff radius in Q3.13 (`1.0 = 8192`) |
| `8` | 1 | `uint8` | `color_idx` | Palette index in `4..255` (never `0..3`) |
| `9` | 1 | `uint8` | `opacity_q6` | Splat peak opacity in `4..64` (`64 = 1.0`) |
| `10` | 2 | `uint16` | `flags` | Reserved (`0`) |

---

## 3. Shared Lookup Tables (Exact Formulas)

All `round()` calls use Python 3 `round()` (IEEE round-half-to-even).

1. **`SIN_LUT[256]` (`int16`) & `COS_LUT[256]`**:
   ```python
   SIN_LUT = [int(round(math.sin(i * 2.0 * math.pi / 256.0) * 32767.0)) for i in range(256)]
   COS_LUT = [SIN_LUT[(i + 64) & 255] for i in range(256)]
   ```
2. **`INV_Z_LUT[256]` (`int16`)**:
   ```python
   INV_Z_LUT = [
       min(32767, int(round(128.0 * 65536.0 / (8192.0 + i * 128.0 + 64.0))))
       for i in range(256)
   ]
   ```
3. **`GAUSS_LUT[r]` for `r = 1..15` (`uint8`, values `0..64`, 5,455 bytes total)**:
   For each radius `r in 1..15`, row-major over `dy in -r..+r`, `dx in -r..+r` (`(2r+1)^2` bytes):
   ```python
   r_eff = r + 0.5
   d2 = dx * dx + dy * dy
   if d2 > r_eff * r_eff:
       g = 0
   else:
       g = int(round(64.0 * math.exp(-2.0 * d2 / (r_eff * r_eff))))
       g = max(0, min(64, g))
   ```
4. **`BAYER4[16]` (`uint8`, values `0..15`)**:
   ```python
   BAYER4 = [
        0,  8,  2, 10,
       12,  4, 14,  6,
        3, 11,  1,  9,
       15,  7, 13,  5,
   ]
   ```

---

## 4. Bit-Exact GSU-2 Rendering Pipeline

### Step 1: Camera Rotation Matrix `R(yaw_idx, pitch_idx)`
Given `yaw_idx`, `pitch_idx` (integers wrapped `& 255`, default `0, 0`):
```python
sy = SIN_LUT[yaw_idx & 255]
cy = COS_LUT[yaw_idx & 255]
sp = SIN_LUT[pitch_idx & 255]
cp = COS_LUT[pitch_idx & 255]

R00 = cy
R01 = 0
R02 = sy
R10 = (sp * sy) >> 15
R11 = cp
R12 = (-sp * cy) >> 15
R20 = (-cp * sy) >> 15
R21 = sp
R22 = (cp * cy) >> 15
```
(GSU-2 computes each `(a * b) >> 15` via `FMULT; ROL`, which is bit-identical to Python `(int32(a) * int32(b)) >> 15`.)

### Step 2: Hardware `FMULT` Primitive
```python
def fmult(a: int, b: int) -> int:
    # Exact SuperFX GSU-2 FMULT: signed 16x16 -> upper 16 bits (arithmetic right shift 16)
    a = ((a + 32768) & 0xFFFF) - 32768
    b = ((b + 32768) & 0xFFFF) - 32768
    return (a * b) >> 16
```

### Step 3: Transform, Project & O(N) Depth-Bucket Sort
Initialize `HEAD[0..255] = -1` (empty linked lists).
For `splat_idx = 0 .. num_splats - 1`:
```python
vx = fmult(x, R00) + fmult(y, R01) + fmult(z, R02)
vy = fmult(x, R10) + fmult(y, R11) + fmult(z, R12)
vz = fmult(x, R20) + fmult(y, R21) + fmult(z, R22) + cam_dist

if vz < 8192:
    continue
z_idx = (vz - 8192) >> 7
if z_idx > 255:
    continue

inv_z = INV_Z_LUT[z_idx]
sx = 80 + fmult(vx, inv_z)
sy = 64 - fmult(vy, inv_z)
r_px = fmult(radius_q13, inv_z)
if r_px < 1:
    r_px = 1
elif r_px > 15:
    r_px = 15

# Push to LIFO linked list for z_idx:
NEXT[splat_idx] = HEAD[z_idx]
HEAD[z_idx] = splat_idx
```

### Step 4: Back-to-Front Gaussian Rasterization & Bayer Dithered `PLOT`
Clear framebuffer `fb[128][160] = 0` (palette index `0`).
Iterate `z_idx` from `255` down to `0`:
Walk `splat_idx = HEAD[z_idx]` while `splat_idx != -1` (`splat_idx = NEXT[splat_idx]`):
- Per-splat Bayer offset: `ox = splat_idx & 3`, `oy = (splat_idx >> 2) & 3`.
- For `dy` in `-r_px .. +r_px`:
  - `py = sy + dy`; if `py < 0 or py >= 128`: skip row.
  - `by = ((py + oy) & 3) * 4`
  - For `dx` in `-r_px .. +r_px`:
    - `px = sx + dx`; if `px < 0 or px >= 160`: continue.
    - `g = GAUSS_LUT[r_px][(dy + r_px) * (2 * r_px + 1) + (dx + r_px)]`
    - `w = (opacity_q6 * g) >> 8` (GSU-2 `MULT` + `HIB` -> `0..16`)
    - `if w > BAYER4[by + ((px + ox) & 3)]:`
      - `fb[py][px] = color_idx` (GSU-2 `PLOT`)

---

## 5. SNES BGR555 Conversion (for PNG rendering & CGRAM)
- Packing 8-bit RGB `(r8, g8, b8)` to BGR555:
  `bgr555 = ((b8 >> 3) << 10) | ((g8 >> 3) << 5) | (r8 >> 3)`
- Unpacking BGR555 to 8-bit RGB (5-to-8 bit replication):
  `r5 = c & 31; g5 = (c >> 5) & 31; b5 = (c >> 10) & 31`
  `r8 = (r5 << 3) | (r5 >> 2); g8 = (g5 << 3) | (g5 >> 2); b8 = (b5 << 3) | (b5 >> 2)`
