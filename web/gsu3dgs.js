/**
 * Bit-exact SuperFX GSU-2 (21.47 MHz) 3D Gaussian Splatting Engine in Pure ES6 JS.
 *
 * Implements snes-superfx-3dgs/ml/SPEC.md v1 & rom/src/gsu_3dgs.asm bit-for-bit:
 *   - 160x128 Mode 3 8bpp framebuffer
 *   - Exact GSU-2 FMULT (signed 16x16 >> 16), Q2.14 world coords, Q3.13 view coords
 *   - Exact IEEE round-half-to-even SIN_LUT[256], INV_Z_LUT[256], GAUSS_LUT[1..15]
 *   - O(N) 256-bucket LIFO depth radix sort
 *   - 4x4 Bayer ordered dithering with per-splat (ox, oy) + hardware PLOT
 *   - Mode 1: Authentic 2x2 Splat-Center Point Cloud (X button on SNES)
 *   - Optional 256x224 Mode 3 BG2 4bpp HUD compositor using real rom/out/hud_font.bin
 */

export const MAGIC = "3DGS";
export const VERSION = 1;
export const WIDTH = 160;
export const HEIGHT = 128;
export const CX = WIDTH >> 1;
export const CY = HEIGHT >> 1;
export const FOCAL_PX = 128;
export const DEFAULT_CAM_DIST = 20480; // 2.5 in Q3.13 (1.0 = 8192)
export const Z_NEAR = 8192;            // 1.0 in Q3.13
export const Z_STEP = 128;             // >> 7
export const MAX_R = 15;
export const MIN_CAM_DIST = 12288;     // 1.5 in Q3.13 (SNES L bumper limit)
export const MAX_CAM_DIST = 26624;     // 3.25 in Q3.13 (SNES R bumper limit)

export const BAYER4 = new Uint8Array([
   0,  8,  2, 10,
  12,  4, 14,  6,
   3, 11,  1,  9,
  15,  7, 13,  5,
]);

/** IEEE 754 round-half-to-even, matching Python 3 round(). */
export function roundHalfToEven(x) {
  const f = Math.floor(x);
  const diff = x - f;
  if (diff > 0.5) return f + 1;
  if (diff < 0.5) return f;
  return (f & 1) === 0 ? f : f + 1;
}

export function buildSinLut() {
  const lut = new Int16Array(256);
  for (let i = 0; i < 256; i++) {
    lut[i] = roundHalfToEven(Math.sin((i * 2.0 * Math.PI) / 256.0) * 32767.0);
  }
  return lut;
}

export function buildInvZLut(focalPx = FOCAL_PX) {
  const lut = new Int16Array(256);
  for (let i = 0; i < 256; i++) {
    const val = roundHalfToEven((focalPx * 65536.0) / (Z_NEAR + i * Z_STEP + 64.0));
    lut[i] = val > 32767 ? 32767 : val;
  }
  return lut;
}

export function buildGaussLuts() {
  const luts = [new Uint8Array(0)];
  for (let r = 1; r <= MAX_R; r++) {
    const rEff = r + 0.5;
    const rEff2 = rEff * rEff;
    const side = 2 * r + 1;
    const tbl = new Uint8Array(side * side);
    let p = 0;
    for (let dy = -r; dy <= r; dy++) {
      for (let dx = -r; dx <= r; dx++) {
        const d2 = dx * dx + dy * dy;
        let g = 0;
        if (d2 <= rEff2) {
          g = roundHalfToEven(64.0 * Math.exp((-2.0 * d2) / rEff2));
          if (g < 0) g = 0;
          else if (g > 64) g = 64;
        }
        tbl[p++] = g;
      }
    }
    luts.push(tbl);
  }
  return luts;
}

export const SIN_LUT = buildSinLut();
export const COS_LUT = new Int16Array(256);
for (let i = 0; i < 256; i++) {
  COS_LUT[i] = SIN_LUT[(i + 64) & 255];
}
export const INV_Z_LUT = buildInvZLut(FOCAL_PX);
export const GAUSS_LUTS = buildGaussLuts();

/** Exact SuperFX GSU-2 FMULT: (int16(a) * int16(b)) >> 16 (arithmetic right shift). */
export function fmult(a, b) {
  return ((((a << 16) >> 16) * ((b << 16) >> 16)) >> 16);
}

/** Exact GSU-2 FMULT;ROL camera rotation matrix R = Rx(pitch) @ Ry(yaw) in Q1.15. */
export function rotationMatrixQ15(yawIdx, pitchIdx) {
  const sy = SIN_LUT[yawIdx & 255];
  const cy = COS_LUT[yawIdx & 255];
  const sp = SIN_LUT[pitchIdx & 255];
  const cp = COS_LUT[pitchIdx & 255];

  return {
    r00: cy,
    r01: 0,
    r02: sy,
    r10: (sp * sy) >> 15,
    r11: cp,
    r12: (-sp * cy) >> 15,
    r20: (-cp * sy) >> 15,
    r21: sp,
    r22: (cp * cy) >> 15,
  };
}

/** Unpack SNES 15-bit BGR555 (0bbbbbgggggrrrrr) to [r8, g8, b8] using 5-to-8 bit replication. */
export function bgr555ToRgb888(c) {
  const r5 = c & 31;
  const g5 = (c >> 5) & 31;
  const b5 = (c >> 10) & 31;
  return [
    (r5 << 3) | (r5 >> 2),
    (g5 << 3) | (g5 >> 2),
    (b5 << 3) | (b5 >> 2),
  ];
}

export function bgr555ToHex(c) {
  const [r, g, b] = bgr555ToRgb888(c);
  return (
    "#" +
    r.toString(16).padStart(2, "0") +
    g.toString(16).padStart(2, "0") +
    b.toString(16).padStart(2, "0")
  ).toUpperCase();
}

/** Parse SPLATS.BIN v1 ArrayBuffer / Uint8Array into typed-array scene structs. */
export function parseSplatsBin(input) {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

  const magic = String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]);
  if (magic !== MAGIC) {
    throw new Error(`Invalid SPLATS.BIN magic: "${magic}"`);
  }
  const version = dv.getUint16(4, true);
  if (version !== VERSION) {
    throw new Error(`Unsupported SPLATS.BIN version: ${version}`);
  }
  const numScenes = dv.getUint16(6, true);
  const width = dv.getUint16(8, true);
  const height = dv.getUint16(10, true);
  const focalPx = dv.getUint16(12, true);
  const camDist = dv.getUint16(14, true);

  const scenes = [];
  for (let i = 0; i < numScenes; i++) {
    const off = 16 + i * 32;
    let name = "";
    for (let k = 0; k < 16; k++) {
      const ch = bytes[off + k];
      if (ch === 0) break;
      name += String.fromCharCode(ch);
    }
    const numSplats = dv.getUint16(off + 16, true);
    const bgRgb555 = dv.getUint16(off + 18, true);
    const palOff = dv.getUint32(off + 20, true);
    const splatsOff = dv.getUint32(off + 24, true);

    const palette555 = new Uint16Array(256);
    const paletteRgba = new Uint32Array(256); // little-endian ABGR for fast ImageData writes
    const paletteRgb = new Uint8Array(256 * 3);
    for (let c = 0; c < 256; c++) {
      const bgr = dv.getUint16(palOff + c * 2, true) & 0x7fff;
      palette555[c] = bgr;
      const [r, g, b] = bgr555ToRgb888(bgr);
      paletteRgb[c * 3] = r;
      paletteRgb[c * 3 + 1] = g;
      paletteRgb[c * 3 + 2] = b;
      paletteRgba[c] = (0xff << 24) | (b << 16) | (g << 8) | r;
    }

    // Structure-of-Arrays for hot-loop speed while keeping exact int16/uint8 types
    const xs = new Int16Array(numSplats);
    const ys = new Int16Array(numSplats);
    const zs = new Int16Array(numSplats);
    const radii = new Int16Array(numSplats);
    const colors = new Uint8Array(numSplats);
    const opacities = new Uint8Array(numSplats);

    for (let j = 0; j < numSplats; j++) {
      const so = splatsOff + j * 12;
      xs[j] = dv.getInt16(so, true);
      ys[j] = dv.getInt16(so + 2, true);
      zs[j] = dv.getInt16(so + 4, true);
      radii[j] = dv.getInt16(so + 6, true);
      colors[j] = bytes[so + 8];
      opacities[j] = bytes[so + 9];
    }

    scenes.push({
      index: i,
      name,
      numSplats,
      bgRgb555,
      palette555,
      paletteRgb,
      paletteRgba,
      xs,
      ys,
      zs,
      radii,
      colors,
      opacities,
    });
  }

  return { width, height, focalPx, camDist, byteLength: bytes.byteLength, scenes };
}

/** Reusable scratch buffers to keep 60 FPS unlocked mode allocation-free. */
export function createRenderScratch(maxSplats = 2048, width = WIDTH, height = HEIGHT) {
  return {
    head: new Int32Array(256),
    next: new Int32Array(maxSplats),
    projSx: new Int16Array(maxSplats),
    projSy: new Int16Array(maxSplats),
    projR: new Uint8Array(maxSplats),
    fb: new Uint8Array(width * height),
  };
}

/**
 * Bit-exact fixed-point SuperFX GSU-2 rasterizer.
 * Matches SPEC.md v1 + ref_render.py + gsu_3dgs.asm bit-for-bit.
 *
 * @param {object} scene Parsed scene from parseSplatsBin()
 * @param {object} [opts]
 * @param {number} [opts.yawIdx=0]      0..255
 * @param {number} [opts.pitchIdx=0]    signed int (-48..+48 or mod 256)
 * @param {number} [opts.camDist=20480] Q3.13 camera distance
 * @param {number} [opts.renderMode=0]  0 = Full Gaussian Blend (GAUS), 1 = 2x2 Point Cloud (PTS)
 * @param {number} [opts.width=160]
 * @param {number} [opts.height=128]
 * @param {number} [opts.focalPx=128]
 * @param {object} [opts.scratch]       Optional scratch buffers from createRenderScratch()
 * @returns {{ fb: Uint8Array, visibleSplats: number }}
 */
export function renderSceneIndices(scene, opts = {}) {
  const yawIdx = (opts.yawIdx ?? 0) | 0;
  const pitchIdx = (opts.pitchIdx ?? 0) | 0;
  const camDist = (opts.camDist ?? DEFAULT_CAM_DIST) | 0;
  const renderMode = (opts.renderMode ?? 0) | 0;
  const width = (opts.width ?? WIDTH) | 0;
  const height = (opts.height ?? HEIGHT) | 0;
  const focalPx = (opts.focalPx ?? FOCAL_PX) | 0;

  const { r00, r01, r02, r10, r11, r12, r20, r21, r22 } = rotationMatrixQ15(yawIdx, pitchIdx);
  const invZLut = focalPx === FOCAL_PX ? INV_Z_LUT : buildInvZLut(focalPx);
  const cx = width >> 1;
  const cy = height >> 1;

  const n = scene.numSplats;
  let scratch = opts.scratch;
  if (!scratch || scratch.next.length < n || scratch.fb.length !== width * height) {
    scratch = createRenderScratch(Math.max(n, 2048), width, height);
  }
  const { head, next, projSx, projSy, projR, fb } = scratch;
  head.fill(-1);
  fb.fill(0);

  const { xs, ys, zs, radii, colors, opacities } = scene;
  let visibleSplats = 0;

  // Step 3: Transform, Project & O(N) LIFO Depth-Bucket Sort
  for (let idx = 0; idx < n; idx++) {
    const x = xs[idx];
    const y = ys[idx];
    const z = zs[idx];

    const vx = ((x * r00) >> 16) + ((y * r01) >> 16) + ((z * r02) >> 16);
    const vy = ((x * r10) >> 16) + ((y * r11) >> 16) + ((z * r12) >> 16);
    const vz = ((x * r20) >> 16) + ((y * r21) >> 16) + ((z * r22) >> 16) + camDist;

    if (vz < Z_NEAR) continue;
    const zIdx = (vz - Z_NEAR) >> 7;
    if (zIdx > 255) continue;

    const iz = invZLut[zIdx];
    const sx = cx + ((((vx << 16) >> 16) * iz) >> 16);
    const sy = cy - ((((vy << 16) >> 16) * iz) >> 16);
    let rPx = (radii[idx] * iz) >> 16;
    if (rPx < 1) rPx = 1;
    else if (rPx > MAX_R) rPx = MAX_R;

    projSx[idx] = sx;
    projSy[idx] = sy;
    projR[idx] = rPx;

    next[idx] = head[zIdx];
    head[zIdx] = idx;

    // Count screen-visible splats (matching GSU-2 frustum cull count for telemetry)
    if (sx + rPx >= 0 && sx - rPx < width && sy + rPx >= 0 && sy - rPx < height) {
      visibleSplats++;
    }
  }

  // Step 4: Back-to-Front Rasterization (255 down to 0)
  if (renderMode === 1) {
    // Authentic SNES GSU-2 Point Cloud mode (gsu_3dgs.asm lines 450..461): 2x2 pixel splat center
    for (let zIdx = 255; zIdx >= 0; zIdx--) {
      let idx = head[zIdx];
      while (idx !== -1) {
        const sx = projSx[idx];
        const sy = projSy[idx];
        if (sx >= 0 && sx < width - 1 && sy >= 0 && sy < height - 1) {
          const cidx = colors[idx];
          const row0 = sy * width + sx;
          fb[row0] = cidx;
          fb[row0 + 1] = cidx;
          fb[row0 + width] = cidx;
          fb[row0 + width + 1] = cidx;
        }
        idx = next[idx];
      }
    }
    return { fb, visibleSplats };
  }

  // Full Gaussian Blend + 4x4 Bayer Ordered Dithering (bit-exact with SPEC.md)
  for (let zIdx = 255; zIdx >= 0; zIdx--) {
    let idx = head[zIdx];
    while (idx !== -1) {
      const sx = projSx[idx];
      const sy = projSy[idx];
      const rPx = projR[idx];
      const cidx = colors[idx];
      const op = opacities[idx];
      const ox = idx & 3;
      const oy = (idx >> 2) & 3;
      const lut = GAUSS_LUTS[rPx];
      const stride = (rPx << 1) + 1;

      const dyStart = sy - rPx < 0 ? -sy : -rPx;
      const dyEnd = sy + rPx >= height ? height - 1 - sy : rPx;
      const dxStart = sx - rPx < 0 ? -sx : -rPx;
      const dxEnd = sx + rPx >= width ? width - 1 - sx : rPx;

      for (let dy = dyStart; dy <= dyEnd; dy++) {
        const py = sy + dy;
        const by = ((py + oy) & 3) << 2;
        const lutRow = (dy + rPx) * stride + rPx;
        const fbRow = py * width;
        for (let dx = dxStart; dx <= dxEnd; dx++) {
          const g = lut[lutRow + dx];
          if (g === 0) continue;
          const w = (op * g) >> 8;
          const px = sx + dx;
          if (w > BAYER4[by + ((px + ox) & 3)]) {
            fb[fbRow + px] = cidx;
          }
        }
      }

      idx = next[idx];
    }
  }

  return { fb, visibleSplats };
}

/**
 * Decode SNES 4bpp HUD tiles from rom/out/hud_font.bin (136 tiles x 32 bytes = 4352 bytes).
 * Returns array of 136 Uint8Array(64) tiles with palette indices 0..3.
 */
export function parseHudFont(input) {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  const numTiles = (bytes.byteLength / 32) | 0;
  const tiles = new Array(numTiles);
  for (let t = 0; t < numTiles; t++) {
    const px = new Uint8Array(64);
    const base = t * 32;
    for (let y = 0; y < 8; y++) {
      const p0 = bytes[base + y * 2];
      const p1 = bytes[base + y * 2 + 1];
      const p2 = bytes[base + 16 + y * 2];
      const p3 = bytes[base + 16 + y * 2 + 1];
      const rowOff = y * 8;
      for (let x = 0; x < 8; x++) {
        const bit = 7 - x;
        const v =
          ((p0 >> bit) & 1) |
          (((p1 >> bit) & 1) << 1) |
          (((p2 >> bit) & 1) << 2) |
          (((p3 >> bit) & 1) << 3);
        px[rowOff + x] = v;
      }
    }
    tiles[t] = px;
  }
  return tiles;
}

/** Blit 160x128 uint8 index buffer to RGBA ImageData (Uint32Array view). */
export function blitViewportRgba(fb, paletteRgba, rgba32) {
  const len = fb.length;
  for (let i = 0; i < len; i++) {
    rgba32[i] = paletteRgba[fb[i]];
  }
}

/**
 * Compose full authentic 256x224 SNES Mode 3 screen:
 *   - Backdrop fill (palette[0])
 *   - BG1 8bpp 160x128 3DGS viewport centered at (48, 48) [cols 6..25, rows 6..21]
 *   - BG2 4bpp 1993 SUPER FX2 // 2026 RELICS HUD overlay using real hud_font.bin tiles
 */
export function composeMode3Screen(fb, scene, hudState, hudTiles, rgba32) {
  const pal = scene.paletteRgba;
  const bg = pal[0];
  rgba32.fill(bg);

  // Blit BG1 160x128 centered at (48, 48)
  for (let y = 0; y < HEIGHT; y++) {
    const srcRow = y * WIDTH;
    const dstRow = (y + 48) * 256 + 48;
    for (let x = 0; x < WIDTH; x++) {
      rgba32[dstRow + x] = pal[fb[srcRow + x]];
    }
  }

  if (!hudTiles || hudTiles.length < 136) return;

  const drawTile = (tileIdx, col, row) => {
    const tile = hudTiles[tileIdx];
    if (!tile) return;
    const x0 = col * 8;
    const y0 = row * 8;
    for (let ty = 0; ty < 8; ty++) {
      const dstRow = (y0 + ty) * 256 + x0;
      const tRow = ty * 8;
      for (let tx = 0; tx < 8; tx++) {
        const c = tile[tRow + tx];
        if (c !== 0) {
          rgba32[dstRow + tx] = pal[c];
        }
      }
    }
  };

  const drawStr = (str, col, row, gold = false) => {
    const base = gold ? 64 : 0;
    for (let i = 0; i < str.length; i++) {
      const code = str.charCodeAt(i);
      if (code >= 32 && code <= 95) {
        drawTile(base + (code - 32), col + i, row);
      }
    }
  };

  // Row 2: Gold banner
  drawStr("SUPER FX2 // 2026 RELICS  1993", 1, 2, true);

  // Row 3: Specimen header ("01: VISION PRO         1016 SPL")
  const numStr = String(scene.index + 1).padStart(2, "0") + ":";
  drawStr(numStr, 1, 3, true);
  drawStr(scene.name.toUpperCase().slice(0, 16), 5, 3, false);
  drawStr(String(scene.numSplats).padStart(4, "0"), 23, 3, false);
  drawStr("SPL", 28, 3, true);

  // Viewport frame (rows 5 & 22, cols 5..26; sides rows 6..21)
  drawTile(132, 5, 5);
  for (let c = 6; c <= 25; c++) drawTile(128, c, 5);
  drawTile(133, 26, 5);

  drawTile(134, 5, 22);
  for (let c = 6; c <= 25; c++) drawTile(129, c, 22);
  drawTile(135, 26, 22);

  for (let r = 6; r <= 21; r++) {
    drawTile(130, 5, r);
    drawTile(131, 26, r);
  }

  // Side hardware badges (exact main.asm positions)
  drawStr("GSU2", 1, 9, true);
  drawStr("21MH", 1, 11, false);
  drawStr(" M3 ", 1, 13, true);
  drawStr("8BPP", 1, 15, false);

  drawStr("3DGS", 27, 9, true);
  drawStr("2026", 27, 11, false);
  drawStr("PLOT", 27, 13, true);
  drawStr("1993", 27, 15, false);

  // Row 24: Live telemetry ("FPS:07 Y:000 P:+00 Z:20  GAUS")
  const fpsVal = Math.max(0, Math.min(99, Math.round(hudState.fps ?? 7)));
  const yawVal = ((hudState.yawIdx ?? 0) & 255);
  const pitchVal = (hudState.pitchIdx ?? 0) | 0;
  const pSign = pitchVal < 0 ? "-" : "+";
  const pAbs = Math.min(99, Math.abs(pitchVal));
  const zVal = Math.max(0, Math.min(99, (hudState.camDist ?? DEFAULT_CAM_DIST) >> 10));

  const statsStr =
    `FPS:${String(fpsVal).padStart(2, "0")} ` +
    `Y:${String(yawVal).padStart(3, "0")} ` +
    `P:${pSign}${String(pAbs).padStart(2, "0")} ` +
    `Z:${String(zVal).padStart(2, "0")}`;
  drawStr(statsStr, 1, 24, false);
  drawStr(hudState.renderMode === 1 ? "PTS " : "GAUS", 26, 24, true);

  // Row 25: Controls legend
  drawStr("DPAD:ORB L/R:ZM X:PTS SEL:NEXT", 1, 25, true);
}

/** Return raw byte buffers of the canonical LUTs (for SHA-256 verification). */
export function getCanonicalLutBytes() {
  const sinBuf = new Uint8Array(512);
  const sinDv = new DataView(sinBuf.buffer);
  const invBuf = new Uint8Array(512);
  const invDv = new DataView(invBuf.buffer);
  for (let i = 0; i < 256; i++) {
    sinDv.setInt16(i * 2, SIN_LUT[i], true);
    invDv.setInt16(i * 2, INV_Z_LUT[i], true);
  }
  let gaussLen = 0;
  for (let r = 1; r <= MAX_R; r++) gaussLen += GAUSS_LUTS[r].length;
  const gaussBuf = new Uint8Array(gaussLen);
  let off = 0;
  for (let r = 1; r <= MAX_R; r++) {
    gaussBuf.set(GAUSS_LUTS[r], off);
    off += GAUSS_LUTS[r].length;
  }
  return { sinBuf, invBuf, gaussBuf };
}
