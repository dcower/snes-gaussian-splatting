/**
 * Bit-exact SuperFX GSU-2 (21.47 MHz) 3D Gaussian Splatting Engine in Pure ES6 JS.
 *
 * Implements snes-superfx-3dgs/ml/SPEC.md v1, rom/VFX_SPEC.md v1, & rom/src/gsu_3dgs.asm bit-for-bit:
 *   - 160x128 Mode 3 8bpp framebuffer
 *   - Exact GSU-2 FMULT (signed 16x16 >> 16) & FMULT;ROL (>> 15), Q2.14 world, Q3.13 view
 *   - Exact IEEE round-half-to-even SIN_LUT[256], INV_Z_LUT[256], GAUSS_LUT[1..15]
 *   - Packed 5-5-5 outward surface normals in splat bytes 10..11 + deterministic 3x256 LIGHT_REMAP
 *   - 6 real-time SuperFX VFX modes (OFF, RELIGHT, TWIST, WOBBLE, SHATTER, SLICE, MORPH)
 *   - Optional 60 FPS VBlank CGRAM palette tints (Original, Hologram, Thermal) in authentic BGR555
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

export const VFX_MODES = [
  { id: 0, key: "off", label: "Clean", hudBadge: "OFF  ", desc: "Original bit-exact 3DGS" },
  { id: 1, key: "relight", label: "Relight", hudBadge: "LIGHT", desc: "Dynamic orbiting 3D directional light" },
  { id: 2, key: "twist", label: "Twist", hudBadge: "TWIST", desc: "3D tornado helix deformation" },
  { id: 3, key: "wobble", label: "Wobble", hudBadge: "WOBBL", desc: "3D jelly wave + breathing scale" },
  { id: 4, key: "shatter", label: "Shatter", hudBadge: "SHATR", desc: "Radial blast & magnetic reassemble" },
  { id: 5, key: "slice", label: "Slice", hudBadge: "SLICE", desc: "MRI cross-section laser plane" },
  { id: 6, key: "morph", label: "Morph", hudBadge: "MORPH", desc: "3D particle morph to next scene" },
];

export const PALETTE_TINTS = [
  { key: "original", label: "Original" },
  { key: "hologram", label: "Hologram" },
  { key: "thermal", label: "Thermal" },
];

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

/** Exact 16-bit signed wrap matching SuperFX GSU-2 registers. */
export function toInt16(v) {
  return (v << 16) >> 16;
}

/** Exact SuperFX GSU-2 FMULT: (int16(a) * int16(b)) >> 16 (arithmetic right shift). */
export function fmult(a, b) {
  return (((a << 16) >> 16) * ((b << 16) >> 16)) >> 16;
}

/** Exact SuperFX GSU-2 FMULT; ROL: (int16(a) * int16(b)) >> 15 (arithmetic right shift). */
export function fmultRol(a, b) {
  return (((a << 16) >> 16) * ((b << 16) >> 16)) >> 15;
}

/** Unpack 5-5-5 outward surface normal from splat bytes 10..11 (VFX_SPEC.md §1). */
export function unpackNormalI5(flags) {
  return [
    (flags & 31) - 15,
    ((flags >> 5) & 31) - 15,
    ((flags >> 10) & 31) - 15,
  ];
}

/**
 * Deterministic 3 x 256 LIGHT_REMAP table (768 bytes) matching VFX_SPEC.md §2 bit-for-bit:
 *   Band 0 (+0x000): DEEP_SHADOW
 *   Band 1 (+0x100): MID_SHADOW
 *   Band 2 (+0x200): HIGHLIGHT
 * Pure integer RGB888 weighted squared distance with lowest-index tie-breaking.
 */
export function buildLightRemap(paletteRgb) {
  const remap = new Uint8Array(768);
  for (let b = 0; b < 3; b++) {
    const base = b * 256;
    for (let c = 0; c < 4; c++) {
      remap[base + c] = c;
    }
  }

  for (let c = 4; c < 256; c++) {
    const r = paletteRgb[c * 3];
    const g = paletteRgb[c * 3 + 1];
    const b = paletteRgb[c * 3 + 2];

    const t0r = (r * 76) >> 8;
    const t0g = (g * 82) >> 8;
    const t0b = Math.min(255, ((b * 108) >> 8) + 8);

    const t1r = (r * 140) >> 8;
    const t1g = (g * 146) >> 8;
    const t1b = Math.min(255, ((b * 164) >> 8) + 4);

    const t2r = Math.min(255, ((r * 370) >> 8) + 44);
    const t2g = Math.min(255, ((g * 364) >> 8) + 40);
    const t2b = Math.min(255, ((b * 340) >> 8) + 30);

    let best0 = c;
    let bestD0 = 0x7fffffff;
    let best1 = c;
    let bestD1 = 0x7fffffff;
    let best2 = c;
    let bestD2 = 0x7fffffff;

    for (let k = 4; k < 256; k++) {
      const rk = paletteRgb[k * 3];
      const gk = paletteRgb[k * 3 + 1];
      const bk = paletteRgb[k * 3 + 2];

      let dr = rk - t0r;
      let dg = gk - t0g;
      let db = bk - t0b;
      let dist = 2 * dr * dr + 4 * dg * dg + 3 * db * db;
      if (dist < bestD0) {
        bestD0 = dist;
        best0 = k;
      }

      dr = rk - t1r;
      dg = gk - t1g;
      db = bk - t1b;
      dist = 2 * dr * dr + 4 * dg * dg + 3 * db * db;
      if (dist < bestD1) {
        bestD1 = dist;
        best1 = k;
      }

      dr = rk - t2r;
      dg = gk - t2g;
      db = bk - t2b;
      dist = 2 * dr * dr + 4 * dg * dg + 3 * db * db;
      if (dist < bestD2) {
        bestD2 = dist;
        best2 = k;
      }
    }

    remap[c] = best0;
    remap[256 + c] = best1;
    remap[512 + c] = best2;
  }

  return remap;
}

/**
 * Deterministic pure-integer weighted median-cut + 3-pass Lloyd refinement
 * reducing a scene's 252 splat palette entries (4..255) to 126 representative
 * SNES BGR555 colors. Matches ml/pack_splats.py & rom/build.py bit-for-bit!
 */
export function reducePalette126(palette555, splatColors) {
  const counts = new Int32Array(256);
  for (let i = 0; i < splatColors.length; i++) {
    const ci = splatColors[i] & 255;
    if (ci >= 4) counts[ci]++;
  }

  // Each item: [origIdx, r8, g8, b8, weight]
  const items = new Array(252);
  for (let c = 4; c < 256; c++) {
    const bgr = palette555[c] & 0x7fff;
    const [r, g, b] = bgr555ToRgb888(bgr);
    items[c - 4] = [c, r, g, b, counts[c] * 16 + 1];
  }

  const boxes = [items];
  while (boxes.length < 126) {
    let bestBi = -1;
    let bestScore = -1;
    let bestCh = 2;
    for (let bi = 0; bi < boxes.length; bi++) {
      const box = boxes[bi];
      if (box.length < 2) continue;
      let rmin = box[0][1], rmax = box[0][1];
      let gmin = box[0][2], gmax = box[0][2];
      let bmin = box[0][3], bmax = box[0][3];
      let totW = 0;
      for (let i = 0; i < box.length; i++) {
        const it = box[i];
        const r = it[1], g = it[2], b = it[3];
        if (r < rmin) rmin = r;
        if (r > rmax) rmax = r;
        if (g < gmin) gmin = g;
        if (g > gmax) gmax = g;
        if (b < bmin) bmin = b;
        if (b > bmax) bmax = b;
        totW += it[4];
      }
      const sr = 2 * (rmax - rmin);
      const sg = 4 * (gmax - gmin);
      const sb = 3 * (bmax - bmin);
      let ch, span;
      if (sg >= sr && sg >= sb) {
        ch = 2;
        span = sg;
      } else if (sb >= sr) {
        ch = 3;
        span = sb;
      } else {
        ch = 1;
        span = sr;
      }
      const score = span * totW;
      if (score > bestScore) {
        bestScore = score;
        bestBi = bi;
        bestCh = ch;
      }
    }
    if (bestBi < 0) break;
    const box = boxes.splice(bestBi, 1)[0];
    box.sort((a, b) => (a[bestCh] - b[bestCh]) || (a[0] - b[0]));
    let totW = 0;
    for (let i = 0; i < box.length; i++) totW += box[i][4];
    const halfW = totW >> 1;
    let acc = 0;
    let split = 1;
    for (let i = 0; i < box.length; i++) {
      acc += box[i][4];
      if (acc >= halfW && i + 1 < box.length) {
        split = i + 1;
        break;
      }
    }
    boxes.push(box.slice(0, split));
    boxes.push(box.slice(split));
  }

  const centroids = new Uint16Array(126);
  for (let bi = 0; bi < 126; bi++) {
    if (bi >= boxes.length) {
      centroids[bi] = palette555[4] & 0x7fff;
      continue;
    }
    const box = boxes[bi];
    let sr5 = 0, sg5 = 0, sb5 = 0, tw = 0;
    for (let i = 0; i < box.length; i++) {
      const it = box[i];
      const w = it[4];
      sr5 += (it[1] >> 3) * w;
      sg5 += (it[2] >> 3) * w;
      sb5 += (it[3] >> 3) * w;
      tw += w;
    }
    const half = tw >> 1;
    const r5 = ((sr5 + half) / tw) | 0;
    const g5 = ((sg5 + half) / tw) | 0;
    const b5 = ((sb5 + half) / tw) | 0;
    centroids[bi] = (b5 << 10) | (g5 << 5) | r5;
  }

  const cR = new Int32Array(126);
  const cG = new Int32Array(126);
  const cB = new Int32Array(126);
  const sumR = new Int32Array(126);
  const sumG = new Int32Array(126);
  const sumB = new Int32Array(126);
  const sumW = new Int32Array(126);

  for (let iter = 0; iter < 3; iter++) {
    for (let k = 0; k < 126; k++) {
      const [r, g, b] = bgr555ToRgb888(centroids[k]);
      cR[k] = r;
      cG[k] = g;
      cB[k] = b;
    }
    sumR.fill(0);
    sumG.fill(0);
    sumB.fill(0);
    sumW.fill(0);

    for (let i = 0; i < items.length; i++) {
      const it = items[i];
      const r = it[1], g = it[2], b = it[3], w = it[4];
      let bestK = 0;
      let bestD = 0x7fffffff;
      for (let k = 0; k < 126; k++) {
        const dr = cR[k] - r;
        const dg = cG[k] - g;
        const db = cB[k] - b;
        const d = 2 * dr * dr + 4 * dg * dg + 3 * db * db;
        if (d < bestD) {
          bestD = d;
          bestK = k;
        }
      }
      sumR[bestK] += (r >> 3) * w;
      sumG[bestK] += (g >> 3) * w;
      sumB[bestK] += (b >> 3) * w;
      sumW[bestK] += w;
    }

    for (let k = 0; k < 126; k++) {
      const tw = sumW[k];
      if (tw > 0) {
        const half = tw >> 1;
        const r5 = ((sumR[k] + half) / tw) | 0;
        const g5 = ((sumG[k] + half) / tw) | 0;
        const b5 = ((sumB[k] + half) / tw) | 0;
        centroids[k] = (b5 << 10) | (g5 << 5) | r5;
      }
    }
  }

  return centroids;
}

/**
 * Build deterministic Dual-Palette Morph bundle for Scene A -> Scene B:
 *   - palette555/Rgb/Rgba: 0..3 HUD (from A), 4..129 Scene A (126), 130..255 Scene B (126)
 *   - tintedPalettes: { original, hologram, thermal }
 *   - remapA[256]: Scene A color index -> 4..129 (0..3 unchanged)
 *   - remapB[256]: Scene B color index -> 130..255 (0..3 unchanged)
 */
export function buildMorphPair(sceneA, sceneB, halfAOverride = null, halfBOverride = null) {
  const halfA = halfAOverride || reducePalette126(sceneA.palette555, sceneA.colors);
  const halfB = halfBOverride || reducePalette126(sceneB.palette555, sceneB.colors);

  const palette555 = new Uint16Array(256);
  const paletteRgb = new Uint8Array(256 * 3);
  const paletteRgba = new Uint32Array(256);

  for (let c = 0; c < 4; c++) palette555[c] = sceneA.palette555[c] & 0x7fff;
  for (let k = 0; k < 126; k++) palette555[4 + k] = halfA[k];
  for (let k = 0; k < 126; k++) palette555[130 + k] = halfB[k];

  for (let c = 0; c < 256; c++) {
    const [r, g, b] = bgr555ToRgb888(palette555[c]);
    paletteRgb[c * 3] = r;
    paletteRgb[c * 3 + 1] = g;
    paletteRgb[c * 3 + 2] = b;
    paletteRgba[c] = (0xff << 24) | (b << 16) | (g << 8) | r;
  }

  const remapA = new Uint8Array(256);
  const remapB = new Uint8Array(256);
  for (let c = 0; c < 4; c++) {
    remapA[c] = c;
    remapB[c] = c;
  }

  for (let c = 4; c < 256; c++) {
    const ra = sceneA.paletteRgb[c * 3];
    const ga = sceneA.paletteRgb[c * 3 + 1];
    const ba = sceneA.paletteRgb[c * 3 + 2];
    let bestKa = 0;
    let bestDa = 0x7fffffff;
    for (let k = 0; k < 126; k++) {
      const p = (4 + k) * 3;
      const dr = paletteRgb[p] - ra;
      const dg = paletteRgb[p + 1] - ga;
      const db = paletteRgb[p + 2] - ba;
      const d = 2 * dr * dr + 4 * dg * dg + 3 * db * db;
      if (d < bestDa) {
        bestDa = d;
        bestKa = k;
      }
    }
    remapA[c] = 4 + bestKa;

    const rb = sceneB.paletteRgb[c * 3];
    const gb = sceneB.paletteRgb[c * 3 + 1];
    const bb = sceneB.paletteRgb[c * 3 + 2];
    let bestKb = 0;
    let bestDb = 0x7fffffff;
    for (let k = 0; k < 126; k++) {
      const p = (130 + k) * 3;
      const dr = paletteRgb[p] - rb;
      const dg = paletteRgb[p + 1] - gb;
      const db = paletteRgb[p + 2] - bb;
      const d = 2 * dr * dr + 4 * dg * dg + 3 * db * db;
      if (d < bestDb) {
        bestDb = d;
        bestKb = k;
      }
    }
    remapB[c] = 130 + bestKb;
  }

  const tintedPalettes = {
    original: { palette555, paletteRgb, paletteRgba },
    hologram: buildTintedPalette(palette555, paletteRgb, "hologram"),
    thermal: buildTintedPalette(palette555, paletteRgb, "thermal"),
  };

  return {
    sceneAIdx: sceneA.index,
    sceneBIdx: sceneB.index,
    palette555,
    paletteRgb,
    paletteRgba,
    tintedPalettes,
    remapA,
    remapB,
  };
}

/** Pack RGB888 to authentic SNES 15-bit BGR555. */
export function rgb888ToBgr555(r, g, b) {
  const r5 = Math.max(0, Math.min(31, r >> 3));
  const g5 = Math.max(0, Math.min(31, g >> 3));
  const b5 = Math.max(0, Math.min(31, b >> 3));
  return (b5 << 10) | (g5 << 5) | r5;
}

/**
 * Optional 60 FPS VBlank CGRAM Palette Tint (authentic 15-bit BGR555).
 * Preserves HUD indices 1..3 for crisp legibility while tinting backdrop + 252 splat colors.
 */
export function buildTintedPalette(basePalette555, basePaletteRgb, tintKey) {
  if (!tintKey || tintKey === "original") {
    return null;
  }
  const palette555 = new Uint16Array(256);
  const paletteRgb = new Uint8Array(256 * 3);
  const paletteRgba = new Uint32Array(256);

  for (let i = 0; i < 256; i++) {
    let bgr = basePalette555[i];
    if (i === 0) {
      bgr = tintKey === "hologram" ? rgb888ToBgr555(4, 16, 26) : rgb888ToBgr555(12, 6, 24);
    } else if (i >= 4) {
      const r = basePaletteRgb[i * 3];
      const g = basePaletteRgb[i * 3 + 1];
      const b = basePaletteRgb[i * 3 + 2];
      // Integer perceptual luma (0..255)
      const lum = (77 * r + 150 * g + 29 * b) >> 8;
      let tr = r;
      let tg = g;
      let tb = b;
      if (tintKey === "hologram") {
        // Phosphor cyan-emerald hologram ramp with bright white-cyan highlights
        const hi = Math.max(0, lum - 170);
        tr = Math.min(255, (lum >> 2) + hi * 2);
        tg = Math.min(255, 28 + ((lum * 224) >> 8));
        tb = Math.min(255, 48 + ((lum * 212) >> 8));
      } else if (tintKey === "thermal") {
        // Classic 5-stop FLIR thermal infrared ramp: indigo -> magenta -> red-orange -> gold -> white
        if (lum < 64) {
          const t = lum << 2; // 0..252
          tr = (t * 88) >> 8;
          tg = (t * 16) >> 8;
          tb = 48 + ((t * 140) >> 8);
        } else if (lum < 128) {
          const t = (lum - 64) << 2;
          tr = 88 + ((t * 140) >> 8);
          tg = 16 + ((t * 24) >> 8);
          tb = 188 - ((t * 116) >> 8);
        } else if (lum < 192) {
          const t = (lum - 128) << 2;
          tr = Math.min(255, 228 + ((t * 28) >> 8));
          tg = 40 + ((t * 168) >> 8);
          tb = Math.max(0, 72 - ((t * 64) >> 8));
        } else {
          const t = (lum - 192) << 2;
          tr = 255;
          tg = Math.min(255, 208 + ((t * 48) >> 8));
          tb = Math.min(255, 8 + ((t * 240) >> 8));
        }
      }
      bgr = rgb888ToBgr555(tr, tg, tb);
    }

    palette555[i] = bgr;
    const [r8, g8, b8] = bgr555ToRgb888(bgr);
    paletteRgb[i * 3] = r8;
    paletteRgb[i * 3 + 1] = g8;
    paletteRgb[i * 3 + 2] = b8;
    paletteRgba[i] = (0xff << 24) | (b8 << 16) | (g8 << 8) | r8;
  }

  return { palette555, paletteRgb, paletteRgba };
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
    const flags = new Uint16Array(numSplats);

    let hasNormals = false;
    for (let j = 0; j < numSplats; j++) {
      const so = splatsOff + j * 12;
      xs[j] = dv.getInt16(so, true);
      ys[j] = dv.getInt16(so + 2, true);
      zs[j] = dv.getInt16(so + 4, true);
      radii[j] = dv.getInt16(so + 6, true);
      colors[j] = bytes[so + 8];
      opacities[j] = bytes[so + 9];
      const f = dv.getUint16(so + 10, true);
      flags[j] = f;
      if ((f & 0x8000) !== 0) hasNormals = true;
    }

    const lightRemap = buildLightRemap(paletteRgb);
    const tintedPalettes = {
      original: { palette555, paletteRgb, paletteRgba },
      hologram: buildTintedPalette(palette555, paletteRgb, "hologram"),
      thermal: buildTintedPalette(palette555, paletteRgb, "thermal"),
    };

    scenes.push({
      index: i,
      name,
      numSplats,
      bgRgb555,
      palette555,
      paletteRgb,
      paletteRgba,
      tintedPalettes,
      lightRemap,
      hasNormals,
      xs,
      ys,
      zs,
      radii,
      colors,
      opacities,
      flags,
    });
  }

  // Precompute deterministic Dual-Palette Morph tables for every s -> (s + 1) % N transition
  const halves = scenes.map((sc) => reducePalette126(sc.palette555, sc.colors));
  for (let i = 0; i < scenes.length; i++) {
    const nb = (i + 1) % scenes.length;
    scenes[i].morphData = buildMorphPair(scenes[i], scenes[nb], halves[i], halves[nb]);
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
    vfxX: new Int16Array(maxSplats),
    vfxY: new Int16Array(maxSplats),
    vfxZ: new Int16Array(maxSplats),
    vfxR: new Int16Array(maxSplats),
    vfxCol: new Uint8Array(maxSplats),
    vfxOp: new Uint8Array(maxSplats),
    vfxOrig15: new Uint8Array(maxSplats),
    fb: new Uint8Array(width * height),
  };
}

/**
 * Bit-exact fixed-point SuperFX GSU-2 rasterizer + Real-Time VFX Shaders.
 * Matches SPEC.md v1 + VFX_SPEC.md v1 + ml/pack_splats.py + gsu_3dgs.asm bit-for-bit.
 *
 * @param {object} scene Parsed scene from parseSplatsBin()
 * @param {object} [opts]
 * @param {number} [opts.yawIdx=0]            0..255
 * @param {number} [opts.pitchIdx=0]          signed int (-48..+48 or mod 256)
 * @param {number} [opts.camDist=20480]       Q3.13 camera distance
 * @param {number} [opts.renderMode=0]        0 = Full Gaussian Blend (GAUS), 1 = 2x2 Point Cloud (PTS)
 * @param {number} [opts.vfxMode=0]           0=OFF, 1=RELIGHT, 2=TWIST, 3=WOBBLE, 4=SHATTER, 5=SLICE, 6=MORPH
 * @param {number} [opts.vfxPhase=0]          0..255 animation phase
 * @param {object} [opts.nextScene=null]      Target Scene B for Mode 6 (MORPH)
 * @param {number} [opts.lightPhaseOffset=0]  Optional interactive phase nudge for Mode 1 (RELIGHT)
 * @param {number|null} [opts.sliceOverride=null] Optional interactive cut_y in [-12000, +12000] for Mode 5 (SLICE)
 * @param {number} [opts.width=160]
 * @param {number} [opts.height=128]
 * @param {number} [opts.focalPx=128]
 * @param {object} [opts.scratch]             Optional scratch buffers from createRenderScratch()
 * @returns {{ fb: Uint8Array, visibleSplats: number, activePaletteSceneIdx: number, activeLightPhase: number, activeCutY: number, morphU: number }}
 */
export function renderSceneIndices(scene, opts = {}) {
  const yawIdx = (opts.yawIdx ?? 0) | 0;
  const pitchIdx = (opts.pitchIdx ?? 0) | 0;
  const camDist = (opts.camDist ?? DEFAULT_CAM_DIST) | 0;
  const renderMode = (opts.renderMode ?? 0) | 0;
  const vfxMode = (opts.vfxMode ?? 0) | 0;
  const phase = (opts.vfxPhase ?? 0) & 255;
  const nextScene = opts.nextScene ?? null;
  const lightPhaseOffset = (opts.lightPhaseOffset ?? 0) | 0;
  const sliceOverride = opts.sliceOverride ?? null;
  const width = (opts.width ?? WIDTH) | 0;
  const height = (opts.height ?? HEIGHT) | 0;
  const focalPx = (opts.focalPx ?? FOCAL_PX) | 0;

  const { r00, r01, r02, r10, r11, r12, r20, r21, r22 } = rotationMatrixQ15(yawIdx, pitchIdx);
  const invZLut = focalPx === FOCAL_PX ? INV_Z_LUT : buildInvZLut(focalPx);
  const cx = width >> 1;
  const cy = height >> 1;

  const maxN =
    vfxMode === 6 && nextScene
      ? Math.max(scene.numSplats, nextScene.numSplats)
      : scene.numSplats;

  let scratch = opts.scratch;
  if (!scratch || scratch.next.length < maxN || !scratch.vfxX || scratch.fb.length !== width * height) {
    scratch = createRenderScratch(Math.max(maxN, 2048), width, height);
  }
  const {
    head,
    next,
    projSx,
    projSy,
    projR,
    vfxX,
    vfxY,
    vfxZ,
    vfxR,
    vfxCol,
    vfxOp,
    vfxOrig15,
    fb,
  } = scratch;
  head.fill(-1);
  fb.fill(0);

  let activePaletteSceneIdx = scene.index;
  let activeLightPhase = (phase + lightPhaseOffset) & 255;
  let activeCutY = fmult(COS_LUT[phase], 24000);
  let morphU = 0;

  // Fast path: Mode 0 (FX: OFF) — 100% bit-exact original SPEC.md v1 pipeline
  if (vfxMode === 0) {
    const n = scene.numSplats;
    const { xs, ys, zs, radii, colors, opacities } = scene;
    let visibleSplats = 0;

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

      if (sx + rPx >= 0 && sx - rPx < width && sy + rPx >= 0 && sy - rPx < height) {
        visibleSplats++;
      }
    }

    if (renderMode === 1) {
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
      return { fb, visibleSplats, activePaletteSceneIdx, activeLightPhase, activeCutY, morphU };
    }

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

    return { fb, visibleSplats, activePaletteSceneIdx, activeLightPhase, activeCutY, morphU };
  }

  // Stage 1: Real-Time SuperFX VFX Geometry Shader (VFX_SPEC.md §4, modes 1..6)
  const nA = scene.numSplats;
  const { xs, ys, zs, radii, colors, opacities, flags, lightRemap } = scene;
  let outCount = 0;

  if (vfxMode === 1) {
    // Mode 1: RELIGHT — orbiting 3D directional light + 4-band LIGHT_REMAP
    const lp = activeLightPhase;
    const lx = fmult(SIN_LUT[lp], 116);
    const ly = 28;
    const lz = toInt16(-fmult(COS_LUT[lp], 116));

    for (let i = 0; i < nA; i++) {
      const f = flags[i];
      const nx = (f & 31) - 15;
      const ny = ((f >> 5) & 31) - 15;
      const nz = ((f >> 10) & 31) - 15;
      const dot = toInt16(nx * lx + ny * ly + nz * lz);
      let cidx = colors[i];
      if (dot < -192) {
        cidx = lightRemap[cidx];
      } else if (dot < 32) {
        cidx = lightRemap[256 + cidx];
      } else if (dot >= 256) {
        cidx = lightRemap[512 + cidx];
      }
      vfxX[outCount] = xs[i];
      vfxY[outCount] = ys[i];
      vfxZ[outCount] = zs[i];
      vfxR[outCount] = radii[i];
      vfxCol[outCount] = cidx;
      vfxOp[outCount] = opacities[i];
      vfxOrig15[outCount] = i & 15;
      outCount++;
    }
  } else if (vfxMode === 2) {
    // Mode 2: TWIST — 3D tornado helix rotation around Y
    const twistAmp = fmult(SIN_LUT[phase], 960);
    for (let i = 0; i < nA; i++) {
      const x = xs[i];
      const y = ys[i];
      const z = zs[i];
      const ang = fmult(y, twistAmp) & 255;
      const st = SIN_LUT[ang];
      const ct = COS_LUT[ang];
      vfxX[outCount] = toInt16(fmultRol(x, ct) + fmultRol(z, st));
      vfxY[outCount] = y;
      vfxZ[outCount] = toInt16(fmultRol(z, ct) - fmultRol(x, st));
      vfxR[outCount] = radii[i];
      vfxCol[outCount] = colors[i];
      vfxOp[outCount] = opacities[i];
      vfxOrig15[outCount] = i & 15;
      outCount++;
    }
  } else if (vfxMode === 3) {
    // Mode 3: WOBBLE — 3D jelly wave + breathing splat radius
    const p1 = phase;
    const p2 = (phase << 1) & 255;
    const radK = SIN_LUT[p2];
    for (let i = 0; i < nA; i++) {
      const x = xs[i];
      const y = ys[i];
      const r = radii[i];
      const ay = ((y << 2) & 0xffff) >> 8;
      const ax = ((x << 2) & 0xffff) >> 8;
      const dx = fmult(SIN_LUT[(ay + p1) & 255], 5600);
      const dy = fmult(SIN_LUT[(ax + p2) & 255], 4000);
      vfxX[outCount] = toInt16(x + dx);
      vfxY[outCount] = toInt16(y + dy);
      vfxZ[outCount] = zs[i];
      vfxR[outCount] = toInt16(r + fmult(r, radK));
      vfxCol[outCount] = colors[i];
      vfxOp[outCount] = opacities[i];
      vfxOrig15[outCount] = i & 15;
      outCount++;
    }
  } else if (vfxMode === 4) {
    // Mode 4: SHATTER — radial explosion + vortex swirl + shard shrink
    const env = (32767 - COS_LUT[phase]) >> 1;
    const kRad = env - (env >> 2);
    const kSwirl = env;
    for (let i = 0; i < nA; i++) {
      const x = xs[i];
      const y = ys[i];
      const z = zs[i];
      const r = radii[i];
      const jx = toInt16(((i & 15) - 8) << 9);
      const jy = toInt16((((i >> 4) & 15) - 8) << 9);
      vfxX[outCount] = toInt16(x + fmultRol(x, kRad) + fmult(z, kSwirl) + fmult(jx, env));
      vfxY[outCount] = toInt16(y + fmultRol(y, kRad) + fmult(jy, env));
      vfxZ[outCount] = toInt16(z + fmultRol(z, kRad) - fmult(x, kSwirl));
      vfxR[outCount] = toInt16(r - fmult(r, env));
      vfxCol[outCount] = colors[i];
      vfxOp[outCount] = opacities[i];
      vfxOrig15[outCount] = i & 15;
      outCount++;
    }
  } else if (vfxMode === 5) {
    // Mode 5: SLICE — animated MRI Y-clipping plane with laser white/gold cut-edge glow
    const cutY = sliceOverride !== null ? toInt16(sliceOverride) : activeCutY;
    activeCutY = cutY;
    for (let i = 0; i < nA; i++) {
      const y = ys[i];
      const diff = toInt16(cutY - y);
      if (diff < 0) continue;
      let cidx = colors[i];
      let op = opacities[i];
      if (diff < 1024) {
        cidx = 1;
        op = 64;
      } else if (diff < 2304) {
        cidx = 2;
        op = 64;
      }
      vfxX[outCount] = xs[i];
      vfxY[outCount] = y;
      vfxZ[outCount] = zs[i];
      vfxR[outCount] = radii[i];
      vfxCol[outCount] = cidx;
      vfxOp[outCount] = op;
      vfxOrig15[outCount] = i & 15;
      outCount++;
    }
  } else if (vfxMode === 6) {
    // Mode 6: MORPH — zero-pop dual-palette 3D particle crossfade between Scene A and Scene B
    const scB = nextScene || scene;
    const morph =
      scene.morphData && scene.morphData.sceneBIdx === scB.index
        ? scene.morphData
        : buildMorphPair(scene, scB);
    const { remapA, remapB } = morph;

    const nB = scB.numSplats;
    const nM = Math.max(nA, nB);
    const sinV = SIN_LUT[phase];
    const tQ15 = (32767 - COS_LUT[phase]) >> 1;
    const u = tQ15 >> 7;
    morphU = u;
    const arcK = sinV >> 1;
    const shrinkK = fmultRol(sinV, sinV);

    const dQ15 = tQ15 - 4096;
    let blendU = 0;
    if (dQ15 >= 24576) {
      blendU = 256;
    } else if (dQ15 > 0) {
      blendU = fmultRol(dQ15, 342);
    }
    activePaletteSceneIdx = scene.index;

    const bXs = scB.xs;
    const bYs = scB.ys;
    const bZs = scB.zs;
    const bRadii = scB.radii;
    const bColors = scB.colors;
    const bOpacities = scB.opacities;

    let ia = 0;
    let ib = 0;
    let thresh = 0;
    for (let i = 0; i < nM; i++) {
      const ax = xs[ia];
      const ay = ys[ia];
      const az = zs[ia];
      const ar = radii[ia];
      const ac = colors[ia];
      const ao = opacities[ia];
      ia++;
      if (ia === nA) ia = 0;

      const bx = bXs[ib];
      const by = bYs[ib];
      const bz = bZs[ib];
      const br = bRadii[ib];
      const bc = bColors[ib];
      const bo = bOpacities[ib];
      ib++;
      if (ib === nB) ib = 0;

      const xm = toInt16(ax + fmultRol(toInt16(bx - ax), tQ15));
      const ym = toInt16(ay + fmultRol(toInt16(by - ay), tQ15));
      const zm = toInt16(az + fmultRol(toInt16(bz - az), tQ15));
      const radLerp = toInt16(ar + fmultRol(toInt16(br - ar), tQ15));
      const rn = toInt16(radLerp - fmult(radLerp, shrinkK));

      const xn = toInt16(xm + fmult(zm, arcK));
      const zn = toInt16(zm - fmult(xm, arcK));

      const useB = thresh < blendU;
      thresh = (thresh + 73) & 255;
      const cidx = useB ? remapB[bc] : remapA[ac];
      const op = useB ? bo : ao;

      vfxX[outCount] = xn;
      vfxY[outCount] = ym;
      vfxZ[outCount] = zn;
      vfxR[outCount] = rn;
      vfxCol[outCount] = cidx;
      vfxOp[outCount] = op;
      vfxOrig15[outCount] = i & 15;
      outCount++;
    }
  }

  // Stage 2: Exact GSU-2 Transform, Project, Frustum Cull & LIFO Radix Sort (VFX_SPEC.md §4)
  let visibleSplats = 0;
  const cdMinusNear = camDist - Z_NEAR;

  for (let idx = 0; idx < outCount; idx++) {
    const x = vfxX[idx];
    const y = vfxY[idx];
    const z = vfxZ[idx];

    const vzRel = toInt16(fmult(x, r20) + fmult(y, r21) + fmult(z, r22) + cdMinusNear);
    if (vzRel < 0) continue;
    const zIdx = ((vzRel << 1) & 0xffff) >> 8;

    const iz = invZLut[zIdx];
    let rPx = fmult(vfxR[idx], iz);
    if (rPx < 1) rPx = 1;
    else if (rPx > MAX_R) rPx = MAX_R;

    const vx = toInt16(fmult(x, r00) + fmult(z, r02));
    const sx = toInt16(cx + fmult(vx, iz));
    if (sx + rPx < 0 || sx - rPx >= width) continue;

    const vy = toInt16(fmult(x, r10) + fmult(y, r11) + fmult(z, r12));
    const sy = toInt16(cy - fmult(vy, iz));
    if (sy + rPx < 0 || sy - rPx >= height) continue;

    projSx[idx] = sx;
    projSy[idx] = sy;
    projR[idx] = rPx;

    next[idx] = head[zIdx];
    head[zIdx] = idx;
    visibleSplats++;
  }

  // Stage 3: Exact Back-to-Front Rasterizer (preserving orig15 for Bayer dithering)
  if (renderMode === 1) {
    for (let zIdx = 255; zIdx >= 0; zIdx--) {
      let idx = head[zIdx];
      while (idx !== -1) {
        const sx = projSx[idx];
        const sy = projSy[idx];
        if (sx >= 0 && sx < width - 1 && sy >= 0 && sy < height - 1) {
          const cidx = vfxCol[idx];
          const row0 = sy * width + sx;
          fb[row0] = cidx;
          fb[row0 + 1] = cidx;
          fb[row0 + width] = cidx;
          fb[row0 + width + 1] = cidx;
        }
        idx = next[idx];
      }
    }
    return { fb, visibleSplats, activePaletteSceneIdx, activeLightPhase, activeCutY, morphU };
  }

  for (let zIdx = 255; zIdx >= 0; zIdx--) {
    let idx = head[zIdx];
    while (idx !== -1) {
      const sx = projSx[idx];
      const sy = projSy[idx];
      const rPx = projR[idx];
      const cidx = vfxCol[idx];
      const op = vfxOp[idx];
      const orig15 = vfxOrig15[idx];
      const ox = orig15 & 3;
      const oy = (orig15 >> 2) & 3;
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

  return { fb, visibleSplats, activePaletteSceneIdx, activeLightPhase, activeCutY, morphU };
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
  const pal = hudState.paletteRgba || scene.paletteRgba;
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

  // Authentic BG2 4bpp HUD palette (keeps text & riveted CRT bezel crisp regardless of scene palette)
  const hudPal = new Uint32Array(16);
  hudPal[0] = pal[0];
  hudPal[1] = pal[1]; // Pure White
  hudPal[2] = pal[2]; // SuperFX Gold
  hudPal[3] = pal[3]; // Steel Gray
  hudPal[4] = pal[0]; // Dark Slate panel (matches backdrop cleanly)
  hudPal[5] = (0xff << 24) | (0x10 << 16) | (0x08 << 8) | 0x06; // Crisp deep drop-shadow
  hudPal[15] = (0xff << 24) | (0xe0 << 16) | (0xd2 << 8) | 0xc4; // Ice-Silver

  const isBevelFont = hudTiles.length >= 200;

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
        if (c !== 0 && !(isBevelFont && c === 4)) {
          rgba32[dstRow + tx] = isBevelFont ? (hudPal[c] || pal[c]) : pal[c];
        }
      }
    }
  };

  const drawStr = (str, col, row, gold = false) => {
    const base = gold ? 64 : 0;
    for (let i = 0; i < str.length; i++) {
      const code = str.charCodeAt(i);
      if (code >= 33 && code <= 95) {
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
  const fTop = isBevelFont ? 192 : 128;
  const fBot = isBevelFont ? 193 : 129;
  const fLeft = isBevelFont ? 194 : 130;
  const fRight = isBevelFont ? 195 : 131;
  const fTL = isBevelFont ? 196 : 132;
  const fTR = isBevelFont ? 197 : 133;
  const fBL = isBevelFont ? 198 : 134;
  const fBR = isBevelFont ? 199 : 135;

  drawTile(fTL, 5, 5);
  for (let c = 6; c <= 25; c++) drawTile(fTop, c, 5);
  drawTile(fTR, 26, 5);

  drawTile(fBL, 5, 22);
  for (let c = 6; c <= 25; c++) drawTile(fBot, c, 22);
  drawTile(fBR, 26, 22);

  for (let r = 6; r <= 21; r++) {
    drawTile(fLeft, 5, r);
    drawTile(fRight, 26, r);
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

  // Row 24: Live telemetry ("06FPS Y000 P+00 FX:OFF   GAUS")
  const fpsVal = Math.max(0, Math.min(99, Math.round(hudState.fps ?? 7)));
  const yawVal = ((hudState.yawIdx ?? 0) & 255);
  const pitchVal = (hudState.pitchIdx ?? 0) | 0;
  const pSign = pitchVal < 0 ? "-" : "+";
  const pAbs = Math.min(99, Math.abs(pitchVal));
  const vfxMode = (hudState.vfxMode ?? 0) | 0;
  const vfxMeta = VFX_MODES[vfxMode] || VFX_MODES[0];

  const statsStr =
    `${String(fpsVal).padStart(2, "0")}FPS ` +
    `Y${String(yawVal).padStart(3, "0")} ` +
    `P${pSign}${String(pAbs).padStart(2, "0")}`;
  drawStr(statsStr, 1, 24, false);
  drawStr("FX:", 17, 24, vfxMode > 0);
  drawStr(vfxMeta.hudBadge, 20, 24, vfxMode > 0);
  drawStr(hudState.renderMode === 1 ? "PTS " : "GAUS", 26, 24, true);

  // Row 25: Controls legend (30 cols: 1..30)
  drawStr("DPAD:ORB L/R:ZM ", 1, 25, false);
  drawStr("Y:FX", 17, 25, true);
  drawStr(" X:PTS SEL", 21, 25, false);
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
