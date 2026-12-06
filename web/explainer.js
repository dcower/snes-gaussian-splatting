/**
 * Interactive Visual 3DGS Rendering Walkthrough for SNES SuperFX (GSU-2)
 *
 * Driven live by the real parsed `splats.bin` loaded in app.js:
 *   1. 4-Stage Live Pipeline Strip (Project -> Depth Buckets -> Flat Discs -> Bayer Gaussians)
 *   2. Interactive Single-Splat Inspector (Smooth GPU -> 4x4 Bayer Matrix -> SNES PLOT Pixels)
 *   3. Interactive Back-to-Front Draw-Order Scrubber with 256-Bucket Z-Depth Histogram
 */

import {
  WIDTH,
  HEIGHT,
  FOCAL_PX,
  DEFAULT_CAM_DIST,
  Z_NEAR,
  MAX_R,
  BAYER4,
  INV_Z_LUT,
  GAUSS_LUTS,
  buildInvZLut,
  rotationMatrixQ15,
  bgr555ToHex,
} from "./gsu3dgs.js";

const SCENE_LABELS = ["Vision Pro", "Iced Boba", "Mario", "Link"];
const DEFAULT_SCENE_GAUS_FPS = [6.68, 7.51, 6.27, 8.59];
const DEFAULT_SCENE_PTS_FPS = [18.44, 30.05, 12.23, 15.02];

// Perceptual Far (deep indigo) -> Mid (violet/amber) -> Near (bright gold) ramp in ABGR32
function buildDepthRampRgba() {
  const stops = [
    [0.0, [42, 38, 122]],    // far: deep indigo
    [0.28, [88, 76, 214]],   // indigo
    [0.52, [139, 128, 249]], // bright violet (--indigo)
    [0.74, [217, 134, 58]],  // warm amber
    [0.9, [242, 193, 78]],   // gold (--gold)
    [1.0, [255, 241, 176]],  // near: pale gold
  ];
  const lut = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let s0 = stops[0];
    let s1 = stops[stops.length - 1];
    for (let k = 0; k < stops.length - 1; k++) {
      if (t >= stops[k][0] && t <= stops[k + 1][0]) {
        s0 = stops[k];
        s1 = stops[k + 1];
        break;
      }
    }
    const span = Math.max(1e-6, s1[0] - s0[0]);
    const u = (t - s0[0]) / span;
    const r = Math.round(s0[1][0] + (s1[1][0] - s0[1][0]) * u);
    const g = Math.round(s0[1][1] + (s1[1][1] - s0[1][1]) * u);
    const b = Math.round(s0[1][2] + (s1[1][2] - s0[1][2]) * u);
    lut[i] = (0xff << 24) | (b << 16) | (g << 8) | r;
  }
  return lut;
}

const DEPTH_RAMP_RGBA = buildDepthRampRgba();

/** Pick a vivid, high-contrast real Mode 3 palette entry (4..255) from the active scene. */
function pickRepresentativeColor(scene) {
  let bestIdx = 4;
  let bestScore = -1;
  const rgb = scene.paletteRgb;
  for (let i = 4; i < 256; i++) {
    const r = rgb[i * 3];
    const g = rgb[i * 3 + 1];
    const b = rgb[i * 3 + 2];
    const maxC = Math.max(r, g, b);
    const minC = Math.min(r, g, b);
    const lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
    const sat = maxC > 0 ? (maxC - minC) / maxC : 0;
    // Prefer bright, clearly visible saturated colors (avoid dark shadows & pure white)
    if (lum < 0.28 || lum > 0.88) continue;
    const score = sat * 1.35 + (1 - Math.abs(lum - 0.58)) * 0.5;
    if (score > bestScore) {
      bestScore = score;
      bestIdx = i;
    }
  }
  return {
    idx: bestIdx,
    r: rgb[bestIdx * 3],
    g: rgb[bestIdx * 3 + 1],
    b: rgb[bestIdx * 3 + 2],
    hex: bgr555ToHex(scene.palette555[bestIdx]),
  };
}

/**
 * Project a scene using exact GSU-2 fixed-point math and build the 256-bucket
 * back-to-front sorted splat list once for reuse across all 4 pipeline stages & scrubber.
 */
function projectAndSortScene(scene, { yawIdx = 0, pitchIdx = 0, camDist = DEFAULT_CAM_DIST, focalPx = FOCAL_PX }) {
  const { r00, r01, r02, r10, r11, r12, r20, r21, r22 } = rotationMatrixQ15(yawIdx, pitchIdx);
  const invZLut = focalPx === FOCAL_PX ? INV_Z_LUT : buildInvZLut(focalPx);
  const cx = WIDTH >> 1;
  const cy = HEIGHT >> 1;
  const n = scene.numSplats;

  const head = new Int32Array(256).fill(-1);
  const next = new Int32Array(n).fill(-1);
  const projSx = new Int16Array(n);
  const projSy = new Int16Array(n);
  const projR = new Uint8Array(n);
  const bucketCounts = new Uint16Array(256);

  const { xs, ys, zs, radii } = scene;
  let minZ = 255;
  let maxZ = 0;
  let totalInDepth = 0;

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
    bucketCounts[zIdx]++;
    totalInDepth++;

    if (zIdx < minZ) minZ = zIdx;
    if (zIdx > maxZ) maxZ = zIdx;
  }

  // Flatten back-to-front (zIdx 255 -> 0) in exact LIFO bucket traversal order
  const sortedIdx = new Int32Array(totalInDepth);
  const sortedZ = new Uint8Array(totalInDepth);
  let out = 0;
  for (let zIdx = 255; zIdx >= 0; zIdx--) {
    let idx = head[zIdx];
    while (idx !== -1) {
      sortedIdx[out] = idx;
      sortedZ[out] = zIdx;
      out++;
      idx = next[idx];
    }
  }

  if (minZ > maxZ) {
    minZ = 0;
    maxZ = 255;
  }

  return {
    scene,
    projSx,
    projSy,
    projR,
    sortedIdx,
    sortedZ,
    bucketCounts,
    count: out,
    minZ,
    maxZ,
  };
}

/** Paint Stage 1: Projected 2D splat centers (2x2 colored dots). */
function renderStageProject(proj, rgba32) {
  const { scene, projSx, projSy, sortedIdx, count } = proj;
  const pal = scene.paletteRgba;
  const colors = scene.colors;
  rgba32.fill(pal[0]);

  for (let i = 0; i < count; i++) {
    const idx = sortedIdx[i];
    const sx = projSx[idx];
    const sy = projSy[idx];
    if (sx >= 0 && sx < WIDTH - 1 && sy >= 0 && sy < HEIGHT - 1) {
      const col = pal[colors[idx]];
      const row = sy * WIDTH + sx;
      rgba32[row] = col;
      rgba32[row + 1] = col;
      rgba32[row + WIDTH] = col;
      rgba32[row + WIDTH + 1] = col;
    }
  }
}

/** Paint Stage 2: Same splats colored by Z-depth bucket (far indigo -> near gold). */
function renderStageDepth(proj, rgba32) {
  const { scene, projSx, projSy, projR, sortedIdx, sortedZ, count, minZ, maxZ } = proj;
  const opacities = scene.opacities;
  rgba32.fill(scene.paletteRgba[0]);

  const span = Math.max(1, maxZ - minZ);
  for (let i = 0; i < count; i++) {
    const idx = sortedIdx[i];
    const zIdx = sortedZ[i];
    // Far (maxZ) -> 0 (deep indigo), Near (minZ) -> 255 (bright gold)
    // Gentle power curve expands contrast across visible near-to-mid surfaces
    const lin = Math.max(0, Math.min(1, (maxZ - zIdx) / span));
    const rampPos = Math.max(0, Math.min(255, Math.round(Math.pow(lin, 2.15) * 255)));
    const depthCol = DEPTH_RAMP_RGBA[rampPos];

    const sx = projSx[idx];
    const sy = projSy[idx];
    const rPx = projR[idx];
    const op = opacities[idx];
    const ox = idx & 3;
    const oy = (idx >> 2) & 3;
    const lut = GAUSS_LUTS[rPx];
    const stride = (rPx << 1) + 1;

    const dyStart = sy - rPx < 0 ? -sy : -rPx;
    const dyEnd = sy + rPx >= HEIGHT ? HEIGHT - 1 - sy : rPx;
    const dxStart = sx - rPx < 0 ? -sx : -rPx;
    const dxEnd = sx + rPx >= WIDTH ? WIDTH - 1 - sx : rPx;

    for (let dy = dyStart; dy <= dyEnd; dy++) {
      const py = sy + dy;
      const by = ((py + oy) & 3) << 2;
      const lutRow = (dy + rPx) * stride + rPx;
      const fbRow = py * WIDTH;
      for (let dx = dxStart; dx <= dxEnd; dx++) {
        const g = lut[lutRow + dx];
        if (g === 0) continue;
        const w = (op * g) >> 8;
        const px = sx + dx;
        if (w > BAYER4[by + ((px + ox) & 3)]) {
          rgba32[fbRow + px] = depthCol;
        }
      }
    }
  }
}

/** Paint Stage 3: Flat opaque discs (solid circles with PLOT, no Bayer dithering). */
function renderStageFlatDiscs(proj, rgba32) {
  const { scene, projSx, projSy, projR, sortedIdx, count } = proj;
  const pal = scene.paletteRgba;
  const colors = scene.colors;
  rgba32.fill(pal[0]);

  for (let i = 0; i < count; i++) {
    const idx = sortedIdx[i];
    const sx = projSx[idx];
    const sy = projSy[idx];
    const rPx = projR[idx];
    const col = pal[colors[idx]];
    const lut = GAUSS_LUTS[rPx];
    const stride = (rPx << 1) + 1;

    const dyStart = sy - rPx < 0 ? -sy : -rPx;
    const dyEnd = sy + rPx >= HEIGHT ? HEIGHT - 1 - sy : rPx;
    const dxStart = sx - rPx < 0 ? -sx : -rPx;
    const dxEnd = sx + rPx >= WIDTH ? WIDTH - 1 - sx : rPx;

    for (let dy = dyStart; dy <= dyEnd; dy++) {
      const py = sy + dy;
      const lutRow = (dy + rPx) * stride + rPx;
      const fbRow = py * WIDTH;
      for (let dx = dxStart; dx <= dxEnd; dx++) {
        if (lut[lutRow + dx] > 0) {
          rgba32[fbRow + sx + dx] = col;
        }
      }
    }
  }
}

/** Paint Stage 4 & Scrubber: Exact SuperFX Bayer-dithered Gaussians up to `limitCount` splats. */
function renderStageBayer(proj, rgba32, limitCount = proj.count) {
  const { scene, projSx, projSy, projR, sortedIdx, count } = proj;
  const pal = scene.paletteRgba;
  const colors = scene.colors;
  const opacities = scene.opacities;
  rgba32.fill(pal[0]);

  const end = Math.max(0, Math.min(count, limitCount));
  for (let i = 0; i < end; i++) {
    const idx = sortedIdx[i];
    const sx = projSx[idx];
    const sy = projSy[idx];
    const rPx = projR[idx];
    const col = pal[colors[idx]];
    const op = opacities[idx];
    const ox = idx & 3;
    const oy = (idx >> 2) & 3;
    const lut = GAUSS_LUTS[rPx];
    const stride = (rPx << 1) + 1;

    const dyStart = sy - rPx < 0 ? -sy : -rPx;
    const dyEnd = sy + rPx >= HEIGHT ? HEIGHT - 1 - sy : rPx;
    const dxStart = sx - rPx < 0 ? -sx : -rPx;
    const dxEnd = sx + rPx >= WIDTH ? WIDTH - 1 - sx : rPx;

    for (let dy = dyStart; dy <= dyEnd; dy++) {
      const py = sy + dy;
      const by = ((py + oy) & 3) << 2;
      const lutRow = (dy + rPx) * stride + rPx;
      const fbRow = py * WIDTH;
      for (let dx = dxStart; dx <= dxEnd; dx++) {
        const g = lut[lutRow + dx];
        if (g === 0) continue;
        const w = (op * g) >> 8;
        const px = sx + dx;
        if (w > BAYER4[by + ((px + ox) & 3)]) {
          rgba32[fbRow + px] = col;
        }
      }
    }
  }
}

export function createVisualExplainer({ onSelectScene, onInspectAssembly } = {}) {
  const els = {
    scenePills: document.getElementById("exp-scene-pills"),
    stageProject: document.getElementById("exp-stage-project"),
    stageDepth: document.getElementById("exp-stage-depth"),
    stageDiscs: document.getElementById("exp-stage-discs"),
    stageBayer: document.getElementById("exp-stage-bayer"),

    metaProject: document.getElementById("exp-meta-project"),
    metaDepth: document.getElementById("exp-meta-depth"),
    metaDiscs: document.getElementById("exp-meta-discs"),
    metaBayer: document.getElementById("exp-meta-bayer"),

    // Rotation Cost & Frame Budget widget
    rotPanel: document.getElementById("rot-explainer-panel"),
    rotSceneChip: document.getElementById("rot-scene-chip"),
    rotModeTabs: document.getElementById("rot-mode-tabs"),
    rotTotalMs: document.getElementById("rot-total-ms"),
    rotFpsBadge: document.getElementById("rot-fps-badge"),
    rotSharePill: document.getElementById("rot-share-pill"),
    rotScaleNote: document.getElementById("rot-scale-note"),
    rotBarTrack: document.getElementById("rot-bar-track"),
    rotSegRotate: document.getElementById("rot-seg-rotate"),
    rotSegRaster: document.getElementById("rot-seg-raster"),
    rotSegDma: document.getElementById("rot-seg-dma"),
    rotSegRotateTxt: document.getElementById("rot-seg-rotate-txt"),
    rotSegRasterTxt: document.getElementById("rot-seg-raster-txt"),
    rotSegDmaTxt: document.getElementById("rot-seg-dma-txt"),
    rotRefMarker: document.getElementById("rot-ref-marker"),
    rotRefLabel: document.getElementById("rot-ref-label"),
    rotTicks: document.getElementById("rot-ticks"),
    rotLegRotate: document.getElementById("rot-leg-rotate"),
    rotLegRasterLbl: document.getElementById("rot-leg-raster-lbl"),
    rotLegRaster: document.getElementById("rot-leg-raster"),
    rotLegDmaLbl: document.getElementById("rot-leg-dma-lbl"),
    rotLegDma: document.getElementById("rot-leg-dma"),
    rotVerdict: document.getElementById("rot-verdict"),
    rotFmultTotal: document.getElementById("rot-fmult-total"),
    rotFillRatio: document.getElementById("rot-fill-ratio"),
    rotMiniPts: document.getElementById("rot-mini-pts"),
    rotMiniGaus: document.getElementById("rot-mini-gaus"),
    rotMiniStock: document.getElementById("rot-mini-stock"),
    rotJumpAsm: document.getElementById("rot-jump-asm"),
    rotTryPointCloud: document.getElementById("rot-try-pointcloud"),

    splatGpu: document.getElementById("exp-splat-gpu"),
    splatBayerGrid: document.getElementById("exp-bayer-grid"),
    splatPlot: document.getElementById("exp-splat-plot"),
    opacitySlider: document.getElementById("exp-opacity-slider"),
    opacityVal: document.getElementById("exp-opacity-val"),
    radiusGroup: document.getElementById("exp-radius-group"),
    splatFormula: document.getElementById("exp-splat-formula"),
    splatStats: document.getElementById("exp-splat-stats"),

    scrubCanvas: document.getElementById("exp-scrub-canvas"),
    bucketCanvas: document.getElementById("exp-bucket-canvas"),
    scrubPlay: document.getElementById("exp-scrub-play"),
    scrubRange: document.getElementById("exp-scrub-range"),
    scrubReadout: document.getElementById("exp-scrub-readout"),
    bucketRangeLabel: document.getElementById("exp-bucket-range-label"),
  };

  // Bail gracefully if explainer markup is not on the page
  if (!els.stageProject || !els.splatGpu || !els.scrubCanvas) {
    return { setData() {}, setHwFps() {}, setScene() {}, setCamera() {} };
  }

  const stageCtxs = [
    els.stageProject.getContext("2d", { alpha: false }),
    els.stageDepth.getContext("2d", { alpha: false }),
    els.stageDiscs.getContext("2d", { alpha: false }),
    els.stageBayer.getContext("2d", { alpha: false }),
  ];
  const stageImgs = stageCtxs.map((c) => c.createImageData(WIDTH, HEIGHT));
  const stageRgbas = stageImgs.map((img) => new Uint32Array(img.data.buffer));

  const scrubCtx = els.scrubCanvas.getContext("2d", { alpha: false });
  const scrubImg = scrubCtx.createImageData(WIDTH, HEIGHT);
  const scrubRgba = new Uint32Array(scrubImg.data.buffer);

  const gpuCtx = els.splatGpu.getContext("2d");
  const plotCtx = els.splatPlot.getContext("2d");
  const bucketCtx = els.bucketCanvas ? els.bucketCanvas.getContext("2d") : null;

  const local = {
    splatsFile: null,
    sceneIdx: 0,
    yawIdx: 0,
    pitchIdx: 0,
    camDist: DEFAULT_CAM_DIST,
    proj: null,
    swatch: { idx: 4, r: 242, g: 193, b: 78, hex: "#F2C14E" },

    // Single-splat inspector state
    splatOp: 48,        // 0..64 (Q0.6 opacity, matching splats.bin)
    splatRadius: 7,     // discrete radius in GAUSS_LUTS[1..15]
    hoverCell: null,    // { dx, dy } when pointer hovers over SNES PLOT grid

    // Draw-order scrubber state
    scrubFrac: 0.68,    // 0..1 of depth-sorted splats
    playing: false,
    playRafId: 0,
    playLastTs: 0,

    // Frame budget & rotation breakdown state
    rotMode: "gaussian", // "gaussian" | "pointcloud" | "stock"
    hwGausFps: DEFAULT_SCENE_GAUS_FPS.slice(),
  };

  /* ---- Build Static 4x4 Bayer Matrix Cells ---- */
  const bayerCellEls = [];
  if (els.splatBayerGrid) {
    els.splatBayerGrid.innerHTML = "";
    for (let y = 0; y < 4; y++) {
      for (let x = 0; x < 4; x++) {
        const t = BAYER4[y * 4 + x];
        const cell = document.createElement("div");
        cell.className = "bayer-cell";
        cell.dataset.bx = String(x);
        cell.dataset.by = String(y);
        cell.dataset.thresh = String(t);
        cell.innerHTML = `<span>${t}</span>`;
        els.splatBayerGrid.appendChild(cell);
        bayerCellEls.push(cell);
      }
    }
  }

  /* ---- Scene Sync Pills ---- */
  function buildScenePills() {
    if (!els.scenePills || !local.splatsFile) return;
    els.scenePills.innerHTML = "";
    local.splatsFile.scenes.forEach((sc, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "seg-btn" + (idx === local.sceneIdx ? " active" : "");
      btn.textContent = SCENE_LABELS[idx] || sc.name;
      btn.addEventListener("click", () => {
        if (typeof onSelectScene === "function") {
          onSelectScene(idx);
        } else {
          api.setScene(idx);
        }
      });
      els.scenePills.appendChild(btn);
    });
  }

  function syncScenePills() {
    if (!els.scenePills) return;
    const btns = els.scenePills.querySelectorAll(".seg-btn");
    btns.forEach((b, i) => b.classList.toggle("active", i === local.sceneIdx));
  }

  /* ---- 1. 4-Stage Pipeline Rendering ---- */
  function renderPipeline() {
    const proj = local.proj;
    if (!proj) return;

    renderStageProject(proj, stageRgbas[0]);
    stageCtxs[0].putImageData(stageImgs[0], 0, 0);

    renderStageDepth(proj, stageRgbas[1]);
    stageCtxs[1].putImageData(stageImgs[1], 0, 0);

    renderStageFlatDiscs(proj, stageRgbas[2]);
    stageCtxs[2].putImageData(stageImgs[2], 0, 0);

    renderStageBayer(proj, stageRgbas[3], proj.count);
    stageCtxs[3].putImageData(stageImgs[3], 0, 0);

    if (els.metaProject) els.metaProject.textContent = `${proj.count.toLocaleString()} centers`;
    if (els.metaDepth) els.metaDepth.textContent = `buckets ${proj.maxZ}→${proj.minZ}`;
    if (els.metaDiscs) els.metaDiscs.textContent = `solid circles`;
    if (els.metaBayer) els.metaBayer.textContent = `Mode 3 PLOT`;
  }

  /* ---- 2. Single-Splat Inspector Rendering ---- */
  function renderSingleSplat() {
    const r = local.splatRadius;
    const op = local.splatOp;
    const side = 2 * r + 1;
    const rEff = r + 0.5;
    const rEff2 = rEff * rEff;
    const lut = GAUSS_LUTS[r];
    const { r: cr, g: cg, b: cb, hex, idx: palIdx } = local.swatch;

    // A) Smooth GPU Gaussian (continuous FP32 alpha over subtle dark checkerboard)
    const gw = els.splatGpu.width;
    const gh = els.splatGpu.height;
    const gpuImg = gpuCtx.createImageData(gw, gh);
    const gData = gpuImg.data;
    const half = gw / 2;
    const opNorm = op / 64;

    for (let py = 0; py < gh; py++) {
      const dy = ((py + 0.5) / gh - 0.5) * side;
      for (let px = 0; px < gw; px++) {
        const dx = ((px + 0.5) / gw - 0.5) * side;
        const d2 = dx * dx + dy * dy;
        const alpha = d2 <= rEff2 ? Math.exp((-2.0 * d2) / rEff2) * opNorm : 0;

        // Subtle dark checkerboard underneath to make alpha translucency unmistakable
        const chk = (((px >> 3) + (py >> 3)) & 1) === 0 ? 15 : 22;
        const br = chk;
        const bg = chk + 3;
        const bb = chk + 9;

        const outR = Math.round(br * (1 - alpha) + cr * alpha);
        const outG = Math.round(bg * (1 - alpha) + cg * alpha);
        const outB = Math.round(bb * (1 - alpha) + cb * alpha);

        const off = (py * gw + px) * 4;
        gData[off] = outR;
        gData[off + 1] = outG;
        gData[off + 2] = outB;
        gData[off + 3] = 255;
      }
    }
    gpuCtx.putImageData(gpuImg, 0, 0);

    // Subtle dashed support circle on GPU preview
    gpuCtx.save();
    gpuCtx.strokeStyle = "rgba(255, 255, 255, 0.14)";
    gpuCtx.lineWidth = 1;
    gpuCtx.setLineDash([3, 3]);
    gpuCtx.beginPath();
    gpuCtx.arc(half, gh / 2, (rEff / side) * gw, 0, Math.PI * 2);
    gpuCtx.stroke();
    gpuCtx.restore();

    // B) Actual SNES Mode 3 PLOT Pixel Grid
    const pw = els.splatPlot.width;
    const ph = els.splatPlot.height;
    const cellSize = pw / side;

    plotCtx.fillStyle = "#0b0e16";
    plotCtx.fillRect(0, 0, pw, ph);

    let plotted = 0;
    let supportPixels = 0;

    for (let dy = -r; dy <= r; dy++) {
      const rowIdx = dy + r;
      const by = (rowIdx & 3) << 2;
      for (let dx = -r; dx <= r; dx++) {
        const colIdx = dx + r;
        const gVal = lut[rowIdx * side + colIdx];
        const w = (op * gVal) >> 8;
        const thresh = BAYER4[by + (colIdx & 3)];
        const pass = gVal > 0 && w > thresh;

        const x0 = colIdx * cellSize;
        const y0 = rowIdx * cellSize;

        if (gVal > 0) {
          supportPixels++;
        }

        if (pass) {
          plotted++;
          plotCtx.fillStyle = hex;
          plotCtx.fillRect(Math.floor(x0), Math.floor(y0), Math.ceil(cellSize), Math.ceil(cellSize));
        } else if (gVal > 0) {
          // Subtle indicator of pixels inside Gaussian support that failed Bayer threshold
          plotCtx.fillStyle = "rgba(255, 255, 255, 0.035)";
          plotCtx.fillRect(Math.floor(x0), Math.floor(y0), Math.ceil(cellSize), Math.ceil(cellSize));
        }
      }
    }

    // Crisp pixel gridlines
    plotCtx.strokeStyle = "rgba(255, 255, 255, 0.08)";
    plotCtx.lineWidth = 1;
    plotCtx.beginPath();
    for (let i = 1; i < side; i++) {
      const pos = Math.round(i * cellSize) + 0.5;
      plotCtx.moveTo(pos, 0);
      plotCtx.lineTo(pos, ph);
      plotCtx.moveTo(0, pos);
      plotCtx.lineTo(pw, pos);
    }
    plotCtx.stroke();

    // Highlight hovered/inspected pixel (default to center pixel if not hovered)
    const insp = local.hoverCell || { dx: 0, dy: 0 };
    const iCol = insp.dx + r;
    const iRow = insp.dy + r;
    const iG = lut[iRow * side + iCol];
    const iW = (op * iG) >> 8;
    const iBx = iCol & 3;
    const iBy = iRow & 3;
    const iThresh = BAYER4[(iBy << 2) + iBx];
    const iPass = iG > 0 && iW > iThresh;

    if (local.hoverCell) {
      plotCtx.strokeStyle = iPass ? "#ffffff" : "#f2c14e";
      plotCtx.lineWidth = 2;
      plotCtx.strokeRect(
        iCol * cellSize + 1,
        iRow * cellSize + 1,
        Math.max(2, cellSize - 2),
        Math.max(2, cellSize - 2)
      );
    }

    // C) Update 4x4 Bayer Matrix Cells
    const centerW = (op * 64) >> 8; // Peak weight at splat center (g = 64)
    const activeW = local.hoverCell ? iW : centerW;
    bayerCellEls.forEach((cell) => {
      const t = Number(cell.dataset.thresh);
      const bx = Number(cell.dataset.bx);
      const by = Number(cell.dataset.by);
      const passes = activeW > t;
      const isFocused = Boolean(local.hoverCell && bx === iBx && by === iBy);
      cell.classList.toggle("pass", passes);
      cell.classList.toggle("focused", isFocused);
      // Subtle intensity tint proportional to threshold (0..15)
      const bgAlpha = passes ? 0.24 + (1 - t / 15) * 0.22 : 0.04 + (t / 15) * 0.08;
      cell.style.background = passes
        ? `rgba(${cr}, ${cg}, ${cb}, ${bgAlpha.toFixed(2)})`
        : `rgba(139, 128, 249, ${bgAlpha.toFixed(2)})`;
    });

    // D) Update Readouts
    const pct = Math.round((op / 64) * 100);
    if (els.opacityVal) {
      els.opacityVal.textContent = `${pct}% (op=${op}/64)`;
    }
    if (els.splatFormula) {
      const verdict = iPass
        ? `<span class="verdict-plot">PLOT #${palIdx}</span>`
        : `<span class="verdict-skip">SKIP</span>`;
      const pxLabel = local.hoverCell ? `px(${insp.dx >= 0 ? "+" : ""}${insp.dx},${insp.dy >= 0 ? "+" : ""}${insp.dy})` : `center(0,0)`;
      els.splatFormula.innerHTML =
        `<span class="formula-tag">${pxLabel}</span> ` +
        `<code>((${op} × ${iG}) &gt;&gt; 8) = <strong>${iW}</strong> ${iW > iThresh ? "&gt;" : "≤"} BAYER[${iBy},${iBx}]=<strong>${iThresh}</strong></code> ` +
        `→ ${verdict}`;
    }
    if (els.splatStats) {
      const fillPct = supportPixels > 0 ? Math.round((plotted / supportPixels) * 100) : 0;
      els.splatStats.innerHTML =
        `<span><strong>${plotted}</strong> / ${supportPixels} disc px plotted (${fillPct}%)</span>` +
        `<span>${side}×${side} box · <span class="swatch-dot" style="background:${hex}"></span>CGRAM #${palIdx}</span>`;
    }
  }

  /* ---- 3. Back-to-Front Draw-Order Scrubber & 256-Bucket Histogram ---- */
  function renderScrubber() {
    const proj = local.proj;
    if (!proj) return;

    const drawn = Math.round(local.scrubFrac * proj.count);
    renderStageBayer(proj, scrubRgba, drawn);
    scrubCtx.putImageData(scrubImg, 0, 0);

    // Determine active Z-bucket
    let activeZ = proj.maxZ;
    if (drawn > 0) {
      activeZ = proj.sortedZ[drawn - 1];
    }

    const pct = Math.round(local.scrubFrac * 100);
    if (els.scrubReadout) {
      if (drawn === 0) {
        els.scrubReadout.innerHTML =
          `<span><strong>0</strong> / ${proj.count.toLocaleString()} splats (0%)</span>` +
          `<span>Framebuffer cleared · waiting at bucket <strong>#${proj.maxZ}</strong></span>`;
      } else {
        els.scrubReadout.innerHTML =
          `<span><strong>${drawn.toLocaleString()}</strong> / ${proj.count.toLocaleString()} splats (${pct}%)</span>` +
          `<span>Active Z-bucket: <strong class="gold">#${activeZ}</strong> (far ${proj.maxZ} → near ${proj.minZ})</span>`;
      }
    }

    if (els.bucketRangeLabel) {
      els.bucketRangeLabel.textContent = `far #${proj.maxZ} → near #${proj.minZ}`;
    }

    renderBucketHistogram(proj, drawn, activeZ);
  }

  function renderBucketHistogram(proj, drawn, activeZ) {
    if (!bucketCtx || !els.bucketCanvas) return;
    const w = els.bucketCanvas.width;
    const h = els.bucketCanvas.height;
    bucketCtx.clearRect(0, 0, w, h);
    bucketCtx.fillStyle = "#0b0e16";
    bucketCtx.fillRect(0, 0, w, h);

    const { bucketCounts, minZ, maxZ } = proj;
    const span = Math.max(1, maxZ - minZ + 1);

    let maxCount = 1;
    for (let z = minZ; z <= maxZ; z++) {
      if (bucketCounts[z] > maxCount) maxCount = bucketCounts[z];
    }

    const padX = 4;
    const padY = 4;
    const usableW = w - padX * 2;
    const usableH = h - padY * 2;
    const barW = usableW / span;

    // Draw bars from far (maxZ, left) to near (minZ, right)
    for (let i = 0; i < span; i++) {
      const z = maxZ - i;
      const cnt = bucketCounts[z];
      const x = padX + i * barW;
      if (cnt === 0) continue;

      const bh = Math.max(2, (cnt / maxCount) * usableH);
      const y = h - padY - bh;

      const isDrawn = drawn > 0 && z >= activeZ;
      if (isDrawn) {
        const rampIdx = Math.max(0, Math.min(255, Math.round((i / Math.max(1, span - 1)) * 255)));
        const col32 = DEPTH_RAMP_RGBA[rampIdx];
        const r = col32 & 0xff;
        const g = (col32 >> 8) & 0xff;
        const b = (col32 >> 16) & 0xff;
        bucketCtx.fillStyle = `rgb(${r},${g},${b})`;
      } else {
        bucketCtx.fillStyle = "rgba(152, 162, 179, 0.22)";
      }
      bucketCtx.fillRect(x, y, Math.max(1, barW - 0.6), bh);
    }

    // Playhead line at active Z-bucket
    const playIdx = drawn === 0 ? 0 : maxZ - activeZ;
    const px = padX + ((playIdx + 0.5) / span) * usableW;
    bucketCtx.fillStyle = "#f2c14e";
    bucketCtx.fillRect(Math.round(px) - 1, 1, 2, h - 2);
  }

  /* ---- Scrubber Play / Pause Animation ---- */
  function syncPlayButton() {
    if (!els.scrubPlay) return;
    els.scrubPlay.classList.toggle("active", local.playing);
    els.scrubPlay.setAttribute("aria-pressed", String(local.playing));
    els.scrubPlay.innerHTML = local.playing
      ? `<span class="play-icon" aria-hidden="true">❚❚</span><span>Pause</span>`
      : `<span class="play-icon" aria-hidden="true">▶</span><span>${local.scrubFrac >= 0.999 ? "Replay" : "Play"}</span>`;
  }

  function stopPlayback() {
    local.playing = false;
    if (local.playRafId) {
      cancelAnimationFrame(local.playRafId);
      local.playRafId = 0;
    }
    syncPlayButton();
  }

  function playStep(ts) {
    if (!local.playing) return;
    if (local.playLastTs === 0) local.playLastTs = ts;
    const dt = Math.min(0.05, (ts - local.playLastTs) / 1000);
    local.playLastTs = ts;

    // Complete 0 -> 100% sweep in ~3.6 seconds
    local.scrubFrac = Math.min(1, local.scrubFrac + dt / 3.6);
    if (els.scrubRange) {
      els.scrubRange.value = String(Math.round(local.scrubFrac * 1000));
    }
    renderScrubber();

    if (local.scrubFrac >= 1) {
      stopPlayback();
      return;
    }
    local.playRafId = requestAnimationFrame(playStep);
  }

  function togglePlayback() {
    if (local.playing) {
      stopPlayback();
      return;
    }
    if (local.scrubFrac >= 0.999) {
      local.scrubFrac = 0;
      if (els.scrubRange) els.scrubRange.value = "0";
      renderScrubber();
    }
    local.playing = true;
    local.playLastTs = 0;
    syncPlayButton();
    local.playRafId = requestAnimationFrame(playStep);
  }

  /* ---- Wire Controls ---- */
  if (els.opacitySlider) {
    els.opacitySlider.value = String(local.splatOp);
    els.opacitySlider.addEventListener("input", () => {
      local.splatOp = Math.max(0, Math.min(64, parseInt(els.opacitySlider.value, 10) || 0));
      renderSingleSplat();
    });
  }

  if (els.radiusGroup) {
    els.radiusGroup.querySelectorAll("[data-splat-r]").forEach((btn) => {
      btn.addEventListener("click", () => {
        local.splatRadius = parseInt(btn.dataset.splatR, 10) || 7;
        local.hoverCell = null;
        els.radiusGroup.querySelectorAll("[data-splat-r]").forEach((b) =>
          b.classList.toggle("active", b === btn)
        );
        renderSingleSplat();
      });
    });
  }

  // Hover / tap pixel inspection on the SNES PLOT splat canvas
  if (els.splatPlot) {
    const inspectPointer = (e) => {
      const rect = els.splatPlot.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const side = 2 * local.splatRadius + 1;
      const col = Math.floor(((e.clientX - rect.left) / rect.width) * side);
      const row = Math.floor(((e.clientY - rect.top) / rect.height) * side);
      if (col >= 0 && col < side && row >= 0 && row < side) {
        const dx = col - local.splatRadius;
        const dy = row - local.splatRadius;
        if (!local.hoverCell || local.hoverCell.dx !== dx || local.hoverCell.dy !== dy) {
          local.hoverCell = { dx, dy };
          renderSingleSplat();
        }
      }
    };
    els.splatPlot.addEventListener("pointermove", inspectPointer);
    els.splatPlot.addEventListener("pointerdown", inspectPointer);
    els.splatPlot.addEventListener("pointerleave", () => {
      if (local.hoverCell) {
        local.hoverCell = null;
        renderSingleSplat();
      }
    });
  }

  if (els.scrubRange) {
    els.scrubRange.value = String(Math.round(local.scrubFrac * 1000));
    els.scrubRange.addEventListener("input", () => {
      if (local.playing) stopPlayback();
      local.scrubFrac = (parseInt(els.scrubRange.value, 10) || 0) / 1000;
      syncPlayButton();
      renderScrubber();
    });
  }

  if (els.scrubPlay) {
    els.scrubPlay.addEventListener("click", togglePlayback);
    syncPlayButton();
  }

  /* ---- 4. Rotation Cost & Live Frame Budget Breakdown ---- */
  function setRotMode(mode) {
    local.rotMode = mode;
    if (els.rotModeTabs) {
      els.rotModeTabs.querySelectorAll("[data-rot-mode]").forEach((btn) => {
        const active = btn.dataset.rotMode === mode;
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-selected", String(active));
      });
    }
    renderRotationBudget();
  }

  function renderRotationBudget() {
    if (!els.rotPanel) return;

    const sc = local.splatsFile ? local.splatsFile.scenes[local.sceneIdx] : null;
    const sceneName = SCENE_LABELS[local.sceneIdx] || (sc ? sc.name : "Vision Pro");
    const n = sc ? sc.numSplats : 1016;
    const gausFps = local.hwGausFps[local.sceneIdx] || DEFAULT_SCENE_GAUS_FPS[local.sceneIdx] || 6.8;

    // Grounded SuperFX GSU-2 (21.47 MHz) cycle budget from rom/src/gsu_3dgs.asm:
    // ~130 cycles/splat (~6.1 us/splat) for zero-ROMBR ROM stream, 8-FMULT rotate, SRAM INV_Z project, cull, & bucket link.
    const rotMs = Math.max(4, Math.round(n * 0.0061));
    const dmaMs = local.sceneIdx === 2 ? 33 : 19; // dirty 2D tile-box clear + adaptive 1-VBlank (<=10 cols) / 2-VBlank VRAM DMA
    const gausTotalMs = Math.round(1000 / gausFps);
    const gausRasterMs = Math.max(45, gausTotalMs - rotMs - dmaMs);

    // Point Cloud (X) skips the Gaussian disc loop (dedicated Block 10 2x2 center-dot PLOT)
    const ptsFps = DEFAULT_SCENE_PTS_FPS[local.sceneIdx] || (1000 / (rotMs + Math.round(10 + n * 0.008) + dmaMs));
    const ptsTotalMs = Math.round(1000 / ptsFps);
    const ptsRasterMs = Math.max(6, ptsTotalMs - rotMs - dmaMs);

    // Stock 3.58 MHz SNES 5A22 CPU (no 16x16 multiply, no hardware PLOT bitplane packer)
    const stockRotMs = Math.round(n * 0.155);
    const stockRasterMs = Math.round(gausRasterMs * 18);
    const stockTotalMs = stockRotMs + stockRasterMs + dmaMs;
    const stockFps = 1000 / stockTotalMs;

    if (els.rotSceneChip) {
      els.rotSceneChip.textContent = `${sceneName} · ${n.toLocaleString()} splats`;
    }
    if (els.rotFmultTotal) {
      els.rotFmultTotal.textContent = `${(n * 11).toLocaleString()} FMULTs / frame`;
    }
    if (els.rotFillRatio) {
      const ratio = (gausRasterMs / Math.max(1, rotMs)).toFixed(1);
      els.rotFillRatio.textContent = `Disc fill is ${ratio}× rotation`;
    }
    if (els.rotMiniPts) els.rotMiniPts.textContent = `~${ptsFps.toFixed(1)} FPS`;
    if (els.rotMiniGaus) els.rotMiniGaus.textContent = `${gausFps.toFixed(1)} FPS`;
    if (els.rotMiniStock) {
      els.rotMiniStock.textContent = stockFps < 0.5 ? "< 0.5 FPS" : `${stockFps.toFixed(1)} FPS`;
    }

    const mode = local.rotMode;
    let totalMs = gausTotalMs;
    let fpsLabel = `${gausFps.toFixed(1)} FPS`;
    let segRot = rotMs;
    let segRas = gausRasterMs;
    let segDma = dmaMs;
    let maxScale = 160;
    let ticks = ["0 ms", "40 ms", "80 ms", "120 ms", "160 ms"];
    let scaleNote = "Scale: 0–160 ms SuperFX frame window";
    let rasterLabel = "Bayer Gaussian discs";
    let dmaLabel = "Clear FB & VRAM DMA";
    let verdict = "";
    let shareText = "";

    const isStock = mode === "stock";
    els.rotPanel.classList.toggle("is-stock-mode", isStock);

    if (mode === "gaussian") {
      const rotPct = Math.max(1, Math.round((rotMs / gausTotalMs) * 100));
      shareText = `3D rotation: ${rotPct}% of frame`;
      verdict =
        `For ${sceneName}'s ${n.toLocaleString()} splats, 3D rotation, projection, culling, and bucket sorting take just ~${rotMs} ms (${rotPct}%). ` +
        `Filling overlapping Bayer-dithered discs takes ~${gausRasterMs} ms—the real bottleneck.`;
    } else if (mode === "pointcloud") {
      totalMs = ptsTotalMs;
      fpsLabel = `${ptsFps.toFixed(1)} FPS`;
      segRot = rotMs;
      segRas = ptsRasterMs;
      segDma = dmaMs;
      const rotPct = Math.max(1, Math.round((rotMs / ptsTotalMs) * 100));
      shareText = `3D rotation: still ${rotMs} ms (${rotPct}%)`;
      rasterLabel = "2×2 point PLOT";
      verdict =
        `Pressing X skips the Bayer disc loop completely. The ~${rotMs} ms 3D transform pass is unchanged, ` +
        `pixel plotting drops from ~${gausRasterMs} ms to ~${ptsRasterMs} ms, and framerate jumps from ${gausFps.toFixed(1)} to ~${ptsFps.toFixed(1)} FPS.`;
    } else {
      totalMs = stockTotalMs;
      fpsLabel = stockFps < 0.5 ? "< 0.5 FPS" : `${stockFps.toFixed(1)} FPS`;
      segRot = stockRotMs;
      segRas = stockRasterMs;
      segDma = dmaMs;
      maxScale = Math.max(2200, Math.ceil((stockTotalMs * 1.06) / 400) * 400);
      ticks = [
        "0 ms",
        `${Math.round(maxScale * 0.25)} ms`,
        `${Math.round(maxScale * 0.5)} ms`,
        `${Math.round(maxScale * 0.75)} ms`,
        `${maxScale.toLocaleString()} ms`,
      ];
      scaleNote = `Scale zoomed out to 0–${maxScale.toLocaleString()} ms (6× slower clock, no FMULT/PLOT)`;
      rasterLabel = "Software 8-bitplane fill";
      shareText = `Rotation alone: ~${stockRotMs} ms`;
      verdict =
        `Without a 16×16 hardware multiplier, a stock 3.58 MHz SNES burns ~${stockRotMs} ms just rotating ${n.toLocaleString()} points—` +
        `${stockRotMs >= gausTotalMs ? "longer than an entire rendered SuperFX frame" : "nearly a full SuperFX frame"} before plotting a single 8-bitplane pixel.`;
    }

    if (els.rotTotalMs) els.rotTotalMs.textContent = `~${totalMs.toLocaleString()} ms / frame`;
    if (els.rotFpsBadge) {
      els.rotFpsBadge.textContent = fpsLabel;
      els.rotFpsBadge.className =
        "rot-fps-badge" +
        (mode === "pointcloud" ? " is-fast" : mode === "stock" ? " is-slow" : "");
    }
    if (els.rotSharePill) els.rotSharePill.textContent = shareText;
    if (els.rotScaleNote) els.rotScaleNote.textContent = scaleNote;

    const rotPctW = Math.min(100, (segRot / maxScale) * 100);
    const rasPctW = Math.min(100 - rotPctW, (segRas / maxScale) * 100);
    const dmaPctW = Math.min(100 - rotPctW - rasPctW, (segDma / maxScale) * 100);

    const setSeg = (segEl, txtEl, pctW, label) => {
      if (!segEl) return;
      segEl.style.width = `${Math.max(1.4, pctW).toFixed(2)}%`;
      if (txtEl) {
        txtEl.textContent = label;
        txtEl.style.opacity = pctW >= 10.5 ? "1" : "0";
      }
    };

    setSeg(els.rotSegRotate, els.rotSegRotateTxt, rotPctW, `${segRot} ms`);
    setSeg(els.rotSegRaster, els.rotSegRasterTxt, rasPctW, `${segRas.toLocaleString()} ms`);
    setSeg(els.rotSegDma, els.rotSegDmaTxt, dmaPctW, `${segDma} ms`);

    if (els.rotRefMarker) {
      els.rotRefMarker.hidden = !isStock;
      if (isStock) {
        const refPct = Math.min(92, (gausTotalMs / maxScale) * 100);
        els.rotRefMarker.style.left = `${refPct.toFixed(2)}%`;
        if (els.rotRefLabel) {
          els.rotRefLabel.textContent = `Full SuperFX frame (~${gausTotalMs} ms)`;
        }
      }
    }

    if (els.rotTicks) {
      const spans = els.rotTicks.querySelectorAll("span");
      ticks.forEach((t, i) => {
        if (spans[i]) spans[i].textContent = t;
      });
    }

    if (els.rotLegRotate) els.rotLegRotate.textContent = `~${segRot} ms`;
    if (els.rotLegRasterLbl) els.rotLegRasterLbl.innerHTML = `<strong>${rasterLabel}</strong>`;
    if (els.rotLegRaster) els.rotLegRaster.textContent = `~${segRas.toLocaleString()} ms`;
    if (els.rotLegDmaLbl) els.rotLegDmaLbl.innerHTML = `<strong>${dmaLabel}</strong>`;
    if (els.rotLegDma) els.rotLegDma.textContent = `~${segDma} ms`;
    if (els.rotVerdict) els.rotVerdict.textContent = verdict;
    if (els.rotTryPointCloud) {
      els.rotTryPointCloud.textContent =
        mode === "pointcloud" ? "Back to Gaussian Blend →" : "Compare Point Cloud (X) →";
    }
  }

  if (els.rotModeTabs) {
    els.rotModeTabs.querySelectorAll("[data-rot-mode]").forEach((btn) => {
      btn.addEventListener("click", () => setRotMode(btn.dataset.rotMode));
    });
  }

  if (els.rotJumpAsm) {
    els.rotJumpAsm.addEventListener("click", () => {
      if (typeof onInspectAssembly === "function") {
        onInspectAssembly(0);
      }
    });
  }

  if (els.rotTryPointCloud) {
    els.rotTryPointCloud.addEventListener("click", () => {
      setRotMode(local.rotMode === "pointcloud" ? "gaussian" : "pointcloud");
    });
  }

  /* ---- Recompute Projection & Redraw ---- */
  function recomputeAndRender() {
    if (!local.splatsFile) return;
    const sc = local.splatsFile.scenes[local.sceneIdx];
    if (!sc) return;

    local.proj = projectAndSortScene(sc, {
      yawIdx: local.yawIdx,
      pitchIdx: local.pitchIdx,
      camDist: local.camDist,
      focalPx: local.splatsFile.focalPx,
    });
    local.swatch = pickRepresentativeColor(sc);

    syncScenePills();
    renderPipeline();
    renderRotationBudget();
    renderSingleSplat();
    renderScrubber();
  }

  // Render initial Single-Splat Inspector & Rotation Budget immediately even before splats.bin arrives
  renderRotationBudget();
  renderSingleSplat();

  const api = {
    setData(splatsFile) {
      local.splatsFile = splatsFile;
      local.camDist = splatsFile.camDist || DEFAULT_CAM_DIST;
      buildScenePills();
      recomputeAndRender();
    },
    setHwFps(hwFpsList) {
      if (Array.isArray(hwFpsList) && hwFpsList.length) {
        local.hwGausFps = hwFpsList.map((row, idx) =>
          row && typeof row.gaus === "number" ? row.gaus : DEFAULT_SCENE_GAUS_FPS[idx] || 6.8
        );
        renderRotationBudget();
      }
    },
    setScene(sceneIdx, opts = {}) {
      if (!local.splatsFile) return;
      const len = local.splatsFile.scenes.length;
      local.sceneIdx = ((sceneIdx % len) + len) % len;
      if (typeof opts.yawIdx === "number") local.yawIdx = opts.yawIdx;
      if (typeof opts.pitchIdx === "number") local.pitchIdx = opts.pitchIdx;
      if (typeof opts.camDist === "number") local.camDist = opts.camDist;
      recomputeAndRender();
    },
    setCamera(yawIdx, pitchIdx, camDist) {
      if (!local.splatsFile) return;
      if (
        local.yawIdx === yawIdx &&
        local.pitchIdx === pitchIdx &&
        local.camDist === camDist
      ) {
        return;
      }
      local.yawIdx = yawIdx;
      local.pitchIdx = pitchIdx;
      local.camDist = camDist;
      recomputeAndRender();
    },
  };

  return api;
}
