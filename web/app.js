/**
 * Interactive Web App for SNES 3DGS
 * Loads ./ml/out/splats.bin, ./rom/out/hud_font.bin, ./ml/out/metrics.json,
 * and ./rom/out/rom_metrics.json with zero external dependencies.
 */

import {
  WIDTH,
  HEIGHT,
  DEFAULT_CAM_DIST,
  MIN_CAM_DIST,
  MAX_CAM_DIST,
  VFX_MODES,
  PALETTE_TINTS,
  parseSplatsBin,
  parseHudFont,
  createRenderScratch,
  renderSceneIndices,
  blitViewportRgba,
  composeMode3Screen,
  bgr555ToHex,
} from "./gsu3dgs.js";
import { createVisualExplainer } from "./explainer.js";
import { createSnesCodeTour } from "./code_tour.js";

// Real cycle-accurate bsnes SuperFX GSU-2 measured frame rates (NTSC 60.0988 Hz)
const DEFAULT_HW_FPS = [
  { gaus: 6.68, pts: 18.44 }, // Vision Pro (1,016 splats)
  { gaus: 7.51, pts: 30.05 }, // Iced Boba (764 splats — locked 2-VBlank 30 FPS PTS!)
  { gaus: 6.27, pts: 12.23 }, // Mario (1,532 splats)
  { gaus: 8.59, pts: 15.02 }, // Link (1,496 splats — locked 7-VBl GAUS / 4-VBl PTS)
];

const SCENE_LABELS = ["Vision Pro", "Iced Boba", "Mario", "Link"];

const state = {
  splatsFile: null,
  hudTiles: null,
  metrics: null,
  romMetrics: null,
  hwFps: DEFAULT_HW_FPS.map((x) => ({ ...x })),

  sceneIdx: 0,
  yawFloat: 0,
  pitchFloat: 0,
  camDist: DEFAULT_CAM_DIST,
  renderMode: 0,      // 0 = Gaussians, 1 = Point cloud
  vfxMode: 0,         // 0 = Clean (OFF default!), 1..6 = Relight..Morph
  vfxPhaseFloat: 0,   // 0..255 animation clock (+4 / GSU frame)
  vfxAuto: true,      // Auto-orbit light (Relight) or auto-sweep plane (Slice)
  lightManualPhase: 64,
  sliceManualY: 0,
  paletteTintIdx: 0,  // 0 = original, 1 = hologram, 2 = thermal
  autoOrbit: true,
  hudMode: true,      // true = 256x224 Mode 3 HUD, false = 160x128 raw viewport
  crtOn: false,
  cadence: "1993",    // "1993" (~7 FPS SuperFX pace) | "60" (60 FPS)

  visibleSplats: 0,
  activePaletteSceneIdx: 0,
  dirty: true,
  selectedSwatch: 4,

  held: { up: false, down: false, left: false, right: false, l: false, r: false },

  ablationView: "vision_pro", // "vision_pro" | "iced_boba" | "all"
  ablationMetric: "psnr_db",  // "psnr_db" | "ssim"
};

const scratch = createRenderScratch(2048, WIDTH, HEIGHT);
let activateArchTab = null;
const explainer = createVisualExplainer({
  onSelectScene: (idx) => selectScene(idx),
  onInspectAssembly: (stepIdx = 0) => {
    if (typeof activateArchTab === "function") {
      activateArchTab("assembly", stepIdx);
    }
  },
});
const codeTour = createSnesCodeTour(document.getElementById("code-tour-root"));

const el = {
  canvas: document.getElementById("gsu-canvas"),
  viewportFrame: document.getElementById("viewport-frame"),
  loadingOverlay: document.getElementById("loading-overlay"),
  sceneBar: document.getElementById("scene-bar"),

  btnViewHud: document.getElementById("btn-view-hud"),
  btnViewRaw: document.getElementById("btn-view-raw"),
  btnCadence1993: document.getElementById("btn-cadence-1993"),
  btnCadence60: document.getElementById("btn-cadence-60"),
  btnTintToggle: document.getElementById("btn-tint-toggle"),
  tintLabel: document.getElementById("tint-label"),
  btnCrtToggle: document.getElementById("btn-crt-toggle"),

  fxPills: document.getElementById("fx-pills"),
  fxTune: document.getElementById("fx-tune"),
  fxTuneLabel: document.getElementById("fx-tune-label"),
  fxTuneSlider: document.getElementById("fx-tune-slider"),
  fxTuneVal: document.getElementById("fx-tune-val"),
  fxTuneAuto: document.getElementById("fx-tune-auto"),

  telSplats: document.getElementById("tel-splats"),
  telOrbit: document.getElementById("tel-orbit"),
  telFps: document.getElementById("tel-fps"),
  telMode: document.getElementById("tel-mode"),

  padSelect: document.getElementById("pad-select"),
  padStart: document.getElementById("pad-start"),
  padX: document.getElementById("pad-x"),
  padY: document.getElementById("pad-y"),
  padB: document.getElementById("pad-b"),

  cgramGrid: document.getElementById("cgram-grid"),
  cgramPreview: document.getElementById("cgram-preview"),
  cgramReadout: document.getElementById("cgram-readout"),

  icacheB0Val: document.getElementById("icache-b0-val"),
  icacheB1Val: document.getElementById("icache-b1-val"),
  icacheB2Val: document.getElementById("icache-b2-val"),
  icacheB0Fill: document.getElementById("icache-b0-fill"),
  icacheB1Fill: document.getElementById("icache-b1-fill"),
  icacheB2Fill: document.getElementById("icache-b2-fill"),

  ablationChart: document.getElementById("ablation-chart"),
  ablationLegend: document.getElementById("ablation-legend"),
  ablationReadout: document.getElementById("ablation-readout"),
  ablationTableBody: document.getElementById("ablation-table-body"),
};

const ctx = el.canvas.getContext("2d", { alpha: false });
const img256 = ctx.createImageData(256, 224);
const rgba256 = new Uint32Array(img256.data.buffer);
const img160 = ctx.createImageData(WIDTH, HEIGHT);
const rgba160 = new Uint32Array(img160.data.buffer);

function currentScene() {
  return state.splatsFile ? state.splatsFile.scenes[state.sceneIdx] : null;
}

function nextSceneOfCurrent() {
  if (!state.splatsFile) return null;
  const scenes = state.splatsFile.scenes;
  return scenes[(state.sceneIdx + 1) % scenes.length];
}

function activeTintKey() {
  return (PALETTE_TINTS[state.paletteTintIdx] || PALETTE_TINTS[0]).key;
}

function activePaletteBundle(sceneIdxOverride = null) {
  if (!state.splatsFile) return null;
  const idx = sceneIdxOverride !== null ? sceneIdxOverride : state.activePaletteSceneIdx;
  const sc = state.splatsFile.scenes[idx] || currentScene();
  if (!sc) return null;
  const tintKey = activeTintKey();
  if (state.vfxMode === 6 && sc.morphData) {
    return (sc.morphData.tintedPalettes && sc.morphData.tintedPalettes[tintKey]) || {
      palette555: sc.morphData.palette555,
      paletteRgb: sc.morphData.paletteRgb,
      paletteRgba: sc.morphData.paletteRgba,
    };
  }
  return (sc.tintedPalettes && sc.tintedPalettes[tintKey]) || {
    palette555: sc.palette555,
    paletteRgb: sc.paletteRgb,
    paletteRgba: sc.paletteRgba,
  };
}

function isVfxAnimating() {
  if (state.vfxMode === 0) return false;
  if ((state.vfxMode === 1 || state.vfxMode === 5) && !state.vfxAuto) return false;
  return true;
}

function syncFxTuneUI(liveLightPhase = null, liveCutY = null) {
  if (!el.fxTune || !el.fxTuneSlider || !el.fxTuneLabel || !el.fxTuneVal || !el.fxTuneAuto) return;
  const tunable = state.vfxMode === 1 || state.vfxMode === 5;
  el.fxTune.hidden = !tunable;
  if (!tunable) return;

  el.fxTuneAuto.classList.toggle("active", state.vfxAuto);
  el.fxTuneAuto.setAttribute("aria-pressed", String(state.vfxAuto));

  if (state.vfxMode === 1) {
    el.fxTuneLabel.textContent = "Light Angle";
    el.fxTuneSlider.min = "0";
    el.fxTuneSlider.max = "255";
    el.fxTuneSlider.step = "1";
    const ph = state.vfxAuto
      ? ((liveLightPhase ?? Math.round(state.vfxPhaseFloat)) & 255)
      : (state.lightManualPhase & 255);
    if (document.activeElement !== el.fxTuneSlider) {
      el.fxTuneSlider.value = String(ph);
    }
    const deg = Math.round((ph / 256) * 360);
    el.fxTuneVal.textContent = `${String(deg).padStart(3, "0")}°`;
  } else if (state.vfxMode === 5) {
    el.fxTuneLabel.textContent = "Slice Height";
    el.fxTuneSlider.min = "-12000";
    el.fxTuneSlider.max = "12000";
    el.fxTuneSlider.step = "200";
    const cy = state.vfxAuto ? (liveCutY ?? 0) : state.sliceManualY;
    if (document.activeElement !== el.fxTuneSlider) {
      el.fxTuneSlider.value = String(cy);
    }
    const norm = (cy / 16384).toFixed(2);
    el.fxTuneVal.textContent = `Y ${cy >= 0 ? "+" : ""}${norm}`;
  }
}

function setVfxMode(modeIdx) {
  const prevVfx = state.vfxMode;
  const len = VFX_MODES.length;
  state.vfxMode = ((modeIdx % len) + len) % len;
  state.vfxPhaseFloat = 0;
  state.vfxAuto = true;
  if (prevVfx === 6 || state.vfxMode === 6 || state.activePaletteSceneIdx !== state.sceneIdx) {
    state.activePaletteSceneIdx = state.sceneIdx;
    buildCgramGrid();
  }
  syncControlsUI();
  renderFrameNow();
}

function cyclePaletteTint() {
  state.paletteTintIdx = (state.paletteTintIdx + 1) % PALETTE_TINTS.length;
  syncControlsUI();
  buildCgramGrid();
  renderFrameNow();
}

function activeHwFps() {
  const row = state.hwFps[state.sceneIdx] || { gaus: 7.0, pts: 13.0 };
  return state.renderMode === 1 ? row.pts : row.gaus;
}

function configureCanvasSize() {
  if (state.hudMode) {
    if (el.canvas.width !== 256 || el.canvas.height !== 224) {
      el.canvas.width = 256;
      el.canvas.height = 224;
    }
    el.viewportFrame.classList.remove("raw-mode");
  } else {
    if (el.canvas.width !== WIDTH || el.canvas.height !== HEIGHT) {
      el.canvas.width = WIDTH;
      el.canvas.height = HEIGHT;
    }
    el.viewportFrame.classList.add("raw-mode");
  }
  el.btnViewHud.classList.toggle("active", state.hudMode);
  el.btnViewRaw.classList.toggle("active", !state.hudMode);
  state.dirty = true;
}

function syncControlsUI() {
  el.btnCadence1993.classList.toggle("active", state.cadence === "1993");
  el.btnCadence60.classList.toggle("active", state.cadence === "60");
  el.btnCrtToggle.classList.toggle("active", state.crtOn);
  el.btnCrtToggle.setAttribute("aria-pressed", String(state.crtOn));
  el.viewportFrame.classList.toggle("crt-on", state.crtOn);

  const tintKey = activeTintKey();
  if (el.btnTintToggle && el.tintLabel) {
    el.btnTintToggle.classList.toggle("active", tintKey !== "original");
    el.btnTintToggle.classList.toggle("tint-hologram", tintKey === "hologram");
    el.btnTintToggle.classList.toggle("tint-thermal", tintKey === "thermal");
    el.btnTintToggle.setAttribute("aria-pressed", String(tintKey !== "original"));
    el.tintLabel.textContent =
      tintKey === "original" ? "Tint" : (PALETTE_TINTS[state.paletteTintIdx]?.label || "Tint");
  }

  el.padStart.classList.toggle("active", state.autoOrbit);
  el.padX.classList.toggle("active", state.renderMode === 1);
  if (el.padY) {
    el.padY.classList.toggle("active", state.vfxMode > 0);
  }

  if (el.fxPills) {
    const pills = el.fxPills.querySelectorAll(".fx-pill");
    pills.forEach((p) => {
      const active = Number(p.dataset.vfx) === state.vfxMode;
      p.classList.toggle("active", active);
      p.setAttribute("aria-selected", String(active));
    });
  }
  syncFxTuneUI();

  const btns = el.sceneBar.querySelectorAll(".scene-btn");
  btns.forEach((b, i) => {
    const active = i === state.sceneIdx;
    b.classList.toggle("active", active);
    b.setAttribute("aria-selected", String(active));
  });
}

function updateStatsUI() {
  const sc = currentScene();
  if (!sc) return;
  const yawIdx = ((Math.round(state.yawFloat) % 256) + 256) % 256;
  const pitchIdx = Math.max(-48, Math.min(48, Math.round(state.pitchFloat)));
  const zoomRatio = (state.camDist / 8192).toFixed(2);
  const hw = activeHwFps();
  const vfxMeta = VFX_MODES[state.vfxMode] || VFX_MODES[0];
  const baseMode = state.renderMode === 1 ? "Points" : "Gaussians";

  const totalSplats =
    state.vfxMode === 6 && nextSceneOfCurrent()
      ? Math.max(sc.numSplats, nextSceneOfCurrent().numSplats)
      : sc.numSplats;

  el.telSplats.textContent = `${state.visibleSplats.toLocaleString()} / ${totalSplats.toLocaleString()}`;
  el.telOrbit.textContent = `Y:${String(yawIdx).padStart(3, "0")} P:${pitchIdx >= 0 ? "+" : "-"}${String(Math.abs(pitchIdx)).padStart(2, "0")} · ${zoomRatio}×`;
  el.telFps.textContent =
    state.cadence === "1993"
      ? `${hw.toFixed(1)} FPS`
      : `60 FPS (${hw.toFixed(1)} hw)`;
  el.telMode.textContent = state.vfxMode > 0 ? `${baseMode} · ${vfxMeta.label}` : baseMode;
  el.telMode.className = state.renderMode === 1 || state.vfxMode > 0 ? "stat-val gold" : "stat-val emerald";
}

function renderFrameNow() {
  const sc = currentScene();
  if (!sc) return;

  const yawIdx = ((Math.round(state.yawFloat) % 256) + 256) % 256;
  const pitchIdx = Math.max(-48, Math.min(48, Math.round(state.pitchFloat)));
  const rawPhase = ((Math.round(state.vfxPhaseFloat) % 256) + 256) % 256;
  const effectivePhase =
    state.vfxMode === 1 && !state.vfxAuto ? (state.lightManualPhase & 255) : rawPhase;
  const sliceOverride = state.vfxMode === 5 && !state.vfxAuto ? state.sliceManualY : null;

  const res = renderSceneIndices(sc, {
    yawIdx,
    pitchIdx,
    camDist: state.camDist,
    renderMode: state.renderMode,
    vfxMode: state.vfxMode,
    vfxPhase: effectivePhase,
    nextScene: state.vfxMode === 6 ? nextSceneOfCurrent() : null,
    sliceOverride,
    width: state.splatsFile.width,
    height: state.splatsFile.height,
    focalPx: state.splatsFile.focalPx,
    scratch,
  });
  state.visibleSplats = res.visibleSplats;

  if (res.activePaletteSceneIdx !== state.activePaletteSceneIdx) {
    state.activePaletteSceneIdx = res.activePaletteSceneIdx;
    buildCgramGrid();
  }

  const palBundle = activePaletteBundle(res.activePaletteSceneIdx);
  const shownFps = state.cadence === "1993" ? Math.round(activeHwFps()) : 60;

  if (state.hudMode) {
    composeMode3Screen(
      res.fb,
      sc,
      {
        fps: shownFps,
        yawIdx,
        pitchIdx,
        camDist: state.camDist,
        renderMode: state.renderMode,
        vfxMode: state.vfxMode,
        paletteRgba: palBundle.paletteRgba,
      },
      state.hudTiles,
      rgba256
    );
    ctx.putImageData(img256, 0, 0);
  } else {
    blitViewportRgba(res.fb, palBundle.paletteRgba, rgba160);
    ctx.putImageData(img160, 0, 0);
  }

  state.dirty = false;
  syncFxTuneUI(res.activeLightPhase, res.activeCutY);
  updateStatsUI();

  if (!state.autoOrbit) {
    explainer.setCamera(yawIdx, pitchIdx, state.camDist);
  }
}

/* ---- Scene Bar & 256-Color Mode 3 Palette ---- */
function buildSceneBar() {
  if (!state.splatsFile) return;
  el.sceneBar.innerHTML = "";
  state.splatsFile.scenes.forEach((sc, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.role = "tab";
    btn.className = "scene-btn" + (idx === state.sceneIdx ? " active" : "");
    btn.setAttribute("aria-selected", String(idx === state.sceneIdx));
    const label = SCENE_LABELS[idx] || sc.name;
    btn.innerHTML = `
      <span class="scene-name">${label}</span>
      <span class="scene-meta">${sc.numSplats.toLocaleString()} splats</span>
    `;
    btn.addEventListener("click", () => selectScene(idx));
    el.sceneBar.appendChild(btn);
  });
}

function inspectCgramSwatch(idx) {
  const palBundle = activePaletteBundle();
  if (!palBundle) return;
  state.selectedSwatch = idx;
  const bgr = palBundle.palette555[idx];
  const r5 = bgr & 31;
  const g5 = (bgr >> 5) & 31;
  const b5 = (bgr >> 10) & 31;
  const hex = bgr555ToHex(bgr);
  const bgrHex = "0x" + bgr.toString(16).toUpperCase().padStart(4, "0");

  let role = "Splat";
  if (idx === 0) role = "Backdrop";
  else if (idx === 1) role = "HUD White";
  else if (idx === 2) role = "HUD Gold";
  else if (idx === 3) role = "HUD Gray";
  else if (state.vfxMode === 6) role = idx < 130 ? "Morph A" : "Morph B";

  el.cgramPreview.style.background = hex;
  el.cgramReadout.innerHTML = `
    <span><strong>#${String(idx).padStart(3, "0")}</strong></span>
    <span><strong class="gold">${bgrHex}</strong></span>
    <span>(${r5},${g5},${b5})</span>
    <span><strong>${hex}</strong></span>
    <span>${role}</span>
  `;

  const prev = el.cgramGrid.querySelector(".cgram-swatch.selected");
  if (prev) prev.classList.remove("selected");
  const cur = el.cgramGrid.children[idx];
  if (cur) cur.classList.add("selected");
}

function buildCgramGrid() {
  const palBundle = activePaletteBundle();
  if (!palBundle) return;
  const frag = document.createDocumentFragment();
  for (let i = 0; i < 256; i++) {
    const bgr = palBundle.palette555[i];
    const hex = bgr555ToHex(bgr);
    const sw = document.createElement("button");
    sw.type = "button";
    sw.className = "cgram-swatch" + (i < 4 ? " reserved" : "");
    sw.style.background = hex;
    sw.title = `#${i} · ${hex}`;
    sw.setAttribute("aria-label", `Palette color ${i}, ${hex}`);
    sw.addEventListener("mouseenter", () => inspectCgramSwatch(i));
    sw.addEventListener("focus", () => inspectCgramSwatch(i));
    sw.addEventListener("click", () => inspectCgramSwatch(i));
    frag.appendChild(sw);
  }
  el.cgramGrid.innerHTML = "";
  el.cgramGrid.appendChild(frag);
  inspectCgramSwatch(Math.min(state.selectedSwatch, 255));
}

function selectScene(idx) {
  if (!state.splatsFile) return;
  const len = state.splatsFile.scenes.length;
  state.sceneIdx = ((idx % len) + len) % len;
  state.activePaletteSceneIdx = state.sceneIdx;
  if (state.vfxMode === 6) {
    state.vfxPhaseFloat = 0;
  }
  syncControlsUI();
  buildCgramGrid();
  renderFrameNow();
  codeTour.setScene(state.sceneIdx);
  if (state.autoOrbit) {
    explainer.setScene(state.sceneIdx, {
      yawIdx: 0,
      pitchIdx: 0,
      camDist: state.splatsFile.camDist,
    });
  } else {
    const yawIdx = ((Math.round(state.yawFloat) % 256) + 256) % 256;
    const pitchIdx = Math.max(-48, Math.min(48, Math.round(state.pitchFloat)));
    explainer.setScene(state.sceneIdx, {
      yawIdx,
      pitchIdx,
      camDist: state.camDist,
    });
  }
}

function resetCamera() {
  state.yawFloat = 0;
  state.pitchFloat = 0;
  state.camDist = state.splatsFile ? state.splatsFile.camDist : DEFAULT_CAM_DIST;
  state.autoOrbit = false;
  syncControlsUI();
  renderFrameNow();
}

/* ---- Interactive Pointer Orbit + Scroll / Pinch Zoom ---- */
function setupViewportPointerControls() {
  const activePointers = new Map();
  let dragging = false;
  let lastX = 0;
  let lastY = 0;
  let lastPinchDist = 0;

  el.viewportFrame.addEventListener("pointerdown", (e) => {
    try {
      el.viewportFrame.setPointerCapture(e.pointerId);
    } catch {
      // Ignore synthetic events without active pointer capture
    }
    activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (activePointers.size === 1) {
      dragging = true;
      lastX = e.clientX;
      lastY = e.clientY;
    } else if (activePointers.size === 2) {
      dragging = false;
      const pts = Array.from(activePointers.values());
      lastPinchDist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
    }
  });

  el.viewportFrame.addEventListener("pointermove", (e) => {
    if (!activePointers.has(e.pointerId)) return;
    activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

    if (activePointers.size === 2) {
      const pts = Array.from(activePointers.values());
      const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
      const delta = dist - lastPinchDist;
      if (Math.abs(delta) > 1) {
        state.camDist = Math.max(MIN_CAM_DIST, Math.min(MAX_CAM_DIST, Math.round(state.camDist - delta * 36)));
        lastPinchDist = dist;
        state.dirty = true;
      }
      return;
    }

    if (!dragging) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;

    if (dx !== 0 || dy !== 0) {
      if (state.autoOrbit) {
        state.autoOrbit = false;
        syncControlsUI();
      }
      state.yawFloat = (state.yawFloat + dx * 0.42 + 256) % 256;
      state.pitchFloat = Math.max(-48, Math.min(48, state.pitchFloat + dy * 0.28));
      state.dirty = true;
    }
  });

  const endPtr = (e) => {
    activePointers.delete(e.pointerId);
    if (activePointers.size < 2) lastPinchDist = 0;
    if (activePointers.size === 0) dragging = false;
  };
  el.viewportFrame.addEventListener("pointerup", endPtr);
  el.viewportFrame.addEventListener("pointercancel", endPtr);
  el.viewportFrame.addEventListener("dblclick", () => resetCamera());

  el.viewportFrame.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      const step = Math.sign(e.deltaY) * 512;
      state.camDist = Math.max(MIN_CAM_DIST, Math.min(MAX_CAM_DIST, state.camDist + step));
      state.dirty = true;
    },
    { passive: false }
  );
}

/* ---- Gamepad + Keyboard Controls ---- */
function setupControls() {
  el.btnViewHud.addEventListener("click", () => {
    state.hudMode = true;
    configureCanvasSize();
    renderFrameNow();
  });
  el.btnViewRaw.addEventListener("click", () => {
    state.hudMode = false;
    configureCanvasSize();
    renderFrameNow();
  });

  el.btnCadence1993.addEventListener("click", () => {
    state.cadence = "1993";
    syncControlsUI();
    renderFrameNow();
  });
  el.btnCadence60.addEventListener("click", () => {
    state.cadence = "60";
    syncControlsUI();
    renderFrameNow();
  });
  if (el.btnTintToggle) {
    el.btnTintToggle.addEventListener("click", () => cyclePaletteTint());
  }
  el.btnCrtToggle.addEventListener("click", () => {
    state.crtOn = !state.crtOn;
    syncControlsUI();
  });

  if (el.fxPills) {
    el.fxPills.querySelectorAll(".fx-pill").forEach((btn) => {
      btn.addEventListener("click", () => setVfxMode(Number(btn.dataset.vfx)));
    });
  }

  if (el.fxTuneSlider) {
    el.fxTuneSlider.addEventListener("input", () => {
      const val = Number(el.fxTuneSlider.value);
      state.vfxAuto = false;
      if (state.vfxMode === 1) {
        state.lightManualPhase = val & 255;
      } else if (state.vfxMode === 5) {
        state.sliceManualY = val | 0;
      }
      renderFrameNow();
    });
  }

  if (el.fxTuneAuto) {
    el.fxTuneAuto.addEventListener("click", () => {
      state.vfxAuto = !state.vfxAuto;
      if (state.vfxAuto && state.vfxMode === 1) {
        state.vfxPhaseFloat = state.lightManualPhase;
      }
      syncFxTuneUI();
      renderFrameNow();
    });
  }

  const holdBindings = [
    ["pad-up", "up"],
    ["pad-down", "down"],
    ["pad-left", "left"],
    ["pad-right", "right"],
    ["pad-l", "l"],
    ["pad-r", "r"],
  ];
  for (const [id, key] of holdBindings) {
    const btn = document.getElementById(id);
    if (!btn) continue;
    const down = (e) => {
      e.preventDefault();
      try {
        btn.setPointerCapture(e.pointerId);
      } catch {
        // Ignore if capture is unavailable
      }
      state.held[key] = true;
      btn.classList.add("pressed");
      if (key === "up" || key === "down" || key === "left" || key === "right") {
        if (state.autoOrbit) {
          state.autoOrbit = false;
          syncControlsUI();
        }
      }
      applyHoldStep(0.14);
      renderFrameNow();
    };
    const up = () => {
      state.held[key] = false;
      btn.classList.remove("pressed");
    };
    btn.addEventListener("pointerdown", down);
    btn.addEventListener("pointerup", up);
    btn.addEventListener("pointerleave", up);
    btn.addEventListener("pointercancel", up);
  }

  el.padSelect.addEventListener("click", () => selectScene(state.sceneIdx + 1));
  el.padStart.addEventListener("click", () => {
    state.autoOrbit = !state.autoOrbit;
    syncControlsUI();
    renderFrameNow();
  });
  el.padX.addEventListener("click", () => {
    state.renderMode = state.renderMode ^ 1;
    syncControlsUI();
    renderFrameNow();
  });
  if (el.padY) {
    el.padY.addEventListener("click", () => setVfxMode(state.vfxMode + 1));
  }
  el.padB.addEventListener("click", () => resetCamera());

  window.addEventListener("keydown", (e) => {
    if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;
    const k = e.key;
    if (k === "ArrowLeft") {
      e.preventDefault();
      state.held.left = true;
      state.autoOrbit = false;
      syncControlsUI();
    } else if (k === "ArrowRight") {
      e.preventDefault();
      state.held.right = true;
      state.autoOrbit = false;
      syncControlsUI();
    } else if (k === "ArrowUp") {
      e.preventDefault();
      state.held.up = true;
      state.autoOrbit = false;
      syncControlsUI();
    } else if (k === "ArrowDown") {
      e.preventDefault();
      state.held.down = true;
      state.autoOrbit = false;
      syncControlsUI();
    } else if (k === "[" || k === "-" || k === "_") {
      state.camDist = Math.min(MAX_CAM_DIST, state.camDist + 512);
      state.dirty = true;
    } else if (k === "]" || k === "=" || k === "+") {
      state.camDist = Math.max(MIN_CAM_DIST, state.camDist - 512);
      state.dirty = true;
    } else if (k === "x" || k === "X") {
      state.renderMode = state.renderMode ^ 1;
      syncControlsUI();
      renderFrameNow();
    } else if (k === "y" || k === "Y") {
      setVfxMode(state.vfxMode + 1);
    } else if (k === "r" || k === "R" || k === "b" || k === "B") {
      resetCamera();
    } else if (k === "s" || k === "S") {
      selectScene(state.sceneIdx + 1);
    } else if (k === " " && e.target === document.body) {
      e.preventDefault();
      state.autoOrbit = !state.autoOrbit;
      syncControlsUI();
      renderFrameNow();
    } else if (k >= "1" && k <= "4") {
      selectScene(parseInt(k, 10) - 1);
    }
  });

  window.addEventListener("keyup", (e) => {
    if (e.key === "ArrowLeft") state.held.left = false;
    if (e.key === "ArrowRight") state.held.right = false;
    if (e.key === "ArrowUp") state.held.up = false;
    if (e.key === "ArrowDown") state.held.down = false;
  });
}

function applyHoldStep(dtSec) {
  let moved = false;
  const yawSpeed = 36 * dtSec;
  const pitchSpeed = 24 * dtSec;
  const zoomSpeed = 4800 * dtSec;

  if (state.held.right) {
    state.yawFloat = (state.yawFloat + yawSpeed) % 256;
    moved = true;
  }
  if (state.held.left) {
    state.yawFloat = (state.yawFloat - yawSpeed + 256) % 256;
    moved = true;
  }
  if (state.held.up) {
    state.pitchFloat = Math.min(48, state.pitchFloat + pitchSpeed);
    moved = true;
  }
  if (state.held.down) {
    state.pitchFloat = Math.max(-48, state.pitchFloat - pitchSpeed);
    moved = true;
  }
  if (state.held.l) {
    state.camDist = Math.max(MIN_CAM_DIST, Math.round(state.camDist - zoomSpeed));
    moved = true;
  }
  if (state.held.r) {
    state.camDist = Math.min(MAX_CAM_DIST, Math.round(state.camDist + zoomSpeed));
    moved = true;
  }
  return moved;
}

/* ---- Main Animation Loop ---- */
let lastRafTs = 0;
let lastCadenceRenderTs = 0;

function tick(ts) {
  requestAnimationFrame(tick);
  if (!state.splatsFile) return;

  if (lastRafTs === 0) {
    lastRafTs = ts;
    lastCadenceRenderTs = ts;
    renderFrameNow();
    return;
  }

  const dtSec = Math.min(0.1, (ts - lastRafTs) / 1000);
  lastRafTs = ts;

  if (applyHoldStep(dtSec)) state.dirty = true;

  if (state.cadence === "1993") {
    const intervalMs = 1000 / activeHwFps();
    if (ts - lastCadenceRenderTs >= intervalMs) {
      lastCadenceRenderTs = ts;
      if (state.autoOrbit) {
        state.yawFloat = (state.yawFloat + 2) % 256;
        state.dirty = true;
      }
      if (isVfxAnimating()) {
        state.vfxPhaseFloat = (state.vfxPhaseFloat + 4) % 256;
        state.dirty = true;
      }
      if (state.dirty) {
        renderFrameNow();
      }
    }
  } else {
    if (state.autoOrbit) {
      state.yawFloat = (state.yawFloat + 14.5 * dtSec) % 256;
      state.dirty = true;
    }
    if (isVfxAnimating()) {
      state.vfxPhaseFloat = (state.vfxPhaseFloat + 4 * activeHwFps() * dtSec) % 256;
      state.dirty = true;
    }
    if (state.dirty) {
      renderFrameNow();
    }
  }
}

/* ---- Populate I-Cache Bars & Measured FPS from rom_metrics.json ---- */
function applyRomMetrics(rm) {
  if (!rm) return;
  state.romMetrics = rm;

  const tests = rm.tests || {};
  if (tests.scene0_autospin_snes9x?.measured_fps) state.hwFps[0].gaus = tests.scene0_autospin_snes9x.measured_fps;
  if (tests.scene0_point_cloud?.measured_fps_snes9x) state.hwFps[0].pts = tests.scene0_point_cloud.measured_fps_snes9x;
  if (tests.scene1_front_snes9x?.measured_fps) state.hwFps[1].gaus = tests.scene1_front_snes9x.measured_fps;
  if (tests.scene2_front_snes9x?.measured_fps) state.hwFps[2].gaus = tests.scene2_front_snes9x.measured_fps;
  if (tests.scene3_front_snes9x?.measured_fps) state.hwFps[3].gaus = tests.scene3_front_snes9x.measured_fps;

  if (typeof explainer.setHwFps === "function") {
    explainer.setHwFps(state.hwFps);
  }

  const ic = rm.audit?.icache_blocks_bytes;
  if (ic) {
    const updateBar = (bytes, valEl, fillEl) => {
      if (!valEl || !fillEl || typeof bytes !== "number") return;
      valEl.textContent = `${bytes} / 512 B`;
      fillEl.style.width = `${Math.min(100, (bytes / 512) * 100)}%`;
    };
    updateBar(ic.block0_init_cam, el.icacheB0Val, el.icacheB0Fill);
    updateBar(ic.block1_transform_off ?? ic.block1_transform_sort, el.icacheB1Val, el.icacheB1Fill);
    updateBar(ic.block2_raster_plot, el.icacheB2Val, el.icacheB2Fill);
  }
}

/* ---- Interactive SVG Quality Chart ---- */
function renderAblationExplorer() {
  if (!state.metrics) return;
  const scenes = state.metrics.scenes;
  const metric = state.ablationMetric;
  const isPsnr = metric === "psnr_db";
  const fmt = (v) => (isPsnr ? `${v.toFixed(2)} dB` : v.toFixed(4));

  const W = 760;
  const H = 310;
  const pad = { top: 24, right: 28, bottom: 44, left: 58 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  if (state.ablationView === "all") {
    const shipped = [
      { key: "vision_pro", label: "Vision Pro", target: 1024 },
      { key: "iced_boba", label: "Iced Boba", target: 768 },
      { key: "mario", label: "Mario", target: 1536 },
      { key: "link", label: "Link", target: 1536 },
    ].map((item) => {
      const run = scenes[item.key].runs.find((r) => r.num_splats_target === item.target);
      return { ...item, run };
    });

    const yMin = isPsnr ? 16 : 0.75;
    const yMax = isPsnr ? 35 : 1.0;
    const yScale = (v) => pad.top + plotH - ((v - yMin) / (yMax - yMin)) * plotH;
    const ticks = isPsnr ? [18, 22, 26, 30, 34] : [0.75, 0.80, 0.85, 0.90, 0.95, 1.0];

    el.ablationLegend.innerHTML = `
      <span class="legend-item"><span class="legend-swatch" style="background:var(--indigo)"></span>FP32</span>
      <span class="legend-item"><span class="legend-swatch" style="background:var(--svg-amber)"></span>Naive PTQ</span>
      <span class="legend-item"><span class="legend-swatch" style="background:var(--emerald)"></span>QAT (SNES)</span>
    `;

    let svg = `<svg class="ablation-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Four-scene quality comparison chart">`;

    for (const t of ticks) {
      const y = yScale(t);
      svg += `<line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="var(--svg-grid)" />`;
      svg += `<text x="${pad.left - 10}" y="${y + 4}" text-anchor="end" fill="var(--svg-text-dim)" font-family="ui-monospace, monospace" font-size="11">${isPsnr ? t + " dB" : t.toFixed(2)}</text>`;
    }

    const groupW = plotW / shipped.length;
    const barW = 28;
    const gap = 8;

    shipped.forEach((s, i) => {
      const r = s.run;
      const gx = pad.left + i * groupW + groupW / 2;
      const vals = [
        { v: r.fp32_test[metric], color: "var(--indigo)" },
        { v: r.ptq_snes_fixed_point_test[metric], color: "var(--svg-amber)" },
        { v: r.qat_snes_fixed_point_test[metric], color: "var(--emerald)" },
      ];
      const startX = gx - (3 * barW + 2 * gap) / 2;

      svg += `<g class="chart-hit" data-idx="${i}" style="cursor:pointer">`;
      svg += `<rect x="${pad.left + i * groupW + 6}" y="${pad.top}" width="${groupW - 12}" height="${plotH}" fill="transparent" />`;
      vals.forEach((b, j) => {
        const bx = startX + j * (barW + gap);
        const by = yScale(b.v);
        const bh = Math.max(2, pad.top + plotH - by);
        svg += `<rect x="${bx}" y="${by}" width="${barW}" height="${bh}" rx="4" fill="${b.color}" opacity="${j === 1 ? 0.85 : 0.94}" />`;
        svg += `<text x="${bx + barW / 2}" y="${by - 6}" text-anchor="middle" fill="var(--svg-text-sub)" font-family="ui-monospace, monospace" font-size="10">${isPsnr ? b.v.toFixed(1) : b.v.toFixed(3)}</text>`;
      });

      svg += `<text x="${gx}" y="${H - 22}" text-anchor="middle" fill="var(--svg-text)" font-family="ui-monospace, monospace" font-size="11" font-weight="600">${s.label}</text>`;
      svg += `<text x="${gx}" y="${H - 8}" text-anchor="middle" fill="var(--svg-text-dim)" font-family="ui-monospace, monospace" font-size="10">${r.num_splats_exported.toLocaleString()} splats</text>`;
      svg += `</g>`;
    });

    svg += `</svg>`;
    el.ablationChart.innerHTML = svg;

    const showReadout = (idx) => {
      const s = shipped[idx];
      const r = s.run;
      const gain = r.qat_snes_fixed_point_test[metric] - r.ptq_snes_fixed_point_test[metric];
      const gainStr = isPsnr ? `+${gain.toFixed(2)} dB` : `+${gain.toFixed(4)}`;
      el.ablationReadout.innerHTML = `
        <span><strong>${s.label}</strong> (${r.num_splats_exported.toLocaleString()} splats · ${(r.bytes_in_rom / 1024).toFixed(1)} KB)</span>
        <span>FP32: <strong>${fmt(r.fp32_test[metric])}</strong></span>
        <span>PTQ: <strong>${fmt(r.ptq_snes_fixed_point_test[metric])}</strong></span>
        <span>QAT: <strong class="gain">${fmt(r.qat_snes_fixed_point_test[metric])} (${gainStr})</strong></span>
      `;
    };
    showReadout(3);
    el.ablationChart.querySelectorAll(".chart-hit").forEach((g) => {
      g.addEventListener("mouseenter", () => showReadout(Number(g.dataset.idx)));
      g.addEventListener("click", () => showReadout(Number(g.dataset.idx)));
    });
    return;
  }

  const scData = scenes[state.ablationView];
  const anisoRun = scData.runs.find((r) => r.kind === "anisotropic_3dgs");
  const isoRuns = scData.runs
    .filter((r) => r.kind === "isotropic_3dgs")
    .sort((a, b) => a.num_splats_target - b.num_splats_target);

  const yMin = isPsnr ? 18 : 0.80;
  const yMax = isPsnr ? 30 : 0.98;
  const ticks = isPsnr ? [18, 20, 22, 24, 26, 28, 30] : [0.80, 0.84, 0.88, 0.92, 0.96];

  const logMin = Math.log2(256);
  const logMax = Math.log2(2048);
  const xScale = (n) => pad.left + ((Math.log2(n) - logMin) / (logMax - logMin)) * plotW;
  const yScale = (v) => pad.top + plotH - ((v - yMin) / (yMax - yMin)) * plotH;

  el.ablationLegend.innerHTML = `
    <span class="legend-item"><span class="legend-swatch dashed"></span>Anisotropic FP32</span>
    <span class="legend-item"><span class="legend-swatch" style="background:var(--indigo)"></span>Isotropic FP32</span>
    <span class="legend-item"><span class="legend-swatch" style="background:var(--emerald)"></span>QAT (SNES)</span>
    <span class="legend-item"><span class="legend-swatch" style="background:var(--svg-amber)"></span>Naive PTQ</span>
  `;

  let svg = `<svg class="ablation-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Splat count scaling curve">`;

  for (const t of ticks) {
    const y = yScale(t);
    svg += `<line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="var(--svg-grid)" />`;
    svg += `<text x="${pad.left - 10}" y="${y + 4}" text-anchor="end" fill="var(--svg-text-dim)" font-family="ui-monospace, monospace" font-size="11">${isPsnr ? t + " dB" : t.toFixed(2)}</text>`;
  }

  const xTicks = [256, 512, 768, 1024, 2048];
  for (const xt of xTicks) {
    const x = xScale(xt);
    svg += `<line x1="${x}" y1="${pad.top}" x2="${x}" y2="${pad.top + plotH}" stroke="var(--svg-grid-faint)" />`;
    svg += `<text x="${x}" y="${H - 16}" text-anchor="middle" fill="var(--svg-text-muted)" font-family="ui-monospace, monospace" font-size="11">${xt}</text>`;
  }
  svg += `<text x="${pad.left + plotW / 2}" y="${H - 2}" text-anchor="middle" fill="var(--svg-text-dim)" font-family="ui-monospace, monospace" font-size="10">SPLAT COUNT (LOG₂)</text>`;

  if (anisoRun) {
    const ay = yScale(anisoRun.fp32_test[metric]);
    svg += `<line x1="${pad.left}" y1="${ay}" x2="${W - pad.right}" y2="${ay}" stroke="var(--svg-text-muted)" stroke-width="1.3" stroke-dasharray="5 5" opacity="0.7" />`;
    svg += `<text x="${W - pad.right - 4}" y="${ay - 6}" text-anchor="end" fill="var(--svg-text-muted)" font-family="ui-monospace, monospace" font-size="10">Aniso FP32 (1024): ${fmt(anisoRun.fp32_test[metric])}</text>`;
  }

  const qatPts = isoRuns.map((r) => [xScale(r.num_splats_target), yScale(r.qat_snes_fixed_point_test[metric])]);
  const ptqPts = isoRuns.map((r) => [xScale(r.num_splats_target), yScale(r.ptq_snes_fixed_point_test[metric])]);
  const fp32Pts = isoRuns.map((r) => [xScale(r.num_splats_target), yScale(r.fp32_test[metric])]);

  const polyStr = [
    ...qatPts.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`),
    ...ptqPts.slice().reverse().map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`),
  ].join(" ");
  svg += `<polygon points="${polyStr}" fill="var(--svg-emerald-fill)" />`;

  const pathOf = (pts) => pts.map(([x, y], i) => `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
  svg += `<path d="${pathOf(fp32Pts)}" fill="none" stroke="var(--indigo)" stroke-width="2.2" />`;
  svg += `<path d="${pathOf(ptqPts)}" fill="none" stroke="var(--svg-amber)" stroke-width="2" />`;
  svg += `<path d="${pathOf(qatPts)}" fill="none" stroke="var(--emerald)" stroke-width="2.5" />`;

  const shippedTarget = state.ablationView === "vision_pro" ? 1024 : 768;

  isoRuns.forEach((r, idx) => {
    const x = xScale(r.num_splats_target);
    const yFp = yScale(r.fp32_test[metric]);
    const yPtq = yScale(r.ptq_snes_fixed_point_test[metric]);
    const yQat = yScale(r.qat_snes_fixed_point_test[metric]);
    const isShipped = r.num_splats_target === shippedTarget;

    svg += `<g class="chart-hit" data-idx="${idx}" style="cursor:pointer">`;
    svg += `<rect x="${x - 24}" y="${pad.top}" width="48" height="${plotH}" fill="transparent" />`;
    if (isShipped) {
      svg += `<line x1="${x}" y1="${pad.top}" x2="${x}" y2="${pad.top + plotH}" stroke="var(--svg-gold-stroke)" stroke-dasharray="3 3" />`;
      svg += `<text x="${x}" y="${pad.top + 11}" text-anchor="middle" fill="var(--gold)" font-family="ui-monospace, monospace" font-size="9.5">IN ROM</text>`;
    }
    svg += `<circle cx="${x}" cy="${yFp}" r="4" fill="var(--indigo)" stroke="var(--bg-elev)" stroke-width="1.5" />`;
    svg += `<circle cx="${x}" cy="${yPtq}" r="4" fill="var(--svg-amber)" stroke="var(--bg-elev)" stroke-width="1.5" />`;
    svg += `<circle cx="${x}" cy="${yQat}" r="${isShipped ? 5.5 : 4.5}" fill="var(--emerald)" stroke="var(--bg-elev)" stroke-width="1.6" />`;
    svg += `</g>`;
  });

  svg += `</svg>`;
  el.ablationChart.innerHTML = svg;

  const showRun = (idx) => {
    const r = isoRuns[idx];
    const gain = r.qat_snes_fixed_point_test[metric] - r.ptq_snes_fixed_point_test[metric];
    const gainStr = isPsnr ? `+${gain.toFixed(2)} dB` : `+${gain.toFixed(4)}`;
    const tag = r.num_splats_target === shippedTarget ? " · in ROM" : "";
    el.ablationReadout.innerHTML = `
      <span><strong>${scData.name} · ${r.num_splats_target} splats</strong> (${(r.bytes_in_rom / 1024).toFixed(1)} KB${tag})</span>
      <span>FP32: <strong>${fmt(r.fp32_test[metric])}</strong></span>
      <span>PTQ: <strong>${fmt(r.ptq_snes_fixed_point_test[metric])}</strong></span>
      <span>QAT: <strong class="gain">${fmt(r.qat_snes_fixed_point_test[metric])} (${gainStr})</strong></span>
    `;
  };

  const defaultIdx = Math.max(0, isoRuns.findIndex((r) => r.num_splats_target === shippedTarget));
  showRun(defaultIdx);

  el.ablationChart.querySelectorAll(".chart-hit").forEach((g) => {
    g.addEventListener("mouseenter", () => showRun(Number(g.dataset.idx)));
    g.addEventListener("click", () => showRun(Number(g.dataset.idx)));
  });
}

function populateSceneTable() {
  if (!state.metrics || !el.ablationTableBody) return;
  const rows = [
    { key: "vision_pro", label: "Vision Pro", target: 1024, fpsIdx: 0 },
    { key: "iced_boba", label: "Iced Boba", target: 768, fpsIdx: 1 },
    { key: "mario", label: "Mario", target: 1536, fpsIdx: 2 },
    { key: "link", label: "Link", target: 1536, fpsIdx: 3 },
  ];

  el.ablationTableBody.innerHTML = rows
    .map((row) => {
      const sc = state.metrics.scenes[row.key];
      const run = sc.runs.find((r) => r.num_splats_target === row.target);
      if (!run) return "";
      const gainDb = run.qat_snes_fixed_point_test.psnr_db - run.ptq_snes_fixed_point_test.psnr_db;
      const hw = state.hwFps[row.fpsIdx];
      return `
        <tr>
          <td class="mono">${row.label}</td>
          <td class="num">${run.num_splats_exported.toLocaleString()}</td>
          <td class="num">${(run.bytes_in_rom / 1024).toFixed(1)} KB</td>
          <td class="num">${run.fp32_test.psnr_db.toFixed(2)} dB</td>
          <td class="num">${run.ptq_snes_fixed_point_test.psnr_db.toFixed(2)} dB</td>
          <td class="num highlight">${run.qat_snes_fixed_point_test.psnr_db.toFixed(2)} dB (+${gainDb.toFixed(2)})</td>
          <td class="num gold">${hw.gaus.toFixed(1)} FPS</td>
        </tr>
      `;
    })
    .join("");
}

function setupAblationControls() {
  document.querySelectorAll("[data-ablation-view]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.ablationView = btn.dataset.ablationView;
      document.querySelectorAll("[data-ablation-view]").forEach((b) =>
        b.classList.toggle("active", b === btn)
      );
      renderAblationExplorer();
    });
  });

  document.querySelectorAll("[data-ablation-metric]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.ablationMetric = btn.dataset.ablationMetric;
      document.querySelectorAll("[data-ablation-metric]").forEach((b) =>
        b.classList.toggle("active", b === btn)
      );
      renderAblationExplorer();
    });
  });
}

function setupArchTabs() {
  const tabs = Array.from(document.querySelectorAll("[data-arch-tab]"));
  const panelVisual = document.getElementById("arch-panel-visual");
  const panelAsm = document.getElementById("arch-panel-assembly");
  if (!tabs.length || !panelVisual || !panelAsm) return;

  const activate = (which, stepIdx) => {
    const isAsm = which === "assembly";
    tabs.forEach((btn) => {
      const on = btn.dataset.archTab === which;
      btn.classList.toggle("active", on);
      btn.setAttribute("aria-selected", String(on));
    });
    panelVisual.hidden = isAsm;
    panelVisual.classList.toggle("is-active", !isAsm);
    panelAsm.hidden = !isAsm;
    panelAsm.classList.toggle("is-active", isAsm);
    codeTour.setVisible(isAsm);
    if (isAsm && typeof stepIdx === "number" && typeof codeTour.setStep === "function") {
      codeTour.setStep(stepIdx);
      const tabBar = document.querySelector(".arch-tabs-bar");
      if (tabBar) tabBar.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  };
  activateArchTab = activate;

  tabs.forEach((btn) => {
    btn.addEventListener("click", () => activate(btn.dataset.archTab));
  });
}

/* ---- Boot ---- */
async function init() {
  setupViewportPointerControls();
  setupControls();
  setupArchTabs();
  setupAblationControls();
  configureCanvasSize();
  syncControlsUI();

  try {
    const [splatsRes, fontRes, metricsRes, romMetricsRes] = await Promise.all([
      fetch("./ml/out/splats.bin"),
      fetch("./rom/out/hud_font.bin").catch(() => null),
      fetch("./ml/out/metrics.json").catch(() => null),
      fetch("./rom/out/rom_metrics.json").catch(() => null),
    ]);

    if (!splatsRes.ok) {
      throw new Error(`Failed to fetch ./ml/out/splats.bin (${splatsRes.status})`);
    }
    const splatsBuf = await splatsRes.arrayBuffer();
    state.splatsFile = parseSplatsBin(splatsBuf);
    state.camDist = state.splatsFile.camDist;

    if (fontRes && fontRes.ok) {
      state.hudTiles = parseHudFont(await fontRes.arrayBuffer());
    }
    if (romMetricsRes && romMetricsRes.ok) {
      applyRomMetrics(await romMetricsRes.json());
    }
    if (metricsRes && metricsRes.ok) {
      state.metrics = await metricsRes.json();
      renderAblationExplorer();
      populateSceneTable();
    }

    buildSceneBar();
    buildCgramGrid();
    syncControlsUI();
    renderFrameNow();
    explainer.setData(state.splatsFile);
    codeTour.setData(state.splatsFile);
    el.loadingOverlay.classList.add("hidden");
    requestAnimationFrame(tick);
  } catch (err) {
    el.loadingOverlay.textContent = `Load error: ${err.message}`;
    console.error(err);
  }
}

init();
