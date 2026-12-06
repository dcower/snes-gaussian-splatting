/**
 * Interactive Code-to-Visual Assembly Walkthrough for SNES 3DGS.
 *
 * Shows verbatim excerpts from rom/src/gsu_3dgs.asm paired via a dynamic SVG
 * brace & connector with live hardware-accurate SuperFX GSU-2 visualizations:
 *   01. 3D Rotation (FMULT)                — lines 235–246
 *   02. Zero-Division Projection (INV_Z)   — lines 252–271
 *   03. O(N) Depth Bucket Link (HEAD[z])   — lines 373–385
 *   04. Bayer Dither & Hardware PLOT       — lines 441–443, 572–586
 */

import {
  WIDTH,
  HEIGHT,
  CX,
  CY,
  Z_NEAR,
  DEFAULT_CAM_DIST,
  INV_Z_LUT,
  GAUSS_LUTS,
  BAYER4,
  fmult,
  rotationMatrixQ15,
  bgr555ToHex,
} from "./gsu3dgs.js";

const SNES_OPCODES = new Set([
  "lms", "sms", "from", "to", "with", "fmult", "mult", "umult", "add", "sub",
  "bpl", "bmi", "bne", "beq", "bge", "blt", "bra", "hib", "lob", "swap",
  "move", "moves", "ibt", "iwt", "romb", "ramb", "getb", "getbh", "inc",
  "dec", "ldw", "stw", "ldb", "stb", "cmp", "or", "and", "lsr", "rol",
  "color", "plot", "rpix", "loop", "nop", "cache", "cmode", "stop",
]);

function escHtml(s) {
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function highlightGsuLine(raw) {
  const commentIdx = raw.indexOf(";");
  const codePart = commentIdx >= 0 ? raw.slice(0, commentIdx) : raw;
  const commentPart = commentIdx >= 0 ? raw.slice(commentIdx) : "";

  const tokenRe =
    /(^\s*(?:\.[A-Za-z0-9_]+|[A-Za-z_][A-Za-z0-9_]*):)|(\.[A-Za-z0-9_]+)|(#!?\$?[0-9A-Fa-f]+|!V_[A-Za-z0-9_]+|![A-Za-z0-9_]+)|(\b[rR](?:1[0-5]|[0-9])\b)|(\b[A-Za-z_][A-Za-z0-9_]*\b)/g;

  let out = "";
  let last = 0;
  let m;
  while ((m = tokenRe.exec(codePart)) !== null) {
    if (m.index > last) out += escHtml(codePart.slice(last, m.index));
    const tok = m[0];
    if (m[1]) {
      out += `<span class="tok-lbl">${escHtml(tok)}</span>`;
    } else if (m[2]) {
      out += `<span class="tok-lbl">${escHtml(tok)}</span>`;
    } else if (m[3]) {
      out += `<span class="tok-imm">${escHtml(tok)}</span>`;
    } else if (m[4]) {
      out += `<span class="tok-reg">${escHtml(tok)}</span>`;
    } else if (m[5] && SNES_OPCODES.has(tok.toLowerCase())) {
      out += `<span class="tok-op">${escHtml(tok)}</span>`;
    } else {
      out += escHtml(tok);
    }
    last = m.index + tok.length;
  }
  if (last < codePart.length) out += escHtml(codePart.slice(last));
  if (commentPart) out += `<span class="tok-cmt">${escHtml(commentPart)}</span>`;
  return out;
}

const STEPS = [
  {
    id: "fmult",
    num: "01",
    shortTitle: "3D Rotation (FMULT)",
    title: "3D Rotation with Hardware FMULT",
    blockTag: "Cache Block 1 · $01:8200",
    lineRange: "L235–246",
    summary:
      "The 3×3 Q1.15 camera matrix is built once per frame with R01 = 0 (no roll). Each splat runs just 8 four-cycle hardware FMULTs to rotate (3 vz, 2 vx, 3 vy) plus 3 to project—only ~10–12 ms for 1,500 splats.",
    lines: [
      [235, "; Compute vz_rel = fmult(x,R20) + fmult(y,R21) + fmult(z,R22) + (cam_dist-8192)"],
      [236, "    lms r6, (!V_R20)"],
      [237, "    from r7 : to r3 : fmult"],
      [238, "    lms r6, (!V_R21)"],
      [239, "    from r8 : fmult"],
      [240, "    with r3 : add r0"],
      [241, "    lms r6, (!V_R22)"],
      [242, "    from r9 : fmult"],
      [243, "    with r3 : add r0"],
      [244, "    lms r0, (!V_CAM_REL)"],
      [245, "    add r3                  ; R0 = vz - 8192 (sets S flag!)"],
      [246, "    bpl .z_near_ok"],
    ],
  },
  {
    id: "invz",
    num: "02",
    shortTitle: "Projection (INV_Z_LUT)",
    title: "Zero-Division Projection via INV_Z_LUT",
    blockTag: "Cache Block 1 · ROMBR $41",
    lineRange: "L252–271",
    summary:
      "GSU-2 has no divide instruction. Instead, depth shifts into an 8-bit index z_idx (0..255), fetches 1/z straight from a 256-entry ROM table, and scales screen radius with one FMULT.",
    lines: [
      [252, "; z_idx = (vz - 8192) >> 7 = (R0 << 1) >> 8"],
      [253, "    add r0"],
      [254, "    hib                     ; R0 = z_idx (0..255)"],
      [255, "    sms (!V_ZIDX), r0"],
      [259, "    move r3, r0             ; R3 = z_idx"],
      [260, "    ibt r0, #!LUT_BANK"],
      [261, "    romb"],
      [262, "    from r3 : add r3        ; R0 = z_idx * 2"],
      [263, "    iwt r4, #!INV_Z_LUT"],
      [264, "    to r14 : add r4"],
      [265, "    to r4 : getb : inc r14"],
      [266, "    with r4 : getbh         ; R4 = inv_z"],
      [268, "; Compute r_px = clamp(fmult(radius_q13, inv_z), 1, 15) -> R5"],
      [269, "    move r6, r4"],
      [270, "    lms r0, (!V_SPLAT_RAD)"],
      [271, "    fmult"],
    ],
  },
  {
    id: "bucket",
    num: "03",
    shortTitle: "Depth Buckets (HEAD[z])",
    title: "O(N) Depth Bucket Link in 64 KB SRAM",
    blockTag: "Cache Block 1 · SRAM $0200",
    lineRange: "L373–385",
    summary:
      "No comparison sort needed. Each projected 8-byte splat node reads BUCKET_HEAD[z_idx], links it as next_ptr, and writes its own address as the new bucket head in constant time.",
    lines: [
      [373, "; Word 3: next_ptr = BUCKET_HEAD[z_idx]; BUCKET_HEAD[z_idx] = node_ptr"],
      [374, "    lms r0, (!V_ZIDX)"],
      [375, "    add r0"],
      [376, "    iwt r1, #!BUCKET_HEAD"],
      [377, "    to r4 : add r1          ; R4 = &BUCKET_HEAD[z_idx]"],
      [378, "    ldw (r4)                ; R0 = old head"],
      [379, "    stw (r3) : inc r3 : inc r3"],
      [380, "    from r11 : stw (r4)     ; BUCKET_HEAD[z_idx] = node_ptr"],
      [382, "    sms (!V_PROJ_PTR), r3"],
      [383, "    lms r0, (!V_VISCNT)"],
      [384, "    inc r0"],
      [385, "    sms (!V_VISCNT), r0"],
    ],
  },
  {
    id: "plot",
    num: "04",
    shortTitle: "Bayer Dither & PLOT",
    title: "Unrolled Bayer Dither into Hardware PLOT",
    blockTag: "Cache Block 2 · $01:8400",
    lineRange: "L441–443, L572–586",
    summary:
      "COLOR latches the 8-bit palette index once per splat. The 4-pixel unrolled inner loop multiplies Gaussian weight by opacity, tests against Bayer thresholds in R3..R6, and fires hardware PLOT directly into Mode 3 bitplanes.",
    lines: [
      [441, "; Set hardware PLOT color = color_idx (high byte of R5)"],
      [442, "    from r5 : hib"],
      [443, "    color"],
      [null, "···"],
      [572, ".quad_loop:"],
      [573, "    getb : inc r14 : mult r7 : hib"],
      [574, "    from r3 : cmp r0 : bge .q0 : inc r1 : dec r1 : plot"],
      [575, ".q0:"],
      [576, "    getb : inc r14 : mult r7 : hib"],
      [577, "    from r4 : cmp r0 : bge .q1 : inc r1 : dec r1 : plot"],
      [578, ".q1:"],
      [579, "    getb : inc r14 : mult r7 : hib"],
      [580, "    from r5 : cmp r0 : bge .q2 : inc r1 : dec r1 : plot"],
      [581, ".q2:"],
      [582, "    getb : inc r14 : mult r7 : hib"],
      [583, "    from r6 : cmp r0 : bge .q3 : inc r1 : dec r1 : plot"],
      [584, ".q3:"],
      [585, "    loop"],
      [586, "    nop"],
    ],
  },
];

// Curated bucket push sequence for Block 3 (authentic SRAM addresses from $5400+)
const BUCKET_DEMO_NODES = [
  { id: 0, zIdx: 112, col: "#f2c14e", rPx: 7 },
  { id: 1, zIdx: 148, col: "#8b80f9", rPx: 5 },
  { id: 2, zIdx: 112, col: "#34d399", rPx: 8 },
  { id: 3, zIdx: 84,  col: "#f59e0b", rPx: 10 },
  { id: 4, zIdx: 148, col: "#38bdf8", rPx: 6 },
  { id: 5, zIdx: 112, col: "#fb7185", rPx: 7 },
  { id: 6, zIdx: 192, col: "#a78bfa", rPx: 4 },
  { id: 7, zIdx: 84,  col: "#34d399", rPx: 9 },
];
const BUCKET_SLOTS = [84, 112, 148, 192];

function fmtHex4(v) {
  return "$" + ((v & 0xffff) >>> 0).toString(16).toUpperCase().padStart(4, "0");
}

function fmtSigned(v) {
  return v >= 0 ? `+${v}` : `${v}`;
}

export function createSnesCodeTour(container) {
  if (!container) {
    return {
      setVisible() {},
      setData() {},
      setScene() {},
    };
  }

  const st = {
    visible: false,
    stepIdx: 0,
    playing: true,
    splatsFile: null,
    sceneIdx: 0,

    // Block 1: 3D rotation
    yawFloat: 28,
    pitchIdx: 10,
    sampleSplat: { x: 4620, y: 2180, z: 3440, r: 920, colorHex: "#F2C14E", colorIdx: 42 },

    // Block 2: INV_Z_LUT
    zIdx: 96,
    zDir: 1,

    // Block 3: Bucket link
    pushCount: 3,
    pushAccumMs: 0,

    // Block 4: Bayer & PLOT 8x8 patch
    plotCursor: 27,
    plotOpacity: 50,
    plotAccumMs: 0,

    lastTs: 0,
    rafId: 0,
  };

  container.innerHTML = `
    <div class="ct-shell">
      <div class="ct-toolbar">
        <div class="ct-file-meta">
          <span class="ct-file-badge">rom/src/gsu_3dgs.asm</span>
          <span class="ct-hw-note">SuperFX GSU-2 · 21.47 MHz</span>
        </div>

        <div class="ct-step-pills" role="tablist" aria-label="Assembly walkthrough steps">
          ${STEPS.map(
            (s, i) => `
            <button type="button" class="ct-pill${i === 0 ? " active" : ""}" data-ct-step="${i}" role="tab" aria-selected="${i === 0}">
              <span class="ct-pill-num">${s.num}</span>
              <span class="ct-pill-lbl">${s.shortTitle}</span>
            </button>
          `
          ).join("")}
        </div>

        <div class="ct-controls">
          <button type="button" class="ct-btn" id="snes-ct-prev" aria-label="Previous assembly block">← Prev</button>
          <button type="button" class="ct-btn ct-btn-play active" id="snes-ct-play" aria-pressed="true">❚❚ Pause</button>
          <button type="button" class="ct-btn" id="snes-ct-next" aria-label="Next assembly block">Next →</button>
        </div>
      </div>

      <div class="ct-stage" id="snes-ct-stage">
        <div class="ct-editor">
          <div class="ct-editor-head">
            <span class="ct-dots" aria-hidden="true"><i></i><i></i><i></i></span>
            <span class="ct-editor-file">gsu_3dgs.asm</span>
            <span class="ct-editor-range" id="snes-ct-range">L235–246</span>
          </div>
          <div class="ct-code-body" id="snes-ct-code">
            ${STEPS.map(
              (s, idx) => `
              ${idx > 0 ? `<div class="ct-fold" aria-hidden="true"><span>···</span></div>` : ""}
              <div class="ct-block${idx === 0 ? " is-active" : ""}" data-ct-block="${idx}" tabindex="0" role="button" aria-label="Inspect step ${s.num}: ${s.title}">
                <div class="ct-block-banner">
                  <span class="ct-block-num">${s.num}</span>
                  <span class="ct-block-name">${s.shortTitle}</span>
                  <span class="ct-block-tag">${s.blockTag}</span>
                </div>
                <div class="ct-code-scroll">
                  <pre class="ct-pre">${s.lines
                    .map(([ln, text]) =>
                      ln === null
                        ? `<span class="ct-line ct-ellipsis"><span class="ct-ln"></span><span class="ct-src">${escHtml(text)}</span></span>`
                        : `<span class="ct-line"><span class="ct-ln">${ln}</span><span class="ct-src">${highlightGsuLine(text)}</span></span>`
                    )
                    .join("")}</pre>
                </div>
              </div>
            `
            ).join("")}
          </div>
        </div>

        <div class="ct-bridge" aria-hidden="true">
          <svg class="ct-bridge-svg" id="snes-ct-bridge-svg" preserveAspectRatio="none">
            <defs>
              <linearGradient id="snes-brace-grad" x1="0" y1="0" x2="1" y2="0">
                <stop offset="0%" stop-color="var(--gold)" stop-opacity="0.95" />
                <stop offset="100%" stop-color="var(--emerald)" stop-opacity="0.95" />
              </linearGradient>
              <filter id="snes-brace-glow" x="-30%" y="-10%" width="160%" height="120%">
                <feGaussianBlur stdDeviation="2.5" result="blur" />
                <feMerge>
                  <feMergeNode in="blur" />
                  <feMergeNode in="SourceGraphic" />
                </feMerge>
              </filter>
            </defs>
            <path id="snes-ct-brace-path" class="ct-brace-stroke" fill="none" />
            <path id="snes-ct-conn-glow" class="ct-conn-glow" fill="none" />
            <path id="snes-ct-conn-path" class="ct-conn-stroke" fill="none" />
            <path id="snes-ct-conn-pulse" class="ct-conn-pulse" fill="none" />
            <circle id="snes-ct-conn-dot" r="4.5" class="ct-conn-dot" />
          </svg>
        </div>

        <div class="ct-mobile-link" aria-hidden="true">
          <span class="ct-mobile-link-line"></span>
          <span class="ct-mobile-link-tag" id="snes-ct-mobile-tag">L235–246 → Live GSU-2 State</span>
          <span class="ct-mobile-link-line"></span>
        </div>

        <div class="ct-visual-col">
          <div class="ct-visual-card" id="snes-ct-visual-card">
            <div class="ct-vis-head">
              <span class="ct-vis-step" id="snes-ct-vis-step">01 / 04</span>
              <span class="ct-vis-tag" id="snes-ct-vis-tag">Cache Block 1 · $01:8200</span>
            </div>
            <h4 class="ct-vis-title" id="snes-ct-vis-title"></h4>
            <p class="ct-vis-desc" id="snes-ct-vis-desc"></p>

            <!-- Panel 0: 3D Rotation FMULT -->
            <div class="ct-pane" data-ct-pane="0">
              <div class="ct-dual-canvas">
                <div class="ct-canvas-box">
                  <div class="ct-canvas-cap">3D Orbit (Q2.14)</div>
                  <canvas id="snes-ct-c0-3d" width="180" height="144"></canvas>
                </div>
                <div class="ct-canvas-box">
                  <div class="ct-canvas-cap">160×128 Screen Grid</div>
                  <canvas id="snes-ct-c0-2d" width="180" height="144"></canvas>
                </div>
              </div>
              <div class="ct-mini-ctrl">
                <label class="ct-slider-lbl" for="snes-ct-yaw">
                  <span>Camera Yaw</span>
                  <span class="mono gold" id="snes-ct-yaw-val">28 / 256</span>
                </label>
                <input type="range" class="studio-range" id="snes-ct-yaw" min="0" max="255" value="28" />
              </div>
              <div class="ct-reg-grid" id="snes-ct-regs-0"></div>
              <div class="ct-rot-budget-strip">
                <span><strong>8 FMULTs</strong> rotate (<code>R01 = 0</code>) + <strong>3</strong> project</span>
                <span>Isotropic radius: <strong>1 FMULT</strong> · ~10–12 ms / 1,500 splats</span>
              </div>
            </div>

            <!-- Panel 1: Zero-Division Projection INV_Z_LUT -->
            <div class="ct-pane" data-ct-pane="1" hidden>
              <div class="ct-invz-grid">
                <div class="ct-canvas-box">
                  <div class="ct-canvas-cap">INV_Z_LUT[0..255] · ROM $41:$0200</div>
                  <canvas id="snes-ct-c1-lut" width="230" height="140"></canvas>
                </div>
                <div class="ct-canvas-box ct-radius-box">
                  <div class="ct-canvas-cap">Scaled Radius</div>
                  <canvas id="snes-ct-c1-rad" width="120" height="140"></canvas>
                </div>
              </div>
              <div class="ct-mini-ctrl">
                <label class="ct-slider-lbl" for="snes-ct-zidx">
                  <span>Depth Index z_idx</span>
                  <span class="mono gold" id="snes-ct-zidx-val">z_idx = 96</span>
                </label>
                <input type="range" class="studio-range" id="snes-ct-zidx" min="0" max="255" value="96" />
              </div>
              <div class="ct-reg-grid" id="snes-ct-regs-1"></div>
            </div>

            <!-- Panel 2: O(N) Depth Bucket Link -->
            <div class="ct-pane" data-ct-pane="2" hidden>
              <div class="ct-bucket-board" id="snes-ct-bucket-board"></div>
              <div class="ct-inline-actions">
                <button type="button" class="ct-act-btn" id="snes-ct-push-node">Push Next Splat →</button>
                <button type="button" class="ct-act-btn ct-act-ghost" id="snes-ct-reset-bkt">Clear SRAM</button>
              </div>
              <div class="ct-reg-grid" id="snes-ct-regs-2"></div>
            </div>

            <!-- Panel 3: Bayer Dither & PLOT -->
            <div class="ct-pane" data-ct-pane="3" hidden>
              <div class="ct-plot-layout">
                <div class="ct-canvas-box ct-plot-box">
                  <div class="ct-canvas-cap">8×8 Splat Patch → Mode 3 Bitplanes</div>
                  <canvas id="snes-ct-c3-patch" width="208" height="208"></canvas>
                </div>
                <div class="ct-plot-side">
                  <div class="ct-plot-decision" id="snes-ct-plot-decision">PLOT</div>
                  <div class="ct-plot-formula" id="snes-ct-plot-formula"></div>
                  <div class="ct-mini-ctrl">
                    <label class="ct-slider-lbl" for="snes-ct-op">
                      <span>R7 Opacity</span>
                      <span class="mono gold" id="snes-ct-op-val">50 / 64</span>
                    </label>
                    <input type="range" class="studio-range" id="snes-ct-op" min="8" max="64" value="50" />
                  </div>
                  <div class="ct-inline-actions">
                    <button type="button" class="ct-act-btn" id="snes-ct-step-px">Step Pixel</button>
                    <button type="button" class="ct-act-btn ct-act-ghost" id="snes-ct-reset-px">Restart</button>
                  </div>
                </div>
              </div>
              <div class="ct-reg-grid" id="snes-ct-regs-3"></div>
            </div>
          </div>
        </div>
      </div>
    </div>
  `;

  const dom = {
    stage: container.querySelector("#snes-ct-stage"),
    codeBody: container.querySelector("#snes-ct-code"),
    range: container.querySelector("#snes-ct-range"),
    mobileTag: container.querySelector("#snes-ct-mobile-tag"),
    visualCard: container.querySelector("#snes-ct-visual-card"),
    visStep: container.querySelector("#snes-ct-vis-step"),
    visTag: container.querySelector("#snes-ct-vis-tag"),
    visTitle: container.querySelector("#snes-ct-vis-title"),
    visDesc: container.querySelector("#snes-ct-vis-desc"),
    bridgeSvg: container.querySelector("#snes-ct-bridge-svg"),
    bracePath: container.querySelector("#snes-ct-brace-path"),
    connGlow: container.querySelector("#snes-ct-conn-glow"),
    connPath: container.querySelector("#snes-ct-conn-path"),
    connPulse: container.querySelector("#snes-ct-conn-pulse"),
    connDot: container.querySelector("#snes-ct-conn-dot"),
    btnPrev: container.querySelector("#snes-ct-prev"),
    btnPlay: container.querySelector("#snes-ct-play"),
    btnNext: container.querySelector("#snes-ct-next"),
    pills: Array.from(container.querySelectorAll("[data-ct-step]")),
    blocks: Array.from(container.querySelectorAll("[data-ct-block]")),
    panes: Array.from(container.querySelectorAll("[data-ct-pane]")),

    c0_3d: container.querySelector("#snes-ct-c0-3d"),
    c0_2d: container.querySelector("#snes-ct-c0-2d"),
    yawSlider: container.querySelector("#snes-ct-yaw"),
    yawVal: container.querySelector("#snes-ct-yaw-val"),
    regs0: container.querySelector("#snes-ct-regs-0"),

    c1_lut: container.querySelector("#snes-ct-c1-lut"),
    c1_rad: container.querySelector("#snes-ct-c1-rad"),
    zidxSlider: container.querySelector("#snes-ct-zidx"),
    zidxVal: container.querySelector("#snes-ct-zidx-val"),
    regs1: container.querySelector("#snes-ct-regs-1"),

    bucketBoard: container.querySelector("#snes-ct-bucket-board"),
    btnPushNode: container.querySelector("#snes-ct-push-node"),
    btnResetBkt: container.querySelector("#snes-ct-reset-bkt"),
    regs2: container.querySelector("#snes-ct-regs-2"),

    c3_patch: container.querySelector("#snes-ct-c3-patch"),
    plotDecision: container.querySelector("#snes-ct-plot-decision"),
    plotFormula: container.querySelector("#snes-ct-plot-formula"),
    opSlider: container.querySelector("#snes-ct-op"),
    opVal: container.querySelector("#snes-ct-op-val"),
    btnStepPx: container.querySelector("#snes-ct-step-px"),
    btnResetPx: container.querySelector("#snes-ct-reset-px"),
    regs3: container.querySelector("#snes-ct-regs-3"),
  };

  function pickRepresentativeSplat() {
    if (!st.splatsFile) return;
    const sc = st.splatsFile.scenes[st.sceneIdx];
    if (!sc || sc.numSplats === 0) return;
    // Choose a bright, off-center splat so 3D rotation is easy to follow
    let best = 0;
    let bestScore = -1;
    for (let i = 0; i < sc.numSplats; i++) {
      const dist = Math.hypot(sc.xs[i], sc.zs[i]);
      const score = (dist > 2600 && dist < 7200 ? 1000 : 0) + sc.opacities[i] * 8 + sc.radii[i] * 0.1;
      if (score > bestScore && sc.colors[i] >= 4) {
        bestScore = score;
        best = i;
      }
    }
    st.sampleSplat = {
      x: sc.xs[best],
      y: sc.ys[best],
      z: sc.zs[best],
      r: Math.max(480, sc.radii[best]),
      colorIdx: sc.colors[best],
      colorHex: bgr555ToHex(sc.palette555[sc.colors[best]]),
    };
  }

  function regCells(items) {
    return items
      .map(
        ([k, v, cls]) => `
        <div class="ct-reg">
          <span class="ct-reg-k">${k}</span>
          <strong class="ct-reg-v${cls ? " " + cls : ""}">${v}</strong>
        </div>
      `
      )
      .join("");
  }

  function updateBridge() {
    if (!st.visible) return;
    const bridgeWrap = dom.bridgeSvg.parentElement;
    if (!bridgeWrap || getComputedStyle(bridgeWrap).display === "none") return;

    const activeBlock = dom.blocks[st.stepIdx];
    if (!activeBlock) return;

    const bRect = bridgeWrap.getBoundingClientRect();
    const edRect = dom.codeBody.getBoundingClientRect();
    const blkRect = activeBlock.getBoundingClientRect();
    const visRect = dom.visualCard.getBoundingClientRect();

    const w = Math.max(48, Math.round(bRect.width));
    const h = Math.max(200, Math.round(bRect.height));
    dom.bridgeSvg.setAttribute("viewBox", `0 0 ${w} ${h}`);

    const minY = Math.max(6, edRect.top - bRect.top + 4);
    const maxY = Math.min(h - 6, edRect.bottom - bRect.top - 4);
    const topY = Math.max(minY, Math.min(maxY - 24, blkRect.top - bRect.top + 6));
    const botY = Math.max(topY + 24, Math.min(maxY, blkRect.bottom - bRect.top - 6));
    const midY = (topY + botY) * 0.5;
    const span = Math.max(24, botY - topY);
    const r = Math.min(11, span * 0.18);

    const x0 = 2;
    const xStem = 11;
    const xTip = 20;

    // Smooth curly brace '}' hugging the active code block
    const braceD = [
      `M ${x0} ${topY}`,
      `Q ${xStem} ${topY} ${xStem} ${topY + r}`,
      `L ${xStem} ${midY - r}`,
      `Q ${xStem} ${midY} ${xTip} ${midY}`,
      `Q ${xStem} ${midY} ${xStem} ${midY + r}`,
      `L ${xStem} ${botY - r}`,
      `Q ${xStem} ${botY} ${x0} ${botY}`,
    ].join(" ");

    // Target anchor on left edge of the live visual card
    const targetY = Math.max(28, Math.min(h - 28, visRect.top - bRect.top + Math.min(112, visRect.height * 0.34)));
    const xEnd = w - 6;
    const c1x = xTip + (xEnd - xTip) * 0.48;
    const c2x = xTip + (xEnd - xTip) * 0.52;
    const connD = `M ${xTip} ${midY} C ${c1x} ${midY}, ${c2x} ${targetY}, ${xEnd} ${targetY}`;

    dom.bracePath.setAttribute("d", braceD);
    dom.connGlow.setAttribute("d", connD);
    dom.connPath.setAttribute("d", connD);
    dom.connPulse.setAttribute("d", connD);
    dom.connDot.setAttribute("cx", String(xEnd));
    dom.connDot.setAttribute("cy", String(targetY));
  }

  function renderStep0() {
    const yawIdx = ((Math.round(st.yawFloat) % 256) + 256) % 256;
    const m = rotationMatrixQ15(yawIdx, st.pitchIdx);
    const sp = st.sampleSplat;

    const vx = fmult(sp.x, m.r00) + fmult(sp.z, m.r02);
    const vy = fmult(sp.x, m.r10) + fmult(sp.y, m.r11) + fmult(sp.z, m.r12);
    const vzSum = fmult(sp.x, m.r20) + fmult(sp.y, m.r21) + fmult(sp.z, m.r22);
    const camRel = DEFAULT_CAM_DIST - Z_NEAR;
    const vzRel = vzSum + camRel;
    const zIdx = Math.max(0, Math.min(255, vzRel >> 7));
    const iz = INV_Z_LUT[zIdx];
    const sx = CX + fmult(vx, iz);
    const sy = CY - fmult(vy, iz);

    dom.yawSlider.value = String(yawIdx);
    dom.yawVal.textContent = `yaw ${yawIdx} / 256 (${Math.round((yawIdx * 360) / 256)}°)`;

    // Left mini canvas: 3D wireframe cube + rotating splat
    const c3 = dom.c0_3d.getContext("2d");
    const w3 = dom.c0_3d.width;
    const h3 = dom.c0_3d.height;
    c3.fillStyle = "#090c13";
    c3.fillRect(0, 0, w3, h3);

    const proj3 = (x, y, z) => {
      const rx = fmult(x, m.r00) + fmult(z, m.r02);
      const ry = fmult(x, m.r10) + fmult(y, m.r11) + fmult(z, m.r12);
      const rz = fmult(x, m.r20) + fmult(y, m.r21) + fmult(z, m.r22) + DEFAULT_CAM_DIST;
      const sc = 195 / Math.max(0.6, rz / 8192);
      return [w3 * 0.5 + (rx / 8192) * sc, h3 * 0.5 - (ry / 8192) * sc];
    };

    const B = 5800;
    const verts = [
      [-B, -B, -B], [B, -B, -B], [B, B, -B], [-B, B, -B],
      [-B, -B, B], [B, -B, B], [B, B, B], [-B, B, B],
    ].map(([x, y, z]) => proj3(x, y, z));
    const edges = [
      [0, 1], [1, 2], [2, 3], [3, 0],
      [4, 5], [5, 6], [6, 7], [7, 4],
      [0, 4], [1, 5], [2, 6], [3, 7],
    ];

    c3.strokeStyle = "rgba(139, 128, 249, 0.52)";
    c3.lineWidth = 1;
    c3.beginPath();
    for (const [a, b] of edges) {
      c3.moveTo(verts[a][0], verts[a][1]);
      c3.lineTo(verts[b][0], verts[b][1]);
    }
    c3.stroke();

    // Orbit ring at splat's y height
    const radXZ = Math.hypot(sp.x, sp.z);
    c3.strokeStyle = "rgba(242, 193, 78, 0.25)";
    c3.setLineDash([3, 3]);
    c3.beginPath();
    for (let k = 0; k <= 36; k++) {
      const a = (k / 36) * Math.PI * 2;
      const [px, py] = proj3(Math.cos(a) * radXZ, sp.y, Math.sin(a) * radXZ);
      if (k === 0) c3.moveTo(px, py);
      else c3.lineTo(px, py);
    }
    c3.stroke();
    c3.setLineDash([]);

    // Origin to splat vector
    const [ox, oy] = proj3(0, 0, 0);
    const [px, py] = proj3(sp.x, sp.y, sp.z);
    c3.strokeStyle = "rgba(242, 193, 78, 0.75)";
    c3.lineWidth = 1.5;
    c3.beginPath();
    c3.moveTo(ox, oy);
    c3.lineTo(px, py);
    c3.stroke();

    c3.fillStyle = sp.colorHex;
    c3.beginPath();
    c3.arc(px, py, 6.5, 0, Math.PI * 2);
    c3.fill();
    c3.strokeStyle = "#fff";
    c3.lineWidth = 1.4;
    c3.stroke();

    // Right mini canvas: 160x128 Mode 3 grid + projected dot
    const c2 = dom.c0_2d.getContext("2d");
    const w2 = dom.c0_2d.width;
    const h2 = dom.c0_2d.height;
    c2.fillStyle = "#090c13";
    c2.fillRect(0, 0, w2, h2);

    const gx0 = 10;
    const gy0 = 8;
    const gw = w2 - 20;
    const gh = h2 - 16;
    c2.strokeStyle = "rgba(255,255,255,0.08)";
    c2.lineWidth = 1;
    c2.strokeRect(gx0, gy0, gw, gh);
    for (let i = 1; i < 4; i++) {
      c2.beginPath();
      c2.moveTo(gx0 + (gw * i) / 4, gy0);
      c2.lineTo(gx0 + (gw * i) / 4, gy0 + gh);
      c2.moveTo(gx0, gy0 + (gh * i) / 4);
      c2.lineTo(gx0 + gw, gy0 + (gh * i) / 4);
      c2.stroke();
    }

    const dx = gx0 + (Math.max(0, Math.min(WIDTH, sx)) / WIDTH) * gw;
    const dy = gy0 + (Math.max(0, Math.min(HEIGHT, sy)) / HEIGHT) * gh;

    c2.strokeStyle = "rgba(52, 211, 153, 0.45)";
    c2.setLineDash([2, 2]);
    c2.beginPath();
    c2.moveTo(dx, gy0);
    c2.lineTo(dx, gy0 + gh);
    c2.moveTo(gx0, dy);
    c2.lineTo(gx0 + gw, dy);
    c2.stroke();
    c2.setLineDash([]);

    const rDraw = Math.max(3, Math.min(12, Math.round(fmult(sp.r, iz))));
    c2.fillStyle = "rgba(242, 193, 78, 0.25)";
    c2.beginPath();
    c2.arc(dx, dy, rDraw * 1.15, 0, Math.PI * 2);
    c2.fill();
    c2.fillStyle = "#34d399";
    c2.beginPath();
    c2.arc(dx, dy, 3.6, 0, Math.PI * 2);
    c2.fill();

    c2.fillStyle = "#eef1f6";
    c2.font = "10px ui-monospace, monospace";
    c2.fillText(`(${sx}, ${sy})`, Math.min(w2 - 58, Math.max(14, dx + 7)), Math.max(20, dy - 6));

    dom.regs0.innerHTML = regCells([
      ["R7 · x", fmtSigned(sp.x), ""],
      ["R8 · y", fmtSigned(sp.y), ""],
      ["R9 · z", fmtSigned(sp.z), ""],
      ["R6 · R22", fmtSigned(m.r22), "indigo"],
      ["R3 · vz sum", fmtSigned(vzSum), "gold"],
      ["R0 · vz-8192", fmtSigned(vzRel), "emerald"],
    ]);
  }

  function renderStep1() {
    const zIdx = st.zIdx;
    const iz = INV_Z_LUT[zIdx];
    const radQ13 = st.sampleSplat.r || 920;
    const rawR = fmult(radQ13, iz);
    const rPx = Math.max(1, Math.min(15, rawR));
    const romOff = 0x0200 + zIdx * 2;

    dom.zidxSlider.value = String(zIdx);
    dom.zidxVal.textContent = `z_idx = ${zIdx} · ROM $41:${fmtHex4(romOff).slice(1)}`;

    // Plot INV_Z_LUT curve
    const ctx = dom.c1_lut.getContext("2d");
    const w = dom.c1_lut.width;
    const h = dom.c1_lut.height;
    ctx.fillStyle = "#090c13";
    ctx.fillRect(0, 0, w, h);

    const pad = { l: 10, r: 10, t: 14, b: 18 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    // Gridlines
    ctx.strokeStyle = "rgba(255,255,255,0.06)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 3; i++) {
      const y = pad.t + (ph * i) / 3;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(w - pad.r, y);
      ctx.stroke();
    }

    const maxV = INV_Z_LUT[0];
    const minV = INV_Z_LUT[255];
    const xOf = (i) => pad.l + (i / 255) * pw;
    const yOf = (val) => pad.t + ph - ((val - minV) / (maxV - minV)) * ph;

    // Fill area
    ctx.beginPath();
    ctx.moveTo(xOf(0), pad.t + ph);
    for (let i = 0; i < 256; i += 2) {
      ctx.lineTo(xOf(i), yOf(INV_Z_LUT[i]));
    }
    ctx.lineTo(xOf(255), yOf(INV_Z_LUT[255]));
    ctx.lineTo(xOf(255), pad.t + ph);
    ctx.closePath();
    ctx.fillStyle = "rgba(242, 193, 78, 0.14)";
    ctx.fill();

    // Curve
    ctx.beginPath();
    for (let i = 0; i < 256; i++) {
      const x = xOf(i);
      const y = yOf(INV_Z_LUT[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = "#f2c14e";
    ctx.lineWidth = 2;
    ctx.stroke();

    // Active cursor
    const cx = xOf(zIdx);
    const cy = yOf(iz);
    ctx.strokeStyle = "rgba(52, 211, 153, 0.75)";
    ctx.setLineDash([3, 2]);
    ctx.beginPath();
    ctx.moveTo(cx, pad.t);
    ctx.lineTo(cx, pad.t + ph);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = "#34d399";
    ctx.beginPath();
    ctx.arc(cx, cy, 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#090c13";
    ctx.lineWidth = 1.5;
    ctx.stroke();

    ctx.fillStyle = "#98a2b3";
    ctx.font = "9.5px ui-monospace, monospace";
    ctx.fillText("Near (0)", pad.l, h - 4);
    ctx.fillText("Far (255)", w - 58, h - 4);

    // Scaled splat radius preview
    const rctx = dom.c1_rad.getContext("2d");
    const rw = dom.c1_rad.width;
    const rh = dom.c1_rad.height;
    rctx.fillStyle = "#090c13";
    rctx.fillRect(0, 0, rw, rh);

    const mx = rw * 0.5;
    const my = rh * 0.48;
    // Max radius reference ring
    rctx.strokeStyle = "rgba(255,255,255,0.1)";
    rctx.setLineDash([2, 2]);
    rctx.beginPath();
    rctx.arc(mx, my, 45, 0, Math.PI * 2);
    rctx.stroke();
    rctx.setLineDash([]);

    const pxR = rPx * 3;
    const grad = rctx.createRadialGradient(mx, my, 0, mx, my, Math.max(4, pxR));
    grad.addColorStop(0, "rgba(242, 193, 78, 0.95)");
    grad.addColorStop(0.55, "rgba(242, 193, 78, 0.45)");
    grad.addColorStop(1, "rgba(242, 193, 78, 0)");
    rctx.fillStyle = grad;
    rctx.beginPath();
    rctx.arc(mx, my, Math.max(4, pxR), 0, Math.PI * 2);
    rctx.fill();

    rctx.strokeStyle = "#34d399";
    rctx.lineWidth = 1.2;
    rctx.beginPath();
    rctx.arc(mx, my, pxR, 0, Math.PI * 2);
    rctx.stroke();

    rctx.fillStyle = "#eef1f6";
    rctx.font = "11px ui-monospace, monospace";
    rctx.textAlign = "center";
    rctx.fillText(`r_px = ${rPx}`, mx, rh - 10);
    rctx.textAlign = "left";

    dom.regs1.innerHTML = regCells([
      ["R3 · z_idx", String(zIdx), ""],
      ["R14 · ROM", fmtHex4(romOff), "indigo"],
      ["R4 · inv_z", String(iz), "gold"],
      ["V_SPLAT_RAD", String(radQ13), ""],
      ["R5 · r_px", `${rPx} px`, "emerald"],
      ["Divisions", "0", "emerald"],
    ]);
  }

  function renderStep2() {
    const activeNodes = BUCKET_DEMO_NODES.slice(0, st.pushCount);
    const chains = new Map();
    for (const z of BUCKET_SLOTS) chains.set(z, []);

    let lastNode = null;
    let prevHead = 0xffff;
    for (const node of activeNodes) {
      const list = chains.get(node.zIdx);
      const nodeAddr = 0x5400 + node.id * 8;
      prevHead = list.length > 0 ? list[0].addr : 0xffff;
      const entry = { ...node, addr: nodeAddr, nextPtr: prevHead };
      list.unshift(entry);
      lastNode = entry;
    }

    dom.bucketBoard.innerHTML = BUCKET_SLOTS.map((z) => {
      const list = chains.get(z);
      const isHot = lastNode && lastNode.zIdx === z;
      const headAddr = list.length > 0 ? fmtHex4(list[0].addr) : "$FFFF";
      return `
        <div class="ct-bkt-row${isHot ? " is-hot" : ""}">
          <div class="ct-bkt-head">
            <span class="ct-bkt-idx">HEAD[${z}]</span>
            <code class="ct-bkt-ptr">${headAddr}</code>
          </div>
          <div class="ct-bkt-chain">
            ${
              list.length === 0
                ? `<span class="ct-bkt-empty">empty ($FFFF)</span>`
                : list
                    .map(
                      (n, ni) => `
                    <span class="ct-bkt-arr">→</span>
                    <span class="ct-node-chip${isHot && ni === 0 ? " is-new" : ""}">
                      <i class="ct-node-dot" style="background:${n.col}"></i>
                      <span>${fmtHex4(n.addr)}</span>
                      <small>next:${fmtHex4(n.nextPtr)}</small>
                    </span>
                  `
                    )
                    .join("")
            }
          </div>
        </div>
      `;
    }).join("");

    const bktAddr = lastNode ? 0x0200 + lastNode.zIdx * 2 : 0x0200;
    dom.regs2.innerHTML = regCells([
      ["V_ZIDX", lastNode ? String(lastNode.zIdx) : "—", ""],
      ["R4 · &HEAD[z]", fmtHex4(bktAddr), "indigo"],
      ["R0 · old head", lastNode ? fmtHex4(lastNode.nextPtr) : "$FFFF", ""],
      ["R11 · node_ptr", lastNode ? fmtHex4(lastNode.addr) : "$5400", "gold"],
      ["V_VISCNT", String(st.pushCount), "emerald"],
      ["Complexity", "O(1) / splat", "emerald"],
    ]);
  }

  function renderStep3() {
    // 8x8 crop centered inside GAUSS_LUTS[4] (9x9 table, rows 0..7, cols 0..7)
    const r = 4;
    const stride = 2 * r + 1;
    const gLut = GAUSS_LUTS[r];
    const op = st.plotOpacity;
    const cursor = st.plotCursor % 64;
    const curY = cursor >> 3;
    const curX = cursor & 7;

    dom.opSlider.value = String(op);
    dom.opVal.textContent = `${op} / 64`;

    const ctx = dom.c3_patch.getContext("2d");
    const size = dom.c3_patch.width;
    const cell = size / 8;
    ctx.fillStyle = "#090c13";
    ctx.fillRect(0, 0, size, size);

    const splatHex = st.sampleSplat.colorHex || "#F2C14E";
    let activeGauss = 0;
    let activeAlpha = 0;
    let activeBayer = 0;
    let activePlot = false;
    let plottedCount = 0;

    for (let y = 0; y < 8; y++) {
      for (let x = 0; x < 8; x++) {
        const idx = y * 8 + x;
        const g = gLut[y * stride + x];
        const alpha = (g * op) >> 8;
        const bayer = BAYER4[(y & 3) * 4 + (x & 3)];
        const willPlot = alpha > bayer;
        const visited = idx <= cursor;

        if (visited && willPlot) plottedCount++;
        if (idx === cursor) {
          activeGauss = g;
          activeAlpha = alpha;
          activeBayer = bayer;
          activePlot = willPlot;
        }

        const px = x * cell;
        const py = y * cell;

        if (visited && willPlot) {
          ctx.fillStyle = splatHex;
          ctx.fillRect(px + 1.5, py + 1.5, cell - 3, cell - 3);
        } else {
          // Faint Gaussian preview for unvisited/skipped pixels
          const aBg = (g / 64) * 0.22;
          ctx.fillStyle = `rgba(139, 128, 249, ${aBg.toFixed(3)})`;
          ctx.fillRect(px + 1.5, py + 1.5, cell - 3, cell - 3);
        }

        ctx.strokeStyle = "rgba(255,255,255,0.08)";
        ctx.lineWidth = 1;
        ctx.strokeRect(px + 0.5, py + 0.5, cell - 1, cell - 1);

        // Subtle Bayer threshold number
        ctx.fillStyle = visited && willPlot ? "rgba(9,11,16,0.72)" : "rgba(152,162,179,0.55)";
        ctx.font = "9px ui-monospace, monospace";
        ctx.textAlign = "center";
        ctx.fillText(String(bayer), px + cell * 0.5, py + cell * 0.63);
      }
    }
    ctx.textAlign = "left";

    // Highlight active pixel being evaluated by R1, R2
    ctx.strokeStyle = activePlot ? "#34d399" : "#f59e0b";
    ctx.lineWidth = 2.4;
    ctx.strokeRect(curX * cell + 1.5, curY * cell + 1.5, cell - 3, cell - 3);

    dom.plotDecision.textContent = activePlot ? "PLOT → Mode 3" : "SKIP (bge)";
    dom.plotDecision.className = "ct-plot-decision " + (activePlot ? "is-plot" : "is-skip");
    dom.plotFormula.innerHTML =
      `<code>(${activeGauss} × ${op}) >> 8 = <strong>${activeAlpha}</strong> ${activePlot ? ">" : "≤"} Bayer[${curY & 3},${curX & 3}]=${activeBayer}</code>`;

    const regName = ["R3", "R4", "R5", "R6"][curX & 3];
    dom.regs3.innerHTML = regCells([
      ["R1 · PLOT X", String(76 + curX), ""],
      ["R2 · PLOT Y", String(60 + curY), ""],
      ["COLOR", `#${st.sampleSplat.colorIdx || 42}`, "gold"],
      ["R0 · (g*op)>>8", String(activeAlpha), "indigo"],
      [`${regName} · Bayer`, String(activeBayer), ""],
      ["Plotted", `${plottedCount} px`, "emerald"],
    ]);
  }

  function renderActiveVisual() {
    if (st.stepIdx === 0) renderStep0();
    else if (st.stepIdx === 1) renderStep1();
    else if (st.stepIdx === 2) renderStep2();
    else renderStep3();
  }

  function setStep(idx) {
    st.stepIdx = ((idx % STEPS.length) + STEPS.length) % STEPS.length;
    const step = STEPS[st.stepIdx];

    dom.range.textContent = step.lineRange;
    dom.mobileTag.textContent = `${step.lineRange} → ${step.shortTitle}`;
    dom.visStep.textContent = `${step.num} / 0${STEPS.length}`;
    dom.visTag.textContent = step.blockTag;
    dom.visTitle.textContent = step.title;
    dom.visDesc.textContent = step.summary;

    dom.pills.forEach((p, i) => {
      const on = i === st.stepIdx;
      p.classList.toggle("active", on);
      p.setAttribute("aria-selected", String(on));
    });
    dom.blocks.forEach((b, i) => {
      b.classList.toggle("is-active", i === st.stepIdx);
    });
    dom.panes.forEach((p, i) => {
      p.hidden = i !== st.stepIdx;
    });

    const activeBlk = dom.blocks[st.stepIdx];
    if (activeBlk && dom.codeBody) {
      const targetTop = Math.max(
        0,
        activeBlk.offsetTop - Math.max(12, (dom.codeBody.clientHeight - activeBlk.offsetHeight) * 0.35)
      );
      dom.codeBody.scrollTop = targetTop;
    }

    renderActiveVisual();
    requestAnimationFrame(updateBridge);
  }

  function setPlaying(on) {
    st.playing = Boolean(on);
    dom.btnPlay.classList.toggle("active", st.playing);
    dom.btnPlay.setAttribute("aria-pressed", String(st.playing));
    dom.btnPlay.textContent = st.playing ? "❚❚ Pause" : "▶ Play";
  }

  function tick(ts) {
    st.rafId = 0;
    if (!st.visible) return;
    const dt = st.lastTs ? Math.min(100, ts - st.lastTs) : 16;
    st.lastTs = ts;

    if (st.playing) {
      if (st.stepIdx === 0) {
        st.yawFloat = (st.yawFloat + dt * 0.024) % 256;
        renderStep0();
      } else if (st.stepIdx === 1) {
        st.zIdx += st.zDir * (dt * 0.055);
        if (st.zIdx >= 248) {
          st.zIdx = 248;
          st.zDir = -1;
        } else if (st.zIdx <= 8) {
          st.zIdx = 8;
          st.zDir = 1;
        }
        st.zIdx = Math.round(st.zIdx);
        renderStep1();
      } else if (st.stepIdx === 2) {
        st.pushAccumMs += dt;
        if (st.pushAccumMs >= 1150) {
          st.pushAccumMs = 0;
          st.pushCount = st.pushCount >= BUCKET_DEMO_NODES.length ? 1 : st.pushCount + 1;
          renderStep2();
        }
      } else if (st.stepIdx === 3) {
        st.plotAccumMs += dt;
        if (st.plotAccumMs >= 145) {
          st.plotAccumMs = 0;
          st.plotCursor = (st.plotCursor + 1) % 64;
          renderStep3();
        }
      }
    }

    st.rafId = requestAnimationFrame(tick);
  }

  // Event bindings
  dom.pills.forEach((btn, i) => btn.addEventListener("click", () => setStep(i)));
  dom.blocks.forEach((blk, i) => {
    blk.addEventListener("click", () => setStep(i));
    blk.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        setStep(i);
      }
    });
  });

  dom.btnPrev.addEventListener("click", () => setStep(st.stepIdx - 1));
  dom.btnNext.addEventListener("click", () => setStep(st.stepIdx + 1));
  dom.btnPlay.addEventListener("click", () => setPlaying(!st.playing));

  dom.yawSlider.addEventListener("input", () => {
    setPlaying(false);
    st.yawFloat = Number(dom.yawSlider.value);
    renderStep0();
  });

  dom.zidxSlider.addEventListener("input", () => {
    setPlaying(false);
    st.zIdx = Number(dom.zidxSlider.value);
    renderStep1();
  });

  dom.btnPushNode.addEventListener("click", () => {
    setPlaying(false);
    st.pushCount = st.pushCount >= BUCKET_DEMO_NODES.length ? 1 : st.pushCount + 1;
    renderStep2();
    requestAnimationFrame(updateBridge);
  });
  dom.btnResetBkt.addEventListener("click", () => {
    setPlaying(false);
    st.pushCount = 0;
    renderStep2();
    requestAnimationFrame(updateBridge);
  });

  dom.opSlider.addEventListener("input", () => {
    st.plotOpacity = Number(dom.opSlider.value);
    renderStep3();
  });
  dom.btnStepPx.addEventListener("click", () => {
    setPlaying(false);
    st.plotCursor = (st.plotCursor + 1) % 64;
    renderStep3();
  });
  dom.btnResetPx.addEventListener("click", () => {
    st.plotCursor = 0;
    renderStep3();
  });

  const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(() => updateBridge()) : null;
  ro?.observe(dom.stage);
  ro?.observe(dom.visualCard);
  dom.codeBody.addEventListener("scroll", updateBridge, { passive: true });
  window.addEventListener("resize", updateBridge);
  window.addEventListener("scroll", () => {
    if (st.visible) updateBridge();
  }, { passive: true });

  setStep(0);

  return {
    setVisible(vis) {
      st.visible = Boolean(vis);
      if (st.visible) {
        st.lastTs = 0;
        renderActiveVisual();
        requestAnimationFrame(() => {
          updateBridge();
          if (!st.rafId) st.rafId = requestAnimationFrame(tick);
        });
      } else if (st.rafId) {
        cancelAnimationFrame(st.rafId);
        st.rafId = 0;
      }
    },
    setData(splatsFile) {
      st.splatsFile = splatsFile;
      pickRepresentativeSplat();
      renderActiveVisual();
    },
    setScene(idx) {
      st.sceneIdx = idx;
      pickRepresentativeSplat();
      renderActiveVisual();
    },
    setStep(idx) {
      setStep(idx);
    },
  };
}
