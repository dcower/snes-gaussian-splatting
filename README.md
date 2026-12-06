# SUPER FX² // 2026 RELICS — Real-Time 3D Gaussian Splatting on a 1993 SNES

> **2023 volumetric 3D Gaussian Splatting trained in PyTorch, quantized with Bayer-dither-aware QAT, and executing natively in real time on a 1993 21.47 MHz Nintendo SuperFX (GSU-2) cartridge.**

No floating-point coprocessor. No host-side rendering cheats. Every single pixel is transformed by real 16-bit SuperFX **`FMULT`** instructions, depth-sorted in 64 KB cartridge SRAM via O(N) 256-bucket radix sort, and rasterized into **256-color SNES Mode 3** bitplanes using hardware **`PLOT`** + 4×4 Bayer ordered dithering—strictly inside the GSU-2's **512-byte instruction cache**.

---

## Live Animated `bsnes` SuperFX Demos (Captured Direct from Real `.sfc` ROM)

Every single frame below was captured directly from cycle-accurate **`bsnes_libretro`** executing [`rom/out/snes_3dgs.sfc`](rom/out/snes_3dgs.sfc) at **1× authentic NTSC SuperFX GSU-2 timing** (~6.0–7.5 FPS in Full Gaussian `GAUS` mode, jumping to **15 FPS** when `X` toggles live Splat-Center Point Cloud `PTS` mode — zero host-side cheats, zero speedup):

<p align="center">
  <img src="rom/out/gifs/snes_3dgs_showcase.gif" alt="SUPER FX2 2026 RELICS — Live 4-Scene SNES SuperFX 3DGS Showcase" width="512" />
  <br />
  <em>Real-time <code>bsnes</code> capture of <code>snes_3dgs.sfc</code>: <code>01: VISION PRO</code> (with live <code>X</code> 15 FPS Point-Cloud toggle) → <code>SELECT</code> → <code>02: ICED BOBA</code> → <code>03: MARIO</code> → <code>04: LINK</code>.</em>
</p>

### 360° Real-Time Turntable Spins (All 4 Specimens on SuperFX Mode 3)

| `01: VISION PRO` (1,016 splats · 6.0 FPS GAUS / 15 FPS `X` PTS) | `02: ICED BOBA` (764 splats · 6.5 FPS) |
| :---: | :---: |
| ![Vision Pro 360° real-time SuperFX spin + live X point cloud](rom/out/gifs/vision_pro.gif) | ![Iced Boba 360° real-time SuperFX spin](rom/out/gifs/iced_boba.gif) |

| `03: MARIO` (1,532 splats · 6.0 FPS) | `04: LINK` (1,496 splats · 7.1 FPS) |
| :---: | :---: |
| ![Mario 360° real-time SuperFX spin](rom/out/gifs/mario.gif) | ![Link 360° real-time SuperFX spin](rom/out/gifs/link.gif) |

---

## Static `bsnes` SuperFX Emulator Screenshots (256×224)

Booting [`rom/out/snes_3dgs.sfc`](rom/out/snes_3dgs.sfc) in cycle-accurate **`bsnes`** (`SELECT` cycles through all 4 specimens; `X` toggles live Splat-Center Point Cloud mode; D-pad orbits; `L/R` zooms):

| `01: VISION PRO` (1,016 splats · 6.79 FPS) | `01: VISION PRO` (3/4 Orbit) | `01: VISION PRO` (`X` Point Cloud · 13.0 FPS) |
| :---: | :---: | :---: |
| ![Vision Pro on SNES SuperFX](rom/out/screenshots/vision_pro_bsnes.png) | ![Vision Pro 3/4 orbit on SNES SuperFX](rom/out/screenshots/vision_pro_orbit_bsnes.png) | ![Vision Pro live point cloud on SNES SuperFX](rom/out/screenshots/vision_pro_pts_bsnes.png) |

| `02: ICED BOBA` (764 splats · 7.29 FPS) | `03: MARIO` (1,532 splats · 6.79 FPS) | `04: LINK` (1,496 splats · 7.95 FPS) |
| :---: | :---: | :---: |
| ![Iced Boba on SNES SuperFX](rom/out/screenshots/iced_boba_bsnes.png) | ![Mario on SNES SuperFX](rom/out/screenshots/mario_bsnes.png) | ![Link on SNES SuperFX](rom/out/screenshots/link_bsnes.png) |

| `02: ICED BOBA` (3/4 Orbit) | `03: MARIO` (3/4 Orbit) | `04: LINK` (3/4 Orbit) |
| :---: | :---: | :---: |
| ![Iced Boba 3/4 orbit](rom/out/screenshots/iced_boba_orbit_bsnes.png) | ![Mario 3/4 orbit](rom/out/screenshots/mario_orbit_bsnes.png) | ![Link 3/4 orbit](rom/out/screenshots/link_orbit_bsnes.png) |

---

## Ground Truth vs. FP32 3DGS vs. Quantized SNES Mode 3

Trained end-to-end on 48 orbit views and evaluated on 16 held-out test views (`160×128`), with Smooth-STE Bayer-Dither-Aware Quantization-Aware Training (`ml/train_3dgs.py`) closing the 256-color / 4×4 Bayer dithering gap by **+0.75 to +1.10 dB PSNR**:

![Ground Truth vs FP32 3DGS vs SNES Mode 3 across all 4 specimens](ml/out/relics_comparison.png)

### End-to-End Quality & Real Hardware Performance

| Specimen | Splats | FP32 3DGS (PSNR / SSIM) | PTQ SNES (PSNR) | **QAT SNES Mode 3 (PSNR / SSIM)** | `bsnes` vs Python Ref MAE | Real SuperFX FPS (`snes9x`) |
| --- | ---: | :---: | :---: | :---: | :---: | :---: |
| **`01: VISION PRO`** | 1,016 | 26.78 dB / 0.9484 | 20.84 dB | **21.75 dB / 0.8466** | **`0.000000` (20,480/20,480)** | **6.79 FPS** (`12.97` PTS) |
| **`02: ICED BOBA`** | 764 | 26.51 dB / 0.9511 | 20.88 dB | **21.95 dB / 0.8552** | **`0.000000` (20,480/20,480)** | **7.29 FPS** |
| **`03: MARIO`** | 1,532 | 31.37 dB / 0.9726 | 22.21 dB | **22.96 dB / 0.8564** | **`0.000000` (20,480/20,480)** | **6.79 FPS** (`10.33` PTS) |
| **`04: LINK`** | 1,496 | 33.48 dB / 0.9717 | 25.79 dB | **26.89 dB / 0.8909** | **`0.000000` (20,480/20,480)** | **7.95 FPS** (`11.65` PTS) |

---

## Architecture & Directory Map

- **`ml/`** ([`ml/README.md`](ml/README.md), [`ml/SPEC.md`](ml/SPEC.md)):
  - Differentiable 3DGS + Smooth-STE Bayer-QAT training pipeline on Apple Silicon MPS (`train_3dgs.py`, `run_ablation.py`, `pack_scenes.py`), bit-exact fixed-point reference renderer (`ref_render.py`), textured Mario & Link 3D asset pipelines (`mario/`, `link/`, `assets_3d/`), unified 4-scene `out/splats.bin` (`59,888 B`), and 20 golden verification frames (`out/golden_manifest.json`).
- **`rom/`** ([`rom/README.md`](rom/README.md)):
  - Complete 65C816 Mode 3 double-buffered shell (`src/main.asm`) + real SuperFX GSU-2 3DGS engine (`src/gsu_3dgs.asm`, 3 I-cache blocks `207B / 328B / 454B <= 512B`), reproducible builder (`build.py`), headless `bsnes`+`snes9x` libretro runner (`tools/snes_runner.c`), automated bit-exact verifier (`verify_rom.py`), real-emulator GIF recorder (`make_gifs.py`), unified 4-scene cartridge (`out/snes_3dgs.sfc`), and 4 standalone single-specimen ROMs (`out/snes_{vision_pro,iced_boba,mario,link}.sfc`).

## Quick Start

```bash
# Build unified 4-scene SNES SuperFX ROM (256 KB, valid SuperFX LoROM checksum)
uv run snes-superfx-3dgs/rom/build.py

# Or build any single specimen as a standalone cartridge
uv run snes-superfx-3dgs/rom/build.py --scene link --out snes-superfx-3dgs/rom/out/snes_link.sfc

# Verify header, 512B I-cache, and 0.000000 MAE pixel-exactness across all 4 scenes in bsnes + snes9x
uv run --with pillow --with numpy snes-superfx-3dgs/rom/verify_rom.py

# Re-record all 5 real-time bsnes animated GIFs into snes-superfx-3dgs/rom/out/gifs/
uv run --with pillow --with numpy snes-superfx-3dgs/rom/make_gifs.py
```
