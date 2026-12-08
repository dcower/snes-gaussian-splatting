> [!IMPORTANT]
> **This repository has moved to [`dcower/anachronisms`](https://github.com/dcower/anachronisms)!**
>
> - **Live Interactive Demo:** [https://dcower.com/anachronisms/snes/gaussian-splats/](https://dcower.com/anachronisms/snes/gaussian-splats/)
> - **Updated Source & ROMs:** [https://github.com/dcower/anachronisms/tree/main/snes/gaussian-splats](https://github.com/dcower/anachronisms/tree/main/snes/gaussian-splats)
> - **All 17 Retro-ML Exhibits:** [https://dcower.com/anachronisms/](https://dcower.com/anachronisms/)
>
> This standalone repo is kept only as a redirect for older links.

# SUPER FX² // 2026 RELICS — 3D Gaussian Splatting on a 1993 SNES

**[Try the interactive SuperFX demo in your browser →](https://dcower.github.io/snes-gaussian-splatting/)**

Real-time 3D Gaussian Splatting trained in PyTorch, quantized with Bayer-dither-aware QAT, and running natively on a 1993 21.47 MHz Nintendo SuperFX (GSU-2) cartridge.

Every frame runs in 16-bit fixed point inside the GSU-2's 512-byte instruction cache: `FMULT` camera transform, O(N) 256-bucket radix sort in 64 KB cartridge SRAM, and 256-color SNES Mode 3 rasterization via hardware `PLOT` with 4×4 Bayer dithering.

## Real-time SuperFX VFX (`Y` button)

Every 12-byte splat in `ml/out/splats.bin` originally ended with **2 unused alignment bytes (`10..11`)**. Packing a quantized `5-5-5` outward 3D surface normal into those two free bytes adds **0 extra bytes to `splats.bin`** while unlocking 6 real-time SuperFX VFX modes (full integer spec in [`rom/VFX_SPEC.md`](rom/VFX_SPEC.md)):

| Mode | SNES HUD | Effect |
| --- | --- | --- |
| **Clean** *(default)* | `FX:OFF` | Untouched original 3DGS render |
| **Relight** | `FX:LIGHT` | Orbiting 3D directional light (`dot(normal, L)`) remapping each splat through a deterministic `3×256` shadow/highlight table of the scene's existing palette |
| **Twist** | `FX:TWIST` | 3D tornado helix rotation around Y using `SIN_LUT` + `FMULT; ROL` |
| **Wobble** | `FX:WOBBL` | Dual-axis `SIN_LUT` jelly wave displacement + breathing splat radius |
| **Shatter** | `FX:SHATR` | Radial explosion, vortex swirl, shard shrink, and magnetic reassembly |
| **Slice** | `FX:SLICE` | Animated MRI Y-clipping plane with glowing white/gold cut edges |
| **Morph** | `FX:MORPH` | 3D particle morph between consecutive scenes using a shared dual-palette (126 Scene-A + 126 Scene-B colors on one Mode 3 frame) with staggered per-splat color handoff and zero mid-morph palette pop |

Press **`Y`** on the SNES joypad (or click any pill in the browser `FX` bar) to cycle modes. In the browser demo, `Relight` and `Slice` also expose interactive light-angle and slice-height sliders alongside optional 60 FPS VBlank BGR555 palette tints (`Hologram` and `Thermal`).

<p align="center">
  <img src="rom/out/vfx_showcase_bsnes.gif" alt="Real-time SuperFX 3DGS VFX showcase running in bsnes" width="512" />
</p>

![All 6 SuperFX VFX modes captured in bsnes](rom/out/vfx_grid_bsnes.png)

## Running in `bsnes`

Recorded directly from `bsnes` booting [`rom/out/snes_3dgs.sfc`](rom/out/snes_3dgs.sfc) at 1× NTSC SuperFX speed (`6.3–8.6 FPS` in Gaussian mode, `15–30 FPS` when `X` toggles point-cloud mode):

<p align="center">
  <img src="rom/out/gifs/snes_3dgs_showcase.gif" alt="All four scenes running in bsnes" width="512" />
</p>

| Vision Pro | Iced Boba |
| :---: | :---: |
| ![Vision Pro](rom/out/gifs/vision_pro.gif) | ![Iced Boba](rom/out/gifs/iced_boba.gif) |

| Mario | Link |
| :---: | :---: |
| ![Mario](rom/out/gifs/mario.gif) | ![Link](rom/out/gifs/link.gif) |

### Static screenshots

| Vision Pro | Vision Pro (orbit) | Vision Pro (`X` point cloud) |
| :---: | :---: | :---: |
| ![Vision Pro](rom/out/screenshots/vision_pro_bsnes.png) | ![Vision Pro orbit](rom/out/screenshots/vision_pro_orbit_bsnes.png) | ![Vision Pro point cloud](rom/out/screenshots/vision_pro_pts_bsnes.png) |

| Iced Boba | Mario | Link |
| :---: | :---: | :---: |
| ![Iced Boba](rom/out/screenshots/iced_boba_bsnes.png) | ![Mario](rom/out/screenshots/mario_bsnes.png) | ![Link](rom/out/screenshots/link_bsnes.png) |

| Iced Boba (orbit) | Mario (orbit) | Link (orbit) |
| :---: | :---: | :---: |
| ![Iced Boba orbit](rom/out/screenshots/iced_boba_orbit_bsnes.png) | ![Mario orbit](rom/out/screenshots/mario_orbit_bsnes.png) | ![Link orbit](rom/out/screenshots/link_orbit_bsnes.png) |

## Quality & performance

Trained on 48 orbit views and evaluated on 16 held-out views (`160×128`). Smooth-STE Bayer-dither QAT recovers +0.75 to +1.10 dB over naive quantization:

![Ground truth vs FP32 3DGS vs SNES Mode 3](ml/out/relics_comparison.png)

| Scene | Splats | FP32 3DGS (PSNR / SSIM) | PTQ SNES | QAT SNES (PSNR / SSIM) | `bsnes` FPS (GAUS / PTS) |
| --- | ---: | :---: | :---: | :---: | :---: |
| Vision Pro | 1,016 | 26.78 dB / 0.9484 | 20.84 dB | **21.75 dB / 0.8466** | 6.7 FPS / 18.4 FPS |
| Iced Boba | 764 | 26.51 dB / 0.9511 | 20.88 dB | **21.95 dB / 0.8552** | 7.5 FPS / 30.0 FPS |
| Mario | 1,532 | 31.37 dB / 0.9726 | 22.21 dB | **22.96 dB / 0.8564** | 6.3 FPS / 15.0 FPS |
| Link | 1,496 | 33.48 dB / 0.9717 | 25.79 dB | **26.89 dB / 0.8909** | 8.6 FPS / 15.0 FPS |

## Repository layout

- [`index.html`](index.html) + [`web/`](web/) — Interactive GitHub Pages demo running the fixed-point GSU-2 pipeline and all 6 real-time VFX modes in the browser.
- [`ml/`](ml/) ([`ml/README.md`](ml/README.md), [`ml/SPEC.md`](ml/SPEC.md)) — PyTorch 3DGS trainer, Smooth-STE Bayer-QAT, normal packer (`pack_splats.py`), integer reference renderer (`ref_render.py`), asset setup notes ([`ml/assets_3d/README.md`](ml/assets_3d/README.md)), and `out/splats.bin`.
- [`rom/`](rom/) ([`rom/README.md`](rom/README.md), [`rom/VFX_SPEC.md`](rom/VFX_SPEC.md)) — 65C816 Mode 3 shell (`src/main.asm`), SuperFX GSU-2 engine (`src/gsu_3dgs.asm`), ROM builder, headless `bsnes`/`snes9x` verifier, and bootable `.sfc` cartridges in `rom/out/`.

## Quick start

```bash
# Build unified 4-scene SNES SuperFX ROM (256 KB)
uv run snes-superfx-3dgs/rom/build.py

# Or build a single scene as a standalone cartridge
uv run snes-superfx-3dgs/rom/build.py --scene link --out snes-superfx-3dgs/rom/out/snes_link.sfc

# Verify header, 512 B I-cache bounds, and emulator output in bsnes + snes9x
uv run --with pillow --with numpy snes-superfx-3dgs/rom/verify_rom.py

# Re-record bsnes GIFs into snes-superfx-3dgs/rom/out/gifs/
uv run --with pillow --with numpy snes-superfx-3dgs/rom/make_gifs.py
```


## Disclaimer

Independent research and hobby project. Not affiliated with or endorsed by Nintendo or Apple. SNES, Super FX, Mario, and Link are trademarks of Nintendo; Apple Vision Pro is a trademark of Apple Inc.
