# SUPER FX² // 2026 RELICS — 3D Gaussian Splatting on a 1993 SNES

**[Try the interactive SuperFX demo in your browser →](https://dcower.github.io/snes-gaussian-splatting/)**

Real-time 3D Gaussian Splatting trained in PyTorch, quantized with Bayer-dither-aware QAT, and running natively on a 1993 21.47 MHz Nintendo SuperFX (GSU-2) cartridge.

Every frame runs in 16-bit fixed point inside the GSU-2's 512-byte instruction cache: `FMULT` camera transform, O(N) 256-bucket radix sort in 64 KB cartridge SRAM, and 256-color SNES Mode 3 rasterization via hardware `PLOT` with 4×4 Bayer dithering.

## Running in `bsnes`

Recorded directly from `bsnes` booting [`rom/out/snes_3dgs.sfc`](rom/out/snes_3dgs.sfc) at 1× NTSC SuperFX speed (~6.8–8.0 FPS in Gaussian mode, ~10–15 FPS when `X` toggles point-cloud mode):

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

| Scene | Splats | FP32 3DGS (PSNR / SSIM) | PTQ SNES | QAT SNES (PSNR / SSIM) | `bsnes` vs ref MAE | Hardware FPS (`snes9x`) |
| --- | ---: | :---: | :---: | :---: | :---: | :---: |
| Vision Pro | 1,016 | 26.78 dB / 0.9484 | 20.84 dB | **21.75 dB / 0.8466** | 0.000000 | 6.79 FPS (`12.97` pts) |
| Iced Boba | 764 | 26.51 dB / 0.9511 | 20.88 dB | **21.95 dB / 0.8552** | 0.000000 | 7.29 FPS |
| Mario | 1,532 | 31.37 dB / 0.9726 | 22.21 dB | **22.96 dB / 0.8564** | 0.000000 | 6.79 FPS (`10.33` pts) |
| Link | 1,496 | 33.48 dB / 0.9717 | 25.79 dB | **26.89 dB / 0.8909** | 0.000000 | 7.95 FPS (`11.65` pts) |

## Repository layout

- [`index.html`](index.html) + [`web/`](web/) — Interactive GitHub Pages demo running the exact fixed-point GSU-2 pipeline in the browser.
- [`ml/`](ml/) ([`ml/README.md`](ml/README.md), [`ml/SPEC.md`](ml/SPEC.md)) — PyTorch 3DGS trainer, Smooth-STE Bayer-QAT, bit-exact reference renderer (`ref_render.py`), asset setup notes ([`ml/assets_3d/README.md`](ml/assets_3d/README.md)), and `out/splats.bin`.
- [`rom/`](rom/) ([`rom/README.md`](rom/README.md)) — 65C816 Mode 3 shell (`src/main.asm`), SuperFX GSU-2 engine (`src/gsu_3dgs.asm`, 3 I-cache blocks `207 B / 328 B / 454 B`), ROM builder, headless `bsnes`/`snes9x` verifier, and bootable `.sfc` cartridges in `rom/out/`.

## Quick start

```bash
# Build unified 4-scene SNES SuperFX ROM (256 KB)
uv run snes-superfx-3dgs/rom/build.py

# Or build a single scene as a standalone cartridge
uv run snes-superfx-3dgs/rom/build.py --scene link --out snes-superfx-3dgs/rom/out/snes_link.sfc

# Verify header, 512 B I-cache bounds, and pixel-exactness in bsnes + snes9x
uv run --with pillow --with numpy snes-superfx-3dgs/rom/verify_rom.py

# Re-record bsnes GIFs into snes-superfx-3dgs/rom/out/gifs/
uv run --with pillow --with numpy snes-superfx-3dgs/rom/make_gifs.py
```


## Disclaimer

Independent research and hobby project. Not affiliated with or endorsed by Nintendo or Apple. SNES, Super FX, Mario, and Link are trademarks of Nintendo; Apple Vision Pro is a trademark of Apple Inc.
