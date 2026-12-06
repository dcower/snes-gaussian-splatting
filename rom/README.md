# SNES SuperFX 3DGS ROM

Bootable 256 KB Super Nintendo + SuperFX (GSU-2) `.sfc` cartridge (`SUPERFX 2026 RELICS`) rendering four trained 3D Gaussian Splatting scenes (**Vision Pro**, **Iced Boba**, **Mario**, and **Link**) on the 21.47 MHz GSU-2 into 256-color Mode 3.

## `bsnes` captures

Recorded from `bsnes` booting `out/snes_3dgs.sfc` at 1× NTSC SuperFX timing (`FX:OFF` default on boot, plus real-time `Y` VFX modes):

<p align="center">
  <img src="out/gifs/snes_3dgs_showcase.gif" alt="Four scenes running in bsnes" width="512" />
</p>

### Real-Time SuperFX VFX (`Y` button: `OFF` → `LIGHT` → `TWIST` → `WOBBL` → `SHATR` → `SLICE` → `MORPH`)

<p align="center">
  <img src="out/vfx_showcase_bsnes.gif" alt="Six real-time SuperFX VFX modes running in bsnes" width="512" />
</p>

<p align="center">
  <img src="out/vfx_grid_bsnes.png" alt="Six real-time SuperFX VFX modes contact sheet from bsnes" width="768" />
</p>

| Vision Pro | Iced Boba |
| :---: | :---: |
| ![Vision Pro](out/gifs/vision_pro.gif) | ![Iced Boba](out/gifs/iced_boba.gif) |

| Mario | Link |
| :---: | :---: |
| ![Mario](out/gifs/mario.gif) | ![Link](out/gifs/link.gif) |

### Screenshots

Every frame below matches `../ml/ref_render.py` with `0.000000` MAE (20,480 / 20,480 pixels):

| Vision Pro | Vision Pro (orbit) | Vision Pro (`X` points) |
| :---: | :---: | :---: |
| ![Vision Pro](out/screenshots/vision_pro_bsnes.png) | ![Vision Pro orbit](out/screenshots/vision_pro_orbit_bsnes.png) | ![Vision Pro points](out/screenshots/vision_pro_pts_bsnes.png) |

| Iced Boba | Iced Boba (orbit) |
| :---: | :---: |
| ![Iced Boba](out/screenshots/iced_boba_bsnes.png) | ![Iced Boba orbit](out/screenshots/iced_boba_orbit_bsnes.png) |

| Mario | Mario (orbit) |
| :---: | :---: |
| ![Mario](out/screenshots/mario_bsnes.png) | ![Mario orbit](out/screenshots/mario_orbit_bsnes.png) |

| Link | Link (orbit) |
| :---: | :---: |
| ![Link](out/screenshots/link_bsnes.png) | ![Link orbit](out/screenshots/link_orbit_bsnes.png) |

## Hardware layout

| Component | Limit | Implementation |
| --- | --- | --- |
| Main CPU | 65C816 @ 3.58 MHz | `src/main.asm`: Mode 3 double-buffered VRAM (`$0000`/`$3000`), CGRAM palette DMA, 4bpp BG2 HUD, joypad orbit controls, V-IRQ line-208 adaptive 1-VBlank (`<= 10` dirty cols) / 2-VBlank dirty-column VRAM DMA, WRAM `$7E:0200` GSU runner while `RON=1`. |
| Coprocessor | SuperFX GSU-2 @ 21.47 MHz | `src/gsu_3dgs.asm`: `FMULT`, `ROL`, `MULT`, `UMULT`, `HIB`, `COLOR`, `PLOT`, `RPIX`, `CACHE`, `STOP`, pre-divided `THRESH_BAYER_DUP`, 3-zone row-span solid-core `PLOT`, SRAM `INV_Z_LUT`, plus dedicated `X` point-cloud block. |
| I-Cache | `<= 512 B` per block | 11 blocks (`174..510 / 512 B`): Block 0 (`372 B`, init/INV_Z copy/dirty clear/camera), Block 1 (`444 B`, zero-ROMBR `FX:OFF` transform), Block 2 (`510 B`, `THRESH_LUT` + 3-zone solid-core Bayer rasterizer), Blocks 3–8 (`174..345 B`, 6 VFX geometry shaders), Block 9 (`431 B`, SRAM transform/sort), Block 10 (`283 B`, dirty-tile finalizer + `X` point-cloud rasterizer). |
| ROM | `<= 2 MB` LoROM | `256 KB` (`$00..$07`), SuperFX LoROM header (`map=0x20`, `type=0x15`, `dev=0x33`), LUTs + `LIGHT_REMAP` + `THRESH_BAYER_DUP`/`SPAN_PACKED` (`$41`), linear `SPLATS.BIN` (`$42..$43`). |
| Cart SRAM | `<= 128 KB` | `64 KB` (`$70:0000..$70:FFFF`): fast vars (`$0000`), 256 sort heads (`$0200`), 20 KB 8bpp framebuffer (`$0400..$53FF`), projected splat arena (`$5400..$93FF`), VFX geometry buffer (`$9400..$F3FF`), SRAM `INV_Z_LUT` copy (`$F400..$F5FF`). |
| Graphics | Mode 3 (`160×128` 8bpp) | Hardware `PLOT` (`SCMR=$1B`) writes column-major 8bpp bitplanes, flushed via `RPIX` before `STOP`. |

## Cartridges (`out/`)

| File | Contents | Splats | `bsnes` GAUS / PTS | Checksum / Complement |
| --- | --- | ---: | ---: | --- |
| `out/snes_3dgs.sfc` | All 4 scenes (`SELECT` switches, `Y` VFX) | 4,808 | `6.3–8.6` / `12.2–30.1 FPS` | `0x2BF9` / `0xD406` |
| `out/snes_vision_pro.sfc` | Vision Pro | 1,016 | `6.68` / `18.44 FPS` | `0xBB12` / `0x44ED` |
| `out/snes_iced_boba.sfc` | Iced Boba | 764 | `7.51` / `30.05 FPS` | `0xAAED` / `0x5512` |
| `out/snes_mario.sfc` | Mario | 1,532 | `6.27` / `12.23 FPS` | `0x9BFB` / `0x6404` |
| `out/snes_link.sfc` | Link | 1,496 | `8.59` / `15.02 FPS` | `0xD69D` / `0x2962` |

## Controls

- **D-Pad**: Orbit yaw (`0..255`) and pitch (`-48..+48`); overrides auto-spin
- **L / R**: Zoom in / out
- **Y**: Cycle real-time SuperFX VFX (`OFF` default → `LIGHT` → `TWIST` → `WOBBL` → `SHATR` → `SLICE` → `MORPH`; see `VFX_SPEC.md`)
- **X**: Toggle point-cloud (`PTS`, 12.2–30.1 FPS on `bsnes`) vs Gaussian blend (`GAUS`, 6.3–8.6 FPS on `bsnes`)
- **Select**: Next scene
- **Start**: Toggle auto-spin (on at boot)
- **B**: Reset camera to front

## Build & verify

Requires `asar` (`brew install asar`), `clang`, `uv`, and libretro cores (`./tools/fetch_cores.sh`).

```bash
# Fetch bsnes & snes9x libretro cores (once)
./snes-superfx-3dgs/rom/tools/fetch_cores.sh

# Build headless libretro runner (once)
clang -O2 -Wall -Wextra snes-superfx-3dgs/rom/tools/snes_runner.c -o snes-superfx-3dgs/rom/tools/snes_runner

# Build unified 4-scene ROM (pass --scene vision_pro|iced_boba|mario|link for standalone)
uv run snes-superfx-3dgs/rom/build.py --splats snes-superfx-3dgs/ml/out/splats.bin

# Run header/I-cache audit and bsnes + snes9x verification across all 4 scenes
uv run --with pillow --with numpy snes-superfx-3dgs/rom/verify_rom.py --splats snes-superfx-3dgs/ml/out/splats.bin

# Re-record bsnes GIFs into out/gifs/
uv run --with pillow --with numpy snes-superfx-3dgs/rom/make_gifs.py
```
