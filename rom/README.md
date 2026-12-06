# SUPER FX² // 2026 RELICS — SNES SuperFX 3D Gaussian Splatting ROM

A genuine, bootable 1993 **Super Nintendo Entertainment System (SNES) + SuperFX (GSU-2)** `.sfc` cartridge ROM (`SUPERFX 2026 RELICS`) that renders **4 switchable trained 3D Gaussian Splatting scenes** (**Vision Pro**, **Iced Boba**, **Mario**, and **Link**) in real time on the **21.47 MHz SuperFX RISC coprocessor** into SNES **Mode 3 (256-color 8bpp)** graphics, framed inside an authentic 1993 Argonaut/Nintendo CES tech-demo HUD.

## Real-Time Animated `bsnes` Captures (512×448 Lossless 2× Pixel Art)

Captured directly from cycle-accurate **`bsnes_libretro`** booting `out/snes_3dgs.sfc` at authentic 1× NTSC SuperFX GSU-2 frame rates (~6.0–7.5 FPS in `GAUS` mode, jumping to **15 FPS** on live `X` Point Cloud `PTS` toggle — `0` RGB round-trip loss):

<p align="center">
  <img src="out/gifs/snes_3dgs_showcase.gif" alt="SUPER FX2 2026 RELICS — Real-Time 4-Scene SNES SuperFX Showcase" width="512" />
  <br />
  <em>Live <code>bsnes</code> showcase of <code>out/snes_3dgs.sfc</code> cycling through all 4 specimens (<code>SELECT</code>) with live <code>X</code> Point-Cloud toggle.</em>
</p>

| `01: VISION PRO` (360° Spin + Live `X` 15 FPS PTS) | `02: ICED BOBA` (360° Spin · 6.5 FPS) |
| :---: | :---: |
| ![Vision Pro 360° real-time SuperFX spin](out/gifs/vision_pro.gif) | ![Iced Boba 360° real-time SuperFX spin](out/gifs/iced_boba.gif) |

| `03: MARIO` (360° Spin · 6.0 FPS · 1,532 splats) | `04: LINK` (360° Spin · 7.1 FPS · 1,496 splats) |
| :---: | :---: |
| ![Mario 360° real-time SuperFX spin](out/gifs/mario.gif) | ![Link 360° real-time SuperFX spin](out/gifs/link.gif) |

## Real `bsnes` SuperFX Emulator Screenshots (256×224 Mode 3)

Every image below was captured directly from cycle-accurate **`bsnes_libretro`** booting `out/snes_3dgs.sfc` — verified **`0.000000` MAE (20,480 / 20,480 exact RGB888 pixels)** against the fixed-point Python reference renderer (`../ml/ref_render.py`).

| `01: VISION PRO` (1,016 splats · 6.79 FPS) | `01: VISION PRO` (3/4 Orbit) | `01: VISION PRO` (`X` Point Cloud · 13.0 FPS) |
| :---: | :---: | :---: |
| ![Vision Pro front in bsnes](out/screenshots/vision_pro_bsnes.png) | ![Vision Pro orbit in bsnes](out/screenshots/vision_pro_orbit_bsnes.png) | ![Vision Pro point cloud in bsnes](out/screenshots/vision_pro_pts_bsnes.png) |

| `02: ICED BOBA` (764 splats · 7.29 FPS) | `02: ICED BOBA` (3/4 Orbit) |
| :---: | :---: |
| ![Iced Boba front in bsnes](out/screenshots/iced_boba_bsnes.png) | ![Iced Boba orbit in bsnes](out/screenshots/iced_boba_orbit_bsnes.png) |

| `03: MARIO` (1,532 splats · 6.79 FPS) | `03: MARIO` (3/4 Orbit) |
| :---: | :---: |
| ![Mario front in bsnes](out/screenshots/mario_bsnes.png) | ![Mario orbit in bsnes](out/screenshots/mario_orbit_bsnes.png) |

| `04: LINK` (1,496 splats · 7.95 FPS) | `04: LINK` (3/4 Orbit) |
| :---: | :---: |
| ![Link front in bsnes](out/screenshots/link_bsnes.png) | ![Link orbit in bsnes](out/screenshots/link_orbit_bsnes.png) |

## Hardware Authenticity (Zero Host-Side Cheats)

| Component | Hardware Limit | Implementation |
| --- | --- | --- |
| **Main CPU** | Ricoh 5A22 (65C816 @ 3.58 MHz) | `src/main.asm`: Mode 3 PPU setup, double-buffered VRAM (`$0000` / `$3000`), 256-color BGR555 CGRAM DMA, BG2 4bpp 1993 CES HUD, auto-joypad controls, V-IRQ 2-chunk tear-free DMA, WRAM `$7E:0108`/`$7E:0200` GSU trampoline while `RON=1`. |
| **Coprocessor** | SuperFX GSU-2 @ 21.47 MHz (`CLSR=$01`, `CFGR=$A0`) | `src/gsu_3dgs.asm`: Pure GSU-2 machine code (`FMULT`, `ROL`, `MULT`, `HIB`, `COLOR`, `PLOT`, `RPIX`, `CACHE`, `STOP`), including live on-chip `X` Splat-Center Point Cloud (`PTS`) vs Full Gaussian Blend (`GAUS`) toggle. |
| **512B I-Cache** | Strictly `<= 512 B` per hot loop | Partitioned into 3 cache-aligned blocks: **Block 0** (`207 / 512 B`, Init/Clear/CamR), **Block 1** (`328 / 512 B`, Transform/Project/O(N) Radix Sort), **Block 2** (`454 / 512 B`, Back-to-Front Rasterizer + 4-px unrolled `PLOT` + Point Cloud mode). |
| **ROM Size** | `<= 2 MB` LoROM | **`256 KB`** (`$00..$07`), valid SuperFX LoROM header (`"SUPERFX 2026 RELICS  "`, `map=0x20`, `type=0x15`, `dev=0x33`, valid checksum & complement), supporting up to `128 KB` multi-bank linear `SPLATS.BIN` (`$42..$43`). |
| **Cart SRAM** | `<= 128 KB` (`$7FBD`) | **`64 KB`** (`$7FBD=0x06`, Bank `$70:0000..$70:FFFF`): fast `LMS/SMS` vars (`$0000`), 256 depth sort buckets (`$0200`), 20 KB Mode 3 framebuffer (`SCBR=$01`, `$0400..$53FF`), projected splat arena (`$5400..$FFFF`, fits up to **5,504** visible splats). |
| **Graphics** | Mode 3 (`160×128` 8bpp + 4bpp HUD) | Hardware `PLOT` (`SCMR=$1B`, `HT=00`, `MD=11`) directly writes 8bpp planar bitplanes in column-major tile order, flushed via `RPIX` before `STOP`. |

## Shipped `.sfc` Cartridges (`out/`)

| Cartridge File | Contents | Splats | Checksum / Complement |
| --- | --- | ---: | --- |
| `out/snes_3dgs.sfc` | **Unified 4-Scene Showcase** (`SELECT` cycles `01..04`) | 4,808 total | `0xDE49` / `0x21B6` |
| `out/snes_vision_pro.sfc` | Standalone `01: VISION PRO` | 1,016 | `0x08DA` / `0xF725` |
| `out/snes_iced_boba.sfc` | Standalone `02: ICED BOBA` | 764 | `0x0587` / `0xFA78` |
| `out/snes_mario.sfc` | Standalone `03: MARIO` | 1,532 | `0x07B2` / `0xF84D` |
| `out/snes_link.sfc` | Standalone `04: LINK` | 1,496 | `0x60B1` / `0x9F4E` |

## Controls

- **Auto-Turntable Spin**: Active on boot (smooth 360° turntable); touching D-pad takes over smoothly
- **D-Pad**: Orbit camera yaw (`0..255`) & pitch (`-48..+48`)
- **L / R**: Zoom camera in / out
- **X**: Toggle live **Splat-Center Point Cloud (`PTS`, ~10–15 FPS)** vs **Full Gaussian Blend (`GAUS`, ~6.8–8.0 FPS)** right on the SuperFX
- **Select**: Cycle specimen (`01: VISION PRO` → `02: ICED BOBA` → `03: MARIO` → `04: LINK`)
- **Start**: Toggle auto-turntable spin
- **B**: Reset camera to front `(yaw=0, pitch=0)`

## Build & Verify (100% Reproducible)

Prerequisites: `asar` (`brew install asar`), `clang`, `uv`, and libretro SNES cores (`./tools/fetch_cores.sh`).

```bash
# 1. Fetch cycle-accurate bsnes & snes9x libretro cores (once)
./snes-superfx-3dgs/rom/tools/fetch_cores.sh

# 2. Compile headless libretro runner (once)
clang -O2 -Wall -Wextra snes-superfx-3dgs/rom/tools/snes_runner.c -o snes-superfx-3dgs/rom/tools/snes_runner

# 3. Build unified 4-scene .sfc ROM (or pass --scene vision_pro|iced_boba|mario|link for standalone builds)
uv run snes-superfx-3dgs/rom/build.py --splats snes-superfx-3dgs/ml/out/splats.bin

# 4. Run full header/opcode/I-cache audit + dual-emulator (bsnes + snes9x) bit-exact verification across all 4 scenes
uv run --with pillow --with numpy snes-superfx-3dgs/rom/verify_rom.py --splats snes-superfx-3dgs/ml/out/splats.bin

# 5. Re-capture all 5 lossless real-time bsnes animated GIFs into out/gifs/
uv run --with pillow --with numpy snes-superfx-3dgs/rom/make_gifs.py
```
