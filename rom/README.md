# SUPER FX² // 2026 RELICS — SNES SuperFX 3D Gaussian Splatting ROM

A genuine, bootable 1993 **Super Nintendo Entertainment System (SNES) + SuperFX (GSU-2)** `.sfc` cartridge ROM (`SUPERFX 2026 RELICS`) that renders trained 2020s 3D Gaussian Splats (`CYBERTRUCK` + `ICED BOBA`) in real time on the 21.47 MHz SuperFX RISC coprocessor into SNES **Mode 3 (256-color 8bpp)** graphics, framed in an authentic 1993 Argonaut/Nintendo CES tech-demo HUD.

## Hardware Authenticity (Zero Host-Side Cheats)

| Component | Spec | Implementation |
| --- | --- | --- |
| **Main CPU** | Ricoh 5A22 (65C816 @ 3.58 MHz) | `src/main.asm`: Mode 3 PPU setup, double-buffered VRAM (`$0000` / `$3000`), 256-color CGRAM upload, BG2 4bpp 1993 CES HUD, auto-joypad controls, V-IRQ 2-chunk tear-free DMA, WRAM `$7E:0108`/`$7E:0200` GSU trampoline while `RON=1`. |
| **Coprocessor** | SuperFX GSU-2 @ 21.47 MHz (`CLSR=$01`, `CFGR=$A0`) | `src/gsu_3dgs.asm`: Pure GSU-2 machine code (`FMULT`, `ROL`, `MULT`, `HIB`, `COLOR`, `PLOT`, `RPIX`, `CACHE`, `STOP`), including live on-chip Point Cloud (`PTS`) vs Full Gaussian Blend (`GAUS`) toggle. |
| **512B I-Cache** | 512 bytes (`CACHE`) | Strictly partitioned into 3 `<= 512B` cache-aligned blocks: Block 0 (`207B`, Init/Clear/CamR), Block 1 (`328B`, Transform/Project/Sort), Block 2 (`454B`, Back-to-Front Rasterizer + 4-px unrolled `PLOT` loop + Point Cloud mode). |
| **ROM Size** | `<= 2 MB` LoROM | `256 KB` (`$00..$07`), valid SuperFX LoROM header (`"SUPERFX 2026 RELICS  "`, `type=$15`, `map=$20`, `dev=$33`, valid checksum & complement). |
| **Cart SRAM** | `<= 128 KB` (`$7FBD`) | `64 KB` (`$7FBD=$06`, Bank `$70:0000..$70:FFFF`): fast `LMS/SMS` vars (`$0000`), 256 depth sort buckets (`$0200`), 20 KB Mode 3 framebuffer (`SCBR=$01`, `$0400..$53FF`), projected splat arena (`$5400..$93FF`). |
| **Graphics** | Mode 3 (`160×128` 8bpp + 4bpp HUD) | Hardware `PLOT` (`SCMR=$1B`, `HT=00`, `MD=11`) directly writes 8bpp planar bitplanes in column-major tile order, with `RPIX` cache flush before `STOP`. |

## Controls

- **Auto-Turntable Spin**: Active on boot (smooth 360° turntable); touching D-pad takes over smoothly
- **D-Pad**: Orbit camera yaw (`0..255`) & pitch (`-48..+48`)
- **L / R**: Zoom camera in / out
- **X**: Toggle live **Splat-Center Point Cloud (`PTS`, ~16–20 FPS)** vs **Full Gaussian Blend (`GAUS`)** right on the SuperFX
- **Select**: Switch specimen (`01` <-> `02`, updating BG1 256-color palette & BG2 specimen label)
- **Start**: Toggle auto-turntable spin
- **B**: Reset camera to front `(yaw=0, pitch=0)`

## Build & Verify (100% Reproducible)

Prerequisites: `asar` (`brew install asar`), `clang`, `uv`, and libretro SNES cores (`./tools/fetch_cores.sh`).

```bash
# 1. Fetch cycle-accurate bsnes & snes9x libretro cores (once)
./snes-superfx-3dgs/rom/tools/fetch_cores.sh

# 2. Compile headless libretro runner (once)
clang -O2 -Wall -Wextra snes-superfx-3dgs/rom/tools/snes_runner.c -o snes-superfx-3dgs/rom/tools/snes_runner

# 3. Build .sfc ROM (with trained ML splats or default synthetic test splats)
uv run snes-superfx-3dgs/rom/build.py --splats snes-superfx-3dgs/ml/out/splats.bin

# 4. Run full header/opcode/I-cache audit + dual-emulator (bsnes + snes9x) bit-exact check
uv run --with pillow --with numpy snes-superfx-3dgs/rom/verify_rom.py --splats snes-superfx-3dgs/ml/out/splats.bin
```
