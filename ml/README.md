# `SUPER FX²: 2026 RELICS` — Differentiable 3D Gaussian Splatting (ML Pipeline)

Real differentiable **3D Gaussian Splatting (3DGS)** trained in PyTorch on Apple Silicon MPS and quantized via Smooth STE Quantization-Aware Fine-Tuning (QAT) to run natively on a **1993 SNES + SuperFX (GSU-2)** cartridge (`160×128`, Mode 3 256-color palette, 16-bit fixed-point `FMULT` / `MULT` / `HIB` / `PLOT`).

## Visual Showcase (`GT` vs `FP32 3DGS` vs `1993 SNES Mode 3 QAT`)

![4-Scene 3DGS Comparison: Ground Truth vs FP32 3DGS vs SNES SuperFX Mode 3](out/relics_comparison.png)

### Bit-Exact SNES SuperFX Reference Renders (`160×128`, 252-Color BGR555 Mode 3)

| `01: VISION PRO` (1,016 splats) | `02: ICED BOBA` (764 splats) | `03: MARIO` (1,532 splats) | `04: LINK` (1,496 splats) |
| :---: | :---: | :---: | :---: |
| ![Vision Pro front](out/ref_frames/scene0_vision_pro_y000_p000.png) | ![Iced Boba front](out/ref_frames/scene1_iced_boba_y000_p000.png) | ![Mario front](out/ref_frames/scene2_mario_y000_p000.png) | ![Link front](out/ref_frames/scene3_link_y000_p000.png) |
| ![Vision Pro 3/4](out/ref_frames/scene0_vision_pro_y032_p012.png) | ![Iced Boba 3/4](out/ref_frames/scene1_iced_boba_y032_p012.png) | ![Mario 3/4](out/ref_frames/scene2_mario_y032_p012.png) | ![Link 3/4](out/ref_frames/scene3_link_y032_p012.png) |

---

## Unified 4-Scene Binary (`out/splats.bin` — 59,888 bytes, `sha256: 3c393782b396b87f`)

All four specimens conform bit-for-bit to [`SPEC.md`](SPEC.md) v1 (`160×128`, `focal_px=128`, `cam_dist=20480`, `bg_rgb555=0x1041`, palette `0=bg`, `1..3=HUD`, `4..255=252` scene-optimal BGR555 colors):

| Scene | Name | Source | Active Splats | FP32 PSNR / SSIM | QAT-Alpha PSNR | PTQ-SNES PSNR | **QAT-SNES PSNR / SSIM** |
| :---: | --- | --- | ---: | --- | ---: | ---: | --- |
| 0 | **`VISION PRO`** | SDF (`dataset.py`, holographic prism visor + ribbed coral Solo Knit Band) | **1,016** | 26.78 dB / 0.9484 | 26.70 dB | 20.84 dB | **21.75 dB / 0.8466** |
| 1 | **`ICED BOBA`** | SDF (`dataset.py`, layered matcha/milk/caramel + tapioca pearls + pink straw) | **764** | 26.51 dB / 0.9511 | 26.42 dB | 20.88 dB | **21.95 dB / 0.8552** |
| 2 | **`MARIO`** | Textured GLB (`assets_3d/mario/mario.glb`, 64 ModernGL views) | **1,532** | 31.37 dB / 0.9726 | 29.64 dB | 22.21 dB | **22.96 dB / 0.8564** |
| 3 | **`LINK`** | Posed Textured GLB (`assets_3d/link/link_sword_and_shield.glb`, 64 ModernGL views) | **1,496** | 33.48 dB / 0.9717 | 32.98 dB | 25.79 dB | **26.89 dB / 0.8909** |

---

## Splat-Count & Quantization Ablation (16 Held-Out Test Views, `160×128`)

### Specimen 0: `VISION PRO` (Holographic Iridescent Visor)
| Variant | Splats | ROM Bytes | FP32 PSNR / SSIM | QAT-Alpha PSNR | PTQ-SNES PSNR | **QAT-SNES PSNR / SSIM** |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| Anisotropic 3DGS (ref) | 1024 | — | 28.10 dB / 0.9603 | — | — | — |
| Isotropic 3DGS | 256 | 3,584 | 24.21 dB / 0.9079 | 24.43 dB | 19.89 dB | **20.45 dB / 0.8181** |
| Isotropic 3DGS | 512 | 6,656 | 25.57 dB / 0.9312 | 25.54 dB | 20.45 dB | **21.13 dB / 0.8356** |
| **Isotropic 3DGS (ROM)** | **1016** | **12,704** | **26.78 dB / 0.9484** | **26.70 dB** | **20.84 dB** | **21.75 dB / 0.8466** |
| Isotropic 3DGS | 2048 | 25,028 | 27.35 dB / 0.9545 | 27.11 dB | 21.27 dB | **22.47 dB / 0.8619** |

### Specimen 1: `ICED BOBA`
| Variant | Splats | ROM Bytes | FP32 PSNR / SSIM | QAT-Alpha PSNR | PTQ-SNES PSNR | **QAT-SNES PSNR / SSIM** |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| Anisotropic 3DGS (ref) | 1024 | — | 28.42 dB / 0.9666 | — | — | — |
| Isotropic 3DGS | 256 | 3,572 | 24.38 dB / 0.9192 | 24.65 dB | 19.79 dB | **20.76 dB / 0.8283** |
| Isotropic 3DGS | 512 | 6,656 | 25.78 dB / 0.9408 | 25.90 dB | 20.60 dB | **21.63 dB / 0.8491** |
| **Isotropic 3DGS (ROM)** | **764** | **9,680** | **26.51 dB / 0.9511** | **26.42 dB** | **20.88 dB** | **21.95 dB / 0.8552** |
| Isotropic 3DGS | 1024 | 12,776 | 26.71 dB / 0.9531 | 26.70 dB | 21.09 dB | **22.28 dB / 0.8621** |
| Isotropic 3DGS | 2048 | 25,004 | 27.53 dB / 0.9616 | 27.37 dB | 21.40 dB | **22.72 dB / 0.8715** |

*Key findings*:
- **Smooth STE QAT + train-only `fmult`-floor / Bayer-PLOT calibration** recovers **+0.75 to +1.20 dB** over naive PTQ across all 4 specimens while eliminating dark background speckles in Mode 3 Bayer-dithered `PLOT`.
- **Zero-error hardware parity**: `ref_render.py` matches the real 1993 SNES SuperFX GSU-2 `.sfc` ROM on cycle-accurate `bsnes` with **0.000000 MAE (`20,480 / 20,480` exact RGB888 pixels)** across all specimens.

---

## Files & Reproducibility (always via `uv run`)

- [`SPEC.md`](SPEC.md) — Locked `SPLATS.BIN` v1 binary contract & bit-exact GSU-2 fixed-point math spec.
- [`dataset.py`](dataset.py) — 64-view multi-view SDF raymarcher for `VISION PRO` and `ICED BOBA`.
- [`train_3dgs.py`](train_3dgs.py) — Differentiable PyTorch MPS 3DGS trainer (`0.8 L1 + 0.2 (1-SSIM)`), adaptive dead-splat cloning/splitting, weighted K-means++ 252-color BGR555 palette optimizer, Smooth STE QAT, and `SPLATS.BIN` exporter.
- [`train_scene.py`](train_scene.py) — Modular per-scene trainer & ablation runner.
- [`pack_scenes.py`](pack_scenes.py) — Unified multi-scene `SPLATS.BIN`, `golden_manifest.json`, `metrics.json`, and `relics_comparison.png` packer.
- [`ref_render.py`](ref_render.py) — Bit-exact Python fixed-point GSU-2 reference renderer & `SPLATS.BIN` codec.
- [`test_spec.py`](test_spec.py) — Unit tests for `FMULT`, Q1.15 rotation matrices, LUTs, LIFO tie-breaking, and binary round-trips.
- [`mario/`](mario/) & [`link/`](link/) — Dedicated textured GLB multi-view renderers & standalone 1,532-splat / 1,496-splat 3DGS pipelines.
- `out/splats.bin`, `out/metrics.json`, `out/golden_manifest.json`, `out/ref_frames/`, `out/relics_comparison.png`.

### Commands
```bash
# 1. Verify SPEC.md fixed-point & binary unit tests
uv run --with numpy --with pillow python snes-superfx-3dgs/ml/test_spec.py

# 2. Render any scene & orbit angle with the bit-exact fixed-point SNES reference renderer
uv run --with numpy --with pillow python snes-superfx-3dgs/ml/ref_render.py \
  --bin snes-superfx-3dgs/ml/out/splats.bin --scene 0 --yaw 0 --pitch 0 --out /tmp/vision_pro.png --scale 2

# 3. Retrain holographic VISION PRO (1024 splats + full 256->2048 & anisotropic ablation) on MPS
uv run --with torch --with numpy --with pillow python snes-superfx-3dgs/ml/train_scene.py \
  --slug vision_pro --dataset-pt /tmp/dataset_vision_pro.pt --out-prefix /tmp/vision_pro \
  --export-splats 1024 --steps-fp32 750 --steps-qat 340 --run-ablation
```
