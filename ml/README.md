# SNES SuperFX 3DGS — ML & Quantization Pipeline

PyTorch 3D Gaussian Splatting trainer and Smooth-STE Bayer-dither QAT pipeline targeting the 1993 SNES SuperFX (GSU-2) Mode 3 rasterizer (`160×128`, 256-color BGR555 palette, 16-bit fixed-point `FMULT` / `MULT` / `HIB` / `PLOT`).

## Visual comparison

![Ground truth vs FP32 3DGS vs SNES Mode 3](out/relics_comparison.png)

### Fixed-point reference renders (`160×128`)

| Vision Pro (1,016) | Iced Boba (764) | Mario (1,532) | Link (1,496) |
| :---: | :---: | :---: | :---: |
| ![Vision Pro front](out/ref_frames/scene0_vision_pro_y000_p000.png) | ![Iced Boba front](out/ref_frames/scene1_iced_boba_y000_p000.png) | ![Mario front](out/ref_frames/scene2_mario_y000_p000.png) | ![Link front](out/ref_frames/scene3_link_y000_p000.png) |
| ![Vision Pro orbit](out/ref_frames/scene0_vision_pro_y032_p012.png) | ![Iced Boba orbit](out/ref_frames/scene1_iced_boba_y032_p012.png) | ![Mario orbit](out/ref_frames/scene2_mario_y032_p012.png) | ![Link orbit](out/ref_frames/scene3_link_y032_p012.png) |

## Shipped `out/splats.bin`

All four scenes follow [`SPEC.md`](SPEC.md) (`160×128`, `focal_px=128`, `cam_dist=20480`, `bg_rgb555=0x1041`, 252 splat colors per scene). See [`assets_3d/README.md`](assets_3d/README.md) for mesh source notes for Mario and Link.

| Scene | Name | Source | Splats | FP32 PSNR / SSIM | QAT-Alpha | PTQ SNES | QAT SNES (PSNR / SSIM) |
| :---: | --- | --- | ---: | --- | ---: | ---: | --- |
| 0 | Vision Pro | SDF (`dataset.py`) | 1,016 | 26.78 dB / 0.9484 | 26.70 dB | 20.84 dB | **21.75 dB / 0.8466** |
| 1 | Iced Boba | SDF (`dataset.py`) | 764 | 26.51 dB / 0.9511 | 26.42 dB | 20.88 dB | **21.95 dB / 0.8552** |
| 2 | Mario | 64-view mesh render ([`assets_3d/README.md`](assets_3d/README.md)) | 1,532 | 31.37 dB / 0.9726 | 29.64 dB | 22.21 dB | **22.96 dB / 0.8564** |
| 3 | Link | 64-view mesh render ([`assets_3d/README.md`](assets_3d/README.md)) | 1,496 | 33.48 dB / 0.9717 | 32.98 dB | 25.79 dB | **26.89 dB / 0.8909** |

## Splat-count & quantization ablations

Evaluated on 16 held-out test views (`160×128`).

### Vision Pro
| Variant | Splats | ROM Bytes | FP32 PSNR / SSIM | QAT-Alpha | PTQ SNES | QAT SNES (PSNR / SSIM) |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| Anisotropic 3DGS | 1024 | — | 28.10 dB / 0.9603 | — | — | — |
| Isotropic 3DGS | 256 | 3,584 | 24.21 dB / 0.9079 | 24.43 dB | 19.89 dB | **20.45 dB / 0.8181** |
| Isotropic 3DGS | 512 | 6,656 | 25.57 dB / 0.9312 | 25.54 dB | 20.45 dB | **21.13 dB / 0.8356** |
| **Isotropic 3DGS (ROM)** | **1016** | **12,704** | **26.78 dB / 0.9484** | **26.70 dB** | **20.84 dB** | **21.75 dB / 0.8466** |
| Isotropic 3DGS | 2048 | 25,028 | 27.35 dB / 0.9545 | 27.11 dB | 21.27 dB | **22.47 dB / 0.8619** |

### Iced Boba
| Variant | Splats | ROM Bytes | FP32 PSNR / SSIM | QAT-Alpha | PTQ SNES | QAT SNES (PSNR / SSIM) |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| Anisotropic 3DGS | 1024 | — | 28.42 dB / 0.9666 | — | — | — |
| Isotropic 3DGS | 256 | 3,572 | 24.38 dB / 0.9192 | 24.65 dB | 19.79 dB | **20.76 dB / 0.8283** |
| Isotropic 3DGS | 512 | 6,656 | 25.78 dB / 0.9408 | 25.90 dB | 20.60 dB | **21.63 dB / 0.8491** |
| **Isotropic 3DGS (ROM)** | **764** | **9,680** | **26.51 dB / 0.9511** | **26.42 dB** | **20.88 dB** | **21.95 dB / 0.8552** |
| Isotropic 3DGS | 1024 | 12,776 | 26.71 dB / 0.9531 | 26.70 dB | 21.09 dB | **22.28 dB / 0.8621** |
| Isotropic 3DGS | 2048 | 25,004 | 27.53 dB / 0.9616 | 27.37 dB | 21.40 dB | **22.72 dB / 0.8715** |

Smooth-STE QAT + Bayer-`PLOT` calibration recovers +0.75 to +1.20 dB over naive PTQ across all four scenes, and `ref_render.py` matches the SuperFX `.sfc` ROM in `bsnes` with `0.000000` MAE.

## Files & commands

- [`SPEC.md`](SPEC.md) — `SPLATS.BIN` binary format & fixed-point GSU-2 spec.
- [`dataset.py`](dataset.py) — 64-view SDF raymarcher for Vision Pro and Iced Boba.
- [`train_3dgs.py`](train_3dgs.py) — Differentiable PyTorch MPS 3DGS trainer, weighted K-means++ 252-color BGR555 palette optimizer, Smooth-STE QAT, and `SPLATS.BIN` exporter.
- [`train_scene.py`](train_scene.py) — Per-scene trainer and ablation runner.
- [`pack_scenes.py`](pack_scenes.py) — Packs `out/splats.bin`, `out/golden_manifest.json`, `out/metrics.json`, and `out/relics_comparison.png`.
- [`ref_render.py`](ref_render.py) — Fixed-point GSU-2 reference renderer & binary codec.
- [`test_spec.py`](test_spec.py) — Unit tests for `FMULT`, rotation matrices, LUTs, and binary round-trips.
- [`mario/`](mario/), [`link/`](link/), [`assets_3d/README.md`](assets_3d/README.md) — Multi-view mesh renderers and trainers for Mario and Link.

```bash
# Run fixed-point & binary spec unit tests
uv run --with numpy --with pillow python snes-superfx-3dgs/ml/test_spec.py

# Render any scene/angle with the fixed-point reference renderer
uv run --with numpy --with pillow python snes-superfx-3dgs/ml/ref_render.py \
  --bin snes-superfx-3dgs/ml/out/splats.bin --scene 0 --yaw 0 --pitch 0 --out /tmp/vision_pro.png --scale 2

# Retrain Vision Pro (1024 splats + 256->2048 ablation) on Apple Silicon MPS
uv run --with torch --with numpy --with pillow python snes-superfx-3dgs/ml/train_scene.py \
  --slug vision_pro --dataset-pt /tmp/dataset_vision_pro.pt --out-prefix /tmp/vision_pro \
  --export-splats 1024 --steps-fp32 750 --steps-qat 340 --run-ablation
```
