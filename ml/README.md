# `SUPER FX²: 2026 RELICS` — Differentiable 3D Gaussian Splatting (ML Pipeline)

Real differentiable **3D Gaussian Splatting (3DGS)** trained in PyTorch on Apple Silicon MPS and quantized via Smooth STE Quantization-Aware Fine-Tuning (QAT) to run natively on a **1993 SNES + SuperFX (GSU-2)** cartridge (`160×128`, Mode 3 256-color palette, 16-bit fixed-point `FMULT` / `MULT` / `HIB` / `PLOT`).

## Specimens (`out/splats.bin`, 19,464 bytes, `sha256: e51ce5c6e0bd368c`)

1. **Specimen 0 — `CYBERTRUCK`** (`766` splats): Angular stainless-steel wedge pickup, dark tinted greenhouse, rugged black wheel arches & off-road wheels with silver rims, glowing full-width white/cyan front LED lightbar, glowing crimson rear tail lightbar on a cyan-lit CES turntable plinth.
2. **Specimen 1 — `ICED BOBA`** (`764` splats): Layered iced ceremonial matcha & oat-milk tea with brown-sugar tiger stripes, glossy dark tapioca pearls, frosted dome lid, and chunky striped coral-pink boba straw on a gold-lit CES turntable plinth.

Each specimen is rendered from **64 multi-view orbit cameras** (`48` training views + `16` held-out unseen test views across 360° yaw and multi-elevation pitch) via `dataset.py`.

## Splat-Count & Quantization Ablation (16 Held-Out Test Views, `160×128`)

### Specimen 0: `CYBERTRUCK`
| Variant | Splats | ROM Bytes | FP32 PSNR / SSIM | QAT-Alpha PSNR | PTQ-SNES PSNR | **QAT-SNES PSNR / SSIM** |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| Anisotropic 3DGS (ref) | 1024 | — | 27.11 dB / 0.9544 | — | — | — |
| Isotropic 3DGS | 256 | 3,584 | 22.63 dB / 0.8896 | 22.92 dB | 18.30 dB | **18.91 dB / 0.7863** |
| Isotropic 3DGS | 512 | 6,656 | 23.68 dB / 0.9103 | 23.99 dB | 18.79 dB | **19.74 dB / 0.8080** |
| **Isotropic 3DGS (ROM)** | **766** | **9,704** | **24.58 dB / 0.9273** | **24.69 dB** | **19.27 dB** | **20.40 dB / 0.8225** |
| Isotropic 3DGS | 1024 | 12,776 | 24.91 dB / 0.9322 | 25.03 dB | 19.56 dB | **20.83 dB / 0.8284** |
| Isotropic 3DGS | 2048 | 25,052 | 26.14 dB / 0.9475 | 26.09 dB | 20.05 dB | **21.48 dB / 0.8458** |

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
- **QAT + `fmult`-floor calibration** recovers **+1.1 dB** over naive post-training quantization (`PTQ-SNES`) on both specimens while eliminating background speckles in Bayer-dithered `PLOT`.
- **768 splats/scene** hits the hardware sweet spot: **6.45–7.32 FPS** full Gaussian blend (and **15.69 FPS** point-cloud toggle) on real 21.47 MHz SuperFX GSU-2 hardware with **0.000000 MAE (`20,480 / 20,480` exact RGB888 pixels)** against `ref_render.py` on `bsnes`.

## Files & Reproducibility (always via `uv run`)

- [`SPEC.md`](SPEC.md) — Locked `SPLATS.BIN` v1 binary contract & bit-exact GSU-2 fixed-point math spec.
- [`dataset.py`](dataset.py) — 64-view multi-view SDF raymarcher for `CYBERTRUCK` and `ICED BOBA`.
- [`train_3dgs.py`](train_3dgs.py) — Differentiable PyTorch MPS 3DGS trainer (Kerbl et al. `0.8 L1 + 0.2 (1-SSIM)`), adaptive dead-splat cloning/splitting, weighted K-means++ 252-color SNES BGR555 palette optimizer, Smooth STE QAT, and `SPLATS.BIN` exporter.
- [`run_ablation.py`](run_ablation.py) — Full `256 -> 512 -> 768 -> 1024 -> 2048` + Anisotropic 1024 ablation runner.
- [`ref_render.py`](ref_render.py) — Bit-exact Python fixed-point GSU-2 reference renderer & `SPLATS.BIN` codec.
- [`test_spec.py`](test_spec.py) — Unit tests for `FMULT`, Q1.15 rotation matrices, LUTs, LIFO tie-breaking, and binary round-trips.
- `out/splats.bin`, `out/metrics.json`, `out/golden_manifest.json`, `out/ref_frames/`, `out/comparison_sheet.png`.

### Commands
```bash
# 1. Verify SPEC.md fixed-point & binary unit tests
uv run --with numpy --with pillow python snes-superfx-3dgs/ml/test_spec.py

# 2. Render any view with the bit-exact fixed-point SNES reference renderer
uv run --with numpy --with pillow python snes-superfx-3dgs/ml/ref_render.py \
  --bin snes-superfx-3dgs/ml/out/splats.bin --scene 0 --yaw 0 --pitch 0 --out /tmp/cybertruck.png --scale 2

# 3. Retrain 768-splat models & export splats.bin on Apple Silicon MPS
uv run --with torch --with numpy --with pillow python snes-superfx-3dgs/ml/train_3dgs.py \
  --skip-ablation --export-splats 768 --steps-fp32 700 --steps-qat 320 --supersample 1

# 4. Run full 256 -> 512 -> 768 -> 1024 -> 2048 + Anisotropic ablation
uv run --with torch --with numpy --with pillow python snes-superfx-3dgs/ml/run_ablation.py
```
