"""
Run the full splat-count & quantization ablation (256 -> 512 -> 768 -> 1024 -> 2048
isotropic + 1024 anisotropic FP32 reference) for VISION PRO & ICED BOBA on MPS,
merging cleanly with the exported 768-splat run in `out/metrics.json` without
modifying `out/splats.bin` or `out/golden_manifest.json`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import torch

from dataset import SCENES, generate_scene_dataset
from train_3dgs import train_one_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full 3DGS splat-count & quantization ablation")
    parser.add_argument("--metrics", type=Path, default=Path("snes-superfx-3dgs/ml/out/metrics.json"))
    parser.add_argument("--dataset-cache", type=Path, default=None)
    parser.add_argument("--steps-fp32", type=int, default=450)
    parser.add_argument("--steps-qat", type=int, default=200)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Running full 2026 Relics ablation on {device}...")

    datasets = []
    if args.dataset_cache is not None and args.dataset_cache.exists():
        cached = torch.load(args.dataset_cache, map_location="cpu", weights_only=False)
        for sc, c_ds in zip(SCENES, cached):
            c_ds["spec"] = sc
            c_ds["train_imgs"] = c_ds["train_imgs"].to(device)
            c_ds["test_imgs"] = c_ds["test_imgs"].to(device)
            c_ds["sfm_pts"] = c_ds["sfm_pts"].to(device)
            c_ds["sfm_cols"] = c_ds["sfm_cols"].to(device)
            datasets.append(c_ds)
        print(f"Loaded cached 64-view datasets from {args.dataset_cache}")
    else:
        for sc in SCENES:
            t0 = time.time()
            ds = generate_scene_dataset(sc, device=device, num_train=48, num_test=16, supersample=1)
            print(f"Generated dataset '{sc.name}' in {time.time() - t0:.2f}s")
            datasets.append(ds)

    metrics = json.loads(args.metrics.read_text())

    for ds in datasets:
        spec = ds["spec"]
        existing_runs: List[Dict[str, object]] = metrics["scenes"][spec.slug]["runs"]
        run_768 = [r for r in existing_runs if r.get("num_splats_target") == 768]

        new_runs: List[Dict[str, object]] = []

        # 1. Anisotropic 3DGS FP32 reference (1024 splats)
        _, _, aniso_res = train_one_config(
            ds,
            num_splats=1024,
            steps_fp32=args.steps_fp32,
            steps_qat=0,
            device=device,
            anisotropic=True,
            seed=42,
        )
        new_runs.append(aniso_res)
        print(
            f"[{spec.name}] Anisotropic 1024 FP32 -> "
            f"PSNR={aniso_res['fp32_test']['psnr_db']:.2f} dB, SSIM={aniso_res['fp32_test']['ssim']:.4f}"
        )

        # 2. Isotropic splat-count sweep: 256, 512, (existing 768), 1024, 2048
        for n_sp in (256, 512, 768, 1024, 2048):
            if n_sp == 768 and run_768:
                r = run_768[0]
                new_runs.append(r)
                print(
                    f"[{spec.name}] Iso N= 768 (EXPORTED, reused) | "
                    f"FP32={r['fp32_test']['psnr_db']:.2f} dB | "
                    f"QAT-SNES={r['qat_snes_fixed_point_test']['psnr_db']:.2f} dB "
                    f"SSIM={r['qat_snes_fixed_point_test']['ssim']:.4f}"
                )
                continue
            _, _, res = train_one_config(
                ds,
                num_splats=n_sp,
                steps_fp32=args.steps_fp32,
                steps_qat=args.steps_qat,
                device=device,
                anisotropic=False,
                seed=42,
            )
            new_runs.append(res)
            print(
                f"[{spec.name}] Iso N={n_sp:4d} (exp={res['num_splats_exported']:4d}) | "
                f"FP32={res['fp32_test']['psnr_db']:.2f} dB SSIM={res['fp32_test']['ssim']:.4f} | "
                f"QAT-Alpha={res['qat_alpha_test']['psnr_db']:.2f} dB | "
                f"PTQ-SNES={res['ptq_snes_fixed_point_test']['psnr_db']:.2f} dB -> "
                f"QAT-SNES={res['qat_snes_fixed_point_test']['psnr_db']:.2f} dB "
                f"SSIM={res['qat_snes_fixed_point_test']['ssim']:.4f} ({res['train_sec']:.1f}s)"
            )

        metrics["scenes"][spec.slug]["runs"] = new_runs

    args.metrics.write_text(json.dumps(metrics, indent=2))
    print(f"Updated {args.metrics} with complete 256->512->768->1024->2048 + Anisotropic ablation!")


if __name__ == "__main__":
    main()
