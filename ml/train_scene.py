"""
Modular per-scene 3DGS trainer & ablation runner for SUPER FX^2: 2026 RELICS.

Supports:
  - SDF scenes from dataset.py (e.g. 'vision_pro', 'iced_boba')
  - Multi-view textured 3D mesh datasets saved as .pt dicts (e.g. 'mario', 'link')

Exports per-scene artifacts (scene pickle, metrics JSON, comparison strip PNG,
and golden ref frames) so scenes can be trained/upgraded independently and
assembled into the unified 4-scene `out/splats.bin`.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image

from dataset import SCENES, SceneSpec, generate_scene_dataset
from ref_render import Scene, render_scene_rgb
from train_3dgs import GaussianSplatModel, train_one_config


def save_scene_strip(
    ds: Dict[str, object],
    sc: Scene,
    model: GaussianSplatModel,
    out_path: Path,
) -> None:
    """Save 3x4 (GT | FP32 3DGS | SNES Mode 3 QAT) strip for a single scene."""
    view_indices = [0, 1, 3, 5]  # (0,0), (32,12), (96,12), (160,12)
    test_angles = ds["test_angles"]
    test_imgs = ds["test_imgs"]
    row_gt, row_fp, row_snes = [], [], []
    for vi in view_indices:
        yaw_idx, pitch_idx = test_angles[vi]
        gt_np = (test_imgs[vi].cpu().numpy() * 255.0).round().astype(np.uint8)
        with torch.no_grad():
            fp_t = model.render(yaw_idx, pitch_idx, quantize=False)
        fp_np = (fp_t.cpu().numpy() * 255.0).round().astype(np.uint8)
        _, snes_np = render_scene_rgb(sc, yaw_idx, pitch_idx)
        row_gt.append(gt_np)
        row_fp.append(fp_np)
        row_snes.append(snes_np)
    grid = np.concatenate(
        [np.concatenate(row_gt, axis=1), np.concatenate(row_fp, axis=1), np.concatenate(row_snes, axis=1)],
        axis=0,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(grid, mode="RGB").resize((grid.shape[1] * 2, grid.shape[0] * 2), Image.Resampling.NEAREST)
    im.save(out_path)
    print(f"Saved scene comparison strip to {out_path} ({im.size})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one 3DGS scene + optional ablation")
    parser.add_argument("--slug", type=str, required=True, help="Scene slug: vision_pro, iced_boba, mario, link")
    parser.add_argument("--name", type=str, default=None, help="Display name in SPLATS.BIN (default from slug)")
    parser.add_argument("--dataset-pt", type=Path, required=True, help="Path to cached or pre-rendered dataset .pt")
    parser.add_argument("--out-prefix", type=Path, required=True, help="Output prefix (writes .pkl, .json, _strip.png)")
    parser.add_argument("--export-splats", type=int, default=1024, help="Splat count for exported Scene")
    parser.add_argument("--steps-fp32", type=int, default=750)
    parser.add_argument("--steps-qat", type=int, default=350)
    parser.add_argument("--run-ablation", action="store_true", help="Also run 256/512/1024/2048 + Aniso-1024")
    parser.add_argument("--ablation-steps-fp32", type=int, default=420)
    parser.add_argument("--ablation-steps-qat", type=int, default=200)
    parser.add_argument("--supersample", type=int, default=1)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training scene '{args.slug}' (export N={args.export_splats}) on {device}...")

    if args.dataset_pt.exists():
        raw = torch.load(args.dataset_pt, map_location="cpu", weights_only=False)
        name = args.name or raw.get("name", args.slug.upper().replace("_", " "))
        bg_rgb = tuple(raw.get("bg_rgb", (12, 18, 34)))
        spec = SceneSpec(name=name, slug=args.slug, bg_rgb=bg_rgb, eval_fn=None)
        ds = {
            "spec": spec,
            "train_angles": raw["train_angles"],
            "test_angles": raw["test_angles"],
            "train_imgs": raw["train_imgs"].to(device),
            "test_imgs": raw["test_imgs"].to(device),
            "sfm_pts": raw["sfm_pts"].to(device),
            "sfm_cols": raw["sfm_cols"].to(device),
            "bg_rgb555": raw["bg_rgb555"],
        }
        print(f"Loaded dataset '{spec.name}' from {args.dataset_pt} ({len(ds['train_angles'])} train, {len(ds['test_angles'])} test, {ds['sfm_pts'].shape[0]} SfM pts)")
    else:
        matches = [s for s in SCENES if s.slug == args.slug]
        assert matches, f"Unknown SDF scene slug {args.slug!r} and {args.dataset_pt} does not exist"
        spec = matches[0]
        t0 = time.time()
        ds = generate_scene_dataset(spec, device=device, num_train=48, num_test=16, supersample=args.supersample)
        print(f"Generated SDF dataset '{spec.name}' ({ds['sfm_pts'].shape[0]} SfM pts) in {time.time() - t0:.2f}s")
        args.dataset_pt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "name": spec.name,
                "slug": spec.slug,
                "bg_rgb": spec.bg_rgb,
                "train_angles": ds["train_angles"],
                "test_angles": ds["test_angles"],
                "train_imgs": ds["train_imgs"].cpu(),
                "test_imgs": ds["test_imgs"].cpu(),
                "sfm_pts": ds["sfm_pts"].cpu(),
                "sfm_cols": ds["sfm_cols"].cpu(),
                "bg_rgb555": ds["bg_rgb555"],
            },
            args.dataset_pt,
        )

    runs: List[Dict[str, object]] = []

    # Train main exported splat count first
    model, snes_scene, export_res = train_one_config(
        ds,
        num_splats=args.export_splats,
        steps_fp32=args.steps_fp32,
        steps_qat=args.steps_qat,
        device=device,
        anisotropic=False,
        seed=42,
    )
    assert snes_scene is not None
    print(
        f"[{spec.name}] EXPORT Iso N={args.export_splats:4d} (exp={export_res['num_splats_exported']:4d}) | "
        f"FP32={export_res['fp32_test']['psnr_db']:.2f} dB SSIM={export_res['fp32_test']['ssim']:.4f} | "
        f"QAT-Alpha={export_res['qat_alpha_test']['psnr_db']:.2f} dB | "
        f"PTQ-SNES={export_res['ptq_snes_fixed_point_test']['psnr_db']:.2f} dB -> "
        f"QAT-SNES={export_res['qat_snes_fixed_point_test']['psnr_db']:.2f} dB "
        f"SSIM={export_res['qat_snes_fixed_point_test']['ssim']:.4f} ({export_res['train_sec']:.1f}s)"
    )

    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    with open(str(args.out_prefix) + "_scene.pkl", "wb") as f:
        pickle.dump(snes_scene, f)
    save_scene_strip(ds, snes_scene, model, Path(str(args.out_prefix) + "_strip.png"))

    if args.run_ablation:
        _, _, aniso_res = train_one_config(
            ds,
            num_splats=1024,
            steps_fp32=args.ablation_steps_fp32,
            steps_qat=0,
            device=device,
            anisotropic=True,
            seed=42,
        )
        runs.append(aniso_res)
        print(
            f"[{spec.name}] Anisotropic 1024 FP32 -> "
            f"PSNR={aniso_res['fp32_test']['psnr_db']:.2f} dB, SSIM={aniso_res['fp32_test']['ssim']:.4f}"
        )
        sweep = sorted({256, 512, 1024, 2048, args.export_splats})
        for n_sp in sweep:
            if n_sp == args.export_splats:
                runs.append(export_res)
                continue
            _, _, r = train_one_config(
                ds,
                num_splats=n_sp,
                steps_fp32=args.ablation_steps_fp32,
                steps_qat=args.ablation_steps_qat,
                device=device,
                anisotropic=False,
                seed=42,
            )
            runs.append(r)
            print(
                f"[{spec.name}] Iso N={n_sp:4d} (exp={r['num_splats_exported']:4d}) | "
                f"FP32={r['fp32_test']['psnr_db']:.2f} dB SSIM={r['fp32_test']['ssim']:.4f} | "
                f"PTQ-SNES={r['ptq_snes_fixed_point_test']['psnr_db']:.2f} dB -> "
                f"QAT-SNES={r['qat_snes_fixed_point_test']['psnr_db']:.2f} dB "
                f"SSIM={r['qat_snes_fixed_point_test']['ssim']:.4f} ({r['train_sec']:.1f}s)"
            )
    else:
        runs.append(export_res)

    out_json = Path(str(args.out_prefix) + "_metrics.json")
    out_json.write_text(
        json.dumps(
            {
                "name": spec.name,
                "slug": spec.slug,
                "train_views": len(ds["train_angles"]),
                "test_views": len(ds["test_angles"]),
                "runs": runs,
            },
            indent=2,
        )
    )
    print(f"Saved {out_json} and {args.out_prefix}_scene.pkl")


if __name__ == "__main__":
    main()
