"""
End-to-end differentiable 3D Gaussian Splatting + Smooth-STE Bayer-QAT trainer
and SNES SuperFX GSU-2 binary exporter for LINK.

Reads/imports canonical camera, training, and bit-exact renderer definitions
read-only from `snes-superfx-3dgs/ml/` (`dataset.py`, `train_3dgs.py`, `ref_render.py`).

Exports into `snes-superfx-3dgs/ml/link/out/`:
  - `link_splats.bin`: standalone 1-scene SPEC.md v1 binary ("LINK")
  - `link_scene.pkl`: pickled `ref_render.Scene` for unified multi-scene packing
  - `link_metrics.json`: held-out 16-view metrics (FP32, QAT-Alpha, PTQ-SNES, QAT-SNES)
  - `link_golden_manifest.json` + `ref_frames/`: 5 canonical bit-exact GSU-2 frames
  - `link_comparison.png`: 3x4 visual comparison (GT | FP32 3DGS | SNES Mode 3 QAT)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ML_DIR = Path(__file__).resolve().parent.parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from dataset import SceneSpec
from ref_render import (
    CAM_DIST,
    FOCAL_PX,
    HEIGHT,
    WIDTH,
    Scene,
    lut_checksums,
    read_splats_bin,
    render_scene_rgb,
    write_splats_bin,
)
from render_link_dataset import build_link_dataset
from train_3dgs import (
    GaussianSplatModel,
    build_optimal_palette_bgr555,
    evaluate_model,
    evaluate_snes_fixed_point,
    export_model_to_scene,
    ssim_torch,
)

GOLDEN_ANGLES = [
    (0, 0),
    (32, 12),
    (64, 0),
    (128, 0),
    (192, 16),
]


def init_stratified_link_splats(
    sfm_pts: torch.Tensor,
    sfm_cols: torch.Tensor,
    num_splats: int,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Voxel-stratified 3D surface initialization ensuring uniform 360-deg coverage
    across Link's body, pointed green cap, Hylian Shield crest, Master Sword blade,
    and back scabbard, with gentle emphasis on face/head & shield details.
    """
    rng = np.random.default_rng(seed)
    pts_np = sfm_pts.cpu().numpy()
    cols_np = sfm_cols.cpu().numpy()

    vox = np.floor((pts_np + 1.5) / 0.028).astype(np.int32)
    keys = (vox[:, 0].astype(np.int64) << 32) | (vox[:, 1].astype(np.int64) << 16) | vox[:, 2].astype(np.int64)
    perm = rng.permutation(len(keys))
    pts_shuf = pts_np[perm]
    cols_shuf = cols_np[perm]
    _, uniq_idx = np.unique(keys[perm], return_index=True)

    u_pts = pts_shuf[uniq_idx]
    u_cols = cols_shuf[uniq_idx]

    # Gentle priority for Link's head/face/cap, Hylian Shield, and Master Sword blade
    weights = np.ones(len(u_pts), dtype=np.float64)
    is_head = (u_pts[:, 1] > 0.05) & (u_pts[:, 1] < 0.55) & (np.abs(u_pts[:, 0]) < 0.25)
    is_shield = (u_pts[:, 0] < -0.10) & (u_pts[:, 1] > -0.35) & (u_pts[:, 1] < 0.35) & (u_pts[:, 2] < 0.15)
    is_sword = (u_pts[:, 0] > 0.10) & (u_pts[:, 1] > 0.05)
    weights[is_head] = 1.65
    weights[is_shield] = 1.40
    weights[is_sword] = 1.35
    probs = weights / weights.sum()

    replace = len(u_pts) < num_splats
    chosen = rng.choice(len(u_pts), size=num_splats, replace=replace, p=probs)
    pts = u_pts[chosen].astype(np.float32)
    cols = u_cols[chosen].astype(np.float32)

    jitter = rng.normal(0.0, 0.008, size=pts.shape).astype(np.float32)
    pts = np.clip(pts + jitter, -0.97, 0.97)
    return torch.from_numpy(pts).to(sfm_pts.device), torch.from_numpy(cols).to(sfm_cols.device)


def train_link_3dgs(
    ds: Dict[str, object],
    num_splats: int,
    steps_fp32: int,
    steps_qat: int,
    device: torch.device,
    seed: int = 42,
) -> Tuple[GaussianSplatModel, Scene, Dict[str, object]]:
    t0 = time.time()
    spec: SceneSpec = ds["spec"]
    train_angles: List[Tuple[int, int]] = ds["train_angles"]
    test_angles: List[Tuple[int, int]] = ds["test_angles"]
    train_imgs: torch.Tensor = ds["train_imgs"]
    test_imgs: torch.Tensor = ds["test_imgs"]

    init_rad = float(np.clip(0.088 * math.sqrt(512.0 / num_splats), 0.036, 0.135))
    init_pts, init_cols = init_stratified_link_splats(ds["sfm_pts"], ds["sfm_cols"], num_splats, seed=seed)

    model = GaussianSplatModel(
        init_pts=init_pts,
        init_cols=init_cols,
        bg_rgb=spec.bg_rgb,
        anisotropic=False,
        init_radius=init_rad,
    ).to(device)

    optimizer = torch.optim.Adam(
        [
            {"params": [model.means], "lr": 0.008},
            {"params": [model.log_radius], "lr": 0.025},
            {"params": [model.opacity_logits], "lr": 0.045},
            {"params": [model.color_logits], "lr": 0.035},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps_fp32, eta_min=1e-4)

    rng = np.random.default_rng(seed)
    n_train = len(train_angles)
    order_buf = rng.permutation(n_train)
    ptr = 0

    # Stage 1: Differentiable FP32 3DGS optimization
    for step in range(steps_fp32):
        if ptr >= n_train:
            order_buf = rng.permutation(n_train)
            ptr = 0
        vi = int(order_buf[ptr])
        ptr += 1

        yaw_idx, pitch_idx = train_angles[vi]
        gt = train_imgs[vi]
        pred = model.render(yaw_idx, pitch_idx, quantize=False, chunk_size=256)

        l1 = F.l1_loss(pred, gt)
        ssim_loss = 1.0 - ssim_torch(pred, gt)
        rad = torch.exp(model.log_radius)
        loss = 0.8 * l1 + 0.2 * ssim_loss + 0.005 * F.relu(rad - 0.14).mean()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()

        # Adaptive dead-splat recycling (clone & split)
        if step in (steps_fp32 // 3, (2 * steps_fp32) // 3):
            with torch.no_grad():
                op = torch.sigmoid(model.opacity_logits)
                rad = torch.exp(model.log_radius)
                dead = op < 0.08
                n_dead = int(dead.sum().item())
                if n_dead > 0:
                    scores = op * rad
                    scores[dead] = -1.0
                    top_src = torch.topk(scores, min(n_dead, num_splats - n_dead)).indices
                    dead_idx = torch.nonzero(dead, as_tuple=False).squeeze(1)[: top_src.shape[0]]
                    jitter = torch.randn((top_src.shape[0], 3), device=device) * rad[top_src, None] * 0.35
                    model.means.data[dead_idx] = (model.means.data[top_src] + jitter).clamp(-0.97, 0.97)
                    model.log_radius.data[dead_idx] = model.log_radius.data[top_src] - math.log(1.35)
                    model.log_radius.data[top_src] = model.log_radius.data[top_src] - math.log(1.25)
                    model.opacity_logits.data[dead_idx] = 1.0
                    model.color_logits.data[dead_idx] = model.color_logits.data[top_src]

        if (step + 1) % 150 == 0 or step == steps_fp32 - 1:
            print(f"  [FP32 {step+1:4d}/{steps_fp32}] loss={loss.item():.4f} l1={l1.item():.4f} elapsed={time.time()-t0:.1f}s", flush=True)

    fp32_metrics = evaluate_model(model, test_angles, test_imgs, quantize=False)
    print(f"  [FP32 Eval] PSNR={fp32_metrics['psnr_db']:.3f} dB SSIM={fp32_metrics['ssim']:.4f} MAE={fp32_metrics['mae']:.5f}", flush=True)

    # Stage 2: Scene-Optimal 252-Color BGR555 Palette & Smooth-STE QAT
    with torch.no_grad():
        _, rad_now, op_now, col_now = model.get_params(quantize=False)
        wts_np = (op_now * rad_now * rad_now).cpu().numpy()
        cols_np = col_now.cpu().numpy()
    pal_bgr555, splat_pal_rgb_np = build_optimal_palette_bgr555(cols_np, wts_np, spec.bg_rgb, n_colors=252, seed=seed)
    pal_rgb_t = torch.from_numpy(splat_pal_rgb_np).to(device)

    ptq_scene = export_model_to_scene(model, spec.name, spec.bg_rgb, pal_bgr555, splat_pal_rgb_np)
    ptq_snes_metrics = evaluate_snes_fixed_point(ptq_scene, test_angles, test_imgs, device)
    print(f"  [PTQ-SNES] PSNR={ptq_snes_metrics['psnr_db']:.3f} dB SSIM={ptq_snes_metrics['ssim']:.4f}", flush=True)

    qat_opt = torch.optim.Adam(
        [
            {"params": [model.means], "lr": 0.0025},
            {"params": [model.log_radius], "lr": 0.010},
            {"params": [model.opacity_logits], "lr": 0.030},
            {"params": [model.color_logits], "lr": 0.015},
        ]
    )
    qat_sched = torch.optim.lr_scheduler.CosineAnnealingLR(qat_opt, T_max=max(1, steps_qat), eta_min=5e-5)

    for step in range(steps_qat):
        if ptr >= n_train:
            order_buf = rng.permutation(n_train)
            ptr = 0
        vi = int(order_buf[ptr])
        ptr += 1

        yaw_idx, pitch_idx = train_angles[vi]
        gt = train_imgs[vi]
        pred = model.render(yaw_idx, pitch_idx, quantize=True, palette_rgb=pal_rgb_t, chunk_size=256)

        l1 = F.l1_loss(pred, gt)
        ssim_loss = 1.0 - ssim_torch(pred, gt)
        op = torch.sigmoid(model.opacity_logits)
        op_push = (op * (1.0 - op)).mean() + 0.008 * F.relu(0.92 - op).mean()
        rad = torch.exp(model.log_radius)
        rad_reg = 0.005 * F.relu(rad - 0.14).mean()
        loss = 0.8 * l1 + 0.2 * ssim_loss + 0.018 * op_push + rad_reg

        qat_opt.zero_grad(set_to_none=True)
        loss.backward()
        qat_opt.step()
        qat_sched.step()

        if (step + 1) % 100 == 0 or step == steps_qat - 1:
            print(f"  [QAT  {step+1:4d}/{steps_qat}] loss={loss.item():.4f} l1={l1.item():.4f} elapsed={time.time()-t0:.1f}s", flush=True)

    # Refresh 252-color BGR555 palette post-QAT
    with torch.no_grad():
        _, rad_now, op_now, col_now = model.get_params(quantize=False)
        wts_np = (op_now * rad_now * rad_now).cpu().numpy()
        cols_np = col_now.cpu().numpy()
    pal_bgr555, splat_pal_rgb_np = build_optimal_palette_bgr555(cols_np, wts_np, spec.bg_rgb, n_colors=252, seed=seed)
    pal_rgb_t = torch.from_numpy(splat_pal_rgb_np).to(device)

    qat_alpha_metrics = evaluate_model(model, test_angles, test_imgs, quantize=True, palette_rgb=pal_rgb_t)

    # Calibrate fmult-floor pixel compensation & Bayer-PLOT opacity gamma on 8 TRAIN views ONLY (zero test leakage!)
    cal_indices = list(range(0, len(train_angles), max(1, len(train_angles) // 8)))[:8]
    cal_angles = [train_angles[i] for i in cal_indices]
    cal_imgs = train_imgs[cal_indices]
    best_cal = (1.0, 0.0, 0.5)
    best_psnr = -1.0
    for r_add in (0.0, 0.25, 0.5, 0.85):
        for op_gam in (0.25, 0.45, 0.65, 0.85):
            cand = export_model_to_scene(
                model,
                spec.name,
                spec.bg_rgb,
                pal_bgr555,
                splat_pal_rgb_np,
                radius_mul=1.0,
                radius_add_px=r_add,
                opacity_gamma=op_gam,
            )
            m_cal = evaluate_snes_fixed_point(cand, cal_angles, cal_imgs, device)
            if m_cal["psnr_db"] > best_psnr:
                best_psnr = m_cal["psnr_db"]
                best_cal = (1.0, r_add, op_gam)

    snes_scene = export_model_to_scene(
        model,
        spec.name,
        spec.bg_rgb,
        pal_bgr555,
        splat_pal_rgb_np,
        radius_mul=best_cal[0],
        radius_add_px=best_cal[1],
        opacity_gamma=best_cal[2],
    )
    snes_metrics = evaluate_snes_fixed_point(snes_scene, test_angles, test_imgs, device)
    total_sec = time.time() - t0

    return model, snes_scene, {
        "num_splats_target": num_splats,
        "num_splats_exported": len(snes_scene.splats),
        "bytes_in_rom": 512 + len(snes_scene.splats) * 12,
        "kind": "isotropic_3dgs",
        "snes_calibration": {"radius_add_px": best_cal[1], "opacity_gamma": best_cal[2]},
        "train_sec": round(total_sec, 2),
        "fp32_test": fp32_metrics,
        "ptq_snes_fixed_point_test": ptq_snes_metrics,
        "qat_alpha_test": qat_alpha_metrics,
        "qat_snes_fixed_point_test": snes_metrics,
    }


def save_link_comparison(
    ds: Dict[str, object],
    sc: Scene,
    model: GaussianSplatModel,
    out_path: Path,
    brain_copy: Path | None = None,
) -> None:
    """Save 3x4 (GT | FP32 3DGS | SNES Mode 3 QAT) comparison sheet at 2x scale."""
    view_indices = [0, 1, 3, 5]  # test_angles: (0,0), (32,12), (96,12), (160,12)
    test_angles = ds["test_angles"]
    test_imgs = ds["test_imgs"]
    row_gt, row_fp, row_snes = [], [], []
    for vi in view_indices:
        yaw_idx, pitch_idx = test_angles[vi]
        gt_np = (test_imgs[vi].cpu().numpy() * 255.0).round().astype(np.uint8)
        with torch.no_grad():
            fp_t = model.render(yaw_idx, pitch_idx, quantize=False, chunk_size=256)
        fp_np = (fp_t.cpu().numpy() * 255.0).round().astype(np.uint8)
        _, snes_np = render_scene_rgb(sc, yaw_idx, pitch_idx)
        row_gt.append(gt_np)
        row_fp.append(fp_np)
        row_snes.append(snes_np)

    grid = np.concatenate(
        [
            np.concatenate(row_gt, axis=1),
            np.concatenate(row_fp, axis=1),
            np.concatenate(row_snes, axis=1),
        ],
        axis=0,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(grid, mode="RGB").resize((grid.shape[1] * 2, grid.shape[0] * 2), Image.Resampling.NEAREST)
    im.save(out_path)
    print(f"Saved LINK comparison sheet to {out_path} ({im.size})", flush=True)
    if brain_copy is not None:
        brain_copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_path, brain_copy)
        print(f"Copied LINK comparison sheet to {brain_copy}", flush=True)


def export_golden_frames(
    scene: Scene,
    splats_bin_path: Path,
    out_dir: Path,
) -> dict:
    # Verify round-trip read from written binary!
    sf = read_splats_bin(splats_bin_path)
    assert len(sf.scenes) == 1
    sc = sf.scenes[0]

    ref_dir = out_dir / "ref_frames"
    ref_dir.mkdir(parents=True, exist_ok=True)
    frames_meta = []
    for yaw_idx, pitch_idx in GOLDEN_ANGLES:
        fb, rgb = render_scene_rgb(sc, yaw_idx, pitch_idx, sf.width, sf.height, sf.focal_px, sf.cam_dist)
        stem = f"scene0_link_y{yaw_idx:03d}_p{pitch_idx:03d}"
        png_path = ref_dir / f"{stem}.png"
        raw_path = ref_dir / f"{stem}.raw"
        Image.fromarray(rgb, mode="RGB").save(png_path)
        raw_path.write_bytes(fb.tobytes())
        fb_sha = hashlib.sha256(fb.tobytes()).hexdigest()
        nonzero = int(np.count_nonzero(fb))
        frames_meta.append(
            {
                "scene": 0,
                "name": sc.name,
                "yaw_idx": yaw_idx,
                "pitch_idx": pitch_idx,
                "png": str(png_path),
                "raw": str(raw_path),
                "fb_sha256": fb_sha,
                "nonzero_pixels": nonzero,
            }
        )
        print(f"  Golden frame {stem}: nonzero={nonzero}, fb_sha256={fb_sha[:16]}", flush=True)

    manifest = {
        "splats_bin_sha256": hashlib.sha256(splats_bin_path.read_bytes()).hexdigest(),
        "lut_checksums": lut_checksums(),
        "frames": frames_meta,
    }
    manifest_path = out_dir / "link_golden_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"Saved {manifest_path}", flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Link 3DGS on MPS & export SPEC.md v1 binary")
    parser.add_argument("--assets-dir", type=Path, default=Path("snes-superfx-3dgs/ml/assets_3d/link"))
    parser.add_argument("--out-dir", type=Path, default=Path("snes-superfx-3dgs/ml/link/out"))
    parser.add_argument("--export-splats", type=int, default=1536, help="Primary exported splat count (1280-1536)")
    parser.add_argument("--steps-fp32", type=int, default=700, help="FP32 3DGS optimization steps")
    parser.add_argument("--steps-qat", type=int, default=340, help="Smooth-STE QAT fine-tuning steps")
    parser.add_argument("--brain-dir", type=Path, default=None, help="Optional brain dir for Screenshot PNG copies")
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Running LINK differentiable 3DGS on {device} (export N={args.export_splats})", flush=True)

    t_start = time.time()
    brain_preview = (args.brain_dir / "link_preview_4view.png") if args.brain_dir else None
    brain_comp = (args.brain_dir / "link_comparison.png") if args.brain_dir else None

    raw = build_link_dataset(
        assets_dir=args.assets_dir,
        preview_out=args.assets_dir / "link_preview_4view.png",
        dataset_pt_out=None,
        brain_preview_copy=brain_preview,
    )

    spec = SceneSpec(name="LINK", slug="link", bg_rgb=tuple(raw["bg_rgb"]), eval_fn=None)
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

    model, snes_scene, export_res = train_link_3dgs(
        ds,
        num_splats=args.export_splats,
        steps_fp32=args.steps_fp32,
        steps_qat=args.steps_qat,
        device=device,
        seed=42,
    )
    print(
        f"[LINK] EXPORT Iso N={args.export_splats:4d} (exp={export_res['num_splats_exported']:4d}) | "
        f"FP32={export_res['fp32_test']['psnr_db']:.2f} dB SSIM={export_res['fp32_test']['ssim']:.4f} | "
        f"QAT-Alpha={export_res['qat_alpha_test']['psnr_db']:.2f} dB | "
        f"PTQ-SNES={export_res['ptq_snes_fixed_point_test']['psnr_db']:.2f} dB -> "
        f"QAT-SNES={export_res['qat_snes_fixed_point_test']['psnr_db']:.2f} dB "
        f"SSIM={export_res['qat_snes_fixed_point_test']['ssim']:.4f} "
        f"cal={export_res['snes_calibration']} ({export_res['train_sec']:.1f}s)",
        flush=True,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    splats_bin_path = args.out_dir / "link_splats.bin"
    write_splats_bin(splats_bin_path, [snes_scene])
    bin_bytes = splats_bin_path.stat().st_size
    bin_sha = hashlib.sha256(splats_bin_path.read_bytes()).hexdigest()
    print(f"Wrote {splats_bin_path} ({bin_bytes} B, sha256={bin_sha[:16]})", flush=True)

    pkl_path = args.out_dir / "link_scene.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump(snes_scene, f)
    print(f"Wrote {pkl_path}", flush=True)

    save_link_comparison(ds, snes_scene, model, args.out_dir / "link_comparison.png", brain_copy=brain_comp)
    export_golden_frames(snes_scene, splats_bin_path, args.out_dir)

    metrics = {
        "device": str(device),
        "viewport": {
            "width": WIDTH,
            "height": HEIGHT,
            "focal_px": FOCAL_PX,
            "cam_dist_q13": CAM_DIST,
        },
        "lut_checksums": lut_checksums(),
        "source_asset": "snes-superfx-3dgs/ml/assets_3d/link/link_sword_and_shield.glb",
        "source_anim": "snes-superfx-3dgs/ml/assets_3d/link/sword_and_shield_idle_plain.glb",
        "splats_bin": {
            "path": str(splats_bin_path),
            "bytes": bin_bytes,
            "sha256": bin_sha,
        },
        "scene": {
            "name": "LINK",
            "slug": "link",
            "bg_rgb": list(raw["bg_rgb"]),
            "bg_rgb555": int(raw["bg_rgb555"]),
            "train_views": len(ds["train_angles"]),
            "test_views": len(ds["test_angles"]),
            "run": export_res,
        },
        "total_sec": round(time.time() - t_start, 2),
    }
    metrics_path = args.out_dir / "link_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"Wrote {metrics_path} (total {metrics['total_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
