"""
End-to-End 3D Gaussian Splatting + Smooth-STE Bayer-QAT Pipeline for MARIO
(SNES SuperFX GSU-2 Cartridge — Scene 03: MARIO).

1. Loads normalized textured `assets_3d/mario/mario.glb` (Super Mario Odyssey high-poly).
2. Renders 64 orbit views (48 train + 16 held-out test) at 160x128 (2x supersampled)
   via ModernGL matching SPEC.md v1 & dataset.py camera geometry to sub-pixel precision,
   plus extracts a multi-view world-space 3D surface point cloud from the G-buffer.
3. Trains genuine differentiable isotropic 3DGS on Apple Silicon MPS (1,536 splats)
   with Kerbl et al. (2023) loss (0.8*L1 + 0.2*(1-SSIM)) + dead-splat recycling,
   followed by Smooth-STE Bayer-QAT into exact SPEC.md v1 fixed-point + 252-color
   SNES BGR555 palette.
4. Exports standalone 1-scene `out/mario_splats.bin` (SPEC.md v1), golden reference
   frames (`out/ref_frames/` + `out/mario_golden_manifest.json`), `out/mario_metrics.json`,
   and `out/mario_comparison.png` (GT vs FP32 vs SNES Mode 3 QAT).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# Import shared SPEC.md / 3DGS modules from parent ml/
ML_DIR = Path(__file__).resolve().parent.parent
MARIO_ASSET_DIR = ML_DIR / "assets_3d" / "mario"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from ref_render import (
    CAM_DIST,
    FOCAL_PX,
    HEIGHT,
    WIDTH,
    Scene,
    lut_checksums,
    read_splats_bin,
    render_scene_rgb,
    rgb888_to_bgr555,
    write_splats_bin,
)
from train_3dgs import (
    GaussianSplatModel,
    build_optimal_palette_bgr555,
    evaluate_model,
    evaluate_snes_fixed_point,
    export_model_to_scene,
    ssim_torch,
)

BG_RGB = (12, 18, 34)


def load_mario_dataset_npz(npz_path: Path, device: torch.device) -> Dict[str, object]:
    """Load pre-rendered 64-view ModernGL Mario dataset (.npz) onto target device."""
    z = np.load(npz_path)
    train_angles = [(int(a[0]), int(a[1])) for a in z["train_angles"]]
    test_angles = [(int(a[0]), int(a[1])) for a in z["test_angles"]]
    bg_rgb = tuple(int(c) for c in z["bg_rgb"].tolist())
    print(
        f"Loaded MARIO 64-view dataset from {npz_path} "
        f"({len(train_angles)} train + {len(test_angles)} test, {z['sfm_pts'].shape[0]:,} surface pts)"
    )
    return {
        "name": "MARIO",
        "slug": "mario",
        "bg_rgb": bg_rgb,
        "train_angles": train_angles,
        "test_angles": test_angles,
        "train_imgs": torch.from_numpy(z["train_imgs"]).to(device),
        "test_imgs": torch.from_numpy(z["test_imgs"]).to(device),
        "sfm_pts": torch.from_numpy(z["sfm_pts"]).to(device),
        "sfm_cols": torch.from_numpy(z["sfm_cols"]).to(device),
        "bounds_min": z["bounds_min"].tolist(),
        "bounds_max": z["bounds_max"].tolist(),
    }


def init_stratified_mario_splats(
    sfm_pts: torch.Tensor,
    sfm_cols: torch.Tensor,
    num_splats: int,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Voxel-stratified surface initialization with mild extra density on Mario's head/face
    (y > 0.15) so his cap 'M' emblem, blue eyes, nose, and mustache get crisp splat coverage!
    """
    rng = np.random.default_rng(seed)
    pts_np = sfm_pts.cpu().numpy()
    cols_np = sfm_cols.cpu().numpy()

    # Deduplicate onto fine 3D voxel grid (size 0.032) to get uniform 360-deg surface coverage
    vox = np.floor((pts_np + 1.5) / 0.032).astype(np.int32)
    keys = (vox[:, 0].astype(np.int64) << 32) | (vox[:, 1].astype(np.int64) << 16) | vox[:, 2].astype(np.int64)
    perm = rng.permutation(len(keys))
    pts_shuf = pts_np[perm]
    cols_shuf = cols_np[perm]
    _, uniq_idx = np.unique(keys[perm], return_index=True)

    u_pts = pts_shuf[uniq_idx]
    u_cols = cols_shuf[uniq_idx]

    # Weight head/face/front slightly higher (~1.7x) so facial landmarks & "M" emblem shine
    is_head = u_pts[:, 1] > 0.15
    is_front_face = is_head & (u_pts[:, 2] < 0.05)
    weights = np.ones(len(u_pts), dtype=np.float64)
    weights[is_head] = 1.45
    weights[is_front_face] = 2.15
    probs = weights / weights.sum()

    if len(u_pts) >= num_splats:
        chosen = rng.choice(len(u_pts), size=num_splats, replace=False, p=probs)
        sel_pts = u_pts[chosen]
        sel_cols = u_cols[chosen]
    else:
        extra = rng.choice(len(pts_np), size=num_splats - len(u_pts), replace=True)
        sel_pts = np.concatenate([u_pts, pts_np[extra]], axis=0)
        sel_cols = np.concatenate([u_cols, cols_np[extra]], axis=0)

    noise = rng.normal(0.0, 0.006, size=sel_pts.shape).astype(np.float32)
    sel_pts = np.clip(sel_pts + noise, -0.98, 0.98).astype(np.float32)
    return (
        torch.from_numpy(sel_pts).to(sfm_pts.device),
        torch.from_numpy(sel_cols.astype(np.float32)).to(sfm_cols.device),
    )


def train_mario_3dgs(
    dataset: Dict[str, object],
    num_splats: int,
    steps_fp32: int,
    steps_qat: int,
    device: torch.device,
    seed: int = 42,
) -> Tuple[GaussianSplatModel, Scene, Dict[str, object]]:
    t0 = time.time()
    train_angles: List[Tuple[int, int]] = dataset["train_angles"]
    test_angles: List[Tuple[int, int]] = dataset["test_angles"]
    train_imgs: torch.Tensor = dataset["train_imgs"]
    test_imgs: torch.Tensor = dataset["test_imgs"]
    bg_rgb: Tuple[int, int, int] = dataset["bg_rgb"]

    init_rad = float(np.clip(0.088 * math.sqrt(512.0 / num_splats), 0.036, 0.12))
    init_pts, init_cols = init_stratified_mario_splats(dataset["sfm_pts"], dataset["sfm_cols"], num_splats, seed=seed)

    model = GaussianSplatModel(
        init_pts=init_pts,
        init_cols=init_cols,
        bg_rgb=bg_rgb,
        anisotropic=False,
        init_radius=init_rad,
    ).to(device)

    optimizer = torch.optim.Adam(
        [
            {"params": [model.means], "lr": 0.0075},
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

    # Stage 1: Differentiable FP32 3DGS Training
    for step in range(steps_fp32):
        if ptr >= n_train:
            order_buf = rng.permutation(n_train)
            ptr = 0
        vi = int(order_buf[ptr])
        ptr += 1

        yaw_idx, pitch_idx = train_angles[vi]
        gt = train_imgs[vi]
        pred = model.render(yaw_idx, pitch_idx, quantize=False)

        l1 = F.l1_loss(pred, gt)
        ssim_loss = 1.0 - ssim_torch(pred, gt)
        rad = torch.exp(model.log_radius)
        loss = 0.8 * l1 + 0.2 * ssim_loss + 0.005 * F.relu(rad - 0.13).mean()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()

        # Adaptive dead-splat recycling (split largest active splats into pruned slots)
        if step in (steps_fp32 // 3, (2 * steps_fp32) // 3):
            with torch.no_grad():
                op = torch.sigmoid(model.opacity_logits)
                rad_now = torch.exp(model.log_radius)
                dead = op < 0.08
                n_dead = int(dead.sum().item())
                if n_dead > 0:
                    scores = op * rad_now
                    scores[dead] = -1.0
                    top_src = torch.topk(scores, min(n_dead, num_splats - n_dead)).indices
                    dead_idx = torch.nonzero(dead, as_tuple=False).squeeze(1)[: top_src.shape[0]]
                    jitter = torch.randn((top_src.shape[0], 3), device=device) * rad_now[top_src, None] * 0.35
                    model.means.data[dead_idx] = (model.means.data[top_src] + jitter).clamp(-0.98, 0.98)
                    model.log_radius.data[dead_idx] = model.log_radius.data[top_src] - math.log(1.35)
                    model.log_radius.data[top_src] = model.log_radius.data[top_src] - math.log(1.25)
                    model.opacity_logits.data[dead_idx] = 1.0
                    model.color_logits.data[dead_idx] = model.color_logits.data[top_src]

        if (step + 1) % 300 == 0 or step == steps_fp32 - 1:
            print(f"  [FP32 step {step+1:4d}/{steps_fp32}] loss={loss.item():.4f} l1={l1.item():.4f} elapsed={time.time()-t0:.1f}s", flush=True)

    fp32_metrics = evaluate_model(model, test_angles, test_imgs, quantize=False)
    print(f"  -> FP32 Test: PSNR={fp32_metrics['psnr_db']:.2f} dB, SSIM={fp32_metrics['ssim']:.4f}", flush=True)

    # Stage 2: Build Scene-Optimal 252-Color SNES BGR555 Palette & Smooth-STE Bayer-QAT
    with torch.no_grad():
        _, rad_now, op_now, col_now = model.get_params(quantize=False)
        wts_np = (op_now * rad_now * rad_now).cpu().numpy()
        cols_np = col_now.cpu().numpy()
    pal_bgr555, splat_pal_rgb_np = build_optimal_palette_bgr555(cols_np, wts_np, bg_rgb, n_colors=252, seed=seed)
    pal_rgb_t = torch.from_numpy(splat_pal_rgb_np).to(device)

    ptq_scene = export_model_to_scene(model, "MARIO", bg_rgb, pal_bgr555, splat_pal_rgb_np)
    ptq_snes_metrics = evaluate_snes_fixed_point(ptq_scene, test_angles, test_imgs, device)
    print(f"  -> PTQ-SNES Test: PSNR={ptq_snes_metrics['psnr_db']:.2f} dB, SSIM={ptq_snes_metrics['ssim']:.4f}", flush=True)

    qat_opt = torch.optim.Adam(
        [
            {"params": [model.means], "lr": 0.0022},
            {"params": [model.log_radius], "lr": 0.009},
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
        pred = model.render(yaw_idx, pitch_idx, quantize=True, palette_rgb=pal_rgb_t)

        l1 = F.l1_loss(pred, gt)
        ssim_loss = 1.0 - ssim_torch(pred, gt)
        op = torch.sigmoid(model.opacity_logits)
        op_push = (op * (1.0 - op)).mean() + 0.008 * F.relu(0.92 - op).mean()
        rad = torch.exp(model.log_radius)
        rad_reg = 0.005 * F.relu(rad - 0.13).mean()
        loss = 0.8 * l1 + 0.2 * ssim_loss + 0.018 * op_push + rad_reg

        qat_opt.zero_grad(set_to_none=True)
        loss.backward()
        qat_opt.step()
        qat_sched.step()

        if (step + 1) % 200 == 0 or step == steps_qat - 1:
            print(f"  [QAT  step {step+1:4d}/{steps_qat}] loss={loss.item():.4f} l1={l1.item():.4f} elapsed={time.time()-t0:.1f}s", flush=True)

    # Refresh 252-color SNES BGR555 palette after QAT
    with torch.no_grad():
        _, rad_now, op_now, col_now = model.get_params(quantize=False)
        wts_np = (op_now * rad_now * rad_now).cpu().numpy()
        cols_np = col_now.cpu().numpy()
    pal_bgr555, splat_pal_rgb_np = build_optimal_palette_bgr555(cols_np, wts_np, bg_rgb, n_colors=252, seed=seed)
    pal_rgb_t = torch.from_numpy(splat_pal_rgb_np).to(device)

    qat_alpha_metrics = evaluate_model(model, test_angles, test_imgs, quantize=True, palette_rgb=pal_rgb_t)

    # Calibrate fmult-floor pixel compensation & Bayer-PLOT opacity gamma on 8 TRAIN views ONLY (zero test leakage!)
    cal_indices = list(range(0, len(train_angles), max(1, len(train_angles) // 8)))[:8]
    cal_angles = [train_angles[i] for i in cal_indices]
    cal_imgs = train_imgs[cal_indices]
    best_cal = (1.0, 0.5, 0.5)
    best_psnr = -1.0
    for r_add in (0.0, 0.35, 0.65, 0.95, 1.25):
        for op_gam in (0.25, 0.5, 0.75, 1.0):
            cand = export_model_to_scene(
                model,
                "MARIO",
                bg_rgb,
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
        "MARIO",
        bg_rgb,
        pal_bgr555,
        splat_pal_rgb_np,
        radius_mul=best_cal[0],
        radius_add_px=best_cal[1],
        opacity_gamma=best_cal[2],
    )
    snes_metrics = evaluate_snes_fixed_point(snes_scene, test_angles, test_imgs, device)
    total_sec = time.time() - t0
    print(
        f"  -> QAT-SNES Test: PSNR={snes_metrics['psnr_db']:.2f} dB, SSIM={snes_metrics['ssim']:.4f} "
        f"(cal r_add={best_cal[1]}, op_gam={best_cal[2]}, exported={len(snes_scene.splats)} splats, {total_sec:.1f}s)",
        flush=True,
    )

    metrics = {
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
    return model, snes_scene, metrics


def save_mario_comparison(
    dataset: Dict[str, object],
    snes_scene: Scene,
    model: GaussianSplatModel,
    out_path: Path,
) -> None:
    """
    3x4 comparison sheet (upscaled 2x nearest):
      Row 0: Ground Truth (ModernGL textured Mario GLB at 160x128)
      Row 1: FP32 Differentiable 3DGS
      Row 2: Bit-Exact SNES SuperFX GSU-2 Mode 3 (252-col BGR555 + Bayer PLOT)
      Cols : Held-out test views (0,0) front, (32,12) 3/4, (64,0) side, (128,0) back
    """
    view_indices = [0, 1, 2, 4]  # (0,0), (32,12), (64,0), (128,0)
    test_angles = dataset["test_angles"]
    test_imgs = dataset["test_imgs"]

    row_gt, row_fp, row_snes = [], [], []
    for vi in view_indices:
        yaw_idx, pitch_idx = test_angles[vi]
        gt_np = (test_imgs[vi].cpu().numpy() * 255.0).round().astype(np.uint8)
        with torch.no_grad():
            fp_t = model.render(yaw_idx, pitch_idx, quantize=False)
        fp_np = (fp_t.cpu().numpy() * 255.0).round().astype(np.uint8)
        _, snes_np = render_scene_rgb(snes_scene, yaw_idx, pitch_idx)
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
    print(f"Saved Mario comparison sheet to {out_path} ({im.size})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train MARIO 3DGS + Smooth-STE Bayer-QAT and export SPEC.md v1 binary")
    ap.add_argument("--dataset-npz", type=Path, required=True, help="Pre-rendered 64-view Mario .npz from preview_mario.py")
    ap.add_argument("--glb", type=Path, default=MARIO_ASSET_DIR / "mario.glb")
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "out")
    ap.add_argument("--num-splats", type=int, default=1536)
    ap.add_argument("--steps-fp32", type=int, default=1200)
    ap.add_argument("--steps-qat", type=int, default=600)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--brain-dir", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Running MARIO 3DGS + QAT on device: {device} (target={args.num_splats} splats)", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_mario_dataset_npz(args.dataset_npz, device=device)

    model, snes_scene, run_metrics = train_mario_3dgs(
        dataset=dataset,
        num_splats=args.num_splats,
        steps_fp32=args.steps_fp32,
        steps_qat=args.steps_qat,
        device=device,
        seed=args.seed,
    )

    # Export standalone 1-scene SPEC.md v1 binary and verify round-trip
    bin_path = args.out_dir / "mario_splats.bin"
    write_splats_bin(bin_path, [snes_scene])
    bin_bytes = bin_path.read_bytes()
    bin_sha = hashlib.sha256(bin_bytes).hexdigest()

    sf_check = read_splats_bin(bin_path)
    assert len(sf_check.scenes) == 1
    assert sf_check.scenes[0].name == "MARIO"
    assert len(sf_check.scenes[0].splats) == len(snes_scene.splats)
    assert all(4 <= s.color_idx <= 255 and 4 <= s.opacity_q6 <= 64 for s in sf_check.scenes[0].splats)
    print(f"Wrote & verified {bin_path} ({len(bin_bytes):,} bytes, {len(snes_scene.splats)} splats, sha256={bin_sha[:16]})")

    repo_root = ML_DIR.parent.parent
    def rel_str(p: Path) -> str:
        try:
            return str(p.resolve().relative_to(repo_root.resolve()))
        except ValueError:
            return str(p)

    # Export golden reference frames for bit-exact SNES ROM verification
    golden_angles = [(0, 0), (32, 12), (64, 0), (128, 0), (192, 16)]
    ref_dir = args.out_dir / "ref_frames"
    ref_dir.mkdir(parents=True, exist_ok=True)
    golden_entries = []
    for yaw_idx, pitch_idx in golden_angles:
        fb, rgb = render_scene_rgb(snes_scene, yaw_idx, pitch_idx)
        stem = f"scene0_mario_y{yaw_idx:03d}_p{pitch_idx:03d}"
        png_path = ref_dir / f"{stem}.png"
        raw_path = ref_dir / f"{stem}.raw"
        Image.fromarray(rgb, mode="RGB").save(png_path)
        raw_path.write_bytes(fb.tobytes())
        golden_entries.append(
            {
                "scene": 0,
                "name": snes_scene.name,
                "yaw_idx": yaw_idx,
                "pitch_idx": pitch_idx,
                "png": rel_str(png_path),
                "raw": rel_str(raw_path),
                "fb_sha256": hashlib.sha256(fb.tobytes()).hexdigest(),
                "nonzero_pixels": int((fb > 0).sum()),
            }
        )

    manifest_path = args.out_dir / "mario_golden_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "splats_bin_sha256": bin_sha,
                "lut_checksums": lut_checksums(),
                "frames": golden_entries,
            },
            indent=2,
        )
    )

    metrics_payload = {
        "device": str(device),
        "viewport": {"width": WIDTH, "height": HEIGHT, "focal_px": FOCAL_PX, "cam_dist_q13": CAM_DIST},
        "lut_checksums": lut_checksums(),
        "mesh_asset": rel_str(args.glb),
        "mesh_bounds": {"min": dataset["bounds_min"], "max": dataset["bounds_max"]},
        "splats_bin": {
            "path": rel_str(bin_path),
            "bytes": len(bin_bytes),
            "sha256": bin_sha,
        },
        "scene": {
            "name": "MARIO",
            "slug": "mario",
            "bg_rgb": list(BG_RGB),
            "bg_rgb555": rgb888_to_bgr555(*BG_RGB),
            "train_views": len(dataset["train_angles"]),
            "test_views": len(dataset["test_angles"]),
            "run": run_metrics,
        },
    }
    metrics_path = args.out_dir / "mario_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2))
    print(f"Wrote {metrics_path} and {manifest_path}")

    comp_path = args.out_dir / "mario_comparison.png"
    save_mario_comparison(dataset, snes_scene, model, comp_path)
    if args.brain_dir is not None:
        args.brain_dir.mkdir(parents=True, exist_ok=True)
        (args.brain_dir / "mario_comparison.png").write_bytes(comp_path.read_bytes())


if __name__ == "__main__":
    main()
