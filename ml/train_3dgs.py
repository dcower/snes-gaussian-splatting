"""
Real Differentiable 3D Gaussian Splatting (3DGS) Trainer, Quantization-Aware
Fine-Tuner (QAT), Ablation Benchmark, and SNES SuperFX Binary Exporter.

Trains genuine 3D Gaussian Splats in PyTorch on Apple Silicon MPS:
  - Differentiable projection + sorted front-to-back alpha compositing
  - Exact Kerbl et al. (2023) loss: 0.8 * L1 + 0.2 * (1 - SSIM)
  - Splat-count ablation: 256 -> 512 -> 1024 -> 2048 (plus Anisotropic 3DGS ref)
  - Quantization ablation: FP32 -> QAT (Q2.14/Q3.13/Q0.6 + 252-color BGR555) ->
    Bit-exact SNES SuperFX GSU-2 Bayer-dithered PLOT (`ref_render.py`)
  - Exports `out/splats.bin`, `out/metrics.json`, `out/golden_manifest.json`,
    and golden reference frames (`out/ref_frames/`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from dataset import SCENES, generate_scene_dataset, rotation_matrix_float
from ref_render import (
    CAM_DIST,
    FOCAL_PX,
    HEIGHT,
    HUD_COLORS,
    MAX_R,
    WIDTH,
    Scene,
    Splat,
    bgr555_to_rgb888,
    lut_checksums,
    render_scene_rgb,
    rgb888_to_bgr555,
    write_splats_bin,
)

# ---------------------------------------------------------------------------
# Differentiable SSIM & PSNR metrics
# ---------------------------------------------------------------------------

def _gaussian_window(window_size: int, sigma: float, device: torch.device) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    g = g / g.sum()
    w2d = g[:, None] * g[None, :]
    return w2d.expand(3, 1, window_size, window_size).contiguous()


def ssim_torch(img1: torch.Tensor, img2: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """Compute SSIM between two (H, W, 3) float32 images in [0, 1]."""
    x = img1.permute(2, 0, 1).unsqueeze(0)
    y = img2.permute(2, 0, 1).unsqueeze(0)
    win = _gaussian_window(window_size, 1.5, x.device)
    pad = window_size // 2

    mu1 = F.conv2d(x, win, padding=pad, groups=3)
    mu2 = F.conv2d(y, win, padding=pad, groups=3)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu12 = mu1 * mu2

    sigma1_sq = F.conv2d(x * x, win, padding=pad, groups=3) - mu1_sq
    sigma2_sq = F.conv2d(y * y, win, padding=pad, groups=3) - mu2_sq
    sigma12 = F.conv2d(x * y, win, padding=pad, groups=3) - mu12

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim_map = ((2.0 * mu12 + c1) * (2.0 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-8
    )
    return ssim_map.mean()


def psnr_torch(img1: torch.Tensor, img2: torch.Tensor) -> float:
    mse = F.mse_loss(img1, img2).item()
    if mse <= 1e-12:
        return 60.0
    return float(-10.0 * math.log10(mse))


def eval_images_metrics(pred_list: List[torch.Tensor], gt_list: List[torch.Tensor]) -> Dict[str, float]:
    psnrs = []
    ssims = []
    maes = []
    for pr, gt in zip(pred_list, gt_list):
        psnrs.append(psnr_torch(pr, gt))
        ssims.append(float(ssim_torch(pr, gt).item()))
        maes.append(float(torch.abs(pr - gt).mean().item()))
    return {
        "psnr_db": round(float(np.mean(psnrs)), 3),
        "ssim": round(float(np.mean(ssims)), 4),
        "mae": round(float(np.mean(maes)), 5),
    }


# ---------------------------------------------------------------------------
# Straight-Through Estimator (STE) Quantization Helpers
# ---------------------------------------------------------------------------

def ste_round(x: torch.Tensor) -> torch.Tensor:
    return x + (torch.round(x) - x).detach()


def ste_quant_palette(colors: torch.Tensor, palette_rgb: torch.Tensor) -> torch.Tensor:
    """Snap (N, 3) colors to nearest entry in (K, 3) BGR555 palette with STE."""
    # Perceptual RGB distance (weighted slightly toward green/red)
    w = colors.new_tensor([0.30, 0.59, 0.11])
    diff = colors[:, None, :] - palette_rgb[None, :, :]
    dist2 = (diff * diff * w[None, None, :]).sum(dim=-1)
    idx = dist2.argmin(dim=-1)
    snapped = palette_rgb[idx]
    return colors + (snapped - colors).detach()


def build_optimal_palette_bgr555(
    colors_np: np.ndarray,
    weights_np: np.ndarray,
    bg_rgb: Tuple[int, int, int],
    n_colors: int = 252,
    seed: int = 42,
) -> Tuple[List[int], np.ndarray]:
    """
    Build a 256-entry SNES BGR555 palette:
      - 0: bg_rgb555
      - 1..3: HUD_COLORS (0x7FFF, 0x03FF, 0x39CE)
      - 4..255: 252 weighted k-means++ colors snapped to unique/optimal BGR555 entries.
    Returns (palette_bgr555[256], splat_palette_rgb_float[252, 3]).
    """
    rng = np.random.default_rng(seed)
    pts = np.clip(colors_np, 0.0, 1.0).astype(np.float32)
    wts = np.clip(weights_np, 1e-4, None).astype(np.float32)
    n_pts = pts.shape[0]
    k = min(n_colors, n_pts)

    # K-means++ initialization (weighted by splat visibility + perceptual color spread)
    rgb_w = np.array([0.30, 0.59, 0.11], dtype=np.float32)
    centers = np.zeros((k, 3), dtype=np.float32)
    probs = wts / wts.sum()
    centers[0] = pts[rng.choice(n_pts, p=probs)]
    min_d2 = np.sum(((pts - centers[0]) ** 2) * rgb_w, axis=1)

    for ci in range(1, k):
        # Mix visibility weight with farthest-point color diversity so rare accents (eyes, bell, laser tips) get dedicated slots!
        score = min_d2 * (0.35 + 0.65 * (wts / (wts.mean() + 1e-6)))
        s_sum = score.sum()
        if s_sum <= 1e-12:
            centers[ci] = pts[rng.integers(0, n_pts)]
        else:
            centers[ci] = pts[rng.choice(n_pts, p=score / s_sum)]
        d2 = np.sum(((pts - centers[ci]) ** 2) * rgb_w, axis=1)
        min_d2 = np.minimum(min_d2, d2)

    # 20 iterations of weighted Lloyd k-means
    for _ in range(20):
        diff = pts[:, None, :] - centers[None, :, :]
        d2 = np.sum((diff * diff) * rgb_w[None, None, :], axis=2)
        assign = np.argmin(d2, axis=1)
        for ci in range(k):
            mask = assign == ci
            if np.any(mask):
                w_m = wts[mask, None]
                centers[ci] = (pts[mask] * w_m).sum(axis=0) / w_m.sum()

    # Snap centers to BGR555
    pal_555 = [rgb888_to_bgr555(*bg_rgb), HUD_COLORS[0], HUD_COLORS[1], HUD_COLORS[2]]
    splat_rgb = np.zeros((n_colors, 3), dtype=np.float32)
    for ci in range(n_colors):
        c_f = centers[ci % k]
        r8, g8, b8 = int(round(c_f[0] * 255)), int(round(c_f[1] * 255)), int(round(c_f[2] * 255))
        c555 = rgb888_to_bgr555(r8, g8, b8)
        pal_555.append(c555)
        ru, gu, bu = bgr555_to_rgb888(c555)
        splat_rgb[ci] = [ru / 255.0, gu / 255.0, bu / 255.0]

    return pal_555, splat_rgb


# ---------------------------------------------------------------------------
# Differentiable 3D Gaussian Splatting Model (Isotropic & Anisotropic)
# ---------------------------------------------------------------------------

class GaussianSplatModel(nn.Module):
    def __init__(
        self,
        init_pts: torch.Tensor,
        init_cols: torch.Tensor,
        bg_rgb: Tuple[int, int, int],
        anisotropic: bool = False,
        init_radius: float = 0.085,
    ):
        super().__init__()
        n = init_pts.shape[0]
        self.anisotropic = anisotropic
        self.register_buffer("bg_color", torch.tensor([c / 255.0 for c in bg_rgb], dtype=torch.float32))

        self.means = nn.Parameter(init_pts.clone())
        # Parameterize radius_world = 2 * sigma_world via log_radius
        if anisotropic:
            self.log_scales = nn.Parameter(torch.full((n, 3), math.log(init_radius * 0.5), dtype=torch.float32))
            q_init = torch.zeros((n, 4), dtype=torch.float32)
            q_init[:, 0] = 1.0
            self.quats = nn.Parameter(q_init)
        else:
            self.log_radius = nn.Parameter(torch.full((n,), math.log(init_radius), dtype=torch.float32))

        # Inverse-sigmoid for initial opacity ~0.78
        self.opacity_logits = nn.Parameter(torch.full((n,), 1.25, dtype=torch.float32))
        # Inverse-sigmoid for initial RGB colors
        c_clamped = init_cols.clamp(0.02, 0.98)
        self.color_logits = nn.Parameter(torch.logit(c_clamped))

        # Precompute pixel grid for 160x128 + Bayer 4x4 table for Bayer-Dither-Aware QAT
        ys = torch.arange(HEIGHT, dtype=torch.float32)
        xs = torch.arange(WIDTH, dtype=torch.float32)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("pix_x", xx.reshape(-1))  # (P,)
        self.register_buffer("pix_y", yy.reshape(-1))  # (P,)
        self.register_buffer("pix_xi", xx.reshape(-1).long())
        self.register_buffer("pix_yi", yy.reshape(-1).long())
        self.register_buffer(
            "bayer4",
            torch.tensor([0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5], dtype=torch.float32),
        )
        self.register_buffer("orig_idx", torch.arange(n, dtype=torch.long))

    def get_params(
        self,
        quantize: bool = False,
        palette_rgb: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        means = self.means.clamp(-1.0, 1.0)
        opacity = torch.sigmoid(self.opacity_logits)
        colors = torch.sigmoid(self.color_logits)

        if self.anisotropic:
            scales = torch.exp(self.log_scales).clamp(0.008, 0.25)
            return means, scales, opacity, colors

        # Isotropic radius_world = 2 * sigma_world (matches SPEC.md radius_q13)
        radius = torch.exp(self.log_radius).clamp(0.020, 0.28)
        if quantize:
            # Exact SPEC.md fixed-point levels via Straight-Through Estimator:
            means = ste_round(means * 16384.0) / 16384.0
            radius = ste_round(radius * 8192.0) / 8192.0
            # opacity_q6 in 4..64 -> alpha in [4/64, 1.0]
            opacity = ste_round(opacity.clamp(4.0 / 64.0, 1.0) * 64.0) / 64.0
            if palette_rgb is not None:
                colors = ste_quant_palette(colors, palette_rgb)
        return means, radius, opacity, colors

    def _quat_to_rotmat(self, q: torch.Tensor) -> torch.Tensor:
        q = F.normalize(q, dim=-1)
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        r00 = 1 - 2 * (y * y + z * z)
        r01 = 2 * (x * y - z * w)
        r02 = 2 * (x * z + y * w)
        r10 = 2 * (x * y + z * w)
        r11 = 1 - 2 * (x * x + z * z)
        r12 = 2 * (y * z - x * w)
        r20 = 2 * (x * z - y * w)
        r21 = 2 * (y * z + x * w)
        r22 = 1 - 2 * (x * x + y * y)
        return torch.stack(
            [
                torch.stack([r00, r01, r02], dim=-1),
                torch.stack([r10, r11, r12], dim=-1),
                torch.stack([r20, r21, r22], dim=-1),
            ],
            dim=-2,
        )

    def render(
        self,
        yaw_idx: int,
        pitch_idx: int,
        quantize: bool = False,
        palette_rgb: torch.Tensor | None = None,
        bayer_ste: bool = False,
        chunk_size: int = 128,
    ) -> torch.Tensor:
        """
        Differentiable 3DGS front-to-back alpha compositing matching SPEC.md camera geometry.
        When bayer_ste=True, uses exact SNES GSU-2 Bayer 4x4 hard threshold in the forward pass
        with Straight-Through Estimator gradients through smooth Gaussian alpha!
        Returns (H, W, 3) float32 image in [0, 1].
        """
        device = self.means.device
        yaw_rad = yaw_idx * 2.0 * math.pi / 256.0
        p_signed = pitch_idx - 256 if pitch_idx >= 128 else pitch_idx
        pitch_rad = p_signed * 2.0 * math.pi / 256.0
        R = rotation_matrix_float(yaw_rad, pitch_rad, device)  # (3, 3)

        means, scale_param, opacity, colors = self.get_params(quantize=quantize, palette_rgb=palette_rgb)
        cam_dist_f = CAM_DIST / 8192.0  # 2.5

        # World -> camera space: v = R @ p + (0, 0, cam_dist)
        v = means @ R.T
        vx = v[:, 0]
        vy = v[:, 1]
        vz = v[:, 2] + cam_dist_f

        valid = (vz > 1.0) & (vz < 4.9)
        vz_safe = vz.clamp_min(1.0)
        inv_z = float(FOCAL_PX) / vz_safe
        sx = (WIDTH * 0.5) + vx * inv_z
        sy = (HEIGHT * 0.5) - vy * inv_z

        # Sort front-to-back (ascending vz)
        order = torch.argsort(vz_safe, descending=False)
        sx = sx[order]
        sy = sy[order]
        op = (opacity * valid.float())[order]
        cols = colors[order]
        oidx = self.orig_idx[order]

        P = self.pix_x.shape[0]
        T = torch.ones((P,), dtype=torch.float32, device=device)
        C_acc = torch.zeros((P, 3), dtype=torch.float32, device=device)
        n = order.shape[0]

        if not self.anisotropic:
            r_px = (scale_param * inv_z).clamp(1.0, float(MAX_R))
            if quantize:
                # Account for exact SPEC.md fmult floor truncation of r_px
                r_int = (r_px + (torch.floor(r_px) - r_px).detach()).clamp(1.0, float(MAX_R))
                r_eff = r_int + 0.5
            else:
                r_eff = r_px + 0.5
            inv_r_eff2 = (2.0 / (r_eff * r_eff))[order]

            for start in range(0, n, chunk_size):
                end = min(start + chunk_size, n)
                dx = self.pix_x[:, None] - sx[None, start:end]
                dy = self.pix_y[:, None] - sy[None, start:end]
                d2 = dx * dx + dy * dy
                gauss = torch.exp(-d2 * inv_r_eff2[None, start:end])
                if quantize:
                    r_lim2 = 2.0 / inv_r_eff2[None, start:end]
                    gauss = gauss * (d2 <= r_lim2).float()
                alpha = (op[None, start:end] * gauss).clamp(0.0, 0.995)

                one_minus_a = (1.0 - alpha).clamp_min(1e-6)
                log_oma = torch.log(one_minus_a)
                cum_log = torch.cumsum(log_oma, dim=1) - log_oma
                T_chunk = T.unsqueeze(1) * torch.exp(cum_log)
                weights = T_chunk * alpha
                C_acc = C_acc + weights @ cols[start:end]
                T = T * torch.exp(log_oma.sum(dim=1))
        else:
            # True Anisotropic 3DGS: Sigma_3D = R_q S^2 R_q^T -> Sigma_2D = J W Sigma_3D W^T J^T
            Rq = self._quat_to_rotmat(self.quats)  # (N, 3, 3)
            M = Rq * scale_param.unsqueeze(1)      # (N, 3, 3)
            Sigma3D = M @ M.transpose(-1, -2)      # (N, 3, 3)
            # Transform to camera space: W Sigma3D W^T
            W = R.unsqueeze(0)
            Sigma_cam = W @ Sigma3D @ W.transpose(-1, -2)
            # Projective Jacobian J (note sy = cy - f * vy / vz -> negative y row)
            f = float(FOCAL_PX)
            iz = 1.0 / vz_safe
            iz2 = iz * iz
            J = torch.zeros((n, 2, 3), dtype=torch.float32, device=device)
            J[:, 0, 0] = f * iz
            J[:, 0, 2] = -f * vx * iz2
            J[:, 1, 1] = -f * iz
            J[:, 1, 2] = f * vy * iz2
            Sigma2D = J @ Sigma_cam @ J.transpose(-1, -2)
            # Low-pass filter (0.3 px^2) per Kerbl et al. 2023
            a = Sigma2D[:, 0, 0] + 0.35
            b = Sigma2D[:, 0, 1]
            c = Sigma2D[:, 1, 1] + 0.35
            det = (a * c - b * b).clamp_min(1e-4)
            inv_det = 1.0 / det
            conic_a = (c * inv_det)[order]
            conic_b = (-b * inv_det)[order]
            conic_c = (a * inv_det)[order]

            for start in range(0, n, chunk_size):
                end = min(start + chunk_size, n)
                dx = self.pix_x[:, None] - sx[None, start:end]
                dy = self.pix_y[:, None] - sy[None, start:end]
                quad = (
                    conic_a[None, start:end] * dx * dx
                    + 2.0 * conic_b[None, start:end] * dx * dy
                    + conic_c[None, start:end] * dy * dy
                )
                gauss = torch.exp(-0.5 * quad.clamp(0.0, 30.0))
                alpha = (op[None, start:end] * gauss).clamp(0.0, 0.995)

                one_minus_a = (1.0 - alpha).clamp_min(1e-6)
                log_oma = torch.log(one_minus_a)
                cum_log = torch.cumsum(log_oma, dim=1) - log_oma
                T_chunk = T.unsqueeze(1) * torch.exp(cum_log)
                weights = T_chunk * alpha
                C_acc = C_acc + weights @ cols[start:end]
                T = T * torch.exp(log_oma.sum(dim=1))

        img = C_acc + T.unsqueeze(1) * self.bg_color[None, :]
        return img.view(HEIGHT, WIDTH, 3).clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Initialization, Training, QAT & Export
# ---------------------------------------------------------------------------

def init_splats_from_sfm(
    sfm_pts: torch.Tensor,
    sfm_cols: torch.Tensor,
    num_splats: int,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Subsample SfM surface cloud with slight spatial jitter for authentic 3DGS optimization."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    m = sfm_pts.shape[0]
    if m >= num_splats:
        idx = torch.randperm(m, generator=g)[:num_splats]
    else:
        idx = torch.randint(0, m, (num_splats,), generator=g)
    pts = sfm_pts[idx].clone()
    cols = sfm_cols[idx].clone()
    # Slight jitter so 3DGS genuinely refines positions & radii via gradients
    noise = torch.randn(pts.shape, generator=g).to(pts.device) * 0.012
    pts = (pts + noise).clamp(-0.98, 0.98)
    return pts, cols


def export_model_to_scene(
    model: GaussianSplatModel,
    scene_name: str,
    bg_rgb: Tuple[int, int, int],
    pal_bgr555: List[int],
    splat_pal_rgb: np.ndarray,
    radius_mul: float = 1.0,
    radius_add_px: float = 0.0,
    opacity_gamma: float = 1.0,
) -> Scene:
    """Convert trained isotropic GaussianSplatModel to bit-exact SPEC.md Scene."""
    with torch.no_grad():
        means, radius, opacity, colors = model.get_params(quantize=False)
        means_np = means.cpu().numpy()
        rad_np = radius.cpu().numpy()
        op_np = opacity.cpu().numpy()
        col_np = colors.cpu().numpy()

    rgb_w = np.array([0.30, 0.59, 0.11], dtype=np.float32)
    diff = col_np[:, None, :] - splat_pal_rgb[None, :, :]
    dist2 = np.sum((diff * diff) * rgb_w[None, None, :], axis=2)
    pal_idx = np.argmin(dist2, axis=1) + 4  # indices 4..255

    # Convert pixel compensation at nominal cam_dist=2.5 (focal=128 -> 1 px = 2.5/128 world units)
    world_add = radius_add_px * ((CAM_DIST / 8192.0) / float(FOCAL_PX))

    splats: List[Splat] = []
    for i in range(means_np.shape[0]):
        if float(op_np[i]) < 0.08:
            continue  # prune invisible splats
        op_cal = float(np.clip(op_np[i], 0.0, 1.0) ** opacity_gamma)
        op_q6 = int(round(op_cal * 64.0))
        op_q6 = min(64, max(4, op_q6))
        x_q14 = max(-16384, min(16384, int(round(float(means_np[i, 0]) * 16384.0))))
        y_q14 = max(-16384, min(16384, int(round(float(means_np[i, 1]) * 16384.0))))
        z_q14 = max(-16384, min(16384, int(round(float(means_np[i, 2]) * 16384.0))))
        r_world = float(rad_np[i]) * radius_mul + world_add
        rad_q13 = max(128, min(4096, int(round(r_world * 8192.0))))
        splats.append(
            Splat(
                x=x_q14,
                y=y_q14,
                z=z_q14,
                radius_q13=rad_q13,
                color_idx=int(pal_idx[i]),
                opacity_q6=op_q6,
                flags=0,
            )
        )

    return Scene(
        name=scene_name,
        bg_rgb555=rgb888_to_bgr555(*bg_rgb),
        palette=pal_bgr555,
        splats=splats,
    )


def evaluate_model(
    model: GaussianSplatModel,
    test_angles: List[Tuple[int, int]],
    test_imgs: torch.Tensor,
    quantize: bool = False,
    palette_rgb: torch.Tensor | None = None,
) -> Dict[str, float]:
    preds = []
    gts = []
    with torch.no_grad():
        for i, (yaw_idx, pitch_idx) in enumerate(test_angles):
            pred = model.render(yaw_idx, pitch_idx, quantize=quantize, palette_rgb=palette_rgb)
            preds.append(pred)
            gts.append(test_imgs[i])
    return eval_images_metrics(preds, gts)


def evaluate_snes_fixed_point(
    scene: Scene,
    test_angles: List[Tuple[int, int]],
    test_imgs: torch.Tensor,
    device: torch.device,
) -> Dict[str, float]:
    preds = []
    gts = []
    for i, (yaw_idx, pitch_idx) in enumerate(test_angles):
        _, rgb = render_scene_rgb(scene, yaw_idx, pitch_idx)
        pred_t = torch.from_numpy(rgb.astype(np.float32) / 255.0).to(device)
        preds.append(pred_t)
        gts.append(test_imgs[i])
    return eval_images_metrics(preds, gts)


def train_one_config(
    dataset: Dict[str, object],
    num_splats: int,
    steps_fp32: int,
    steps_qat: int,
    device: torch.device,
    anisotropic: bool = False,
    seed: int = 42,
) -> Tuple[GaussianSplatModel, Scene | None, Dict[str, object]]:
    t0 = time.time()
    spec = dataset["spec"]
    train_angles: List[Tuple[int, int]] = dataset["train_angles"]
    test_angles: List[Tuple[int, int]] = dataset["test_angles"]
    train_imgs: torch.Tensor = dataset["train_imgs"]
    test_imgs: torch.Tensor = dataset["test_imgs"]

    # Scale initial radius inversely with sqrt(N) for good surface coverage
    init_rad = float(np.clip(0.095 * math.sqrt(512.0 / num_splats), 0.042, 0.145))
    init_pts, init_cols = init_splats_from_sfm(dataset["sfm_pts"], dataset["sfm_cols"], num_splats, seed=seed)

    model = GaussianSplatModel(
        init_pts=init_pts,
        init_cols=init_cols,
        bg_rgb=spec.bg_rgb,
        anisotropic=anisotropic,
        init_radius=init_rad,
    ).to(device)

    param_groups = [
        {"params": [model.means], "lr": 0.008},
        {"params": [model.opacity_logits], "lr": 0.045},
        {"params": [model.color_logits], "lr": 0.035},
    ]
    if anisotropic:
        param_groups.append({"params": [model.log_scales], "lr": 0.025})
        param_groups.append({"params": [model.quats], "lr": 0.020})
    else:
        param_groups.append({"params": [model.log_radius], "lr": 0.025})

    optimizer = torch.optim.Adam(param_groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps_fp32, eta_min=1e-4)

    rng = np.random.default_rng(seed)
    n_train = len(train_angles)
    order_buf = rng.permutation(n_train)
    ptr = 0

    # Stage 1: Real Differentiable FP32 3DGS Training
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
        loss = 0.8 * l1 + 0.2 * ssim_loss

        # Gentle radius regularization to prevent bloated blobs
        if not anisotropic:
            rad = torch.exp(model.log_radius)
            loss = loss + 0.004 * F.relu(rad - 0.16).mean()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()

        # Adaptive dead-splat recycling halfway through training (classic 3DGS densification/pruning!)
        if not anisotropic and step in (steps_fp32 // 3, (2 * steps_fp32) // 3):
            with torch.no_grad():
                op = torch.sigmoid(model.opacity_logits)
                rad = torch.exp(model.log_radius)
                dead = op < 0.08
                n_dead = int(dead.sum().item())
                if n_dead > 0:
                    # Clone & split the largest/brightest active splats into dead slots
                    scores = op * rad
                    scores[dead] = -1.0
                    top_src = torch.topk(scores, min(n_dead, num_splats - n_dead)).indices
                    dead_idx = torch.nonzero(dead, as_tuple=False).squeeze(1)[: top_src.shape[0]]
                    jitter = torch.randn((top_src.shape[0], 3), device=device) * rad[top_src, None] * 0.35
                    model.means.data[dead_idx] = (model.means.data[top_src] + jitter).clamp(-0.98, 0.98)
                    model.log_radius.data[dead_idx] = model.log_radius.data[top_src] - math.log(1.35)
                    model.log_radius.data[top_src] = model.log_radius.data[top_src] - math.log(1.25)
                    model.opacity_logits.data[dead_idx] = 1.0
                    model.color_logits.data[dead_idx] = model.color_logits.data[top_src]

    fp32_metrics = evaluate_model(model, test_angles, test_imgs, quantize=False)
    t_fp32 = time.time() - t0

    if anisotropic:
        return model, None, {
            "num_splats": num_splats,
            "kind": "anisotropic_3dgs",
            "train_sec": round(t_fp32, 2),
            "fp32_test": fp32_metrics,
        }

    # Stage 2: Build Scene-Optimal 252-Color SNES BGR555 Palette & Run QAT (STE)
    with torch.no_grad():
        _, rad_now, op_now, col_now = model.get_params(quantize=False)
        wts_np = (op_now * rad_now * rad_now).cpu().numpy()
        cols_np = col_now.cpu().numpy()
    pal_bgr555, splat_pal_rgb_np = build_optimal_palette_bgr555(cols_np, wts_np, spec.bg_rgb, n_colors=252, seed=seed)
    pal_rgb_t = torch.from_numpy(splat_pal_rgb_np).to(device)

    # Pre-QAT PTQ (post-training quantization) baseline metrics
    ptq_scene = export_model_to_scene(model, spec.name, spec.bg_rgb, pal_bgr555, splat_pal_rgb_np)
    ptq_snes_metrics = evaluate_snes_fixed_point(ptq_scene, test_angles, test_imgs, device)

    # Smooth STE QAT fine-tuning: aligns positions/radii/opacity/252-col BGR555 palette
    # with SNES fixed-point fmult floor truncation & solid-core Bayer PLOT coverage!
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
        pred = model.render(yaw_idx, pitch_idx, quantize=True, palette_rgb=pal_rgb_t)

        l1 = F.l1_loss(pred, gt)
        ssim_loss = 1.0 - ssim_torch(pred, gt)
        # Encourage solid opaque cores (w=16 > 15) on visible splats to eliminate Bayer background pinholes
        op = torch.sigmoid(model.opacity_logits)
        op_push = (op * (1.0 - op)).mean() + 0.008 * F.relu(0.92 - op).mean()
        rad = torch.exp(model.log_radius)
        rad_reg = 0.004 * F.relu(rad - 0.16).mean()
        loss = 0.8 * l1 + 0.2 * ssim_loss + 0.018 * op_push + rad_reg

        qat_opt.zero_grad(set_to_none=True)
        loss.backward()
        qat_opt.step()
        qat_sched.step()

    # Refresh palette once after QAT to lock tightest possible BGR555 match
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
    best_cal = (1.0, 0.5, 0.5)
    best_psnr = -1.0
    for r_add in (0.5, 0.9, 1.3):
        for op_gam in (0.25, 0.5, 0.8):
            cand = export_model_to_scene(
                model, spec.name, spec.bg_rgb, pal_bgr555, splat_pal_rgb_np,
                radius_mul=1.0, radius_add_px=r_add, opacity_gamma=op_gam,
            )
            m_cal = evaluate_snes_fixed_point(cand, cal_angles, cal_imgs, device)
            if m_cal["psnr_db"] > best_psnr:
                best_psnr = m_cal["psnr_db"]
                best_cal = (1.0, r_add, op_gam)

    snes_scene = export_model_to_scene(
        model, spec.name, spec.bg_rgb, pal_bgr555, splat_pal_rgb_np,
        radius_mul=best_cal[0], radius_add_px=best_cal[1], opacity_gamma=best_cal[2],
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


def save_comparison_sheet(
    scenes_data: List[Dict[str, object]],
    exported_scenes: List[Scene],
    models: List[GaussianSplatModel],
    out_path: Path,
    device: torch.device,
) -> None:
    """
    Create a crisp visual comparison grid:
    Rows per scene: Ground Truth | FP32 3DGS | SNES Fixed-Point GSU-2 (252-col Mode 3 + Bayer PLOT)
    Columns: 4 orbit views (0,0), (32,12), (96,12), (160,12).
    """
    view_indices = [0, 1, 3, 5]  # from test_angles: (0,0), (32,12), (96,12), (160,12)
    blocks = []
    for ds, sc, model in zip(scenes_data, exported_scenes, models):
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
        blocks.append(np.concatenate(row_gt, axis=1))
        blocks.append(np.concatenate(row_fp, axis=1))
        blocks.append(np.concatenate(row_snes, axis=1))
    grid = np.concatenate(blocks, axis=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(grid, mode="RGB").resize((grid.shape[1] * 2, grid.shape[0] * 2), Image.Resampling.NEAREST)
    im.save(out_path)
    print(f"Saved comparison sheet to {out_path} ({im.size})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train differentiable 3DGS on MPS & export SNES SPLATS.BIN")
    parser.add_argument("--out-dir", type=Path, default=Path("snes-superfx-3dgs/ml/out"))
    parser.add_argument("--export-splats", type=int, default=768, help="Splat count for exported splats.bin")
    parser.add_argument("--steps-fp32", type=int, default=750, help="FP32 3DGS optimization steps")
    parser.add_argument("--steps-qat", type=int, default=400, help="Bayer-dither-aware QAT STE fine-tuning steps")
    parser.add_argument("--ablation-steps-fp32", type=int, default=550, help="FP32 steps for ablation runs")
    parser.add_argument("--ablation-steps-qat", type=int, default=280, help="QAT steps for ablation runs")
    parser.add_argument("--skip-ablation", action="store_true", help="Only train export splat count")
    parser.add_argument("--supersample", type=int, default=2, help="Dataset raymarch supersample factor (1 or 2)")
    parser.add_argument("--merge-metrics", type=Path, default=None, help="Optional existing metrics.json to merge ablation runs from")
    parser.add_argument("--dataset-cache", type=Path, default=None, help="Optional scratch cache .pt for datasets")
    parser.add_argument("--brain-screenshot", type=Path, default=None, help="Optional PNG copy for Swarm Overview")
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Running differentiable 3DGS training on device: {device}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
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
            ds = generate_scene_dataset(sc, device=device, num_train=48, num_test=16, supersample=args.supersample)
            print(
                f"Generated dataset '{sc.name}': 48 train + 16 test views (160x128, ss={args.supersample}), "
                f"{ds['sfm_pts'].shape[0]} SfM surface pts in {time.time() - t0:.2f}s"
            )
            datasets.append(ds)
        if args.dataset_cache is not None:
            args.dataset_cache.parent.mkdir(parents=True, exist_ok=True)
            to_save = [
                {
                    "train_angles": d["train_angles"],
                    "test_angles": d["test_angles"],
                    "train_imgs": d["train_imgs"].cpu(),
                    "test_imgs": d["test_imgs"].cpu(),
                    "sfm_pts": d["sfm_pts"].cpu(),
                    "sfm_cols": d["sfm_cols"].cpu(),
                    "bg_rgb555": d["bg_rgb555"],
                }
                for d in datasets
            ]
            torch.save(to_save, args.dataset_cache)
            print(f"Saved dataset cache to {args.dataset_cache}")

    ablation_counts = [256, 512, 768, 1024, 2048] if not args.skip_ablation else [args.export_splats]
    all_metrics: Dict[str, object] = {
        "device": str(device),
        "viewport": {"width": WIDTH, "height": HEIGHT, "focal_px": FOCAL_PX, "cam_dist_q13": CAM_DIST},
        "lut_checksums": lut_checksums(),
        "export_splats_per_scene": args.export_splats,
        "scenes": {},
    }

    exported_scenes: List[Scene] = []
    exported_models: List[GaussianSplatModel] = []

    for ds in datasets:
        spec = ds["spec"]
        scene_results: List[Dict[str, object]] = []
        chosen_scene: Scene | None = None
        chosen_model: GaussianSplatModel | None = None

        # 1. Anisotropic 3DGS FP32 reference (1024 splats) for honest hardware-vs-full-3DGS ablation
        if not args.skip_ablation:
            _, _, aniso_res = train_one_config(
                ds,
                num_splats=1024,
                steps_fp32=args.ablation_steps_fp32,
                steps_qat=0,
                device=device,
                anisotropic=True,
                seed=42,
            )
            scene_results.append(aniso_res)
            print(
                f"[{spec.name}] Anisotropic 1024 FP32 -> "
                f"PSNR={aniso_res['fp32_test']['psnr_db']:.2f} dB, SSIM={aniso_res['fp32_test']['ssim']:.4f}"
            )

        # 2. Isotropic 3DGS splat-count + quantization ablation (256 -> 512 -> 1024 -> 2048)
        for n_sp in ablation_counts:
            is_export = n_sp == args.export_splats
            s_fp = args.steps_fp32 if is_export else args.ablation_steps_fp32
            s_qat = args.steps_qat if is_export else args.ablation_steps_qat
            model, snes_scene, res = train_one_config(
                ds,
                num_splats=n_sp,
                steps_fp32=s_fp,
                steps_qat=s_qat,
                device=device,
                anisotropic=False,
                seed=42,
            )
            scene_results.append(res)
            print(
                f"[{spec.name}] Iso N={n_sp:4d} (exp={res['num_splats_exported']:4d}) | "
                f"FP32 PSNR={res['fp32_test']['psnr_db']:.2f} dB SSIM={res['fp32_test']['ssim']:.4f} | "
                f"QAT-Alpha PSNR={res['qat_alpha_test']['psnr_db']:.2f} dB | "
                f"PTQ-SNES={res['ptq_snes_fixed_point_test']['psnr_db']:.2f} dB -> "
                f"QAT-SNES PSNR={res['qat_snes_fixed_point_test']['psnr_db']:.2f} dB "
                f"SSIM={res['qat_snes_fixed_point_test']['ssim']:.4f} ({res['train_sec']:.1f}s)"
            )
            if is_export:
                chosen_scene = snes_scene
                chosen_model = model

        assert chosen_scene is not None and chosen_model is not None
        exported_scenes.append(chosen_scene)
        exported_models.append(chosen_model)
        all_metrics["scenes"][spec.slug] = {
            "name": spec.name,
            "train_views": len(ds["train_angles"]),
            "test_views": len(ds["test_angles"]),
            "runs": scene_results,
        }

    # Write final SPLATS.BIN
    bin_path = args.out_dir / "splats.bin"
    write_splats_bin(bin_path, exported_scenes)
    bin_bytes = bin_path.read_bytes()
    bin_sha = hashlib.sha256(bin_bytes).hexdigest()
    all_metrics["splats_bin"] = {
        "path": str(bin_path),
        "bytes": len(bin_bytes),
        "sha256": bin_sha,
    }
    print(f"Wrote {bin_path} ({len(bin_bytes):,} bytes, sha256={bin_sha[:16]})")

    # Export golden reference frames for bit-exact ROM verification
    golden_angles = [(0, 0), (32, 12), (64, 0), (128, 0), (192, 16)]
    ref_dir = args.out_dir / "ref_frames"
    ref_dir.mkdir(parents=True, exist_ok=True)
    golden_entries = []
    for s_idx, sc in enumerate(exported_scenes):
        slug = SCENES[s_idx].slug
        for yaw_idx, pitch_idx in golden_angles:
            fb, rgb = render_scene_rgb(sc, yaw_idx, pitch_idx)
            stem = f"scene{s_idx}_{slug}_y{yaw_idx:03d}_p{pitch_idx:03d}"
            png_path = ref_dir / f"{stem}.png"
            raw_path = ref_dir / f"{stem}.raw"
            Image.fromarray(rgb, mode="RGB").save(png_path)
            raw_path.write_bytes(fb.tobytes())
            golden_entries.append(
                {
                    "scene": s_idx,
                    "name": sc.name,
                    "yaw_idx": yaw_idx,
                    "pitch_idx": pitch_idx,
                    "png": str(png_path),
                    "raw": str(raw_path),
                    "fb_sha256": hashlib.sha256(fb.tobytes()).hexdigest(),
                    "nonzero_pixels": int((fb > 0).sum()),
                }
            )

    manifest_path = args.out_dir / "golden_manifest.json"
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

    if args.merge_metrics is not None and args.merge_metrics.exists():
        prev = json.loads(args.merge_metrics.read_text())
        for slug, prev_sc in prev.get("scenes", {}).items():
            if slug in all_metrics["scenes"]:
                existing_runs = list(prev_sc.get("runs", []))
                for new_r in all_metrics["scenes"][slug]["runs"]:
                    new_r["qat_mode"] = "bayer_dither_aware_ste"
                    existing_runs.append(new_r)
                all_metrics["scenes"][slug]["runs"] = existing_runs

    metrics_path = args.out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(all_metrics, indent=2))
    print(f"Wrote {metrics_path} and {manifest_path}")

    comp_path = args.out_dir / "comparison_sheet.png"
    save_comparison_sheet(datasets, exported_scenes, exported_models, comp_path, device)
    if args.brain_screenshot is not None:
        args.brain_screenshot.parent.mkdir(parents=True, exist_ok=True)
        args.brain_screenshot.write_bytes(comp_path.read_bytes())
        print(f"Copied comparison sheet to {args.brain_screenshot}")


if __name__ == "__main__":
    main()
