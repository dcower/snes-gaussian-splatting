"""
Multi-view 3D scene dataset generator for SUPER FX^2: 2026 RELICS
(SNES SuperFX 3D Gaussian Splatting).

Renders two unmistakable, sculptural 2024-2026 3D specimens from 64 orbit
camera views (48 train + 16 held-out test) via vectorized PyTorch SDF
raymarching, matching SPEC.md v1 camera geometry:
  - 160x128 resolution, focal_px = 128, cam_dist = 2.5
  - Camera space: v = R @ p_world + (0, 0, +2.5), R = Rx(pitch) @ Ry(yaw)
  - Parallel multi-core CPU rendering (~35s/scene, immune to GPU contention)
  - Also extracts multi-view 3D surface point clouds + colors for SfM-like init.

Specimens:
  0: "VISION PRO" - Apple Vision Pro spatial headset: curved obsidian front
                    glass visor with iridescent cyan/violet EyeSight shimmer,
                    sculpted nose-bridge arch, brushed silver aluminum chassis
                    & Digital Crown, soft-grey light-seal cushion, white audio
                    straps with coral tabs, and ribbed heather-grey & warm
                    coral-orange Solo Knit Band wrapping around the back.
  1: "ICED BOBA"  - Layered iced matcha & milk tea boba cup with dark glossy
                    tapioca pearls, brown-sugar caramel swirl, creamy oat milk,
                    vibrant matcha layer, frosted dome lid & chunky pink straw.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image

from ref_render import CAM_DIST, FOCAL_PX, HEIGHT, WIDTH, rgb888_to_bgr555


# ---------------------------------------------------------------------------
# SDF primitives (vectorized PyTorch, shape (..., 3) -> (...))
# ---------------------------------------------------------------------------

def sd_sphere(p: torch.Tensor, c: Tuple[float, float, float], r: float) -> torch.Tensor:
    q = p - p.new_tensor(c)
    return torch.linalg.norm(q, dim=-1) - r


def sd_ellipsoid(p: torch.Tensor, c: Tuple[float, float, float], r: Tuple[float, float, float]) -> torch.Tensor:
    q = p - p.new_tensor(c)
    rv = p.new_tensor(r)
    k0 = torch.linalg.norm(q / rv, dim=-1)
    k1 = torch.linalg.norm(q / (rv * rv), dim=-1).clamp_min(1e-6)
    return k0 * (k0 - 1.0) / k1


def sd_capsule(
    p: torch.Tensor,
    a: Tuple[float, float, float],
    b: Tuple[float, float, float],
    ra: float,
    rb: float | None = None,
) -> torch.Tensor:
    av = p.new_tensor(a)
    bv = p.new_tensor(b)
    pa = p - av
    ba = bv - av
    ba_dot = (ba * ba).sum().clamp_min(1e-8)
    h = ((pa * ba).sum(dim=-1) / ba_dot).clamp(0.0, 1.0)
    dist = torch.linalg.norm(pa - ba * h.unsqueeze(-1), dim=-1)
    rad = ra if rb is None else (ra + (rb - ra) * h)
    return dist - rad


def sd_cylinder_y(p: torch.Tensor, c: Tuple[float, float, float], r: float, half_h: float) -> torch.Tensor:
    q = p - p.new_tensor(c)
    dxz = torch.sqrt(q[..., 0] ** 2 + q[..., 2] ** 2 + 1e-12) - r
    dy = torch.abs(q[..., 1]) - half_h
    return torch.minimum(torch.maximum(dxz, dy), torch.zeros_like(dxz)) + torch.sqrt(
        torch.clamp(dxz, min=0.0) ** 2 + torch.clamp(dy, min=0.0) ** 2 + 1e-12
    )


def sd_capped_cone_y(p: torch.Tensor, y0: float, y1: float, r0: float, r1: float) -> torch.Tensor:
    """Frustum / tapered cup along Y from y0 (radius r0) to y1 (radius r1)."""
    q_r = torch.sqrt(p[..., 0] ** 2 + p[..., 2] ** 2 + 1e-12)
    h = (y1 - y0) * 0.5
    ym = (y0 + y1) * 0.5
    py = p[..., 1] - ym
    k1r, k1y = r1, h
    k2r, k2y = r1 - r0, 2.0 * h
    ca_r = q_r - torch.minimum(q_r, torch.where(py < 0.0, p.new_tensor(r0), p.new_tensor(r1)))
    ca_y = torch.abs(py) - h
    t = torch.clamp(((k1r - q_r) * k2r + (k1y - py) * k2y) / (k2r * k2r + k2y * k2y), 0.0, 1.0)
    cb_r = q_r - k1r + k2r * t
    cb_y = py - k1y + k2y * t
    s = torch.where((cb_r < 0.0) & (ca_y < 0.0), p.new_tensor(-1.0), p.new_tensor(1.0))
    return s * torch.sqrt(torch.minimum(ca_r * ca_r + ca_y * ca_y, cb_r * cb_r + cb_y * cb_y) + 1e-12)


def sd_torus_y(p: torch.Tensor, c: Tuple[float, float, float], R: float, r: float) -> torch.Tensor:
    q = p - p.new_tensor(c)
    xz = torch.sqrt(q[..., 0] ** 2 + q[..., 2] ** 2 + 1e-12) - R
    return torch.sqrt(xz * xz + q[..., 1] ** 2 + 1e-12) - r


def sd_box(p: torch.Tensor, c: Tuple[float, float, float], b: Tuple[float, float, float]) -> torch.Tensor:
    q = torch.abs(p - p.new_tensor(c)) - p.new_tensor(b)
    return torch.linalg.norm(torch.clamp(q, min=0.0), dim=-1) + torch.clamp(q.max(dim=-1).values, max=0.0)


def smin(a: torch.Tensor, b: torch.Tensor, k: float) -> torch.Tensor:
    h = torch.clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


def rotate_xz(p: torch.Tensor, angle_rad: float) -> torch.Tensor:
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    x = c * p[..., 0] - s * p[..., 2]
    z = s * p[..., 0] + c * p[..., 2]
    return torch.stack([x, p[..., 1], z], dim=-1)


def rotate_yz(p: torch.Tensor, angle_rad: float) -> torch.Tensor:
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    y = c * p[..., 1] - s * p[..., 2]
    z = s * p[..., 1] + c * p[..., 2]
    return torch.stack([p[..., 0], y, z], dim=-1)


# ---------------------------------------------------------------------------
# Specimen 0: VISION PRO (Sculptural Spatial Computing Headset on CES Plinth)
# ---------------------------------------------------------------------------

def eval_vision_pro(p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns (sdf, base_color [...,3], spec_strength [...]).
    Posed at a sleek ~22 deg showroom 3/4 hero yaw on a museum pedestal stand
    so front, 3/4, side, and back views all look unmistakably like Apple Vision Pro!
    """
    # Rotate headset gently (~22 deg) around Y for an Apple-Store hero angle at yaw=0
    p_rot = rotate_xz(p, 0.38)
    # Slight upward gaze (~5 deg) on pedestal
    p_hs = rotate_yz(p_rot - p.new_tensor([0.0, 0.12, 0.0]), -0.07)

    px = p_hs[..., 0]
    py = p_hs[..., 1]
    pz = p_hs[..., 2]
    ax = torch.abs(px)
    p_sym = torch.stack([ax, py, pz], dim=-1)

    # 1. Sleek dark museum turntable plinth + luminous cyan-violet trim ring + brushed riser
    d_plinth = sd_cylinder_y(p_rot, (0.0, -0.60, 0.04), 0.56, 0.055) - 0.012
    d_plinth_ring = sd_torus_y(p_rot, (0.0, -0.545, 0.04), 0.56, 0.015)
    d_riser = sd_capsule(p_rot, (0.0, -0.54, 0.04), (0.0, -0.10, -0.04), 0.052, 0.036)
    d_cradle = sd_ellipsoid(p_rot, (0.0, -0.10, -0.04), (0.14, 0.035, 0.12))
    d_stand = smin(d_riser, d_cradle, 0.03)

    # Cylindrical coordinates around the headset wrap center (0, 0, +0.20)
    # Front visor faces -Z -> phi = 0 at (x=0, z < 0.20)
    zc = 0.20
    dz_f = zc - pz
    r_cyl = torch.sqrt(px * px + dz_f * dz_f + 1e-12)
    phi = torch.atan2(px, dz_f)  # 0 at dead front, +-pi/2 at left/right sides, +-pi at back
    aphi = torch.abs(phi)

    # Iconic ski-goggle vertical contour with sculpted nose-bridge cutout at phi=0!
    nose_arch = 0.125 * torch.exp(-((phi / 0.24) ** 2))
    # Gentle brow dip at center + rounded outer cheek lobes
    brow_curve = 0.020 * torch.exp(-((phi / 0.30) ** 2))
    y_top = 0.215 - brow_curve - 0.035 * torch.clamp((aphi - 0.65) / 0.45, 0.0, 1.0)
    y_bot = -0.205 + nose_arch + 0.035 * torch.clamp((aphi - 0.65) / 0.45, 0.0, 1.0)
    y_mid = 0.5 * (y_top + y_bot)
    y_half = torch.clamp(0.5 * (y_top - y_bot), min=0.05)

    # Helper: smooth rounded curved shell between [r_in, r_out] and |phi| <= phi_max
    def sd_curved_shell(r_in: float, r_out: float, phi_max: float, y_scale: float, round_r: float) -> torch.Tensor:
        r_mid = 0.5 * (r_in + r_out)
        r_half = 0.5 * (r_out - r_in)
        dr = torch.abs(r_cyl - r_mid) - r_half
        dphi = (aphi - phi_max) * r_mid
        dy = torch.abs(py - y_mid) - (y_half * y_scale)
        # 3D rounded box in (dr, dphi, dy)
        q_pos = torch.sqrt(
            torch.clamp(dr, min=0.0) ** 2
            + torch.clamp(dphi, min=0.0) ** 2
            + torch.clamp(dy, min=0.0) ** 2
            + 1e-12
        )
        q_neg = torch.clamp(torch.maximum(dr, torch.maximum(dphi, dy)), max=0.0)
        return q_pos + q_neg - round_r

    # 2. Curved Glossy Obsidian Front Glass Visor (laminated glass shell at r=0.58..0.64)
    d_glass = sd_curved_shell(r_in=0.585, r_out=0.635, phi_max=0.80, y_scale=0.96, round_r=0.048)

    # 3. Brushed Silver Aluminum Chassis Enclosure (just behind glass, slightly wider/taller bevel)
    d_alum = sd_curved_shell(r_in=0.515, r_out=0.595, phi_max=0.84, y_scale=1.00, round_r=0.045)

    # Digital Crown dial (top-right) & Capture Button (top-left) on upper aluminum rim!
    # At phi = +-0.58, r = 0.56: x = +-0.307, z = 0.20 - 0.468 = -0.268, y = +0.24
    d_crown = sd_cylinder_y(p_hs, (0.31, 0.245, -0.26), 0.046, 0.028) - 0.006
    d_cap_btn = sd_ellipsoid(p_hs, (-0.31, 0.240, -0.26), (0.048, 0.022, 0.028))
    d_alum = torch.minimum(d_alum, torch.minimum(d_crown, d_cap_btn))

    # 4. Sculpted Soft Heather-Grey Light Seal Cushion (behind aluminum, cradling the face)
    d_seal = sd_curved_shell(r_in=0.395, r_out=0.525, phi_max=0.86, y_scale=0.94, round_r=0.042)

    # 5. Clean White Ceramic Audio Straps sweeping cleanly back from both sides of the aluminum frame
    # From side of aluminum (x=+-0.46, y=0.01, z=-0.16) back to (x=+-0.46, y=0.02, z=+0.24)
    d_strap_side = sd_capsule(p_sym, (0.45, 0.01, -0.17), (0.455, 0.02, 0.23), 0.056, 0.052)
    # Flatten straps slightly horizontally so they look sleek & blade-like
    d_strap_pod = sd_ellipsoid(p_sym, (0.465, 0.015, 0.04), (0.042, 0.068, 0.145))
    d_audio_straps = smin(d_strap_side, d_strap_pod, 0.03)

    # Signature warm coral-orange strap release tabs connecting audio straps to Solo Knit Band!
    d_coral_tab = sd_ellipsoid(p_sym, (0.452, 0.02, 0.235), (0.045, 0.062, 0.045))

    # 6. Iconic Ribbed Knit Solo Loop Headband wrapping smoothly around the back (+Z)!
    # Centered at (0, 0.02, +0.20), radius ~0.455, sweeping across the back half (|phi| >= 1.48)
    # In polar angle from +Z (back): phi_back = atan2(px, pz - 0.20), |phi_back| <= 1.62
    dz_b = pz - 0.20
    r_band = torch.sqrt(px * px + dz_b * dz_b + 1e-12)
    phi_back = torch.atan2(px, dz_b)
    aphi_b = torch.abs(phi_back)
    # Wider plush rear pad (half-height 0.14 at back center, tapering to 0.068 at side connectors)
    band_half_h = 0.072 + 0.072 * torch.exp(-((phi_back / 0.85) ** 2))
    dr_b = torch.abs(r_band - 0.455) - 0.032
    dphi_b = (aphi_b - 1.56) * 0.455
    dy_b = torch.abs(py - 0.025) - band_half_h
    d_knit = (
        torch.sqrt(
            torch.clamp(dr_b, min=0.0) ** 2
            + torch.clamp(dphi_b, min=0.0) ** 2
            + torch.clamp(dy_b, min=0.0) ** 2
            + 1e-12
        )
        + torch.clamp(torch.maximum(dr_b, torch.maximum(dphi_b, dy_b)), max=0.0)
        - 0.018
    )

    # Sculpted silver Fit Dial knob on the right rear of the Solo Knit Band
    d_fit_dial = sd_sphere(p_hs, (0.43, 0.025, 0.43), 0.050)

    # ---- Rich PBR-style Material & Vivid Prismatic Holographic EyeSight Glass ----
    # Deep obsidian lens base with sweeping iridescent holographic spectrum:
    # electric cyan -> vivid indigo/violet -> neon magenta -> warm prismatic gold!
    col_obsidian = p.new_tensor([0.04, 0.05, 0.11])
    col_cyan = p.new_tensor([0.06, 0.94, 1.00])
    col_violet = p.new_tensor([0.56, 0.24, 1.00])
    col_magenta = p.new_tensor([1.00, 0.24, 0.76])
    col_gold = p.new_tensor([1.00, 0.80, 0.24])

    # Sweeping holographic thin-film interference phase across curved glass (phi + diagonal y tilt)
    holo_phase = (phi * 1.45 + py * 2.4 + 0.12 * torch.sin(phi * 5.0 - py * 6.0))
    # Smooth 4-stop rainbow prism: cyan (-1.0) -> violet (-0.2) -> magenta (+0.45) -> gold (+1.05)
    t_cv = torch.sigmoid((holo_phase + 0.55) * 4.5)
    t_vm = torch.sigmoid((holo_phase - 0.10) * 4.8)
    t_mg = torch.sigmoid((holo_phase - 0.62) * 5.0)
    prism_col = col_cyan * (1.0 - t_cv.unsqueeze(-1)) + col_violet * t_cv.unsqueeze(-1)
    prism_col = prism_col * (1.0 - t_vm.unsqueeze(-1)) + col_magenta * t_vm.unsqueeze(-1)
    prism_col = prism_col * (1.0 - t_mg.unsqueeze(-1)) + col_gold * t_mg.unsqueeze(-1)

    # Secondary diagonal holographic caustic ribbons + bright luminous EyeSight shimmer
    ribbon1 = torch.exp(-(((py - 0.06 - 0.11 * torch.sin(phi * 2.4 + 0.4)) / 0.11) ** 2))
    ribbon2 = torch.exp(-(((py + 0.07 - 0.09 * torch.cos(phi * 2.8 - 0.5)) / 0.09) ** 2))
    eye_l = torch.exp(-(((phi + 0.29) / 0.24) ** 2 + ((py - 0.01) / 0.12) ** 2))
    eye_r = torch.exp(-(((phi - 0.29) / 0.24) ** 2 + ((py - 0.01) / 0.12) ** 2))
    # Subtle dark obsidian bezel frame right along the outer glass edge so prism POPS!
    inner_lens = torch.sigmoid((0.76 - aphi) * 16.0) * torch.sigmoid((y_half * 0.92 - torch.abs(py - y_mid)) * 28.0)
    holo_intensity = torch.clamp(0.32 + 0.65 * ribbon1 + 0.45 * ribbon2 + 0.35 * (eye_l + eye_r), 0.0, 1.0) * inner_lens

    col_glass = (col_obsidian * (1.0 - 0.85 * holo_intensity.unsqueeze(-1)) + prism_col * (0.95 * holo_intensity.unsqueeze(-1))).clamp(0.0, 1.0)
    # Mark peak holographic ribbon as slightly self-luminous so it stays vibrant at all orbit angles!
    glass_spec = torch.where(holo_intensity > 0.62, torch.full_like(d_glass, 0.99), torch.full_like(d_glass, 0.95))

    # Ribbed Knit Solo Loop Band: iconic heather-grey/cream ribbed weave + warm coral-orange inner trim!
    rib_wave = 0.5 + 0.5 * torch.sin(phi_back * 26.0)
    col_knit_hi = p.new_tensor([0.86, 0.85, 0.83])   # bright cream-grey knit ridge
    col_knit_lo = p.new_tensor([0.62, 0.63, 0.67])   # deeper heather-grey knit valley
    col_coral = p.new_tensor([0.98, 0.42, 0.20])     # Apple Vision Pro signature warm coral-orange!
    col_knit = col_knit_lo * (1.0 - rib_wave.unsqueeze(-1)) + col_knit_hi * rib_wave.unsqueeze(-1)
    # Warm coral-orange top/bottom accent piping + subtle coral inner-face lining!
    edge_trim = torch.sigmoid((torch.abs(py - 0.025) - (band_half_h - 0.018)) * 90.0)
    inner_face = torch.sigmoid((0.448 - r_band) * 70.0)
    coral_w = torch.clamp(0.85 * edge_trim + 0.70 * inner_face, 0.0, 0.95)
    col_knit = col_knit * (1.0 - coral_w.unsqueeze(-1)) + col_coral * coral_w.unsqueeze(-1)

    # Light seal cushion: soft woven dove-grey with subtle depth shading
    seal_tex = 0.03 * torch.sin(phi * 30.0) * torch.cos(py * 30.0)
    col_seal = (p.new_tensor([0.52, 0.55, 0.61]) + seal_tex.unsqueeze(-1)).clamp(0.0, 1.0)

    # Material union
    d = d_glass
    col = col_glass
    spec = glass_spec

    # Plinth cyan-violet ring
    plinth_t = torch.sigmoid(p_rot[..., 0] * 2.5)
    col_ring = col_cyan * (1.0 - plinth_t.unsqueeze(-1)) + col_violet * plinth_t.unsqueeze(-1)

    parts = [
        (d_plinth, p.new_tensor([0.14, 0.18, 0.30]).expand_as(p), 0.30),
        (d_plinth_ring, col_ring, 1.00),
        (d_stand, p.new_tensor([0.74, 0.78, 0.85]).expand_as(p), 0.78),
        (d_alum, p.new_tensor([0.85, 0.88, 0.93]).expand_as(p), 0.85),
        (d_seal, col_seal, 0.16),
        (d_audio_straps, p.new_tensor([0.92, 0.93, 0.95]).expand_as(p), 0.50),
        (d_coral_tab, col_coral.expand_as(p), 0.45),
        (d_knit, col_knit, 0.14),
        (d_fit_dial, p.new_tensor([0.88, 0.90, 0.94]).expand_as(p), 0.85),
    ]
    for dp, cp, sp_val in parts:
        m = dp < d
        d = torch.where(m, dp, d)
        col = torch.where(m.unsqueeze(-1), cp, col)
        spec = torch.where(m, torch.full_like(spec, sp_val), spec)

    return d, col, spec


# ---------------------------------------------------------------------------
# Specimen 1: ICED BOBA (Layered Iced Matcha & Milk Tea Boba Cup + Pearls)
# ---------------------------------------------------------------------------

def eval_iced_boba(p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns (sdf, base_color [...,3], spec_strength [...]).
    Layered iced matcha/oat-milk/caramel boba cup with glossy dark tapioca pearls,
    frosted domed lid, and bright chunky coral-pink boba straw on a museum plinth!
    """
    px = p[..., 0]
    py = p[..., 1]
    pz = p[..., 2]

    d_plinth = sd_cylinder_y(p, (0.0, -0.74, 0.0), 0.44, 0.055) - 0.012
    d_plinth_ring = sd_torus_y(p, (0.0, -0.685, 0.0), 0.44, 0.014)

    d_cup = sd_capped_cone_y(p, -0.67, 0.24, 0.265, 0.365) - 0.012
    d_rim = sd_torus_y(p, (0.0, 0.245, 0.0), 0.375, 0.024)

    d_dome_sph = sd_sphere(p, (0.0, 0.245, 0.0), 0.365)
    d_dome = torch.maximum(d_dome_sph, 0.245 - py)

    d_straw = sd_capsule(p, (-0.06, 0.18, -0.02), (0.14, 0.84, -0.05), 0.056, 0.056)
    d_straw_tip = sd_sphere(p, (0.145, 0.855, -0.052), 0.044)

    d_pearls = torch.full_like(d_cup, 1e3)
    for ring_y, ring_r, count, phase in (
        (-0.57, 0.255, 10, 0.0),
        (-0.44, 0.275, 11, 0.28),
    ):
        for k in range(count):
            ang = phase + k * (2.0 * math.pi / count)
            cx = ring_r * math.cos(ang)
            cz = ring_r * math.sin(ang)
            dp_k = sd_sphere(p, (cx, ring_y, cz), 0.068)
            d_pearls = torch.minimum(d_pearls, dp_k)

    theta = torch.atan2(pz, px)
    wave1 = 0.045 * torch.sin(theta * 3.0 + py * 7.0) + 0.025 * torch.cos(theta * 5.0 - py * 5.0)
    wave2 = 0.035 * torch.sin(theta * 4.0 - py * 6.0)

    col_caramel = p.new_tensor([0.62, 0.30, 0.09])
    col_milk = p.new_tensor([0.97, 0.92, 0.82])
    col_matcha = p.new_tensor([0.28, 0.76, 0.26])
    col_matcha_hi = p.new_tensor([0.52, 0.88, 0.42])

    m_milk = torch.sigmoid((py - (-0.36 + wave1)) * 22.0)
    m_matcha = torch.sigmoid((py - (-0.04 + wave2)) * 24.0)
    drip = torch.sigmoid((torch.sin(theta * 6.0 + py * 10.0) - 0.55) * 14.0) * (1.0 - m_matcha) * m_milk
    col_drink = col_caramel * (1.0 - m_milk.unsqueeze(-1)) + col_milk * m_milk.unsqueeze(-1)
    col_drink = col_drink * (1.0 - 0.55 * drip.unsqueeze(-1)) + col_caramel * (0.55 * drip.unsqueeze(-1))
    col_drink = col_drink * (1.0 - m_matcha.unsqueeze(-1)) + col_matcha * m_matcha.unsqueeze(-1)

    ice_glint = (
        torch.sigmoid((py - 0.06) * 28.0)
        * torch.sigmoid((torch.cos(theta * 4.0 + 0.6) - 0.25) * 12.0)
    )
    col_drink = col_drink * (1.0 - 0.55 * ice_glint.unsqueeze(-1)) + col_matcha_hi * (0.55 * ice_glint.unsqueeze(-1))

    dome_g = torch.clamp((py - 0.24) / 0.35, 0.0, 1.0)
    col_dome = p.new_tensor([0.82, 0.93, 0.86]) * (1.0 - dome_g.unsqueeze(-1)) + p.new_tensor([0.96, 0.99, 1.00]) * dome_g.unsqueeze(-1)

    straw_stripe = torch.sigmoid((torch.sin(py * 42.0 + px * 15.0) - 0.2) * 18.0)
    col_straw = p.new_tensor([1.00, 0.26, 0.50]) * (1.0 - 0.35 * straw_stripe.unsqueeze(-1)) + p.new_tensor([1.00, 0.68, 0.78]) * (0.35 * straw_stripe.unsqueeze(-1))

    d = d_cup
    col = col_drink
    spec = torch.full_like(d, 0.65)

    parts = [
        (d_plinth, p.new_tensor([0.14, 0.19, 0.32]).expand_as(p), 0.30),
        (d_plinth_ring, p.new_tensor([0.98, 0.74, 0.22]).expand_as(p), 1.00),
        (d_pearls, p.new_tensor([0.11, 0.06, 0.04]).expand_as(p), 0.95),
        (d_rim, p.new_tensor([0.94, 0.96, 0.98]).expand_as(p), 0.75),
        (d_dome, col_dome, 0.92),
        (d_straw, col_straw, 0.55),
        (d_straw_tip, p.new_tensor([0.28, 0.05, 0.14]).expand_as(p), 0.10),
    ]
    for dp, cp, sp_val in parts:
        m = dp < d
        d = torch.where(m, dp, d)
        col = torch.where(m.unsqueeze(-1), cp, col)
        spec = torch.where(m, torch.full_like(spec, sp_val), spec)

    return d, col, spec


@dataclass
class SceneSpec:
    name: str
    slug: str
    bg_rgb: Tuple[int, int, int]
    eval_fn: object


SCENES: List[SceneSpec] = [
    SceneSpec(
        name="VISION PRO",
        slug="vision_pro",
        bg_rgb=(12, 18, 34),
        eval_fn=eval_vision_pro,
    ),
    SceneSpec(
        name="ICED BOBA",
        slug="iced_boba",
        bg_rgb=(12, 18, 34),
        eval_fn=eval_iced_boba,
    ),
]


# ---------------------------------------------------------------------------
# Camera math matching SPEC.md v1 (floating-point continuous version)
# ---------------------------------------------------------------------------

def rotation_matrix_float(yaw_rad: float, pitch_rad: float, device: torch.device) -> torch.Tensor:
    """Exact float counterpart of SPEC.md R = Rx(pitch) @ Ry(yaw)."""
    sy, cy = math.sin(yaw_rad), math.cos(yaw_rad)
    sp, cp = math.sin(pitch_rad), math.cos(pitch_rad)
    return torch.tensor(
        [
            [cy, 0.0, sy],
            [sp * sy, cp, -sp * cy],
            [-cp * sy, sp, cp * cy],
        ],
        dtype=torch.float32,
        device=device,
    )


def render_sdf_view(
    scene_spec: SceneSpec,
    yaw_rad: float,
    pitch_rad: float,
    device: torch.device,
    width: int = WIDTH,
    height: int = HEIGHT,
    focal_px: float = float(FOCAL_PX),
    cam_dist: float = CAM_DIST / 8192.0,
    supersample: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    W = width * supersample
    H = height * supersample
    f = focal_px * supersample

    ys = torch.arange(H, dtype=torch.float32, device=device) + 0.5
    xs = torch.arange(W, dtype=torch.float32, device=device) + 0.5
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")

    dx = (xx - W * 0.5) / f
    dy = -(yy - H * 0.5) / f
    dz = torch.ones_like(dx)
    rd_cam = torch.stack([dx, dy, dz], dim=-1)
    rd_cam = rd_cam / torch.linalg.norm(rd_cam, dim=-1, keepdim=True)

    R = rotation_matrix_float(yaw_rad, pitch_rad, device)
    Rt = R.T
    ro = Rt @ torch.tensor([0.0, 0.0, -cam_dist], dtype=torch.float32, device=device)
    rd = rd_cam @ R

    t = torch.full((H, W), max(0.2, cam_dist - 1.25), dtype=torch.float32, device=device)
    t_max = cam_dist + 1.25
    hit = torch.zeros((H, W), dtype=torch.bool, device=device)

    eval_fn = scene_spec.eval_fn
    for _ in range(56):
        p = ro + rd * t.unsqueeze(-1)
        d, _, _ = eval_fn(p)
        just_hit = (~hit) & (d < 0.0018)
        hit = hit | just_hit
        step = torch.where(hit, torch.zeros_like(d), d.clamp_min(0.001) * 0.90)
        t = torch.clamp(t + step, max=t_max)

    p_hit = ro + rd * t.unsqueeze(-1)
    _, base_col, spec_k = eval_fn(p_hit)

    eps = 0.0025
    ex = torch.tensor([eps, 0.0, 0.0], device=device)
    ey = torch.tensor([0.0, eps, 0.0], device=device)
    ez = torch.tensor([0.0, 0.0, eps], device=device)
    nx = eval_fn(p_hit + ex)[0] - eval_fn(p_hit - ex)[0]
    ny = eval_fn(p_hit + ey)[0] - eval_fn(p_hit - ey)[0]
    nz = eval_fn(p_hit + ez)[0] - eval_fn(p_hit - ez)[0]
    n = torch.stack([nx, ny, nz], dim=-1)
    n = n / torch.linalg.norm(n, dim=-1, keepdim=True).clamp_min(1e-6)

    ao = torch.ones((H, W), dtype=torch.float32, device=device)
    for k_ao, step_ao in enumerate((0.04, 0.10, 0.20)):
        d_ao = eval_fn(p_hit + n * step_ao)[0]
        ao = ao - (0.35 / (k_ao + 1.0)) * torch.clamp(step_ao - d_ao, min=0.0) / step_ao
    ao = ao.clamp(0.35, 1.0)

    l_key = torch.tensor([-0.48, 0.65, -0.59], dtype=torch.float32, device=device)
    l_key = l_key / torch.linalg.norm(l_key)
    l_fill = torch.tensor([0.65, 0.25, -0.71], dtype=torch.float32, device=device)
    l_fill = l_fill / torch.linalg.norm(l_fill)
    l_back = torch.tensor([0.25, 0.60, 0.76], dtype=torch.float32, device=device)
    l_back = l_back / torch.linalg.norm(l_back)

    diff_key = torch.clamp((n * l_key).sum(dim=-1), min=0.0)
    diff_fill = torch.clamp((n * l_fill).sum(dim=-1), min=0.0)
    diff_back = torch.clamp((n * l_back).sum(dim=-1), min=0.0)

    wrap_key = (0.5 * (n * l_key).sum(dim=-1) + 0.5).clamp(0.0, 1.0) ** 1.35
    view_dir = -rd
    h_vec = l_key + view_dir
    h_vec = h_vec / torch.linalg.norm(h_vec, dim=-1, keepdim=True).clamp_min(1e-6)
    spec_hl = (torch.clamp((n * h_vec).sum(dim=-1), min=0.0) ** 26.0) * spec_k

    emissive = (spec_k > 0.98).float()

    light = (
        torch.tensor([0.24, 0.26, 0.32], device=device) * ao.unsqueeze(-1)
        + torch.tensor([0.84, 0.81, 0.78], device=device) * (0.55 * diff_key + 0.45 * wrap_key).unsqueeze(-1)
        + torch.tensor([0.26, 0.32, 0.44], device=device) * diff_fill.unsqueeze(-1)
        + torch.tensor([0.36, 0.34, 0.30], device=device) * diff_back.unsqueeze(-1)
    )
    shaded = base_col * light + torch.tensor([0.96, 0.98, 1.0], device=device) * spec_hl.unsqueeze(-1) * 0.62
    shaded = torch.where(emissive.unsqueeze(-1) > 0.5, base_col * 1.15, shaded)
    shaded = shaded.clamp(0.0, 1.0)

    bg = torch.tensor([c / 255.0 for c in scene_spec.bg_rgb], dtype=torch.float32, device=device)
    img_hi = torch.where(hit.unsqueeze(-1), shaded, bg)

    if supersample > 1:
        img = img_hi.view(height, supersample, width, supersample, 3).mean(dim=(1, 3))
    else:
        img = img_hi

    hit_idx = hit.reshape(-1)
    pts = p_hit.reshape(-1, 3)[hit_idx]
    cols = shaded.reshape(-1, 3)[hit_idx]
    if pts.shape[0] > 400:
        stride = max(1, pts.shape[0] // 400)
        pts = pts[::stride]
        cols = cols[::stride]

    return img, pts, cols


def build_camera_orbit(num_train: int = 48, num_test: int = 16) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    train_views: List[Tuple[int, int]] = []
    pitches = (-14, 0, 18)
    for ring_i, pitch in enumerate(pitches):
        offset = (ring_i * 5) % 16
        for k in range(16):
            yaw = (k * 16 + offset) & 255
            train_views.append((yaw, pitch & 255))

    test_views: List[Tuple[int, int]] = [
        (0, 0),
        (32, 12),
        (64, 0),
        (96, 12),
        (128, 0),
        (160, 12),
        (192, 0),
        (224, 12),
        (16, (-10) & 255),
        (48, 22),
        (80, (-12) & 255),
        (112, 22),
        (144, (-10) & 255),
        (176, 22),
        (208, (-12) & 255),
        (240, 22),
    ]
    return train_views[:num_train], test_views[:num_test]


def _render_view_cpu(args_tuple):
    scene_spec, yaw_idx, pitch_idx, supersample = args_tuple
    yaw_rad = yaw_idx * 2.0 * math.pi / 256.0
    p_signed = pitch_idx - 256 if pitch_idx >= 128 else pitch_idx
    pitch_rad = p_signed * 2.0 * math.pi / 256.0
    return render_sdf_view(scene_spec, yaw_rad, pitch_rad, torch.device("cpu"), supersample=supersample)


@torch.no_grad()
def generate_scene_dataset(
    scene_spec: SceneSpec,
    device: torch.device,
    num_train: int = 48,
    num_test: int = 16,
    supersample: int = 1,
) -> Dict[str, object]:
    train_angles, test_angles = build_camera_orbit(num_train, num_test)
    n_workers = min(8, max(2, (os.cpu_count() or 4) // 2))
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            tr_tasks = [(scene_spec, y, p, supersample) for (y, p) in train_angles]
            te_tasks = [(scene_spec, y, p, supersample) for (y, p) in test_angles]
            tr_res = list(pool.map(_render_view_cpu, tr_tasks))
            te_res = list(pool.map(_render_view_cpu, te_tasks))
    finally:
        torch.set_num_threads(prev_threads)

    train_imgs = [r[0] for r in tr_res]
    all_pts = [r[1] for r in tr_res]
    all_cols = [r[2] for r in tr_res]
    test_imgs = [r[0] for r in te_res]

    return {
        "spec": scene_spec,
        "train_angles": train_angles,
        "test_angles": test_angles,
        "train_imgs": torch.stack(train_imgs, dim=0).to(device),
        "test_imgs": torch.stack(test_imgs, dim=0).to(device),
        "sfm_pts": torch.cat(all_pts, dim=0).to(device),
        "sfm_cols": torch.cat(all_cols, dim=0).to(device),
        "bg_rgb555": rgb888_to_bgr555(*scene_spec.bg_rgb),
    }


def save_preview_grid(out_path: Path) -> None:
    """Render a 2x4 preview sheet of VISION PRO & ICED BOBA (front, 3/4, side, rear)."""
    angles = [(0, 8), (36, 10), (76, 8), (144, 12)]
    rows = []
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            for sc in SCENES:
                tasks = [(sc, y, p, 2) for (y, p) in angles]
                res = list(pool.map(_render_view_cpu, tasks))
                row_imgs = [(r[0].numpy() * 255.0).round().astype(np.uint8) for r in res]
                rows.append(np.concatenate(row_imgs, axis=1))
    finally:
        torch.set_num_threads(prev_threads)

    grid = np.concatenate(rows, axis=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(grid, mode="RGB").resize((grid.shape[1] * 2, grid.shape[0] * 2), Image.Resampling.NEAREST)
    im.save(out_path)
    print(f"Saved VISION PRO + ICED BOBA preview grid to {out_path} ({im.size})")


if __name__ == "__main__":
    save_preview_grid(Path("snes-superfx-3dgs/ml/out/dataset_preview.png"))
