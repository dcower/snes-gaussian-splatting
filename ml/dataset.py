"""
Multi-view 3D scene dataset generator for SUPER FX^2: 2026 RELICS
(SNES SuperFX 3D Gaussian Splatting).

Renders two unmistakable, hilariously anachronistic 2020s 3D specimens from
64 orbit camera views (48 train + 16 held-out test) via vectorized PyTorch SDF
raymarching, matching SPEC.md v1 camera geometry:
  - 160x128 resolution, focal_px = 128, cam_dist = 2.5
  - Camera space: v = R @ p_world + (0, 0, +2.5), R = Rx(pitch) @ Ry(yaw)
  - Parallel multi-core CPU rendering (~12-15s/scene, immune to GPU contention)
  - Also extracts multi-view 3D surface point clouds + colors for SfM-like init.

Specimens:
  0: "CYBERTRUCK" - Angular stainless-steel wedge pickup, dark glass canopy,
                    rugged black wheel arches & off-road wheels, glowing
                    white/cyan front LED lightbar, glowing red rear lightbar.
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


def sd_cylinder_x(p: torch.Tensor, c: Tuple[float, float, float], r: float, half_w: float) -> torch.Tensor:
    q = p - p.new_tensor(c)
    dyz = torch.sqrt(q[..., 1] ** 2 + q[..., 2] ** 2 + 1e-12) - r
    dx = torch.abs(q[..., 0]) - half_w
    return torch.minimum(torch.maximum(dyz, dx), torch.zeros_like(dyz)) + torch.sqrt(
        torch.clamp(dyz, min=0.0) ** 2 + torch.clamp(dx, min=0.0) ** 2 + 1e-12
    )


def sd_capped_cone_y(p: torch.Tensor, y0: float, y1: float, r0: float, r1: float) -> torch.Tensor:
    """Frustum / tapered cup along Y from y0 (radius r0) to y1 (radius r1)."""
    q_r = torch.sqrt(p[..., 0] ** 2 + p[..., 2] ** 2 + 1e-12)
    h = (y1 - y0) * 0.5
    ym = (y0 + y1) * 0.5
    py = p[..., 1] - ym
    # Exact 2D trapezoid distance in (r, y)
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
# Specimen 0: CYBERTRUCK (Angular Stainless-Steel 2026 Relic on CES Plinth)
# ---------------------------------------------------------------------------

def eval_cybertruck(p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns (sdf, base_color [...,3], spec_strength [...]).
    Posed at a ~34 deg showroom hero angle + 8 deg pitch so even yaw=0, pitch=0
    reveals the iconic triangular wedge roofline, glowing front LED lightbar,
    dark glass greenhouse, and chunky off-road wheels!
    """
    # Gentle museum plinth under the vehicle (rotates with vehicle as turntable)
    p_rot = rotate_xz(p, 0.58)  # ~33 deg 3/4 hero showroom pose
    px = p_rot[..., 0]
    py = p_rot[..., 1]
    pz = p_rot[..., 2]
    ax = torch.abs(px)
    p_sym = torch.stack([ax, py, pz], dim=-1)

    # 1. Sleek dark museum turntable plinth + electric-cyan trim ring
    d_plinth = sd_cylinder_y(p_rot, (0.0, -0.46, 0.0), 0.78, 0.055) - 0.012
    d_plinth_ring = sd_torus_y(p_rot, (0.0, -0.405, 0.0), 0.78, 0.014)

    # 2. Iconic Cybertruck angular triangular-wedge exoskeleton body!
    # Length along Z: front bumper z = -0.82 to rear tailgate z = +0.80
    # Width along X: half-width tapers slightly inward toward top roof peak
    # Roof profile y_roof(z): sharp peak at (z = -0.10, y = +0.34)
    #   Front windshield/hood slope: from (z=-0.82, y=-0.03) up to (z=-0.10, y=+0.34)
    #   Rear fastback tonneau slope: from (z=-0.10, y=+0.34) down to (z=+0.80, y=+0.12)
    y_front_slope = -0.03 + (0.34 - (-0.03)) * (pz - (-0.82)) / (-0.10 - (-0.82))
    y_rear_slope = 0.34 + (0.12 - 0.34) * (pz - (-0.10)) / (0.80 - (-0.10))
    y_roof = torch.minimum(y_front_slope, y_rear_slope)

    # Slight inward tumblehome (wider at beltline y=-0.02, narrower at roof peak y=+0.34)
    half_w = 0.34 - 0.13 * torch.clamp((py + 0.04) / 0.38, 0.0, 1.0)
    # Slightly tucked front nose and rear bumper corners
    nose_taper = 1.0 - 0.14 * torch.clamp((-pz - 0.56) / 0.28, 0.0, 1.0)
    half_w = half_w * nose_taper

    # Construct clean convex-polyhedral wedge SDF (half-space intersection)
    d_x = ax - half_w
    d_z_front = -0.82 - pz
    d_z_rear = pz - 0.80
    d_y_bot = -0.20 - py
    # Normal-scaled roof planes for accurate SDF distance
    d_roof_f = (py - y_front_slope) * 0.888  # cos(atan(0.37/0.72))
    d_roof_r = (py - y_rear_slope) * 0.971   # cos(atan(0.22/0.90))
    # Slight lower bumper bevel front & rear
    d_front_bevel = (-0.74 - pz - 0.35 * (py + 0.16)) * 0.94
    d_body = torch.maximum(
        torch.maximum(d_x, torch.maximum(d_z_front, d_z_rear)),
        torch.maximum(torch.maximum(d_y_bot, d_front_bevel), torch.maximum(d_roof_f, d_roof_r)),
    ) - 0.008

    # Subtract crisp wheel wells from lower body
    d_well_f = sd_cylinder_x(p_sym, (0.31, -0.22, -0.47), 0.195, 0.12)
    d_well_r = sd_cylinder_x(p_sym, (0.31, -0.22, 0.47), 0.195, 0.12)
    d_body = torch.maximum(d_body, -torch.minimum(d_well_f, d_well_r))

    # 3. Rugged black trapezoidal wheel-arch fenders & lower rocker trim
    d_arch_f = sd_box(p_sym, (0.33, -0.11, -0.47), (0.045, 0.11, 0.21))
    d_arch_r = sd_box(p_sym, (0.33, -0.11, 0.47), (0.045, 0.11, 0.21))
    d_arch_cut_f = sd_cylinder_x(p_sym, (0.33, -0.22, -0.47), 0.185, 0.12)
    d_arch_cut_r = sd_cylinder_x(p_sym, (0.33, -0.22, 0.47), 0.185, 0.12)
    d_fenders = torch.minimum(
        torch.maximum(d_arch_f, -d_arch_cut_f),
        torch.maximum(d_arch_r, -d_arch_cut_r),
    )
    d_bumper_f = sd_box(p_rot, (0.0, -0.185, -0.80), (0.31, 0.048, 0.045))
    d_bumper_r = sd_box(p_rot, (0.0, -0.175, 0.78), (0.33, 0.055, 0.045))
    d_rocker = sd_box(p_sym, (0.33, -0.20, 0.0), (0.032, 0.032, 0.27))
    d_trim = torch.minimum(torch.minimum(d_fenders, d_rocker), torch.minimum(d_bumper_f, d_bumper_r))

    # 4. Chunky off-road tires + dark hexagonal aero wheel covers
    d_tire_f = sd_cylinder_x(p_sym, (0.31, -0.23, -0.47), 0.165, 0.072) - 0.012
    d_tire_r = sd_cylinder_x(p_sym, (0.31, -0.23, 0.47), 0.165, 0.072) - 0.012
    d_tires = torch.minimum(d_tire_f, d_tire_r)

    d_rim_f = sd_cylinder_x(p_sym, (0.355, -0.23, -0.47), 0.092, 0.048)
    d_rim_r = sd_cylinder_x(p_sym, (0.355, -0.23, 0.47), 0.092, 0.048)
    d_rims = torch.minimum(d_rim_f, d_rim_r)

    # 5. ICONIC FULL-WIDTH GLOWING WHITE/CYAN FRONT LED LIGHTBAR!
    d_front_bar = sd_box(p_rot, (0.0, -0.045, -0.825), (0.295, 0.024, 0.018))

    # 6. ICONIC FULL-WIDTH GLOWING CRIMSON-RED REAR TAIL LIGHTBAR!
    d_rear_bar = sd_box(p_rot, (0.0, 0.085, 0.805), (0.315, 0.024, 0.018))

    # Surface shading on the stainless-steel body + dark glass greenhouse + tonneau cover!
    # Brushed stainless steel: brighter silver on upper hood/roof, crisp cooler steel on flat doors
    col_steel_bright = p.new_tensor([0.84, 0.88, 0.93])
    col_steel_side = p.new_tensor([0.62, 0.68, 0.76])
    col_glass = p.new_tensor([0.07, 0.11, 0.18])
    col_tonneau = p.new_tensor([0.13, 0.15, 0.19])

    # Top crease transition (sharp Cybertruck beltline crease at y = +0.02 + 0.07*pz)
    belt_y = 0.01 + 0.065 * pz
    above_belt = torch.sigmoid((py - belt_y) * 55.0)
    col_body = col_steel_side * (1.0 - above_belt.unsqueeze(-1)) + col_steel_bright * above_belt.unsqueeze(-1)

    # Dark glass windshield (front upper slope between z=-0.52 and z=-0.10)
    ws_mask = (
        torch.sigmoid((pz + 0.50) * 45.0)
        * torch.sigmoid((-0.09 - pz) * 45.0)
        * torch.sigmoid((py - (y_front_slope - 0.05)) * 55.0)
        * torch.sigmoid((half_w - 0.04 - ax) * 55.0)
    )
    # Dark triangular side windows (between z=-0.42 and z=+0.26, above beltline, below roof)
    side_win_mask = (
        torch.sigmoid((pz + 0.36) * 45.0)
        * torch.sigmoid((0.24 - pz) * 45.0)
        * torch.sigmoid((py - (belt_y + 0.03)) * 55.0)
        * torch.sigmoid((y_roof - 0.045 - py) * 55.0)
        * torch.sigmoid((ax - (half_w - 0.05)) * 55.0)
    )
    # Dark slatted rear tonneau vault cover (z in [+0.24, +0.76] on upper rear slope)
    tonneau_mask = (
        torch.sigmoid((pz - 0.25) * 45.0)
        * torch.sigmoid((0.77 - pz) * 45.0)
        * torch.sigmoid((py - (y_rear_slope - 0.045)) * 55.0)
        * torch.sigmoid((half_w - 0.05 - ax) * 55.0)
    )
    glass_m = torch.clamp(ws_mask + side_win_mask, 0.0, 1.0)
    col_body = col_body * (1.0 - glass_m.unsqueeze(-1)) + col_glass * glass_m.unsqueeze(-1)
    col_body = col_body * (1.0 - tonneau_mask.unsqueeze(-1)) + col_tonneau * tonneau_mask.unsqueeze(-1)

    # Subtle door-seam lines for authentic brushed steel panels
    seam = torch.exp(-((pz + 0.02) / 0.012) ** 2) * (1.0 - above_belt)
    col_body = col_body * (1.0 - 0.25 * seam.unsqueeze(-1))

    d = d_body
    col = col_body
    spec = torch.where(glass_m > 0.5, torch.full_like(d, 0.95), torch.full_like(d, 0.72))

    parts = [
        (d_plinth, p.new_tensor([0.14, 0.19, 0.32]).expand_as(p), 0.30),
        (d_plinth_ring, p.new_tensor([0.16, 0.82, 1.00]).expand_as(p), 1.00),
        (d_trim, p.new_tensor([0.11, 0.12, 0.15]).expand_as(p), 0.20),
        (d_tires, p.new_tensor([0.08, 0.09, 0.11]).expand_as(p), 0.15),
        (d_rims, p.new_tensor([0.46, 0.52, 0.60]).expand_as(p), 0.70),
        (d_front_bar, p.new_tensor([0.88, 0.98, 1.00]).expand_as(p), 1.00),
        (d_rear_bar, p.new_tensor([1.00, 0.14, 0.18]).expand_as(p), 1.00),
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

    # 1. Matching museum turntable coaster plinth
    d_plinth = sd_cylinder_y(p, (0.0, -0.74, 0.0), 0.44, 0.055) - 0.012
    d_plinth_ring = sd_torus_y(p, (0.0, -0.685, 0.0), 0.44, 0.014)

    # 2. Tapered clear boba cup filled with layered iced matcha / oat milk / brown sugar
    d_cup = sd_capped_cone_y(p, -0.67, 0.24, 0.265, 0.365) - 0.012
    # Crisp rolled plastic rim at top of cup
    d_rim = sd_torus_y(p, (0.0, 0.245, 0.0), 0.375, 0.024)

    # 3. Translucent frosted domed boba lid (hemisphere with straw hole opening)
    d_dome_sph = sd_sphere(p, (0.0, 0.245, 0.0), 0.365)
    d_dome = torch.maximum(d_dome_sph, 0.245 - py)

    # 4. Iconic bright chunky coral-pink boba straw tilted jauntily (+X/+Z)!
    d_straw = sd_capsule(p, (-0.06, 0.18, -0.02), (0.14, 0.84, -0.05), 0.056, 0.056)
    # Dark inner straw hole at very top tip
    d_straw_tip = sd_sphere(p, (0.145, 0.855, -0.052), 0.044)

    # 5. Glossy dark tapioca boba pearls peeking right along the lower cup wall!
    # Arrange two staggered rings of plump dark pearls at y = -0.58 and y = -0.45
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

    # Layered drink colors (organic tiger-stripe caramel -> creamy oat milk -> vibrant matcha!)
    theta = torch.atan2(pz, px)
    wave1 = 0.045 * torch.sin(theta * 3.0 + py * 7.0) + 0.025 * torch.cos(theta * 5.0 - py * 5.0)
    wave2 = 0.035 * torch.sin(theta * 4.0 - py * 6.0)

    col_caramel = p.new_tensor([0.62, 0.30, 0.09])   # rich brown-sugar syrup
    col_milk = p.new_tensor([0.97, 0.92, 0.82])      # creamy oat milk
    col_matcha = p.new_tensor([0.28, 0.76, 0.26])    # vibrant ceremonial matcha green
    col_matcha_hi = p.new_tensor([0.52, 0.88, 0.42]) # bright frosty matcha top / ice glint

    # Smooth vertical layer transitions with organic marbling swirl
    m_milk = torch.sigmoid((py - (-0.36 + wave1)) * 22.0)
    m_matcha = torch.sigmoid((py - (-0.04 + wave2)) * 24.0)
    # Brown-sugar tiger drips clinging to the inner cup wall in the milk zone
    drip = torch.sigmoid((torch.sin(theta * 6.0 + py * 10.0) - 0.55) * 14.0) * (1.0 - m_matcha) * m_milk
    col_drink = col_caramel * (1.0 - m_milk.unsqueeze(-1)) + col_milk * m_milk.unsqueeze(-1)
    col_drink = col_drink * (1.0 - 0.55 * drip.unsqueeze(-1)) + col_caramel * (0.55 * drip.unsqueeze(-1))
    col_drink = col_drink * (1.0 - m_matcha.unsqueeze(-1)) + col_matcha * m_matcha.unsqueeze(-1)

    # Frosty ice-cube highlights near top of matcha layer
    ice_glint = (
        torch.sigmoid((py - 0.06) * 28.0)
        * torch.sigmoid((torch.cos(theta * 4.0 + 0.6) - 0.25) * 12.0)
    )
    col_drink = col_drink * (1.0 - 0.55 * ice_glint.unsqueeze(-1)) + col_matcha_hi * (0.55 * ice_glint.unsqueeze(-1))

    # Frosted translucent dome lid (cool creamy-mint reflection + glossy white sheen)
    dome_g = torch.clamp((py - 0.24) / 0.35, 0.0, 1.0)
    col_dome = p.new_tensor([0.82, 0.93, 0.86]) * (1.0 - dome_g.unsqueeze(-1)) + p.new_tensor([0.96, 0.99, 1.00]) * dome_g.unsqueeze(-1)

    # Bright coral-pink striped boba straw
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
        name="CYBERTRUCK",
        slug="cybertruck",
        bg_rgb=(12, 18, 34),
        eval_fn=eval_cybertruck,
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
    """
    Raymarch the SDF scene from (yaw_rad, pitch_rad).
    Returns:
      img: (H, W, 3) float32 in [0, 1]
      hit_pts: (K, 3) float32 world-space surface points (sampled from hit rays)
      hit_cols: (K, 3) float32 shaded RGB colors at hit_pts
    """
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

    # Static-shape sphere tracing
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

    # Central-difference normals
    eps = 0.0025
    ex = torch.tensor([eps, 0.0, 0.0], device=device)
    ey = torch.tensor([0.0, eps, 0.0], device=device)
    ez = torch.tensor([0.0, 0.0, eps], device=device)
    nx = eval_fn(p_hit + ex)[0] - eval_fn(p_hit - ex)[0]
    ny = eval_fn(p_hit + ey)[0] - eval_fn(p_hit - ey)[0]
    nz = eval_fn(p_hit + ez)[0] - eval_fn(p_hit - ez)[0]
    n = torch.stack([nx, ny, nz], dim=-1)
    n = n / torch.linalg.norm(n, dim=-1, keepdim=True).clamp_min(1e-6)

    # Soft 3-tap ambient occlusion
    ao = torch.ones((H, W), dtype=torch.float32, device=device)
    for k_ao, step_ao in enumerate((0.04, 0.10, 0.20)):
        d_ao = eval_fn(p_hit + n * step_ao)[0]
        ao = ao - (0.35 / (k_ao + 1.0)) * torch.clamp(step_ao - d_ao, min=0.0) / step_ao
    ao = ao.clamp(0.35, 1.0)

    # Consistent world-space 3-point museum studio lighting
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

    # Emissive glow for LED lightbars & turntable accent ring (spec_k > 0.98)
    emissive = (spec_k > 0.98).float()

    light = (
        torch.tensor([0.24, 0.26, 0.32], device=device) * ao.unsqueeze(-1)
        + torch.tensor([0.84, 0.81, 0.78], device=device) * (0.55 * diff_key + 0.45 * wrap_key).unsqueeze(-1)
        + torch.tensor([0.26, 0.32, 0.44], device=device) * diff_fill.unsqueeze(-1)
        + torch.tensor([0.36, 0.34, 0.30], device=device) * diff_back.unsqueeze(-1)
    )
    shaded = base_col * light + torch.tensor([0.96, 0.98, 1.0], device=device) * spec_hl.unsqueeze(-1) * 0.60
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
    pitches = (-14, 0, 18)  # approx -20 deg, 0 deg, +25 deg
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
    """Render a 2x4 preview sheet of CYBERTRUCK & ICED BOBA on parallel CPU."""
    angles = [(0, 12), (40, 12), (104, 12), (176, 12)]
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
    print(f"Saved 2026 Relics preview grid to {out_path} ({im.size})")


if __name__ == "__main__":
    save_preview_grid(Path("snes-superfx-3dgs/ml/out/dataset_preview.png"))
