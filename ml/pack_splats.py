#!/usr/bin/env python3
"""Enrich SPLATS.BIN with quantized 3D outward surface normals in the 2 free
padding bytes (offset 10..11 of each 12-byte splat), build deterministic
per-scene LIGHT_REMAP (3x256) tables, and provide the bit-exact Python VFX
reference renderer matching snes-superfx-3dgs/rom/VFX_SPEC.md v1.

Zero-bloat guarantee:
  - Preserves exact file size (59,888 B), header, directory, palettes, and
    bytes 0..9 of EVERY splat (100% bit-exact FX: OFF!).
  - Only populates bytes 10..11 (previously 0x0000 pad) with packed 5-5-5
    outward surface normals (bit 15 = 1 valid marker).
"""

from __future__ import annotations

import argparse
import hashlib
import struct
import sys
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
from PIL import Image

ML_DIR = Path(__file__).resolve().parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import ref_render  # noqa: E402
from ref_render import (  # noqa: E402
    BAYER4,
    CAM_DIST,
    COS_LUT,
    FOCAL_PX,
    GAUSS_LUTS,
    HEIGHT,
    INV_Z_LUT,
    MAX_R,
    SIN_LUT,
    WIDTH,
    Z_NEAR,
    Scene,
    SplatsFile,
    bgr555_to_rgb888,
    fmult,
    indices_to_rgb,
    read_splats_bin,
    rotation_matrix_q15,
    to_int16,
)

VFX_NAMES = ("OFF", "RELIGHT", "TWIST", "WOBBLE", "SHATTER", "SLICE", "MORPH")
VFX_HUD_BADGES = ("OFF  ", "LIGHT", "TWIST", "WOBBL", "SHATR", "SLICE", "MORPH")


def fmult_rol(a: int, b: int) -> int:
    """Exact SuperFX GSU-2 FMULT; ROL: (int16(a) * int16(b)) >> 15."""
    return (to_int16(a) * to_int16(b)) >> 15


def pack_normal_u16(nx: float, ny: float, nz: float) -> int:
    """Pack unit normal (nx, ny, nz) into uint16: bit15=1 | (nz+15)<<10 | (ny+15)<<5 | (nx+15)."""
    nxi = max(-15, min(15, int(round(nx * 15.0))))
    nyi = max(-15, min(15, int(round(ny * 15.0))))
    nzi = max(-15, min(15, int(round(nz * 15.0))))
    return 0x8000 | ((nzi + 15) << 10) | ((nyi + 15) << 5) | (nxi + 15)


def unpack_normal_i5(flags: int) -> Tuple[int, int, int]:
    """Exact integer unpack matching GSU-2 and VFX_SPEC.md."""
    nx = (flags & 31) - 15
    ny = ((flags >> 5) & 31) - 15
    nz = ((flags >> 10) & 31) - 15
    return nx, ny, nz


def estimate_scene_normals(scene: Scene, k_neighbors: int = 18) -> List[int]:
    """Compute smooth outward 3D surface normals for each splat from local
    neighborhood covariance PCA + outward centroid orientation + spatial
    smoothing, returning packed uint16 flags for bytes 10..11."""
    n = len(scene.splats)
    if n == 0:
        return []

    pts = np.array(
        [[sp.x / 16384.0, sp.y / 16384.0, sp.z / 16384.0] for sp in scene.splats],
        dtype=np.float64,
    )
    center = pts.mean(axis=0)

    # Pairwise squared distances (n <= 2048 -> ~16 MB, <30 ms in NumPy!)
    diff = pts[:, None, :] - pts[None, :, :]
    d2 = np.einsum("ijk,ijk->ij", diff, diff)

    k = min(k_neighbors, n)
    nn_idx = np.argpartition(d2, kth=k - 1, axis=1)[:, :k]

    raw_normals = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        nbrs = pts[nn_idx[i]]
        loc_mean = nbrs.mean(axis=0)
        centered = nbrs - loc_mean
        cov = centered.T @ centered
        evals, evecs = np.linalg.eigh(cov)
        # Smallest eigenvector = local surface tangent-plane normal
        nvec = evecs[:, 0]

        # Outward orientation from both object centroid and local convex hull direction
        rad_dir = pts[i] - center
        rad_norm = np.linalg.norm(rad_dir)
        rad_u = rad_dir / rad_norm if rad_norm > 1e-6 else np.array([0.0, 1.0, 0.0])

        loc_dir = pts[i] - loc_mean
        loc_norm = np.linalg.norm(loc_dir)
        loc_u = loc_dir / loc_norm if loc_norm > 1e-6 else rad_u

        # Combine radial + local outward cue to orient PCA normal consistently outward
        out_cue = 0.65 * rad_u + 0.35 * loc_u
        if np.dot(nvec, out_cue) < 0.0:
            nvec = -nvec

        # Smooth blend with radial cue proportional to isotropy (prevents noisy flips on thin edges)
        aniso = (evals[1] - evals[0]) / (evals[2] + 1e-8)
        pca_w = float(np.clip(0.45 + 0.45 * aniso, 0.45, 0.85))
        blended = pca_w * nvec + (1.0 - pca_w) * rad_u
        bn = np.linalg.norm(blended)
        raw_normals[i] = blended / bn if bn > 1e-6 else rad_u

    # One light neighborhood smoothing pass so shading gradients across splats stay silky
    k_smooth = min(8, n)
    sn_idx = np.argpartition(d2, kth=k_smooth - 1, axis=1)[:, :k_smooth]
    smooth_normals = np.zeros_like(raw_normals)
    for i in range(n):
        nbr_n = raw_normals[sn_idx[i]]
        # Only average neighbors facing roughly the same hemisphere
        dots = nbr_n @ raw_normals[i]
        weights = np.clip(dots, 0.0, 1.0)
        wsum = weights.sum()
        if wsum > 1e-6:
            avg = (nbr_n * weights[:, None]).sum(axis=0)
            an = np.linalg.norm(avg)
            smooth_normals[i] = avg / an if an > 1e-6 else raw_normals[i]
        else:
            smooth_normals[i] = raw_normals[i]

    return [
        pack_normal_u16(float(nv[0]), float(nv[1]), float(nv[2]))
        for nv in smooth_normals
    ]


def build_light_remap(palette: Sequence[int]) -> bytes:
    """Deterministic 3 x 256 LIGHT_REMAP table (768 bytes) matching VFX_SPEC.md §2.
      Band 0 (+0x000): DEEP_SHADOW
      Band 1 (+0x100): MID_SHADOW
      Band 2 (+0x200): HIGHLIGHT
    Pure integer RGB888 weighted squared distance with lowest-index tie-breaking."""
    assert len(palette) == 256
    rgbs = [bgr555_to_rgb888(int(c) & 0x7FFF) for c in palette]

    bands = [bytearray(256) for _ in range(3)]
    for b in range(3):
        for c in range(4):
            bands[b][c] = c

    for c in range(4, 256):
        r, g, b_col = rgbs[c]
        targets = (
            ((r * 76) >> 8, (g * 82) >> 8, min(255, ((b_col * 108) >> 8) + 8)),
            ((r * 140) >> 8, (g * 146) >> 8, min(255, ((b_col * 164) >> 8) + 4)),
            (
                min(255, ((r * 370) >> 8) + 44),
                min(255, ((g * 364) >> 8) + 40),
                min(255, ((b_col * 340) >> 8) + 30),
            ),
        )
        for band_idx, (tr, tg, tb) in enumerate(targets):
            best_k = c
            best_dist = 1 << 60
            for k in range(4, 256):
                rk, gk, bk = rgbs[k]
                dr = rk - tr
                dg = gk - tg
                db = bk - tb
                dist = 2 * dr * dr + 4 * dg * dg + 3 * db * db
                if dist < best_dist:
                    best_dist = dist
                    best_k = k
            bands[band_idx][c] = best_k

    return bytes(bands[0]) + bytes(bands[1]) + bytes(bands[2])


def reduce_palette_126(palette: Sequence[int], splat_colors: Sequence[int]) -> List[int]:
    """Deterministic pure-integer weighted median-cut + 3-pass Lloyd refinement
    reducing a scene's 252 splat palette entries (4..255) to 126 representative
    SNES BGR555 colors. Zero floating point, lowest-index tie-breaking."""
    assert len(palette) == 256
    counts = [0] * 256
    for c in splat_colors:
        ci = int(c) & 255
        if ci >= 4:
            counts[ci] += 1

    items: List[Tuple[int, int, int, int, int]] = []
    for c in range(4, 256):
        bgr = int(palette[c]) & 0x7FFF
        r, g, b = bgr555_to_rgb888(bgr)
        w = counts[c] * 16 + 1
        items.append((c, r, g, b, w))

    boxes: List[List[Tuple[int, int, int, int, int]]] = [items]
    while len(boxes) < 126:
        best_bi = -1
        best_score = -1
        best_ch = 2
        for bi, box in enumerate(boxes):
            if len(box) < 2:
                continue
            rmin = rmax = box[0][1]
            gmin = gmax = box[0][2]
            bmin = bmax = box[0][3]
            tot_w = 0
            for _, r, g, b, w in box:
                if r < rmin:
                    rmin = r
                if r > rmax:
                    rmax = r
                if g < gmin:
                    gmin = g
                if g > gmax:
                    gmax = g
                if b < bmin:
                    bmin = b
                if b > bmax:
                    bmax = b
                tot_w += w
            sr = 2 * (rmax - rmin)
            sg = 4 * (gmax - gmin)
            sb = 3 * (bmax - bmin)
            if sg >= sr and sg >= sb:
                ch, span = 2, sg
            elif sb >= sr:
                ch, span = 3, sb
            else:
                ch, span = 1, sr
            score = span * tot_w
            if score > best_score:
                best_score = score
                best_bi = bi
                best_ch = ch
        if best_bi < 0:
            break
        box = boxes.pop(best_bi)
        box.sort(key=lambda x: (x[best_ch], x[0]))
        tot_w = sum(x[4] for x in box)
        half_w = tot_w >> 1
        acc = 0
        split = 1
        for i, x in enumerate(box):
            acc += x[4]
            if acc >= half_w and i + 1 < len(box):
                split = i + 1
                break
        boxes.append(box[:split])
        boxes.append(box[split:])

    centroids: List[int] = []
    for box in boxes:
        tw = sum(x[4] for x in box)
        r5 = (sum(((x[1] >> 3) * x[4]) for x in box) + (tw >> 1)) // tw
        g5 = (sum(((x[2] >> 3) * x[4]) for x in box) + (tw >> 1)) // tw
        b5 = (sum(((x[3] >> 3) * x[4]) for x in box) + (tw >> 1)) // tw
        centroids.append((b5 << 10) | (g5 << 5) | r5)
    while len(centroids) < 126:
        centroids.append(int(palette[4]) & 0x7FFF)

    for _ in range(3):
        c_rgbs = [bgr555_to_rgb888(c) for c in centroids]
        sum_r = [0] * 126
        sum_g = [0] * 126
        sum_b = [0] * 126
        sum_w = [0] * 126
        for _, r, g, b, w in items:
            best_k = 0
            best_d = 1 << 60
            for k in range(126):
                cr, cg, cb = c_rgbs[k]
                dr = cr - r
                dg = cg - g
                db = cb - b
                d = 2 * dr * dr + 4 * dg * dg + 3 * db * db
                if d < best_d:
                    best_d = d
                    best_k = k
            sum_r[best_k] += (r >> 3) * w
            sum_g[best_k] += (g >> 3) * w
            sum_b[best_k] += (b >> 3) * w
            sum_w[best_k] += w
        for k in range(126):
            tw = sum_w[k]
            if tw > 0:
                r5 = (sum_r[k] + (tw >> 1)) // tw
                g5 = (sum_g[k] + (tw >> 1)) // tw
                b5 = (sum_b[k] + (tw >> 1)) // tw
                centroids[k] = (b5 << 10) | (g5 << 5) | r5

    return centroids


def build_morph_tables(
    pal_a: Sequence[int],
    colors_a: Sequence[int],
    pal_b: Sequence[int],
    colors_b: Sequence[int],
) -> Tuple[List[int], bytes, bytes]:
    """Build deterministic Dual-Palette Morph tables for transition A -> B:
      - pal_morph[256]: 0..3 HUD (from A), 4..129 Scene A 126 colors, 130..255 Scene B 126 colors
      - remap_a[256]: maps Scene A color index c -> closest index in 4..129 (c < 4 unchanged)
      - remap_b[256]: maps Scene B color index c -> closest index in 130..255 (c < 4 unchanged)
    """
    half_a = reduce_palette_126(pal_a, colors_a)
    half_b = reduce_palette_126(pal_b, colors_b)
    pal_morph = [int(pal_a[c]) & 0x7FFF for c in range(4)] + half_a + half_b
    assert len(pal_morph) == 256

    half_a_rgb = [bgr555_to_rgb888(c) for c in half_a]
    half_b_rgb = [bgr555_to_rgb888(c) for c in half_b]

    remap_a = bytearray(256)
    remap_b = bytearray(256)
    for c in range(4):
        remap_a[c] = c
        remap_b[c] = c

    for c in range(4, 256):
        ra, ga, ba = bgr555_to_rgb888(int(pal_a[c]) & 0x7FFF)
        best_ka = 0
        best_da = 1 << 60
        for k in range(126):
            cr, cg, cb = half_a_rgb[k]
            dr = cr - ra
            dg = cg - ga
            db = cb - ba
            d = 2 * dr * dr + 4 * dg * dg + 3 * db * db
            if d < best_da:
                best_da = d
                best_ka = k
        remap_a[c] = 4 + best_ka

        rb, gb, bb = bgr555_to_rgb888(int(pal_b[c]) & 0x7FFF)
        best_kb = 0
        best_db = 1 << 60
        for k in range(126):
            cr, cg, cb = half_b_rgb[k]
            dr = cr - rb
            dg = cg - gb
            db = cb - bb
            d = 2 * dr * dr + 4 * dg * dg + 3 * db * db
            if d < best_db:
                best_db = d
                best_kb = k
        remap_b[c] = 130 + best_kb

    return pal_morph, bytes(remap_a), bytes(remap_b)


def enrich_splats_bin_inplace(bin_path: Path) -> dict:
    """Populate bytes 10..11 of every splat in splats.bin with packed 5-5-5 normals,
    strictly asserting 100% byte-for-byte preservation of header, directory, palettes,
    and bytes 0..9 of every single splat."""
    orig = bin_path.read_bytes()
    out = bytearray(orig)

    magic, version, num_scenes, width, height, focal_px, cam_dist = struct.unpack_from("<4sHHHHHH", orig, 0)
    assert magic == b"3DGS" and version == 1

    sf = read_splats_bin(bin_path)
    scene_stats = []

    for s_idx, sc in enumerate(sf.scenes):
        _, n_splats, _, _, splats_off, _ = struct.unpack_from("<16sHHIII", orig, 16 + s_idx * 32)
        assert n_splats == len(sc.splats)
        packed_flags = estimate_scene_normals(sc)
        for j, flg in enumerate(packed_flags):
            struct.pack_into("<H", out, splats_off + j * 12 + 10, flg)

        # Verify bytes 0..9 of every splat are 100% identical
        for j in range(n_splats):
            base = splats_off + j * 12
            assert out[base : base + 10] == orig[base : base + 10], f"Corrupted splat {s_idx}:{j} bytes 0..9!"

        remap = build_light_remap(sc.palette)
        scene_stats.append({
            "scene": s_idx,
            "name": sc.name,
            "num_splats": n_splats,
            "light_remap_sha256": hashlib.sha256(remap).hexdigest()[:16],
        })

    assert len(out) == len(orig), "File size changed!"
    # Verify header, directory, and all palettes untouched
    assert out[: 16 + num_scenes * 32] == orig[: 16 + num_scenes * 32]
    for s_idx in range(num_scenes):
        _, _, _, pal_off, _, _ = struct.unpack_from("<16sHHIII", orig, 16 + s_idx * 32)
        assert out[pal_off : pal_off + 512] == orig[pal_off : pal_off + 512]

    bin_path.write_bytes(bytes(out))
    return {
        "bytes": len(out),
        "orig_sha256": hashlib.sha256(orig).hexdigest()[:16],
        "enriched_sha256": hashlib.sha256(bytes(out)).hexdigest()[:16],
        "scenes": scene_stats,
    }


def render_vfx_scene_indices(
    sf: SplatsFile,
    scene_idx: int,
    vfx_mode: int = 0,
    vfx_phase: int = 0,
    yaw_idx: int = 0,
    pitch_idx: int = 0,
    cam_dist: int | None = None,
    render_mode: int = 0,
    light_remap_cache: dict[int, bytes] | None = None,
    morph_cache: dict[int, Tuple[List[int], bytes, bytes]] | None = None,
) -> Tuple[np.ndarray, Sequence[int]]:
    """Bit-exact Python reference renderer for VFX_SPEC.md v1 (modes 0..6).

    Returns:
      (fb_uint8_128x160, active_palette_256_bgr555)
    """
    sc = sf.scenes[scene_idx]
    cd = sf.cam_dist if cam_dist is None else cam_dist
    width, height, focal_px = sf.width, sf.height, sf.focal_px
    phase = vfx_phase & 255

    if vfx_mode == 0 and render_mode == 0:
        return ref_render.render_scene_indices(sc, yaw_idx, pitch_idx, width, height, focal_px, cd), sc.palette

    # Stage 1: VFX Geometry Shader -> list of (x, y, z, radius_q13, color_idx, opacity_q6, orig_idx)
    active_palette: Sequence[int] = sc.palette
    mod_splats: List[Tuple[int, int, int, int, int, int, int]] = []

    if vfx_mode == 0:
        for i, sp in enumerate(sc.splats):
            mod_splats.append((sp.x, sp.y, sp.z, sp.radius_q13, sp.color_idx, sp.opacity_q6, i & 15))

    elif vfx_mode == 1:  # RELIGHT
        if light_remap_cache is not None and scene_idx in light_remap_cache:
            remap = light_remap_cache[scene_idx]
        else:
            remap = build_light_remap(sc.palette)
            if light_remap_cache is not None:
                light_remap_cache[scene_idx] = remap

        lx = fmult(SIN_LUT[phase], 116)
        ly = 28
        lz = to_int16(-fmult(COS_LUT[phase], 116))
        for i, sp in enumerate(sc.splats):
            nx, ny, nz = unpack_normal_i5(sp.flags)
            dot = to_int16(nx * lx + ny * ly + nz * lz)
            cidx = sp.color_idx
            if dot < -192:
                cidx = remap[cidx]
            elif dot < 32:
                cidx = remap[256 + cidx]
            elif dot >= 256:
                cidx = remap[512 + cidx]
            mod_splats.append((sp.x, sp.y, sp.z, sp.radius_q13, cidx, sp.opacity_q6, i & 15))

    elif vfx_mode == 2:  # TWIST
        twist_amp = fmult(SIN_LUT[phase], 960)
        for i, sp in enumerate(sc.splats):
            ang = fmult(sp.y, twist_amp) & 255
            st = SIN_LUT[ang]
            ct = COS_LUT[ang]
            xn = to_int16(fmult_rol(sp.x, ct) + fmult_rol(sp.z, st))
            zn = to_int16(fmult_rol(sp.z, ct) - fmult_rol(sp.x, st))
            mod_splats.append((xn, sp.y, zn, sp.radius_q13, sp.color_idx, sp.opacity_q6, i & 15))

    elif vfx_mode == 3:  # WOBBLE
        p1 = phase
        p2 = (phase << 1) & 255
        rad_k = SIN_LUT[p2]
        for i, sp in enumerate(sc.splats):
            ay = (((sp.y << 2) & 0xFFFF) >> 8)
            ax = (((sp.x << 2) & 0xFFFF) >> 8)
            dx = fmult(SIN_LUT[(ay + p1) & 255], 5600)
            dy = fmult(SIN_LUT[(ax + p2) & 255], 4000)
            xn = to_int16(sp.x + dx)
            yn = to_int16(sp.y + dy)
            rn = to_int16(sp.radius_q13 + fmult(sp.radius_q13, rad_k))
            mod_splats.append((xn, yn, sp.z, rn, sp.color_idx, sp.opacity_q6, i & 15))

    elif vfx_mode == 4:  # SHATTER
        env = (32767 - COS_LUT[phase]) >> 1
        k_rad = env - (env >> 2)
        k_swirl = env
        for i, sp in enumerate(sc.splats):
            jx = to_int16(((i & 15) - 8) << 9)
            jy = to_int16((((i >> 4) & 15) - 8) << 9)
            xn = to_int16(sp.x + fmult_rol(sp.x, k_rad) + fmult(sp.z, k_swirl) + fmult(jx, env))
            yn = to_int16(sp.y + fmult_rol(sp.y, k_rad) + fmult(jy, env))
            zn = to_int16(sp.z + fmult_rol(sp.z, k_rad) - fmult(sp.x, k_swirl))
            rn = to_int16(sp.radius_q13 - fmult(sp.radius_q13, env))
            mod_splats.append((xn, yn, zn, rn, sp.color_idx, sp.opacity_q6, i & 15))

    elif vfx_mode == 5:  # SLICE
        cut_y = fmult(COS_LUT[phase], 24000)
        for i, sp in enumerate(sc.splats):
            diff = to_int16(cut_y - sp.y)
            if diff < 0:
                continue
            cidx = sp.color_idx
            op = sp.opacity_q6
            if diff < 1024:
                cidx = 1
                op = 64
            elif diff < 2304:
                cidx = 2
                op = 64
            mod_splats.append((sp.x, sp.y, sp.z, sp.radius_q13, cidx, op, i & 15))

    elif vfx_mode == 6:  # MORPH (Dual-Palette Zero-Pop Particle Crossfade!)
        next_idx = (scene_idx + 1) % len(sf.scenes)
        sc_b = sf.scenes[next_idx]
        if morph_cache is not None and scene_idx in morph_cache:
            pal_morph, remap_a, remap_b = morph_cache[scene_idx]
        else:
            pal_morph, remap_a, remap_b = build_morph_tables(
                sc.palette,
                [sp.color_idx for sp in sc.splats],
                sc_b.palette,
                [sp.color_idx for sp in sc_b.splats],
            )
            if morph_cache is not None:
                morph_cache[scene_idx] = (pal_morph, remap_a, remap_b)

        na = len(sc.splats)
        nb = len(sc_b.splats)
        nm = max(na, nb)
        sin_v = SIN_LUT[phase]
        t_q15 = (32767 - COS_LUT[phase]) >> 1
        arc_k = sin_v >> 1
        shrink_k = fmult_rol(sin_v, sin_v)
        d_q15 = t_q15 - 4096
        if d_q15 <= 0:
            blend_u = 0
        elif d_q15 >= 24576:
            blend_u = 256
        else:
            blend_u = fmult_rol(d_q15, 342)
        active_palette = pal_morph

        ia = 0
        ib = 0
        thresh = 0
        for i in range(nm):
            spa = sc.splats[ia]
            spb = sc_b.splats[ib]
            ia += 1
            if ia == na:
                ia = 0
            ib += 1
            if ib == nb:
                ib = 0

            xm = to_int16(spa.x + fmult_rol(to_int16(spb.x - spa.x), t_q15))
            ym = to_int16(spa.y + fmult_rol(to_int16(spb.y - spa.y), t_q15))
            zm = to_int16(spa.z + fmult_rol(to_int16(spb.z - spa.z), t_q15))
            rad_lerp = to_int16(spa.radius_q13 + fmult_rol(to_int16(spb.radius_q13 - spa.radius_q13), t_q15))
            rn = to_int16(rad_lerp - fmult(rad_lerp, shrink_k))

            xn = to_int16(xm + fmult(zm, arc_k))
            zn = to_int16(zm - fmult(xm, arc_k))

            if thresh < blend_u:
                cidx = remap_b[spb.color_idx]
                op = spb.opacity_q6
            else:
                cidx = remap_a[spa.color_idx]
                op = spa.opacity_q6
            thresh = (thresh + 73) & 255

            mod_splats.append((xn, ym, zn, rn, cidx, op, i & 15))
    else:
        raise ValueError(f"Unsupported vfx_mode: {vfx_mode}")

    # Stage 2: Exact SPEC.md §4 Transform, Project, Frustum Cull & LIFO Radix Sort
    r00, r01, r02, r10, r11, r12, r20, r21, r22 = rotation_matrix_q15(yaw_idx, pitch_idx)
    inv_z_lut = INV_Z_LUT if focal_px == FOCAL_PX else ref_render.build_inv_z_lut(focal_px)
    cx = width >> 1
    cy = height >> 1

    n = len(mod_splats)
    head = [-1] * 256
    nxt = [-1] * n
    proj_sx = [0] * n
    proj_sy = [0] * n
    proj_r = [0] * n

    for idx, (x, y, z, rad, cidx, op, orig15) in enumerate(mod_splats):
        vz_rel = to_int16(fmult(x, r20) + fmult(y, r21) + fmult(z, r22) + (cd - Z_NEAR))
        if vz_rel < 0:
            continue
        z_idx = ((vz_rel << 1) & 0xFFFF) >> 8

        iz = inv_z_lut[z_idx]
        r_px = fmult(rad, iz)
        if r_px < 1:
            r_px = 1
        elif r_px > MAX_R:
            r_px = MAX_R

        vx = to_int16(fmult(x, r00) + fmult(z, r02))
        sx = to_int16(cx + fmult(vx, iz))
        if sx + r_px < 0 or sx - r_px >= width:
            continue

        vy = to_int16(fmult(x, r10) + fmult(y, r11) + fmult(z, r12))
        sy = to_int16(cy - fmult(vy, iz))
        if sy + r_px < 0 or sy - r_px >= height:
            continue

        proj_sx[idx] = sx
        proj_sy[idx] = sy
        proj_r[idx] = r_px
        nxt[idx] = head[z_idx]
        head[z_idx] = idx

    # Stage 3: Exact SPEC.md §4 Back-to-Front Rasterizer
    fb = np.zeros((height, width), dtype=np.uint8)
    for z_idx in range(255, -1, -1):
        idx = head[z_idx]
        while idx != -1:
            _, _, _, _, cidx, op, orig15 = mod_splats[idx]
            sx = proj_sx[idx]
            sy = proj_sy[idx]
            if render_mode == 1:
                if 0 <= sx < width - 1 and 0 <= sy < height - 1:
                    fb[sy, sx] = cidx
                    fb[sy, sx + 1] = cidx
                    fb[sy + 1, sx] = cidx
                    fb[sy + 1, sx + 1] = cidx
            else:
                r_px = proj_r[idx]
                ox = orig15 & 3
                oy = (orig15 >> 2) & 3
                lut = GAUSS_LUTS[r_px]
                stride = 2 * r_px + 1
                for dy in range(-r_px, r_px + 1):
                    py = sy + dy
                    if py < 0 or py >= height:
                        continue
                    by = ((py + oy) & 3) * 4
                    row_off = (dy + r_px) * stride
                    fb_row = fb[py]
                    for dx in range(-r_px, r_px + 1):
                        px = sx + dx
                        if px < 0 or px >= width:
                            continue
                        g = lut[row_off + (dx + r_px)]
                        if g == 0:
                            continue
                        w = (op * g) >> 8
                        if w > BAYER4[by + ((px + ox) & 3)]:
                            fb_row[px] = cidx
            idx = nxt[idx]

    return fb, active_palette


def render_preview_grid(bin_path: Path, out_png: Path) -> None:
    """Render a 4-scene x 7-mode reference VFX preview grid to verify normals and VFX visually."""
    sf = read_splats_bin(bin_path)
    remap_cache: dict[int, bytes] = {}
    morph_cache: dict[int, Tuple[List[int], bytes, bytes]] = {}
    # Show dramatic peak phases for each mode so every effect is unmistakable
    mode_phases = [
        (0, 0),    # OFF
        (1, 64),   # RELIGHT (strong side light +X!)
        (2, 64),   # TWIST (peak helix!)
        (3, 48),   # WOBBLE (jelly wave + breathing!)
        (4, 96),   # SHATTER (exploding vortex!)
        (5, 64),   # SLICE (center MRI laser cross-section!)
        (6, 64),   # MORPH (50/50 dual-palette particle crossfade!)
    ]
    n_rows = len(sf.scenes)
    n_cols = len(mode_phases)
    scale = 2
    cw, ch = WIDTH * scale, HEIGHT * scale
    grid = Image.new("RGB", (n_cols * cw, n_rows * ch))

    for r_idx in range(n_rows):
        for c_idx, (m, ph) in enumerate(mode_phases):
            fb, pal = render_vfx_scene_indices(
                sf, r_idx, vfx_mode=m, vfx_phase=ph, light_remap_cache=remap_cache, morph_cache=morph_cache
            )
            rgb = indices_to_rgb(fb, pal)
            tile = Image.fromarray(rgb, mode="RGB").resize((cw, ch), Image.Resampling.NEAREST)
            grid.paste(tile, (c_idx * cw, r_idx * ch))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out_png)
    print(f"Saved VFX reference preview grid -> {out_png} ({grid.width}x{grid.height})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Enrich SPLATS.BIN with 5-5-5 normals & preview VFX modes")
    ap.add_argument("--bin", type=Path, default=ML_DIR / "out" / "splats.bin")
    ap.add_argument("--preview-out", type=Path, default=None, help="Optional PNG preview grid path")
    args = ap.parse_args()

    stats = enrich_splats_bin_inplace(args.bin)
    print(
        f"Enriched {args.bin} ({stats['bytes']:,} bytes, "
        f"orig_sha256={stats['orig_sha256']} -> enriched_sha256={stats['enriched_sha256']})"
    )
    for sc in stats["scenes"]:
        print(f"  Scene {sc['scene']}: {sc['name']:12s} | splats={sc['num_splats']:4d} | light_remap_sha256={sc['light_remap_sha256']}")

    if args.preview_out is not None:
        render_preview_grid(args.bin, args.preview_out)


if __name__ == "__main__":
    main()
