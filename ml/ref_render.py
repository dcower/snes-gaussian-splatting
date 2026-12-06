"""
Bit-exact Python fixed-point reference renderer & SPLATS.BIN codec
for the SNES SuperFX (GSU-2) 3D Gaussian Splatting cartridge.

Implements SPEC.md (v1, locked in board #12 + #14) bit-for-bit:
  - 160x128 Mode 3 8bpp framebuffer
  - Exact GSU-2 FMULT, Q2.14 world coords, Q3.13 view coords, INV_Z_LUT[256]
  - LIFO 256-bucket radix sort (z_idx = (vz - 8192) >> 7)
  - Precomputed GAUSS_LUT[1..15] (0..64) + MULT/HIB + Bayer 4x4 with per-splat (ox, oy)
"""

from __future__ import annotations

import argparse
import hashlib
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
from PIL import Image

# Locked constants (SPEC.md v1)
MAGIC = b"3DGS"
VERSION = 1
WIDTH = 160
HEIGHT = 128
CX = WIDTH // 2
CY = HEIGHT // 2
FOCAL_PX = 128
CAM_DIST = 20480  # 2.5 in Q3.13 (1.0 = 8192)
Z_NEAR = 8192     # 1.0 in Q3.13
Z_STEP = 128      # >> 7
MAX_R = 15
HUD_COLORS = (0x7FFF, 0x03FF, 0x39CE)  # indices 1, 2, 3

BAYER4 = (
    0, 8, 2, 10,
    12, 4, 14, 6,
    3, 11, 1, 9,
    15, 7, 13, 5,
)


def build_sin_lut() -> List[int]:
    return [int(round(math.sin(i * 2.0 * math.pi / 256.0) * 32767.0)) for i in range(256)]


def build_inv_z_lut(focal_px: int = FOCAL_PX) -> List[int]:
    return [
        min(32767, int(round(focal_px * 65536.0 / (Z_NEAR + i * Z_STEP + 64.0))))
        for i in range(256)
    ]


def build_gauss_luts() -> List[List[int]]:
    """Return list indexed by r in 0..15; entry 0 is empty, r=1..15 has (2r+1)^2 uint8s in 0..64."""
    luts: List[List[int]] = [[]]
    for r in range(1, MAX_R + 1):
        r_eff = r + 0.5
        r_eff2 = r_eff * r_eff
        table: List[int] = []
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                d2 = dx * dx + dy * dy
                if d2 > r_eff2:
                    g = 0
                else:
                    g = int(round(64.0 * math.exp(-2.0 * d2 / r_eff2)))
                    g = max(0, min(64, g))
                table.append(g)
        luts.append(table)
    return luts


SIN_LUT = build_sin_lut()
COS_LUT = [SIN_LUT[(i + 64) & 255] for i in range(256)]
INV_Z_LUT = build_inv_z_lut(FOCAL_PX)
GAUSS_LUTS = build_gauss_luts()


def to_int16(v: int) -> int:
    v &= 0xFFFF
    return v - 65536 if v >= 32768 else v


def fmult(a: int, b: int) -> int:
    """Exact SuperFX GSU-2 FMULT: (int16(a) * int16(b)) >> 16 (arithmetic right shift)."""
    return (to_int16(a) * to_int16(b)) >> 16


def rotation_matrix_q15(yaw_idx: int, pitch_idx: int) -> Tuple[int, ...]:
    """Exact GSU-2 FMULT;ROL camera rotation matrix R = Rx(pitch) @ Ry(yaw) in Q1.15."""
    sy = SIN_LUT[yaw_idx & 255]
    cy = COS_LUT[yaw_idx & 255]
    sp = SIN_LUT[pitch_idx & 255]
    cp = COS_LUT[pitch_idx & 255]

    r00 = cy
    r01 = 0
    r02 = sy
    r10 = (sp * sy) >> 15
    r11 = cp
    r12 = (-sp * cy) >> 15
    r20 = (-cp * sy) >> 15
    r21 = sp
    r22 = (cp * cy) >> 15
    return (r00, r01, r02, r10, r11, r12, r20, r21, r22)


def rgb888_to_bgr555(r: int, g: int, b: int) -> int:
    return ((int(b) >> 3) << 10) | ((int(g) >> 3) << 5) | (int(r) >> 3)


def bgr555_to_rgb888(c: int) -> Tuple[int, int, int]:
    r5 = c & 31
    g5 = (c >> 5) & 31
    b5 = (c >> 10) & 31
    return ((r5 << 3) | (r5 >> 2), (g5 << 3) | (g5 >> 2), (b5 << 3) | (b5 >> 2))


@dataclass
class Splat:
    x: int           # int16 Q2.14 (1.0 = 16384)
    y: int           # int16 Q2.14
    z: int           # int16 Q2.14
    radius_q13: int  # int16 Q3.13 (2*sigma_world * 8192)
    color_idx: int   # uint8 (4..255)
    opacity_q6: int  # uint8 (4..64)
    flags: int = 0   # uint16 (0)


@dataclass
class Scene:
    name: str
    bg_rgb555: int
    palette: List[int]  # 256 uint16 BGR555
    splats: List[Splat]


@dataclass
class SplatsFile:
    width: int
    height: int
    focal_px: int
    cam_dist: int
    scenes: List[Scene]


def write_splats_bin(path: Path, scenes: Sequence[Scene], width: int = WIDTH, height: int = HEIGHT,
                     focal_px: int = FOCAL_PX, cam_dist: int = CAM_DIST) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    num_scenes = len(scenes)
    header_size = 16
    dir_size = num_scenes * 32
    cursor = header_size + dir_size

    scene_dir = bytearray()
    scene_data = bytearray()

    for sc in scenes:
        assert len(sc.palette) == 256, f"Palette must have 256 entries, got {len(sc.palette)}"
        pal_offset = cursor + len(scene_data)
        for c in sc.palette:
            scene_data += struct.pack("<H", c & 0x7FFF)

        splats_offset = cursor + len(scene_data)
        for sp in sc.splats:
            assert 4 <= sp.color_idx <= 255, f"color_idx {sp.color_idx} outside 4..255"
            assert 4 <= sp.opacity_q6 <= 64, f"opacity_q6 {sp.opacity_q6} outside 4..64"
            scene_data += struct.pack(
                "<hhhhBBH",
                to_int16(sp.x),
                to_int16(sp.y),
                to_int16(sp.z),
                to_int16(sp.radius_q13),
                sp.color_idx,
                sp.opacity_q6,
                sp.flags,
            )

        name_bytes = sc.name.encode("ascii")[:16].ljust(16, b"\x00")
        scene_dir += struct.pack(
            "<16sHHIII",
            name_bytes,
            len(sc.splats),
            sc.bg_rgb555 & 0x7FFF,
            pal_offset,
            splats_offset,
            0,
        )

    header = struct.pack(
        "<4sHHHHHH",
        MAGIC,
        VERSION,
        num_scenes,
        width,
        height,
        focal_px,
        cam_dist,
    )
    path.write_bytes(bytes(header) + bytes(scene_dir) + bytes(scene_data))


def read_splats_bin(path: Path) -> SplatsFile:
    raw = path.read_bytes()
    magic, version, num_scenes, width, height, focal_px, cam_dist = struct.unpack_from("<4sHHHHHH", raw, 0)
    assert magic == MAGIC, f"Bad magic {magic!r}"
    assert version == VERSION, f"Unsupported version {version}"

    scenes: List[Scene] = []
    for i in range(num_scenes):
        name_b, num_splats, bg_rgb555, pal_off, splats_off, _res = struct.unpack_from(
            "<16sHHIII", raw, 16 + i * 32
        )
        name = name_b.split(b"\x00", 1)[0].decode("ascii")
        palette = list(struct.unpack_from("<256H", raw, pal_off))
        splats: List[Splat] = []
        for j in range(num_splats):
            x, y, z, rad, cidx, op, flg = struct.unpack_from("<hhhhBBH", raw, splats_off + j * 12)
            splats.append(Splat(x=x, y=y, z=z, radius_q13=rad, color_idx=cidx, opacity_q6=op, flags=flg))
        scenes.append(Scene(name=name, bg_rgb555=bg_rgb555, palette=palette, splats=splats))

    return SplatsFile(width=width, height=height, focal_px=focal_px, cam_dist=cam_dist, scenes=scenes)


def render_scene_indices(
    scene: Scene,
    yaw_idx: int = 0,
    pitch_idx: int = 0,
    width: int = WIDTH,
    height: int = HEIGHT,
    focal_px: int = FOCAL_PX,
    cam_dist: int = CAM_DIST,
) -> np.ndarray:
    """
    Bit-exact fixed-point SuperFX GSU-2 rasterizer returning uint8 palette index buffer (H, W).
    Matches SPEC.md v1 line-for-line.
    """
    r00, r01, r02, r10, r11, r12, r20, r21, r22 = rotation_matrix_q15(yaw_idx, pitch_idx)
    inv_z_lut = INV_Z_LUT if focal_px == FOCAL_PX else build_inv_z_lut(focal_px)
    cx = width >> 1
    cy = height >> 1

    n = len(scene.splats)
    head = [-1] * 256
    nxt = [-1] * n
    proj_sx = [0] * n
    proj_sy = [0] * n
    proj_r = [0] * n

    for idx, sp in enumerate(scene.splats):
        vx = fmult(sp.x, r00) + fmult(sp.y, r01) + fmult(sp.z, r02)
        vy = fmult(sp.x, r10) + fmult(sp.y, r11) + fmult(sp.z, r12)
        vz = fmult(sp.x, r20) + fmult(sp.y, r21) + fmult(sp.z, r22) + cam_dist

        if vz < Z_NEAR:
            continue
        z_idx = (vz - Z_NEAR) >> 7
        if z_idx > 255:
            continue

        iz = inv_z_lut[z_idx]
        sx = cx + fmult(vx, iz)
        sy = cy - fmult(vy, iz)
        r_px = fmult(sp.radius_q13, iz)
        if r_px < 1:
            r_px = 1
        elif r_px > MAX_R:
            r_px = MAX_R

        proj_sx[idx] = sx
        proj_sy[idx] = sy
        proj_r[idx] = r_px

        nxt[idx] = head[z_idx]
        head[z_idx] = idx

    fb = np.zeros((height, width), dtype=np.uint8)
    splats = scene.splats
    gauss_luts = GAUSS_LUTS
    bayer4 = BAYER4

    for z_idx in range(255, -1, -1):
        idx = head[z_idx]
        while idx != -1:
            sp = splats[idx]
            sx = proj_sx[idx]
            sy = proj_sy[idx]
            r_px = proj_r[idx]
            cidx = sp.color_idx
            op = sp.opacity_q6
            ox = idx & 3
            oy = (idx >> 2) & 3
            lut = gauss_luts[r_px]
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
                    if w > bayer4[by + ((px + ox) & 3)]:
                        fb_row[px] = cidx

            idx = nxt[idx]

    return fb


def indices_to_rgb(fb: np.ndarray, palette: Sequence[int]) -> np.ndarray:
    """Convert uint8 index buffer (H, W) to RGB888 uint8 (H, W, 3) via SNES BGR555 palette."""
    lut = np.array([bgr555_to_rgb888(c) for c in palette], dtype=np.uint8)
    return lut[fb]


def render_scene_rgb(
    scene: Scene,
    yaw_idx: int = 0,
    pitch_idx: int = 0,
    width: int = WIDTH,
    height: int = HEIGHT,
    focal_px: int = FOCAL_PX,
    cam_dist: int = CAM_DIST,
) -> Tuple[np.ndarray, np.ndarray]:
    fb = render_scene_indices(scene, yaw_idx, pitch_idx, width, height, focal_px, cam_dist)
    return fb, indices_to_rgb(fb, scene.palette)


def lut_checksums() -> dict:
    """Return SHA-256 prefixes of the canonical ROM LUTs for cross-checking with GSU-2 assembly."""
    sin_b = struct.pack("<256h", *SIN_LUT)
    invz_b = struct.pack("<256h", *INV_Z_LUT)
    gauss_b = bytes(g for r in range(1, MAX_R + 1) for g in GAUSS_LUTS[r])
    return {
        "sin_lut_sha256": hashlib.sha256(sin_b).hexdigest()[:16],
        "inv_z_lut_sha256": hashlib.sha256(invz_b).hexdigest()[:16],
        "gauss_lut_bytes": len(gauss_b),
        "gauss_lut_sha256": hashlib.sha256(gauss_b).hexdigest()[:16],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Bit-exact SNES SuperFX 3DGS reference renderer")
    parser.add_argument("--bin", type=Path, required=True, help="Path to splats.bin")
    parser.add_argument("--scene", type=int, default=0, help="Scene index")
    parser.add_argument("--yaw", type=int, default=0, help="Yaw index (0..255)")
    parser.add_argument("--pitch", type=int, default=0, help="Pitch index (0..255, signed mod 256)")
    parser.add_argument("--out", type=Path, required=True, help="Output PNG path")
    parser.add_argument("--scale", type=int, default=1, help="Nearest-neighbor upscale factor")
    parser.add_argument("--dump-raw", type=Path, default=None, help="Optional raw 160x128 uint8 index dump")
    args = parser.parse_args()

    sf = read_splats_bin(args.bin)
    sc = sf.scenes[args.scene]
    fb, rgb = render_scene_rgb(sc, args.yaw, args.pitch, sf.width, sf.height, sf.focal_px, sf.cam_dist)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(rgb, mode="RGB")
    if args.scale > 1:
        img = img.resize((sf.width * args.scale, sf.height * args.scale), Image.Resampling.NEAREST)
    img.save(args.out)
    if args.dump_raw is not None:
        args.dump_raw.parent.mkdir(parents=True, exist_ok=True)
        args.dump_raw.write_bytes(fb.tobytes())
    sha = hashlib.sha256(fb.tobytes()).hexdigest()[:16]
    print(f"Rendered scene={args.scene} ({sc.name}) yaw={args.yaw} pitch={args.pitch} -> {args.out} (fb_sha256={sha})")


if __name__ == "__main__":
    main()
