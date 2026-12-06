"""
Unit tests verifying SPEC.md v1 binary layout, GSU-2 FMULT/rotation math,
LIFO depth-bucket tie-breaking, and Bayer-dithered Gaussian PLOT semantics.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from ref_render import (
    BAYER4,
    CAM_DIST,
    FOCAL_PX,
    GAUSS_LUTS,
    HEIGHT,
    HUD_COLORS,
    INV_Z_LUT,
    SIN_LUT,
    WIDTH,
    Scene,
    Splat,
    bgr555_to_rgb888,
    fmult,
    read_splats_bin,
    render_scene_indices,
    rgb888_to_bgr555,
    rotation_matrix_q15,
    write_splats_bin,
)


def test_fmult_exact() -> None:
    assert fmult(16384, 32767) == 8191
    assert fmult(-16384, 32767) == -8192
    assert fmult(8192, 408) == 51
    assert fmult(-1, 1) == -1
    assert fmult(0, 32767) == 0


def test_rotation_matrix_bounds() -> None:
    for yaw in (0, 32, 64, 128, 192, 255):
        for pitch in (0, 16, 240):
            R = rotation_matrix_q15(yaw, pitch)
            for v in R:
                assert -32767 <= v <= 32767, f"Out of Q1.15 range: {v}"
            # Check near-orthonormality
            M = np.array(R, dtype=np.float64).reshape(3, 3) / 32767.0
            err = np.max(np.abs(M @ M.T - np.eye(3)))
            assert err < 2e-3, f"Rotation matrix not orthonormal (err={err})"


def test_luts_ranges() -> None:
    assert len(SIN_LUT) == 256
    assert len(INV_Z_LUT) == 256
    assert sum(len(t) for t in GAUSS_LUTS[1:]) == 5455
    for r in range(1, 16):
        t = GAUSS_LUTS[r]
        assert len(t) == (2 * r + 1) ** 2
        center = t[r * (2 * r + 1) + r]
        assert center == 64, f"Center of GAUSS_LUT[{r}] should be 64, got {center}"
        assert min(t) >= 0 and max(t) <= 64


def test_solid_core_and_lifo_tiebreak() -> None:
    """Two co-located solid splats in the same z_idx bucket: LIFO draws idx=1 first, idx=0 last (wins)."""
    pal = [0, HUD_COLORS[0], HUD_COLORS[1], HUD_COLORS[2]] + [rgb888_to_bgr555(i, i, i) for i in range(4, 256)]
    sp0 = Splat(x=0, y=0, z=0, radius_q13=1024, color_idx=10, opacity_q6=64, flags=0)
    sp1 = Splat(x=0, y=0, z=0, radius_q13=1024, color_idx=20, opacity_q6=64, flags=0)
    sc = Scene(name="TIEBREAK", bg_rgb555=0, palette=pal, splats=[sp0, sp1])

    fb = render_scene_indices(sc, yaw_idx=0, pitch_idx=0)
    # Center pixel (80, 64) has g=64, op=64 -> w=16 > max(BAYER4)=15 -> 100% solid!
    # LIFO pushes idx=0 then idx=1 -> draws idx=1 (color 20) first, then idx=0 (color 10) overwrites!
    assert fb[64, 80] == 10, f"Expected LIFO winner color 10, got {fb[64, 80]}"


def test_binary_roundtrip() -> None:
    pal = [0x1084, HUD_COLORS[0], HUD_COLORS[1], HUD_COLORS[2]] + [
        rgb888_to_bgr555((i * 3) & 255, (i * 5) & 255, (i * 7) & 255) for i in range(4, 256)
    ]
    splats = [
        Splat(x=-8192, y=4096, z=1234, radius_q13=900, color_idx=42, opacity_q6=64),
        Splat(x=8192, y=-4096, z=-1234, radius_q13=600, color_idx=255, opacity_q6=16),
    ]
    sc = Scene(name="TEST SCENE", bg_rgb555=0x1084, palette=pal, splats=splats)

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "test.bin"
        write_splats_bin(p, [sc])
        expected_size = 16 + 32 + 512 + 2 * 12
        assert p.stat().st_size == expected_size
        sf = read_splats_bin(p)
        assert sf.width == WIDTH and sf.height == HEIGHT
        assert sf.focal_px == FOCAL_PX and sf.cam_dist == CAM_DIST
        assert len(sf.scenes) == 1
        assert sf.scenes[0].name == "TEST SCENE"
        assert sf.scenes[0].splats == splats
        assert sf.scenes[0].palette == pal


def test_bgr555_roundtrip() -> None:
    c = rgb888_to_bgr555(255, 128, 0)
    r, g, b = bgr555_to_rgb888(c)
    assert r == 255 and 128 <= g <= 140 and b == 0


if __name__ == "__main__":
    test_fmult_exact()
    test_rotation_matrix_bounds()
    test_luts_ranges()
    test_solid_core_and_lifo_tiebreak()
    test_binary_roundtrip()
    test_bgr555_roundtrip()
    print("ALL SPEC TESTS PASSED!")
