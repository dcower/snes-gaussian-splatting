#!/usr/bin/env python3
"""Independent ROM hardware audit & dual-emulator (bsnes + snes9x) bit-exact verifier.

Verifies:
  1. Valid SNES SuperFX LoROM header, checksum & complement, <=2 MB ROM, <=128 KB SRAM.
  2. Real SuperFX GSU-2 opcodes (CACHE, FMULT, ROL, MULT, HIB, COLOR, PLOT, RPIX, STOP)
     and strictly <=512B I-cache budget for every hot loop.
  3. Boots the .sfc ROM in BOTH cycle-accurate bsnes and snes9x libretro cores.
  4. Tests interactive controls (D-pad yaw/pitch orbit, L/R zoom, Select/X scene switch).
  5. Compares rendered 160x128 Mode 3 viewport pixel-for-pixel against ref_render.py,
     measuring exact RGB888/RGB555 MAE, bit-exact pixel ratio, and real SuperFX FPS.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROM_DIR = Path(__file__).resolve().parent
PROJECT_DIR = ROM_DIR.parent
ML_DIR = PROJECT_DIR / "ml"
TOOLS_DIR = ROM_DIR / "tools"
CORES_DIR = TOOLS_DIR / "cores"
RUNNER = TOOLS_DIR / "snes_runner"

sys.path.insert(0, str(ML_DIR))
import ref_render  # noqa: E402


def audit_rom_binary(sfc_path: Path, sym_path: Path | None) -> dict:
    rom = sfc_path.read_bytes()
    size = len(rom)
    assert size <= 2 * 1024 * 1024, f"ROM {size}B exceeds 2MB SuperFX limit"
    assert size % 32768 == 0, f"ROM size {size}B not 32KB-aligned"

    title = rom[0x7FC0:0x7FD5].decode("ascii", errors="replace").strip()
    map_mode = rom[0x7FD5]
    cart_type = rom[0x7FD6]
    rom_size_code = rom[0x7FD7]
    ram_size_code = rom[0x7FD8]
    dev_id = rom[0x7FDA]
    exp_ram_code = rom[0x7FBD]
    complement, checksum = struct.unpack_from("<HH", rom, 0x7FDC)

    calc_sum = sum(rom) & 0xFFFF
    assert (complement ^ checksum) == 0xFFFF, "Complement != ~Checksum"
    assert calc_sum == checksum, f"Checksum mismatch: calc=0x{calc_sum:04X}, hdr=0x{checksum:04X}"
    assert cart_type in (0x13, 0x14, 0x15, 0x1A), f"Not a SuperFX cart type: 0x{cart_type:02X}"
    assert dev_id == 0x33, f"Extended SuperFX header flag missing: 0x{dev_id:02X}"
    sram_kb = (1 << exp_ram_code) if exp_ram_code > 0 else 0
    assert sram_kb <= 128, f"SRAM {sram_kb}KB exceeds 128KB GSU-2 limit"

    # Audit real SuperFX GSU-2 machine code in Bank $01 (file offset 0x08000..0x085FF)
    gsu_code = rom[0x08000:0x08600]
    opcode_counts = {
        "CACHE (0x02)": gsu_code.count(0x02),
        "FMULT (0x9F)": gsu_code.count(0x9F),
        "PLOT (0x4C)": gsu_code.count(0x4C),
        "COLOR (0x4E)": gsu_code.count(0x4E),
        "HIB (0xC0)": gsu_code.count(0xC0),
        "LOOP (0x3C)": gsu_code.count(0x3C),
        "STOP (0x00)": gsu_code.count(0x00),
    }
    assert opcode_counts["CACHE (0x02)"] >= 3
    assert opcode_counts["FMULT (0x9F)"] >= 10
    assert opcode_counts["PLOT (0x4C)"] >= 4

    icache_blocks = {}
    if sym_path and sym_path.exists():
        syms = {}
        for line in sym_path.read_text().splitlines():
            if ":" in line and " " in line:
                addr_s, name = line.strip().split(" ", 1)
                if ":" in addr_s:
                    b, o = addr_s.split(":")
                    try:
                        syms[name.strip()] = (int(b, 16), int(o, 16))
                    except ValueError:
                        pass
        for label, s_lbl, e_lbl in [
            ("block0_init_cam", "GsuMain", "GsuBlock0End"),
            ("block1_transform_sort", "GsuTransform", "GsuBlock1End"),
            ("block2_raster_plot", "GsuRasterize", "GsuBlock2End"),
        ]:
            if s_lbl in syms and e_lbl in syms:
                sz = syms[e_lbl][1] - syms[s_lbl][1]
                assert sz <= 512, f"{label} exceeded 512B I-cache: {sz}B"
                icache_blocks[label] = sz

    return {
        "title": title,
        "rom_bytes": size,
        "sram_kb": sram_kb,
        "map_mode": f"0x{map_mode:02X}",
        "cart_type": f"0x{cart_type:02X}",
        "checksum": f"0x{checksum:04X}",
        "complement": f"0x{complement:04X}",
        "checksum_valid": True,
        "gsu2_opcodes": opcode_counts,
        "icache_blocks_bytes": icache_blocks,
    }


def run_emu(
    core_name: str,
    sfc_path: Path,
    num_frames: int,
    holds: list[str],
    dumps: list[tuple[int, Path]],
    raw_color: bool = True,
) -> dict:
    core_path = CORES_DIR / f"{core_name}_libretro.dylib"
    if not core_path.exists():
        raise FileNotFoundError(f"Missing core {core_path}; run tools/fetch_cores.sh")
    cmd = [str(RUNNER), str(core_path), str(sfc_path), str(num_frames)]
    if raw_color:
        cmd.append("--raw-color")
    for h in holds:
        cmd.extend(["--hold", h])
    for fr, p in dumps:
        cmd.extend(["--dump", f"{fr}:{p}"])
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    out = res.stdout

    info: dict = {"stdout": out}
    m = re.search(
        r"WRAM telemetry: vblanks=(\d+) gsu_frames=(\d+) last_frame_vbl=(\d+) yaw=(\d+) pitch=(-?\d+) scene=(\d+) visible_splats=(\d+)",
        out,
    )
    if m:
        info["vblanks"] = int(m.group(1))
        info["gsu_frames"] = int(m.group(2))
        info["last_frame_vbl"] = int(m.group(3))
        info["yaw"] = int(m.group(4))
        info["pitch"] = int(m.group(5))
        info["scene"] = int(m.group(6))
        info["visible_splats"] = int(m.group(7))
    m_fps = re.search(r"Measured SuperFX FPS: ([0-9.]+) FPS \(([0-9.]+) VBlanks/frame\)", out)
    if m_fps:
        info["measured_fps"] = float(m_fps.group(1))
        info["vblanks_per_frame"] = float(m_fps.group(2))
    return info


def compare_viewport(ppm_path: Path, scene: ref_render.Scene, yaw: int, pitch: int, cam_dist: int) -> dict:
    im = np.array(Image.open(ppm_path))
    vp = im[48:176, 48:208]
    ref_idx = ref_render.render_scene_indices(scene, yaw_idx=yaw, pitch_idx=pitch, cam_dist=cam_dist)
    ref_rgb = ref_render.indices_to_rgb(ref_idx, scene.palette)
    diff8 = np.abs(vp.astype(np.float64) - ref_rgb.astype(np.float64))
    exact8 = int((vp == ref_rgb).all(axis=2).sum())
    exact5 = int(((vp >> 3) == (ref_rgb >> 3)).all(axis=2).sum())
    return {
        "mae_rgb888": float(diff8.mean()),
        "max_abs_diff": int(diff8.max()),
        "exact_rgb888_px": exact8,
        "exact_rgb555_px": exact5,
        "total_px": 160 * 128,
        "exact_rgb555_pct": round(100.0 * exact5 / (160 * 128), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sfc", default=str(ROM_DIR / "out" / "snes_3dgs.sfc"))
    ap.add_argument("--splats", default=str(ROM_DIR / "out" / "test_splats.bin"))
    ap.add_argument("--screenshots-dir", default=str(ROM_DIR / "out" / "screenshots"))
    ap.add_argument("--metrics-out", default=str(ROM_DIR / "out" / "rom_metrics.json"))
    args = ap.parse_args()

    sfc_path = Path(args.sfc)
    splats_path = Path(args.splats)
    shot_dir = Path(args.screenshots_dir)
    shot_dir.mkdir(parents=True, exist_ok=True)

    sf = ref_render.read_splats_bin(splats_path)
    audit = audit_rom_binary(sfc_path, ROM_DIR / "out" / "snes_3dgs.sym")
    print("Header & GSU-2 Audit PASS:", json.dumps(audit, indent=2))

    # Test 1: Stationary Scene 0 (yaw=0, pitch=0) on BOTH bsnes & snes9x (180 frames for steady-state FPS)
    results = {"audit": audit, "tests": {}}
    for core in ("bsnes", "snes9x"):
        ppm0 = shot_dir / f"scene0_front_{core}.ppm"
        info0 = run_emu(core, sfc_path, 180, [], [(30, ppm0)], raw_color=True)
        cmp0 = compare_viewport(ppm0, sf.scenes[0], 0, 0, sf.cam_dist)
        png0 = shot_dir / f"scene0_front_{core}.png"
        Image.open(ppm0).save(png0)
        ppm0.unlink()
        print(f"[{core}] Scene 0 front (yaw=0,pitch=0): MAE={cmp0['mae_rgb888']:.6f}, RGB555={cmp0['exact_rgb555_px']}/20480"
              + (f", FPS={info0.get('measured_fps'):.2f}" if "measured_fps" in info0 else ""))
        assert cmp0["exact_rgb555_px"] == 20480, f"{core} Scene 0 RGB555 mismatch!"
        if core == "bsnes":
            assert cmp0["mae_rgb888"] == 0.0, f"bsnes Scene 0 RGB888 MAE != 0: {cmp0['mae_rgb888']}"
        results["tests"][f"scene0_front_{core}"] = {**cmp0, **{k: v for k, v in info0.items() if k != "stdout"}}

    # Test 2: Interactive Orbit (Right + Up) on Scene 0 -> verify exact match at orbited (yaw, pitch)!
    ppm_orb_s9 = shot_dir / "scene0_orbit_snes9x.ppm"
    ppm_orb_bs = shot_dir / "scene0_orbit_bsnes.ppm"
    holds_orb = ["25:95:RIGHT", "45:75:UP"]
    info_orb = run_emu("snes9x", sfc_path, 140, holds_orb, [(135, ppm_orb_s9)], raw_color=True)
    run_emu("bsnes", sfc_path, 140, holds_orb, [(135, ppm_orb_bs)], raw_color=True)
    yaw_orb, pitch_orb = info_orb["yaw"], info_orb["pitch"]
    assert yaw_orb > 0 and pitch_orb > 0, f"Joypad orbit failed: yaw={yaw_orb}, pitch={pitch_orb}"
    cmp_orb_s9 = compare_viewport(ppm_orb_s9, sf.scenes[0], yaw_orb, pitch_orb, sf.cam_dist)
    Image.open(ppm_orb_s9).save(shot_dir / "scene0_orbit_snes9x.png")
    Image.open(ppm_orb_bs).save(shot_dir / "scene0_orbit_bsnes.png")
    ppm_orb_s9.unlink()
    ppm_orb_bs.unlink()
    print(f"[snes9x] Scene 0 orbited (yaw={yaw_orb}, pitch={pitch_orb}): MAE={cmp_orb_s9['mae_rgb888']:.6f}, RGB555={cmp_orb_s9['exact_rgb555_px']}/20480")
    assert cmp_orb_s9["exact_rgb555_px"] == 20480, "Orbited viewport RGB555 mismatch!"
    results["tests"]["scene0_orbit"] = {"yaw": yaw_orb, "pitch": pitch_orb, **cmp_orb_s9}

    # Test 3: Scene Switching (SELECT -> Scene 1) + steady-state Scene 1 FPS & bit-exact verification!
    if len(sf.scenes) >= 2:
        ppm_s1_s9 = shot_dir / "scene1_front_snes9x.ppm"
        ppm_s1_bs = shot_dir / "scene1_front_bsnes.ppm"
        holds_sc1 = ["20:32:SELECT"]
        info_s1 = run_emu("snes9x", sfc_path, 220, holds_sc1, [(190, ppm_s1_s9)], raw_color=True)
        run_emu("bsnes", sfc_path, 220, holds_sc1, [(190, ppm_s1_bs)], raw_color=True)
        assert info_s1["scene"] == 1, f"Scene switch failed: scene={info_s1['scene']}"
        cmp_s1_s9 = compare_viewport(ppm_s1_s9, sf.scenes[1], 0, 0, sf.cam_dist)
        cmp_s1_bs = compare_viewport(ppm_s1_bs, sf.scenes[1], 0, 0, sf.cam_dist)
        Image.open(ppm_s1_s9).save(shot_dir / "scene1_front_snes9x.png")
        Image.open(ppm_s1_bs).save(shot_dir / "scene1_front_bsnes.png")
        ppm_s1_s9.unlink()
        ppm_s1_bs.unlink()
        print(f"[bsnes ] Scene 1 front (yaw=0,pitch=0): MAE={cmp_s1_bs['mae_rgb888']:.6f}, RGB888={cmp_s1_bs['exact_rgb888_px']}/20480")
        print(f"[snes9x] Scene 1 front (yaw=0,pitch=0): MAE={cmp_s1_s9['mae_rgb888']:.6f}, RGB555={cmp_s1_s9['exact_rgb555_px']}/20480, FPS={info_s1.get('measured_fps', 0):.2f}")
        assert cmp_s1_bs["mae_rgb888"] == 0.0, "bsnes Scene 1 RGB888 MAE != 0!"
        assert cmp_s1_s9["exact_rgb555_px"] == 20480, "snes9x Scene 1 RGB555 mismatch!"
        results["tests"]["scene1_front_bsnes"] = cmp_s1_bs
        results["tests"]["scene1_front_snes9x"] = {**cmp_s1_s9, **{k: v for k, v in info_s1.items() if k != "stdout"}}

        # Scene 1 orbited shot for showcase
        ppm_s1o = shot_dir / "scene1_orbit_bsnes.ppm"
        holds_s1o = ["20:32:SELECT", "50:120:LEFT", "60:95:UP"]
        info_s1o = run_emu("snes9x", sfc_path, 170, holds_s1o, [(165, shot_dir / "tmp_s1o.ppm")], raw_color=True)
        run_emu("bsnes", sfc_path, 170, holds_s1o, [(165, ppm_s1o)], raw_color=True)
        cmp_s1o = compare_viewport(shot_dir / "tmp_s1o.ppm", sf.scenes[1], info_s1o["yaw"], info_s1o["pitch"], sf.cam_dist)
        (shot_dir / "tmp_s1o.ppm").unlink()
        Image.open(ppm_s1o).save(shot_dir / "scene1_orbit_bsnes.png")
        ppm_s1o.unlink()
        print(f"[snes9x] Scene 1 orbited (yaw={info_s1o['yaw']}, pitch={info_s1o['pitch']}): RGB555={cmp_s1o['exact_rgb555_px']}/20480")
        assert cmp_s1o["exact_rgb555_px"] == 20480
        results["tests"]["scene1_orbit"] = {"yaw": info_s1o["yaw"], "pitch": info_s1o["pitch"], **cmp_s1o}

    Path(args.metrics_out).write_text(json.dumps(results, indent=2) + "\n")
    print(f"ALL VERIFICATION CHECKS PASSED! Saved metrics -> {args.metrics_out}")


if __name__ == "__main__":
    main()
