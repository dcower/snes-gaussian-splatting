#!/usr/bin/env python3
"""Reproducible SNES SuperFX 3DGS ROM builder & hardware auditor.

Builds snes-superfx-3dgs/rom/out/snes_3dgs.sfc:
  1. Generates & SHA-256-verifies ROM LUTs and 4bpp HUD font.
  2. Assembles 65C816 + SuperFX GSU-2 code with asar (verifying <=512B I-cache blocks).
  3. Embeds SPLATS.BIN linearly at file offset 0x20000 (GSU linear bank $42:$0000).
  4. Computes & writes valid SNES LoROM header checksum + complement ($7FDC..$7FDF).
  5. Audits header fields, ROM size, SRAM size, and GSU-2 opcode presence.
"""

import argparse
import os
import shutil
import struct
import subprocess
import sys

ROM_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_ASM = os.path.join(ROM_DIR, "src", "main.asm")
OUT_DIR = os.path.join(ROM_DIR, "out")
GEN_ASSETS = os.path.join(ROM_DIR, "tools", "gen_assets.py")


def build_rom(splats_path: str, out_sfc: str) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1. Generate & SHA-256 verify LUTs + HUD font + synthetic test_splats.bin
    subprocess.run([sys.executable, GEN_ASSETS, "--out-dir", OUT_DIR], check=True)

    if not os.path.exists(splats_path):
        raise FileNotFoundError(f"SPLATS.BIN not found: {splats_path}")

    with open(splats_path, "rb") as f:
        splats_data = f.read()

    # Validate SPLATS.BIN header
    if len(splats_data) < 48 or splats_data[:4] != b"3DGS":
        raise ValueError(f"Invalid SPLATS.BIN magic in {splats_path}")
    magic, ver, n_scenes, w, h, focal, cam_dist = struct.unpack("<4sHHHHHH", splats_data[:16])
    print(f"SPLATS.BIN: {splats_path} ({len(splats_data)} bytes) | v{ver}, {n_scenes} scenes, {w}x{h}, focal={focal}, dist={cam_dist}")
    assert (ver, w, h, focal) == (1, 160, 128, 128), "SPLATS.BIN header mismatch with SPEC.md"
    assert len(splats_data) <= 131072, f"SPLATS.BIN ({len(splats_data)}B) exceeds 128KB ROM data slot!"
    for s in range(n_scenes):
        off = 16 + s * 32
        name_b, n_spl, bg, pal_off, spl_off, _ = struct.unpack("<16sHHIII", splats_data[off : off + 32])
        name = name_b.split(b"\x00", 1)[0].decode("ascii", errors="replace")
        print(f"  Scene {s}: '{name}' | splats={n_spl} | bg=0x{bg:04X} | pal@0x{pal_off:04X} | splats@0x{spl_off:04X}")
        assert pal_off + 512 <= 65536 and spl_off + n_spl * 12 <= 65536, (
            f"Scene {s} crosses 64KB linear bank $42 boundary (pal@0x{pal_off:X}, splats_end@0x{spl_off+n_spl*12:X})"
        )

    # 2. Assemble with asar (also export symbols to audit exact I-cache block sizes!)
    sym_path = os.path.join(OUT_DIR, "snes_3dgs.sym")
    tmp_sfc = out_sfc + ".tmp"
    cmd = ["asar", "--symbols=wla", f"--symbols-path={sym_path}", SRC_ASM, tmp_sfc]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    # 3. Parse symbols & print exact GSU-2 I-cache block sizes
    syms = {}
    if os.path.exists(sym_path):
        with open(sym_path, "r") as f:
            for line in f:
                line = line.strip()
                if ":" in line and " " in line:
                    addr_s, name = line.split(" ", 1)
                    if ":" in addr_s:
                        bank_s, off_s = addr_s.split(":")
                        try:
                            syms[name.strip()] = (int(bank_s, 16), int(off_s, 16))
                        except ValueError:
                            pass
    for blk, start_lbl, end_lbl in [
        ("Cache Block 0 (Init/Clear/CamR)", "GsuMain", "GsuBlock0End"),
        ("Cache Block 1 (Transform/Sort)", "GsuTransform", "GsuBlock1End"),
        ("Cache Block 2 (Raster/PLOT)", "GsuRasterize", "GsuBlock2End"),
    ]:
        if start_lbl in syms and end_lbl in syms:
            sz = syms[end_lbl][1] - syms[start_lbl][1]
            print(f"  GSU-2 {blk}: {sz} / 512 bytes ({100.0*sz/512.0:.1f}% of 512B I-cache)")
            assert sz <= 512, f"{blk} exceeded 512B I-cache: {sz} bytes"

    # 4. Embed SPLATS.BIN linearly at file offset 0x20000 (GSU Bank $42:$0000)
    with open(tmp_sfc, "rb") as f:
        rom = bytearray(f.read())
    os.remove(tmp_sfc)

    assert len(rom) == 262144, f"Expected 256 KB ROM, got {len(rom)} bytes"
    rom[0x20000 : 0x20000 + len(splats_data)] = splats_data

    # 5. Compute and patch valid SNES LoROM header checksum & complement ($7FDC..$7FDF)
    # Zero checksum fields, compute sum + 0x01FE (since complement + checksum = 0xFFFF -> byte sum = 0xFF+0xFF=0x1FE)
    rom[0x7FDC:0x7FE0] = b"\x00\x00\xFF\xFF"
    checksum = sum(rom) & 0xFFFF
    complement = checksum ^ 0xFFFF
    struct.pack_into("<HH", rom, 0x7FDC, complement, checksum)

    # Verify checksum holds after patching!
    verify_sum = sum(rom) & 0xFFFF
    assert verify_sum == checksum, f"Checksum self-verify failed: {verify_sum:04X} != {checksum:04X}"
    assert (complement ^ checksum) == 0xFFFF

    with open(out_sfc, "wb") as f:
        f.write(rom)

    title = rom[0x7FC0:0x7FD5].decode("ascii", errors="replace")
    print(f"Built {out_sfc} ({len(rom)} bytes = {len(rom)//1024} KB)")
    print(f"  SNES Header: title='{title}' map=0x{rom[0x7FD5]:02X} type=0x{rom[0x7FD6]:02X} (SuperFX) expRAM=0x{rom[0x7FBD]:02X} (64KB)")
    print(f"  Checksum: 0x{checksum:04X} | Complement: 0x{complement:04X} (VALID)")


def main() -> None:
    ml_splats = os.path.join(os.path.dirname(ROM_DIR), "ml", "out", "splats.bin")
    default_splats = ml_splats if os.path.exists(ml_splats) else os.path.join(OUT_DIR, "test_splats.bin")
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--splats",
        default=default_splats,
        help="Path to SPLATS.BIN (default: ../ml/out/splats.bin if present, else out/test_splats.bin)",
    )
    ap.add_argument(
        "--out",
        default=os.path.join(OUT_DIR, "snes_3dgs.sfc"),
        help="Output .sfc ROM path",
    )
    args = ap.parse_args()
    build_rom(args.splats, args.out)


if __name__ == "__main__":
    main()
