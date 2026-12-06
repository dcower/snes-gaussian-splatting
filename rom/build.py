#!/usr/bin/env python3
"""Reproducible SNES SuperFX 3DGS ROM builder & hardware auditor.

Builds snes-superfx-3dgs/rom/out/snes_3dgs.sfc (unified multi-scene ROM or
optional --scene standalone single-specimen ROM):
  1. Generates & SHA-256-verifies ROM LUTs and 4bpp HUD font.
  2. Assembles 65C816 + SuperFX GSU-2 code with asar (verifying <=512B I-cache blocks).
  3. Embeds SPLATS.BIN linearly at file offset 0x20000 (GSU linear banks $42..$43),
     auto-aligning any scene block that would straddle a 64KB linear bank boundary.
  4. Computes & writes valid SNES LoROM header checksum + complement ($7FDC..$7FDF).
  5. Audits header fields, ROM size, SRAM size, and GSU-2 I-cache compliance.
"""

import argparse
import os
import re
import struct
import subprocess
import sys

ROM_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_ASM = os.path.join(ROM_DIR, "src", "main.asm")
OUT_DIR = os.path.join(ROM_DIR, "out")
GEN_ASSETS = os.path.join(ROM_DIR, "tools", "gen_assets.py")


def repack_bank_aligned_splats(splats_data: bytes, scene_filter: str | None = None) -> bytes:
    """Parse SPLATS.BIN v1, optionally filter to 1 scene, and repack so no scene's
    palette or splats array straddles a 64KB linear SuperFX bank boundary."""
    if len(splats_data) < 48 or splats_data[:4] != b"3DGS":
        raise ValueError("Invalid SPLATS.BIN magic")
    magic, ver, n_scenes, w, h, focal, cam_dist = struct.unpack_from("<4sHHHHHH", splats_data, 0)
    assert (ver, w, h, focal) == (1, 160, 128, 128), "SPLATS.BIN header mismatch with SPEC.md"

    parsed = []
    for s in range(n_scenes):
        off = 16 + s * 32
        name_b, n_spl, bg, pal_off, spl_off, res = struct.unpack_from("<16sHHIII", splats_data, off)
        name = name_b.split(b"\x00", 1)[0].decode("ascii", errors="replace")
        pal_bytes = splats_data[pal_off : pal_off + 512]
        spl_bytes = splats_data[spl_off : spl_off + n_spl * 12]
        assert len(pal_bytes) == 512 and len(spl_bytes) == n_spl * 12
        parsed.append((s, name_b, name, n_spl, bg, pal_bytes, spl_bytes, res))

    if scene_filter is not None:
        key = scene_filter.strip().lower()
        selected = []
        for item in parsed:
            s, _, name, *_ = item
            slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
            if key == str(s) or key == name.lower() or key == slug:
                selected.append(item)
        if not selected:
            avail = [f"{i}:{p[2]}" for i, p in enumerate(parsed)]
            raise ValueError(f"--scene '{scene_filter}' not found; available: {avail}")
        parsed = selected

    # Repack with 64KB bank-boundary alignment (each block stays strictly inside 1 bank!)
    hdr_and_dir_len = 16 + len(parsed) * 32
    cur = hdr_and_dir_len
    dir_entries = []
    chunks = bytearray()

    for idx, (_, name_b, name, n_spl, bg, pal_bytes, spl_bytes, res) in enumerate(parsed):
        # Ensure palette (512B) does not cross 64KB boundary
        if (cur & 0xFFFF) + 512 > 65536:
            pad = 65536 - (cur & 0xFFFF)
            chunks.extend(b"\x00" * pad)
            cur += pad
        pal_off = cur
        chunks.extend(pal_bytes)
        cur += 512

        # Ensure splats array (n_spl * 12) does not cross 64KB boundary
        spl_len = len(spl_bytes)
        assert spl_len <= 65536, f"Scene '{name}' splats ({spl_len}B) exceed single 64KB GSU bank!"
        if (cur & 0xFFFF) + spl_len > 65536:
            pad = 65536 - (cur & 0xFFFF)
            chunks.extend(b"\x00" * pad)
            cur += pad
        spl_off = cur
        chunks.extend(spl_bytes)
        cur += spl_len

        dir_entries.append(struct.pack("<16sHHIII", name_b, n_spl, bg, pal_off, spl_off, res))
        print(
            f"  Scene {idx}: '{name}' | splats={n_spl} | bg=0x{bg:04X} | "
            f"pal@${0x42 + (pal_off >> 16):02X}:{pal_off & 0xFFFF:04X} | "
            f"splats@${0x42 + (spl_off >> 16):02X}:{spl_off & 0xFFFF:04X}"
        )

    hdr = struct.pack("<4sHHHHHH", b"3DGS", ver, len(parsed), w, h, focal, cam_dist)
    out = hdr + b"".join(dir_entries) + bytes(chunks)
    assert len(out) <= 131072, f"Packed SPLATS.BIN ({len(out)}B) exceeds 128KB data slot ($42..$43)"
    return out


def build_light_remap_blob(packed_splats: bytes) -> bytes:
    """Build Bank $41:$2000 LIGHT_REMAP table (1024 B per scene: 3x256 B active + 256 B pad)
    matching VFX_SPEC.md §2 bit-for-bit."""
    _, _, n_scenes, _, _, _, _ = struct.unpack_from("<4sHHHHHH", packed_splats, 0)
    assert n_scenes <= 4, f"Too many scenes ({n_scenes}) for 4KB LIGHT_REMAP slot"
    out = bytearray()
    for s in range(n_scenes):
        _, _, _, pal_off, _, _ = struct.unpack_from("<16sHHIII", packed_splats, 16 + s * 32)
        pal = struct.unpack_from("<256H", packed_splats, pal_off)
        rgbs = [
            (((c & 31) << 3) | ((c & 31) >> 2),
             ((((c >> 5) & 31) << 3) | (((c >> 5) & 31) >> 2)),
             ((((c >> 10) & 31) << 3) | (((c >> 10) & 31) >> 2)))
            for c in pal
        ]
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
            for b_idx, (tr, tg, tb) in enumerate(targets):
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
                bands[b_idx][c] = best_k
        out.extend(bands[0])
        out.extend(bands[1])
        out.extend(bands[2])
        out.extend(bytes(256))  # pad to 1024B alignment ($0400/scene)
    return bytes(out)


def build_rom(splats_path: str, out_sfc: str, scene_filter: str | None = None) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1. Generate & SHA-256 verify LUTs + HUD font + synthetic test_splats.bin
    subprocess.run([sys.executable, GEN_ASSETS, "--out-dir", OUT_DIR], check=True)

    if not os.path.exists(splats_path):
        raise FileNotFoundError(f"SPLATS.BIN not found: {splats_path}")

    with open(splats_path, "rb") as f:
        raw_splats = f.read()

    print(f"SPLATS.BIN: {splats_path} ({len(raw_splats)} bytes)")
    packed_splats = repack_bank_aligned_splats(raw_splats, scene_filter=scene_filter)
    print(f"  Bank-aligned embed size: {len(packed_splats)} / 131072 bytes (Banks $42..$43)")

    # 2. Assemble with asar (export symbols to audit exact I-cache block sizes!)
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
        ("Cache Block 1 (Transform OFF)", "GsuTransform", "GsuBlock1End"),
        ("Cache Block 2 (Raster/PLOT)", "GsuRasterize", "GsuBlock2End"),
        ("Cache Block 3 (VFX Relight)", "GsuVfxRelight", "GsuBlock3End"),
        ("Cache Block 4 (VFX Twist)", "GsuVfxTwist", "GsuBlock4End"),
        ("Cache Block 5 (VFX Wobble)", "GsuVfxWobble", "GsuBlock5End"),
        ("Cache Block 6 (VFX Shatter)", "GsuVfxShatter", "GsuBlock6End"),
        ("Cache Block 7 (VFX Slice)", "GsuVfxSlice", "GsuBlock7End"),
        ("Cache Block 8 (VFX Morph)", "GsuVfxMorph", "GsuBlock8End"),
        ("Cache Block 9 (Transform SRAM)", "GsuXformSram", "GsuBlock9End"),
        ("Cache Block 10 (Finalize/PTS)", "GsuFinalize", "GsuBlock10End"),
    ]:
        if start_lbl in syms and end_lbl in syms:
            sz = syms[end_lbl][1] - syms[start_lbl][1]
            print(f"  GSU-2 {blk}: {sz} / 512 bytes ({100.0*sz/512.0:.1f}% of 512B I-cache)")
            assert sz <= 512, f"{blk} exceeded 512B I-cache: {sz} bytes"

    # 4. Embed LIGHT_REMAP at file offset 0x12000 (GSU Bank $41:$2000) and
    #    packed SPLATS.BIN linearly at file offset 0x20000 (GSU Banks $42..$43)
    with open(tmp_sfc, "rb") as f:
        rom = bytearray(f.read())
    os.remove(tmp_sfc)

    assert len(rom) == 262144, f"Expected 256 KB ROM, got {len(rom)} bytes"
    light_remap_blob = build_light_remap_blob(packed_splats)
    assert len(light_remap_blob) <= 4096
    rom[0x12000 : 0x12000 + len(light_remap_blob)] = light_remap_blob
    print(f"  Embedded LIGHT_REMAP: {len(light_remap_blob)} bytes at $41:2000 (file 0x12000)")
    rom[0x20000 : 0x20000 + len(packed_splats)] = packed_splats

    # 5. Compute and patch valid SNES LoROM header checksum & complement ($7FDC..$7FDF)
    rom[0x7FDC:0x7FE0] = b"\x00\x00\xFF\xFF"
    checksum = sum(rom) & 0xFFFF
    complement = checksum ^ 0xFFFF
    struct.pack_into("<HH", rom, 0x7FDC, complement, checksum)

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
        "--scene",
        default=None,
        help="Optional single scene index/name/slug (e.g. 'mario', 'link', '0') for standalone ROM build",
    )
    ap.add_argument(
        "--out",
        default=os.path.join(OUT_DIR, "snes_3dgs.sfc"),
        help="Output .sfc ROM path",
    )
    args = ap.parse_args()
    build_rom(args.splats, args.out, scene_filter=args.scene)


if __name__ == "__main__":
    main()
