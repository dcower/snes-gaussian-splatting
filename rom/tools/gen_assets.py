#!/usr/bin/env python3
"""Generate ROM LUTs (bit-exact with SPEC.md), 4bpp HUD font, and synthetic test splats.bin."""

import argparse
import hashlib
import math
import os
import struct

EXPECTED_SHA = {
    "SIN_LUT": "e6ba60bf7f71eb7a",
    "INV_Z_LUT": "0dd131111b1f0398",
    "GAUSS_LUT": "5419c3686b4350ea",
}

BAYER4 = [
    0, 8, 2, 10,
    12, 4, 14, 6,
    3, 11, 1, 9,
    15, 7, 13, 5,
]

# Compact 8x8 monochrome bitmap font (ASCII 32..95, 64 glyphs), 1 byte/row MSB-left
FONT_8X8 = {
    ' ': [0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00],
    '!': [0x18,0x18,0x18,0x18,0x18,0x00,0x18,0x00],
    '"': [0x6C,0x6C,0x24,0x00,0x00,0x00,0x00,0x00],
    '#': [0x24,0x7E,0x24,0x24,0x7E,0x24,0x00,0x00],
    '$': [0x18,0x3E,0x58,0x3C,0x1A,0x7C,0x18,0x00],
    '%': [0x62,0x64,0x08,0x10,0x26,0x46,0x00,0x00],
    '&': [0x38,0x44,0x38,0x4A,0x44,0x3A,0x00,0x00],
    "'": [0x18,0x18,0x10,0x00,0x00,0x00,0x00,0x00],
    '(': [0x0C,0x18,0x30,0x30,0x30,0x18,0x0C,0x00],
    ')': [0x30,0x18,0x0C,0x0C,0x0C,0x18,0x30,0x00],
    '*': [0x00,0x66,0x3C,0xFF,0x3C,0x66,0x00,0x00],
    '+': [0x00,0x18,0x18,0x7E,0x18,0x18,0x00,0x00],
    ',': [0x00,0x00,0x00,0x00,0x00,0x18,0x18,0x30],
    '-': [0x00,0x00,0x00,0x7E,0x00,0x00,0x00,0x00],
    '.': [0x00,0x00,0x00,0x00,0x00,0x18,0x18,0x00],
    '/': [0x02,0x04,0x08,0x10,0x20,0x40,0x00,0x00],
    '0': [0x3C,0x66,0x6E,0x76,0x66,0x66,0x3C,0x00],
    '1': [0x18,0x38,0x18,0x18,0x18,0x18,0x7E,0x00],
    '2': [0x3C,0x66,0x06,0x1C,0x30,0x60,0x7E,0x00],
    '3': [0x3C,0x66,0x06,0x1C,0x06,0x66,0x3C,0x00],
    '4': [0x0C,0x1C,0x3C,0x6C,0x7E,0x0C,0x0C,0x00],
    '5': [0x7E,0x60,0x7C,0x06,0x06,0x66,0x3C,0x00],
    '6': [0x3C,0x60,0x7C,0x66,0x66,0x66,0x3C,0x00],
    '7': [0x7E,0x66,0x0C,0x18,0x18,0x18,0x18,0x00],
    '8': [0x3C,0x66,0x66,0x3C,0x66,0x66,0x3C,0x00],
    '9': [0x3C,0x66,0x66,0x3E,0x06,0x0C,0x38,0x00],
    ':': [0x00,0x18,0x18,0x00,0x18,0x18,0x00,0x00],
    ';': [0x00,0x18,0x18,0x00,0x18,0x18,0x30,0x00],
    '<': [0x06,0x0C,0x18,0x30,0x18,0x0C,0x06,0x00],
    '=': [0x00,0x00,0x7E,0x00,0x7E,0x00,0x00,0x00],
    '>': [0x60,0x30,0x18,0x0C,0x18,0x30,0x60,0x00],
    '?': [0x3C,0x66,0x06,0x0C,0x18,0x00,0x18,0x00],
    '@': [0x3C,0x66,0x6E,0x6A,0x6E,0x60,0x3C,0x00],
    'A': [0x18,0x3C,0x66,0x66,0x7E,0x66,0x66,0x00],
    'B': [0x7C,0x66,0x66,0x7C,0x66,0x66,0x7C,0x00],
    'C': [0x3C,0x66,0x60,0x60,0x60,0x66,0x3C,0x00],
    'D': [0x78,0x6C,0x66,0x66,0x66,0x6C,0x78,0x00],
    'E': [0x7E,0x60,0x60,0x78,0x60,0x60,0x7E,0x00],
    'F': [0x7E,0x60,0x60,0x78,0x60,0x60,0x60,0x00],
    'G': [0x3C,0x66,0x60,0x6E,0x66,0x66,0x3E,0x00],
    'H': [0x66,0x66,0x66,0x7E,0x66,0x66,0x66,0x00],
    'I': [0x3C,0x18,0x18,0x18,0x18,0x18,0x3C,0x00],
    'J': [0x1E,0x0C,0x0C,0x0C,0x6C,0x6C,0x38,0x00],
    'K': [0x66,0x6C,0x78,0x70,0x78,0x6C,0x66,0x00],
    'L': [0x60,0x60,0x60,0x60,0x60,0x60,0x7E,0x00],
    'M': [0x63,0x77,0x7F,0x6B,0x63,0x63,0x63,0x00],
    'N': [0x66,0x76,0x7E,0x7E,0x6E,0x66,0x66,0x00],
    'O': [0x3C,0x66,0x66,0x66,0x66,0x66,0x3C,0x00],
    'P': [0x7C,0x66,0x66,0x7C,0x60,0x60,0x60,0x00],
    'Q': [0x3C,0x66,0x66,0x66,0x6A,0x6C,0x36,0x00],
    'R': [0x7C,0x66,0x66,0x7C,0x6C,0x66,0x66,0x00],
    'S': [0x3C,0x66,0x60,0x3C,0x06,0x66,0x3C,0x00],
    'T': [0x7E,0x18,0x18,0x18,0x18,0x18,0x18,0x00],
    'U': [0x66,0x66,0x66,0x66,0x66,0x66,0x3C,0x00],
    'V': [0x66,0x66,0x66,0x66,0x66,0x3C,0x18,0x00],
    'W': [0x63,0x63,0x63,0x6B,0x7F,0x77,0x63,0x00],
    'X': [0x66,0x66,0x3C,0x18,0x3C,0x66,0x66,0x00],
    'Y': [0x66,0x66,0x66,0x3C,0x18,0x18,0x18,0x00],
    'Z': [0x7E,0x06,0x0C,0x18,0x30,0x60,0x7E,0x00],
    '[': [0x3C,0x30,0x30,0x30,0x30,0x30,0x3C,0x00],
    '\\': [0x40,0x20,0x10,0x08,0x04,0x02,0x00,0x00],
    ']': [0x3C,0x0C,0x0C,0x0C,0x0C,0x0C,0x3C,0x00],
    '^': [0x18,0x3C,0x66,0x00,0x00,0x00,0x00,0x00],
    '_': [0x00,0x00,0x00,0x00,0x00,0x00,0x7E,0x00],
}


def generate_luts(out_path: str) -> None:
    sin_lut = [int(round(math.sin(i * 2.0 * math.pi / 256.0) * 32767.0)) for i in range(256)]
    inv_z_lut = [
        min(32767, int(round(128.0 * 65536.0 / (8192.0 + i * 128.0 + 64.0))))
        for i in range(256)
    ]

    sin_bytes = struct.pack("<256h", *sin_lut)
    inv_z_bytes = struct.pack("<256h", *inv_z_lut)

    # GAUSS_LUT for r = 1..15, concatenated
    gauss_chunks = []
    gauss_offsets = [0]  # r = 0 unused
    base_off = 0x0440  # $41:0440 start of GAUSS_DATA
    cur_off = base_off
    for r in range(1, 16):
        gauss_offsets.append(cur_off)
        r_eff = r + 0.5
        r_eff2 = r_eff * r_eff
        chunk = bytearray()
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                d2 = dx * dx + dy * dy
                if d2 > r_eff2:
                    g = 0
                else:
                    g = int(round(64.0 * math.exp(-2.0 * d2 / r_eff2)))
                    g = max(0, min(64, g))
                chunk.append(g)
        gauss_chunks.append(bytes(chunk))
        cur_off += len(chunk)

    gauss_bytes = b"".join(gauss_chunks)
    assert len(gauss_bytes) == 5455, f"Unexpected GAUSS_LUT len: {len(gauss_bytes)}"

    # Verify canonical SHA-256 prefixes against SPEC.md / @snes-ml
    for name, data in [
        ("SIN_LUT", sin_bytes),
        ("INV_Z_LUT", inv_z_bytes),
        ("GAUSS_LUT", gauss_bytes),
    ]:
        h = hashlib.sha256(data).hexdigest()[:16]
        exp = EXPECTED_SHA[name]
        assert h == exp, f"{name} SHA-256 mismatch: got {h}, expected {exp}"
        print(f"Verified {name} SHA-256 prefix: {h} (EXACT MATCH)")

    # Layout in Bank $41:
    # $0000..$01FF (512B): SIN_LUT[256] (int16 LE)
    # $0200..$03FF (512B): INV_Z_LUT[256] (int16 LE)
    # $0400..$041F ( 32B): GAUSS_OFF[16] (uint16 LE, byte addr in $41)
    # $0420..$043F ( 32B): BAYER4_DUP[4][8] (each row duplicated twice for branchless load)
    # $0440..$198E (5455B): GAUSS_DATA (r=1..15)
    bayer_dup = bytearray()
    for row in range(4):
        rvals = BAYER4[row * 4 : row * 4 + 4]
        bayer_dup.extend(rvals)
        bayer_dup.extend(rvals)

    blob = bytearray()
    blob.extend(sin_bytes)                           # $0000 (512B)
    blob.extend(inv_z_bytes)                         # $0200 (512B)
    blob.extend(struct.pack("<16H", *gauss_offsets)) # $0400 (32B)
    blob.extend(bayer_dup)                           # $0420 (32B)
    assert len(blob) == base_off
    blob.extend(gauss_bytes)                         # $0440 (5455B)

    with open(out_path, "wb") as f:
        f.write(blob)
    print(f"Wrote {out_path} ({len(blob)} bytes)")


def generate_speed_luts(out_path: str) -> None:
    """Generate Bank $41:$3000..$55FF (9,728 B) zero-quality-loss speed LUTs:
      $41:3000..$381F (2,080 B): THRESH_BAYER_DUP[65][32] — bytes 0..6 = exact g > T <=> ((op*g)>>8) > BAYER4,
                                                            byte 7 = s_band (0=none, 1..21)
      $41:3820..$383F (   32 B): ROW_ID_OFF[16] (u16 LE)  — start row_id for radius r=1..15
      $41:4000..$55FF (5,632 B): SPAN_PACKED[22][256]     — (k << 4) | nz_pad per (s_band=0..21, row_id=0..254)
                                                            where nz_pad in 0..15, k = s_rad+1 in {0, 2..15} (solid_w >= 3)
    """
    # 1. THRESH_BAYER_DUP[65][32] (bytes 0..6 = duplicated Bayer thresholds; byte 7 = s_band 0..21!)
    row_max_b = [max(BAYER4[row * 4 : row * 4 + 4]) for row in range(4)]
    assert row_max_b == [10, 14, 11, 15]
    thresh_blob = bytearray()
    for op in range(65):
        for row in range(4):
            for col in range(7):
                b = BAYER4[row * 4 + (col & 3)]
                if op == 0:
                    t = 255
                else:
                    min_g = (256 * (b + 1) + op - 1) // op
                    t = min(255, min_g - 1)
                for g in range(65):
                    assert (g > t) == (((op * g) >> 8) > b), f"THRESH mismatch op={op} b={b} g={g} t={t}"
                thresh_blob.append(t)
            bmax = row_max_b[row]
            t_solid = 255 if op == 0 else min(255, ((256 * (bmax + 1) + op - 1) // op) - 1)
            if t_solid >= 64:
                s_band = 0
            else:
                assert 43 <= t_solid <= 63, f"Unexpected t_solid={t_solid}"
                s_band = (t_solid - 43) + 1
            thresh_blob.append(s_band)
    assert len(thresh_blob) == 65 * 32

    # 2. Reconstruct exact GAUSS_DATA rows to build R_META[16] (gauss_off:u16, row_id_off:u16) & SPAN_PACKED[22][256]
    r_meta = bytearray(16 * 4)  # r=0 unused
    all_rows: list[tuple[int, int, list[int], int]] = []

    cur_gauss_off = 0x0440
    cur_row_id = 0
    for r in range(1, 16):
        struct.pack_into("<HH", r_meta, r * 4, cur_gauss_off, cur_row_id)
        r_eff = r + 0.5
        r_eff2 = r_eff * r_eff
        stride = 2 * r + 1
        for dy in range(-r, r + 1):
            g_vals = []
            for dx in range(-r, r + 1):
                d2 = dx * dx + dy * dy
                if d2 > r_eff2:
                    g = 0
                else:
                    g = max(0, min(64, int(round(64.0 * math.exp(-2.0 * d2 / r_eff2)))))
                g_vals.append(g)
            nz_indices = [i for i, g in enumerate(g_vals) if g > 0]
            assert nz_indices
            nz_pad = nz_indices[0]
            nz_w = nz_indices[-1] - nz_pad + 1
            assert nz_indices[-1] == stride - 1 - nz_pad
            assert all(g_vals[i] > 0 for i in range(nz_pad, nz_pad + nz_w))
            assert all(g_vals[i] == 0 for i in range(0, nz_pad))
            assert all(g_vals[i] == 0 for i in range(nz_pad + nz_w, stride))
            assert 0 <= nz_pad <= 15
            all_rows.append((r, dy, g_vals, nz_pad))
            cur_gauss_off += stride
            cur_row_id += 1
    assert cur_row_id == 255
    assert cur_gauss_off == 0x0440 + 5455

    # 3. SPAN_PACKED[22][256] at $41:4000..$55FF
    # Page 0 (s_band=0): k=0, low nibble = nz_pad
    # Pages 1..21 (s_band=1..21 -> t_solid=43..63): high nibble = k (s_rad+1 if s_rad>=1, else 0), low nibble = nz_pad
    span_packed = bytearray()
    for s_band in range(22):
        page = bytearray(256)
        for rid, (r, dy, g_vals, nz_pad) in enumerate(all_rows):
            k = 0
            if s_band > 0:
                t_solid = 42 + s_band
                if g_vals[r] > t_solid:
                    s_rad = 0
                    while s_rad + 1 <= r and g_vals[r + s_rad + 1] > t_solid:
                        s_rad += 1
                    # Only emit 3-zone solid core when solid_w = 2*s_rad + 1 >= 5 (guaranteed net cycle win!)
                    if s_rad >= 2:
                        k = s_rad + 1
                        assert 3 <= k <= 15
                        for dx in range(-s_rad, s_rad + 1):
                            assert g_vals[r + dx] > t_solid
                        assert r - s_rad >= nz_pad
            page[rid] = (k << 4) | nz_pad
        span_packed.extend(page)
    assert len(span_packed) == 22 * 256

    # Assemble exact Bank $41:$3000..$55FF layout
    blob = bytearray()
    blob.extend(thresh_blob)                                 # +$0000 ($3000..$381F, 2080 B)
    blob.extend(r_meta)                                      # +$0820 ($3820..$385F,   64 B)
    blob.extend(bytes(0x1000 - len(blob)))                   # pad to +$1000 ($4000)
    assert len(blob) == 0x1000
    blob.extend(span_packed)                                 # +$1000 ($4000..$55FF, 5632 B)
    assert len(blob) == 0x2600

    with open(out_path, "wb") as f:
        f.write(blob)
    print(f"Wrote {out_path} ({len(blob)} bytes, verified 100% bit-exact THRESH + 1-byte SPAN_PACKED)")


def encode_4bpp_tile(pixel_rows: list[str]) -> bytes:
    """Encode an 8x8 hex-char grid ('.'=0, '1'-'9','A'-'F'=1..15) into a 32-byte SNES 4bpp tile."""
    assert len(pixel_rows) == 8, f"Expected 8 rows, got {len(pixel_rows)}"
    bp01 = bytearray()
    bp23 = bytearray()
    for y in range(8):
        row = pixel_rows[y]
        assert len(row) == 8, f"Row {y} has len {len(row)} != 8: {row!r}"
        p0 = p1 = p2 = p3 = 0
        for x, ch in enumerate(row):
            c = 0 if ch == "." else int(ch, 16)
            bit = 0x80 >> x
            if c & 1:
                p0 |= bit
            if c & 2:
                p1 |= bit
            if c & 4:
                p2 |= bit
            if c & 8:
                p3 |= bit
        bp01.append(p0)
        bp01.append(p1)
        bp23.append(p2)
        bp23.append(p3)
    return bytes(bp01) + bytes(bp23)


def make_font_tile_on_panel(rows: list[int], fg: int, bg: int = 4, shadow: int = 5) -> bytes:
    """Render an 8x8 glyph with crisp 1px bottom-right drop shadow on a solid panel color."""
    grid = [[bg] * 8 for _ in range(8)]
    # Drop shadow (+1x, +1y)
    for y in range(7):
        bits = rows[y]
        for x in range(7):
            if bits & (0x80 >> x):
                grid[y + 1][x + 1] = shadow
    # Foreground glyph
    for y in range(8):
        bits = rows[y]
        for x in range(8):
            if bits & (0x80 >> x):
                grid[y][x] = fg
    hex_rows = ["".join(f"{c:X}" if c else "." for c in r) for r in grid]
    return encode_4bpp_tile(hex_rows)


def make_pill_4tiles(
    text: str,
    fill: str,
    hi: str,
    lo: str,
    fg: str = "1",
    shadow: str = "5",
    panel: str = "4",
) -> list[bytes]:
    """Render a sleek 32x8 (4-tile) rounded illuminated hardware pill badge with centered mini-text."""
    # Mini 3x5 pixel font for ultra-crisp pill labels
    MINI = {
        " ": ["...", "...", "...", "...", "..."],
        "0": ["111", "1.1", "1.1", "1.1", "111"],
        "1": [".1.", "11.", ".1.", ".1.", "111"],
        "2": ["111", "..1", "111", "1..", "111"],
        "3": ["111", "..1", ".11", "..1", "111"],
        "9": ["111", "1.1", "111", "..1", "111"],
        "A": [".1.", "1.1", "111", "1.1", "1.1"],
        "D": ["11.", "1.1", "1.1", "1.1", "11."],
        "G": ["111", "1..", "1.1", "1.1", "111"],
        "H": ["1.1", "1.1", "111", "1.1", "1.1"],
        "L": ["1..", "1..", "1..", "1..", "111"],
        "O": ["111", "1.1", "1.1", "1.1", "111"],
        "P": ["111", "1.1", "111", "1..", "1.."],
        "S": ["111", "1..", "111", "..1", "111"],
        "T": ["111", ".1.", ".1.", ".1.", ".1."],
        "U": ["1.1", "1.1", "1.1", "1.1", "111"],
    }
    w = 32
    grid = [[panel] * w for _ in range(8)]
    # Rounded pill body: x=1..30, y=0..6, drop shadow y=7
    for x in range(2, w - 2):
        grid[0][x] = hi
        grid[6][x] = lo
        grid[7][x] = shadow
    for y in range(1, 6):
        grid[y][1] = hi
        grid[y][w - 2] = lo
        for x in range(2, w - 2):
            grid[y][x] = fill
    # Specular corner dots & right shadow
    grid[1][2] = hi
    grid[5][w - 3] = lo
    grid[6][w - 2] = shadow
    grid[7][w - 3] = shadow

    # Render centered text (each char 3px + 2px spacing, or 4px pitch)
    s = text.strip()
    pitch = 5 if len(s) <= 4 else 4
    total_w = len(s) * pitch - (pitch - 3)
    start_x = (w - total_w) // 2
    for i, ch in enumerate(s):
        glyph = MINI[ch]
        gx = start_x + i * pitch
        for ry in range(5):
            for rx in range(3):
                if glyph[ry][rx] == "1":
                    if ry + 2 < 7 and gx + rx + 1 < w - 1:
                        grid[ry + 2][gx + rx + 1] = shadow
        for ry in range(5):
            for rx in range(3):
                if glyph[ry][rx] == "1":
                    grid[ry + 1][gx + rx] = fg

    tiles = []
    for t in range(4):
        rows = ["".join(grid[y][t * 8 : (t + 1) * 8]) for y in range(8)]
        tiles.append(encode_4bpp_tile(rows))
    return tiles


def generate_hud_font(out_path: str) -> None:
    """Generate 256 SNES 4bpp tiles (8,192 bytes) for the 1993 Argonaut/Nintendo SuperFX HUD:
      - Tile    0     : Transparent blank (viewport & outer navy margin)
      - Tiles   1..63 : ASCII 33..95 in Pure White (1) + drop-shadow (5) on Dark Panel (4)
      - Tile   64     : Solid Dark Slate Panel fill (4)
      - Tiles  65..127: ASCII 33..95 in SuperFX Gold (2) + drop-shadow (5) on Dark Panel (4)
      - Tile  128     : Solid Dark Slate Panel fill (4)
      - Tiles 129..191: ASCII 33..95 in Ice-Silver (15) + drop-shadow (5) on Dark Panel (4)
      - Tiles 192..255: Beveled CRT frame, side hardware trim, panel bevels, colored SNES buttons,
                        SuperFX emblem, live LEDs, and illuminated mode pills.
    """
    out = bytearray()

    # Bank 0 (Tiles 0..63): White on Panel (Tile 0 stays strictly transparent!)
    out.extend(bytes(32))  # Tile 0: transparent
    for code in range(33, 96):
        out.extend(make_font_tile_on_panel(FONT_8X8.get(chr(code), [0] * 8), fg=1))

    # Bank 1 (Tiles 64..127): Gold on Panel (Tile 64 = solid panel fill 4)
    out.extend(encode_4bpp_tile(["44444444"] * 8))
    for code in range(33, 96):
        out.extend(make_font_tile_on_panel(FONT_8X8.get(chr(code), [0] * 8), fg=2))

    # Bank 2 (Tiles 128..191): Ice-Silver (15) on Panel (Tile 128 = solid panel fill 4)
    out.extend(encode_4bpp_tile(["44444444"] * 8))
    for code in range(33, 96):
        out.extend(make_font_tile_on_panel(FONT_8X8.get(chr(code), [0] * 8), fg=15))

    assert len(out) == 192 * 32

    # ---- Tiles 192..210: CRT Viewport Bevel & Side Trim (SAFE COLORS 0, 1, 2, 3 ONLY!) ----
    safe_chrome = [
        # 192 ($C0): CRT Top Bevel Rail (outer specular 1, steel body 3, inner dark lip)
        [
            "........",
            "........",
            "11111111",
            "33333333",
            "33333333",
            "3.3.3.3.",
            "........",
            "33333333",
        ],
        # 193 ($C1): CRT Bottom Bevel Rail (inner catch-light 1, steel body 3, outer shadow)
        [
            "11111111",
            "........",
            "3.3.3.3.",
            "33333333",
            "33333333",
            "33333333",
            "........",
            "........",
        ],
        # 194 ($C2): CRT Left Bevel Rail
        [
            "..1333.3",
            "..133..3",
            "..1333.3",
            "..133..3",
            "..1333.3",
            "..133..3",
            "..1333.3",
            "..133..3",
        ],
        # 195 ($C3): CRT Right Bevel Rail
        [
            "1.3333..",
            "1..333..",
            "1.3333..",
            "1..333..",
            "1.3333..",
            "1..333..",
            "1.3333..",
            "1..333..",
        ],
        # 196 ($C4): CRT Top-Left Riveted Gold/Steel Corner Bracket
        [
            "........",
            ".2222222",
            ".2111111",
            ".2131333",
            ".2133333",
            ".21333.3",
            ".2133...",
            ".2133..3",
        ],
        # 197 ($C5): CRT Top-Right Riveted Gold/Steel Corner Bracket
        [
            "........",
            "2222222.",
            "1111112.",
            "3331332.",
            "3333332.",
            "3.33332.",
            "...3332.",
            "3..3332.",
        ],
        # 198 ($C6): CRT Bottom-Left Riveted Gold/Steel Corner Bracket
        [
            ".2133..1",
            ".2133...",
            ".21333.3",
            ".2133333",
            ".2131333",
            ".2333333",
            ".2222222",
            "........",
        ],
        # 199 ($C7): CRT Bottom-Right Riveted Gold/Steel Corner Bracket
        [
            "1..3332.",
            "...3332.",
            "3.33332.",
            "3333332.",
            "3331332.",
            "3333332.",
            "2222222.",
            "........",
        ],
        # 200 ($C8): CRT Top Center Hardware Notch Left
        [
            "........",
            "......22",
            "11111112",
            "33333322",
            "33333333",
            "3.3.3.3.",
            "........",
            "33333333",
        ],
        # 201 ($C9): CRT Top Center Hardware Notch Right
        [
            "........",
            "22......",
            "21111111",
            "22333333",
            "33333333",
            "3.3.3.3.",
            "........",
            "33333333",
        ],
        # 202 ($CA): CRT Bottom Center Hardware Notch Left
        [
            "11111111",
            "........",
            "3.3.3.3.",
            "33333333",
            "33333322",
            "33333322",
            "......22",
            "........",
        ],
        # 203 ($CB): CRT Bottom Center Hardware Notch Right
        [
            "11111111",
            "........",
            "3.3.3.3.",
            "33333333",
            "22333333",
            "22333333",
            "22......",
            "........",
        ],
        # 204 ($CC): Side Hardware Trim Top Cap
        [
            "........",
            "........",
            "..133...",
            "..3.3...",
            "...3....",
            "...3....",
            "...3....",
            "...3....",
        ],
        # 205 ($CD): Side Hardware Trim Vertical Rib
        [
            "...3....",
            "...3....",
            "...3....",
            "..33....",
            "...3....",
            "...3....",
            "...3....",
            "...3....",
        ],
        # 206 ($CE): Side Hardware Trim Gold Center Accent
        [
            "...3....",
            "...3....",
            "..222...",
            "..212...",
            "..222...",
            "...3....",
            "...3....",
            "...3....",
        ],
        # 207 ($CF): Side Hardware Trim Bottom Cap
        [
            "...3....",
            "...3....",
            "...3....",
            "...3....",
            "..3.3...",
            "..333...",
            "........",
            "........",
        ],
        # 208 ($D0): Vertical Meter Segment — Dim/Unfilled
        [
            "...3....",
            "..3.3...",
            "..3.3...",
            "..3.3...",
            "..3.3...",
            "..3.3...",
            "...3....",
            "...3....",
        ],
        # 209 ($D1): Vertical Meter Segment — Active Gold LED
        [
            "...3....",
            "..212...",
            "..222...",
            "..222...",
            "..222...",
            "..222...",
            "...3....",
            "...3....",
        ],
        # 210 ($D2): Vertical Meter Segment — Active White Pulse
        [
            "...3....",
            "..111...",
            "..111...",
            "..111...",
            "..111...",
            "..111...",
            "...3....",
            "...3....",
        ],
    ]
    for tile in safe_chrome:
        out.extend(encode_4bpp_tile(tile))

    # ---- Tiles 211..234: Panel Chrome, Colored SNES Buttons, Emblem, LEDs (Full 16 Colors!) ----
    rich_chrome = [
        # 211 ($D3): Panel Top Bevel Edge (bottom 2px of row: 7 highlight, 6 gunmetal)
        [
            "........",
            "........",
            "........",
            "........",
            "........",
            "........",
            "77777777",
            "66666666",
        ],
        # 212 ($D4): Panel Top-Left Corner Cap (col 0)
        [
            "........",
            "........",
            "........",
            "........",
            "........",
            "........",
            "......77",
            ".....766",
        ],
        # 213 ($D5): Panel Top-Right Corner Cap (col 31)
        [
            "........",
            "........",
            "........",
            "........",
            "........",
            "........",
            "77......",
            "665.....",
        ],
        # 214 ($D6): Panel Left Edge Cap (col 0)
        [
            ".....764",
            ".....764",
            ".....764",
            ".....764",
            ".....764",
            ".....764",
            ".....764",
            ".....764",
        ],
        # 215 ($D7): Panel Right Edge Cap (col 31)
        [
            "465.....",
            "465.....",
            "465.....",
            "465.....",
            "465.....",
            "465.....",
            "465.....",
            "465.....",
        ],
        # 216 ($D8): Panel Bottom Bevel Edge (top 2px of row: 6 gunmetal, 5 shadow)
        [
            "66666666",
            "55555555",
            "........",
            "........",
            "........",
            "........",
            "........",
            "........",
        ],
        # 217 ($D9): Panel Bottom-Left Corner Cap (col 0)
        [
            ".....666",
            "......55",
            "........",
            "........",
            "........",
            "........",
            "........",
            "........",
        ],
        # 218 ($DA): Panel Bottom-Right Corner Cap (col 31)
        [
            "665.....",
            "55......",
            "........",
            "........",
            "........",
            "........",
            "........",
            "........",
        ],
        # 219 ($DB): Panel Vertical Engraved Divider
        [
            "44456444",
            "44456444",
            "44456444",
            "44456444",
            "44456444",
            "44456444",
            "44456444",
            "44444444",
        ],
        # 220 ($DC): Panel Gold Diamond Separator
        [
            "44444444",
            "44444444",
            "44424444",
            "4421E444",
            "444E5444",
            "44445444",
            "44444444",
            "44444444",
        ],
        # 221 ($DD): [D-PAD] Cross Icon (high-contrast silver/gunmetal + white specular!)
        [
            "441FF444",
            "44F76544",
            "1FF76FF4",
            "F7656775",
            "66677665",
            "45566555",
            "44466544",
            "44455544",
        ],
        # 222 ($DE): [A] Emerald Green SNES Button (8=emerald, 9=deep emerald, 1=white A)
        [
            "44888844",
            "48811884",
            "88188188",
            "88111188",
            "88188188",
            "49199195",
            "44999954",
            "44455544",
        ],
        # 223 ($DF): [B] Coral-Red SNES Button (C=coral, E=copper shadow, 1=white B)
        [
            "44CCCC44",
            "4C111CC4",
            "CC1CC1CC",
            "CC111CCC",
            "CC1CC1CC",
            "4E111EE5",
            "44EEEE54",
            "44455544",
        ],
        # 224 ($E0): [X] Sky-Blue SNES Button (A=sky-blue, B=cobalt shadow, 1=white X)
        [
            "44AAAA44",
            "4A1AA1A4",
            "AA1AA1AA",
            "AAA11AAA",
            "AA1AA1AA",
            "4B1BB1B5",
            "44BBBB54",
            "44455544",
        ],
        # 225 ($E1): [L] SNES Lavender-Purple Shoulder Cap
        [
            "47777774",
            "7D1DDDD7",
            "DD1DDDDD",
            "DD1DDDDD",
            "DD1111DD",
            "66666666",
            "45555554",
            "44444444",
        ],
        # 226 ($E2): [R] SNES Lavender-Purple Shoulder Cap
        [
            "47777774",
            "7D111DD7",
            "DD1DD1DD",
            "DD111DDD",
            "DD1DD1DD",
            "66666666",
            "45555554",
            "44444444",
        ],
        # 227 ($E3): [SEL left half] 16x8 SNES Select Rubber Pill
        [
            "44777777",
            "47DDDDDD",
            "7D111D11",
            "6D1DDD1D",
            "6D111D11",
            "6DDD1D1D",
            "46111D11",
            "44555555",
        ],
        # 228 ($E4): [SEL right half] 16x8 SNES Select Rubber Pill
        [
            "77777744",
            "DDDDDD64",
            "1D1DDD65",
            "DD1DDD65",
            "1D1DDD65",
            "DD1DDD65",
            "1D111665",
            "55555544",
        ],
        # 229 ($E5): [ST left half] 16x8 SNES Start Rubber Pill
        [
            "44777777",
            "47DDDDDD",
            "7DDD111D",
            "6DDD1DDD",
            "6DDD111D",
            "6DDDDD1D",
            "46DD111D",
            "44555555",
        ],
        # 230 ($E6): [ST right half] 16x8 SNES Start Rubber Pill
        [
            "77777744",
            "DDDDDD64",
            "111DDD65",
            "D1DDDD65",
            "D1DDDD65",
            "D1DDDD65",
            "D1DDD665",
            "55555544",
        ],
        # 231 ($E7): SuperFX Prism/Chip Emblem (left half — cyan/gold/white!)
        [
            "447AAA74",
            "471111AA",
            "7A1AAAAB",
            "7A111AAB",
            "7A1AAABB",
            "7B1AABBB",
            "46BBBBBB",
            "44555555",
        ],
        # 232 ($E8): SuperFX Prism/Chip Emblem (right half — cyan/gold/white!)
        [
            "72222744",
            "22122124",
            "22122125",
            "E22112E5",
            "EE1EE1E5",
            "EE1EE1E5",
            "EEEEEE65",
            "55555544",
        ],
        # 233 ($E9): Live Status LED — Emerald Glow
        [
            "44444444",
            "44688644",
            "46818864",
            "46888865",
            "46988965",
            "44699654",
            "44455544",
            "44444444",
        ],
        # 234 ($EA): Live Status LED — Sky-Blue Glow
        [
            "44444444",
            "446AA644",
            "46A1AA64",
            "46AAAA65",
            "46BAAB65",
            "446BB654",
            "44455544",
            "44444444",
        ],
    ]
    for tile in rich_chrome:
        out.extend(encode_4bpp_tile(tile))

    # ---- Tiles 235..246: 4-Tile Illuminated Hardware Pills ----
    # 235..238 ($EB..$EE): GAUS (Emerald-lit hardware mode badge!)
    for t in make_pill_4tiles("GAUS", fill="9", hi="8", lo="5", fg="1", shadow="5"):
        out.extend(t)
    # 239..242 ($EF..$F2): PTS (Sky-blue-lit hardware mode badge!)
    for t in make_pill_4tiles("PTS", fill="B", hi="A", lo="5", fg="1", shadow="5"):
        out.extend(t)
    # 243..246 ($F3..$F6): 1993 (Recessed dark gunmetal hardware badge!)
    for t in make_pill_4tiles("1993", fill="5", hi="7", lo="6", fg="F", shadow="5"):
        out.extend(t)

    # ---- Tiles 247..255: Spare / Extra Icons to pad exact 256 tiles (8,192 B) ----
    extra_pad = [
        # 247 ($F7): [Y] SuperFX Gold SNES Button (2=gold, E=copper shadow, 1=white Y)
        [
            "44222244",
            "42122124",
            "22122122",
            "22211222",
            "22212222",
            "4EE1EEE5",
            "44EEEE54",
            "44455544",
        ],
    ]
    for tile in extra_pad:
        out.extend(encode_4bpp_tile(tile))
    while len(out) < 256 * 32:
        out.extend(bytes(32))

    assert len(out) == 256 * 32, f"Expected 8192 bytes, got {len(out)}"
    with open(out_path, "wb") as f:
        f.write(out)
    print(f"Wrote {out_path} ({len(out)} bytes, {len(out)//32} tiles)")


def rgb8_to_bgr555(r: int, g: int, b: int) -> int:
    return ((b >> 3) << 10) | ((g >> 3) << 5) | (r >> 3)


def generate_synthetic_splats(out_path: str) -> None:
    """Generate a 2-scene synthetic SPLATS.BIN matching SPEC.md for initial bringup & bit-exact tests."""
    scenes = []

    # Scene 0: Colorful 3D Torus (512 splats)
    pal0 = [0] * 256
    pal0[0] = rgb8_to_bgr555(10, 14, 28)   # deep midnight blue bg
    pal0[1] = 0x7FFF                        # white HUD
    pal0[2] = 0x03FF                        # gold HUD
    pal0[3] = 0x39CE                        # gray HUD
    for i in range(4, 256):
        t = (i - 4) / 251.0
        r = int(127.5 + 127.5 * math.sin(2 * math.pi * t))
        g = int(127.5 + 127.5 * math.sin(2 * math.pi * t + 2.094))
        b = int(127.5 + 127.5 * math.sin(2 * math.pi * t + 4.188))
        pal0[i] = rgb8_to_bgr555(r, g, b)

    splats0 = []
    R_maj, R_min = 0.58, 0.24
    nu, nv = 32, 16
    for iu in range(nu):
        u = 2.0 * math.pi * iu / nu
        for iv in range(nv):
            v = 2.0 * math.pi * iv / nv
            x = (R_maj + R_min * math.cos(v)) * math.cos(u)
            y = R_min * math.sin(v)
            z = (R_maj + R_min * math.cos(v)) * math.sin(u)
            # Tilt slightly so default yaw=0,pitch=0 shows 3D shape
            yt = y * math.cos(0.45) - z * math.sin(0.45)
            zt = y * math.sin(0.45) + z * math.cos(0.45)
            col = 4 + int(((iu / nu + 0.25 * iv / nv) % 1.0) * 251)
            op = 48 + (iv % 4) * 5
            rad = int(round(0.11 * 8192))
            splats0.append((
                int(round(x * 16384)),
                int(round(yt * 16384)),
                int(round(zt * 16384)),
                rad,
                col,
                min(64, op),
                0,
            ))
    scenes.append(("TEST TORUS", pal0[0], pal0, splats0))

    # Scene 1: 3D Star/Cube Cluster (768 splats)
    pal1 = [0] * 256
    pal1[0] = rgb8_to_bgr555(16, 10, 24)
    pal1[1] = 0x7FFF
    pal1[2] = 0x03FF
    pal1[3] = 0x39CE
    for i in range(4, 256):
        t = (i - 4) / 251.0
        r = int(min(255, 60 + 195 * t))
        g = int(min(255, 180 * math.sin(math.pi * t) + 60))
        b = int(min(255, 255 * (1.0 - 0.7 * t)))
        pal1[i] = rgb8_to_bgr555(r, g, b)

    splats1 = []
    # Fibonacci sphere + 3 axis rings (768 splats)
    n_sph = 576
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(n_sph):
        yy = 1.0 - (i / float(n_sph - 1)) * 2.0
        rr = math.sqrt(max(0.0, 1.0 - yy * yy))
        th = golden * i
        x = math.cos(th) * rr * 0.65
        y = yy * 0.65
        z = math.sin(th) * rr * 0.65
        col = 4 + int(((yy * 0.5 + 0.5)) * 251)
        splats1.append((
            int(round(x * 16384)),
            int(round(y * 16384)),
            int(round(z * 16384)),
            int(round(0.095 * 8192)),
            col,
            56,
            0,
        ))
    for k in range(192):
        ang = 2.0 * math.pi * k / 192.0
        x = math.cos(ang) * 0.88
        y = math.sin(ang) * 0.25
        z = math.sin(ang) * 0.88
        col = 4 + int((k / 192.0) * 251)
        splats1.append((
            int(round(x * 16384)),
            int(round(y * 16384)),
            int(round(z * 16384)),
            int(round(0.08 * 8192)),
            col,
            60,
            0,
        ))
    scenes.append(("TEST PLANET", pal1[0], pal1, splats1))

    # Pack SPLATS.BIN v1
    header_size = 16 + len(scenes) * 32
    cur_off = header_size
    dir_entries = []
    data_blobs = []
    for name, bg, pal, splats in scenes:
        pal_off = cur_off
        pal_bytes = struct.pack("<256H", *pal)
        cur_off += len(pal_bytes)
        spl_off = cur_off
        spl_bytes = b"".join(struct.pack("<hhhhBBH", *s) for s in splats)
        cur_off += len(spl_bytes)
        name_b = name.encode("ascii")[:16].ljust(16, b"\x00")
        dir_entries.append(struct.pack("<16sHHIII", name_b, len(splats), bg, pal_off, spl_off, 0))
        data_blobs.append(pal_bytes + spl_bytes)

    hdr = struct.pack("<4sHHHHHH", b"3DGS", 1, len(scenes), 160, 128, 128, 20480)
    out = hdr + b"".join(dir_entries) + b"".join(data_blobs)
    with open(out_path, "wb") as f:
        f.write(out)
    print(f"Wrote synthetic {out_path} ({len(out)} bytes, {len(scenes)} scenes)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="snes-superfx-3dgs/rom/out")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    generate_luts(os.path.join(args.out_dir, "luts.bin"))
    generate_speed_luts(os.path.join(args.out_dir, "speed_luts.bin"))
    generate_hud_font(os.path.join(args.out_dir, "hud_font.bin"))
    generate_synthetic_splats(os.path.join(args.out_dir, "test_splats.bin"))


if __name__ == "__main__":
    main()
