#!/usr/bin/env python3
"""Capture authentic real-hardware-accurate bsnes VFX showcase media:
  1. rom/out/vfx_grid_bsnes.png     (3x2 crisp 2x nearest-neighbor grid of all 6 VFX modes)
  2. rom/out/vfx_showcase_bsnes.gif (lossless real-time NTSC bsnes animated VFX reel)

Every frame is captured directly from cycle-accurate bsnes_libretro executing
rom/out/snes_3dgs.sfc with real SNES joypad inputs (SELECT, B, Y).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROM_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROM_DIR))
import make_gifs  # noqa: E402

CORES_DIR = ROM_DIR / "tools" / "cores"
OUT_DIR = ROM_DIR / "out"


def build_holds_for_vfx(scene_idx: int, vfx_mode: int) -> tuple[list[str], int]:
    """Return joypad hold events to select scene_idx, reset camera (B), and press Y vfx_mode times."""
    holds: list[str] = []
    t = 20
    for _ in range(scene_idx):
        holds.append(f"{t}:{t + 26}:SELECT")
        t += 56
    holds.append(f"{t}:{t + 26}:B")
    t += 52
    for _ in range(vfx_mode):
        holds.append(f"{t}:{t + 24}:Y")
        t += 52
    return holds, t


def capture_vfx_segment(
    core_path: Path,
    sfc_path: Path,
    scene_idx: int,
    vfx_mode: int,
    start_offset: int,
    duration_ntsc: int,
    step_ntsc: int = 4,
    vbl_est: float = 9.0,
) -> tuple[list[np.ndarray], list[int]]:
    holds, t_ready = build_holds_for_vfx(scene_idx, vfx_mode)
    t0 = t_ready + start_offset
    t1 = t0 + duration_ntsc
    samples = list(range(t0, t1, step_ntsc))
    cap = make_gifs.capture_bsnes_frames(core_path, sfc_path, holds, samples, workers=4)
    assert len(cap) >= 6, f"VFX mode {vfx_mode} sc={scene_idx}: only captured {len(cap)} frames"
    ntsc_f = [f for f, _ in cap]
    arrs = [a for _, a in cap]
    durs = make_gifs.compute_smooth_durations_ms(ntsc_f, vbl_est)
    return arrs, durs


def main() -> None:
    ap = argparse.ArgumentParser(description="Capture real bsnes 6-mode VFX grid PNG + showcase GIF")
    ap.add_argument("--sfc", type=Path, default=OUT_DIR / "snes_3dgs.sfc")
    ap.add_argument("--grid-out", type=Path, default=OUT_DIR / "vfx_grid_bsnes.png")
    ap.add_argument("--gif-out", type=Path, default=OUT_DIR / "vfx_showcase_bsnes.gif")
    ap.add_argument("--brain-dir", type=Path, default=None)
    args = ap.parse_args()

    core_path = CORES_DIR / "bsnes_libretro.dylib"
    assert core_path.exists(), f"Missing {core_path}"
    assert args.sfc.exists(), f"Missing {args.sfc}"

    # 6 showcase beats: (mode, label, scene_idx, start_off, dur_ntsc, step, vbl_est, grid_pick_frac)
    beats = [
        (1, "RELIGHT", 2, 10, 400, 4, 10.0, 0.30),   # Mario dramatic orbiting 3D spotlight
        (2, "TWIST",   2,  5, 340, 4, 10.0, 0.38),   # Mario 3D tornado helix
        (3, "WOBBLE",  1,  5, 290, 4,  9.0, 0.35),   # Iced Boba 3D jelly wave + breathing
        (4, "SHATTER", 0,  0, 380, 4,  8.5, 0.45),   # Vision Pro explode & magnetically reassemble!
        (5, "SLICE",   2,  0, 320, 4,  8.0, 0.35),   # Mario hologram MRI white+gold laser sweep
        (6, "MORPH",   0,  0, 460, 4,  9.5, 0.35),   # Vision Pro -> stardust -> Iced Boba morph!
    ]

    segments: list[tuple[list[np.ndarray], list[int]]] = []
    grid_panels: list[np.ndarray] = []

    for mode, label, sc_idx, s_off, dur, step, vbl_est, pick_frac in beats:
        print(f"[bsnes] Capturing VFX {mode} ({label}, scene={sc_idx})...")
        arrs, durs = capture_vfx_segment(core_path, args.sfc, sc_idx, mode, s_off, dur, step, vbl_est)
        print(f"  -> {len(arrs)} clean GSU-2 frames (total {sum(durs)/1000.0:.2f}s)")

        # Pick the most dramatic hero frame for the 3x2 VFX grid PNG
        if label == "SLICE":
            # Pick the frame with maximum blazing laser white+gold pixels in viewport!
            best_i = 0
            best_score = -1
            for i, a in enumerate(arrs):
                vp = a[48:176, 48:208]
                score = int(((vp[:, :, 0] > 240) & (vp[:, :, 1] > 240)).sum())
                if score > best_score:
                    best_score = score
                    best_i = i
            pick_idx = best_i
        elif label == "MORPH":
            # Pick peak mid-flight golden stardust transition frame!
            best_i = int(len(arrs) * pick_frac)
            best_score = -1
            for i, a in enumerate(arrs):
                vp = a[48:176, 48:208]
                score = int(((vp[:, :, 0] > 240) & (vp[:, :, 1] > 240) & (vp[:, :, 2] < 80)).sum())
                if score > best_score:
                    best_score = score
                    best_i = i
            pick_idx = best_i if best_score > 60 else int(len(arrs) * pick_frac)
        else:
            pick_idx = min(len(arrs) - 1, max(0, int(round((len(arrs) - 1) * pick_frac))))

        grid_panels.append(arrs[pick_idx])
        # Keep each GIF segment crisp (~20-28 frames so showcase GIF stays compact & punchy!)
        if len(arrs) > 28:
            arrs = arrs[:28]
            durs = durs[:28]
        segments.append((arrs, durs))

    # 1. Compose 3x2 2x-nearest-neighbor VFX Grid PNG (1536 x 896)
    scale = 2
    pw, ph = 256 * scale, 224 * scale
    grid = Image.new("RGB", (3 * pw, 2 * ph))
    for idx, panel in enumerate(grid_panels):
        r, c = divmod(idx, 3)
        im = Image.fromarray(panel, mode="RGB").resize((pw, ph), Image.Resampling.NEAREST)
        grid.paste(im, (c * pw, r * ph))
    args.grid_out.parent.mkdir(parents=True, exist_ok=True)
    grid.save(args.grid_out)
    print(f"Saved 6-mode bsnes VFX grid -> {args.grid_out} ({grid.width}x{grid.height})")

    # 2. Encode lossless real-time bsnes VFX showcase GIF (try 2x, fall back to 1x if >2.5MB)
    meta = make_gifs.encode_multiscene_showcase_gif(segments, args.gif_out, scale=2)
    if meta["size_bytes"] > 2500 * 1024:
        print(f"  2x GIF was {meta['size_kb']} KB > 2500 KB; re-encoding crisp 1x (256x224)...")
        meta = make_gifs.encode_multiscene_showcase_gif(segments, args.gif_out, scale=1)
    print("Encoded VFX showcase GIF:", json.dumps(meta, indent=2))

    if args.brain_dir is not None:
        args.brain_dir.mkdir(parents=True, exist_ok=True)
        (args.brain_dir / "vfx_grid_bsnes.png").write_bytes(args.grid_out.read_bytes())
        make_gifs.save_filmstrip(args.gif_out, args.brain_dir / "vfx_showcase_strip.png", num_cols=6)
        print(f"Copied QA grid + 6-frame GIF strip to {args.brain_dir}")


if __name__ == "__main__":
    main()
