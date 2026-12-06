"""
Assemble 2 or 4 trained SPEC.md v1 scenes into unified `out/splats.bin`,
`out/golden_manifest.json`, `out/ref_frames/`, `out/metrics.json`, and
`out/relics_comparison.png`.

Each scene input can be:
  - A `.pkl` file containing a `ref_render.Scene`
  - A `.bin` `SPLATS.BIN` v1 file with `:idx` suffix (e.g. `prev_splats.bin:1` or `mario_splats.bin:0`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image

from ref_render import (
    CAM_DIST,
    FOCAL_PX,
    HEIGHT,
    WIDTH,
    Scene,
    lut_checksums,
    read_splats_bin,
    render_scene_rgb,
    write_splats_bin,
)

GOLDEN_ANGLES: List[Tuple[int, int]] = [(0, 0), (32, 12), (64, 0), (128, 0), (192, 16)]


def load_scene_source(spec: str) -> Scene:
    if spec.endswith(".pkl"):
        with open(spec, "rb") as f:
            sc = pickle.load(f)
        assert isinstance(sc, Scene)
        return sc
    if ":" in spec:
        path_s, idx_s = spec.rsplit(":", 1)
        sf = read_splats_bin(Path(path_s))
        return sf.scenes[int(idx_s)]
    sf = read_splats_bin(Path(spec))
    return sf.scenes[0]


def slugify(name: str) -> str:
    return "".join(c.lower() if c.isalnum() else "_" for c in name).strip("_").replace("__", "_")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack trained scenes into unified SPLATS.BIN & golden manifest")
    parser.add_argument("--scenes", nargs="+", required=True, help="Ordered list of .pkl or .bin[:idx] scene sources")
    parser.add_argument("--metrics-files", nargs="*", default=[], help="Optional per-scene or full metrics JSON files to merge")
    parser.add_argument("--strips", nargs="*", default=[], help="Optional per-scene comparison strip PNGs to stack vertically")
    parser.add_argument("--out-dir", type=Path, default=Path("snes-superfx-3dgs/ml/out"))
    parser.add_argument("--brain-screenshot", type=Path, default=None)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    scenes: List[Scene] = [load_scene_source(s) for s in args.scenes]

    bin_path = args.out_dir / "splats.bin"
    write_splats_bin(bin_path, scenes)
    bin_bytes = bin_path.read_bytes()
    bin_sha = hashlib.sha256(bin_bytes).hexdigest()
    print(f"Packed {len(scenes)} scenes into {bin_path} ({len(bin_bytes):,} bytes, sha256={bin_sha[:16]})")
    for idx, sc in enumerate(scenes):
        print(f"  Scene {idx}: {sc.name!r} ({len(sc.splats)} splats, bg_rgb555=0x{sc.bg_rgb555:04X})")

    # Clean old ref_frames and write fresh golden PNG/RAW frames for all packed scenes
    ref_dir = args.out_dir / "ref_frames"
    ref_dir.mkdir(parents=True, exist_ok=True)
    for old_f in ref_dir.iterdir():
        if old_f.is_file():
            old_f.unlink()

    golden_entries = []
    for s_idx, sc in enumerate(scenes):
        slug = slugify(sc.name)
        for yaw_idx, pitch_idx in GOLDEN_ANGLES:
            fb, rgb = render_scene_rgb(sc, yaw_idx, pitch_idx)
            stem = f"scene{s_idx}_{slug}_y{yaw_idx:03d}_p{pitch_idx:03d}"
            png_path = ref_dir / f"{stem}.png"
            raw_path = ref_dir / f"{stem}.raw"
            Image.fromarray(rgb, mode="RGB").save(png_path)
            raw_path.write_bytes(fb.tobytes())
            golden_entries.append(
                {
                    "scene": s_idx,
                    "name": sc.name,
                    "yaw_idx": yaw_idx,
                    "pitch_idx": pitch_idx,
                    "png": str(png_path),
                    "raw": str(raw_path),
                    "fb_sha256": hashlib.sha256(fb.tobytes()).hexdigest(),
                    "nonzero_pixels": int((fb > 0).sum()),
                }
            )

    manifest_path = args.out_dir / "golden_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "splats_bin_sha256": bin_sha,
                "lut_checksums": lut_checksums(),
                "frames": golden_entries,
            },
            indent=2,
        )
    )
    print(f"Wrote {manifest_path} ({len(golden_entries)} golden frames)")

    # Merge metrics JSON files if provided
    if args.metrics_files:
        merged_scenes = {}
        wanted_slugs = {slugify(sc.name) for sc in scenes}
        for mf in args.metrics_files:
            data = json.loads(Path(mf).read_text())
            if "scenes" in data:
                for slug, sc_m in data["scenes"].items():
                    if slug in wanted_slugs:
                        merged_scenes[slug] = sc_m
            elif "scene" in data and isinstance(data["scene"], dict):
                sc_d = data["scene"]
                slug = sc_d.get("slug", slugify(sc_d.get("name", "")))
                if slug in wanted_slugs:
                    runs = sc_d["runs"] if "runs" in sc_d else ([sc_d["run"]] if "run" in sc_d else [])
                    merged_scenes[slug] = {
                        "name": sc_d["name"],
                        "train_views": sc_d.get("train_views", 48),
                        "test_views": sc_d.get("test_views", 16),
                        "runs": runs,
                    }
            elif "slug" in data and data["slug"] in wanted_slugs:
                merged_scenes[data["slug"]] = {
                    "name": data["name"],
                    "train_views": data["train_views"],
                    "test_views": data["test_views"],
                    "runs": data["runs"],
                }
        ordered_scenes = {slugify(sc.name): merged_scenes[slugify(sc.name)] for sc in scenes if slugify(sc.name) in merged_scenes}
        full_metrics = {
            "device": "mps",
            "viewport": {"width": WIDTH, "height": HEIGHT, "focal_px": FOCAL_PX, "cam_dist_q13": CAM_DIST},
            "lut_checksums": lut_checksums(),
            "scenes": ordered_scenes,
            "splats_bin": {
                "path": str(bin_path),
                "bytes": len(bin_bytes),
                "sha256": bin_sha,
            },
        }
        metrics_path = args.out_dir / "metrics.json"
        metrics_path.write_text(json.dumps(full_metrics, indent=2))
        print(f"Wrote {metrics_path} (scenes: {list(ordered_scenes.keys())})")

    # Stack comparison strips vertically into relics_comparison.png (and comparison_sheet.png)
    if args.strips:
        imgs = [np.array(Image.open(p).convert("RGB")) for p in args.strips]
        w_max = max(im.shape[1] for im in imgs)
        padded = []
        for im in imgs:
            if im.shape[1] < w_max:
                im = np.array(Image.fromarray(im).resize((w_max, int(round(im.shape[0] * w_max / im.shape[1]))), Image.Resampling.NEAREST))
            padded.append(im)
        stacked = np.concatenate(padded, axis=0)
        relics_path = args.out_dir / "relics_comparison.png"
        Image.fromarray(stacked, mode="RGB").save(relics_path)
        comp_path = args.out_dir / "comparison_sheet.png"
        comp_path.write_bytes(relics_path.read_bytes())
        print(f"Wrote {relics_path} ({stacked.shape[1]}x{stacked.shape[0]})")
        if args.brain_screenshot is not None:
            args.brain_screenshot.parent.mkdir(parents=True, exist_ok=True)
            args.brain_screenshot.write_bytes(relics_path.read_bytes())
            print(f"Copied comparison sheet to {args.brain_screenshot}")


if __name__ == "__main__":
    main()
