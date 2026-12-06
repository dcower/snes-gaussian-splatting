"""
Multi-view textured 3D renderer & dataset generator for LINK (SNES SuperFX 3DGS).

Evaluates exact glTF 2.0 linear-blend skinning on `assets_3d/link/link_sword_and_shield.glb`
posed with `sword_and_shield_idle_plain.glb` (heroic sword-and-shield battle stance),
normalizes into SPEC.md v1 world coordinates (+X right, +Y up, -Z front inside [-1,+1]^3),
and renders via headless ModernGL:
  1. High-res 4-view verification sheet (`assets_3d/link/link_preview_4view.png`)
  2. 64 orbit views (48 train + 16 held-out test at 160x128, 2x supersampled) + exact
     MRT 3D world-space surface point cloud (`sfm_pts`, `sfm_cols`) matching dataset.py.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import shutil
import struct
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import moderngl
import numpy as np
import torch
from PIL import Image

# Read-only import of canonical SPEC.md / dataset.py camera definitions
ML_DIR = Path(__file__).resolve().parent.parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from dataset import build_camera_orbit
from ref_render import CAM_DIST, FOCAL_PX, HEIGHT, WIDTH, rgb888_to_bgr555

BG_RGB: Tuple[int, int, int] = (12, 18, 34)  # SNES BGR555 0x1041 (matches Vision Pro & Iced Boba)

COMP_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
TYPE_CNT = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _read_glb(path: Path) -> Tuple[dict, bytes]:
    data = path.read_bytes()
    jlen = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20 : 20 + jlen])
    boff = 20 + jlen
    blen, _ = struct.unpack_from("<II", data, boff)
    bin_data = data[boff + 8 : boff + 8 + blen]
    return gltf, bin_data


def _read_accessor(gltf: dict, bin_data: bytes, idx: int) -> np.ndarray:
    acc = gltf["accessors"][idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    dtype = COMP_DTYPE[acc["componentType"]]
    cnt = TYPE_CNT[acc["type"]]
    count = acc["count"]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    elem_bytes = np.dtype(dtype).itemsize * cnt
    stride = bv.get("byteStride", elem_bytes)
    if stride == elem_bytes:
        arr = np.frombuffer(bin_data, dtype=dtype, count=count * cnt, offset=offset)
    else:
        arr = np.empty((count, cnt), dtype=dtype)
        for i in range(count):
            arr[i] = np.frombuffer(bin_data, dtype=dtype, count=cnt, offset=offset + i * stride)
    arr = arr.reshape((count, cnt)) if cnt > 1 else arr.reshape((count,))
    if acc["type"] == "MAT4":
        arr = arr.reshape((count, 4, 4)).transpose(0, 2, 1)
    return arr


def _quat_to_mat4(q: Sequence[float]) -> np.ndarray:
    x, y, z, w = q
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    M = np.eye(4, dtype=np.float64)
    M[0, 0] = 1 - 2 * (y * y + z * z)
    M[0, 1] = 2 * (x * y - z * w)
    M[0, 2] = 2 * (x * z + y * w)
    M[1, 0] = 2 * (x * y + z * w)
    M[1, 1] = 1 - 2 * (x * x + z * z)
    M[1, 2] = 2 * (y * z - x * w)
    M[2, 0] = 2 * (x * z - y * w)
    M[2, 1] = 2 * (y * z + x * w)
    M[2, 2] = 1 - 2 * (x * x + y * y)
    return M


def _node_local_mat(node: dict, override: dict | None = None) -> np.ndarray:
    if "matrix" in node and override is None:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    t = override.get("translation", node.get("translation", [0, 0, 0])) if override else node.get("translation", [0, 0, 0])
    r = override.get("rotation", node.get("rotation", [0, 0, 0, 1])) if override else node.get("rotation", [0, 0, 0, 1])
    s = override.get("scale", node.get("scale", [1, 1, 1])) if override else node.get("scale", [1, 1, 1])
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = t
    R = _quat_to_mat4(r)
    S = np.diag([s[0], s[1], s[2], 1.0])
    return T @ R @ S


def rotation_matrix_np(yaw_rad: float, pitch_rad: float) -> np.ndarray:
    """Exact counterpart of SPEC.md R = Rx(pitch) @ Ry(yaw)."""
    sy, cy = math.sin(yaw_rad), math.cos(yaw_rad)
    sp, cp = math.sin(pitch_rad), math.cos(pitch_rad)
    return np.array(
        [
            [cy, 0.0, sy],
            [sp * sy, cp, -sp * cy],
            [-cp * sy, sp, cp * cy],
        ],
        dtype=np.float32,
    )


def load_posed_link_parts(
    mesh_path: Path,
    anim_path: Path,
    frame_t: float = 0.50,
    yaw_deg: float = 220.0,
    target_height: float = 1.66,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Evaluate glTF LBS pose and normalize Link cleanly inside [-0.95, +0.95]^3."""
    gltf, bin_data = _read_glb(mesh_path)
    agltf, abin = _read_glb(anim_path)
    nodes = gltf["nodes"]
    name_to_idx = {n.get("name", ""): i for i, n in enumerate(nodes)}

    overrides: Dict[int, Dict[str, List[float]]] = {}
    if agltf.get("animations"):
        anim = agltf["animations"][0]
        anodes = agltf["nodes"]
        for ch in anim["channels"]:
            target = ch["target"]
            if "node" not in target:
                continue
            aname = anodes[target["node"]].get("name", "")
            if aname not in name_to_idx:
                continue
            ni = name_to_idx[aname]
            prop = target["path"]
            samp = anim["samplers"][ch["sampler"]]
            times = _read_accessor(agltf, abin, samp["input"])
            vals = _read_accessor(agltf, abin, samp["output"])
            if samp.get("interpolation") == "CUBICSPLINE":
                vals = vals.reshape(len(times), 3, -1)[:, 1, :]
            k = max(0, min(len(times) - 1, int(np.searchsorted(times, frame_t))))
            overrides.setdefault(ni, {})[prop] = vals[k].tolist()

    parent: Dict[int, int] = {}
    for pi, n in enumerate(nodes):
        for ci in n.get("children", []):
            parent[ci] = pi
    world: Dict[int, np.ndarray] = {}

    def get_world(i: int) -> np.ndarray:
        if i in world:
            return world[i]
        loc = _node_local_mat(nodes[i], overrides.get(i))
        world[i] = (get_world(parent[i]) @ loc) if i in parent else loc
        return world[i]

    for i in range(len(nodes)):
        get_world(i)

    images: List[np.ndarray] = []
    for img_def in gltf.get("images", []):
        bv = gltf["bufferViews"][img_def["bufferView"]]
        off = bv.get("byteOffset", 0)
        im = Image.open(io.BytesIO(bin_data[off : off + bv["byteLength"]])).convert("RGBA")
        images.append(np.array(im, dtype=np.uint8))

    raw_parts = []
    for ni, node in enumerate(nodes):
        if "mesh" not in node:
            continue
        mesh_def = gltf["meshes"][node["mesh"]]
        skin_mats = None
        if "skin" in node:
            skin = gltf["skins"][node["skin"]]
            joints = skin["joints"]
            ibms = (
                _read_accessor(gltf, bin_data, skin["inverseBindMatrices"])
                if "inverseBindMatrices" in skin
                else np.broadcast_to(np.eye(4), (len(joints), 4, 4)).copy()
            )
            skin_mats = np.stack([world[j] @ ibms[k] for k, j in enumerate(joints)], axis=0)
        node_world = world[ni]

        for prim in mesh_def["primitives"]:
            attrs = prim["attributes"]
            pos = _read_accessor(gltf, bin_data, attrs["POSITION"]).astype(np.float64)
            nrm = (
                _read_accessor(gltf, bin_data, attrs["NORMAL"]).astype(np.float64)
                if "NORMAL" in attrs
                else np.tile([0.0, 1.0, 0.0], (len(pos), 1))
            )
            uv = (
                _read_accessor(gltf, bin_data, attrs["TEXCOORD_0"]).astype(np.float32)
                if "TEXCOORD_0" in attrs
                else np.zeros((len(pos), 2), dtype=np.float32)
            )

            if skin_mats is not None and "JOINTS_0" in attrs and "WEIGHTS_0" in attrs:
                j_idx = _read_accessor(gltf, bin_data, attrs["JOINTS_0"]).astype(np.int32)
                w = _read_accessor(gltf, bin_data, attrs["WEIGHTS_0"]).astype(np.float64)
                w_sum = w.sum(axis=1, keepdims=True)
                w = np.where(w_sum > 1e-6, w / np.maximum(w_sum, 1e-6), 0.25)
                M = (
                    skin_mats[j_idx[:, 0]] * w[:, 0:1, None]
                    + skin_mats[j_idx[:, 1]] * w[:, 1:2, None]
                    + skin_mats[j_idx[:, 2]] * w[:, 2:3, None]
                    + skin_mats[j_idx[:, 3]] * w[:, 3:4, None]
                )
                pos_h = np.concatenate([pos, np.ones((len(pos), 1))], axis=1)
                pos_w = np.einsum("nij,nj->ni", M, pos_h)[:, :3]
                nrm_w = np.einsum("nij,nj->ni", M[:, :3, :3], nrm)
            else:
                pos_h = np.concatenate([pos, np.ones((len(pos), 1))], axis=1)
                pos_w = (pos_h @ node_world.T)[:, :3]
                nrm_w = nrm @ node_world[:3, :3].T

            nrm_w = nrm_w / np.maximum(np.linalg.norm(nrm_w, axis=1, keepdims=True), 1e-6)
            idx = (
                _read_accessor(gltf, bin_data, prim["indices"]).astype(np.int32)
                if "indices" in prim
                else np.arange(len(pos), dtype=np.int32)
            )

            tex_rgba = np.full((2, 2, 4), 255, dtype=np.uint8)
            bf = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
            if "material" in prim:
                mat = gltf["materials"][prim["material"]]
                pbr = mat.get("pbrMetallicRoughness", {})
                if "baseColorFactor" in pbr:
                    bf = np.array(pbr["baseColorFactor"], dtype=np.float32)
                if "baseColorTexture" in pbr:
                    ti = pbr["baseColorTexture"]["index"]
                    tex_rgba = images[gltf["textures"][ti]["source"]]
            raw_parts.append(
                (pos_w[idx].astype(np.float32), nrm_w[idx].astype(np.float32), uv[idx].astype(np.float32), tex_rgba, bf)
            )

    # Rotate yaw_deg around +Y and normalize inside [-0.95, +0.95]^3
    ang = math.radians(yaw_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    Ry = np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]], dtype=np.float32)

    all_v = np.concatenate([p[0] @ Ry.T for p in raw_parts], axis=0)
    vmin, vmax = all_v.min(axis=0), all_v.max(axis=0)
    center = 0.5 * (vmin + vmax)
    ext = vmax - vmin
    scale = min(target_height / max(ext[1], 1e-6), 1.84 / max(ext[0], ext[2], 1e-6))
    max_abs = np.abs((all_v - center) * scale).max()
    if max_abs > 0.95:
        scale *= 0.95 / max_abs

    norm_parts = []
    for v_tri, n_tri, uv_tri, tex_rgba, bf in raw_parts:
        v_norm = (((v_tri @ Ry.T) - center) * scale).astype(np.float32)
        n_norm = n_tri @ Ry.T
        n_norm = n_norm / np.maximum(np.linalg.norm(n_norm, axis=1, keepdims=True), 1e-6)
        norm_parts.append((v_norm, n_norm.astype(np.float32), uv_tri, tex_rgba, bf))

    print(
        f"Loaded posed Link: {len(norm_parts)} parts, raw_ext={np.round(ext, 3)}, "
        f"scale={scale:.4f}, norm_ext={np.round(ext * scale, 3)}"
    )
    return norm_parts


VERT_SRC = """
#version 330 core
in vec3 in_pos;
in vec3 in_norm;
in vec2 in_uv;

uniform mat3 u_R;
uniform float u_cam_dist;
uniform float u_fx;
uniform float u_fy;
uniform float u_near;
uniform float u_far;

out vec3 v_world_pos;
out vec3 v_world_norm;
out vec2 v_uv;

void main() {
    v_world_pos = in_pos;
    v_world_norm = in_norm;
    v_uv = in_uv;
    vec3 vc = u_R * in_pos + vec3(0.0, 0.0, u_cam_dist);
    gl_Position = vec4(
        u_fx * vc.x,
        u_fy * vc.y,
        ((u_far + u_near) / (u_far - u_near)) * vc.z - (2.0 * u_far * u_near) / (u_far - u_near),
        vc.z
    );
}
"""

FRAG_SRC = """
#version 330 core
in vec3 v_world_pos;
in vec3 v_world_norm;
in vec2 v_uv;

uniform sampler2D u_tex;
uniform vec4 u_base_factor;
uniform vec3 u_cam_pos;

layout(location = 0) out vec4 f_color;
layout(location = 1) out vec4 f_wpos;

void main() {
    // Standard glTF 2.0 top-left UV origin (matches top-row-first PIL texture upload)
    vec4 tex = texture(u_tex, v_uv);
    if (tex.a * u_base_factor.a < 0.35) discard;

    // Gentle lift + saturation boost so Link's green tunic, gold Triforce, crimson crest & Master Sword pop on SNES Mode 3
    vec3 base_col = pow(clamp(tex.rgb * u_base_factor.rgb, 0.0, 1.0), vec3(0.88));
    float luma = dot(base_col, vec3(0.299, 0.587, 0.114));
    base_col = clamp(mix(vec3(luma), base_col, 1.15), 0.0, 1.0);

    vec3 n = normalize(v_world_norm);
    if (!gl_FrontFacing) n = -n;

    vec3 l_key = normalize(vec3(-0.42, 0.65, -0.63));
    vec3 l_fill = normalize(vec3(0.65, 0.30, -0.68));
    vec3 l_back = normalize(vec3(0.25, 0.55, 0.78));

    float diff_key = max(dot(n, l_key), 0.0);
    float diff_fill = max(dot(n, l_fill), 0.0);
    float diff_back = max(dot(n, l_back), 0.0);
    float wrap_key = pow(clamp(0.5 * dot(n, l_key) + 0.5, 0.0, 1.0), 1.15);

    vec3 view_dir = normalize(u_cam_pos - v_world_pos);
    vec3 h_vec = normalize(l_key + view_dir);
    float spec = pow(max(dot(n, h_vec), 0.0), 22.0) * 0.24;

    vec3 light = vec3(0.46, 0.47, 0.50)
               + vec3(0.88, 0.86, 0.82) * (0.50 * diff_key + 0.50 * wrap_key)
               + vec3(0.30, 0.34, 0.40) * diff_fill
               + vec3(0.40, 0.38, 0.35) * diff_back;

    vec3 col = clamp(base_col * light + vec3(spec), 0.0, 1.0);
    f_color = vec4(col, 1.0);
    f_wpos = vec4(v_world_pos, 1.0);
}
"""


class LinkRenderer:
    def __init__(self, parts, width: int = WIDTH, height: int = HEIGHT, supersample: int = 2):
        self.width = width
        self.height = height
        self.ss = supersample
        self.W = width * supersample
        self.H = height * supersample

        self.ctx = moderngl.create_standalone_context()
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.prog = self.ctx.program(vertex_shader=VERT_SRC, fragment_shader=FRAG_SRC)

        self.col_tex = self.ctx.texture((self.W, self.H), 4, dtype="f4")
        self.pos_tex = self.ctx.texture((self.W, self.H), 4, dtype="f4")
        self.depth_rb = self.ctx.depth_renderbuffer((self.W, self.H))
        self.fbo = self.ctx.framebuffer(color_attachments=[self.col_tex, self.pos_tex], depth_attachment=self.depth_rb)

        self.gpu_parts = []
        for v_tri, n_tri, uv_tri, tex_rgba, bf in parts:
            data = np.concatenate([v_tri, n_tri, uv_tri], axis=1).astype(np.float32)
            vbo = self.ctx.buffer(data.tobytes())
            vao = self.ctx.simple_vertex_array(self.prog, vbo, "in_pos", "in_norm", "in_uv")
            th, tw, _ = tex_rgba.shape
            tex = self.ctx.texture((tw, th), 4, tex_rgba.tobytes())
            tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            tex.build_mipmaps()
            tex.repeat_x = True
            tex.repeat_y = True
            self.gpu_parts.append((vao, tex, bf))

        f_px = float(FOCAL_PX) * supersample
        self.cam_dist = CAM_DIST / 8192.0  # 2.5
        self.prog["u_cam_dist"].value = self.cam_dist
        self.prog["u_fx"].value = 2.0 * f_px / self.W
        self.prog["u_fy"].value = 2.0 * f_px / self.H
        self.prog["u_near"].value = 0.5
        self.prog["u_far"].value = 10.0

    def render_view(self, yaw_idx: int, pitch_idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Returns (img_ds [H,W,3] float32, img_hi [H*ss,W*ss,3] float32, pts [M,3] float32, cols [M,3] float32)."""
        self.fbo.use()
        # Clear color attachment 0 to BG_RGB, attachment 1 (world pos) to alpha=0
        self.ctx.clear(BG_RGB[0] / 255.0, BG_RGB[1] / 255.0, BG_RGB[2] / 255.0, 1.0)
        self.fbo.clear(0.0, 0.0, 0.0, 0.0, viewport=(0, 0, self.W, self.H))
        # Set background explicitly via col_tex mask after reading wpos alpha
        yaw_rad = yaw_idx * 2.0 * math.pi / 256.0
        p_signed = pitch_idx - 256 if pitch_idx >= 128 else pitch_idx
        pitch_rad = p_signed * 2.0 * math.pi / 256.0
        R = rotation_matrix_np(yaw_rad, pitch_rad)
        cam_pos = R.T @ np.array([0.0, 0.0, -self.cam_dist], dtype=np.float32)

        self.prog["u_R"].write(R.T.astype(np.float32).tobytes())
        self.prog["u_cam_pos"].value = tuple(cam_pos.tolist())
        for vao, tex, bf in self.gpu_parts:
            tex.use(0)
            self.prog["u_tex"].value = 0
            self.prog["u_base_factor"].value = tuple(bf.tolist())
            vao.render(moderngl.TRIANGLES)

        col_hi = np.frombuffer(self.col_tex.read(), dtype=np.float32).reshape(self.H, self.W, 4)
        pos_hi = np.frombuffer(self.pos_tex.read(), dtype=np.float32).reshape(self.H, self.W, 4)
        col_hi = np.flipud(col_hi)
        pos_hi = np.flipud(pos_hi)

        hit = pos_hi[..., 3] > 0.5
        bg = np.array([c / 255.0 for c in BG_RGB], dtype=np.float32)
        rgb_hi = np.where(hit[..., None], col_hi[..., :3], bg)

        if self.ss > 1:
            img_ds = rgb_hi.reshape(self.height, self.ss, self.width, self.ss, 3).mean(axis=(1, 3))
        else:
            img_ds = rgb_hi.copy()

        # Sample up to 600 exact surface points per training view for dense SfM init
        pts = pos_hi[..., :3][hit]
        cols = col_hi[..., :3][hit]
        if pts.shape[0] > 600:
            stride = max(1, pts.shape[0] // 600)
            pts = pts[::stride]
            cols = cols[::stride]

        return img_ds.astype(np.float32), rgb_hi.astype(np.float32), pts.astype(np.float32), cols.astype(np.float32)

    def release(self) -> None:
        self.ctx.release()


def build_link_dataset(
    assets_dir: Path,
    preview_out: Path,
    dataset_pt_out: Path | None = None,
    brain_preview_copy: Path | None = None,
) -> Dict[str, object]:
    mesh_path = assets_dir / "link_sword_and_shield.glb"
    anim_path = assets_dir / "sword_and_shield_idle_plain.glb"
    parts = load_posed_link_parts(mesh_path, anim_path)

    renderer = LinkRenderer(parts, width=WIDTH, height=HEIGHT, supersample=2)
    try:
        # 1. Render crisp 4-view high-res preview (front, 3/4, side, back at 320x256 each -> 1280x256)
        preview_angles = [(0, 4), (32, 8), (64, 4), (128, 4)]
        preview_tiles = []
        for y, p in preview_angles:
            _, rgb_hi, _, _ = renderer.render_view(y, p)
            preview_tiles.append((np.clip(rgb_hi, 0.0, 1.0) * 255.0).round().astype(np.uint8))
        preview_grid = np.concatenate(preview_tiles, axis=1)
        preview_out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(preview_grid, mode="RGB").save(preview_out)
        print(f"Saved 4-view Link preview to {preview_out} ({preview_grid.shape[1]}x{preview_grid.shape[0]})")
        if brain_preview_copy is not None:
            brain_preview_copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(preview_out, brain_preview_copy)
            print(f"Copied 4-view Link preview to {brain_preview_copy}")

        # 2. Render full 64 orbit views (48 train + 16 held-out test) at 160x128
        train_angles, test_angles = build_camera_orbit(48, 16)
        train_imgs = []
        all_pts = []
        all_cols = []
        for y, p in train_angles:
            img_ds, _, pts, cols = renderer.render_view(y, p)
            train_imgs.append(torch.from_numpy(img_ds))
            all_pts.append(torch.from_numpy(pts))
            all_cols.append(torch.from_numpy(cols))

        test_imgs = []
        for y, p in test_angles:
            img_ds, _, _, _ = renderer.render_view(y, p)
            test_imgs.append(torch.from_numpy(img_ds))
    finally:
        renderer.release()

    dataset_dict = {
        "name": "LINK",
        "slug": "link",
        "bg_rgb": BG_RGB,
        "bg_rgb555": rgb888_to_bgr555(*BG_RGB),
        "train_angles": train_angles,
        "test_angles": test_angles,
        "train_imgs": torch.stack(train_imgs, dim=0),
        "test_imgs": torch.stack(test_imgs, dim=0),
        "sfm_pts": torch.cat(all_pts, dim=0),
        "sfm_cols": torch.cat(all_cols, dim=0),
    }
    print(
        f"Rendered LINK 64-view dataset: {len(train_angles)} train + {len(test_angles)} test @ {WIDTH}x{HEIGHT}, "
        f"{dataset_dict['sfm_pts'].shape[0]} SfM surface points"
    )
    if dataset_pt_out is not None:
        dataset_pt_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dataset_dict, dataset_pt_out)
        print(f"Saved dataset cache to {dataset_pt_out}")
    return dataset_dict


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Link 4-view preview and 64-view 3DGS dataset")
    parser.add_argument("--assets-dir", type=Path, default=Path("snes-superfx-3dgs/ml/assets_3d/link"))
    parser.add_argument("--preview-out", type=Path, default=Path("snes-superfx-3dgs/ml/assets_3d/link/link_preview_4view.png"))
    parser.add_argument("--dataset-out", type=Path, default=None)
    parser.add_argument("--brain-preview", type=Path, default=None)
    args = parser.parse_args()
    build_link_dataset(args.assets_dir, args.preview_out, args.dataset_out, args.brain_preview)


if __name__ == "__main__":
    main()
