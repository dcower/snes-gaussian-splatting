"""
Headless ModernGL textured GLB renderer & normalizer for MARIO (SNES SuperFX 3DGS).

Matches SPEC.md v1 & dataset.py camera geometry to sub-pixel precision:
  - Right-handed world space in [-1, 1]^3: +X right, +Y up, -Z front (facing yaw=0, pitch=0)
  - View space: v = R @ p_world + (0, 0, cam_dist), R = Rx(pitch) @ Ry(yaw)
  - Screen projection: sx = W/2 + f * vx / vz, sy = H/2 - f * vy / vz
  - Uses 2x supersampled MSAA/box-filter rendering with 3-point museum studio lighting
    matching dataset.py's dark museum backdrop (12, 18, 34).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List, Tuple

import moderngl
import numpy as np
import trimesh
from PIL import Image


BG_RGB = (12, 18, 34)
WIDTH = 160
HEIGHT = 128
FOCAL_PX = 128.0
CAM_DIST = 2.5


VERT_SHADER = """
#version 330 core
in vec3 in_pos;
in vec3 in_norm;
in vec2 in_uv;

uniform mat3 u_rot;
uniform float u_cam_dist;
uniform float u_focal;
uniform float u_w;
uniform float u_h;
uniform float u_znear;
uniform float u_zfar;

out vec3 v_world_pos;
out vec3 v_world_norm;
out vec2 v_uv;

void main() {
    v_world_pos = in_pos;
    v_world_norm = in_norm;
    v_uv = in_uv;

    vec3 v = u_rot * in_pos + vec3(0.0, 0.0, u_cam_dist);
    float xc = (2.0 * u_focal / u_w) * v.x + (1.0 / u_w) * v.z;
    float yc = (2.0 * u_focal / u_h) * v.y - (1.0 / u_h) * v.z;
    float zc = ((u_zfar + u_znear) * v.z - 2.0 * u_zfar * u_znear) / (u_zfar - u_znear);
    gl_Position = vec4(xc, yc, zc, v.z);
}
"""

FRAG_SHADER = """
#version 330 core
in vec3 v_world_pos;
in vec3 v_world_norm;
in vec2 v_uv;

uniform sampler2D u_tex;
uniform int u_has_tex;
uniform vec4 u_base_color;
uniform int u_flip_v;
uniform vec3 u_cam_pos;

layout(location = 0) out vec4 f_color;
layout(location = 1) out vec4 f_wpos;

void main() {
    vec4 base = u_base_color;
    if (u_has_tex == 1) {
        vec2 uv = vec2(v_uv.x, u_flip_v == 1 ? (1.0 - v_uv.y) : v_uv.y);
        vec4 texel = texture(u_tex, uv);
        if (texel.a < 0.25) discard;
        base *= texel;
    }
    vec3 albedo = base.rgb;

    vec3 n = normalize(v_world_norm);
    if (!gl_FrontFacing) {
        n = -n;
    }

    // 3-point museum studio lighting matching dataset.py (world space, -Z front, +Y up)
    vec3 l_key  = normalize(vec3(-0.48, 0.65, -0.59));
    vec3 l_fill = normalize(vec3( 0.65, 0.25, -0.71));
    vec3 l_back = normalize(vec3( 0.25, 0.60,  0.76));

    float diff_key  = max(dot(n, l_key), 0.0);
    float diff_fill = max(dot(n, l_fill), 0.0);
    float diff_back = max(dot(n, l_back), 0.0);
    float wrap_key  = pow(clamp(0.5 * dot(n, l_key) + 0.5, 0.0, 1.0), 1.25);

    vec3 view_dir = normalize(u_cam_pos - v_world_pos);
    vec3 h_vec = normalize(l_key + view_dir);
    float spec_hl = pow(max(dot(n, h_vec), 0.0), 28.0) * 0.22;

    // Gentle hemisphere ambient so Mario's vibrant red/blue/skin colors pop cleanly
    float hemi = 0.5 * n.y + 0.5;
    vec3 ambient = mix(vec3(0.30, 0.31, 0.36), vec3(0.42, 0.43, 0.46), hemi);

    vec3 light = ambient
               + vec3(0.80, 0.78, 0.75) * (0.52 * diff_key + 0.48 * wrap_key)
               + vec3(0.28, 0.32, 0.38) * diff_fill
               + vec3(0.34, 0.32, 0.30) * diff_back;

    vec3 shaded = clamp(albedo * light + vec3(0.96, 0.98, 1.0) * spec_hl, 0.0, 1.0);
    f_color = vec4(shaded, 1.0);
    f_wpos = vec4(v_world_pos, 1.0);
}
"""


def rotation_matrix_np(yaw_rad: float, pitch_rad: float) -> np.ndarray:
    """Exact numpy counterpart of SPEC.md R = Rx(pitch) @ Ry(yaw)."""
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


def build_euler_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = map(math.radians, (rx_deg, ry_deg, rz_deg))
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


class TexturedGLBRenderer:
    def __init__(
        self,
        glb_path: Path,
        rot_deg: Tuple[float, float, float] = (-90.0, 180.0, 0.0),
        target_height: float = 1.78,
        y_offset: float = 0.0,
        flip_v: bool = True,
        bg_rgb: Tuple[int, int, int] = BG_RGB,
    ):
        self.glb_path = Path(glb_path)
        self.flip_v = flip_v
        self.bg_rgb = bg_rgb
        self.ctx = moderngl.create_standalone_context()
        self.prog = self.ctx.program(vertex_shader=VERT_SHADER, fragment_shader=FRAG_SHADER)

        scene = trimesh.load(str(self.glb_path), force="scene")
        R_user = build_euler_matrix(*rot_deg)

        # Extract all instanced geometry with scene graph transforms applied
        raw_parts = []
        all_verts = []
        for node_name in scene.graph.nodes_geometry:
            mat, geom_name = scene.graph.get(node_name)
            geom = scene.geometry[geom_name]
            if not isinstance(geom, trimesh.Trimesh) or len(geom.faces) == 0:
                continue

            verts = np.asarray(geom.vertices, dtype=np.float64)
            # Apply scene graph transform
            verts_h = np.concatenate([verts, np.ones((len(verts), 1))], axis=1)
            verts_w = (verts_h @ mat.T)[:, :3]
            verts_w = verts_w @ R_user.T

            # Transform vertex normals
            norms = np.asarray(geom.vertex_normals, dtype=np.float64)
            rot_part = R_user @ mat[:3, :3]
            try:
                norm_mat = np.linalg.inv(rot_part).T
            except np.linalg.LinAlgError:
                norm_mat = rot_part
            norms_w = norms @ norm_mat.T
            n_len = np.linalg.norm(norms_w, axis=1, keepdims=True)
            norms_w = norms_w / np.maximum(n_len, 1e-8)

            faces = np.asarray(geom.faces, dtype=np.int32)
            uv = getattr(geom.visual, "uv", None)
            if uv is None or len(uv) != len(verts):
                uv = np.zeros((len(verts), 2), dtype=np.float32)
            else:
                uv = np.asarray(uv, dtype=np.float32)

            material = getattr(geom.visual, "material", None)
            tex_img = None
            base_color = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
            if material is not None:
                tex_img = getattr(material, "baseColorTexture", None)
                if tex_img is None:
                    tex_img = getattr(material, "image", None)
                bcf = getattr(material, "baseColorFactor", None)
                if bcf is not None:
                    bcf_arr = np.asarray(bcf, dtype=np.float32).reshape(-1)
                    if bcf_arr.max() > 1.5:
                        bcf_arr = bcf_arr / 255.0
                    if len(bcf_arr) == 3:
                        base_color[:3] = bcf_arr
                    elif len(bcf_arr) >= 4:
                        base_color = bcf_arr[:4]

            raw_parts.append((verts_w, norms_w, uv, faces, tex_img, base_color, geom_name))
            all_verts.append(verts_w)

        stacked = np.concatenate(all_verts, axis=0)
        vmin = stacked.min(axis=0)
        vmax = stacked.max(axis=0)
        center = 0.5 * (vmin + vmax)
        extent = vmax - vmin
        scale = target_height / max(float(extent[1]), 1e-6)
        # Ensure bounding radius stays comfortably inside [-0.96, +0.96]^3
        centered = (stacked - center) * scale
        max_abs = float(np.abs(centered).max())
        if max_abs > 0.90:
            scale *= 0.90 / max_abs

        self.norm_center = center
        self.norm_scale = scale
        self.norm_rot_deg = rot_deg
        self.norm_y_offset = y_offset
        norm_verts = (stacked - center) * scale + np.array([0.0, y_offset, 0.0])
        self.bounds_min = norm_verts.min(axis=0)
        self.bounds_max = norm_verts.max(axis=0)

        # Upload VBOs + textures to ModernGL
        self.drawables = []
        for verts_w, norms_w, uv, faces, tex_img, base_color, gname in raw_parts:
            v_norm = ((verts_w - center) * scale + np.array([0.0, y_offset, 0.0])).astype(np.float32)
            f_idx = faces.reshape(-1)
            v_flat = v_norm[f_idx]
            n_flat = norms_w[f_idx].astype(np.float32)
            uv_flat = uv[f_idx].astype(np.float32)
            interleaved = np.concatenate([v_flat, n_flat, uv_flat], axis=1).astype(np.float32)
            vbo = self.ctx.buffer(interleaved.tobytes())
            vao = self.ctx.simple_vertex_array(self.prog, vbo, "in_pos", "in_norm", "in_uv")

            gl_tex = None
            if tex_img is not None:
                im = tex_img.convert("RGBA")
                gl_tex = self.ctx.texture(im.size, 4, im.tobytes())
                gl_tex.build_mipmaps()
                gl_tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
                gl_tex.repeat_x = True
                gl_tex.repeat_y = True

            self.drawables.append((vao, gl_tex, base_color, gname))

    def render_view(
        self,
        yaw_rad: float,
        pitch_rad: float,
        width: int = WIDTH,
        height: int = HEIGHT,
        focal_px: float = FOCAL_PX,
        cam_dist: float = CAM_DIST,
        supersample: int = 2,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Render one view matching SPEC.md camera geometry.
        Returns:
          img_f32: (H, W, 3) float32 in [0, 1]
          hit_pts: (K, 3) float32 world-space surface points
          hit_cols: (K, 3) float32 shaded RGB colors
        """
        W = width * supersample
        H = height * supersample
        f = focal_px * supersample

        col_tex = self.ctx.texture((W, H), 4, dtype="f4")
        pos_tex = self.ctx.texture((W, H), 4, dtype="f4")
        depth_rb = self.ctx.depth_renderbuffer((W, H))
        fbo = self.ctx.framebuffer(color_attachments=[col_tex, pos_tex], depth_attachment=depth_rb)

        fbo.use()
        self.ctx.viewport = (0, 0, W, H)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)

        bg_f = tuple(c / 255.0 for c in self.bg_rgb)
        col_tex.use(0)
        fbo.clear(red=bg_f[0], green=bg_f[1], blue=bg_f[2], alpha=0.0, depth=1.0)
        # Clear attachment 1 (world pos) alpha to 0.0
        self.ctx.clear(0.0, 0.0, 0.0, 0.0, viewport=(0, 0, W, H))
        # Re-clear color attachment 0 cleanly via separate buffer clear
        # Actually moderngl fbo.clear clears ALL color attachments to the same value,
        # so clear to (0,0,0,0) and composite bg using alpha channel!
        fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)

        R = rotation_matrix_np(yaw_rad, pitch_rad)
        cam_pos = (R.T @ np.array([0.0, 0.0, -cam_dist], dtype=np.float32)).astype(np.float32)

        # ModernGL expects column-major matrices for mat3!
        self.prog["u_rot"].write(R.T.astype(np.float32).tobytes())
        self.prog["u_cam_dist"].value = float(cam_dist)
        self.prog["u_focal"].value = float(f)
        self.prog["u_w"].value = float(W)
        self.prog["u_h"].value = float(H)
        self.prog["u_znear"].value = 0.5
        self.prog["u_zfar"].value = 6.0
        self.prog["u_flip_v"].value = 1 if self.flip_v else 0
        self.prog["u_cam_pos"].value = tuple(float(x) for x in cam_pos)

        for vao, gl_tex, base_color, _ in self.drawables:
            if gl_tex is not None:
                gl_tex.use(location=0)
                self.prog["u_tex"].value = 0
                self.prog["u_has_tex"].value = 1
            else:
                self.prog["u_has_tex"].value = 0
            self.prog["u_base_color"].value = tuple(float(x) for x in base_color)
            vao.render(moderngl.TRIANGLES)

        col_raw = np.frombuffer(fbo.read(attachment=0, components=4, dtype="f4"), dtype=np.float32).reshape(H, W, 4)
        pos_raw = np.frombuffer(fbo.read(attachment=1, components=4, dtype="f4"), dtype=np.float32).reshape(H, W, 4)
        # OpenGL origin is bottom-left -> flip vertically to match top-left image coords
        col_raw = col_raw[::-1].copy()
        pos_raw = pos_raw[::-1].copy()

        fbo.release()
        col_tex.release()
        pos_tex.release()
        depth_rb.release()

        alpha = col_raw[..., 3:4]
        bg_arr = np.array(bg_f, dtype=np.float32).reshape(1, 1, 3)
        img_hi = col_raw[..., :3] * alpha + bg_arr * (1.0 - alpha)

        if supersample > 1:
            img = img_hi.reshape(height, supersample, width, supersample, 3).mean(axis=(1, 3))
        else:
            img = img_hi

        hit_mask = pos_raw[..., 3] > 0.5
        pts = pos_raw[..., :3][hit_mask]
        cols = col_raw[..., :3][hit_mask]
        return img.astype(np.float32), pts.astype(np.float32), cols.astype(np.float32)

    def render_4view_sheet(
        self,
        out_path: Path,
        width: int = 256,
        height: int = 256,
        focal_px: float | None = None,
    ) -> None:
        if focal_px is None:
            focal_px = FOCAL_PX * (height / float(HEIGHT))
        # Front (0 deg), 3/4 (45 deg), Side (90 deg), Back (180 deg), slight 12-unit pitch (~17 deg)
        views = [
            (0.0, math.radians(10.0)),
            (math.radians(40.0), math.radians(12.0)),
            (math.radians(90.0), math.radians(10.0)),
            (math.radians(180.0), math.radians(10.0)),
        ]
        imgs = []
        for yaw, pitch in views:
            im_f, _, _ = self.render_view(yaw, pitch, width=width, height=height, focal_px=focal_px, supersample=2)
            imgs.append((np.clip(im_f, 0.0, 1.0) * 255.0).round().astype(np.uint8))
        grid = np.concatenate(imgs, axis=1)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(grid, mode="RGB").save(out_path)
        print(f"Saved 4-view preview to {out_path} ({grid.shape[1]}x{grid.shape[0]}), bounds={self.bounds_min.round(3).tolist()}..{self.bounds_max.round(3).tolist()}")


    def render_orbit_dataset_npz(
        self,
        out_npz: Path,
        width: int = WIDTH,
        height: int = HEIGHT,
        focal_px: float = FOCAL_PX,
        cam_dist: float = CAM_DIST,
        supersample: int = 2,
    ) -> None:
        """Render exact 48-train + 16-test orbit views (matching dataset.build_camera_orbit) to .npz."""
        # Exact build_camera_orbit(48, 16) from snes-superfx-3dgs/ml/dataset.py
        train_angles: List[Tuple[int, int]] = []
        for ring_i, pitch in enumerate((-14, 0, 18)):
            offset = (ring_i * 5) % 16
            for k in range(16):
                yaw = (k * 16 + offset) & 255
                train_angles.append((yaw, pitch & 255))

        test_angles: List[Tuple[int, int]] = [
            (0, 0), (32, 12), (64, 0), (96, 12),
            (128, 0), (160, 12), (192, 0), (224, 12),
            (16, (-10) & 255), (48, 22), (80, (-12) & 255), (112, 22),
            (144, (-10) & 255), (176, 22), (208, (-12) & 255), (240, 22),
        ]

        def idx_to_rad(y_i: int, p_i: int) -> Tuple[float, float]:
            yr = y_i * 2.0 * math.pi / 256.0
            ps = p_i - 256 if p_i >= 128 else p_i
            pr = ps * 2.0 * math.pi / 256.0
            return yr, pr

        train_imgs = []
        all_pts = []
        all_cols = []
        for y_i, p_i in train_angles:
            yr, pr = idx_to_rad(y_i, p_i)
            im_f, pts, cols = self.render_view(yr, pr, width=width, height=height, focal_px=focal_px, cam_dist=cam_dist, supersample=supersample)
            train_imgs.append(im_f)
            if pts.shape[0] > 900:
                stride = max(1, pts.shape[0] // 900)
                pts = pts[::stride]
                cols = cols[::stride]
            all_pts.append(pts)
            all_cols.append(cols)

        test_imgs = []
        for y_i, p_i in test_angles:
            yr, pr = idx_to_rad(y_i, p_i)
            im_f, _, _ = self.render_view(yr, pr, width=width, height=height, focal_px=focal_px, cam_dist=cam_dist, supersample=supersample)
            test_imgs.append(im_f)

        out_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_npz,
            train_angles=np.array(train_angles, dtype=np.int32),
            test_angles=np.array(test_angles, dtype=np.int32),
            train_imgs=np.stack(train_imgs, axis=0).astype(np.float32),
            test_imgs=np.stack(test_imgs, axis=0).astype(np.float32),
            sfm_pts=np.concatenate(all_pts, axis=0).astype(np.float32),
            sfm_cols=np.concatenate(all_cols, axis=0).astype(np.float32),
            bounds_min=self.bounds_min.astype(np.float32),
            bounds_max=self.bounds_max.astype(np.float32),
            bg_rgb=np.array(self.bg_rgb, dtype=np.int32),
        )
        print(
            f"Saved 64-view MARIO dataset to {out_npz} "
            f"(48 train + 16 test, {sum(len(x) for x in all_pts):,} surface pts)"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("glb", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--export-dataset", type=Path, default=None)
    ap.add_argument("--rx", type=float, default=-90.0)
    ap.add_argument("--ry", type=float, default=180.0)
    ap.add_argument("--rz", type=float, default=0.0)
    ap.add_argument("--height", type=float, default=1.78)
    ap.add_argument("--flip-v", type=int, default=1)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--height-px", type=int, default=256)
    ap.add_argument("--supersample", type=int, default=2)
    args = ap.parse_args()

    r = TexturedGLBRenderer(
        args.glb,
        rot_deg=(args.rx, args.ry, args.rz),
        target_height=args.height,
        flip_v=bool(args.flip_v),
    )
    if args.out is not None:
        r.render_4view_sheet(args.out, width=args.width, height=args.height_px)
    if args.export_dataset is not None:
        r.render_orbit_dataset_npz(args.export_dataset, supersample=args.supersample)


if __name__ == "__main__":
    main()
