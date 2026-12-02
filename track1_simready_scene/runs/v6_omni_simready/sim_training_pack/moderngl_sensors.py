"""RTX 3070 OpenGL 3.3 Offscreen Multi-Pass Sensor Suite (ModernGL).

Pure-Python linear `scene.usda` parser (`split` + `np.fromstring`, <0.15s, no `pxr`) +
procedural 12-link Mobile Franka Emika Panda meshes + single-context OpenGL 3.3 MRT FBO:
  - `rgb`: uint8 (H, W, 3) PBR ACES-tonemapped beauty pass
  - `depth_m`: float32 (H, W) exact metric linear depth in meters
  - `normals`: float32 (H, W, 3) unit world normals
  - `semantic_mask`: int32 (H, W) via R32I integer attachment (`BLEND` disabled, zero edge bleed)
  - `wrist_rgb`, `wrist_depth_m`, `wrist_semantic_mask`: wrist camera mounted on Franka EE
  - `lidar_points`: (K, 5) [x, y, z, semantic_id, reflectivity] metric point cloud
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import moderngl
import numpy as np


# ---------------------------------------------------------------------------
# Math Helpers (Y-up Right-Handed Frame)
# ---------------------------------------------------------------------------

def perspective_mat(fov_deg: float, aspect: float, near: float = 0.05, far: float = 35.0) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / max(aspect, 1e-4)
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def look_at_mat(eye: np.ndarray | list[float], target: np.ndarray | list[float], up=(0.0, 1.0, 0.0)) -> np.ndarray:
    e = np.asarray(eye, dtype=np.float32)
    t = np.asarray(target, dtype=np.float32)
    u = np.asarray(up, dtype=np.float32)
    f = t - e
    fn = float(np.linalg.norm(f))
    f = f / max(fn, 1e-8)
    s = np.cross(f, u)
    sn = float(np.linalg.norm(s))
    if sn < 1e-6:
        u_alt = np.array([1.0, 0.0, 0.0], dtype=np.float32) if abs(float(f[1])) > 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        s = np.cross(f, u_alt)
        sn = float(np.linalg.norm(s))
    s = s / max(sn, 1e-8)
    u2 = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3] = s
    m[1, :3] = u2
    m[2, :3] = -f
    m[0, 3] = -float(np.dot(s, e))
    m[1, 3] = -float(np.dot(u2, e))
    m[2, 3] = float(np.dot(f, e))
    return m


def _euler_xyz_deg_mat4(pos: list[float] | np.ndarray, rot_deg: list[float] | np.ndarray | None = None) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    if rot_deg is not None:
        rx, ry, rz = [math.radians(float(a)) for a in rot_deg]
        cx, sx = math.cos(rx), math.sin(rx)
        cy, sy = math.cos(ry), math.sin(ry)
        cz, sz = math.cos(rz), math.sin(rz)
        Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
        Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
        m[:3, :3] = Rz @ Ry @ Rx
    m[0, 3], m[1, 3], m[2, 3] = float(pos[0]), float(pos[1]), float(pos[2])
    return m


def _rot_pos_to_mat4(rot3: np.ndarray, pos3: np.ndarray) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[:3, :3] = rot3.astype(np.float32)
    m[:3, 3] = pos3.astype(np.float32)
    return m


# ---------------------------------------------------------------------------
# Shaders (OpenGL 3.3 Core, Zero-Blend Integer R32I Semantic Attachment)
# ---------------------------------------------------------------------------

MRT_VERT_SHADER = """
#version 330 core
layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_norm;
layout(location = 2) in vec3 in_col;

uniform mat4 u_model;
uniform mat3 u_norm_mat;
uniform mat4 u_view;
uniform mat4 u_proj;

out vec3 v_world_pos;
out vec3 v_world_norm;
out vec3 v_view_pos;
out vec3 v_col;

void main() {
    vec4 wp = u_model * vec4(in_pos, 1.0);
    vec4 vp = u_view * wp;
    gl_Position = u_proj * vp;
    v_world_pos = wp.xyz;
    vec3 wn = u_norm_mat * in_norm;
    float nlen = length(wn);
    v_world_norm = (nlen > 1e-6) ? (wn / nlen) : vec3(0.0, 1.0, 0.0);
    v_view_pos = vp.xyz;
    v_col = in_col;
}
"""

MRT_FRAG_SHADER = """
#version 330 core
in vec3 v_world_pos;
in vec3 v_world_norm;
in vec3 v_view_pos;
in vec3 v_col;

uniform vec3 u_cam_pos;
uniform float u_rough;
uniform float u_metal;
uniform float u_clearcoat;
uniform int u_seg_id;

layout(location = 0) out vec4 out_rgb;
layout(location = 1) out float out_depth_m;
layout(location = 2) out vec4 out_normals;
layout(location = 3) out int out_seg_id;

void main() {
    vec3 N = normalize(v_world_norm);
    vec3 V = normalize(u_cam_pos - v_world_pos);
    if (dot(N, V) < 0.0) N = -N;
    vec3 albedo = v_col;

    // Subtle procedural marble floor tile grout cues for visual depth & richness
    if (u_seg_id == 1 && abs(N.y) > 0.85) {
        vec2 tile = abs(fract(v_world_pos.xz / 0.60 - 0.5) - 0.5);
        float grout = smoothstep(0.0, 0.015, min(tile.x, tile.y));
        float vein = 0.06 * sin(v_world_pos.x * 5.2 + sin(v_world_pos.z * 3.7) * 1.4);
        albedo = mix(albedo * 0.72, albedo * (1.0 + vein), grout);
    }

    float rough = clamp(u_rough, 0.05, 1.0);
    float metal = clamp(u_metal, 0.0, 1.0);

    // Key window daylight + ceiling ring fill + bounce (balanced dynamic range, non-clipped highlights)
    vec3 L1 = normalize(vec3(0.45, 0.72, 0.52));
    vec3 key_col = vec3(1.18, 1.14, 1.06);
    vec3 L2 = normalize(vec3(-0.62, 0.50, -0.58));
    vec3 fill_col = vec3(0.42, 0.46, 0.54);

    vec3 H1 = normalize(L1 + V);
    vec3 H2 = normalize(L2 + V);
    float ndl1 = max(dot(N, L1), 0.0);
    float ndl2 = max(dot(N, L2), 0.0);
    float ndh1 = max(dot(N, H1), 0.0);
    float ndh2 = max(dot(N, H2), 0.0);

    float sp = mix(112.0, 8.0, rough * rough);
    float fres = pow(1.0 - max(dot(N, V), 0.0), 4.0);
    vec3 F0 = mix(vec3(0.04), albedo, metal);

    vec3 diff = albedo * (1.0 - metal * 0.75) * (ndl1 * key_col + ndl2 * fill_col);
    vec3 spec = (F0 + (1.0 - F0) * fres) * (pow(ndh1, sp) * key_col + pow(ndh2, sp * 0.6) * fill_col) * mix(1.4, 0.12, rough);
    float cc_spec = u_clearcoat * pow(ndh1, 140.0) * 0.45;

    float hemi = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 sky_amb = mix(vec3(0.14, 0.14, 0.15), vec3(0.30, 0.32, 0.36), hemi);
    float edge_ao = clamp(0.65 + 0.35 * clamp(v_world_pos.y * 1.4, 0.0, 1.0), 0.65, 1.0);
    vec3 col = albedo * sky_amb * edge_ao + diff + spec + vec3(cc_spec);

    // ACES Filmic Tonemap + sRGB Gamma
    col = clamp(col, 0.0, 16.0);
    vec3 aces = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
    vec3 srgb = pow(clamp(aces, 0.0, 1.0), vec3(1.0 / 2.2));

    out_rgb = vec4(srgb, 1.0);
    out_depth_m = max(0.05, -v_view_pos.z);
    out_normals = vec4(N, 1.0);
    out_seg_id = u_seg_id;
}
"""


# ---------------------------------------------------------------------------
# Fast Pure-Python USDA Mesh & Procedural Franka Mesh Builder
# ---------------------------------------------------------------------------

_TRANS_TUPLE = str.maketrans("(),", "   ")


def _extract_array_slice(block: str, marker: str) -> str | None:
    idx = block.find(marker)
    if idx < 0:
        return None
    lb = block.find("[", idx + len(marker))
    rb = block.find("]", lb + 1)
    if lb < 0 or rb <= lb:
        return None
    return block[lb + 1 : rb]


def _extract_vec3(header: str, key: str, default: tuple[float, float, float]) -> list[float]:
    idx = header.find(key)
    if idx < 0:
        return list(default)
    lp = header.find("(", idx)
    rp = header.find(")", lp + 1)
    if lp < 0 or rp <= lp:
        return list(default)
    arr = np.fromstring(header[lp + 1 : rp], sep=",", dtype=np.float64)
    return arr[:3].tolist() if len(arr) >= 3 else list(default)


def _parse_usda_materials(usda_text: str) -> dict[str, dict[str, Any]]:
    mats: dict[str, dict[str, Any]] = {}
    looks_idx = usda_text.find('def Scope "Looks"')
    if looks_idx < 0:
        return mats
    sf_idx = usda_text.find('def Scope "StaticFacility"', looks_idx)
    looks_txt = usda_text[looks_idx:sf_idx] if sf_idx > looks_idx else usda_text[looks_idx:]

    for chunk in looks_txt.split('def Material "')[1:]:
        q = chunk.find('"')
        if q <= 0:
            continue
        mname = chunk[:q]
        rgb = [0.65, 0.65, 0.65]
        fb_idx = chunk.find("float4 inputs:fallback = (")
        if fb_idx >= 0:
            s0 = fb_idx + len("float4 inputs:fallback = (")
            s1 = chunk.find(")", s0)
            vals = np.fromstring(chunk[s0:s1], sep=",", dtype=np.float64)
            if len(vals) >= 3:
                rgb = vals[:3].tolist()
        else:
            dc_idx = chunk.find("color3f inputs:diffuseColor = (")
            if dc_idx >= 0:
                s0 = dc_idx + len("color3f inputs:diffuseColor = (")
                s1 = chunk.find(")", s0)
                vals = np.fromstring(chunk[s0:s1], sep=",", dtype=np.float64)
                if len(vals) >= 3:
                    rgb = vals[:3].tolist()

        def _fval(k: str, dflt: float) -> float:
            fi = chunk.find(k)
            if fi < 0:
                return dflt
            eq = chunk.find("=", fi)
            nl = chunk.find("\n", eq)
            try:
                return float(chunk[eq + 1 : nl].strip())
            except Exception:
                return dflt

        mats[mname] = {
            "rgb": rgb,
            "roughness": _fval("inputs:roughness", 0.5),
            "metallic": _fval("inputs:metallic", 0.0),
            "clearcoat": _fval("inputs:clearcoat", 0.0),
        }
    return mats


@dataclass
class MeshChunk:
    name: str
    owner_kind: str  # static | art_base | art_link | prop | robot
    owner_id: str
    seg_id: int
    material_ref: str
    roughness: float
    metalness: float
    clearcoat: float
    interleaved: np.ndarray  # (V_tri, 9) float32: pos3, norm3, col3
    static_model: np.ndarray  # (4, 4) float32


def _build_interleaved_mesh(
    pts: np.ndarray,
    nrms: np.ndarray,
    tris: np.ndarray,
    rgb: list[float],
) -> np.ndarray:
    t_flat = tris.ravel()
    p_tri = pts[t_flat].astype(np.float32)
    if len(nrms) == len(pts):
        n_tri = nrms[t_flat].astype(np.float32)
    else:
        p0 = pts[tris[:, 0]]
        p1 = pts[tris[:, 1]]
        p2 = pts[tris[:, 2]]
        fn = np.cross(p1 - p0, p2 - p0)
        ln = np.linalg.norm(fn, axis=1, keepdims=True)
        fn = fn / np.maximum(ln, 1e-8)
        n_tri = np.repeat(fn, 3, axis=0).astype(np.float32)
    c_tri = np.broadcast_to(np.asarray(rgb, dtype=np.float32)[None, :], (len(p_tri), 3)).copy()
    return np.ascontiguousarray(np.hstack([p_tri, n_tri, c_tri]), dtype=np.float32)


def _parse_mesh_chunk(
    mesh_block: str,
    mats: dict[str, dict[str, Any]],
) -> tuple[str, str, np.ndarray] | None:
    q = mesh_block.find('"')
    mname = mesh_block[:q] if q > 0 else "mesh"
    b0 = mesh_block.find("{")
    b1 = mesh_block.find("}", b0)
    body = mesh_block[b0 + 1 : b1] if b1 > b0 else mesh_block[b0 + 1 :]

    s_cnt = _extract_array_slice(body, "faceVertexCounts")
    s_idx = _extract_array_slice(body, "faceVertexIndices")
    s_pts = _extract_array_slice(body, "points")
    s_nrm = _extract_array_slice(body, "normals")
    if s_cnt is None or s_idx is None or s_pts is None:
        return None

    counts = np.fromstring(s_cnt, sep=",", dtype=np.int64)
    indices = np.fromstring(s_idx, sep=",", dtype=np.int64)
    pts = np.fromstring(s_pts.translate(_TRANS_TUPLE), sep=" ", dtype=np.float64).reshape(-1, 3)
    nrms = np.fromstring(s_nrm.translate(_TRANS_TUPLE), sep=" ", dtype=np.float64).reshape(-1, 3) if s_nrm else np.zeros((0, 3))

    if np.all(counts == 3):
        tris = indices.reshape(-1, 3)
    else:
        t_list: list[list[int]] = []
        cur = 0
        for c in counts:
            ci = int(c)
            if ci >= 3:
                v0 = int(indices[cur])
                for k in range(1, ci - 1):
                    t_list.append([v0, int(indices[cur + k]), int(indices[cur + k + 1])])
            cur += max(0, ci)
        tris = np.asarray(t_list, dtype=np.int64)

    mat_ref = "default"
    mb_idx = body.find("rel material:binding = <")
    if mb_idx >= 0:
        s0 = mb_idx + len("rel material:binding = <")
        s1 = body.find(">", s0)
        mat_path = body[s0:s1]
        mat_ref = mat_path.rsplit("/", 1)[-1]

    minfo = mats.get(mat_ref, {"rgb": [0.7, 0.7, 0.7], "roughness": 0.5, "metallic": 0.0, "clearcoat": 0.0})
    inter = _build_interleaved_mesh(pts, nrms, tris, minfo["rgb"])
    return mname, mat_ref, inter


def _build_box_mesh(size_xyz: tuple[float, float, float], center=(0.0, 0.0, 0.0), rgb=(0.9, 0.9, 0.9)) -> np.ndarray:
    hx, hy, hz = size_xyz[0] * 0.5, size_xyz[1] * 0.5, size_xyz[2] * 0.5
    cx, cy, cz = center
    corners = np.array([
        [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
        [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
    ], dtype=np.float32) + np.array([cx, cy, cz], dtype=np.float32)
    faces = [
        ((0, 3, 2, 1), (0, 0, -1)), ((4, 5, 6, 7), (0, 0, 1)),
        ((0, 1, 5, 4), (0, -1, 0)), ((2, 3, 7, 6), (0, 1, 0)),
        ((1, 2, 6, 5), (1, 0, 0)), ((3, 0, 4, 7), (-1, 0, 0)),
    ]
    rows = []
    c_arr = np.asarray(rgb, dtype=np.float32)
    for (a, b, c, d), n in faces:
        n_arr = np.asarray(n, dtype=np.float32)
        for idx in (a, b, c, a, c, d):
            rows.append(np.concatenate([corners[idx], n_arr, c_arr]))
    return np.ascontiguousarray(rows, dtype=np.float32)


def _build_cyl_mesh(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    r0: float,
    r1: float,
    segs: int = 16,
    rgb=(0.92, 0.92, 0.90),
) -> np.ndarray:
    a = np.asarray(p0, dtype=np.float32)
    b = np.asarray(p1, dtype=np.float32)
    ax = b - a
    L = float(np.linalg.norm(ax))
    if L < 1e-5:
        return np.zeros((0, 9), dtype=np.float32)
    z_dir = ax / L
    ref = np.array([0.0, 1.0, 0.0], dtype=np.float32) if abs(float(z_dir[1])) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
    x_dir = np.cross(ref, z_dir)
    x_dir /= max(float(np.linalg.norm(x_dir)), 1e-8)
    y_dir = np.cross(z_dir, x_dir)
    c_arr = np.asarray(rgb, dtype=np.float32)
    dr = (r0 - r1) / L
    rows = []
    for i in range(segs):
        t0 = 2.0 * math.pi * i / segs
        t1 = 2.0 * math.pi * (i + 1) / segs
        d0 = math.cos(t0) * x_dir + math.sin(t0) * y_dir
        d1 = math.cos(t1) * x_dir + math.sin(t1) * y_dir
        n0 = d0 + dr * z_dir
        n0 /= max(float(np.linalg.norm(n0)), 1e-8)
        n1 = d1 + dr * z_dir
        n1 /= max(float(np.linalg.norm(n1)), 1e-8)
        v00, v10, v11, v01 = a + d0 * r0, a + d1 * r0, b + d1 * r1, b + d0 * r1
        for p, n in ((v00, n0), (v10, n1), (v11, n1), (v00, n0), (v11, n1), (v01, n0)):
            rows.append(np.concatenate([p, n, c_arr]))
        rows.extend([
            np.concatenate([a, -z_dir, c_arr]),
            np.concatenate([v10, -z_dir, c_arr]),
            np.concatenate([v00, -z_dir, c_arr]),
            np.concatenate([b, z_dir, c_arr]),
            np.concatenate([v01, z_dir, c_arr]),
            np.concatenate([v11, z_dir, c_arr]),
        ])
    return np.ascontiguousarray(rows, dtype=np.float32)


# ---------------------------------------------------------------------------
# ModernGL Sensor Renderer
# ---------------------------------------------------------------------------

class ModernGLSensorRenderer:
    """Single-context RTX 3070 ModernGL renderer emitting RGB, Metric Depth, Normals, Semantic Mask & Wrist Cam."""

    def __init__(
        self,
        pack_dir: Path,
        annotations: dict[str, Any] | None = None,
        blueprint: dict[str, Any] | None = None,
        img_size: tuple[int, int] = (320, 240),
        wrist_size: tuple[int, int] = (192, 192),
    ) -> None:
        self.pack_dir = Path(pack_dir)
        self.img_w, self.img_h = int(img_size[0]), int(img_size[1])
        self.wrist_w, self.wrist_h = int(wrist_size[0]), int(wrist_size[1])
        self.annotations = annotations or {}
        self.blueprint = blueprint or {}

        # Semantic ID map from annotations["parts"]
        self.part_seg_ids: dict[str, int] = {}
        self.part_reflectivity: dict[int, float] = {0: 0.0}
        for idx, part in enumerate(self.annotations.get("parts", []), start=1):
            pid = str(part["part_id"])
            self.part_seg_ids[pid] = idx
            nv = part.get("nonvisual_sensors") or {}
            self.part_reflectivity[idx] = float(nv.get("lidar_reflectivity", 0.65))
        # Extra IDs for articulated bases & robot links
        next_id = len(self.part_seg_ids) + 1
        self._art_base_seg_offset = next_id
        self.robot_seg_ids = {
            "mobile_base": next_id + 10,
            "pedestal": next_id + 10,
            "arm": next_id + 11,
            "gripper": next_id + 12,
        }
        for sid in self.robot_seg_ids.values():
            self.part_reflectivity[sid] = 0.78

        # Single OpenGL 3.3 standalone context (reused across all steps/resets)
        self.ctx = moderngl.create_standalone_context(require=330)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.BLEND)
        self.prog = self.ctx.program(vertex_shader=MRT_VERT_SHADER, fragment_shader=MRT_FRAG_SHADER)

        # Main MRT FBO
        self.tex_rgb = self.ctx.texture((self.img_w, self.img_h), 4, dtype="f1")
        self.tex_depth = self.ctx.texture((self.img_w, self.img_h), 1, dtype="f4")
        self.tex_norm = self.ctx.texture((self.img_w, self.img_h), 4, dtype="f4")
        self.tex_seg = self.ctx.texture((self.img_w, self.img_h), 1, dtype="i4")
        self.rb_depth = self.ctx.depth_renderbuffer((self.img_w, self.img_h))
        self.fbo_main = self.ctx.framebuffer(
            color_attachments=[self.tex_rgb, self.tex_depth, self.tex_norm, self.tex_seg],
            depth_attachment=self.rb_depth,
        )

        # Wrist MRT FBO
        self.w_tex_rgb = self.ctx.texture((self.wrist_w, self.wrist_h), 4, dtype="f1")
        self.w_tex_depth = self.ctx.texture((self.wrist_w, self.wrist_h), 1, dtype="f4")
        self.w_tex_norm = self.ctx.texture((self.wrist_w, self.wrist_h), 4, dtype="f4")
        self.w_tex_seg = self.ctx.texture((self.wrist_w, self.wrist_h), 1, dtype="i4")
        self.w_rb_depth = self.ctx.depth_renderbuffer((self.wrist_w, self.wrist_h))
        self.fbo_wrist = self.ctx.framebuffer(
            color_attachments=[self.w_tex_rgb, self.w_tex_depth, self.w_tex_norm, self.w_tex_seg],
            depth_attachment=self.w_rb_depth,
        )

        # Pre-allocated zero buffers for fast integer/depth clear
        self._zero_depth_main = np.zeros((self.img_h, self.img_w), dtype=np.float32).tobytes()
        self._zero_seg_main = np.zeros((self.img_h, self.img_w), dtype=np.int32).tobytes()
        self._zero_norm_main = np.zeros((self.img_h, self.img_w, 4), dtype=np.float32).tobytes()
        self._zero_depth_wrist = np.zeros((self.wrist_h, self.wrist_w), dtype=np.float32).tobytes()
        self._zero_seg_wrist = np.zeros((self.wrist_h, self.wrist_w), dtype=np.int32).tobytes()
        self._zero_norm_wrist = np.zeros((self.wrist_h, self.wrist_w, 4), dtype=np.float32).tobytes()

        self.scene_chunks: list[dict[str, Any]] = []
        self.robot_chunks: dict[str, dict[str, Any]] = {}
        self._load_scene_geometry()
        self._build_robot_geometry()

        # Default camera framing BOTH primary articulated joints & props + Franka
        arch = (self.blueprint.get("meta") or {}).get("archetype", "")
        presets = self.blueprint.get("camera_presets") or {}
        if arch != "photo_reconstructed" and (presets.get("front") or presets.get("hero")):
            cam_cfg = presets.get("front") or presets.get("hero")
            pos_val = cam_cfg.get("position") or cam_cfg.get("pos")
            tgt_val = cam_cfg.get("target")
            fov_val = cam_cfg.get("fov") or cam_cfg.get("fov_deg") or 62.0
            if pos_val is not None and tgt_val is not None:
                self.default_cam_pos = np.array(pos_val, dtype=np.float32)
                self.default_cam_target = np.array(tgt_val, dtype=np.float32)
                self.default_fov_deg = float(fov_val)
            else:
                self.default_cam_pos = np.array([0.88, 1.50, 2.56], dtype=np.float32)
                self.default_cam_target = np.array([-0.62, 1.16, 0.12], dtype=np.float32)
                self.default_fov_deg = 68.0
        else:
            self.default_cam_pos = np.array([0.88, 1.50, 2.56], dtype=np.float32)
            self.default_cam_target = np.array([-0.62, 1.16, 0.12], dtype=np.float32)
            self.default_fov_deg = 68.0

    def _upload_chunk(self, chunk: MeshChunk) -> dict[str, Any]:
        vbo = self.ctx.buffer(chunk.interleaved.tobytes())
        vao = self.ctx.vertex_array(self.prog, [(vbo, "3f 3f 3f", "in_pos", "in_norm", "in_col")])
        return {
            "vbo": vbo,
            "vao": vao,
            "owner_kind": chunk.owner_kind,
            "owner_id": chunk.owner_id,
            "seg_id": int(chunk.seg_id),
            "roughness": float(chunk.roughness),
            "metalness": float(chunk.metalness),
            "clearcoat": float(chunk.clearcoat),
            "static_model": chunk.static_model,
        }

    def _load_scene_geometry(self) -> None:
        usda_path = self.pack_dir / "scene.usda"
        if usda_path.exists():
            usda_text = usda_path.read_text(encoding="utf-8")
            mats = _parse_usda_materials(usda_text)

            # 1) StaticFacility
            sf_idx = usda_text.find('def Scope "StaticFacility"')
            art_idx = usda_text.find('def Scope "Articulated"')
            props_idx = usda_text.find('def Scope "Props"')

            if sf_idx >= 0 and art_idx > sf_idx:
                sf_txt = usda_text[sf_idx:art_idx]
                for xblock in sf_txt.split('def Xform "')[1:]:
                    q = xblock.find('"')
                    xid = xblock[:q]
                    hdr = xblock[: xblock.find('def Scope "')]
                    t_pos = _extract_vec3(hdr, "xformOp:translate", (0, 0, 0))
                    r_deg = _extract_vec3(hdr, "xformOp:rotateXYZ", (0, 0, 0))
                    model = _euler_xyz_deg_mat4(t_pos, r_deg)
                    seg_id = self.part_seg_ids.get(xid, 2)
                    vis_idx = xblock.find('def Scope "Visual"')
                    col_idx = xblock.find('def Scope "Collision"')
                    vis_txt = xblock[vis_idx:col_idx] if (vis_idx >= 0 and col_idx > vis_idx) else xblock
                    for mchunk in vis_txt.split('def Mesh "')[1:]:
                        parsed = _parse_mesh_chunk(mchunk, mats)
                        if parsed is None:
                            continue
                        mname, mref, inter = parsed
                        mi = mats.get(mref, {})
                        self.scene_chunks.append(self._upload_chunk(MeshChunk(
                            name=mname, owner_kind="static", owner_id=xid, seg_id=seg_id,
                            material_ref=mref, roughness=mi.get("roughness", 0.5),
                            metalness=mi.get("metallic", 0.0), clearcoat=mi.get("clearcoat", 0.0),
                            interleaved=inter, static_model=model,
                        )))

            # 2) Articulated (Base + Links)
            if art_idx >= 0 and props_idx > art_idx:
                art_txt = usda_text[art_idx:props_idx]
                # Split top-level articulated assets by `        def Xform "`
                for ablock in art_txt.split('\n        def Xform "')[1:]:
                    aq = ablock.find('"')
                    aid = ablock[:aq]
                    ahdr = ablock[: ablock.find('def Xform "')]
                    root_pos = _extract_vec3(ahdr, "xformOp:translate", (0, 0, 0))
                    root_model = _euler_xyz_deg_mat4(root_pos, None)
                    base_seg = self._art_base_seg_offset
                    self._art_base_seg_offset += 1
                    self.part_reflectivity[base_seg] = 0.72

                    # Children: Base and links
                    for cblock in ablock.split('\n            def Xform "')[1:]:
                        cq = cblock.find('"')
                        cid = cblock[:cq]
                        chdr = cblock[: cblock.find('def Scope "')]
                        rel_pos = _extract_vec3(chdr, "xformOp:translate", (0, 0, 0))
                        vis_idx = cblock.find('def Scope "Visual"')
                        col_idx = cblock.find('def Scope "Collision"')
                        vis_txt = cblock[vis_idx:col_idx] if (vis_idx >= 0 and col_idx > vis_idx) else cblock
                        is_base = (cid == "Base")
                        owner_kind = "art_base" if is_base else "art_link"
                        owner_id = aid if is_base else cid
                        seg_id = base_seg if is_base else self.part_seg_ids.get(cid, base_seg)
                        model = root_model if is_base else _euler_xyz_deg_mat4([root_pos[i] + rel_pos[i] for i in range(3)], None)
                        for mchunk in vis_txt.split('def Mesh "')[1:]:
                            parsed = _parse_mesh_chunk(mchunk, mats)
                            if parsed is None:
                                continue
                            mname, mref, inter = parsed
                            mi = mats.get(mref, {})
                            self.scene_chunks.append(self._upload_chunk(MeshChunk(
                                name=mname, owner_kind=owner_kind, owner_id=owner_id, seg_id=seg_id,
                                material_ref=mref, roughness=mi.get("roughness", 0.4),
                                metalness=mi.get("metallic", 0.05), clearcoat=mi.get("clearcoat", 0.2),
                                interleaved=inter, static_model=model,
                            )))

            # 3) Free-Rigid Props
            if props_idx >= 0:
                props_txt = usda_text[props_idx:]
                for pblock in props_txt.split('def Xform "')[1:]:
                    pq = pblock.find('"')
                    pid = pblock[:pq]
                    phdr = pblock[: pblock.find('def Scope "')]
                    t_pos = _extract_vec3(phdr, "xformOp:translate", (0, 0, 0))
                    r_deg = _extract_vec3(phdr, "xformOp:rotateXYZ", (0, 0, 0))
                    model = _euler_xyz_deg_mat4(t_pos, r_deg)
                    seg_id = self.part_seg_ids.get(pid, 20)
                    vis_idx = pblock.find('def Scope "Visual"')
                    col_idx = pblock.find('def Scope "Collision"')
                    vis_txt = pblock[vis_idx:col_idx] if (vis_idx >= 0 and col_idx > vis_idx) else pblock
                    for mchunk in vis_txt.split('def Mesh "')[1:]:
                        parsed = _parse_mesh_chunk(mchunk, mats)
                        if parsed is None:
                            continue
                        mname, mref, inter = parsed
                        mi = mats.get(mref, {})
                        self.scene_chunks.append(self._upload_chunk(MeshChunk(
                            name=mname, owner_kind="prop", owner_id=pid, seg_id=seg_id,
                            material_ref=mref, roughness=mi.get("roughness", 0.45),
                            metalness=mi.get("metallic", 0.05), clearcoat=mi.get("clearcoat", 0.1),
                            interleaved=inter, static_model=model,
                        )))

        # Fallback if scene.usda missing or empty
        if not self.scene_chunks and self.blueprint:
            for asset in self.blueprint.get("assets", []):
                aid = asset["id"]
                seg_id = self.part_seg_ids.get(aid, 1)
                model = _euler_xyz_deg_mat4(asset.get("world_pos", [0, 0, 0]), asset.get("world_rot_deg"))
                for col in asset.get("colliders", []):
                    if col["shape"] == "box":
                        inter = _build_box_mesh(tuple(col["size"]), tuple(col["local_pos"]), (0.6, 0.6, 0.6))
                    else:
                        r = float(col.get("radius", 0.05))
                        h = float(col.get("height", r * 2))
                        lp = col["local_pos"]
                        inter = _build_cyl_mesh((lp[0], lp[1] - h * 0.5, lp[2]), (lp[0], lp[1] + h * 0.5, lp[2]), r, r, 16, (0.6, 0.6, 0.6))
                    self.scene_chunks.append(self._upload_chunk(MeshChunk(
                        name=col["id"], owner_kind="prop" if asset["mobility"] == "free_rigid" else "static",
                        owner_id=aid, seg_id=seg_id, material_ref="default",
                        roughness=0.5, metalness=0.05, clearcoat=0.0,
                        interleaved=inter, static_model=model,
                    )))

    def _build_robot_geometry(self) -> None:
        white = (0.91, 0.92, 0.93)
        dark = (0.17, 0.19, 0.22)
        accent = (0.14, 0.48, 0.85)
        specs = {
            "mobile_base": (
                np.vstack([
                    _build_box_mesh((0.46, 0.14, 0.40), (0.0, 0.0, 0.0), dark),
                    _build_box_mesh((0.48, 0.03, 0.42), (0.0, -0.04, 0.0), accent),
                ]),
                self.robot_seg_ids["mobile_base"], 0.38, 0.55,
            ),
            "pedestal": (
                _build_cyl_mesh((0.0, -0.21, 0.0), (0.0, 0.10, 0.0), 0.095, 0.085, 18, dark),
                self.robot_seg_ids["pedestal"], 0.35, 0.65,
            ),
            "panda_link0": (_build_cyl_mesh((0, 0, 0), (0, 0, 0.16), 0.075, 0.068, 16, dark), self.robot_seg_ids["arm"], 0.3, 0.4),
            "panda_link1": (_build_cyl_mesh((0, 0, -0.18), (0, 0, 0.05), 0.062, 0.060, 16, white), self.robot_seg_ids["arm"], 0.25, 0.1),
            "panda_link2": (_build_cyl_mesh((0, 0, -0.04), (0, -0.28, 0), 0.058, 0.054, 16, white), self.robot_seg_ids["arm"], 0.25, 0.1),
            "panda_link3": (_build_cyl_mesh((0, 0, -0.15), (0, 0, 0.05), 0.055, 0.052, 16, dark), self.robot_seg_ids["arm"], 0.3, 0.3),
            "panda_link4": (_build_cyl_mesh((0, 0, -0.05), (0, 0.22, 0), 0.052, 0.048, 16, white), self.robot_seg_ids["arm"], 0.25, 0.1),
            "panda_link5": (_build_cyl_mesh((0, 0, -0.24), (0, 0, 0.03), 0.048, 0.042, 16, white), self.robot_seg_ids["arm"], 0.25, 0.1),
            "panda_link6": (_build_cyl_mesh((0, 0, -0.04), (0.07, 0, 0), 0.042, 0.038, 14, dark), self.robot_seg_ids["arm"], 0.3, 0.3),
            "panda_link7": (_build_cyl_mesh((0, 0, 0.0), (0, 0, 0.09), 0.040, 0.036, 14, white), self.robot_seg_ids["arm"], 0.25, 0.2),
            "panda_hand": (_build_box_mesh((0.042, 0.145, 0.056), (0.0, 0.0, -0.025), dark), self.robot_seg_ids["gripper"], 0.32, 0.5),
            "leftfinger": (_build_box_mesh((0.016, 0.012, 0.056), (0.0, 0.0, -0.025), accent), self.robot_seg_ids["gripper"], 0.25, 0.4),
            "rightfinger": (_build_box_mesh((0.016, 0.012, 0.056), (0.0, 0.0, -0.025), accent), self.robot_seg_ids["gripper"], 0.25, 0.4),
        }
        for name, (inter, sid, rough, metal) in specs.items():
            vbo = self.ctx.buffer(inter.tobytes())
            vao = self.ctx.vertex_array(self.prog, [(vbo, "3f 3f 3f", "in_pos", "in_norm", "in_col")])
            self.robot_chunks[name] = {
                "vbo": vbo, "vao": vao, "seg_id": sid, "roughness": rough, "metalness": metal, "clearcoat": 0.15,
            }

    def _draw_pass(
        self,
        fbo: moderngl.Framebuffer,
        width: int,
        height: int,
        zero_depth_bytes: bytes,
        zero_seg_bytes: bytes,
        zero_norm_bytes: bytes,
        tex_depth: moderngl.Texture,
        tex_seg: moderngl.Texture,
        tex_norm: moderngl.Texture,
        cam_pos: np.ndarray,
        cam_target: np.ndarray,
        fov_deg: float,
        prop_poses: dict[str, tuple[np.ndarray, np.ndarray]],
        joint_poses: dict[str, tuple[np.ndarray, np.ndarray]],
        robot_fk: dict[str, Any],
        gripper_width: float,
    ) -> None:
        fbo.use()
        self.ctx.viewport = (0, 0, width, height)
        self.ctx.disable(moderngl.BLEND)
        self.ctx.enable(moderngl.DEPTH_TEST)
        fbo.clear(0.11, 0.12, 0.14, 1.0, depth=1.0)
        tex_depth.write(zero_depth_bytes)
        tex_seg.write(zero_seg_bytes)
        tex_norm.write(zero_norm_bytes)

        V = look_at_mat(cam_pos, cam_target)
        P = perspective_mat(fov_deg, width / float(height), near=0.05, far=35.0)
        prog = self.prog
        prog["u_view"].write(V.T.tobytes())
        prog["u_proj"].write(P.T.tobytes())
        prog["u_cam_pos"].value = (float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]))

        for ch in self.scene_chunks:
            okind = ch["owner_kind"]
            oid = ch["owner_id"]
            if okind == "prop" and oid in prop_poses:
                p_pos, p_rot = prop_poses[oid]
                model = _rot_pos_to_mat4(p_rot, p_pos)
            elif okind == "art_link" and oid in joint_poses:
                j_pos, j_rot = joint_poses[oid]
                model = _rot_pos_to_mat4(j_rot, j_pos)
            else:
                model = ch["static_model"]

            prog["u_model"].write(model.T.tobytes())
            prog["u_norm_mat"].write(model[:3, :3].T.tobytes())
            prog["u_rough"].value = ch["roughness"]
            prog["u_metal"].value = ch["metalness"]
            prog["u_clearcoat"].value = ch["clearcoat"]
            prog["u_seg_id"].value = ch["seg_id"]
            ch["vao"].render()

        # Render 12-link Mobile Franka Panda
        l_trans: dict[str, np.ndarray] = robot_fk.get("link_transforms", {})
        for lname in (
            "mobile_base", "pedestal", "panda_link0", "panda_link1", "panda_link2",
            "panda_link3", "panda_link4", "panda_link5", "panda_link6", "panda_link7", "panda_hand",
        ):
            T = l_trans.get(lname)
            rc = self.robot_chunks.get(lname)
            if T is None or rc is None:
                continue
            m = T.astype(np.float32)
            prog["u_model"].write(m.T.tobytes())
            prog["u_norm_mat"].write(m[:3, :3].T.tobytes())
            prog["u_rough"].value = rc["roughness"]
            prog["u_metal"].value = rc["metalness"]
            prog["u_clearcoat"].value = rc["clearcoat"]
            prog["u_seg_id"].value = rc["seg_id"]
            rc["vao"].render()

        T_tcp = l_trans.get("panda_fingers")
        if T_tcp is not None:
            half_w = max(0.008, float(gripper_width) * 0.5 + 0.006)
            for fname, sign in (("leftfinger", -1.0), ("rightfinger", 1.0)):
                rc = self.robot_chunks[fname]
                m = T_tcp.astype(np.float32).copy()
                m[:3, 3] = m[:3, 3] + m[:3, 1] * (sign * half_w)
                prog["u_model"].write(m.T.tobytes())
                prog["u_norm_mat"].write(m[:3, :3].T.tobytes())
                prog["u_rough"].value = rc["roughness"]
                prog["u_metal"].value = rc["metalness"]
                prog["u_clearcoat"].value = rc["clearcoat"]
                prog["u_seg_id"].value = rc["seg_id"]
                rc["vao"].render()

    def render_sensors(
        self,
        prop_poses: dict[str, tuple[np.ndarray, np.ndarray]],
        joint_poses: dict[str, tuple[np.ndarray, np.ndarray]],
        robot_fk: dict[str, Any],
        gripper_width: float = 0.06,
        cam_pos: np.ndarray | None = None,
        cam_target: np.ndarray | None = None,
        fov_deg: float | None = None,
    ) -> dict[str, Any]:
        cp = self.default_cam_pos if cam_pos is None else np.asarray(cam_pos, dtype=np.float32)
        ct = self.default_cam_target if cam_target is None else np.asarray(cam_target, dtype=np.float32)
        fov = self.default_fov_deg if fov_deg is None else float(fov_deg)

        # Pass 1: Main room multi-pass sensor camera
        self._draw_pass(
            self.fbo_main, self.img_w, self.img_h,
            self._zero_depth_main, self._zero_seg_main, self._zero_norm_main,
            self.tex_depth, self.tex_seg, self.tex_norm,
            cp, ct, fov, prop_poses, joint_poses, robot_fk, gripper_width,
        )
        rgb = np.frombuffer(self.tex_rgb.read(), dtype=np.uint8).reshape(self.img_h, self.img_w, 4)[::-1, :, :3].copy()
        depth_m = np.frombuffer(self.tex_depth.read(), dtype=np.float32).reshape(self.img_h, self.img_w)[::-1].copy()
        normals = np.frombuffer(self.tex_norm.read(), dtype=np.float32).reshape(self.img_h, self.img_w, 4)[::-1, :, :3].copy()
        semantic_mask = np.frombuffer(self.tex_seg.read(), dtype=np.int32).reshape(self.img_h, self.img_w)[::-1].copy()

        # Pass 2: Wrist camera attached to 7-DOF Franka EE
        ee_pos = np.asarray(robot_fk.get("ee_pos", [0.0, 1.0, 0.0]), dtype=np.float32)
        ee_rot = np.asarray(robot_fk.get("ee_rot", np.eye(3)), dtype=np.float32)
        ee_fwd = ee_rot[:, 2]
        ee_up = -ee_rot[:, 0]
        w_eye = ee_pos - ee_fwd * 0.14 + ee_up * 0.09
        w_tgt = ee_pos + ee_fwd * 0.45
        self._draw_pass(
            self.fbo_wrist, self.wrist_w, self.wrist_h,
            self._zero_depth_wrist, self._zero_seg_wrist, self._zero_norm_wrist,
            self.w_tex_depth, self.w_tex_seg, self.w_tex_norm,
            w_eye, w_tgt, 64.0, prop_poses, joint_poses, robot_fk, gripper_width,
        )
        wrist_rgb = np.frombuffer(self.w_tex_rgb.read(), dtype=np.uint8).reshape(self.wrist_h, self.wrist_w, 4)[::-1, :, :3].copy()
        wrist_depth_m = np.frombuffer(self.w_tex_depth.read(), dtype=np.float32).reshape(self.wrist_h, self.wrist_w)[::-1].copy()
        wrist_semantic_mask = np.frombuffer(self.w_tex_seg.read(), dtype=np.int32).reshape(self.wrist_h, self.wrist_w)[::-1].copy()

        # Subsampled metric LiDAR point cloud from depth_m + semantic_mask
        stride = max(8, self.img_h // 24)
        ys = np.arange(stride // 2, self.img_h, stride)
        xs = np.arange(stride // 2, self.img_w, stride)
        gx, gy = np.meshgrid(xs, ys)
        d_sub = depth_m[gy, gx]
        s_sub = semantic_mask[gy, gx]
        valid = (d_sub > 0.05) & (d_sub < 25.0)
        fy = (self.img_h * 0.5) / math.tan(math.radians(fov) * 0.5)
        cx, cy = self.img_w * 0.5, self.img_h * 0.5
        vx_c = (gx[valid] + 0.5 - cx) * d_sub[valid] / fy
        vy_c = -(gy[valid] + 0.5 - cy) * d_sub[valid] / fy
        vz_c = -d_sub[valid]
        pts_cam = np.column_stack([vx_c, vy_c, vz_c])
        V = look_at_mat(cp, ct)
        R_c2w = V[:3, :3].T
        pts_world = (pts_cam @ R_c2w.T) + cp[None, :]
        sids = s_sub[valid].astype(np.float32)
        refl = np.array([self.part_reflectivity.get(int(si), 0.65) for si in sids], dtype=np.float32)
        lidar_points = np.column_stack([pts_world.astype(np.float32), sids, refl])

        return {
            "rgb": rgb,
            "depth_m": depth_m,
            "normals": normals,
            "semantic_mask": semantic_mask,
            "wrist_rgb": wrist_rgb,
            "wrist_depth_m": wrist_depth_m,
            "wrist_semantic_mask": wrist_semantic_mask,
            "lidar_points": lidar_points,
        }

    def close(self) -> None:
        try:
            self.ctx.release()
        except Exception:
            pass
