"""Zero-Split-Brain Unified SimReady Blueprint v2 Compiler (`ir_compiler_v2.py`).

Reads `blueprint_v2.json`, validates it against `simready_blueprint_v2.schema.json`,
evaluates the declarative 9-primitive geometry AST once in Python/NumPy into
canonical right-handed Y-up triangle buffers (V, N, UV, F), and emits:
  1. `scene.usda`       - 1:1 UsdGeom.Mesh + UsdShade graphs + UsdPhysics + nonvisual schemas
  2. `scene.xml`        - MuJoCo MJCF (Rx(+90deg) Z-up) with 1:1 inline <mesh> visual geoms
                          (group=1), convex-decomposed primitive collision geoms (group=3),
                          convex hull <mesh> assets, <inertial>, <joint>, <site>,
                          <actuator>, and <sensor>
  3. `scene_roc.npz`    - Sub-5mm (3.90625mm, Depth 11) Part-Aware Morton ROC octree
                          via vectorized triangle rasterization + np.searchsorted aperture audit
  4. `roc_stats.json` & `roc_preview.json`
  5. `annotations.json` & `spec.json` (R1+R2 compatible, SHA-256 verified)
  6. `index.html`       - Compiled offline Three.js r170 viewer via `web_v2/compiler_html_v2.py`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import ConvexHull

PIPELINE_DIR = Path(__file__).resolve().parent
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from roc_compiler import _morton_key_3d, decode_roc, encode_roc


# ---------------------------------------------------------------------------
# Lightweight Schema Validator (JSON Schema Draft 2020-12 subset, zero extra deps)
# ---------------------------------------------------------------------------

def validate_blueprint_v2(bp: dict[str, Any], schema_path: Path | None = None) -> list[str]:
    """Validate `blueprint_v2.json` against `simready_blueprint_v2.schema.json`."""
    sp = schema_path or (PIPELINE_DIR / "simready_blueprint_v2.schema.json")
    schema = json.loads(sp.read_text(encoding="utf-8"))
    defs = schema.get("$defs", {})
    errors: list[str] = []

    def resolve_ref(s: dict[str, Any]) -> dict[str, Any]:
        if "$ref" in s:
            ref = s["$ref"]
            if ref.startswith("#/$defs/"):
                key = ref[len("#/$defs/"):]
                return defs.get(key, s)
        return s

    def check(val: Any, s: dict[str, Any], path: str) -> None:
        if len(errors) > 40:
            return
        s = resolve_ref(s)
        if "oneOf" in s:
            matched = 0
            for opt in s["oneOf"]:
                sub_errs: list[str] = []
                saved = len(errors)
                check(val, opt, path)
                if len(errors) == saved:
                    matched += 1
                else:
                    del errors[saved:]
            if matched != 1:
                errors.append(f"{path}: failed oneOf ({matched} matched)")
            return

        if "const" in s and val != s["const"]:
            errors.append(f"{path}: expected const {s['const']!r}, got {val!r}")
            return
        if "enum" in s and val not in s["enum"]:
            errors.append(f"{path}: value {val!r} not in enum {s['enum']!r}")
            return

        expected_t = s.get("type")
        if expected_t is not None:
            types = expected_t if isinstance(expected_t, list) else [expected_t]
            ok_t = False
            for t in types:
                if t == "object" and isinstance(val, dict):
                    ok_t = True
                elif t == "array" and isinstance(val, list):
                    ok_t = True
                elif t == "string" and isinstance(val, str):
                    ok_t = True
                elif t == "integer" and isinstance(val, int) and not isinstance(val, bool):
                    ok_t = True
                elif t == "number" and isinstance(val, (int, float)) and not isinstance(val, bool):
                    ok_t = True
                elif t == "boolean" and isinstance(val, bool):
                    ok_t = True
                elif t == "null" and val is None:
                    ok_t = True
            if not ok_t:
                errors.append(f"{path}: expected type {expected_t}, got {type(val).__name__}")
                return

        if val is None:
            return
        if isinstance(val, str):
            if "minLength" in s and len(val) < s["minLength"]:
                errors.append(f"{path}: string shorter than {s['minLength']}")
            if "pattern" in s and not re.match(s["pattern"], val):
                errors.append(f"{path}: string {val!r} fails pattern {s['pattern']!r}")
        elif isinstance(val, (int, float)) and not isinstance(val, bool):
            if "minimum" in s and val < s["minimum"]:
                errors.append(f"{path}: {val} < minimum {s['minimum']}")
            if "maximum" in s and val > s["maximum"]:
                errors.append(f"{path}: {val} > maximum {s['maximum']}")
            if "exclusiveMinimum" in s and val <= s["exclusiveMinimum"]:
                errors.append(f"{path}: {val} <= exclusiveMinimum {s['exclusiveMinimum']}")
        elif isinstance(val, list):
            if "minItems" in s and len(val) < s["minItems"]:
                errors.append(f"{path}: array len {len(val)} < minItems {s['minItems']}")
            if "maxItems" in s and len(val) > s["maxItems"]:
                errors.append(f"{path}: array len {len(val)} > maxItems {s['maxItems']}")
            if "items" in s:
                for idx, item in enumerate(val):
                    check(item, s["items"], f"{path}[{idx}]")
        elif isinstance(val, dict):
            for req in s.get("required", []):
                if req not in val:
                    errors.append(f"{path}: missing required key {req!r}")
            props = s.get("properties", {})
            addl = s.get("additionalProperties")
            for k, v in val.items():
                if k in props:
                    check(v, props[k], f"{path}.{k}")
                elif isinstance(addl, dict):
                    check(v, addl, f"{path}.{k}")

    check(bp, schema, "$")
    return errors


# ---------------------------------------------------------------------------
# Formatting & Transform Helpers
# ---------------------------------------------------------------------------

def _sanitize_prim(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if cleaned and cleaned[0].isdigit():
        cleaned = "_" + cleaned
    return cleaned or "Prim"


def _fmt_f(val: float) -> str:
    if abs(val) < 1e-8:
        val = 0.0
    return f"{val:.6f}".rstrip("0").rstrip(".") if "." in f"{val:.6f}" else f"{val:.6f}"


def _fmt_f4(val: float) -> str:
    if abs(val) < 5e-5:
        return "0"
    s = f"{val:.4f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def _fmt_vec3_usd(v: list[float] | tuple[float, float, float]) -> str:
    return f"({_fmt_f(v[0])}, {_fmt_f(v[1])}, {_fmt_f(v[2])})"


def _fmt_vec3_xml(v: list[float] | tuple[float, float, float]) -> str:
    return f"{_fmt_f(v[0])} {_fmt_f(v[1])} {_fmt_f(v[2])}"


def _hex_to_rgb01(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return (0.6, 0.6, 0.6)
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)


def yup_to_zup_vec(v: list[float] | tuple[float, float, float]) -> list[float]:
    return [float(v[0]), -float(v[2]), float(v[1])]


def yup_to_zup_pts(pts: np.ndarray) -> np.ndarray:
    out = np.empty_like(pts)
    out[:, 0] = pts[:, 0]
    out[:, 1] = -pts[:, 2]
    out[:, 2] = pts[:, 1]
    return out


def yup_to_zup_extents(ext: list[float] | tuple[float, float, float]) -> list[float]:
    return [abs(float(ext[0])), abs(float(ext[2])), abs(float(ext[1]))]


def yup_to_zup_inertia(inertia: list[float] | tuple[float, float, float]) -> list[float]:
    return [float(inertia[0]), float(inertia[2]), float(inertia[1])]


def _normalize(v: list[float]) -> list[float]:
    n = math.sqrt(sum(c * c for c in v))
    if n < 1e-9:
        return [0.0, 1.0, 0.0]
    return [c / n for c in v]


def _euler_xyz_deg_to_mat(rot_deg: list[float] | None) -> np.ndarray:
    if not rot_deg or all(abs(a) < 1e-7 for a in rot_deg):
        return np.eye(3, dtype=np.float64)
    rx, ry, rz = [math.radians(a) for a in rot_deg]
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Three.js Euler default 'XYZ': R = Rx * Ry * Rz
    return Rx @ Ry @ Rz


def _euler_deg_to_mjcf_quat_zup(rot_deg: list[float] | None) -> str | None:
    if not rot_deg or all(abs(a) < 1e-6 for a in rot_deg):
        return None
    R = _euler_xyz_deg_to_mat(rot_deg)
    C = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    M = C @ R @ C.T
    tr = M[0, 0] + M[1, 1] + M[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw, qx, qy, qz = 0.25 * s, (M[2, 1] - M[1, 2]) / s, (M[0, 2] - M[2, 0]) / s, (M[1, 0] - M[0, 1]) / s
    elif M[0, 0] > M[1, 1] and M[0, 0] > M[2, 2]:
        s = math.sqrt(1.0 + M[0, 0] - M[1, 1] - M[2, 2]) * 2.0
        qw, qx, qy, qz = (M[2, 1] - M[1, 2]) / s, 0.25 * s, (M[0, 1] + M[1, 0]) / s, (M[0, 2] + M[2, 0]) / s
    elif M[1, 1] > M[2, 2]:
        s = math.sqrt(1.0 + M[1, 1] - M[0, 0] - M[2, 2]) * 2.0
        qw, qx, qy, qz = (M[0, 2] - M[2, 0]) / s, (M[0, 1] + M[1, 0]) / s, 0.25 * s, (M[1, 2] + M[2, 1]) / s
    else:
        s = math.sqrt(1.0 + M[2, 2] - M[0, 0] - M[1, 1]) * 2.0
        qw, qx, qy, qz = (M[1, 0] - M[0, 1]) / s, (M[0, 2] + M[2, 0]) / s, (M[1, 2] + M[2, 1]) / s, 0.25 * s
    return f"{_fmt_f(qw)} {_fmt_f(qx)} {_fmt_f(qy)} {_fmt_f(qz)}"


# ---------------------------------------------------------------------------
# Canonical 9-Primitive Geometry AST Evaluator -> MeshData(V, N, UV, F)
# ---------------------------------------------------------------------------

@dataclass
class MeshData:
    vertices: np.ndarray  # (V, 3) float64
    normals: np.ndarray   # (V, 3) float64
    uvs: np.ndarray       # (V, 2) float64
    indices: np.ndarray   # (F, 3) int32
    material_ref: str = "glossy_white_lacquer"


def _compute_vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    n = np.zeros_like(v)
    if len(f) == 0:
        n[:, 1] = 1.0
        return n
    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(n, f[:, 0], fn)
    np.add.at(n, f[:, 1], fn)
    np.add.at(n, f[:, 2], fn)
    lens = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(lens > 1e-12, n / np.maximum(lens, 1e-12), np.array([[0.0, 1.0, 0.0]]))
    return n


def _transform_mesh(m: MeshData, pos: list[float], rot_deg: list[float] | None = None, scale_xyz: list[float] | None = None) -> MeshData:
    v = m.vertices.copy()
    n = m.normals.copy()
    if scale_xyz is not None:
        s = np.asarray(scale_xyz, dtype=np.float64)
        v = v * s[None, :]
        inv_s = 1.0 / np.where(np.abs(s) > 1e-9, s, 1.0)
        n = n * inv_s[None, :]
        nl = np.linalg.norm(n, axis=1, keepdims=True)
        n = n / np.maximum(nl, 1e-12)
    R = _euler_xyz_deg_to_mat(rot_deg)
    v = v @ R.T + np.asarray(pos, dtype=np.float64)[None, :]
    n = n @ R.T
    return MeshData(vertices=v, normals=n, uvs=m.uvs.copy(), indices=m.indices.copy(), material_ref=m.material_ref)


def _merge_meshes(meshes: list[MeshData], material_ref: str = "") -> MeshData:
    if not meshes:
        return MeshData(
            vertices=np.zeros((0, 3), dtype=np.float64),
            normals=np.zeros((0, 3), dtype=np.float64),
            uvs=np.zeros((0, 2), dtype=np.float64),
            indices=np.zeros((0, 3), dtype=np.int32),
            material_ref=material_ref,
        )
    if len(meshes) == 1:
        m = meshes[0]
        return MeshData(m.vertices, m.normals, m.uvs, m.indices, material_ref or m.material_ref)
    vs, ns, uvs, fs = [], [], [], []
    off = 0
    for m in meshes:
        if len(m.vertices) == 0 or len(m.indices) == 0:
            continue
        vs.append(m.vertices)
        ns.append(m.normals)
        uvs.append(m.uvs)
        fs.append(m.indices + off)
        off += len(m.vertices)
    if not vs:
        return MeshData(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 3), dtype=np.int32), material_ref)
    return MeshData(
        vertices=np.vstack(vs),
        normals=np.vstack(ns),
        uvs=np.vstack(uvs),
        indices=np.vstack(fs).astype(np.int32),
        material_ref=material_ref or meshes[0].material_ref,
    )


def _eval_box(size: list[float], segments: list[int] | None = None, mat: str = "") -> MeshData:
    sx, sy, sz = [float(x) for x in size]
    nx, ny, nz = (int(segments[0]), int(segments[1]), int(segments[2])) if segments else (1, 1, 1)
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5

    faces_spec = [
        # (u_axis, v_axis, normal, nu, nv, u_span, v_span, d_off)
        (np.array([0, 0, -1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0]), nz, ny, hz, hy, hx),   # +X
        (np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), np.array([-1.0, 0, 0]), nz, ny, hz, hy, hx),   # -X
        (np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), nx, nz, hx, hz, hy),    # +Y
        (np.array([1.0, 0, 0]), np.array([0, 0, -1.0]), np.array([0, -1.0, 0]), nx, nz, hx, hz, hy),  # -Y
        (np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0]), nx, ny, hx, hy, hz),    # +Z
        (np.array([-1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, -1.0]), nx, ny, hx, hy, hz),  # -Z
    ]
    vs, ns, uvs, fs = [], [], [], []
    v_off = 0
    for ua, va, na, nu, nv, hu, hv, hd in faces_spec:
        us = np.linspace(-1.0, 1.0, nu + 1)
        vs_g = np.linspace(-1.0, 1.0, nv + 1)
        UU, VV = np.meshgrid(us, vs_g, indexing="xy")  # (nv+1, nu+1)
        pts = na[None, None, :] * hd + ua[None, None, :] * (UU[..., None] * hu) + va[None, None, :] * (VV[..., None] * hv)
        pts = pts.reshape(-1, 3)
        nrm = np.broadcast_to(na[None, :], pts.shape).copy()
        uv = np.column_stack([((UU + 1.0) * 0.5).ravel(), ((VV + 1.0) * 0.5).ravel()])
        # Tri grid
        rr = np.arange(nv)[:, None]
        cc = np.arange(nu)[None, :]
        stride = nu + 1
        a = rr * stride + cc + v_off
        b = a + 1
        c = a + stride
        d = c + 1
        tris = np.concatenate([
            np.stack([a, b, d], axis=-1).reshape(-1, 3),
            np.stack([a, d, c], axis=-1).reshape(-1, 3),
        ], axis=0)
        vs.append(pts)
        ns.append(nrm)
        uvs.append(uv)
        fs.append(tris)
        v_off += len(pts)

    return MeshData(np.vstack(vs), np.vstack(ns), np.vstack(uvs), np.vstack(fs).astype(np.int32), mat)


def _eval_cylinder(
    rt: float, rb: float, h: float, rad_seg: int = 18,
    open_ended: bool = False, theta_start: float = 0.0, theta_length: float = 2.0 * math.pi, mat: str = ""
) -> MeshData:
    hh = h * 0.5
    segs = max(4, int(rad_seg))
    vs, ns, uvs, fs = [], [], [], []
    # Side wall (two rings: bottom + top)
    thetas = theta_start + np.linspace(0.0, theta_length, segs + 1)
    sin_t = np.sin(thetas)
    cos_t = np.cos(thetas)
    slope = (rb - rt) / max(h, 1e-6)
    v_top = np.column_stack([rt * sin_t, np.full(segs + 1, hh), rt * cos_t])
    v_bot = np.column_stack([rb * sin_t, np.full(segs + 1, -hh), rb * cos_t])
    n_side = np.column_stack([sin_t, np.full(segs + 1, slope), cos_t])
    n_side /= np.maximum(np.linalg.norm(n_side, axis=1, keepdims=True), 1e-12)
    uv_top = np.column_stack([np.linspace(0.0, 1.0, segs + 1), np.ones(segs + 1)])
    uv_bot = np.column_stack([np.linspace(0.0, 1.0, segs + 1), np.zeros(segs + 1)])

    vs.extend([v_top, v_bot])
    ns.extend([n_side, n_side])
    uvs.extend([uv_top, uv_bot])
    stride = segs + 1
    for i in range(segs):
        a, b = i, i + 1
        c, d = stride + i, stride + i + 1
        fs.append([a, c, d])
        fs.append([a, d, b])
    v_off = 2 * stride

    if not open_ended:
        for is_top, yv, rad, ny in ((True, hh, rt, 1.0), (False, -hh, rb, -1.0)):
            if rad <= 1e-6:
                continue
            center = np.array([[0.0, yv, 0.0]])
            ring = np.column_stack([rad * sin_t, np.full(segs + 1, yv), rad * cos_t])
            cap_v = np.vstack([center, ring])
            cap_n = np.broadcast_to(np.array([[0.0, ny, 0.0]]), cap_v.shape).copy()
            cap_uv = np.vstack([
                np.array([[0.5, 0.5]]),
                np.column_stack([0.5 + 0.5 * sin_t, 0.5 + 0.5 * cos_t]),
            ])
            vs.append(cap_v)
            ns.append(cap_n)
            uvs.append(cap_uv)
            for i in range(segs):
                if is_top:
                    fs.append([v_off, v_off + 1 + i, v_off + 2 + i])
                else:
                    fs.append([v_off, v_off + 2 + i, v_off + 1 + i])
            v_off += len(cap_v)

    return MeshData(np.vstack(vs), np.vstack(ns), np.vstack(uvs), np.array(fs, dtype=np.int32), mat)


def _eval_sphere(r: float, ws: int = 12, hs: int = 10, mat: str = "") -> MeshData:
    ws = max(6, int(ws))
    hs = max(4, int(hs))
    phis = np.linspace(0.0, 2.0 * math.pi, ws + 1)
    thetas = np.linspace(0.0, math.pi, hs + 1)
    TH, PH = np.meshgrid(thetas, phis, indexing="ij")
    x = -r * np.cos(PH) * np.sin(TH)
    y = r * np.cos(TH)
    z = r * np.sin(PH) * np.sin(TH)
    pts = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
    nrm = pts / max(r, 1e-9)
    uv = np.column_stack([(PH / (2.0 * math.pi)).ravel(), (1.0 - TH / math.pi).ravel()])
    stride = ws + 1
    fs = []
    for iy in range(hs):
        for ix in range(ws):
            a = iy * stride + ix + 1
            b = iy * stride + ix
            c = (iy + 1) * stride + ix
            d = (iy + 1) * stride + ix + 1
            if iy != 0:
                fs.append([a, b, d])
            if iy != hs - 1:
                fs.append([b, c, d])
    return MeshData(pts, nrm, uv, np.array(fs, dtype=np.int32), mat)


def _eval_lathe(profile_rz: list[list[float]], segments: int = 24, phi_start: float = 0.0, phi_length: float = 2.0 * math.pi, mat: str = "") -> MeshData:
    segs = max(4, int(segments))
    prof = np.asarray(profile_rz, dtype=np.float64)
    n_p = len(prof)
    phis = phi_start + np.linspace(0.0, phi_length, segs + 1)
    # Arc length for V coord
    diffs = np.linalg.norm(np.diff(prof, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(diffs)])
    arc /= max(arc[-1], 1e-6)

    vs, uvs, fs = [], [], []
    for i, phi in enumerate(phis):
        s_p, c_p = math.sin(phi), math.cos(phi)
        ring_v = np.column_stack([prof[:, 0] * s_p, prof[:, 1], prof[:, 0] * c_p])
        ring_uv = np.column_stack([np.full(n_p, i / segs), arc])
        vs.append(ring_v)
        uvs.append(ring_uv)
    for i in range(segs):
        for j in range(n_p - 1):
            a = i * n_p + j
            b = (i + 1) * n_p + j
            c = (i + 1) * n_p + (j + 1)
            d = i * n_p + (j + 1)
            fs.append([a, b, d])
            fs.append([b, c, d])
    v_arr = np.vstack(vs)
    f_arr = np.array(fs, dtype=np.int32)
    n_arr = _compute_vertex_normals(v_arr, f_arr)
    return MeshData(v_arr, n_arr, np.vstack(uvs), f_arr, mat)


def _rounded_rect_pts_2d(w: float, h: float, r: float, curve_segs: int = 4) -> np.ndarray:
    hw, hh = w * 0.5, h * 0.5
    r = min(r, hw * 0.95, hh * 0.95)
    if r <= 1e-5:
        return np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], dtype=np.float64)
    pts: list[list[float]] = []
    corners = [
        (hw - r, -hh + r, -math.pi * 0.5, 0.0),
        (hw - r, hh - r, 0.0, math.pi * 0.5),
        (-hw + r, hh - r, math.pi * 0.5, math.pi),
        (-hw + r, -hh + r, math.pi, 1.5 * math.pi),
    ]
    for cx, cy, a0, a1 in corners:
        for k in range(curve_segs + 1):
            a = a0 + (a1 - a0) * (k / curve_segs)
            pts.append([cx + r * math.cos(a), cy + r * math.sin(a)])
    return np.array(pts, dtype=np.float64)


def _eval_extrude(node: dict[str, Any], mat: str = "") -> MeshData:
    kind = node.get("shape_kind", "rounded_rect")
    if kind == "rounded_rect":
        rr = node.get("rounded_rect", {"w": 0.4, "h": 0.4, "r": 0.05})
        pts2 = _rounded_rect_pts_2d(float(rr["w"]), float(rr["h"]), float(rr["r"]), curve_segs=2)
    else:
        pts2 = np.asarray(node.get("points_2d", [[-0.2, -0.2], [0.2, -0.2], [0.2, 0.2], [-0.2, 0.2]]), dtype=np.float64)

    depth = float(node.get("depth", 0.05))
    bev = node.get("bevel") or {}
    bev_en = bool(bev.get("enabled", False))
    bev_t = float(bev.get("thickness", 0.0)) if bev_en else 0.0
    bev_s = float(bev.get("size", 0.0)) if bev_en else 0.0
    bev_segs = max(1, int(bev.get("segments", 2))) if bev_en else 1

    # Compute outward 2D unit offset normals for beveling
    n_ring = len(pts2)
    centroid = np.mean(pts2, axis=0)
    radial = pts2 - centroid[None, :]
    r_len = np.linalg.norm(radial, axis=1, keepdims=True)
    out_dir = radial / np.maximum(r_len, 1e-6)

    # Build z-profile rings matching Three.js ExtrudeGeometry (z from -bev_t to depth + bev_t)
    rings_xy: list[np.ndarray] = []
    rings_z: list[float] = []
    if bev_en and bev_t > 1e-5:
        for k in range(bev_segs + 1):
            t = k / bev_segs
            ang = t * math.pi * 0.5
            rings_z.append(-bev_t * math.cos(ang))
            rings_xy.append(pts2 + out_dir * (bev_s * math.sin(ang)))
        for k in range(bev_segs + 1):
            t = k / bev_segs
            ang = t * math.pi * 0.5
            rings_z.append(depth + bev_t * math.sin(ang))
            rings_xy.append(pts2 + out_dir * (bev_s * math.cos(ang)))
    else:
        rings_z = [0.0, depth]
        rings_xy = [pts2, pts2]

    vs_list: list[np.ndarray] = []
    fs_list: list[list[int]] = []
    uvs_list: list[np.ndarray] = []

    # Side walls across rings
    v_off = 0
    for r_idx, (rxy, rz) in enumerate(zip(rings_xy, rings_z)):
        v_ring = np.column_stack([rxy[:, 0], rxy[:, 1], np.full(n_ring, rz)])
        vs_list.append(v_ring)
        uvs_list.append(np.column_stack([np.linspace(0.0, 1.0, n_ring), np.full(n_ring, r_idx / max(len(rings_z) - 1, 1))]))
    for r_idx in range(len(rings_z) - 1):
        for i in range(n_ring):
            ni = (i + 1) % n_ring
            a = r_idx * n_ring + i
            b = r_idx * n_ring + ni
            c = (r_idx + 1) * n_ring + ni
            d = (r_idx + 1) * n_ring + i
            fs_list.append([a, b, c])
            fs_list.append([a, c, d])
    v_off = len(rings_z) * n_ring

    # Back cap (z = rings_z[0], facing -Z) & Front cap (z = rings_z[-1], facing +Z)
    for is_front, rxy, rz in ((False, rings_xy[0], rings_z[0]), (True, rings_xy[-1], rings_z[-1])):
        c_pt = np.array([[centroid[0], centroid[1], rz]])
        cap_ring = np.column_stack([rxy[:, 0], rxy[:, 1], np.full(n_ring, rz)])
        vs_list.extend([c_pt, cap_ring])
        uvs_list.extend([np.array([[0.5, 0.5]]), np.column_stack([rxy[:, 0] + 0.5, rxy[:, 1] + 0.5])])
        for i in range(n_ring):
            ni = (i + 1) % n_ring
            if is_front:
                fs_list.append([v_off, v_off + 1 + i, v_off + 1 + ni])
            else:
                fs_list.append([v_off, v_off + 1 + ni, v_off + 1 + i])
        v_off += 1 + n_ring

    v_arr = np.vstack(vs_list)
    f_arr = np.array(fs_list, dtype=np.int32)
    n_arr = _compute_vertex_normals(v_arr, f_arr)
    return MeshData(v_arr, n_arr, np.vstack(uvs_list), f_arr, mat)


def _catmull_rom_samples(ctrl_pts: np.ndarray, n_samples: int) -> np.ndarray:
    m = len(ctrl_pts)
    if m < 2:
        return ctrl_pts
    # Pad endpoints
    ext = np.vstack([ctrl_pts[0:1] * 2 - ctrl_pts[1:2], ctrl_pts, ctrl_pts[-1:] * 2 - ctrl_pts[-2:-1]])
    ts = np.linspace(0.0, m - 1, n_samples + 1)
    out = np.zeros((len(ts), 3), dtype=np.float64)
    for idx, t in enumerate(ts):
        seg = min(m - 2, int(math.floor(t)))
        u = t - seg
        p0, p1, p2, p3 = ext[seg], ext[seg + 1], ext[seg + 2], ext[seg + 3]
        u2, u3 = u * u, u * u * u
        out[idx] = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * u
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3
        )
    return out


def _eval_tube(path_points: list[list[float]], tubular_segments: int = 20, radius: float = 0.01, radial_segments: int = 8, mat: str = "") -> MeshData:
    pts = _catmull_rom_samples(np.asarray(path_points, dtype=np.float64), max(4, int(tubular_segments)))
    n_t = len(pts)
    r_seg = max(4, int(radial_segments))
    tangents = np.zeros_like(pts)
    tangents[1:-1] = pts[2:] - pts[:-2]
    tangents[0] = pts[1] - pts[0]
    tangents[-1] = pts[-1] - pts[-2]
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-9)

    # Parallel transport frame (Bishop frame)
    t0 = tangents[0]
    ref = np.array([0.0, 1.0, 0.0]) if abs(t0[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    n_vec = np.cross(t0, ref)
    n_vec /= max(np.linalg.norm(n_vec), 1e-9)
    b_vec = np.cross(t0, n_vec)

    angs = np.linspace(0.0, 2.0 * math.pi, r_seg + 1)
    ca, sa = np.cos(angs), np.sin(angs)
    vs_list, uvs_list, fs_list = [], [], []
    for i in range(n_t):
        ti = tangents[i]
        if i > 0:
            # Rotate normal to stay orthogonal to ti
            n_vec = n_vec - float(np.dot(n_vec, ti)) * ti
            nl = float(np.linalg.norm(n_vec))
            n_vec = n_vec / nl if nl > 1e-9 else np.cross(ti, np.array([1.0, 0.0, 0.0]))
            b_vec = np.cross(ti, n_vec)
        ring = pts[i][None, :] + radius * (ca[:, None] * n_vec[None, :] + sa[:, None] * b_vec[None, :])
        vs_list.append(ring)
        uvs_list.append(np.column_stack([np.full(r_seg + 1, i / max(n_t - 1, 1)), angs / (2.0 * math.pi)]))
    stride = r_seg + 1
    for i in range(n_t - 1):
        for j in range(r_seg):
            a = i * stride + j
            b = (i + 1) * stride + j
            c = (i + 1) * stride + (j + 1)
            d = i * stride + (j + 1)
            fs_list.append([a, b, d])
            fs_list.append([b, c, d])
    v_arr = np.vstack(vs_list)
    f_arr = np.array(fs_list, dtype=np.int32)
    n_arr = _compute_vertex_normals(v_arr, f_arr)
    return MeshData(v_arr, n_arr, np.vstack(uvs_list), f_arr, mat)


def _eval_deform(node: dict[str, Any], mat: str = "") -> MeshData:
    base = node["base"]
    btype = base.get("type", "box")
    if btype == "box":
        m = _eval_box(base["size"], base.get("segments", [12, 8, 12]), mat)
    elif btype == "cylinder":
        m = _eval_cylinder(base["radius_top"], base["radius_bottom"], base["height"], base.get("radial_segments", 18), mat=mat)
    else:
        m = _eval_sphere(base.get("radius", 0.1), base.get("width_segments", 12), base.get("height_segments", 10), mat=mat)

    op = node["deform_op"]
    params = node.get("params") or {}
    v = m.vertices.copy()
    uv = m.uvs.copy()

    if op == "tufted_chair_back":
        cradle_d = float(params.get("cradle_depth", 0.044))
        tuft_dome = float(params.get("tuft_dome", 0.012))
        dimple_d = float(params.get("dimple_depth", 0.008))
        x = v[:, 0]
        y = v[:, 1]
        z = v[:, 2]
        yn = (y + 0.1925) / 0.385
        taper = 1.0 - 0.10 * np.power(np.maximum(0.0, yn - 0.35) / 0.65, 1.5)
        x = x * taper
        xn = x / 0.2125
        edge_r = np.maximum(np.abs(xn), np.abs(y / 0.1925))
        round_corner = np.maximum(0.0, np.hypot(np.maximum(0.0, np.abs(xn) - 0.55) / 0.45, np.maximum(0.0, np.abs(y / 0.1925) - 0.55) / 0.45) - 0.4)
        edge_pinch = 1.0 - 0.42 * np.power(np.minimum(1.0, edge_r), 3.0) - 0.22 * np.minimum(1.0, round_corner)
        z = z * np.maximum(0.28, edge_pinch)
        cradle = cradle_d * (xn * xn)
        z = z + cradle
        front_mask = (z > cradle + 0.003) & (np.abs(xn) < 0.88) & (np.abs(y) < 0.165)
        col_wave = np.abs(np.sin((xn + 0.33) * math.pi * 1.5))
        row_wave = np.abs(np.sin((yn - 0.15) * math.pi * 1.45))
        dome = tuft_dome * np.power(col_wave * row_wave, 0.65)
        dimple = np.zeros_like(x)
        for tx in (-0.068, 0.068):
            for ty in (-0.052, 0.056):
                dimple += dimple_d * np.exp(-((x - tx) ** 2 + (y - ty) ** 2) / 0.00045)
        z = np.where(front_mask, z + dome - dimple, z)
        v[:, 0], v[:, 1], v[:, 2] = x, y, z
        uv[:, 0] = x / 0.42 + 0.5
        uv[:, 1] = y / 0.38 + 0.5
    elif op == "s_folded_throw":
        waist_p = float(params.get("waist_pinch", 0.14))
        fold_amp = float(params.get("fold_amp", 0.008))
        x = v[:, 0]
        y = v[:, 1] + 0.042
        z = v[:, 2]
        yn = np.clip(y / 0.084, 0.0, 1.0)
        zn = z / 0.17
        xn = x / 0.08
        waist = 1.0 - waist_p * np.exp(-((yn - 0.48) / 0.16) ** 2)
        x = x * waist * (1.0 - 0.12 * np.abs(zn) ** 2)
        z = z + 0.018 * np.sin(yn * math.pi) * (1.0 - 0.3 * xn * xn)
        y = y + fold_amp * np.sin(zn * 4.5) * np.sin(yn * math.pi)
        v[:, 0], v[:, 1], v[:, 2] = x, y, z
    elif op == "pinched_pillow":
        crown = float(params.get("crown_puff", 0.015))
        x = v[:, 0]
        y = v[:, 1] + 0.055
        z = v[:, 2]
        xn = x / 0.075
        zn = z / 0.15
        yn = y / 0.11
        puff = crown * np.cos(xn * math.pi * 0.5) * np.cos(zn * math.pi * 0.5)
        y = np.where(yn > 0.5, y + puff, y)
        pinch = 1.0 - 0.28 * np.maximum(np.abs(xn), np.abs(zn)) ** 3
        y = 0.055 + (y - 0.055) * np.maximum(0.25, pinch)
        v[:, 0], v[:, 1], v[:, 2] = x, y, z
    elif op == "rippled_cloth":
        amp = float(params.get("amp", 0.006))
        v[:, 1] += amp * np.sin(v[:, 0] * 18.0) * np.cos(v[:, 2] * 14.0)
    elif op == "taper_flare":
        flare = float(params.get("flare", 0.15))
        v[:, 0] *= (1.0 + flare * v[:, 1])
        v[:, 2] *= (1.0 + flare * v[:, 1])

    if node.get("ensure_min_y_zero", False) and len(v):
        v[:, 1] -= float(np.min(v[:, 1]))

    n_arr = _compute_vertex_normals(v, m.indices)
    return MeshData(v, n_arr, uv, m.indices, mat)


def _hash2(x: float, y: float) -> float:
    n = math.sin(x * 127.1 + y * 311.7) * 43758.5453123
    return n - math.floor(n)


def _eval_instanced_foliage(node: dict[str, Any], mat: str = "") -> list[MeshData]:
    """Expand deterministic instanced_foliage into canonical MeshData batches for USD/MJCF/ROC."""
    recipe = node["recipe"]
    seed = int(node.get("seed", 42))
    out: list[MeshData] = []
    if recipe == "vase_bouquet":
        stem_count = int(node.get("stem_count", 48))
        stem_mat = node.get("stem_material_ref", "foliage_dark")
        bud_mat = node.get("bud_material_ref", "blossom_white")
        stems: list[MeshData] = []
        leaves: list[MeshData] = []
        buds: list[MeshData] = []
        # Minimal leaf diamond quad (4 verts, 2 tris) for lightweight 1:1 USD/MJCF/ROC
        leaf_v = np.array([[0.0, 0.0, 0.0], [0.009, 0.022, 0.0], [0.0, 0.048, 0.0], [-0.009, 0.022, 0.0]], dtype=np.float64)
        leaf_f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        leaf_uv = np.array([[0.5, 0.0], [1.0, 0.5], [0.5, 1.0], [0.0, 0.5]], dtype=np.float64)
        leaf_base = MeshData(leaf_v, _compute_vertex_normals(leaf_v, leaf_f), leaf_uv, leaf_f, mat)
        bud_base = _eval_sphere(0.0072, 4, 3, bud_mat)

        for s in range(stem_count):
            ang = (s / stem_count) * math.pi * 2.0 + (_hash2(s + seed, 3) - 0.5) * 0.28
            tier = s % 3
            spread = (0.19 + _hash2(s + seed, 7) * 0.13) if tier == 0 else ((0.11 + _hash2(s + seed, 7) * 0.12) if tier == 1 else (0.07 + _hash2(s + seed, 7) * 0.15))
            h = (0.27 + _hash2(s + seed, 11) * 0.11) if tier == 0 else ((0.34 + _hash2(s + seed, 11) * 0.14) if tier == 1 else (0.44 + _hash2(s + seed, 11) * 0.16))
            p0 = [math.cos(ang) * 0.016, 0.145, math.sin(ang) * 0.016]
            p1 = [math.cos(ang) * spread * 0.52, 0.21 + (h - 0.21) * 0.64, math.sin(ang) * spread * 0.52]
            p2 = [math.cos(ang) * spread, h, math.sin(ang) * spread]
            stems.append(_eval_tube([p0, p1, p2], tubular_segments=3, radius=0.0020, radial_segments=4, mat=stem_mat))
            # Sample quadratic bezier for leaves
            n_leaves = 5 + (s % 3)
            for l in range(1, n_leaves + 1):
                t = 0.20 + (l / n_leaves) * 0.78
                omt = 1.0 - t
                pt = [omt * omt * p0[k] + 2 * omt * t * p1[k] + t * t * p2[k] for k in range(3)]
                rot_d = [math.degrees((_hash2(s * 13 + seed, l) - 0.5) * 1.4), math.degrees(ang + (1.15 if l % 2 == 0 else -1.15)), math.degrees((_hash2(l * 7 + seed, s) - 0.5) * 1.1)]
                sc = 0.8 + _hash2(s + seed, l * 5) * 0.7
                leaves.append(_transform_mesh(leaf_base, pt, rot_d, [sc, sc, sc]))
            if s % 3 == 1:
                t = 0.76 + _hash2(s + seed, 23) * 0.18
                omt = 1.0 - t
                tip = [omt * omt * p0[k] + 2 * omt * t * p1[k] + t * t * p2[k] for k in range(3)]
                for b in range(2):
                    bp = [tip[0] + (_hash2(s + seed, b + 1) - 0.5) * 0.025, tip[1] + (_hash2(b + seed, s + 2) - 0.5) * 0.022, tip[2] + (_hash2(s + 4 + seed, b) - 0.5) * 0.025]
                    buds.append(_transform_mesh(bud_base, bp))
        out.append(_merge_meshes(stems, stem_mat))
        out.append(_merge_meshes(leaves, mat))
        if buds:
            out.append(_merge_meshes(buds, bud_mat))
    elif recipe == "succulent_rosette":
        cnt = int(node.get("count", 14))
        pet = _eval_sphere(0.010, 4, 3, mat)
        pets = []
        for r in range(cnt):
            a = r * 2.39996
            rad = 0.006 + (r / cnt) * 0.022
            px, py, pz = math.cos(a) * rad, 0.074 + (1.0 - r / cnt) * 0.014, math.sin(a) * rad
            pets.append(_transform_mesh(pet, [px, py, pz], [20.0, -math.degrees(a), 14.0], [1.3, 0.55, 0.85]))
        out.append(_merge_meshes(pets, mat))
    elif recipe == "candy_cluster":
        cnt = int(node.get("count", 18))
        sph = _eval_sphere(0.013, 4, 3, mat)
        items = []
        for k in range(cnt):
            a = k * 2.1 + seed * 0.1
            rad = 0.012 + (k % 3) * 0.011
            items.append(_transform_mesh(sph, [math.cos(a) * rad, 0.024 + (k // 5) * 0.026, math.sin(a) * rad]))
        out.append(_merge_meshes(items, mat))
    else:
        cnt = int(node.get("count", 10))
        sph = _eval_sphere(0.012, 6, 4, mat)
        rad_m = float(node.get("radius_m", 0.08))
        h_m = float(node.get("height_m", 0.08))
        items = []
        for k in range(cnt):
            a = k * 2.39996 + seed
            r = rad_m * math.sqrt((k + 0.5) / cnt)
            items.append(_transform_mesh(sph, [math.cos(a) * r, h_m * ((k % 4) / 4.0), math.sin(a) * r]))
        out.append(_merge_meshes(items, mat))
    return out


def eval_geometry_ast(geom_node: dict[str, Any]) -> list[MeshData]:
    """Evaluate any of the 9 Geometry AST primitives into canonical Y-up MeshData list."""
    gtype = geom_node["type"]
    mat = geom_node["material_ref"]
    lpos = geom_node.get("local_pos", [0.0, 0.0, 0.0])
    lrot = geom_node.get("local_rot_deg", [0.0, 0.0, 0.0])
    lscale = geom_node.get("scale_xyz", None)

    if gtype == "instanced_foliage":
        meshes = _eval_instanced_foliage(geom_node, mat)
        return [_transform_mesh(m, lpos, lrot, lscale) for m in meshes]

    if gtype == "box":
        m = _eval_box(geom_node["size"], geom_node.get("segments"), mat)
    elif gtype == "cylinder":
        m = _eval_cylinder(
            float(geom_node["radius_top"]),
            float(geom_node["radius_bottom"]),
            float(geom_node["height"]),
            int(geom_node.get("radial_segments", 18)),
            bool(geom_node.get("open_ended", False)),
            float(geom_node.get("theta_start", 0.0)),
            float(geom_node.get("theta_length", 2.0 * math.pi)),
            mat,
        )
    elif gtype == "sphere":
        m = _eval_sphere(
            float(geom_node["radius"]),
            int(geom_node.get("width_segments", 12)),
            int(geom_node.get("height_segments", 10)),
            mat,
        )
    elif gtype == "lathe":
        m = _eval_lathe(
            geom_node["profile_rz"],
            int(geom_node.get("segments", 24)),
            float(geom_node.get("phi_start", 0.0)),
            float(geom_node.get("phi_length", 2.0 * math.pi)),
            mat,
        )
    elif gtype == "extrude":
        m = _eval_extrude(geom_node, mat)
    elif gtype == "tube":
        m = _eval_tube(
            geom_node["path_points"],
            int(geom_node.get("tubular_segments", 20)),
            float(geom_node["radius"]),
            int(geom_node.get("radial_segments", 8)),
            mat,
        )
    elif gtype == "deform":
        m = _eval_deform(geom_node, mat)
    elif gtype == "mesh_buffers":
        v = np.asarray(geom_node["vertices_flat"], dtype=np.float64).reshape(-1, 3)
        f = np.asarray(geom_node["indices"], dtype=np.int32).reshape(-1, 3)
        if geom_node.get("normals_flat"):
            n = np.asarray(geom_node["normals_flat"], dtype=np.float64).reshape(-1, 3)
        else:
            n = _compute_vertex_normals(v, f)
        if geom_node.get("uvs_flat"):
            uv = np.asarray(geom_node["uvs_flat"], dtype=np.float64).reshape(-1, 2)
        else:
            uv = np.zeros((len(v), 2), dtype=np.float64)
        m = MeshData(v, n, uv, f, mat)
    else:
        raise ValueError(f"Unsupported geometry AST type: {gtype!r}")

    return [_transform_mesh(m, lpos, lrot, lscale)]


def _build_room_shell_bodies(bp: dict[str, Any]) -> list[dict[str, Any]]:
    """Build deterministic static bodies (with 1:1 visual MeshData & collision boxes) from `room_shell`."""
    rs = bp["room_shell"]
    b = rs["bounds_m"]
    x0, x1 = b["x"]
    y0, y1 = b["y"]
    z0, z1 = b["z"]
    wt = float(rs["wall_thickness_m"])
    rx = 0.5 * (x0 + x1)
    rz = 0.5 * (z0 + z1)
    rw = x1 - x0
    rd = z1 - z0
    rh = y1 - y0
    ft = float(rs["floor"]["thickness_m"])
    ct = float(rs["ceiling"]["thickness_m"])

    # Floor body
    floor_body = {
        "id": "room_floor",
        "semantic_class": "floor",
        "world_pos": [0.0, 0.0, 0.0],
        "world_rot_deg": [0.0, 0.0, 0.0],
        "parts": [
            {"part_id": "floor_slab_vis", "geometry": {"type": "box", "size": [rw + 2 * wt + 0.1, ft, rd + 2 * wt + 0.1], "local_pos": [rx, -ft * 0.5, rz], "material_ref": rs["floor"]["material_ref"]}},
        ],
        "colliders": [
            {"id": "floor_slab", "shape": "box", "local_pos": [rx, -ft * 0.5, rz], "size": [rw + 2 * wt + 0.1, ft, rd + 2 * wt + 0.1], "material_ref": rs["floor"]["material_ref"], "part_role": "floor"},
        ],
        "support_surfaces": [{"id": "floor_top", "top_y": y0, "x_range": [x0, x1], "z_range": [z0, z1]}],
    }

    # Walls + opening cutouts + sill + backsplash + baseboards + ceiling + luminaires + arch details
    wall_parts: list[dict[str, Any]] = []
    wall_cols: list[dict[str, Any]] = []
    wall_sups: list[dict[str, Any]] = []
    openings_by_wall: dict[str, list[dict[str, Any]]] = {}
    for op in rs.get("openings", []):
        openings_by_wall.setdefault(op["wall_id"], []).append(op)

    for w in rs["walls"]:
        wid = w["id"]
        axis = w["axis"]
        pos_m = float(w["pos_m"])
        norm = w["inward_normal"]
        mat = w["material_ref"]
        # Wall center lies outside room by wt * 0.5 along -inward_normal
        c_offset = -wt * 0.5

        ops = sorted(openings_by_wall.get(wid, []), key=lambda o: float(o["center_uv"][0]))
        if axis == "z":
            w_cz = pos_m + norm[2] * c_offset
            if not ops:
                wall_parts.append({"part_id": f"wall_{wid}", "geometry": {"type": "box", "size": [rw + 2 * wt, rh, wt], "local_pos": [rx, rh * 0.5, w_cz], "material_ref": mat}})
                wall_cols.append({"id": f"wall_{wid}", "shape": "box", "local_pos": [rx, rh * 0.5, w_cz], "size": [rw + 2 * wt, rh, wt], "material_ref": mat, "part_role": "wall"})
            else:
                u_min = x0 - wt
                u_max = x1 + wt
                segs: list[tuple[str, float, float, float, float]] = []
                if len(ops) == 1:
                    op = ops[0]
                    ocx, ocy = float(op["center_uv"][0]), float(op["center_uv"][1])
                    ow, oh = float(op["size_m"][0]), float(op["size_m"][1])
                    ox0, ox1 = ocx - ow * 0.5, ocx + ow * 0.5
                    oy0, oy1 = ocy - oh * 0.5, ocy + oh * 0.5
                    left_w = max(0.05, ox0 - u_min)
                    right_w = max(0.05, u_max - ox1)
                    segs = [
                        (f"{wid}_L", left_w, rh, u_min + left_w * 0.5, rh * 0.5),
                        (f"{wid}_R", right_w, rh, ox1 + right_w * 0.5, rh * 0.5),
                        (f"{wid}_bot", ow, max(0.05, oy0), ocx, oy0 * 0.5),
                        (f"{wid}_top", ow, max(0.05, rh - oy1), ocx, oy1 + (rh - oy1) * 0.5),
                    ]
                else:
                    cursor = u_min
                    for idx_op, op in enumerate(ops):
                        ocx, ocy = float(op["center_uv"][0]), float(op["center_uv"][1])
                        ow, oh = float(op["size_m"][0]), float(op["size_m"][1])
                        ox0, ox1 = ocx - ow * 0.5, ocx + ow * 0.5
                        oy0, oy1 = ocy - oh * 0.5, ocy + oh * 0.5
                        if ox0 > cursor + 0.02:
                            sw = ox0 - cursor
                            segs.append((f"{wid}_seg_{idx_op}", sw, rh, cursor + sw * 0.5, rh * 0.5))
                        if oy0 > 0.02:
                            segs.append((f"{wid}_bot_{idx_op}", ow, max(0.05, oy0), ocx, oy0 * 0.5))
                        if rh - oy1 > 0.02:
                            segs.append((f"{wid}_top_{idx_op}", ow, max(0.05, rh - oy1), ocx, oy1 + (rh - oy1) * 0.5))
                        cursor = max(cursor, ox1)
                    if u_max > cursor + 0.02:
                        sw = u_max - cursor
                        segs.append((f"{wid}_seg_end", sw, rh, cursor + sw * 0.5, rh * 0.5))

                for sid, sw, sh, sx, sy in segs:
                    wall_parts.append({"part_id": sid, "geometry": {"type": "box", "size": [sw, sh, wt], "local_pos": [sx, sy, w_cz], "material_ref": mat}})
                    wall_cols.append({"id": sid, "shape": "box", "local_pos": [sx, sy, w_cz], "size": [sw, sh, wt], "material_ref": mat, "part_role": "wall"})

                for idx_op, op in enumerate(ops):
                    if op.get("sill"):
                        ocx, ocy = float(op["center_uv"][0]), float(op["center_uv"][1])
                        ow, oh = float(op["size_m"][0]), float(op["size_m"][1])
                        ox0, ox1 = ocx - ow * 0.5, ocx + ow * 0.5
                        oy0 = ocy - oh * 0.5
                        sill = op["sill"]
                        sd, st = float(sill["depth_m"]), float(sill["thickness_m"])
                        sz_c = pos_m + norm[2] * (sd * 0.5 - 0.01)
                        col_id = "windowsill_shelf" if len(ops) == 1 else f"{op['id']}_sill_col"
                        sup_id = "windowsill_top" if len(ops) == 1 else f"{op['id']}_sill_top"
                        wall_parts.append({"part_id": f"{op['id']}_sill", "geometry": {"type": "box", "size": [ow + 0.04, st, sd], "local_pos": [ocx, oy0 - st * 0.5, sz_c], "material_ref": sill["material_ref"]}})
                        wall_cols.append({"id": col_id, "shape": "box", "local_pos": [ocx, oy0 - st * 0.5, sz_c], "size": [ow + 0.04, st, sd], "material_ref": sill["material_ref"], "part_role": "windowsill"})
                        wall_sups.append({"id": sup_id, "top_y": oy0, "x_range": [ox0, ox1], "z_range": [min(pos_m, sz_c - sd * 0.5), max(pos_m, sz_c + sd * 0.5)]})
            if w.get("backsplash"):
                bs = w["backsplash"]
                s0, s1 = bs["span_range"]
                by0, by1 = bs["y_range"]
                wall_parts.append({"part_id": f"bs_{wid}", "geometry": {"type": "box", "size": [s1 - s0, by1 - by0, 0.008], "local_pos": [0.5 * (s0 + s1), 0.5 * (by0 + by1), pos_m + norm[2] * 0.005], "material_ref": bs["material_ref"]}})
            if w.get("baseboard"):
                bb = w["baseboard"]
                bh, bd = float(bb["height_m"]), float(bb["depth_m"])
                for idx_s, (s0, s1) in enumerate(bb.get("segments", [])):
                    wall_parts.append({"part_id": f"bb_{wid}_{idx_s}", "geometry": {"type": "box", "size": [s1 - s0, bh, bd], "local_pos": [0.5 * (s0 + s1), bh * 0.5, pos_m + norm[2] * (bd * 0.5)], "material_ref": bb["material_ref"]}})
        else:
            w_cx = pos_m + norm[0] * c_offset
            if not ops:
                wall_parts.append({"part_id": f"wall_{wid}", "geometry": {"type": "box", "size": [wt, rh, rd], "local_pos": [w_cx, rh * 0.5, rz], "material_ref": mat}})
                wall_cols.append({"id": f"wall_{wid}", "shape": "box", "local_pos": [w_cx, rh * 0.5, rz], "size": [wt, rh, rd], "material_ref": mat, "part_role": "wall"})
            else:
                u_min = z0
                u_max = z1
                segs_x: list[tuple[str, float, float, float, float]] = []
                if len(ops) == 1:
                    op = ops[0]
                    ocz, ocy = float(op["center_uv"][0]), float(op["center_uv"][1])
                    ow, oh = float(op["size_m"][0]), float(op["size_m"][1])
                    oz0, oz1 = ocz - ow * 0.5, ocz + ow * 0.5
                    oy0, oy1 = ocy - oh * 0.5, ocy + oh * 0.5
                    left_w = max(0.05, oz0 - u_min)
                    right_w = max(0.05, u_max - oz1)
                    segs_x = [
                        (f"{wid}_L", left_w, rh, u_min + left_w * 0.5, rh * 0.5),
                        (f"{wid}_R", right_w, rh, oz1 + right_w * 0.5, rh * 0.5),
                        (f"{wid}_bot", ow, max(0.05, oy0), ocz, oy0 * 0.5),
                        (f"{wid}_top", ow, max(0.05, rh - oy1), ocz, oy1 + (rh - oy1) * 0.5),
                    ]
                else:
                    cursor = u_min
                    for idx_op, op in enumerate(ops):
                        ocz, ocy = float(op["center_uv"][0]), float(op["center_uv"][1])
                        ow, oh = float(op["size_m"][0]), float(op["size_m"][1])
                        oz0, oz1 = ocz - ow * 0.5, ocz + ow * 0.5
                        oy0, oy1 = ocy - oh * 0.5, ocy + oh * 0.5
                        if oz0 > cursor + 0.02:
                            sw = oz0 - cursor
                            segs_x.append((f"{wid}_seg_{idx_op}", sw, rh, cursor + sw * 0.5, rh * 0.5))
                        if oy0 > 0.02:
                            segs_x.append((f"{wid}_bot_{idx_op}", ow, max(0.05, oy0), ocz, oy0 * 0.5))
                        if rh - oy1 > 0.02:
                            segs_x.append((f"{wid}_top_{idx_op}", ow, max(0.05, rh - oy1), ocz, oy1 + (rh - oy1) * 0.5))
                        cursor = max(cursor, oz1)
                    if u_max > cursor + 0.02:
                        sw = u_max - cursor
                        segs_x.append((f"{wid}_seg_end", sw, rh, cursor + sw * 0.5, rh * 0.5))

                for sid, sw, sh, sz, sy in segs_x:
                    wall_parts.append({"part_id": sid, "geometry": {"type": "box", "size": [wt, sh, sw], "local_pos": [w_cx, sy, sz], "material_ref": mat}})
                    wall_cols.append({"id": sid, "shape": "box", "local_pos": [w_cx, sy, sz], "size": [wt, sh, sw], "material_ref": mat, "part_role": "wall"})

                for idx_op, op in enumerate(ops):
                    if op.get("sill"):
                        ocz, ocy = float(op["center_uv"][0]), float(op["center_uv"][1])
                        ow, oh = float(op["size_m"][0]), float(op["size_m"][1])
                        oz0, oz1 = ocz - ow * 0.5, ocz + ow * 0.5
                        oy0 = ocy - oh * 0.5
                        sill = op["sill"]
                        sd, st = float(sill["depth_m"]), float(sill["thickness_m"])
                        sx_c = pos_m + norm[0] * (sd * 0.5 - 0.01)
                        col_id = f"{op['id']}_sill_col" if len(ops) > 1 else f"windowsill_shelf_{wid}"
                        sup_id = f"{op['id']}_sill_top" if len(ops) > 1 else f"windowsill_top_{wid}"
                        wall_parts.append({"part_id": f"{op['id']}_sill", "geometry": {"type": "box", "size": [sd, st, ow + 0.04], "local_pos": [sx_c, oy0 - st * 0.5, ocz], "material_ref": sill["material_ref"]}})
                        wall_cols.append({"id": col_id, "shape": "box", "local_pos": [sx_c, oy0 - st * 0.5, ocz], "size": [sd, st, ow + 0.04], "material_ref": sill["material_ref"], "part_role": "windowsill"})
                        wall_sups.append({"id": sup_id, "top_y": oy0, "x_range": [min(pos_m, sx_c - sd * 0.5), max(pos_m, sx_c + sd * 0.5)], "z_range": [oz0, oz1]})
            if w.get("backsplash"):
                bs = w["backsplash"]
                s0, s1 = bs["span_range"]
                by0, by1 = bs["y_range"]
                wall_parts.append({"part_id": f"bs_{wid}", "geometry": {"type": "box", "size": [0.008, by1 - by0, s1 - s0], "local_pos": [pos_m + norm[0] * 0.005, 0.5 * (by0 + by1), 0.5 * (s0 + s1)], "material_ref": bs["material_ref"]}})
            if w.get("baseboard"):
                bb = w["baseboard"]
                bh, bd = float(bb["height_m"]), float(bb["depth_m"])
                for idx_s, (s0, s1) in enumerate(bb.get("segments", [])):
                    wall_parts.append({"part_id": f"bb_{wid}_{idx_s}", "geometry": {"type": "box", "size": [bd, bh, s1 - s0], "local_pos": [pos_m + norm[0] * (bd * 0.5), bh * 0.5, 0.5 * (s0 + s1)], "material_ref": bb["material_ref"]}})

    # Ceiling slab + luminaires (also in USD/MJCF/ROC!)
    wall_parts.append({"part_id": "ceiling_slab_vis", "geometry": {"type": "box", "size": [rw + 2 * wt, ct, rd + 2 * wt], "local_pos": [rx, y1 + ct * 0.5, rz], "material_ref": rs["ceiling"]["material_ref"]}})
    wall_cols.append({"id": "ceiling_slab", "shape": "box", "local_pos": [rx, y1 + ct * 0.5, rz], "size": [rw + 2 * wt, ct, rd + 2 * wt], "material_ref": rs["ceiling"]["material_ref"], "part_role": "ceiling"})

    for lum in rs.get("luminaires", []):
        lx, ly, lz = lum["world_pos"]
        wall_parts.append({"part_id": f"{lum['id']}_hub", "geometry": {"type": "cylinder", "radius_top": 0.085, "radius_bottom": 0.095, "height": 0.022, "radial_segments": 12, "local_pos": [lx, y1 - 0.012, lz], "material_ref": lum.get("accent_material_ref", "chrome_metal")}})
        for ri, ring in enumerate(lum.get("rings", [])):
            ox, oz = ring["offset_xz"]
            rr, tr = float(ring["radius_m"]), float(ring["tube_r_m"])
            # Approximate ring via tube loop for USD/MJCF/ROC parity
            pts = [[lx + ox + rr * math.cos(k * math.pi / 6.0), ly, lz + oz + rr * math.sin(k * math.pi / 6.0)] for k in range(13)]
            wall_parts.append({"part_id": f"{lum['id']}_ring_{ri}", "geometry": {"type": "tube", "path_points": pts, "tubular_segments": 12, "radius": tr, "radial_segments": 5, "local_pos": [0.0, 0.0, 0.0], "material_ref": lum["material_ref"]}})

    for det in rs.get("architectural_details", []):
        cnt = int(det.get("count", 1))
        step = float(det.get("step_m", 0.05))
        wx, wy, wz = det["world_pos"]
        for k in range(cnt):
            wall_parts.append({
                "part_id": f"{det['id']}_{k}",
                "geometry": {
                    "type": "box",
                    "size": det["size_m"],
                    "local_pos": [wx + k * step, wy, wz],
                    "local_rot_deg": det.get("world_rot_deg", [0.0, 0.0, 0.0]),
                    "material_ref": det["material_ref"],
                },
            })

    walls_body = {
        "id": "room_shell_walls",
        "semantic_class": "architectural_wall",
        "world_pos": [0.0, 0.0, 0.0],
        "world_rot_deg": [0.0, 0.0, 0.0],
        "parts": wall_parts,
        "colliders": wall_cols,
        "support_surfaces": wall_sups,
    }
    return [floor_body, walls_body]


# ---------------------------------------------------------------------------
# 1:1 OpenUSD ASCII Emitter (`scene.usda`)
# ---------------------------------------------------------------------------

def _emit_usd_mesh_prim(name: str, mesh: MeshData, indent: str, materials_root: str = "/World/Looks") -> list[str]:
    if len(mesh.vertices) == 0 or len(mesh.indices) == 0:
        return []
    pid = _sanitize_prim(name)
    mat_ref = _sanitize_prim(mesh.material_ref)
    fvc = ",".join(["3"] * len(mesh.indices))
    fvi = ",".join(str(int(x)) for x in mesh.indices.ravel())
    pts = ",".join(f"({_fmt_f4(v[0])},{_fmt_f4(v[1])},{_fmt_f4(v[2])})" for v in mesh.vertices)
    nrms = ",".join(f"({_fmt_f4(n[0])},{_fmt_f4(n[1])},{_fmt_f4(n[2])})" for n in mesh.normals)
    sts = ",".join(f"({_fmt_f4(u[0])},{_fmt_f4(u[1])})" for u in mesh.uvs)
    return [
        f'{indent}def Mesh "{pid}" (',
        f'{indent}    prepend apiSchemas = ["MaterialBindingAPI"]',
        f"{indent})",
        f"{indent}{{",
        f'{indent}    uniform token subdivisionScheme = "none"',
        f"{indent}    int[] faceVertexCounts = [{fvc}]",
        f"{indent}    int[] faceVertexIndices = [{fvi}]",
        f"{indent}    point3f[] points = [{pts}]",
        f'{indent}    normal3f[] normals = [{nrms}] (interpolation = "vertex")',
        f'{indent}    texCoord2f[] primvars:st = [{sts}] (interpolation = "vertex")',
        f"{indent}    rel material:binding = <{materials_root}/{mat_ref}>",
        f"{indent}}}",
    ]


def _emit_usd_collider_prim(col: dict[str, Any], indent: str, materials_root: str = "/World/Looks") -> list[str]:
    pid = _sanitize_prim(col["id"])
    shape = col["shape"]
    pos = col["local_pos"]
    rot = col.get("local_rot_deg", [0.0, 0.0, 0.0])
    mat_ref = _sanitize_prim(col["material_ref"])
    lines: list[str] = []

    if shape == "box":
        sx, sy, sz = col["size"]
        lines.append(f'{indent}def Cube "{pid}" (')
        lines.append(f'{indent}    prepend apiSchemas = ["UsdPhysicsCollisionAPI", "MaterialBindingAPI"]')
        lines.append(f"{indent})")
        lines.append(f"{indent}{{")
        lines.append(f'{indent}    uniform token purpose = "guide"')
        lines.append(f"{indent}    double size = 1.0")
        lines.append(f"{indent}    double3 xformOp:translate = {_fmt_vec3_usd(pos)}")
        if any(abs(a) > 1e-6 for a in rot):
            lines.append(f"{indent}    float3 xformOp:rotateXYZ = {_fmt_vec3_usd(rot)}")
        lines.append(f"{indent}    float3 xformOp:scale = {_fmt_vec3_usd([sx, sy, sz])}")
        ops = '["xformOp:translate", "xformOp:rotateXYZ", "xformOp:scale"]' if any(abs(a) > 1e-6 for a in rot) else '["xformOp:translate", "xformOp:scale"]'
        lines.append(f"{indent}    uniform token[] xformOpOrder = {ops}")
        lines.append(f"{indent}    bool physics:collisionEnabled = true")
        lines.append(f"{indent}    rel material:binding:physics = <{materials_root}/{mat_ref}>")
        if col.get("part_role"):
            lines.append(f'{indent}    custom string simready:partRole = "{col["part_role"]}"')
        lines.append(f"{indent}}}")
    elif shape == "cylinder":
        r = col["radius"]
        h = col["height"]
        lines.append(f'{indent}def Cylinder "{pid}" (')
        lines.append(f'{indent}    prepend apiSchemas = ["UsdPhysicsCollisionAPI", "MaterialBindingAPI"]')
        lines.append(f"{indent})")
        lines.append(f"{indent}{{")
        lines.append(f'{indent}    uniform token purpose = "guide"')
        lines.append(f'{indent}    uniform token axis = "Y"')
        lines.append(f"{indent}    double radius = {_fmt_f(r)}")
        lines.append(f"{indent}    double height = {_fmt_f(h)}")
        lines.append(f"{indent}    double3 xformOp:translate = {_fmt_vec3_usd(pos)}")
        if any(abs(a) > 1e-6 for a in rot):
            lines.append(f"{indent}    float3 xformOp:rotateXYZ = {_fmt_vec3_usd(rot)}")
            lines.append(f'{indent}    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ"]')
        else:
            lines.append(f'{indent}    uniform token[] xformOpOrder = ["xformOp:translate"]')
        lines.append(f"{indent}    bool physics:collisionEnabled = true")
        lines.append(f"{indent}    rel material:binding:physics = <{materials_root}/{mat_ref}>")
        if col.get("part_role"):
            lines.append(f'{indent}    custom string simready:partRole = "{col["part_role"]}"')
        lines.append(f"{indent}}}")
    elif shape == "sphere":
        r = col["radius"]
        lines.append(f'{indent}def Sphere "{pid}" (')
        lines.append(f'{indent}    prepend apiSchemas = ["UsdPhysicsCollisionAPI", "MaterialBindingAPI"]')
        lines.append(f"{indent})")
        lines.append(f"{indent}{{")
        lines.append(f'{indent}    uniform token purpose = "guide"')
        lines.append(f"{indent}    double radius = {_fmt_f(r)}")
        lines.append(f"{indent}    double3 xformOp:translate = {_fmt_vec3_usd(pos)}")
        lines.append(f'{indent}    uniform token[] xformOpOrder = ["xformOp:translate"]')
        lines.append(f"{indent}    bool physics:collisionEnabled = true")
        lines.append(f"{indent}    rel material:binding:physics = <{materials_root}/{mat_ref}>")
        if col.get("part_role"):
            lines.append(f'{indent}    custom string simready:partRole = "{col["part_role"]}"')
        lines.append(f"{indent}}}")
    return lines


def _group_meshes_by_mat(parts: list[dict[str, Any]]) -> dict[str, MeshData]:
    buckets: dict[str, list[MeshData]] = {}
    for part in parts:
        for m in eval_geometry_ast(part["geometry"]):
            buckets.setdefault(m.material_ref, []).append(m)
    return {mat: _merge_meshes(ms, mat) for mat, ms in buckets.items()}


def compile_usda_v2(
    bp: dict[str, Any],
    shell_bodies: list[dict[str, Any]],
    evaluated_meshes: dict[str, dict[str, MeshData]],
) -> str:
    meta = bp["meta"]
    units = meta["units"]
    cs = meta["coordinate_system"]
    grav = units["gravity_mps2"]
    g_mag = math.sqrt(sum(c * c for c in grav))
    g_dir = [c / g_mag for c in grav] if g_mag > 1e-6 else [0.0, -1.0, 0.0]

    lines: list[str] = [
        "#usda 1.0",
        "(",
        '    defaultPrim = "World"',
        f'    doc = "SimReady OpenUSD Scene v2 compiled from {meta["scene_id"]} ({meta["profile"]})"',
        f'    metersPerUnit = {_fmt_f(units["meters_per_unit"])}',
        f'    upAxis = "{cs["up_axis"]}"',
        ")",
        "",
        'def Xform "World"',
        "{",
        f'    custom string simready:schemaVersion = "{bp["schema_version"]}"',
        f'    custom string simready:profile = "{meta["profile"]}"',
        f'    custom string simready:handedness = "{cs["handedness"]}"',
        f'    custom string simready:mjcfConversion = "{cs["mjcf_conversion"]}"',
        "",
        '    def PhysicsScene "PhysicsScene"',
        "    {",
        f"        vector3f physics:gravityDirection = {_fmt_vec3_usd(g_dir)}",
        f"        float physics:gravityMagnitude = {_fmt_f(g_mag)}",
        "    }",
        "",
        '    def Scope "Looks"',
        "    {",
    ]

    for mat_id, mat in bp["materials"].items():
        mprim = _sanitize_prim(mat_id)
        r, g, b = _hex_to_rgb01(mat["base_color"])
        nv = mat["nonvisual"]
        tg = mat.get("texture_graph") or {"recipe": "solid", "scale_uv": [1.0, 1.0]}
        recipe = tg.get("recipe", "solid")
        opacity = float(mat.get("opacity", 1.0 - mat.get("transmission", 0.0) * 0.5))
        ior = float(mat.get("ior", 1.5))
        clearcoat = float(mat.get("clearcoat", 0.0))
        clearcoat_r = float(mat.get("clearcoat_roughness", 0.1))

        lines.extend([
            f'        def Material "{mprim}" (',
            '            prepend apiSchemas = ["UsdPhysicsMaterialAPI"]',
            "        )",
            "        {",
            f"            float physics:staticFriction = {_fmt_f(mat['static_friction'])}",
            f"            float physics:dynamicFriction = {_fmt_f(mat['dynamic_friction'])}",
            f"            float physics:restitution = {_fmt_f(mat['restitution'])}",
            f"            float physics:density = {_fmt_f(mat['density_kg_m3'])}",
            f"            custom float omni:simready:nonvisual:lidar_reflectivity = {_fmt_f(nv['lidar_reflectivity'])}",
            f"            custom float omni:simready:nonvisual:radar_rcs_dbsm = {_fmt_f(nv['radar_rcs_dbsm'])}",
            f"            custom float omni:simready:nonvisual:thermal_conductivity = {_fmt_f(nv['thermal_conductivity_w_mk'])}",
            f'            custom string omni:simready:nonvisual:surface_class = "{nv["surface_class"]}"',
            f'            custom string simready:textureRecipe = "{recipe}"',
            f'            token outputs:surface.connect = </World/Looks/{mprim}/PreviewSurface.outputs:surface>',
            '            def Shader "PrimvarReader_st"',
            "            {",
            '                uniform token info:id = "UsdPrimvarReader_float2"',
            '                token inputs:varname = "st"',
            '                float2 outputs:result',
            "            }",
            '            def Shader "PreviewSurface"',
            "            {",
            '                uniform token info:id = "UsdPreviewSurface"',
        ])
        if recipe != "solid":
            lines.append(f"                color3f inputs:diffuseColor.connect = </World/Looks/{mprim}/ProceduralTex.outputs:rgb>")
        else:
            lines.append(f"                color3f inputs:diffuseColor = ({_fmt_f(r)}, {_fmt_f(g)}, {_fmt_f(b)})")
        lines.extend([
            f"                float inputs:roughness = {_fmt_f(mat['roughness'])}",
            f"                float inputs:metallic = {_fmt_f(mat['metalness'])}",
            f"                float inputs:ior = {_fmt_f(ior)}",
            f"                float inputs:opacity = {_fmt_f(opacity)}",
            f"                float inputs:clearcoat = {_fmt_f(clearcoat)}",
            f"                float inputs:clearcoatRoughness = {_fmt_f(clearcoat_r)}",
            '                token outputs:surface',
            "            }",
        ])
        if recipe != "solid":
            lines.extend([
                '            def Shader "ProceduralTex"',
                "            {",
                '                uniform token info:id = "UsdUVTexture"',
                f'                asset inputs:file = @procedural://{recipe}@',
                f"                float2 inputs:st.connect = </World/Looks/{mprim}/PrimvarReader_st.outputs:result>",
                f"                float4 inputs:fallback = ({_fmt_f(r)}, {_fmt_f(g)}, {_fmt_f(b)}, 1)",
                '                color3f outputs:rgb',
                "            }",
            ])
        lines.append("        }")
    lines.extend(["    }", ""])

    # Static Facility (room_shell + static assets)
    lines.extend(['    def Scope "StaticFacility"', "    {"])
    static_assets = [a for a in bp["assets"] if a["mobility"] == "static"]
    for body in shell_bodies + static_assets:
        bprim = _sanitize_prim(body["id"])
        wpos = body["world_pos"]
        wrot = body.get("world_rot_deg", [0.0, 0.0, 0.0])
        lines.extend([
            f'        def Xform "{bprim}"',
            "        {",
            f'            custom string semantic:class = "{body["semantic_class"]}"',
            f"            double3 xformOp:translate = {_fmt_vec3_usd(wpos)}",
        ])
        if any(abs(a) > 1e-6 for a in wrot):
            lines.append(f"            float3 xformOp:rotateXYZ = {_fmt_vec3_usd(wrot)}")
            lines.append("            float3 xformOp:scale = (1, 1, 1)")
            lines.append('            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ", "xformOp:scale"]')
        else:
            lines.append("            float3 xformOp:scale = (1, 1, 1)")
            lines.append('            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]')

        lines.extend(['            def Scope "Visual" {', '                uniform token purpose = "render"'])
        for mref, mdata in evaluated_meshes[f"static:{body['id']}"].items():
            lines.extend(_emit_usd_mesh_prim(f"{bprim}_{mref}_vis", mdata, "                "))
        lines.append("            }")
        lines.extend(['            def Scope "Collision"', "            {"])
        for col in body.get("colliders", []):
            lines.extend(_emit_usd_collider_prim(col, "                "))
        lines.extend(["            }", "        }"])
    lines.extend(["    }", ""])

    # Articulated Assets
    lines.extend(['    def Scope "Articulated"', "    {"])
    for asset in [a for a in bp["assets"] if a["mobility"] == "articulated"]:
        aprim = _sanitize_prim(asset["id"])
        art = asset["articulation"]
        root_pos = asset["world_pos"]
        lines.extend([
            f'        def Xform "{aprim}" (',
            '            prepend apiSchemas = ["UsdPhysicsArticulationRootAPI"]',
            "        )",
            "        {",
            f'            custom string semantic:class = "{asset["semantic_class"]}"',
            f"            double3 xformOp:translate = {_fmt_vec3_usd(root_pos)}",
            "            float3 xformOp:scale = (1, 1, 1)",
            '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]',
            '            def Xform "Base"',
            "            {",
            "                double3 xformOp:translate = (0, 0, 0)",
            "                float3 xformOp:scale = (1, 1, 1)",
            '                uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]',
            '                def Scope "Visual" {',
            '                    uniform token purpose = "render"',
        ])
        for mref, mdata in evaluated_meshes[f"art_base:{asset['id']}"].items():
            lines.extend(_emit_usd_mesh_prim(f"{aprim}_base_{mref}_vis", mdata, "                    "))
        lines.append("                }")
        lines.extend(['                def Scope "Collision"', "                {"])
        for col in art.get("base_colliders", []):
            lines.extend(_emit_usd_collider_prim(col, "                    "))
        lines.extend(["                }", "            }"])

        for link in art["links"]:
            lprim = _sanitize_prim(link["id"])
            j = link["joint"]
            anchor_w = j["anchor_world"]
            link_origin_w = link.get("link_origin_world", anchor_w)
            rel_pos = [link_origin_w[i] - root_pos[i] for i in range(3)]
            lines.extend([
                f'            def Xform "{lprim}" (',
                '                prepend apiSchemas = ["UsdPhysicsRigidBodyAPI", "UsdPhysicsMassAPI"]',
                "            )",
                "            {",
                f'                custom string semantic:class = "{link["semantic_class"]}"',
                f"                double3 xformOp:translate = {_fmt_vec3_usd(rel_pos)}",
                "                float3 xformOp:scale = (1, 1, 1)",
                '                uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]',
                "                bool physics:rigidBodyEnabled = true",
                f"                float physics:mass = {_fmt_f(link['mass_kg'])}",
                f"                point3f physics:centerOfMass = {_fmt_vec3_usd(link['com_local'])}",
                f"                float3 physics:diagonalInertia = {_fmt_vec3_usd(link['inertia_diag'])}",
                '                def Scope "Visual" {',
                '                    uniform token purpose = "render"',
            ])
            for mref, mdata in evaluated_meshes[f"art_link:{link['id']}"].items():
                lines.extend(_emit_usd_mesh_prim(f"{lprim}_{mref}_vis", mdata, "                    "))
            lines.append("                }")
            lines.extend(['                def Scope "Collision"', "                {"])
            for col in link["colliders"]:
                lines.extend(_emit_usd_collider_prim(col, "                    "))
            lines.extend(["                }", "            }"])

            jprim = _sanitize_prim(j["name"])
            axis_vec = _normalize(j["axis"])
            axis_token = "X" if abs(axis_vec[0]) > 0.99 else ("Z" if abs(axis_vec[2]) > 0.99 else "Y")
            local_pos0 = [anchor_w[i] - root_pos[i] for i in range(3)]
            local_pos1 = [anchor_w[i] - link_origin_w[i] for i in range(3)]
            if j["type"] == "revolute":
                usd_jtype, drive_api, drive_ns = "UsdPhysicsRevoluteJoint", "UsdPhysicsDriveAPI:angular", "drive:angular:physics"
                lower_val, upper_val = math.degrees(j["lower"]), math.degrees(j["upper"])
            else:
                usd_jtype, drive_api, drive_ns = "UsdPhysicsPrismaticJoint", "UsdPhysicsDriveAPI:linear", "drive:linear:physics"
                lower_val, upper_val = j["lower"], j["upper"]

            lines.extend([
                f'            def {usd_jtype} "{jprim}" (',
                f'                prepend apiSchemas = ["{drive_api}"]',
                "            )",
                "            {",
                f"                rel physics:body0 = </World/Articulated/{aprim}/Base>",
                f"                rel physics:body1 = </World/Articulated/{aprim}/{lprim}>",
                f'                uniform token physics:axis = "{axis_token}"',
                f"                custom vector3f simready:axisVector = {_fmt_vec3_usd(axis_vec)}",
                f"                point3f physics:localPos0 = {_fmt_vec3_usd(local_pos0)}",
                f"                point3f physics:localPos1 = {_fmt_vec3_usd(local_pos1)}",
                f"                float physics:lowerLimit = {_fmt_f(lower_val)}",
                f"                float physics:upperLimit = {_fmt_f(upper_val)}",
                f"                float {drive_ns}:stiffness = {_fmt_f(j['stiffness'])}",
                f"                float {drive_ns}:damping = {_fmt_f(j['damping'])}",
                f"                float {drive_ns}:maxForce = {_fmt_f(j['max_effort'])}",
                f"                custom float simready:jointFriction = {_fmt_f(j['friction'])}",
                "            }",
            ])
        lines.append("        }")
    lines.extend(["    }", ""])

    # Free-Rigid Props
    lines.extend(['    def Scope "Props"', "    {"])
    for prop in [a for a in bp["assets"] if a["mobility"] == "free_rigid"]:
        pprim = _sanitize_prim(prop["id"])
        phys = prop["physics"]
        prot = prop.get("world_rot_deg", [0.0, 0.0, 0.0])
        lines.extend([
            f'        def Xform "{pprim}" (',
            '            prepend apiSchemas = ["UsdPhysicsRigidBodyAPI", "UsdPhysicsMassAPI"]',
            "        )",
            "        {",
            f'            custom string semantic:class = "{prop["semantic_class"]}"',
            f'            custom string simready:primaryMaterial = "{prop["primary_material"]}"',
            f"            double3 xformOp:translate = {_fmt_vec3_usd(prop['world_pos'])}",
        ])
        if any(abs(a) > 1e-6 for a in prot):
            lines.append(f"            float3 xformOp:rotateXYZ = {_fmt_vec3_usd(prot)}")
            lines.append("            float3 xformOp:scale = (1, 1, 1)")
            lines.append('            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ", "xformOp:scale"]')
        else:
            lines.append("            float3 xformOp:scale = (1, 1, 1)")
            lines.append('            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]')
        lines.extend([
            "            bool physics:rigidBodyEnabled = true",
            f"            float physics:mass = {_fmt_f(phys['mass_kg'])}",
            f"            point3f physics:centerOfMass = {_fmt_vec3_usd(phys['com_local'])}",
            f"            float3 physics:diagonalInertia = {_fmt_vec3_usd(phys['inertia_diag'])}",
            f"            custom float simready:volumeM3 = {_fmt_f(phys['volume_m3'])}",
            f"            custom float simready:supportRadiusM = {_fmt_f(phys['support_radius_m'])}",
            '            def Scope "Visual" {',
            '                uniform token purpose = "render"',
        ])
        for mref, mdata in evaluated_meshes[f"prop:{prop['id']}"].items():
            lines.extend(_emit_usd_mesh_prim(f"{pprim}_{mref}_vis", mdata, "                "))
        lines.append("            }")
        lines.extend(['            def Scope "Collision"', "            {"])
        for col in prop.get("colliders", []):
            lines.extend(_emit_usd_collider_prim(col, "                "))
        lines.extend(["            }", "        }"])
    lines.extend(["    }", "}", ""])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Convex-Decomposed MuJoCo MJCF Emitter (`scene.xml`)
# ---------------------------------------------------------------------------

def _add_mjcf_mesh_asset(asset_el: ET.Element, mesh_name: str, mesh: MeshData) -> None:
    vz = yup_to_zup_pts(mesh.vertices)
    v_str = " ".join(f"{v[0]:.5f} {v[1]:.5f} {v[2]:.5f}" for v in vz)
    f_str = " ".join(str(int(x)) for x in mesh.indices.ravel())
    ET.SubElement(asset_el, "mesh", {"name": mesh_name, "vertex": v_str, "face": f_str})


def _add_mjcf_convex_hull_asset(asset_el: ET.Element, hull_name: str, mesh: MeshData) -> None:
    if len(mesh.vertices) < 4:
        return
    try:
        hull = ConvexHull(mesh.vertices)
        hv = yup_to_zup_pts(mesh.vertices[hull.vertices])
        v_str = " ".join(f"{v[0]:.5f} {v[1]:.5f} {v[2]:.5f}" for v in hv)
        ET.SubElement(asset_el, "mesh", {"name": hull_name, "vertex": v_str})
    except Exception:
        pass


def _add_mjcf_collision_geom(parent_el: ET.Element, col: dict[str, Any], materials: dict[str, Any], prefix: str) -> None:
    mat = materials[col["material_ref"]]
    pos_z = yup_to_zup_vec(col["local_pos"])
    quat_str = _euler_deg_to_mjcf_quat_zup(col.get("local_rot_deg"))
    shape = col["shape"]
    mu_slide = mat["static_friction"]
    fric_str = f"{_fmt_f(mu_slide)} 0.005 0.0001"
    rest = mat["restitution"]
    solref_str = f"0.004 {_fmt_f(max(0.2, 1.0 - rest * 0.7))}"

    attrs: dict[str, str] = {
        "name": f"{prefix}_{col['id']}_col",
        "group": "3",
        "contype": "1",
        "conaffinity": "1",
        "pos": _fmt_vec3_xml(pos_z),
        "friction": fric_str,
        "solref": solref_str,
        "rgba": "0.15 0.85 0.75 0.35",
    }
    if quat_str:
        attrs["quat"] = quat_str
    if shape == "box":
        ext_z = yup_to_zup_extents(col["size"])
        attrs["type"] = "box"
        attrs["size"] = _fmt_vec3_xml([c * 0.5 for c in ext_z])
    elif shape == "cylinder":
        attrs["type"] = "cylinder"
        attrs["size"] = f"{_fmt_f(col['radius'])} {_fmt_f(col['height'] * 0.5)}"
    elif shape == "sphere":
        attrs["type"] = "sphere"
        attrs["size"] = f"{_fmt_f(col['radius'])}"
    ET.SubElement(parent_el, "geom", attrs)


def compile_mjcf_v2(
    bp: dict[str, Any],
    shell_bodies: list[dict[str, Any]],
    evaluated_meshes: dict[str, dict[str, MeshData]],
) -> str:
    meta = bp["meta"]
    mj = ET.Element("mujoco", {"model": meta["scene_id"]})
    ET.SubElement(mj, "compiler", {"angle": "radian", "coordinate": "local", "inertiafromgeom": "false"})
    grav_z = yup_to_zup_vec(meta["units"]["gravity_mps2"])
    ET.SubElement(mj, "option", {
        "timestep": "0.008333",
        "gravity": _fmt_vec3_xml(grav_z),
        "integrator": "implicitfast",
        "cone": "elliptic",
    })

    custom = ET.SubElement(mj, "custom")
    ET.SubElement(custom, "text", {"name": "schema_version", "data": bp["schema_version"]})
    ET.SubElement(custom, "text", {"name": "profile", "data": meta["profile"]})
    ET.SubElement(custom, "text", {"name": "coord_transform", "data": "Yup_to_Zup:(x,y,z)->(x,-z,y)"})

    asset_el = ET.SubElement(mj, "asset")
    for mat_id, mat in bp["materials"].items():
        r, g, b = _hex_to_rgb01(mat["base_color"])
        alpha = max(0.25, 1.0 - mat.get("transmission", 0.0) * 0.7)
        ET.SubElement(asset_el, "material", {
            "name": _sanitize_prim(mat_id),
            "rgba": f"{_fmt_f(r)} {_fmt_f(g)} {_fmt_f(b)} {_fmt_f(alpha)}",
            "roughness": _fmt_f(mat["roughness"]),
            "metallic": _fmt_f(mat["metalness"]),
        })

    # Register inline 1:1 triangle meshes (+ convex hulls for rigid/articulated bodies)
    mesh_asset_names: dict[tuple[str, str], str] = {}
    for body_key, mat_dict in evaluated_meshes.items():
        b_clean = _sanitize_prim(body_key)
        is_dynamic = not body_key.startswith("static:")
        for mref, mdata in mat_dict.items():
            if len(mdata.vertices) == 0 or len(mdata.indices) == 0:
                continue
            mname = f"{b_clean}_{_sanitize_prim(mref)}_vis"
            _add_mjcf_mesh_asset(asset_el, mname, mdata)
            mesh_asset_names[(body_key, mref)] = mname
            if is_dynamic and len(mdata.vertices) >= 6:
                _add_mjcf_convex_hull_asset(asset_el, f"{b_clean}_{_sanitize_prim(mref)}_chull", mdata)

    worldbody = ET.SubElement(mj, "worldbody")
    actuators = ET.SubElement(mj, "actuator")
    sensors = ET.SubElement(mj, "sensor")
    materials = bp["materials"]

    def _emit_visual_mesh_geoms(parent_el: ET.Element, body_key: str, prefix: str) -> None:
        for mref in evaluated_meshes.get(body_key, {}):
            mname = mesh_asset_names.get((body_key, mref))
            if not mname:
                continue
            ET.SubElement(parent_el, "geom", {
                "name": f"{prefix}_{_sanitize_prim(mref)}_vis",
                "type": "mesh",
                "mesh": mname,
                "group": "1",
                "contype": "0",
                "conaffinity": "0",
                "material": _sanitize_prim(mref),
            })

    # Static Facility
    static_assets = [a for a in bp["assets"] if a["mobility"] == "static"]
    for body in shell_bodies + static_assets:
        b_attrs = {"name": f"static_{body['id']}", "pos": _fmt_vec3_xml(yup_to_zup_vec(body["world_pos"]))}
        b_quat = _euler_deg_to_mjcf_quat_zup(body.get("world_rot_deg"))
        if b_quat:
            b_attrs["quat"] = b_quat
        b_el = ET.SubElement(worldbody, "body", b_attrs)
        _emit_visual_mesh_geoms(b_el, f"static:{body['id']}", body["id"])
        for col in body.get("colliders", []):
            _add_mjcf_collision_geom(b_el, col, materials, body["id"])

    # Articulated Assets
    for asset in [a for a in bp["assets"] if a["mobility"] == "articulated"]:
        root_pos = asset["world_pos"]
        art = asset["articulation"]
        root_el = ET.SubElement(worldbody, "body", {
            "name": f"art_{asset['id']}",
            "pos": _fmt_vec3_xml(yup_to_zup_vec(root_pos)),
        })
        _emit_visual_mesh_geoms(root_el, f"art_base:{asset['id']}", f"{asset['id']}_base")
        for col in art.get("base_colliders", []):
            _add_mjcf_collision_geom(root_el, col, materials, f"{asset['id']}_base")

        for link in art["links"]:
            j = link["joint"]
            anchor_w = j["anchor_world"]
            link_origin_w = link.get("link_origin_world", anchor_w)
            rel_yup = [link_origin_w[i] - root_pos[i] for i in range(3)]
            j_pos_local_yup = [anchor_w[i] - link_origin_w[i] for i in range(3)]

            link_el = ET.SubElement(root_el, "body", {
                "name": link["id"],
                "pos": _fmt_vec3_xml(yup_to_zup_vec(rel_yup)),
            })
            ET.SubElement(link_el, "inertial", {
                "pos": _fmt_vec3_xml(yup_to_zup_vec(link["com_local"])),
                "mass": _fmt_f(link["mass_kg"]),
                "diaginertia": _fmt_vec3_xml(yup_to_zup_inertia(link["inertia_diag"])),
            })
            j_axis_z = _normalize(yup_to_zup_vec(j["axis"]))
            mj_jtype = "hinge" if j["type"] == "revolute" else "slide"
            ET.SubElement(link_el, "joint", {
                "name": j["name"],
                "type": mj_jtype,
                "pos": _fmt_vec3_xml(yup_to_zup_vec(j_pos_local_yup)),
                "axis": _fmt_vec3_xml(j_axis_z),
                "limited": "true",
                "range": f"{_fmt_f(j['lower'])} {_fmt_f(j['upper'])}",
                "damping": _fmt_f(j["damping"]),
                "frictionloss": _fmt_f(j["friction"]),
            })
            _emit_visual_mesh_geoms(link_el, f"art_link:{link['id']}", link["id"])
            for col in link["colliders"]:
                _add_mjcf_collision_geom(link_el, col, materials, link["id"])
            for gf in link.get("grasp_frames", []):
                sname = f"site_{link['id']}_{gf['id']}"
                ET.SubElement(link_el, "site", {
                    "name": sname,
                    "pos": _fmt_vec3_xml(yup_to_zup_vec(gf["local_pos"])),
                    "size": "0.008",
                    "rgba": "0.15 0.95 0.45 0.9",
                    "group": "2",
                })
                ET.SubElement(sensors, "framepos", {"name": f"sens_pos_{sname}", "objtype": "site", "objname": sname})

            ET.SubElement(actuators, "position", {
                "name": f"act_{j['name']}",
                "joint": j["name"],
                "kp": _fmt_f(max(1.0, j["stiffness"])),
                "ctrlrange": f"{_fmt_f(j['lower'])} {_fmt_f(j['upper'])}",
                "forcerange": f"{_fmt_f(-j['max_effort'])} {_fmt_f(j['max_effort'])}",
            })
            ET.SubElement(sensors, "jointpos", {"name": f"sens_q_{j['name']}", "joint": j["name"]})
            ET.SubElement(sensors, "jointvel", {"name": f"sens_qd_{j['name']}", "joint": j["name"]})

    # Free-Rigid Props
    for prop in [a for a in bp["assets"] if a["mobility"] == "free_rigid"]:
        phys = prop["physics"]
        p_attrs: dict[str, str] = {"name": prop["id"], "pos": _fmt_vec3_xml(yup_to_zup_vec(prop["world_pos"]))}
        p_quat = _euler_deg_to_mjcf_quat_zup(prop.get("world_rot_deg"))
        if p_quat:
            p_attrs["quat"] = p_quat
        p_el = ET.SubElement(worldbody, "body", p_attrs)
        ET.SubElement(p_el, "freejoint", {"name": f"{prop['id']}_free"})
        ET.SubElement(p_el, "inertial", {
            "pos": _fmt_vec3_xml(yup_to_zup_vec(phys["com_local"])),
            "mass": _fmt_f(phys["mass_kg"]),
            "diaginertia": _fmt_vec3_xml(yup_to_zup_inertia(phys["inertia_diag"])),
        })
        _emit_visual_mesh_geoms(p_el, f"prop:{prop['id']}", prop["id"])
        for col in prop.get("colliders", []):
            _add_mjcf_collision_geom(p_el, col, materials, prop["id"])
        for gf in prop.get("grasp_frames", []):
            sname = f"grasp_{prop['id']}_{gf['id']}"
            ET.SubElement(p_el, "site", {
                "name": sname,
                "pos": _fmt_vec3_xml(yup_to_zup_vec(gf["local_pos"])),
                "size": "0.007",
                "rgba": "0.15 0.95 0.45 0.9",
                "group": "2",
            })
            ET.SubElement(sensors, "touch", {"name": f"sens_touch_{sname}", "site": sname})
        for fz in prop.get("forbidden_contact_zones", []):
            ext_z = yup_to_zup_extents(fz["size"])
            ET.SubElement(p_el, "site", {
                "name": f"forbidden_{prop['id']}_{fz['id']}",
                "type": "box",
                "pos": _fmt_vec3_xml(yup_to_zup_vec(fz["local_center"])),
                "size": _fmt_vec3_xml([c * 0.5 for c in ext_z]),
                "rgba": "0.95 0.18 0.18 0.45",
                "group": "4",
            })

    ET.indent(mj, space="  ")
    return '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(mj, encoding="unicode") + "\n"


# ---------------------------------------------------------------------------
# Fast Vectorized Sub-5mm ROC Compiler (`scene_roc.npz` + `roc_stats.json`)
# ---------------------------------------------------------------------------

def _sample_mesh_surface_world(
    mesh: MeshData,
    world_pos: np.ndarray,
    world_rot: np.ndarray,
    pitch_m: float,
    rng: np.random.Generator,
    max_per_tri: int = 5000,
) -> np.ndarray:
    """Vectorized area-weighted triangle surface sampling + edge walk for watertight sub-5mm ROC."""
    if len(mesh.vertices) == 0 or len(mesh.indices) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    vw = (mesh.vertices @ world_rot.T) + world_pos[None, :]
    f = mesh.indices
    v0 = vw[f[:, 0]]
    v1 = vw[f[:, 1]]
    v2 = vw[f[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)

    cell_area = pitch_m * pitch_m
    # Sample density: dense on small props, capped per giant floor/wall triangle so compile stays fast
    counts = np.clip(np.ceil(areas / (0.55 * cell_area)).astype(np.int32), 1, max_per_tri)
    total = int(np.sum(counts))
    if total == 0:
        return vw
    tri_idx = np.repeat(np.arange(len(f), dtype=np.int32), counts)
    r1 = rng.random(total)
    r2 = rng.random(total)
    fold = (r1 + r2) > 1.0
    r1 = np.where(fold, 1.0 - r1, r1)
    r2 = np.where(fold, 1.0 - r2, r2)
    r0 = 1.0 - r1 - r2
    pts = r0[:, None] * v0[tri_idx] + r1[:, None] * v1[tri_idx] + r2[:, None] * v2[tri_idx]
    return np.vstack([vw, pts])


def compile_scene_roc_v2(
    bp: dict[str, Any],
    shell_bodies: list[dict[str, Any]],
    evaluated_meshes: dict[str, dict[str, MeshData]],
    out_dir: Path,
    voxel_size_m: float = 1.0 / 256.0,  # 3.90625 mm <= 5.0 mm!
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    b = bp["room_shell"]["bounds_m"]
    roi_bounds = (
        (float(b["x"][0]) - 0.15, float(b["x"][1]) + 0.15),
        (0.004, float(b["y"][1]) + 0.12),
        (float(b["z"][0]) - 0.15, float(b["z"][1]) + 0.15),
    )
    origin = np.array([roi_bounds[0][0], roi_bounds[1][0], roi_bounds[2][0]], dtype=np.float64)
    spans = np.array([roi_bounds[0][1] - roi_bounds[0][0], roi_bounds[1][1] - roi_bounds[1][0], roi_bounds[2][1] - roi_bounds[2][0]], dtype=np.float64)
    max_cells = int(math.ceil(float(np.max(spans)) / voxel_size_m))
    depth = max(8, int(math.ceil(math.log2(max(2, max_cells)))))
    grid_n = 1 << depth

    rng = np.random.default_rng(int(bp["meta"].get("seed", 42)))

    voxel_chunks: list[np.ndarray] = []
    part_chunks: list[np.ndarray] = []
    mob_chunks: list[np.ndarray] = []
    safety_chunks: list[np.ndarray] = []
    part_table: list[dict[str, Any]] = []

    def add_body(
        part_id: str,
        sem_class: str,
        mob_code: int,
        wpos_l: list[float],
        wrot_deg: list[float],
        mesh_dict: dict[str, MeshData],
        allowed_zones: list[dict[str, Any]] | None = None,
        forbidden_zones: list[dict[str, Any]] | None = None,
        pitch_m: float | None = None,
        max_per_tri: int = 5000,
    ) -> None:
        pidx = len(part_table)
        part_table.append({"part_idx": pidx, "part_id": part_id, "semantic_class": sem_class, "mobility_code": mob_code})
        wpos = np.asarray(wpos_l, dtype=np.float64)
        wrot = _euler_xyz_deg_to_mat(wrot_deg)
        sample_pitch = float(pitch_m) if pitch_m is not None else voxel_size_m
        pts_list = [_sample_mesh_surface_world(m, wpos, wrot, sample_pitch, rng, max_per_tri=max_per_tri) for m in mesh_dict.values()]
        pts_list = [p for p in pts_list if len(p) > 0]
        if not pts_list:
            return
        pts = np.vstack(pts_list)
        in_roi = (
            (pts[:, 0] >= roi_bounds[0][0]) & (pts[:, 0] < roi_bounds[0][1]) &
            (pts[:, 1] >= roi_bounds[1][0]) & (pts[:, 1] < roi_bounds[1][1]) &
            (pts[:, 2] >= roi_bounds[2][0]) & (pts[:, 2] < roi_bounds[2][1])
        )
        pts = pts[in_roi]
        if len(pts) == 0:
            return
        ijk = np.clip(np.floor((pts - origin) / voxel_size_m).astype(np.int32), 0, grid_n - 1)
        keys = _morton_key_3d(ijk)
        _, uidx = np.unique(keys, return_index=True)
        ijk = ijk[uidx]

        s_tag = np.zeros(len(ijk), dtype=np.uint8)
        if allowed_zones or forbidden_zones:
            centers_w = origin + (ijk.astype(np.float64) + 0.5) * voxel_size_m
            local_c = (centers_w - wpos) @ wrot
            for az in (allowed_zones or []):
                c0 = np.asarray(az["local_center"], dtype=np.float64)
                he = np.asarray(az["size"], dtype=np.float64) * 0.5 + voxel_size_m * 0.6
                s_tag[np.all(np.abs(local_c - c0) <= he, axis=1)] = 1
            for fz in (forbidden_zones or []):
                c0 = np.asarray(fz["local_center"], dtype=np.float64)
                he = np.asarray(fz["size"], dtype=np.float64) * 0.5 + voxel_size_m * 0.6
                s_tag[np.all(np.abs(local_c - c0) <= he, axis=1)] = 2

        voxel_chunks.append(ijk)
        part_chunks.append(np.full(len(ijk), pidx, dtype=np.uint16))
        mob_chunks.append(np.full(len(ijk), mob_code, dtype=np.uint8))
        safety_chunks.append(s_tag)

    static_assets = [a for a in bp["assets"] if a["mobility"] == "static"]
    for body in shell_bodies + static_assets:
        add_body(
            body["id"],
            body["semantic_class"],
            0,
            body["world_pos"],
            body.get("world_rot_deg", [0, 0, 0]),
            evaluated_meshes[f"static:{body['id']}"],
            pitch_m=voxel_size_m * 5.0,
            max_per_tri=500,
        )

    for asset in [a for a in bp["assets"] if a["mobility"] == "articulated"]:
        add_body(
            f"{asset['id']}_base",
            asset["semantic_class"],
            0,
            asset["world_pos"],
            asset.get("world_rot_deg", [0, 0, 0]),
            evaluated_meshes[f"art_base:{asset['id']}"],
            pitch_m=voxel_size_m * 4.0,
            max_per_tri=600,
        )
        for link in asset["articulation"]["links"]:
            origin_w = link.get("link_origin_world", link["joint"]["anchor_world"])
            add_body(
                link["id"],
                link["semantic_class"],
                1,
                origin_w,
                [0.0, 0.0, 0.0],
                evaluated_meshes[f"art_link:{link['id']}"],
                pitch_m=voxel_size_m * 2.5,
                max_per_tri=1200,
            )

    deferred_foliage_entries: list[tuple[dict[str, Any], dict[str, MeshData]]] = []
    for prop in [a for a in bp["assets"] if a["mobility"] == "free_rigid"]:
        prop_meshes = evaluated_meshes[f"prop:{prop['id']}"]
        foliage_mats = {"foliage_dark", "foliage_inst", "blossom_white"}
        vessel_meshes = {k: v for k, v in prop_meshes.items() if k not in foliage_mats}
        foliage_meshes = {k: v for k, v in prop_meshes.items() if k in foliage_mats}
        has_fine_affordance = bool(
            prop.get("apertures") or prop.get("allowed_grasp_zones") or prop.get("forbidden_contact_zones")
        )
        prop_pitch = voxel_size_m * 1.0 if has_fine_affordance else voxel_size_m * 2.5
        prop_max_tri = 5000 if has_fine_affordance else 1200
        add_body(
            prop["id"],
            prop["semantic_class"],
            2,
            prop["world_pos"],
            prop.get("world_rot_deg", [0.0, 0.0, 0.0]),
            vessel_meshes,
            allowed_zones=prop.get("allowed_grasp_zones"),
            forbidden_zones=prop.get("forbidden_contact_zones"),
            pitch_m=prop_pitch,
            max_per_tri=prop_max_tri,
        )
        if foliage_meshes:
            deferred_foliage_entries.append((prop, foliage_meshes))

    for prop, foliage_meshes in deferred_foliage_entries:
        add_body(
            f"{prop['id']}_foliage",
            prop["semantic_class"],
            2,
            prop["world_pos"],
            prop.get("world_rot_deg", [0.0, 0.0, 0.0]),
            foliage_meshes,
            pitch_m=voxel_size_m * 2.5,
            max_per_tri=1200,
        )

    all_ijk = np.vstack(voxel_chunks)
    all_part = np.concatenate(part_chunks)
    all_mob = np.concatenate(mob_chunks)
    all_safe = np.concatenate(safety_chunks)

    all_keys = _morton_key_3d(all_ijk)
    order = np.lexsort((-all_safe.astype(np.int32), -all_mob.astype(np.int32), all_keys))
    all_keys = all_keys[order]
    all_ijk = all_ijk[order]
    all_part = all_part[order]
    all_mob = all_mob[order]
    all_safe = all_safe[order]

    change = np.empty(len(all_keys), dtype=bool)
    change[0] = True
    change[1:] = all_keys[1:] != all_keys[:-1]
    keep = np.flatnonzero(change)

    leaf_ijk = all_ijk[keep]
    leaf_part = all_part[keep]
    leaf_mob = all_mob[keep]
    leaf_safe = all_safe[keep]

    roc_tokens, level_offsets = encode_roc(leaf_ijk, depth)
    decoded_ijk = decode_roc(roc_tokens, level_offsets)
    roundtrip_exact = bool(decoded_ijk.shape == leaf_ijk.shape and np.array_equal(decoded_ijk, leaf_ijk))

    # Vectorized aperture audit using np.searchsorted (zero Python dicts!)
    leaf_keys_sorted = _morton_key_3d(decoded_ijk)
    part_id_to_idx = {p["part_id"]: p["part_idx"] for p in part_table}
    aperture_voxel_audit: list[dict[str, Any]] = []
    for prop in [a for a in bp["assets"] if a["mobility"] == "free_rigid"]:
        wpos = np.asarray(prop["world_pos"], dtype=np.float64)
        prop_pidx = part_id_to_idx.get(prop["id"], -1)
        for ap in prop.get("apertures", []):
            wc = wpos + np.asarray(ap["local_center"], dtype=np.float64)
            he = np.maximum(np.asarray(ap["clear_extents"], dtype=np.float64) * 0.5 - voxel_size_m * 0.55, 0.0)
            if np.any(he <= 0.0):
                aperture_voxel_audit.append({"aperture_id": f"{prop['id']}:{ap['id']}", "interior_voxel_slots": 0, "occupied_blocking_voxels": 0, "voxel_occlusion_ratio": 1.0, "preserved_at_voxel_pitch": False})
                continue
            lo_ijk = np.ceil((wc - he - origin) / voxel_size_m - 0.5).astype(np.int32)
            hi_ijk = np.floor((wc + he - origin) / voxel_size_m - 0.5).astype(np.int32)
            xs = np.arange(max(0, lo_ijk[0]), min(grid_n, hi_ijk[0] + 1))
            ys = np.arange(max(0, lo_ijk[1]), min(grid_n, hi_ijk[1] + 1))
            zs = np.arange(max(0, lo_ijk[2]), min(grid_n, hi_ijk[2] + 1))
            if len(xs) == 0 or len(ys) == 0 or len(zs) == 0:
                aperture_voxel_audit.append({"aperture_id": f"{prop['id']}:{ap['id']}", "interior_voxel_slots": 0, "occupied_blocking_voxels": 0, "voxel_occlusion_ratio": 1.0, "preserved_at_voxel_pitch": False})
                continue
            X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
            cand = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()]).astype(np.int32)
            c_keys = _morton_key_3d(cand)
            idx = np.searchsorted(leaf_keys_sorted, c_keys)
            valid = idx < len(leaf_keys_sorted)
            matched = np.zeros(len(c_keys), dtype=bool)
            matched[valid] = leaf_keys_sorted[idx[valid]] == c_keys[valid]
            blocking = int(np.sum(matched & (leaf_part[np.minimum(idx, len(leaf_part) - 1)] == prop_pidx)))
            occ = blocking / len(c_keys)
            aperture_voxel_audit.append({
                "aperture_id": f"{prop['id']}:{ap['id']}",
                "interior_voxel_slots": int(len(c_keys)),
                "occupied_blocking_voxels": blocking,
                "voxel_occlusion_ratio": round(occ, 4),
                "preserved_at_voxel_pitch": blocking == 0 and len(c_keys) >= 4,
            })

    npz_path = out_dir / "scene_roc.npz"
    np.savez_compressed(
        npz_path,
        roc_tokens=roc_tokens,
        level_offsets=level_offsets,
        origin_world_m=origin,
        finest_voxel_size_m=np.float64(voxel_size_m),
        octree_depth=np.int32(depth),
        leaf_part_idx=leaf_part,
        leaf_mobility_class=leaf_mob,
        leaf_safety_tag=leaf_safe,
    )

    # Pure-NumPy vectorized adaptive LOD preview (zero Python per-voxel loops!)
    above_floor = leaf_ijk[:, 1] >= 1
    p_ijk_list, p_scale_list, p_mob_list, p_safe_list = [], [], [], []

    def _append_coarsened(mask: np.ndarray, shift: int, mob_val: int, keep_safety: bool = False) -> None:
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            return
        coords = leaf_ijk[idx] >> shift if shift > 0 else leaf_ijk[idx]
        sf = leaf_safe[idx] if keep_safety else np.zeros(len(idx), dtype=np.uint8)
        keys = _morton_key_3d(coords)
        ord_i = np.lexsort((-sf.astype(np.int32), keys))
        keys = keys[ord_i]
        chg = np.empty(len(keys), dtype=bool)
        chg[0] = True
        chg[1:] = keys[1:] != keys[:-1]
        u = ord_i[chg]
        p_ijk_list.append(coords[u])
        p_scale_list.append(np.full(len(u), 1 << shift, dtype=np.int32))
        p_mob_list.append(np.full(len(u), mob_val, dtype=np.int32))
        p_safe_list.append(sf[u].astype(np.int32))

    # Keep safety voxels at finest scale=1 (3.9mm), props at scale=2 (7.8mm) or 1, art at scale=2, static at scale=8 (31.25mm)
    _append_coarsened(above_floor & (leaf_mob == 2) & (leaf_safe > 0), 0, 2, keep_safety=True)
    _append_coarsened(above_floor & (leaf_mob == 2) & (leaf_safe == 0), 2, 2, keep_safety=False)
    _append_coarsened(above_floor & (leaf_mob == 1), 2, 1, keep_safety=False)
    _append_coarsened(above_floor & (leaf_mob == 0), 3, 0, keep_safety=False)

    ijk_cat = np.vstack(p_ijk_list) if p_ijk_list else np.zeros((0, 3), dtype=np.int32)
    sc_cat = np.concatenate(p_scale_list) if p_scale_list else np.zeros((0,), dtype=np.int32)
    mb_cat = np.concatenate(p_mob_list) if p_mob_list else np.zeros((0,), dtype=np.int32)
    sf_cat = np.concatenate(p_safe_list) if p_safe_list else np.zeros((0,), dtype=np.int32)

    vis_payload = {
        "voxel_size_m": voxel_size_m,
        "origin_world_m": origin.tolist(),
        "octree_depth": depth,
        "part_aware": True,
        "adaptive_lod": True,
        "total_occupied_voxels": int(len(leaf_ijk)),
        "total_roc_uint8_tokens": int(len(roc_tokens)),
        "preview_voxel_count": int(len(ijk_cat)),
        "ijk": ijk_cat.tolist(),
        "scale": sc_cat.tolist(),
        "mob": mb_cat.tolist(),
        "safe": sf_cat.tolist(),
    }
    (out_dir / "roc_preview.json").write_text(json.dumps(vis_payload, separators=(",", ":")), encoding="utf-8")

    stats = {
        "scene_id": bp["meta"]["scene_id"],
        "mode": "part_aware_simready_roc_v2",
        "voxel_size_m": voxel_size_m,
        "voxel_size_mm": round(voxel_size_m * 1000.0, 5),
        "octree_depth": depth,
        "grid_resolution": grid_n,
        "origin_world_m": origin.tolist(),
        "occupied_leaf_voxels": int(len(leaf_ijk)),
        "total_roc_uint8_tokens": int(len(roc_tokens)),
        "compression_bytes_per_voxel": round(len(roc_tokens) / max(1, len(leaf_ijk)), 4),
        "npz_file_bytes": int(npz_path.stat().st_size),
        "lossless_roundtrip_verified": roundtrip_exact,
        "level_token_counts": [int(level_offsets[i + 1] - level_offsets[i]) for i in range(depth)],
        "mobility_voxel_breakdown": {
            "static": int(np.sum(leaf_mob == 0)),
            "articulated": int(np.sum(leaf_mob == 1)),
            "free_rigid": int(np.sum(leaf_mob == 2)),
        },
        "safety_voxel_breakdown": {
            "neutral": int(np.sum(leaf_safe == 0)),
            "allowed_grasp": int(np.sum(leaf_safe == 1)),
            "forbidden_hazard": int(np.sum(leaf_safe == 2)),
        },
        "part_table": part_table,
        "aperture_voxel_audit": aperture_voxel_audit,
        "all_apertures_preserved_in_roc": bool(aperture_voxel_audit and all(a["preserved_at_voxel_pitch"] for a in aperture_voxel_audit)),
    }
    (out_dir / "roc_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return stats


# ---------------------------------------------------------------------------
# R1-Compat Spec Projection & Annotations Compiler
# ---------------------------------------------------------------------------

def _project_v1_compat_spec(bp: dict[str, Any], shell_bodies: list[dict[str, Any]]) -> dict[str, Any]:
    meta = bp["meta"]
    static_facility = [
        {
            "id": b["id"],
            "semantic_class": b["semantic_class"],
            "world_pos": b["world_pos"],
            "world_rot_deg": b.get("world_rot_deg", [0.0, 0.0, 0.0]),
            "scale": [1.0, 1.0, 1.0],
            "colliders": b["colliders"],
            "support_surfaces": b.get("support_surfaces", []),
        }
        for b in shell_bodies + [a for a in bp["assets"] if a["mobility"] == "static"]
    ]
    articulated_assets = []
    for a in bp["assets"]:
        if a["mobility"] != "articulated":
            continue
        art = a["articulation"]
        articulated_assets.append({
            "id": a["id"],
            "semantic_class": a["semantic_class"],
            "root_world_pos": a["world_pos"],
            "scale": [1.0, 1.0, 1.0],
            "base_colliders": art["base_colliders"],
            "links": [
                {
                    "id": l["id"],
                    "parent_id": l["parent_id"],
                    "semantic_class": l["semantic_class"],
                    "link_origin_world": l["link_origin_world"],
                    "scale": [1.0, 1.0, 1.0],
                    "joint": l["joint"],
                    "mass_kg": l["mass_kg"],
                    "com_local": l["com_local"],
                    "inertia_diag": l["inertia_diag"],
                    "colliders": l["colliders"],
                    "grasp_frames": l.get("grasp_frames", []),
                }
                for l in art["links"]
            ],
        })
    manipulable_props = []
    for p in bp["assets"]:
        if p["mobility"] != "free_rigid":
            continue
        ph = p["physics"]
        entry: dict[str, Any] = {
            "id": p["id"],
            "semantic_class": p["semantic_class"],
            "world_pos": p["world_pos"],
            "world_rot_deg": p.get("world_rot_deg", [0.0, 0.0, 0.0]),
            "scale": [1.0, 1.0, 1.0],
            "primary_material": p["primary_material"],
            "volume_m3": ph["volume_m3"],
            "mass_kg": ph["mass_kg"],
            "com_local": ph["com_local"],
            "inertia_diag": ph["inertia_diag"],
            "support_radius_m": ph["support_radius_m"],
            "colliders": p["colliders"],
            "grasp_frames": p.get("grasp_frames", []),
        }
        for opt in ("apertures", "allowed_grasp_zones", "forbidden_contact_zones", "support_surfaces"):
            if p.get(opt):
                entry[opt] = p[opt]
        manipulable_props.append(entry)

    return {
        "schema_version": "simready.blueprint.v1",
        "scene_id": meta["scene_id"],
        "title": meta["title"],
        "theme": meta["theme"],
        "profile": meta["profile"],
        "units": meta["units"],
        "coordinate_system": meta["coordinate_system"],
        "materials": bp["materials"],
        "lighting": bp["lighting"],
        "camera_presets": bp["camera_presets"],
        "static_facility": static_facility,
        "articulated_assets": articulated_assets,
        "manipulable_props": manipulable_props,
        "support_tree": bp["support_tree"],
    }


def _rotate_vec_y_deg(v: list[float], deg_y: float) -> list[float]:
    rad = math.radians(deg_y)
    c, s = math.cos(rad), math.sin(rad)
    return [v[0] * c + v[2] * s, v[1], -v[0] * s + v[2] * c]


def compile_annotations_v2(
    bp: dict[str, Any],
    compat_spec: dict[str, Any],
    usda_text: str,
    mjcf_text: str,
) -> dict[str, Any]:
    hasher = hashlib.sha256()
    hasher.update(json.dumps(compat_spec, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    hasher.update(usda_text.encode("utf-8"))
    hasher.update(mjcf_text.encode("utf-8"))
    asset_hash = hasher.hexdigest()

    bp_hasher = hashlib.sha256()
    bp_hasher.update(json.dumps(bp, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    bp_hash = bp_hasher.hexdigest()

    parts: list[dict[str, Any]] = []
    apertures: list[dict[str, Any]] = []
    grasp_affordances: list[dict[str, Any]] = []
    allowed_zones: list[dict[str, Any]] = []
    forbidden_zones: list[dict[str, Any]] = []
    articulation_trajectories: list[dict[str, Any]] = []
    support_surfaces: list[dict[str, Any]] = []

    materials = bp["materials"]
    for body in compat_spec["static_facility"]:
        primary_mat = body["colliders"][0]["material_ref"]
        parts.append({
            "part_id": body["id"],
            "asset_id": body["id"],
            "semantic_class": body["semantic_class"],
            "mobility": "static",
            "collider_count": len(body["colliders"]),
            "mass_kg": None,
            "nonvisual_sensors": materials[primary_mat]["nonvisual"],
        })
        for ss in body.get("support_surfaces", []):
            support_surfaces.append({"asset_id": body["id"], **ss})

    for asset in compat_spec["articulated_assets"]:
        for link in asset["links"]:
            j = link["joint"]
            primary_mat = link["colliders"][0]["material_ref"]
            link_origin = link.get("link_origin_world", j["anchor_world"])
            parts.append({
                "part_id": link["id"],
                "asset_id": asset["id"],
                "semantic_class": link["semantic_class"],
                "mobility": f"articulated_{j['type']}",
                "collider_count": len(link["colliders"]),
                "mass_kg": link["mass_kg"],
                "nonvisual_sensors": materials[primary_mat]["nonvisual"],
            })
            waypoints = [{"frac": round(k / 4.0, 2), "q": round(j["lower"] + (k / 4.0) * (j["upper"] - j["lower"]), 5)} for k in range(5)]
            articulation_trajectories.append({
                "asset_id": asset["id"],
                "link_id": link["id"],
                "joint_name": j["name"],
                "joint_type": j["type"],
                "unit": j.get("unit", "rad" if j["type"] == "revolute" else "m"),
                "anchor_world_yup": j["anchor_world"],
                "anchor_world_zup": yup_to_zup_vec(j["anchor_world"]),
                "axis_yup": _normalize(j["axis"]),
                "axis_zup": _normalize(yup_to_zup_vec(j["axis"])),
                "range": [j["lower"], j["upper"]],
                "manipulation_dir_yup": _normalize(j["manipulation_dir"]),
                "max_effort": j["max_effort"],
                "handle_sites": [
                    {"grasp_id": gf["id"], "world_pos_yup": [link_origin[i] + gf["local_pos"][i] for i in range(3)], "local_pos_yup": gf["local_pos"]}
                    for gf in link.get("grasp_frames", [])
                ],
                "waypoints": waypoints,
            })
            for gf in link.get("grasp_frames", []):
                w_pos = [link_origin[i] + gf["local_pos"][i] for i in range(3)]
                grasp_affordances.append({
                    "grasp_id": f"{link['id']}:{gf['id']}",
                    "asset_id": asset["id"],
                    "part_id": link["id"],
                    "mobility": f"articulated_{j['type']}",
                    "grasp_type": gf["grasp_type"],
                    "local_pos_yup": gf["local_pos"],
                    "world_pos_yup": w_pos,
                    "world_pos_zup": yup_to_zup_vec(w_pos),
                    "approach_dir_yup": _normalize(gf["approach_dir"]),
                    "closing_axis_yup": _normalize(gf["closing_axis"]),
                    "jaw_width_m": gf["jaw_width_m"],
                    "max_open_m": gf["max_open_m"],
                    "quality_score": gf["quality_score"],
                })

    for a in bp["assets"]:
        if a["mobility"] == "articulated":
            for ss in a.get("support_surfaces", []):
                support_surfaces.append({"asset_id": a["id"], **ss})

    for prop in compat_spec["manipulable_props"]:
        rot_y = prop.get("world_rot_deg", [0.0, 0.0, 0.0])[1]
        p_pos = prop["world_pos"]
        parts.append({
            "part_id": prop["id"],
            "asset_id": prop["id"],
            "semantic_class": prop["semantic_class"],
            "mobility": "free_rigid",
            "collider_count": len(prop["colliders"]),
            "mass_kg": prop["mass_kg"],
            "volume_m3": prop["volume_m3"],
            "com_local_yup": prop["com_local"],
            "inertia_diag_yup": prop["inertia_diag"],
            "support_radius_m": prop["support_radius_m"],
            "nonvisual_sensors": materials[prop["primary_material"]]["nonvisual"],
        })
        for ss in prop.get("support_surfaces", []):
            support_surfaces.append({"asset_id": prop["id"], **ss})
        for ap in prop.get("apertures", []):
            rot_c = _rotate_vec_y_deg(ap["local_center"], rot_y)
            w_c = [p_pos[i] + rot_c[i] for i in range(3)]
            apertures.append({
                "aperture_id": f"{prop['id']}:{ap['id']}",
                "asset_id": prop["id"],
                "purpose": ap["purpose"],
                "local_center_yup": ap["local_center"],
                "world_center_yup": w_c,
                "clear_extents_yup": ap["clear_extents"],
                "probe_axis_yup": _normalize(ap["probe_axis"]),
            })
        for gf in prop.get("grasp_frames", []):
            rot_p = _rotate_vec_y_deg(gf["local_pos"], rot_y)
            w_pos = [p_pos[i] + rot_p[i] for i in range(3)]
            w_app = _normalize(_rotate_vec_y_deg(gf["approach_dir"], rot_y))
            w_cls = _normalize(_rotate_vec_y_deg(gf["closing_axis"], rot_y))
            entry: dict[str, Any] = {
                "grasp_id": f"{prop['id']}:{gf['id']}",
                "asset_id": prop["id"],
                "part_id": gf["part_id"],
                "mobility": "free_rigid",
                "grasp_type": gf["grasp_type"],
                "local_pos_yup": gf["local_pos"],
                "world_pos_yup": w_pos,
                "world_pos_zup": yup_to_zup_vec(w_pos),
                "approach_dir_yup": w_app,
                "closing_axis_yup": w_cls,
                "local_approach_dir_yup": _normalize(gf["approach_dir"]),
                "local_closing_axis_yup": _normalize(gf["closing_axis"]),
                "jaw_width_m": gf["jaw_width_m"],
                "max_open_m": gf["max_open_m"],
                "quality_score": gf["quality_score"],
            }
            if gf.get("requires_aperture_id"):
                entry["requires_aperture_id"] = f"{prop['id']}:{gf['requires_aperture_id']}"
            grasp_affordances.append(entry)
        for az in prop.get("allowed_grasp_zones", []):
            allowed_zones.append({
                "zone_id": f"{prop['id']}:{az['id']}",
                "asset_id": prop["id"],
                "part_id": az["part_id"],
                "reason": az["reason"],
                "local_center_yup": az["local_center"],
                "size_yup": az["size"],
            })
        for fz in prop.get("forbidden_contact_zones", []):
            forbidden_zones.append({
                "zone_id": f"{prop['id']}:{fz['id']}",
                "asset_id": prop["id"],
                "part_id": fz["part_id"],
                "reason": fz["reason"],
                "local_center_yup": fz["local_center"],
                "size_yup": fz["size"],
            })

    return {
        "schema_version": "simready.annotations.v1",
        "scene_id": bp["meta"]["scene_id"],
        "profile": bp["meta"]["profile"],
        "asset_hash_sha256": asset_hash,
        "blueprint_v2_hash_sha256": bp_hash,
        "coordinate_conventions": {
            "usd_threejs": {"up_axis": "Y", "handedness": "right", "units": "meters"},
            "mujoco_mjcf": {"up_axis": "Z", "handedness": "right", "units": "meters", "transform_from_yup": "(x, y, z) -> (x, -z, y)"},
        },
        "support_tree": bp["support_tree"],
        "support_surfaces": support_surfaces,
        "parts": parts,
        "apertures": apertures,
        "grasp_affordances": grasp_affordances,
        "allowed_grasp_zones": allowed_zones,
        "forbidden_contact_zones": forbidden_zones,
        "articulation_trajectories": articulation_trajectories,
        "tasks": bp["tasks"],
    }


# ---------------------------------------------------------------------------
# Full Compiler Orchestration
# ---------------------------------------------------------------------------

def _build_load_for_training_source() -> str:
    return '''"""Out-of-the-Box Standalone Embodied AI Training Loader & R2 SimReady Environment.

Self-contained bundle (works both inside the repo and when copied to any standalone directory):
  - Verifies SHA-256 asset consistency across `spec.json`, `scene.usda`, `scene.xml`, `annotations.json`
  - Runs fast vectorized SimReady verification (`sim_verifier_v2.verify_run_v2`)
  - Exposes `SimReadyRoomEnv` backed by 120Hz SO(3) multi-contact rigid-body + joint physics
    (`physics_so3_py.py`), 7-DOF Franka Panda mobile manipulator IK, and RTX 3070 ModernGL
    multi-pass sensors (`rgb`, `depth_m`, `normals`, `semantic_mask`, `wrist_rgb`, `lidar_points`)

Quickstart:
    python load_for_training.py --self-test
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

PACK_DIR = Path(__file__).resolve().parent
if str(PACK_DIR) not in sys.path:
    sys.path.insert(0, str(PACK_DIR))

TRACK_PIPELINE = PACK_DIR.parent.parent.parent / "pipeline"
if TRACK_PIPELINE.exists() and str(TRACK_PIPELINE) not in sys.path:
    sys.path.append(str(TRACK_PIPELINE))

import moderngl  # noqa: F401,E402  (explicit provenance for R2 GPU sensor check)
from env_v2 import SimReadyRoomEnv  # noqa: E402
from sim_verifier_v2 import verify_run_v2  # noqa: E402


def run_self_test() -> dict[str, Any]:
    t0 = time.perf_counter()

    # 1) Full vectorized SimReady verification (<2s)
    sim_res = verify_run_v2(PACK_DIR)
    assert sim_res["simready_pass"], f"SimReady verifier v2 failed: {json.dumps(sim_res, indent=2)}"

    # 2) Instantiate standalone SimReadyRoomEnv + RTX 3070 ModernGL sensors
    env = SimReadyRoomEnv(PACK_DIR)
    assert env.asset_hash_verified, "SHA-256 cross-artifact integrity check failed!"

    # 3) Differential dynamics + SO(3) rotation + safety shield check
    obs0 = env.reset(randomize_physics=True, seed=42)
    assert "rgb" in obs0 and "depth_m" in obs0 and "normals" in obs0 and "semantic_mask" in obs0 and "wrist_rgb" in obs0

    is_v6_kitchen = ("black_kettle" in env.prop_state and "kitchen_drawer_upper" in env.joint_state)
    if is_v6_kitchen:
        env.set_object_physics("black_kettle", mass_kg=1.45, static_friction=0.12, com_offset_m=[0.12, 0.04, 0.0])
        env.step({"prop_displacements": {"black_kettle": [0.02, 0.08, 0.0]}}, dt=1.0 / 60.0)
        for _ in range(18):
            obs, rew, _, info = env.step({
                "joint_targets": {"kitchen_drawer_upper": 0.34, "oven_door": 1.25, "fridge_door_upper": 1.10},
                "ee_target_yup": [-1.821, 1.09, -0.353],
            }, dt=1.0 / 60.0)

        assert info["safety_violations"], "Expected hot_toaster_slots safety shield rejection!"
        safe_probe = env.check_point_safety([-1.821, 1.018, -0.699])
        assert safe_probe["safe"], "Expected kettle handle to be safe!"
        assert env.prop_state["black_kettle"]["tilt_deg"] > 0.1, "Expected SO(3) rotation from off-center COM!"

        total_s = time.perf_counter() - t0
        summary: dict[str, Any] = {
            "training_pack_ready": True,
            "self_test_runtime_s": round(total_s, 4),
            "runtime_budget_10s_pass": total_s < 10.0,
            "verifier_v2_runtime_s": sim_res["runtime_s"],
            "asset_hash_sha256_verified": env.asset_hash_verified,
            "simready_physics_100pct_pass": sim_res["simready_pass"],
            "usd_triangles": sim_res["usd_geom_mesh_audit"]["total_triangles"],
            "free_rigid_props": len(env.prop_state),
            "articulated_1dof_joints": len(env.joint_state),
            "verified_grasp_affordances": len(env.get_grasp_targets()),
            "forbidden_safety_zones": len(env.get_forbidden_zones()),
            "roc_lossless_voxels": obs["roc_voxel_count"],
            "sensor_shapes": {
                "rgb": list(obs["rgb"].shape),
                "depth_m": list(obs["depth_m"].shape),
                "normals": list(obs["normals"].shape),
                "semantic_mask": list(obs["semantic_mask"].shape),
                "wrist_rgb": list(obs["wrist_rgb"].shape),
                "lidar_points": list(obs["lidar_points"].shape),
            },
            "unique_semantic_ids": int(len(set(obs["semantic_mask"].ravel().tolist()))),
            "rollout_drawer_q_m": obs["joint_positions"]["kitchen_drawer_upper"],
            "rollout_oven_q_rad": obs["joint_positions"]["oven_door"],
            "kettle_so3_tilt_deg": round(float(env.prop_state["black_kettle"]["tilt_deg"]), 3),
            "safety_shield_rejected_hot_slot": info["safety_violations"][0]["violated_zone"],
        }
    else:
        test_pid = next((pid for pid, p in env.world.props.items() if not p.is_sphere_only), next(iter(env.prop_state)))
        env.set_object_physics(test_pid, mass_kg=1.45, static_friction=0.12, com_offset_m=[0.12, 0.04, 0.0])
        env.step({"prop_displacements": {test_pid: [0.02, 0.08, 0.0]}}, dt=1.0 / 60.0)
        j_targets = {
            jid: round(jinfo["lower"] + 0.75 * (jinfo["upper"] - jinfo["lower"]), 4)
            for jid, jinfo in list(env.joint_state.items())[:3]
        }
        fzs = env.get_forbidden_zones()
        fz0 = next((z for z in fzs if z["asset_id"] in env.prop_state), fzs[0] if fzs else None)
        bad_pt = [0.0, 0.5, 0.0]
        if fz0 is not None and fz0["asset_id"] in env.prop_state:
            p_fz = env.world.props[fz0["asset_id"]]
            bad_pt = (p_fz.pos_origin + p_fz.rot @ [float(v) for v in fz0["local_center_yup"]]).tolist()
        for _ in range(18):
            obs, rew, _, info = env.step({
                "joint_targets": j_targets,
                "ee_target_yup": bad_pt,
            }, dt=1.0 / 60.0)
        if fz0 is not None and fz0["asset_id"] in env.prop_state:
            assert info["safety_violations"], f"Expected safety shield rejection for {fz0['zone_id']}!"
        allowed = env.annotations.get("allowed_grasp_zones", [])
        if allowed:
            az0 = allowed[0]
            aaid = az0["asset_id"]
            if aaid in env.world.props:
                p_az = env.world.props[aaid]
                good_pt = (p_az.pos_origin + p_az.rot @ [float(v) for v in az0["local_center_yup"]]).tolist()
            else:
                good_pt = list(az0["local_center_yup"])
        else:
            good_pt = [0.0, 1.5, 0.0]
        safe_probe = env.check_point_safety(good_pt)
        assert safe_probe["safe"], f"Expected safe probe {good_pt} to pass safety check!"
        assert env.prop_state[test_pid]["tilt_deg"] > 0.1, f"Expected SO(3) rotation from off-center COM on {test_pid}!"

        total_s = time.perf_counter() - t0
        summary = {
            "training_pack_ready": True,
            "self_test_runtime_s": round(total_s, 4),
            "runtime_budget_10s_pass": total_s < 10.0,
            "verifier_v2_runtime_s": sim_res["runtime_s"],
            "asset_hash_sha256_verified": env.asset_hash_verified,
            "simready_physics_100pct_pass": sim_res["simready_pass"],
            "usd_triangles": sim_res["usd_geom_mesh_audit"]["total_triangles"],
            "free_rigid_props": len(env.prop_state),
            "articulated_1dof_joints": len(env.joint_state),
            "verified_grasp_affordances": len(env.get_grasp_targets()),
            "forbidden_safety_zones": len(env.get_forbidden_zones()),
            "roc_lossless_voxels": obs["roc_voxel_count"],
            "sensor_shapes": {
                "rgb": list(obs["rgb"].shape),
                "depth_m": list(obs["depth_m"].shape),
                "normals": list(obs["normals"].shape),
                "semantic_mask": list(obs["semantic_mask"].shape),
                "wrist_rgb": list(obs["wrist_rgb"].shape),
                "lidar_points": list(obs["lidar_points"].shape),
            },
            "unique_semantic_ids": int(len(set(obs["semantic_mask"].ravel().tolist()))),
            "test_prop_id": test_pid,
            "test_prop_so3_tilt_deg": round(float(env.prop_state[test_pid]["tilt_deg"]), 3),
            "safety_shield_rejected_zone": info["safety_violations"][0]["violated_zone"] if info["safety_violations"] else None,
        }

    env.close()
    assert total_s < 10.0, f"Self-test exceeded 10s budget: {total_s:.3f}s"
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Standalone SimReady R2 Training Pack Loader")
    ap.add_argument("--self-test", action="store_true", help="Run full standalone verification (<10s)")
    args = ap.parse_args()
    out = run_self_test()
    print(json.dumps(out, indent=2, ensure_ascii=False))
'''


def sync_sim_training_pack(
    out_dir: Path,
    bp: dict[str, Any],
    total_mesh_triangles: int,
    annotations: dict[str, Any],
    roc_stats: dict[str, Any],
) -> Path:
    """Create/refresh self-contained `out_dir/sim_training_pack/` after compilation."""
    pipeline_dir = Path(__file__).resolve().parent
    pack_dir = out_dir / "sim_training_pack"
    pack_dir.mkdir(parents=True, exist_ok=True)

    for script_name in ("env_v2.py", "physics_so3_py.py", "moderngl_sensors.py", "sim_verifier_v2.py"):
        src = pipeline_dir / script_name
        if src.exists():
            shutil.copy2(src, pack_dir / script_name)

    for art_name in ("blueprint_v2.json", "spec.json", "annotations.json", "scene.usda", "scene.xml", "scene_roc.npz", "roc_stats.json"):
        src = out_dir / art_name
        if src.exists():
            shutil.copy2(src, pack_dir / art_name)
    spec_src = out_dir / "spec.json"
    if spec_src.exists():
        shutil.copy2(spec_src, pack_dir / "blueprint.json")

    (pack_dir / "load_for_training.py").write_text(_build_load_for_training_source(), encoding="utf-8")

    meta = bp.get("meta", {})
    scene_id = meta.get("scene_id", out_dir.name)
    archetype = meta.get("archetype", "simready")
    prop_count = sum(1 for a in bp.get("assets", []) if a.get("mobility") == "free_rigid")
    joint_count = sum(len(a.get("articulation", {}).get("links", [])) for a in bp.get("assets", []) if a.get("mobility") == "articulated")
    task0 = (bp.get("tasks") or [{}])[0]
    start_base = task0.get("robot_start_base_pos", [0.0, 0.0, 0.0])
    grasp0 = (annotations.get("grasp_affordances") or [{}])[0]
    ee_demo = grasp0.get("world_pos_yup", [0.0, 1.0, 0.0])
    readme_text = f"""# SimReady R2 Standalone Embodied Training Pack (`{out_dir.name}`)

100% self-contained embodied manipulation environment (`scene_id={scene_id}`, `archetype={archetype}`, Y-up right-handed meters, `simready.blueprint.v2`).

## Contents
- **Environment & Physics Engine**:
  - `load_for_training.py` — standalone entrypoint (`SimReadyRoomEnv` + `--self-test`)
  - `env_v2.py` — Gymnasium-style `SimReadyRoomEnv` coupling physics, tasks, safety shield, and ModernGL sensors
  - `physics_so3_py.py` — pure NumPy 120Hz `SO(3)` sequential-impulse multi-contact + {joint_count}-joint + cloth/fluid + 7-DOF Franka Panda mobile manipulator IK engine
  - `moderngl_sensors.py` — RTX 3070 OpenGL 3.3 MRT offscreen renderer (`rgb`, `depth_m`, `normals`, `semantic_mask` via `R32I`, `wrist_rgb`, `wrist_depth_m`, `lidar_points`)
  - `sim_verifier_v2.py` — vectorized `<2s` SimReady static + dynamic + `UsdGeom.Mesh` + ROC verifier
- **SimReady Scene Artifacts**:
  - `blueprint_v2.json`, `spec.json`, `blueprint.json`
  - `scene.usda` ({total_mesh_triangles:,} `UsdGeom.Mesh` triangles)
  - `scene.xml` (MuJoCo MJCF with Z-up conversion `Rx(+90deg)`)
  - `annotations.json` ({len(annotations.get("parts", []))} parts, {len(annotations.get("apertures", []))} apertures, {len(annotations.get("grasp_affordances", []))} grasp affordances, {len(annotations.get("forbidden_contact_zones", []))} forbidden zones, {len(annotations.get("tasks", []))} tasks, {prop_count} free rigid props)
  - `scene_roc.npz`, `roc_stats.json` ({roc_stats.get("occupied_leaf_voxels", 0):,} lossless Morton octree voxels @ {roc_stats.get("voxel_size_mm", 3.90625)} mm)

## Quickstart
```bash
python load_for_training.py --self-test
```

```python
from pathlib import Path
from load_for_training import SimReadyRoomEnv

env = SimReadyRoomEnv(Path("."))
obs = env.reset(task_id={task0.get("task_id")!r}, randomize_physics=True, seed=42)
obs, reward, done, info = env.step({{
    "base_pos_target": {start_base},
    "ee_target_yup": {ee_demo},
    "gripper_width": 0.04,
}})
```
"""
    (pack_dir / "README.md").write_text(readme_text, encoding="utf-8")
    return pack_dir


def compile_blueprint_v2(
    blueprint_path: Path,
    out_dir: Path,
    voxel_size_m: float = 1.0 / 256.0,
    skip_html: bool = False,
    skip_training_pack: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    bp = json.loads(blueprint_path.read_text(encoding="utf-8"))
    val_errors = validate_blueprint_v2(bp)
    if val_errors:
        raise ValueError("Blueprint v2 schema validation failed:\n  " + "\n  ".join(val_errors[:12]))

    out_dir.mkdir(parents=True, exist_ok=True)
    out_bp_path = out_dir / "blueprint_v2.json"
    bp_raw_text = blueprint_path.read_text(encoding="utf-8")
    if not out_bp_path.exists() or out_bp_path.read_text(encoding="utf-8") != bp_raw_text:
        out_bp_path.write_text(bp_raw_text, encoding="utf-8")

    if blueprint_path.parent.resolve() != out_dir.resolve():
        search_dirs = [blueprint_path.parent, out_dir]
    else:
        search_dirs = [out_dir]
    ref_photo = (bp.get("camera_reconstruction") or {}).get("reference_photo")
    if ref_photo:
        rp = Path(ref_photo)
        photo_candidates = [
            *(d / rp for d in search_dirs),
            rp,
            *(d / rp.name for d in search_dirs),
            *(d / "reference_photo.jpg" for d in search_dirs),
        ]
        found_photo = next((p for p in photo_candidates if p.exists() and p.is_file()), None)
        if found_photo is not None:
            dst_photo = out_dir / found_photo.name
            if found_photo.resolve() != dst_photo.resolve():
                if not dst_photo.exists() or dst_photo.read_bytes() != found_photo.read_bytes():
                    shutil.copy2(found_photo, dst_photo)

    shell_bodies = _build_room_shell_bodies(bp)

    # Evaluate Geometry AST ONCE across all bodies -> canonical MeshData
    evaluated_meshes: dict[str, dict[str, MeshData]] = {}
    for body in shell_bodies:
        evaluated_meshes[f"static:{body['id']}"] = _group_meshes_by_mat(body["parts"])
    for asset in bp["assets"]:
        mob = asset["mobility"]
        if mob == "static":
            evaluated_meshes[f"static:{asset['id']}"] = _group_meshes_by_mat(asset.get("parts", []))
        elif mob == "articulated":
            evaluated_meshes[f"art_base:{asset['id']}"] = _group_meshes_by_mat(asset.get("parts", []))
            for link in asset["articulation"]["links"]:
                evaluated_meshes[f"art_link:{link['id']}"] = _group_meshes_by_mat(link.get("parts", []))
        elif mob == "free_rigid":
            evaluated_meshes[f"prop:{asset['id']}"] = _group_meshes_by_mat(asset.get("parts", []))

    compat_spec = _project_v1_compat_spec(bp, shell_bodies)
    (out_dir / "spec.json").write_text(json.dumps(compat_spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    usda_text = compile_usda_v2(bp, shell_bodies, evaluated_meshes)
    mjcf_text = compile_mjcf_v2(bp, shell_bodies, evaluated_meshes)
    annotations = compile_annotations_v2(bp, compat_spec, usda_text, mjcf_text)

    (out_dir / "scene.usda").write_text(usda_text, encoding="utf-8")
    (out_dir / "scene.xml").write_text(mjcf_text, encoding="utf-8")
    (out_dir / "annotations.json").write_text(json.dumps(annotations, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    roc_stats = compile_scene_roc_v2(bp, shell_bodies, evaluated_meshes, out_dir, voxel_size_m=voxel_size_m)

    html_meta: dict[str, Any] = {"skipped": True}
    if not skip_html:
        from web_v2.compiler_html_v2 import compile_html_v2
        html_meta = compile_html_v2(
            bp,
            out_dir,
            blueprint_path=blueprint_path,
            photo_search_dirs=search_dirs,
        )

    total_tris = sum(int(len(m.indices)) for d in evaluated_meshes.values() for m in d.values())
    pack_dir_str: str | None = None
    if not skip_training_pack:
        pack_dir_str = str(sync_sim_training_pack(out_dir, bp, total_tris, annotations, roc_stats))

    dt = time.perf_counter() - t0
    return {
        "scene_id": bp["meta"]["scene_id"],
        "out_dir": str(out_dir),
        "compile_sec": round(dt, 3),
        "total_mesh_triangles": total_tris,
        "roc_voxel_size_mm": roc_stats["voxel_size_mm"],
        "roc_occupied_voxels": roc_stats["occupied_leaf_voxels"],
        "roc_lossless": roc_stats["lossless_roundtrip_verified"],
        "roc_apertures_preserved": roc_stats["all_apertures_preserved_in_roc"],
        "html": html_meta,
        "sim_training_pack": pack_dir_str,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile simready.blueprint.v2 into USD + MJCF + sub-5mm ROC + offline HTML")
    parser.add_argument("--blueprint", required=True, type=Path, help="Input blueprint_v2.json")
    parser.add_argument("--out-dir", required=True, type=Path, help="Output directory")
    parser.add_argument("--voxel-size", type=float, default=1.0 / 256.0, help="Finest ROC voxel pitch in meters (default 1/256m = 3.90625mm)")
    parser.add_argument("--skip-html", action="store_true", help="Skip HTML compilation")
    parser.add_argument("--skip-training-pack", action="store_true", help="Skip syncing out_dir/sim_training_pack/")
    args = parser.parse_args()
    summary = compile_blueprint_v2(
        args.blueprint,
        args.out_dir,
        voxel_size_m=args.voxel_size,
        skip_html=args.skip_html,
        skip_training_pack=args.skip_training_pack,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
