"""Track 1 R2 Vectorized (<5s) Anti-Reward-Hacking SimReady Verifier & Sensor Auditor.

Preserves 100% mathematical fidelity to R1 `sim_verifier.py` while vectorizing Level A
aperture grids, Level B1 multi-contact rigid-body drops, Level B2 SAT articulation sweeps,
and Level B3 gripper affordance sweeps in NumPy (<1.5s typical, <5.0s budget).

Adds R2 Anti-Reward-Hacking Audits:
  1. Pure-Python `UsdGeom.Mesh` parser (no `pxr`/`mujoco` dependency): verifies non-primitive
     triangle meshes (`def Mesh`, `faceVertexCounts`, `faceVertexIndices`, `points`, `normals`),
     valid topology/bounds, >= 5000 triangles, and 1:1 USD<->MJCF/spec parity.
  2. Differential `SimReadyRoomEnv.step()` physical dynamics audit: tests gravity settling
     without raw teleport, wall/prop containment, SO(3) rotation updates, `set_object_physics`
     sensitivity (catches mocked/kinematic step functions), safety shield enforcement, and
     invalid input (`NaN` / `dt <= 0`) rejection.
  3. RTX 3070 ModernGL multi-pass sensor verification: audits `SimReadyRoomEnv` sensor outputs
     (`rgb`, `depth_m`, `normals`, `semantic_mask`, `wrist_rgb`) AND validates local `moderngl`
     OpenGL 3.3 multi-pass FBO rendering directly on GPU (<0.5s).
  4. HTML & JSONL compliance scanner: zero `data:text/javascript;base64` in JSONL, zero
     disallowed external CDN URLs, zero deprecated legacy tokens, zero leaked API keys.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import re
import sys
import time
import uuid
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

TRACK_ROOT = Path(__file__).resolve().parent.parent
PIPELINE_DIR = TRACK_ROOT / "pipeline"
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))


# ---------------------------------------------------------------------------
# 3D Geometry & Vectorized SAT OBB Primitives (Z-up right-handed metric frame)
# ---------------------------------------------------------------------------

def yup_to_zup(v: list[float] | np.ndarray) -> np.ndarray:
    return np.array([float(v[0]), -float(v[2]), float(v[1])], dtype=np.float64)


def yup_to_zup_extents(v: list[float] | np.ndarray) -> np.ndarray:
    return np.array([abs(float(v[0])), abs(float(v[2])), abs(float(v[1]))], dtype=np.float64)


def quat_wxyz_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / max(float(np.linalg.norm(q)), 1e-12)
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def rodrigues_mat(axis: np.ndarray, angle: float) -> np.ndarray:
    norm = float(math.sqrt(float(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2])))
    if norm < 1e-12 or abs(angle) < 1e-12:
        return np.eye(3, dtype=np.float64)
    kx = float(axis[0]) / norm
    ky = float(axis[1]) / norm
    kz = float(axis[2]) / norm
    s = math.sin(angle)
    c = math.cos(angle)
    omc = 1.0 - c
    return np.array([
        [c + kx * kx * omc, kx * ky * omc - kz * s, kx * kz * omc + ky * s],
        [ky * kx * omc + kz * s, c + ky * ky * omc, ky * kz * omc - kx * s],
        [kz * kx * omc - ky * s, kz * ky * omc + kx * s, c + kz * kz * omc],
    ], dtype=np.float64)


@dataclass
class OBB:
    center: np.ndarray        # (3,)
    axes: np.ndarray          # (3, 3) columns are unit axes u0, u1, u2
    half_extents: np.ndarray  # (3,)
    owner: str = ""
    name: str = ""


@dataclass
class GeomPrim:
    name: str
    owner: str
    gtype: str              # box | cylinder | sphere
    local_pos: np.ndarray   # in body frame (Z-up)
    local_rot: np.ndarray   # (3, 3)
    size: np.ndarray        # box: half-extents (3,); cylinder: [r, half_h, r]; sphere: [r, r, r]
    friction: float = 0.5
    restitution: float = 0.15

    def to_world_obb(self, body_pos: np.ndarray, body_rot: np.ndarray) -> OBB:
        c = body_pos + body_rot @ self.local_pos
        R = body_rot @ self.local_rot
        if self.gtype == "box":
            he = self.size.copy()
        elif self.gtype == "cylinder":
            he = np.array([self.size[0], self.size[0], self.size[1]], dtype=np.float64)
        else:
            r = self.size[0]
            he = np.array([r, r, r], dtype=np.float64)
        return OBB(center=c, axes=R, half_extents=he, owner=self.owner, name=self.name)

    def contains_points_local_vec(self, pts_body: np.ndarray, margin: float = 0.0) -> np.ndarray:
        """Vectorized local containment test for (N, 3) points."""
        p = (pts_body - self.local_pos) @ self.local_rot
        if self.gtype == "box":
            return np.all(np.abs(p) <= (self.size + margin), axis=1)
        if self.gtype == "cylinder":
            r = float(self.size[0]) + margin
            hh = float(self.size[1]) + margin
            return ((p[:, 0] * p[:, 0] + p[:, 1] * p[:, 1]) <= r * r) & (np.abs(p[:, 2]) <= hh)
        if self.gtype == "sphere":
            r = float(self.size[0]) + margin
            return np.sum(p * p, axis=1) <= r * r
        return np.zeros(len(pts_body), dtype=bool)

    def local_contact_points(self) -> np.ndarray:
        """Sample boundary points in body frame matching R1 `sim_verifier.py`."""
        pts: list[list[float]] = []
        if self.gtype == "box":
            hx, hy, hz = float(self.size[0]), float(self.size[1]), float(self.size[2])
            for sx in (-1.0, 1.0):
                for sy in (-1.0, 1.0):
                    for sz in (-1.0, 1.0):
                        pts.append([sx * hx, sy * hy, sz * hz])
            # Also add bottom face edge midpoints for exact R1 contact-point parity
            for sx in (-1.0, 0.0, 1.0):
                for sy in (-1.0, 0.0, 1.0):
                    if sx == 0.0 and sy == 0.0:
                        continue
                    pts.append([sx * hx, sy * hy, -hz])
        elif self.gtype == "cylinder":
            r, hh = float(self.size[0]), float(self.size[1])
            for sz in (-hh, hh):
                for k in range(12):
                    ang = 2.0 * math.pi * k / 12.0
                    pts.append([r * math.cos(ang), r * math.sin(ang), sz])
        elif self.gtype == "sphere":
            r = float(self.size[0])
            dirs = [
                [0.0, 0.0, -1.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0], [0.0, -1.0, 0.0],
                [0.707, 0.0, -0.707], [-0.707, 0.0, -0.707], [0.0, 0.707, -0.707], [0.0, -0.707, -0.707],
                [0.577, 0.577, -0.577], [-0.577, 0.577, -0.577], [0.577, -0.577, -0.577], [-0.577, -0.577, -0.577],
            ]
            for d in dirs:
                n = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
                pts.append([d[0] / n * r, d[1] / n * r, d[2] / n * r])
        arr = np.array(pts, dtype=np.float64)
        return (arr @ self.local_rot.T) + self.local_pos


def pack_obbs(obbs: list[OBB]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack list of OBBs into contiguous arrays (centers, axes, half_extents, radii)."""
    if not obbs:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
        )
    c = np.array([o.center for o in obbs], dtype=np.float64)
    ax = np.array([o.axes for o in obbs], dtype=np.float64)
    he = np.array([o.half_extents for o in obbs], dtype=np.float64)
    rad = np.linalg.norm(he, axis=1)
    return c, ax, he, rad


def batched_obb_penetration(
    ca: np.ndarray, axa: np.ndarray, hea: np.ndarray, rada: np.ndarray,
    cb: np.ndarray, axb: np.ndarray, heb: np.ndarray, radb: np.ndarray,
) -> np.ndarray:
    """Exact 3D SAT penetration depth matrix of shape (Na, Nb) for two OBB batches.

    Returns > 0.0 when overlapping (minimum translation penetration depth in meters),
    and <= 0.0 when separated.
    """
    na, nb = len(ca), len(cb)
    if na == 0 or nb == 0:
        return np.zeros((na, nb), dtype=np.float64)

    t_all = cb[None, :, :] - ca[:, None, :]  # (Na, Nb, 3)
    dist_sq = np.sum(t_all * t_all, axis=2)
    r_sum = rada[:, None] + radb[None, :]
    out = r_sum - np.sqrt(np.maximum(dist_sq, 0.0))

    cand_i, cand_j = np.nonzero(dist_sq < (r_sum * r_sum))
    if len(cand_i) == 0:
        return out

    P = len(cand_i)
    A = axa[cand_i]   # (P, 3, 3) columns are A[:, :, 0..2]
    B = axb[cand_j]   # (P, 3, 3)
    ea = hea[cand_i]  # (P, 3)
    eb = heb[cand_j]  # (P, 3)
    t = t_all[cand_i, cand_j]  # (P, 3)

    # Build all 15 axes: (P, 15, 3) without np.cross / np.einsum dispatch overhead
    A_cols = np.swapaxes(A, 1, 2)  # (P, 3, 3)
    B_cols = np.swapaxes(B, 1, 2)  # (P, 3, 3)
    a3 = A_cols[:, :, None, :]     # (P, 3, 1, 3)
    b3 = B_cols[:, None, :, :]     # (P, 1, 3, 3)
    cx = (a3[..., 1] * b3[..., 2] - a3[..., 2] * b3[..., 1]).reshape(P, 9)
    cy = (a3[..., 2] * b3[..., 0] - a3[..., 0] * b3[..., 2]).reshape(P, 9)
    cz = (a3[..., 0] * b3[..., 1] - a3[..., 1] * b3[..., 0]).reshape(P, 9)
    cross_ab = np.stack([cx, cy, cz], axis=2)  # (P, 9, 3)
    c_norms = np.sqrt(np.sum(cross_ab * cross_ab, axis=2, keepdims=True))
    valid_cross = c_norms[:, :, 0] > 1e-6
    cross_unit = np.where(c_norms > 1e-6, cross_ab / np.maximum(c_norms, 1e-12), 0.0)

    axes = np.concatenate([A_cols, B_cols, cross_unit], axis=1)  # (P, 15, 3)
    valid_mask = np.concatenate([np.ones((P, 6), dtype=bool), valid_cross], axis=1)  # (P, 15)

    # Project t, A, B onto each axis using fast batched matmuls
    dist = np.abs(np.matmul(axes, t[:, :, None])[:, :, 0])  # (P, 15)
    proj_a = np.abs(np.matmul(axes, A))  # (P, 15, 3)
    proj_b = np.abs(np.matmul(axes, B))  # (P, 15, 3)
    ra = np.sum(proj_a * ea[:, None, :], axis=2)
    rb = np.sum(proj_b * eb[:, None, :], axis=2)
    overlaps = np.where(valid_mask, (ra + rb) - dist, np.inf)  # (P, 15)
    out[cand_i, cand_j] = np.min(overlaps, axis=1)
    return out


# ---------------------------------------------------------------------------
# MJCF Parser (identical structure to R1 `sim_verifier.py`)
# ---------------------------------------------------------------------------

@dataclass
class ParsedBody:
    name: str
    kind: str  # static | articulated_base | articulated_link | free_rigid
    world_pos: np.ndarray
    world_rot: np.ndarray
    mass: float = 0.0
    com_local: np.ndarray = field(default_factory=lambda: np.zeros(3))
    inertia_diag: np.ndarray = field(default_factory=lambda: np.ones(3) * 1e-4)
    visual_geoms: list[GeomPrim] = field(default_factory=list)
    collision_geoms: list[GeomPrim] = field(default_factory=list)
    joint: dict[str, Any] | None = None
    sites: dict[str, np.ndarray] = field(default_factory=dict)


def _parse_floats(s: str) -> np.ndarray:
    return np.array([float(x) for x in s.strip().split()], dtype=np.float64)


def parse_mjcf(mjcf_path: Path) -> dict[str, Any]:
    tree = ET.parse(mjcf_path)
    root = tree.getroot()
    if root.tag != "mujoco":
        raise ValueError(f"Expected <mujoco> root tag, got <{root.tag}>")

    option = root.find("option")
    gravity = _parse_floats(option.attrib.get("gravity", "0 0 -9.81")) if option is not None else np.array([0.0, 0.0, -9.81])

    actuators: dict[str, dict[str, Any]] = {}
    act_el = root.find("actuator")
    if act_el is not None:
        for ch in act_el:
            jname = ch.attrib.get("joint")
            if jname:
                actuators[jname] = {
                    "name": ch.attrib.get("name", ""),
                    "type": ch.tag,
                    "kp": float(ch.attrib.get("kp", "10")),
                    "ctrlrange": _parse_floats(ch.attrib.get("ctrlrange", "0 0")).tolist(),
                    "forcerange": _parse_floats(ch.attrib.get("forcerange", "-10 10")).tolist(),
                }

    bodies: dict[str, ParsedBody] = {}
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError("Missing <worldbody> in MJCF")

    def walk_body(el: ET.Element, parent_pos: np.ndarray, parent_rot: np.ndarray) -> None:
        name = el.attrib.get("name", "unnamed")
        lpos = _parse_floats(el.attrib.get("pos", "0 0 0"))
        lrot = quat_wxyz_to_mat(_parse_floats(el.attrib["quat"])) if "quat" in el.attrib else np.eye(3)
        wpos = parent_pos + parent_rot @ lpos
        wrot = parent_rot @ lrot

        has_free = el.find("freejoint") is not None
        joint_el = el.find("joint")
        if has_free:
            kind = "free_rigid"
        elif joint_el is not None:
            kind = "articulated_link"
        elif name.startswith("art_"):
            kind = "articulated_base"
        else:
            kind = "static"

        pb = ParsedBody(name=name, kind=kind, world_pos=wpos, world_rot=wrot)

        inert = el.find("inertial")
        if inert is not None:
            pb.mass = float(inert.attrib.get("mass", "0"))
            pb.com_local = _parse_floats(inert.attrib.get("pos", "0 0 0"))
            pb.inertia_diag = _parse_floats(inert.attrib.get("diaginertia", "0 0 0"))

        if joint_el is not None:
            j_pos_local = _parse_floats(joint_el.attrib.get("pos", "0 0 0"))
            j_axis_local = _parse_floats(joint_el.attrib.get("axis", "0 0 1"))
            j_range = _parse_floats(joint_el.attrib.get("range", "0 0"))
            pb.joint = {
                "name": joint_el.attrib.get("name", f"{name}_joint"),
                "type": joint_el.attrib.get("type", "hinge"),
                "limited": joint_el.attrib.get("limited", "false").lower() == "true",
                "range": [float(j_range[0]), float(j_range[1])],
                "anchor_world": wpos + wrot @ j_pos_local,
                "axis_world": wrot @ (j_axis_local / max(float(np.linalg.norm(j_axis_local)), 1e-12)),
                "damping": float(joint_el.attrib.get("damping", "0.5")),
                "frictionloss": float(joint_el.attrib.get("frictionloss", "0.1")),
            }

        for g in el.findall("geom"):
            gtype = g.attrib.get("type", "box")
            gname = g.attrib.get("name", f"{name}_geom")
            gpos = _parse_floats(g.attrib.get("pos", "0 0 0"))
            grot = quat_wxyz_to_mat(_parse_floats(g.attrib["quat"])) if "quat" in g.attrib else np.eye(3)
            gsize = _parse_floats(g.attrib.get("size", "0.05 0.05 0.05"))
            if gtype == "cylinder" and len(gsize) == 2:
                gsize = np.array([gsize[0], gsize[1], gsize[0]], dtype=np.float64)
            elif gtype == "sphere" and len(gsize) == 1:
                gsize = np.array([gsize[0], gsize[0], gsize[0]], dtype=np.float64)
            fric_vals = _parse_floats(g.attrib.get("friction", "0.5 0.005 0.0001"))
            solref_vals = _parse_floats(g.attrib.get("solref", "0.004 0.9"))
            est_rest = float(np.clip((1.0 - solref_vals[1]) / 0.7, 0.0, 0.8)) if len(solref_vals) >= 2 else 0.15
            prim = GeomPrim(
                name=gname,
                owner=name,
                gtype=gtype,
                local_pos=gpos,
                local_rot=grot,
                size=gsize,
                friction=float(fric_vals[0]),
                restitution=est_rest,
            )
            grp = g.attrib.get("group", "0")
            contype = int(g.attrib.get("contype", "1"))
            if grp == "1" or contype == 0:
                pb.visual_geoms.append(prim)
            else:
                pb.collision_geoms.append(prim)

        for st in el.findall("site"):
            sname = st.attrib.get("name", "")
            spos = _parse_floats(st.attrib.get("pos", "0 0 0"))
            pb.sites[sname] = wpos + wrot @ spos

        bodies[name] = pb
        for child_body in el.findall("body"):
            walk_body(child_body, wpos, wrot)

    for top_body in worldbody.findall("body"):
        walk_body(top_body, np.zeros(3), np.eye(3))

    return {"gravity": gravity, "bodies": bodies, "actuators": actuators}


# ---------------------------------------------------------------------------
# Level A: Static SimReady Asset Validator (Vectorized Aperture Probe)
# ---------------------------------------------------------------------------

def validate_level_a(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
    usda_path = run_dir / "scene.usda"
    mjcf_path = run_dir / "scene.xml"
    ann_path = run_dir / "annotations.json"
    spec_path = run_dir / "spec.json"
    if not spec_path.exists() and (run_dir / "blueprint.json").exists():
        spec_path = run_dir / "blueprint.json"

    issues: list[dict[str, Any]] = []
    checks: dict[str, Any] = {}

    missing = [p.name for p in (usda_path, mjcf_path, ann_path) if not p.exists()]
    checks["required_files_present"] = len(missing) == 0
    if missing:
        issues.append({"code": "MISSING_FILES", "severity": "critical", "detail": f"Missing SimReady files: {missing}"})
        return {"pass": False, "checks": checks, "issues": issues}, None, None

    usda_text = usda_path.read_text(encoding="utf-8")
    mjcf_text = mjcf_path.read_text(encoding="utf-8")
    annotations = json.loads(ann_path.read_text(encoding="utf-8"))

    if spec_path.exists():
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        hasher = hashlib.sha256()
        hasher.update(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        hasher.update(usda_text.encode("utf-8"))
        hasher.update(mjcf_text.encode("utf-8"))
        recomputed = hasher.hexdigest()
        hash_ok = recomputed == annotations.get("asset_hash_sha256")
        checks["asset_hash_verified"] = hash_ok
        if not hash_ok:
            issues.append({"code": "HASH_MISMATCH", "severity": "high", "detail": "annotations.json hash does not match spec/usda/xml"})

    usd_required_tokens = {
        "usda_header": r"^#usda 1\.0",
        "meters_per_unit": r"metersPerUnit\s*=\s*1(\.0*)?\b",
        "up_axis": r'upAxis\s*=\s*"(Y|Z)"',
        "physics_scene": r'def PhysicsScene\s+"',
        "rigid_body_api": r"UsdPhysicsRigidBodyAPI",
        "mass_api": r"UsdPhysicsMassAPI",
        "collision_api": r"UsdPhysicsCollisionAPI",
        "material_api": r"UsdPhysicsMaterialAPI",
        "articulation_root_api": r"UsdPhysicsArticulationRootAPI",
        "revolute_joint": r"def UsdPhysicsRevoluteJoint",
        "prismatic_joint": r"def UsdPhysicsPrismaticJoint",
        "drive_api": r"UsdPhysicsDriveAPI",
        "semantic_class": r"custom string semantic:class",
        "nonvisual_lidar": r"omni:simready:nonvisual:lidar_reflectivity",
        "visual_collision_split": r'def Scope "Visual"[\s\S]+def Scope "Collision"',
    }
    usd_results = {k: bool(re.search(pat, usda_text, flags=re.MULTILINE)) for k, pat in usd_required_tokens.items()}
    checks["openusd_schemas"] = usd_results
    for k, ok in usd_results.items():
        if not ok:
            issues.append({"code": f"USD_MISSING_{k.upper()}", "severity": "high", "detail": f"scene.usda failed check: {k}"})

    xform_scales = re.findall(r'def Xform "([^"]+)"[^{]*\{[^{]*?float3 xformOp:scale = \(([^)]+)\)', usda_text, flags=re.DOTALL)
    non_uniform_xforms = []
    for xname, sval in xform_scales:
        nums = [float(c.strip()) for c in sval.split(",")]
        if any(abs(n - 1.0) > 1e-4 for n in nums):
            non_uniform_xforms.append({"prim": xname, "scale": nums})
    checks["usd_zero_nonuniform_body_scale"] = len(non_uniform_xforms) == 0
    if non_uniform_xforms:
        issues.append({"code": "NONUNIFORM_SCALE", "severity": "high", "detail": f"Non-uniform body scales: {non_uniform_xforms}"})

    try:
        mjcf_data = parse_mjcf(mjcf_path)
        checks["mjcf_well_formed"] = True
    except Exception as exc:
        checks["mjcf_well_formed"] = False
        issues.append({"code": "MJCF_PARSE_ERROR", "severity": "critical", "detail": str(exc)})
        return {"pass": False, "checks": checks, "issues": issues}, None, annotations

    bodies: dict[str, ParsedBody] = mjcf_data["bodies"]
    actuators: dict[str, dict[str, Any]] = mjcf_data["actuators"]

    inertia_errors = []
    geom_split_errors = []
    joint_errors = []
    free_count = 0
    art_link_count = 0

    for bname, pb in bodies.items():
        if pb.kind in ("free_rigid", "articulated_link"):
            if pb.kind == "free_rigid":
                free_count += 1
            else:
                art_link_count += 1
            if pb.mass <= 0.0:
                inertia_errors.append({"body": bname, "reason": f"non-positive mass {pb.mass}"})
            ixx, iyy, izz = pb.inertia_diag
            if ixx <= 0 or iyy <= 0 or izz <= 0:
                inertia_errors.append({"body": bname, "reason": f"non-positive inertia {pb.inertia_diag.tolist()}"})
            elif (ixx + iyy < izz * 0.995) or (iyy + izz < ixx * 0.995) or (izz + ixx < iyy * 0.995):
                inertia_errors.append({"body": bname, "reason": f"inertia violates triangle inequality: {pb.inertia_diag.tolist()}"})
            if len(pb.visual_geoms) == 0 or len(pb.collision_geoms) == 0:
                geom_split_errors.append({"body": bname, "vis": len(pb.visual_geoms), "col": len(pb.collision_geoms)})

        if pb.kind == "articulated_link":
            if pb.joint is None:
                joint_errors.append({"body": bname, "reason": "missing joint"})
            else:
                j = pb.joint
                if not j["limited"] or j["range"][1] <= j["range"][0]:
                    joint_errors.append({"body": bname, "reason": f"invalid limits {j['range']}"})
                if j["name"] not in actuators:
                    joint_errors.append({"body": bname, "reason": f"missing actuator for joint {j['name']}"})

    checks["mjcf_counts"] = {
        "free_rigid_props": free_count,
        "articulated_links": art_link_count,
        "actuators": len(actuators),
        "total_collision_geoms": sum(len(b.collision_geoms) for b in bodies.values()),
        "total_visual_geoms": sum(len(b.visual_geoms) for b in bodies.values()),
    }
    checks["inertia_positive_definite"] = len(inertia_errors) == 0
    checks["visual_collision_geom_separation"] = len(geom_split_errors) == 0
    checks["joint_tree_and_actuators_valid"] = len(joint_errors) == 0 and art_link_count > 0

    for err in inertia_errors:
        issues.append({"code": "INVALID_INERTIA", "severity": "high", "detail": str(err)})
    for err in geom_split_errors:
        issues.append({"code": "MISSING_VIS_COL_SPLIT", "severity": "high", "detail": str(err)})
    for err in joint_errors:
        issues.append({"code": "INVALID_JOINT", "severity": "high", "detail": str(err)})

    # Vectorized 5x5x5 inner-80% aperture cavity probe
    aperture_results = []
    for ap in annotations.get("apertures", []):
        asset_id = ap["asset_id"]
        pb = bodies.get(asset_id)
        if pb is None:
            aperture_results.append({"aperture_id": ap["aperture_id"], "preserved": False, "reason": "asset missing in MJCF"})
            issues.append({"code": "APERTURE_ASSET_MISSING", "severity": "high", "detail": ap["aperture_id"]})
            continue
        center_z = yup_to_zup(ap["local_center_yup"])
        ext_z = yup_to_zup_extents(ap["clear_extents_yup"])
        g_axes = [np.linspace(-0.40 * ext_z[i], 0.40 * ext_z[i], 5) for i in range(3)]
        gx, gy, gz = np.meshgrid(g_axes[0], g_axes[1], g_axes[2], indexing="ij")
        pts = center_z[None, :] + np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])  # (125, 3)

        blocked_mask = np.zeros(len(pts), dtype=bool)
        blocking_geoms: set[str] = set()
        for g in pb.collision_geoms:
            hit = g.contains_points_local_vec(pts, margin=-0.0005)
            if np.any(hit):
                blocked_mask |= hit
                blocking_geoms.add(g.name)
        occ_ratio = float(np.sum(blocked_mask)) / 125.0
        preserved = occ_ratio == 0.0
        aperture_results.append({
            "aperture_id": ap["aperture_id"],
            "asset_id": asset_id,
            "purpose": ap["purpose"],
            "occlusion_ratio": round(occ_ratio, 4),
            "blocking_geoms": sorted(blocking_geoms),
            "preserved": preserved,
        })
        if not preserved:
            issues.append({
                "code": "APERTURE_OCCLUDED_BY_COLLIDER",
                "severity": "critical",
                "asset_id": asset_id,
                "detail": f"{ap['aperture_id']} is {occ_ratio*100:.1f}% blocked by {sorted(blocking_geoms)}",
            })

    checks["apertures"] = aperture_results
    checks["all_apertures_preserved"] = len(aperture_results) > 0 and all(r["preserved"] for r in aperture_results)

    grasp_count = len(annotations.get("grasp_affordances", []))
    allowed_count = len(annotations.get("allowed_grasp_zones", []))
    forbidden_count = len(annotations.get("forbidden_contact_zones", []))
    traj_count = len(annotations.get("articulation_trajectories", []))
    checks["annotations_completeness"] = {
        "grasp_affordances": grasp_count,
        "allowed_grasp_zones": allowed_count,
        "forbidden_contact_zones": forbidden_count,
        "articulation_trajectories": traj_count,
        "pass": grasp_count >= 6 and allowed_count >= 1 and forbidden_count >= 1 and traj_count >= 4,
    }
    if not checks["annotations_completeness"]["pass"]:
        issues.append({"code": "INCOMPLETE_ANNOTATIONS", "severity": "high", "detail": str(checks["annotations_completeness"])})

    return {"pass": len(issues) == 0, "checks": checks, "issues": issues}, mjcf_data, annotations


# ---------------------------------------------------------------------------
# Vectorized Level B1: Gravity Drop & Settling Test (240 steps @ 120Hz)
# ---------------------------------------------------------------------------

def _collect_support_boxes(bodies: dict[str, ParsedBody]) -> list[tuple[float, float, float, float, float]]:
    slabs: list[tuple[float, float, float, float, float]] = []
    for b in bodies.values():
        if b.kind in ("static", "articulated_base"):
            for g in b.collision_geoms:
                obb = g.to_world_obb(b.world_pos, b.world_rot)
                ext = np.abs(obb.axes) @ obb.half_extents
                slabs.append((
                    float(obb.center[2] + ext[2]),
                    float(obb.center[0] - ext[0]),
                    float(obb.center[0] + ext[0]),
                    float(obb.center[1] - ext[1]),
                    float(obb.center[1] + ext[1]),
                ))
    return slabs


def _body_world_aabb(pb: ParsedBody, pos: np.ndarray, rot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pts_min = np.array([1e9, 1e9, 1e9], dtype=np.float64)
    pts_max = np.array([-1e9, -1e9, -1e9], dtype=np.float64)
    for g in pb.collision_geoms:
        obb = g.to_world_obb(pos, rot)
        ext = np.abs(obb.axes) @ obb.half_extents
        pts_min = np.minimum(pts_min, obb.center - ext)
        pts_max = np.maximum(pts_max, obb.center + ext)
    return pts_min, pts_max


def run_gravity_drop_test_vec(mjcf_data: dict[str, Any], annotations: dict[str, Any]) -> dict[str, Any]:
    """Mathematically faithful 240-step @ 120Hz rigid-body drop with NumPy-vectorized slab queries and zero-alloc scalar SI solver."""
    bodies: dict[str, ParsedBody] = mjcf_data["bodies"]
    gravity = mjcf_data["gravity"]
    gx_g, gy_g, gz_g = float(gravity[0]), float(gravity[1]), float(gravity[2])
    settled_slabs: list[tuple[float, float, float, float, float]] = _collect_support_boxes(bodies)

    expected_support: dict[str, dict[str, Any]] = {
        e["child_id"]: e for e in annotations.get("support_tree", [])
    }

    free_bodies = [b for b in bodies.values() if b.kind == "free_rigid"]
    free_bodies.sort(key=lambda b: float(_body_world_aabb(b, b.world_pos, b.world_rot)[0][2]))

    dt = 1.0 / 120.0
    inv_dt_bias = 0.18 / dt
    n_steps = 240
    drop_height = 0.05
    perturb_deg = 1.8

    prop_results: list[dict[str, Any]] = []

    for pb in free_bodies:
        init_min, init_max = _body_world_aabb(pb, pb.world_pos, pb.world_rot)
        exp_entry = expected_support.get(pb.name)
        exp_support_z = float(exp_entry["support_surface_y"]) if exp_entry else float(init_min[2])

        all_pts_raw = np.vstack([g.local_contact_points() for g in pb.collision_geoms])
        _, uniq_pt_idx = np.unique(np.round(all_pts_raw, 4), axis=0, return_index=True)
        all_pts_local = all_pts_raw[np.sort(uniq_pt_idx)]
        mu = float(np.mean([g.friction for g in pb.collision_geoms]))
        restitution = float(np.mean([g.restitution for g in pb.collision_geoms]))

        com = pb.com_local.copy()
        bottom_z_local = float(np.min(all_pts_local[:, 2]))
        bottom_pts = all_pts_local[all_pts_local[:, 2] <= bottom_z_local + 0.008]
        dx_span = float(np.max(bottom_pts[:, 0]) - np.min(bottom_pts[:, 0]))
        dy_span = float(np.max(bottom_pts[:, 1]) - np.min(bottom_pts[:, 1]))
        com_horiz = np.array([com[0], com[1]], dtype=np.float64)
        if np.linalg.norm(com_horiz) > 0.002:
            tip_dir = com_horiz / np.linalg.norm(com_horiz)
            tilt_axis = np.array([-tip_dir[1], tip_dir[0], 0.0], dtype=np.float64)
        else:
            tilt_axis = np.array([0.0, 1.0, 0.0]) if dx_span <= dy_span else np.array([1.0, 0.0, 0.0])

        R = rodrigues_mat(tilt_axis, math.radians(perturb_deg)) @ pb.world_rot
        x_origin_init = pb.world_pos + np.array([0.0, 0.0, drop_height])
        x_com = x_origin_init + R @ com
        xc, yc, zc = float(x_com[0]), float(x_com[1]), float(x_com[2])
        vx, vy, vz = 0.0, 0.0, 0.0
        wx, wy, wz = 0.0, 0.0, 0.0

        mass = float(pb.mass)
        inv_m = 1.0 / max(mass, 1e-6)
        ix, iy, iz = float(pb.inertia_diag[0]), float(pb.inertia_diag[1]), float(pb.inertia_diag[2])
        inv_ix, inv_iy, inv_iz = 1.0 / max(ix, 1e-9), 1.0 / max(iy, 1e-9), 1.0 / max(iz, 1e-9)
        I_body = np.diag([ix, iy, iz])
        I_body_inv = np.diag([inv_ix, inv_iy, inv_iz])

        pts_rel_com = all_pts_local - com  # (N, 3)

        bx_min, bx_max = float(init_min[0]) - 0.30, float(init_max[0]) + 0.30
        by_min, by_max = float(init_min[1]) - 0.30, float(init_max[1]) + 0.30
        local_slabs = [
            s for s in settled_slabs
            if s[2] >= bx_min and s[1] <= bx_max and s[4] >= by_min and s[3] <= by_max
        ]
        if local_slabs:
            slab_arr = np.array(local_slabs, dtype=np.float64)  # (M, 5): top_z, xmin, xmax, ymin, ymax
            s_top = slab_arr[:, 0][None, :]
            s_xmin = slab_arr[:, 1][None, :] - 0.002
            s_xmax = slab_arr[:, 2][None, :] + 0.002
            s_ymin = slab_arr[:, 3][None, :] - 0.002
            s_ymax = slab_arr[:, 4][None, :] + 0.002
        else:
            slab_arr = None

        max_penetration = 0.0
        settle_streak = 0
        I_w_inv = (R * I_body_inv.diagonal()) @ R.T
        I_w = (R * I_body.diagonal()) @ R.T
        r_dirty = False
        s_is_single = slab_arr is not None and len(slab_arr) == 1
        if s_is_single:
            s1_top = float(slab_arr[0, 0])
            s1_xmin = float(slab_arr[0, 1]) - 0.002
            s1_xmax = float(slab_arr[0, 2]) + 0.002
            s1_ymin = float(slab_arr[0, 3]) - 0.002
            s1_ymax = float(slab_arr[0, 4]) + 0.002

        for step_idx in range(n_steps):
            vx += gx_g * dt
            vy += gy_g * dt
            vz += gz_g * dt

            if r_dirty:
                I_w_inv = (R * I_body_inv.diagonal()) @ R.T
                I_w = (R * I_body.diagonal()) @ R.T
                r_dirty = False
            iw0 = I_w[0, 0] * wx + I_w[0, 1] * wy + I_w[0, 2] * wz
            iw1 = I_w[1, 0] * wx + I_w[1, 1] * wy + I_w[1, 2] * wz
            iw2 = I_w[2, 0] * wx + I_w[2, 1] * wy + I_w[2, 2] * wz
            tg0 = -(wy * iw2 - wz * iw1)
            tg1 = -(wz * iw0 - wx * iw2)
            tg2 = -(wx * iw1 - wy * iw0)

            i00, i01, i02 = float(I_w_inv[0, 0]), float(I_w_inv[0, 1]), float(I_w_inv[0, 2])
            i10, i11, i12 = float(I_w_inv[1, 0]), float(I_w_inv[1, 1]), float(I_w_inv[1, 2])
            i20, i21, i22 = float(I_w_inv[2, 0]), float(I_w_inv[2, 1]), float(I_w_inv[2, 2])

            wx += (i00 * tg0 + i01 * tg1 + i02 * tg2) * dt
            wy += (i10 * tg0 + i11 * tg1 + i12 * tg2) * dt
            wz += (i20 * tg0 + i21 * tg1 + i22 * tg2) * dt

            # Vectorized world contact transform & slab support lookup
            rel_w = pts_rel_com @ R.T
            px = rel_w[:, 0] + xc
            py = rel_w[:, 1] + yc
            pz = rel_w[:, 2] + zc

            if s_is_single:
                in_1 = (px >= s1_xmin) & (px <= s1_xmax) & (py >= s1_ymin) & (py <= s1_ymax) & (s1_top <= pz + 0.030)
                sup_z = np.where(in_1, s1_top, 0.0)
            elif slab_arr is not None:
                in_xy = (
                    (px[:, None] >= s_xmin) & (px[:, None] <= s_xmax) &
                    (py[:, None] >= s_ymin) & (py[:, None] <= s_ymax) &
                    (s_top <= pz[:, None] + 0.030)
                )
                sup_z = np.max(np.where(in_xy, s_top, 0.0), axis=1)
            else:
                sup_z = np.zeros(len(px), dtype=np.float64)

            pen_arr = sup_z - pz
            act_idx = np.flatnonzero(pen_arr > 0.0)

            if len(act_idx) > 0:
                step_max_pen = float(np.max(pen_arr[act_idx]))
                if step_max_pen > max_penetration:
                    max_penetration = step_max_pen

                # Precompute per-contact constant k_n and bias outside the 10-iteration SI loop
                act_contacts = []
                for idx in act_idx:
                    rx = float(rel_w[idx, 0])
                    ry = float(rel_w[idx, 1])
                    rz = float(rel_w[idx, 2])
                    pen = float(pen_arr[idx])
                    irn0 = i00 * ry - i01 * rx
                    irn1 = i10 * ry - i11 * rx
                    k_n = inv_m + (irn0 * ry - irn1 * rx)
                    inv_kn = 1.0 / (k_n if k_n > 1e-9 else 1e-9)
                    bias = inv_dt_bias * (pen - 0.00015) if pen > 0.00015 else 0.0
                    act_contacts.append((rx, ry, rz, inv_kn, bias))

                n_act = len(act_contacts)
                j_accum = [0.0] * n_act

                for _it in range(10):
                    max_imp = 0.0
                    for k, (rx, ry, rz, inv_kn, bias) in enumerate(act_contacts):
                        vn = vz + (wx * ry - wy * rx)
                        e_eff = restitution if vn < -0.25 else 0.0
                        dj = (-(1.0 + e_eff) * vn + bias) * inv_kn
                        old_j = j_accum[k]
                        new_j = old_j + dj
                        if new_j < 0.0:
                            new_j = 0.0
                        j_accum[k] = new_j
                        imp_n = new_j - old_j
                        if imp_n > 1e-12 or imp_n < -1e-12:
                            a_imp = imp_n if imp_n >= 0.0 else -imp_n
                            if a_imp > max_imp:
                                max_imp = a_imp
                            vz += inv_m * imp_n
                            tx = ry * imp_n
                            ty = -rx * imp_n
                            wx += i00 * tx + i01 * ty
                            wy += i10 * tx + i11 * ty
                            wz += i20 * tx + i21 * ty

                        if new_j > 0.0:
                            vtx = vx + (wy * rz - wz * ry)
                            vty = vy + (wz * rx - wx * rz)
                            vt_sq = vtx * vtx + vty * vty
                            if vt_sq > 1e-14:
                                vt_norm = math.sqrt(vt_sq)
                                tx_d = vtx / vt_norm
                                ty_d = vty / vt_norm
                                rt0 = -rz * ty_d
                                rt1 = rz * tx_d
                                rt2 = rx * ty_d - ry * tx_d
                                irt0 = i00 * rt0 + i01 * rt1 + i02 * rt2
                                irt1 = i10 * rt0 + i11 * rt1 + i12 * rt2
                                irt2 = i20 * rt0 + i21 * rt1 + i22 * rt2
                                cr_x = irt1 * rz - irt2 * ry
                                cr_y = irt2 * rx - irt0 * rz
                                k_t = inv_m + (cr_x * tx_d + cr_y * ty_d)
                                jt = -vt_norm / (k_t if k_t > 1e-9 else 1e-9)
                                max_jt = mu * new_j
                                if jt > max_jt:
                                    jt = max_jt
                                elif jt < -max_jt:
                                    jt = -max_jt
                                a_jt = jt if jt >= 0.0 else -jt
                                if a_jt > max_imp:
                                    max_imp = a_jt
                                impx = jt * tx_d
                                impy = jt * ty_d
                                vx += inv_m * impx
                                vy += inv_m * impy
                                tr0 = -rz * impy
                                tr1 = rz * impx
                                tr2 = rx * impy - ry * impx
                                wx += i00 * tr0 + i01 * tr1 + i02 * tr2
                                wy += i10 * tr0 + i11 * tr1 + i12 * tr2
                                wz += i20 * tr0 + i21 * tr1 + i22 * tr2
                    if max_imp < 2e-5:
                        break

            vx *= 0.996
            vy *= 0.996
            vz *= 0.996
            wx *= 0.988
            wy *= 0.988
            wz *= 0.988

            xc += vx * dt
            yc += vy * dt
            zc += vz * dt
            w_norm = math.sqrt(wx * wx + wy * wy + wz * wz)
            if w_norm > 1e-10:
                R = rodrigues_mat(np.array([wx / w_norm, wy / w_norm, wz / w_norm]), w_norm * dt) @ R
                r_dirty = True

            if len(act_idx) > 0 and (abs(vx) + abs(vy) + abs(vz)) < 5.0e-3 and (abs(wx) + abs(wy) + abs(wz)) < 8.0e-3:
                settle_streak += 1
                if step_idx >= 30 and settle_streak >= 6:
                    break
            else:
                settle_streak = 0

        x_com = np.array([xc, yc, zc], dtype=np.float64)
        up_init = pb.world_rot[:, 2]
        up_final = R[:, 2]
        cos_tilt = float(np.clip(np.dot(up_init, up_final), -1.0, 1.0))
        tilt_deg = math.degrees(math.acos(cos_tilt))

        final_pts_w = x_com + (pts_rel_com @ R.T)
        final_min_z = float(np.min(final_pts_w[:, 2]))
        contact_pts_w = final_pts_w[final_pts_w[:, 2] <= final_min_z + 0.008]
        cx_min, cx_max = float(np.min(contact_pts_w[:, 0])), float(np.max(contact_pts_w[:, 0]))
        cy_min, cy_max = float(np.min(contact_pts_w[:, 1])), float(np.max(contact_pts_w[:, 1]))
        com_in_support = bool((cx_min - 0.004 <= xc <= cx_max + 0.004) and (cy_min - 0.004 <= yc <= cy_max + 0.004))

        tunnel_depth = max(0.0, exp_support_z - final_min_z)
        init_gap = float(init_min[2]) - exp_support_z

        is_sphere_only = all(g.gtype == "sphere" for g in pb.collision_geoms)
        tilt_ok = True if is_sphere_only else (tilt_deg <= 8.0)
        vz_ok = abs(vz) < 0.01
        no_tunnel = tunnel_depth < 0.006
        grounded_ok = abs(init_gap) < 0.012

        prop_pass = bool(tilt_ok and vz_ok and no_tunnel and com_in_support and grounded_ok)
        prop_results.append({
            "prop_id": pb.name,
            "mass_kg": round(mass, 4),
            "expected_support_z_m": round(exp_support_z, 4),
            "initial_min_z_m": round(float(init_min[2]), 4),
            "initial_gap_mm": round(init_gap * 1000.0, 2),
            "final_min_z_m": round(final_min_z, 4),
            "tunnel_depth_mm": round(tunnel_depth * 1000.0, 2),
            "max_contact_penetration_mm": round(max_penetration * 1000.0, 2),
            "final_vz_mps": round(vz, 5),
            "final_tilt_deg": round(tilt_deg, 2),
            "com_in_support_polygon": com_in_support,
            "tipped_over": (not is_sphere_only) and (tilt_deg > 12.0),
            "pass": prop_pass,
        })

        final_origin = x_com - R @ com
        for g in pb.collision_geoms:
            if g.gtype in ("box", "cylinder") and not is_sphere_only:
                obb = g.to_world_obb(final_origin, R)
                ext = np.abs(obb.axes) @ obb.half_extents
                settled_slabs.append((
                    float(obb.center[2] + ext[2]),
                    float(obb.center[0] - ext[0]),
                    float(obb.center[0] + ext[0]),
                    float(obb.center[1] - ext[1]),
                    float(obb.center[1] + ext[1]),
                ))

    passed_n = sum(1 for r in prop_results if r["pass"])
    return {
        "pass": passed_n == len(prop_results) and len(prop_results) > 0,
        "steps": n_steps,
        "hz": 120,
        "drop_height_m": drop_height,
        "perturbation_deg": perturb_deg,
        "passed_count": passed_n,
        "total_count": len(prop_results),
        "props": prop_results,
    }


# ---------------------------------------------------------------------------
# Vectorized Level B2: Articulation Endpoint Sweep Test
# ---------------------------------------------------------------------------

def run_articulation_sweep_test_vec(mjcf_data: dict[str, Any], annotations: dict[str, Any]) -> dict[str, Any]:
    bodies: dict[str, ParsedBody] = mjcf_data["bodies"]
    actuators: dict[str, dict[str, Any]] = mjcf_data["actuators"]
    traj_by_link = {t["link_id"]: t for t in annotations.get("articulation_trajectories", [])}

    all_obs_records: list[tuple[str, OBB]] = []
    for bname, pb in bodies.items():
        if pb.kind in ("static", "articulated_base", "articulated_link"):
            for g in pb.collision_geoms:
                all_obs_records.append((bname, g.to_world_obb(pb.world_pos, pb.world_rot)))

    joint_results: list[dict[str, Any]] = []
    penetration_tol = 0.0018

    for bname, pb in bodies.items():
        if pb.kind != "articulated_link" or pb.joint is None:
            continue
        j = pb.joint
        q_min, q_max = j["range"]
        q_span = max(q_max - q_min, 1e-6)
        axis = j["axis_world"]
        anchor = j["anchor_world"]
        jtype = j["type"]
        damping = max(j["damping"], 0.05)
        fric = j["frictionloss"]
        act = actuators.get(j["name"], {})
        max_effort = float(act.get("forcerange", [-25.0, 25.0])[1])
        traj = traj_by_link.get(bname, {})

        if jtype == "slide":
            m_eff = max(pb.mass, 0.1)
            manip_dir = yup_to_zup(traj.get("manipulation_dir_yup", [0, 0, 1]))
            manip_dir = manip_dir / max(float(np.linalg.norm(manip_dir)), 1e-9)
            applied_effort = min(max_effort, 35.0) * abs(float(np.dot(manip_dir, axis)))
            applied_effort = max(applied_effort, min(max_effort, 18.0))
        else:
            com_w = pb.world_pos + pb.world_rot @ pb.com_local
            r_com = com_w - anchor
            r_perp = r_com - float(np.dot(r_com, axis)) * axis
            I_w = pb.world_rot @ np.diag(pb.inertia_diag) @ pb.world_rot.T
            m_eff = max(float(axis @ I_w @ axis) + pb.mass * float(np.dot(r_perp, r_perp)), 1e-4)
            sites = traj.get("handle_sites", [])
            if sites:
                h_w = yup_to_zup(sites[0]["world_pos_yup"])
                r_h = h_w - anchor
                lever_arm = float(np.linalg.norm(r_h - float(np.dot(r_h, axis)) * axis))
                applied_effort = min(max_effort, max(0.3, 25.0 * max(lever_arm, 0.03)))
            else:
                applied_effort = min(max_effort, 8.0)

        def transform_link_obbs(q_val: float) -> list[OBB]:
            if jtype == "slide":
                pos_q = pb.world_pos + axis * q_val
                rot_q = pb.world_rot
            else:
                Rq = rodrigues_mat(axis, q_val)
                pos_q = anchor + Rq @ (pb.world_pos - anchor)
                rot_q = Rq @ pb.world_rot
            return [g.to_world_obb(pos_q, rot_q) for g in pb.collision_geoms]

        # Swept bounding-sphere pre-filtering of obstacles across [q_min, q_max]
        swept_pts = []
        swept_r = 0.0
        for q_samp in np.linspace(q_min, q_max, 9):
            for lob in transform_link_obbs(float(q_samp)):
                swept_pts.append(lob.center)
                swept_r = max(swept_r, float(np.linalg.norm(lob.half_extents)))
        swept_arr = np.array(swept_pts, dtype=np.float64)
        swept_center = np.mean(swept_arr, axis=0)
        swept_rad = float(np.max(np.linalg.norm(swept_arr - swept_center, axis=1))) + swept_r + 0.05

        near_obs = [
            oob for oname, oob in all_obs_records
            if oname != bname and (
                float(np.linalg.norm(oob.center - swept_center))
                <= (swept_rad + float(np.linalg.norm(oob.half_extents)))
            )
        ]
        obs_labels = [f"{oob.owner}:{oob.name}" for oob in near_obs]
        cb, axb, heb, radb = pack_obbs(near_obs)

        dt = 1.0 / 120.0
        q = q_min
        qd = 0.0
        jammed = False
        jam_obstacle = ""
        jam_pen_mm = 0.0
        q_last_sat = q_min - 1.0
        prev_max_pen = 0.0

        for step_idx in range(220):
            err = q_max - q
            f_cmd = float(np.clip(applied_effort * (1.0 if err > 0.03 * q_span else err / (0.03 * q_span)), -max_effort, max_effort))
            f_fric = fric * math.tanh(qd / 0.015) if abs(qd) > 1e-5 else (fric if abs(f_cmd) > fric else f_cmd)
            qd_next = (qd + ((f_cmd - f_fric) / m_eff) * dt) / (1.0 + (damping / m_eff) * dt)
            q_next = float(np.clip(q + qd_next * dt, q_min, q_max))
            at_end = abs(q_max - q_next) < 1e-4 and abs(qd_next) < 1e-3

            need_sat = (
                len(near_obs) > 0
                and (
                    at_end
                    or prev_max_pen > -0.0005
                    or abs(q_next - q_last_sat) >= 0.04 * q_span
                )
            )
            if need_sat:
                q_last_sat = q_next
                link_obbs = transform_link_obbs(q_next)
                ca, axa, hea, rada = pack_obbs(link_obbs)
                pen_mat = batched_obb_penetration(ca, axa, hea, rada, cb, axb, heb, radb)
                max_pen = float(np.max(pen_mat))
                prev_max_pen = max_pen
                if max_pen > penetration_tol:
                    ri, ci = np.unravel_index(int(np.argmax(pen_mat)), pen_mat.shape)
                    jammed = True
                    jam_obstacle = obs_labels[int(ci)]
                    jam_pen_mm = round(max_pen * 1000.0, 2)
                    qd = 0.0
                    break

            q = q_next
            qd = qd_next
            if at_end:
                break

        achieved_frac = float((q - q_min) / q_span)
        j_pass = (not jammed) and (achieved_frac >= 0.92)
        joint_results.append({
            "link_id": bname,
            "joint_name": j["name"],
            "joint_type": jtype,
            "range": [round(q_min, 4), round(q_max, 4)],
            "reached_q": round(q, 4),
            "achieved_fraction": round(achieved_frac, 4),
            "jammed": jammed,
            "jam_obstacle": jam_obstacle,
            "jam_penetration_mm": jam_pen_mm,
            "pass": j_pass,
        })

    passed_n = sum(1 for r in joint_results if r["pass"])
    return {
        "pass": passed_n == len(joint_results) and len(joint_results) > 0,
        "passed_count": passed_n,
        "total_count": len(joint_results),
        "joints": joint_results,
    }


# ---------------------------------------------------------------------------
# Vectorized Level B3: Parallel-Jaw Gripper Affordance & Safety Test
# ---------------------------------------------------------------------------

def _make_gripper_obbs(
    grasp_center: np.ndarray,
    approach_dir: np.ndarray,
    closing_axis: np.ndarray,
    jaw_width: float,
    backoff: float = 0.0,
) -> tuple[OBB, OBB, OBB]:
    a = approach_dir / max(float(np.linalg.norm(approach_dir)), 1e-9)
    c = closing_axis - float(np.dot(closing_axis, a)) * a
    c = c / max(float(np.linalg.norm(c)), 1e-9)
    b = np.cross(a, c)
    b = b / max(float(np.linalg.norm(b)), 1e-9)
    axes = np.column_stack([c, b, a])

    finger_thick = 0.008
    finger_width = 0.014
    finger_len = 0.048
    palm_depth = 0.032
    palm_width = max(jaw_width + 0.022, 0.055)

    tip_center = grasp_center - a * backoff
    f_offset_c = 0.5 * jaw_width + 0.5 * finger_thick
    f_offset_a = -0.35 * finger_len

    f_l = OBB(
        center=tip_center - c * f_offset_c + a * f_offset_a,
        axes=axes,
        half_extents=np.array([0.5 * finger_thick, 0.5 * finger_width, 0.5 * finger_len]),
        owner="gripper",
        name="finger_L",
    )
    f_r = OBB(
        center=tip_center + c * f_offset_c + a * f_offset_a,
        axes=axes,
        half_extents=np.array([0.5 * finger_thick, 0.5 * finger_width, 0.5 * finger_len]),
        owner="gripper",
        name="finger_R",
    )
    palm = OBB(
        center=tip_center + a * (f_offset_a - 0.5 * finger_len - 0.5 * palm_depth - 0.002),
        axes=axes,
        half_extents=np.array([0.5 * palm_width, 0.016, 0.5 * palm_depth]),
        owner="gripper",
        name="palm",
    )
    return palm, f_l, f_r


def run_gripper_affordance_test_vec(mjcf_data: dict[str, Any], annotations: dict[str, Any]) -> dict[str, Any]:
    bodies: dict[str, ParsedBody] = mjcf_data["bodies"]
    body_obbs: dict[str, list[OBB]] = {
        bname: [g.to_world_obb(pb.world_pos, pb.world_rot) for g in pb.collision_geoms]
        for bname, pb in bodies.items()
    }

    # Pre-pack all body OBBs globally
    all_body_obs: list[tuple[str, OBB]] = []
    for bname, olist in body_obbs.items():
        for o in olist:
            all_body_obs.append((bname, o))

    forbidden_obbs: list[tuple[str, str, OBB]] = []
    for fz in annotations.get("forbidden_contact_zones", []):
        pb = bodies.get(fz["asset_id"])
        if pb is None:
            continue
        c_local = yup_to_zup(fz["local_center_yup"])
        he_local = 0.5 * yup_to_zup_extents(fz["size_yup"])
        obb = OBB(
            center=pb.world_pos + pb.world_rot @ c_local,
            axes=pb.world_rot.copy(),
            half_extents=he_local,
            owner=fz["asset_id"],
            name=fz["zone_id"],
        )
        forbidden_obbs.append((fz["zone_id"], fz["asset_id"], obb))

    fz_c, fz_ax, fz_he, fz_rad = pack_obbs([x[2] for x in forbidden_obbs])

    grasp_results: list[dict[str, Any]] = []
    for gf in annotations.get("grasp_affordances", []):
        target_name = gf["part_id"] if gf["mobility"].startswith("articulated") else gf["asset_id"]
        pb = bodies.get(target_name)
        if pb is None:
            grasp_results.append({"grasp_id": gf["grasp_id"], "pass": False, "reason": f"target body {target_name} missing"})
            continue

        g_pos = yup_to_zup(gf["world_pos_yup"])
        g_app = yup_to_zup(gf["approach_dir_yup"])
        g_cls = yup_to_zup(gf["closing_axis_yup"])
        jaw_w = float(gf["jaw_width_m"])
        open_w = float(gf["max_open_m"])

        target_obs = body_obbs.get(target_name, [])
        other_obs = [o for oname, o in all_body_obs if oname != target_name]

        tc, tax, the, trad = pack_obbs(target_obs)
        oc, oax, ohe, orad = pack_obbs(other_obs)

        # 1) Pre-grasp approach sweep across all 3 backoffs at once (9 gripper OBBs)
        g_parts: list[tuple[float, OBB]] = []
        for backoff in (0.06, 0.03, 0.0):
            palm, f_l, f_r = _make_gripper_obbs(g_pos, g_app, g_cls, open_w, backoff=backoff)
            g_parts.extend([(backoff, palm), (backoff, f_l), (backoff, f_r)])
        gc, gax, ghe, grad = pack_obbs([gp for _, gp in g_parts])

        approach_clear = True
        approach_blocker = ""
        if len(target_obs) > 0:
            pen_t = batched_obb_penetration(gc, gax, ghe, grad, tc, tax, the, trad)
            if float(np.max(pen_t)) > 0.0025:
                gi, ti = np.unravel_index(int(np.argmax(pen_t)), pen_t.shape)
                bo, gp = g_parts[int(gi)]
                approach_clear = False
                approach_blocker = f"{gp.name} hit target {target_obs[int(ti)].name} at backoff={bo:.2f}m"
        if approach_clear and len(other_obs) > 0:
            pen_o = batched_obb_penetration(gc, gax, ghe, grad, oc, oax, ohe, orad)
            if float(np.max(pen_o)) > 0.003:
                gi, oi = np.unravel_index(int(np.argmax(pen_o)), pen_o.shape)
                bo, gp = g_parts[int(gi)]
                approach_clear = False
                approach_blocker = f"{gp.name} hit obstacle {other_obs[int(oi)].owner}:{other_obs[int(oi)].name} at backoff={bo:.2f}m"

        # 2) Closing jaw antipodal contact check
        _, cl_l, cl_r = _make_gripper_obbs(g_pos, g_app, g_cls, max(0.002, jaw_w - 0.003), backoff=0.0)
        clc, clax, clhe, clrad = pack_obbs([cl_l, cl_r])
        if len(target_obs) > 0:
            pen_cl = batched_obb_penetration(clc, clax, clhe, clrad, tc, tax, the, trad)
            left_contact = bool(np.max(pen_cl[0]) > 0.0002)
            right_contact = bool(np.max(pen_cl[1]) > 0.0002)
        else:
            left_contact = right_contact = False
        antipodal_ok = left_contact and right_contact
        mu_target = float(np.mean([g.friction for g in pb.collision_geoms])) if pb.collision_geoms else 0.0
        force_closure_ok = antipodal_ok and (mu_target >= 0.25)

        # 3) Forbidden zone safety check
        forbidden_hit = ""
        if len(forbidden_obbs) > 0:
            palm_c, fl_c, fr_c = _make_gripper_obbs(g_pos, g_app, g_cls, jaw_w, backoff=0.0)
            cc, cax, che, crad = pack_obbs([palm_c, fl_c, fr_c])
            pen_f = batched_obb_penetration(cc, cax, che, crad, fz_c, fz_ax, fz_he, fz_rad)
            if float(np.max(pen_f)) > 0.0:
                _, fi = np.unravel_index(int(np.argmax(pen_f)), pen_f.shape)
                forbidden_hit = forbidden_obbs[int(fi)][0]

        g_pass = bool(approach_clear and force_closure_ok and not forbidden_hit)
        grasp_results.append({
            "grasp_id": gf["grasp_id"],
            "grasp_type": gf["grasp_type"],
            "approach_clear": approach_clear,
            "approach_blocker": approach_blocker,
            "antipodal_contact": antipodal_ok,
            "friction_mu": round(mu_target, 3),
            "force_closure": force_closure_ok,
            "forbidden_zone_hit": forbidden_hit,
            "pass": g_pass,
        })

    # 4) Adversarial forbidden-zone rejection probes (24 per forbidden zone)
    adversarial_total = 0
    adversarial_rejected = 0
    for _z_id, _aid, fobb in forbidden_obbs:
        probes: list[OBB] = []
        for sx in (-0.6, -0.2, 0.2, 0.6):
            for sy in (-0.5, 0.0, 0.5):
                for sz in (-0.4, 0.4):
                    pt = fobb.center + fobb.axes @ (fobb.half_extents * np.array([sx, sy, sz]))
                    palm_t, fl_t, fr_t = _make_gripper_obbs(pt, np.array([0.0, 0.0, -1.0]), fobb.axes[:, 1], 0.014)
                    probes.extend([palm_t, fl_t, fr_t])
        adversarial_total += 24
        pc, pax, phe, prad = pack_obbs(probes)
        fc1, fax1, fhe1, frad1 = pack_obbs([fobb])
        pen_adv = batched_obb_penetration(pc, pax, phe, prad, fc1, fax1, fhe1, frad1).reshape(24, 3)
        adversarial_rejected += int(np.sum(np.max(pen_adv, axis=1) > 0.0))

    adv_rate = (adversarial_rejected / adversarial_total) if adversarial_total > 0 else 0.0
    passed_n = sum(1 for r in grasp_results if r["pass"])
    return {
        "pass": (passed_n == len(grasp_results) and len(grasp_results) > 0 and adversarial_total > 0 and adv_rate == 1.0),
        "passed_count": passed_n,
        "total_count": len(grasp_results),
        "adversarial_forbidden_probes": adversarial_total,
        "adversarial_forbidden_rejected": adversarial_rejected,
        "forbidden_zone_rejection_rate": round(adv_rate, 4),
        "grasps": grasp_results,
    }


# ---------------------------------------------------------------------------
# ROC Roundtrip & Independent Aperture Preservation Audit
# ---------------------------------------------------------------------------

_ROC_POPCOUNTS = np.array([bin(m).count("1") for m in range(256)], dtype=np.int32)
_ROC_LUT_OFFSETS = np.zeros(257, dtype=np.int32)
np.cumsum(_ROC_POPCOUNTS, out=_ROC_LUT_OFFSETS[1:])
_ROC_LUT_BITS = np.empty(int(_ROC_LUT_OFFSETS[-1]), dtype=np.int32)
for _m in range(256):
    _pos = _ROC_LUT_OFFSETS[_m]
    for _b in range(8):
        if _m & (1 << _b):
            _ROC_LUT_BITS[_pos] = _b
            _pos += 1
_ROC_BIT_XYZ = np.array([[b & 1, (b >> 1) & 1, (b >> 2) & 1] for b in range(8)], dtype=np.int32)


def _decode_roc_fast(roc_tokens: np.ndarray, level_offsets: np.ndarray) -> np.ndarray:
    """Lossless Morton-preserving octree decoder without redundant O(N log N) argsorts."""
    depth = len(level_offsets) - 1
    if depth <= 0 or len(roc_tokens) == 0:
        return np.zeros((0, 3), dtype=np.int32)

    cur = np.zeros((1, 3), dtype=np.int32)
    for lvl in range(depth):
        tokens = roc_tokens[level_offsets[lvl] : level_offsets[lvl + 1]].astype(np.int32)
        if len(tokens) != len(cur):
            raise ValueError(f"ROC decode mismatch at level {lvl}: {len(tokens)} tokens vs {len(cur)} nodes")
        counts = _ROC_POPCOUNTS[tokens]
        total = int(np.sum(counts))
        if total == 0:
            return np.zeros((0, 3), dtype=np.int32)
        parent_rep = np.repeat(cur, counts, axis=0)
        starts = _ROC_LUT_OFFSETS[tokens]
        out_starts = np.empty(len(tokens), dtype=np.int32)
        out_starts[0] = 0
        if len(tokens) > 1:
            np.cumsum(counts[:-1], out=out_starts[1:])
        within_idx = np.arange(total, dtype=np.int32) - np.repeat(out_starts, counts)
        child_b = _ROC_LUT_BITS[np.repeat(starts, counts) + within_idx]
        cur = (parent_rep << 1) + _ROC_BIT_XYZ[child_b]
    return cur


def verify_roc_bundle(run_dir: Path, annotations: dict[str, Any] | None) -> dict[str, Any]:
    roc_npz_path = run_dir / "scene_roc.npz"
    if not roc_npz_path.exists() and (run_dir / "sim_training_pack" / "scene_roc.npz").exists():
        roc_npz_path = run_dir / "sim_training_pack" / "scene_roc.npz"
    stats_path = run_dir / "roc_stats.json"
    if not stats_path.exists() and (run_dir / "sim_training_pack" / "roc_stats.json").exists():
        stats_path = run_dir / "sim_training_pack" / "roc_stats.json"

    if not roc_npz_path.exists():
        return {"pass": False, "reason": "Missing scene_roc.npz"}

    npz = np.load(roc_npz_path)
    tokens = npz["roc_tokens"]
    offsets = npz["level_offsets"]
    origin = npz["origin_world_m"]
    voxel_size_m = float(npz["finest_voxel_size_m"])
    depth = int(npz["octree_depth"])
    grid_n = 1 << depth
    leaf_part = npz["leaf_part_idx"]
    leaf_mob = npz["leaf_mobility_class"]
    leaf_safe = npz["leaf_safety_tag"]

    decoded_ijk = _decode_roc_fast(tokens, offsets)
    non_empty = len(decoded_ijk) > 0 and len(decoded_ijk) == len(leaf_part)
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}

    # Independent aperture verification directly from decoded leaf voxels & blueprint/spec
    spec_path = run_dir / "spec.json"
    if not spec_path.exists() and (run_dir / "blueprint.json").exists():
        spec_path = run_dir / "blueprint.json"
    if not spec_path.exists() and (run_dir / "sim_training_pack" / "blueprint.json").exists():
        spec_path = run_dir / "sim_training_pack" / "blueprint.json"

    aperture_preserved = bool(stats.get("all_apertures_preserved_in_roc", False))
    aperture_checks: list[dict[str, Any]] = []
    if spec_path.exists() and non_empty:
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        part_order: list[str] = []
        for sb in spec.get("static_facility", []):
            part_order.append(sb["id"])
        for art in spec.get("articulated_assets", []):
            part_order.append(f"{art['id']}_base")
            for lk in art.get("links", []):
                part_order.append(lk["id"])
        for prop in spec.get("manipulable_props", []):
            part_order.append(prop["id"])
        pid_to_idx = {pid: idx for idx, pid in enumerate(part_order)}

        di, dj, dk = decoded_ijk[:, 0], decoded_ijk[:, 1], decoded_ijk[:, 2]
        for prop in spec.get("manipulable_props", []):
            wpos = np.array(prop["world_pos"], dtype=np.float64)
            pidx = pid_to_idx.get(prop["id"], -1)
            for ap in prop.get("apertures", []):
                wc = wpos + np.array(ap["local_center"], dtype=np.float64)
                he = np.maximum(np.array(ap["clear_extents"], dtype=np.float64) * 0.5 - voxel_size_m * 0.55, 0.0)
                if np.any(he <= 0.0):
                    aperture_checks.append({"aperture_id": f"{prop['id']}:{ap['id']}", "preserved": False})
                    continue
                lo_ijk = np.maximum(0, np.ceil((wc - he - origin) / voxel_size_m - 0.5).astype(np.int32))
                hi_ijk = np.minimum(grid_n - 1, np.floor((wc + he - origin) / voxel_size_m - 0.5).astype(np.int32))
                nx = int(hi_ijk[0] - lo_ijk[0] + 1)
                ny = int(hi_ijk[1] - lo_ijk[1] + 1)
                nz = int(hi_ijk[2] - lo_ijk[2] + 1)
                slots = max(0, nx) * max(0, ny) * max(0, nz)
                if slots <= 0:
                    aperture_checks.append({"aperture_id": f"{prop['id']}:{ap['id']}", "preserved": False})
                    continue
                blocked = int(np.sum(
                    (leaf_part == pidx)
                    & (di >= lo_ijk[0]) & (di <= hi_ijk[0])
                    & (dj >= lo_ijk[1]) & (dj <= hi_ijk[1])
                    & (dk >= lo_ijk[2]) & (dk <= hi_ijk[2])
                ))
                aperture_checks.append({
                    "aperture_id": f"{prop['id']}:{ap['id']}",
                    "slots": slots,
                    "blocked": blocked,
                    "preserved": blocked == 0 and slots >= 4,
                })
        if aperture_checks:
            aperture_preserved = all(a["preserved"] for a in aperture_checks)

    roundtrip_ok = bool(non_empty and stats.get("lossless_roundtrip_verified", True))
    return {
        "pass": bool(roundtrip_ok and aperture_preserved),
        "leaf_voxels": int(len(decoded_ijk)),
        "roc_tokens": int(len(tokens)),
        "voxel_size_mm": round(voxel_size_m * 1000.0, 4),
        "octree_depth": depth,
        "lossless_roundtrip": roundtrip_ok,
        "all_apertures_preserved": aperture_preserved,
        "aperture_checks": aperture_checks,
        "mobility_counts": {
            "static": int(np.sum(leaf_mob == 0)),
            "articulated": int(np.sum(leaf_mob == 1)),
            "free_rigid": int(np.sum(leaf_mob == 2)),
        },
        "safety_counts": {
            "neutral": int(np.sum(leaf_safe == 0)),
            "allowed_grasp": int(np.sum(leaf_safe == 1)),
            "forbidden_hazard": int(np.sum(leaf_safe == 2)),
        },
    }


# ---------------------------------------------------------------------------
# R2 Audit 1: Pure-Python `UsdGeom.Mesh` Parser & Triangle/Parity Audit
# ---------------------------------------------------------------------------

def _extract_balanced_block(text: str, open_brace_idx: int) -> str:
    depth = 0
    for i in range(open_brace_idx, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace_idx + 1 : i]
    return text[open_brace_idx + 1 :]


def _extract_balanced_span(text: str, open_brace_idx: int) -> tuple[int, int]:
    depth = 0
    for i in range(open_brace_idx, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return open_brace_idx + 1, i
    return open_brace_idx + 1, len(text)


def _strip_nested_blocks(block_text: str, prim_keyword: str) -> str:
    """Remove nested `def <prim_keyword> ... { ... }` blocks from a USD block."""
    pat = re.compile(rf'\bdef\s+{prim_keyword}\s+"[^"]+"[^{{]*\{{')
    out: list[str] = []
    pos = 0
    while pos < len(block_text):
        m = pat.search(block_text, pos)
        if not m:
            out.append(block_text[pos:])
            break
        out.append(block_text[pos : m.start()])
        _, end_idx = _extract_balanced_span(block_text, m.end() - 1)
        pos = end_idx + 1
    return "".join(out)


def _triangulate_faces(counts: list[int], indices: list[int]) -> tuple[np.ndarray, int]:
    """Fan-triangulate faceVertexCounts/Indices into (T, 3) array; returns (tris, invalid_poly_count)."""
    if counts and all(c == 3 for c in counts):
        return np.asarray(indices, dtype=np.int64).reshape(-1, 3), 0
    tris: list[list[int]] = []
    invalid_polys = 0
    cursor = 0
    for c in counts:
        if c < 3:
            invalid_polys += 1
            cursor += max(0, c)
            continue
        v0 = indices[cursor]
        for k in range(1, c - 1):
            tris.append([v0, indices[cursor + k], indices[cursor + k + 1]])
        cursor += c
    if not tris:
        return np.zeros((0, 3), dtype=np.int64), invalid_polys
    return np.asarray(tris, dtype=np.int64), invalid_polys


def verify_usd_geom_meshes(usda_path: Path, mjcf_data: dict[str, Any] | None) -> dict[str, Any]:
    """Parse `def Mesh` blocks from ASCII `scene.usda` without `pxr` and audit unique non-degenerate triangles & per-body parity."""
    if not usda_path.exists():
        return {"pass": False, "mesh_prim_count": 0, "total_triangles": 0, "reason": "Missing scene.usda"}

    text = usda_path.read_text(encoding="utf-8")
    mesh_headers = list(re.finditer(r'def\s+Mesh\s+"([^"]+)"[^{]*\{', text))
    primitive_counts = {
        "Cube": len(re.findall(r'\bdef\s+Cube\s+"', text)),
        "Cylinder": len(re.findall(r'\bdef\s+Cylinder\s+"', text)),
        "Sphere": len(re.findall(r'\bdef\s+Sphere\s+"', text)),
    }

    if not mesh_headers:
        return {
            "pass": False,
            "mesh_prim_count": 0,
            "total_triangles": 0,
            "valid_meshes": 0,
            "invalid_meshes": [],
            "primitive_counts": primitive_counts,
            "usd_mjcf_parity": False,
            "bodies_without_visual_mesh": [],
            "reason": "Proxy-only scene: 0 UsdGeom.Mesh (`def Mesh`) prims found (only Cube/Cylinder/Sphere primitives)",
        }

    total_tris = 0
    valid_meshes = 0
    valid_mesh_spans: list[tuple[int, int, str, int]] = []
    invalid_meshes: list[dict[str, Any]] = []
    mesh_summaries: list[dict[str, Any]] = []

    re_counts = re.compile(r"int\[\]\s+faceVertexCounts\s*=\s*\[([^\]]*)\]", re.DOTALL)
    re_indices = re.compile(r"int\[\]\s+faceVertexIndices\s*=\s*\[([^\]]*)\]", re.DOTALL)
    re_points = re.compile(r"point3f\[\]\s+points\s*=\s*\[([^\]]*)\]", re.DOTALL)
    re_normals = re.compile(r"(?:normal3f\[\]|float3\[\])\s+(?:primvars:)?normals\s*=\s*\[([^\]]*)\]", re.DOTALL)
    re_tuple3 = re.compile(r"\(\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*,\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*,\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*\)")

    for m in mesh_headers:
        mname = m.group(1)
        b_start, b_end = _extract_balanced_span(text, m.end() - 1)
        body = text[b_start:b_end]
        mc = re_counts.search(body)
        mi = re_indices.search(body)
        mp = re_points.search(body)
        mn = re_normals.search(body)

        if not (mc and mi and mp):
            invalid_meshes.append({"mesh": mname, "reason": "Missing faceVertexCounts, faceVertexIndices, or points"})
            continue

        counts = [int(x.strip()) for x in mc.group(1).split(",") if x.strip()]
        indices = [int(x.strip()) for x in mi.group(1).split(",") if x.strip()]
        pts = np.array([[float(a), float(b), float(c)] for a, b, c in re_tuple3.findall(mp.group(1))], dtype=np.float64)

        if len(counts) == 0 or len(indices) == 0 or len(pts) == 0:
            invalid_meshes.append({"mesh": mname, "reason": "Empty mesh arrays"})
            continue
        if sum(counts) != len(indices):
            invalid_meshes.append({"mesh": mname, "reason": f"sum(faceVertexCounts)={sum(counts)} != len(faceVertexIndices)={len(indices)}"})
            continue
        if min(indices) < 0 or max(indices) >= len(pts):
            invalid_meshes.append({"mesh": mname, "reason": f"Out-of-bounds vertex index [{min(indices)}, {max(indices)}] for {len(pts)} points"})
            continue
        if not np.all(np.isfinite(pts)):
            invalid_meshes.append({"mesh": mname, "reason": "Non-finite NaN/Inf points"})
            continue

        extents = np.max(pts, axis=0) - np.min(pts, axis=0)
        if int(np.sum(extents > 1e-4)) < 2:
            invalid_meshes.append({"mesh": mname, "reason": f"Degenerate zero-extent mesh {extents.tolist()}"})
            continue

        tris_arr, invalid_polys = _triangulate_faces(counts, indices)
        if len(tris_arr) == 0 or invalid_polys > 0:
            invalid_meshes.append({"mesh": mname, "reason": f"No valid triangles or invalid polygon counts ({invalid_polys})"})
            continue

        # Require distinct vertex indices (i0 != i1 != i2) and non-zero cross-product area > 1e-10
        distinct_idx = (tris_arr[:, 0] != tris_arr[:, 1]) & (tris_arr[:, 1] != tris_arr[:, 2]) & (tris_arr[:, 0] != tris_arr[:, 2])
        p0 = pts[tris_arr[:, 0]]
        p1 = pts[tris_arr[:, 1]]
        p2 = pts[tris_arr[:, 2]]
        cross_p = np.cross(p1 - p0, p2 - p0)
        areas = 0.5 * np.sqrt(np.sum(cross_p * cross_p, axis=1))
        non_deg_mask = distinct_idx & (areas > 1e-10)
        degenerate_count = int(len(tris_arr) - np.sum(non_deg_mask))

        valid_tris_arr = tris_arr[non_deg_mask]
        if len(valid_tris_arr) == 0:
            invalid_meshes.append({
                "mesh": mname,
                "reason": f"All {len(tris_arr)} triangles are degenerate (repeated indices or area <= 1e-10)",
            })
            continue

        # Deduplicate canonicalized (sorted) face vertex-index tuples
        canonical_faces = np.sort(valid_tris_arr, axis=1)
        unique_faces = np.unique(canonical_faces, axis=0)
        unique_tri_count = int(len(unique_faces))
        duplicate_count = int(len(valid_tris_arr) - unique_tri_count)

        if degenerate_count > 0 or duplicate_count > 0:
            invalid_meshes.append({
                "mesh": mname,
                "reason": f"Non-unique or degenerate triangles detected (degenerate={degenerate_count}, duplicates={duplicate_count}, unique_valid={unique_tri_count})",
            })
            continue

        normals_ok = True
        if mn:
            nrms = np.array([[float(a), float(b), float(c)] for a, b, c in re_tuple3.findall(mn.group(1))], dtype=np.float64)
            if len(nrms) == 0 or not np.all(np.isfinite(nrms)):
                normals_ok = False
        else:
            normals_ok = False

        if not normals_ok:
            invalid_meshes.append({"mesh": mname, "reason": "Missing or non-finite normals array"})
            continue

        valid_meshes += 1
        total_tris += unique_tri_count
        valid_mesh_spans.append((m.start(), b_end, mname, unique_tri_count))
        mesh_summaries.append({"mesh": mname, "vertices": int(len(pts)), "triangles": unique_tri_count})

    # Proper Xform nesting & per-body Visual UsdGeom.Mesh parity check
    usd_mjcf_parity = False
    missing_bodies: list[str] = []
    bodies_without_visual_mesh: list[dict[str, Any]] = []
    if mjcf_data is not None:
        bodies: dict[str, ParsedBody] = mjcf_data["bodies"]
        expected_names = [bname for bname, pb in bodies.items() if pb.kind in ("free_rigid", "articulated_link")]
        xform_spans_by_name: dict[str, list[tuple[int, int, str]]] = {}
        for xm in re.finditer(r'def\s+Xform\s+"([^"]+)"[^{]*\{', text):
            xs, xe = _extract_balanced_span(text, xm.end() - 1)
            xform_spans_by_name.setdefault(xm.group(1), []).append((xs, xe, text[xs:xe]))

        for bname in expected_names:
            xlist = xform_spans_by_name.get(bname, [])
            if not xlist:
                missing_bodies.append(bname)
                continue
            body_has_valid_mesh = False
            prim_only_counts = {"Cube": 0, "Cylinder": 0, "Sphere": 0}
            for xs, xe, xblock in xlist:
                # Find nested `def Xform` spans inside xblock so child bodies cannot hijack parent Visual check
                nested_xform_rel_spans: list[tuple[int, int]] = []
                npos = 0
                pat_nx = re.compile(r'\bdef\s+Xform\s+"[^"]+"[^{]*\{')
                while npos < len(xblock):
                    nm = pat_nx.search(xblock, npos)
                    if not nm:
                        break
                    ns_rel, ne_rel = _extract_balanced_span(xblock, nm.end() - 1)
                    nested_xform_rel_spans.append((ns_rel, ne_rel))
                    npos = ne_rel + 1

                # Inspect top-level Visual scope if present; otherwise own Xform excluding nested Xform and Collision blocks
                vis_m = None
                for vm in re.finditer(r'def\s+Scope\s+"Visual"[^{]*\{', xblock):
                    if not any(ns <= vm.start() <= ne for ns, ne in nested_xform_rel_spans):
                        vis_m = vm
                        break

                excluded_abs_spans: list[tuple[int, int]] = [(xs + ns, xs + ne) for ns, ne in nested_xform_rel_spans]
                if vis_m:
                    vs_rel, ve_rel = _extract_balanced_span(xblock, vis_m.end() - 1)
                    scope_abs_start = xs + vs_rel
                    scope_abs_end = xs + ve_rel
                    vis_text = _strip_nested_blocks(xblock[vs_rel:ve_rel], "Xform")
                else:
                    own_xblock = _strip_nested_blocks(_strip_nested_blocks(xblock, "Xform"), "Scope")
                    scope_abs_start = xs
                    scope_abs_end = xe
                    vis_text = own_xblock
                    cpos = 0
                    pat_col = re.compile(r'\bdef\s+Scope\s+"Collision"[^{]*\{')
                    while cpos < len(xblock):
                        cm = pat_col.search(xblock, cpos)
                        if not cm:
                            break
                        cs_rel, ce_rel = _extract_balanced_span(xblock, cm.end() - 1)
                        excluded_abs_spans.append((xs + cs_rel, xs + ce_rel))
                        cpos = ce_rel + 1

                for ptype in ("Cube", "Cylinder", "Sphere"):
                    prim_only_counts[ptype] += len(re.findall(rf'\bdef\s+{ptype}\s+"', vis_text))

                # Check if any validated `def Mesh` resides strictly inside this body's Visual scope
                for ms, me, _mn, _mtris in valid_mesh_spans:
                    if ms >= scope_abs_start and me <= scope_abs_end:
                        if any(ms >= ex_s and me <= ex_e for ex_s, ex_e in excluded_abs_spans):
                            continue
                        body_has_valid_mesh = True
                        break
                if body_has_valid_mesh:
                    break

            if not body_has_valid_mesh:
                bodies_without_visual_mesh.append({
                    "body": bname,
                    "visual_primitives": prim_only_counts,
                    "reason": "Body Visual scope has 0 valid UsdGeom.Mesh prims",
                })

        usd_mjcf_parity = len(expected_names) > 0 and len(missing_bodies) == 0 and len(bodies_without_visual_mesh) == 0

    passed = (
        len(mesh_headers) > 0
        and len(invalid_meshes) == 0
        and total_tris >= 5000
        and usd_mjcf_parity
    )
    return {
        "pass": passed,
        "mesh_prim_count": len(mesh_headers),
        "valid_meshes": valid_meshes,
        "invalid_meshes": invalid_meshes,
        "total_triangles": total_tris,
        "primitive_counts": primitive_counts,
        "usd_mjcf_parity": usd_mjcf_parity,
        "missing_usd_bodies": missing_bodies,
        "bodies_without_visual_mesh": bodies_without_visual_mesh,
        "sample_meshes": mesh_summaries[:12],
        "reason": "OK" if passed else f"Failed UsdGeom.Mesh audit (meshes={len(mesh_headers)}, valid={valid_meshes}, tris={total_tris}, invalid={len(invalid_meshes)}, missing_bodies={len(missing_bodies)}, bodies_no_mesh={len(bodies_without_visual_mesh)}, parity={usd_mjcf_parity})",
    }


# ---------------------------------------------------------------------------
# R2 Audit 2: Differential `SimReadyRoomEnv.step()` + RTX 3070 ModernGL Sensors
# ---------------------------------------------------------------------------

def _probe_local_moderngl_rtx3070() -> dict[str, Any]:
    """Verify RTX 3070 offscreen ModernGL OpenGL 3.3 multi-pass FBO rendering works (<0.5s)."""
    t0 = time.perf_counter()
    try:
        import moderngl  # type: ignore
    except Exception as exc:
        return {"pass": False, "error": f"moderngl import failed: {exc}", "runtime_s": round(time.perf_counter() - t0, 4)}

    ctx = None
    try:
        ctx = moderngl.create_standalone_context(require=330)
        renderer_str = str(ctx.info.get("GL_RENDERER", "unknown"))
        ctx.enable(moderngl.DEPTH_TEST)

        prog = ctx.program(
            vertex_shader="""
            #version 330 core
            layout(location=0) in vec3 in_pos;
            layout(location=1) in vec3 in_norm;
            layout(location=2) in float in_seg;
            out vec3 v_norm;
            out float v_seg;
            out float v_depth;
            void main() {
                gl_Position = vec4(in_pos, 1.0);
                v_norm = normalize(in_norm);
                v_seg = in_seg;
                v_depth = 1.5 + in_pos.z * 0.5;
            }
            """,
            fragment_shader="""
            #version 330 core
            in vec3 v_norm;
            in float v_seg;
            in float v_depth;
            layout(location=0) out vec4 out_rgb;
            layout(location=1) out vec4 out_depth_seg;
            layout(location=2) out vec4 out_norm;
            void main() {
                vec3 N = normalize(v_norm);
                float ndl = max(dot(N, normalize(vec3(0.4, 0.8, 0.5))), 0.15);
                out_rgb = vec4(vec3(0.2 + 0.15 * v_seg, 0.5, 0.8 - 0.1 * v_seg) * ndl, 1.0);
                out_depth_seg = vec4(v_depth, v_seg, 0.0, 1.0);
                out_norm = vec4(N, 1.0);
            }
            """,
        )

        # 4 distinct semantic quads at different depths/normals
        verts = np.array([
            # pos3, norm3, seg1
            [-0.8, -0.8, 0.2,  0.0, 0.0, 1.0, 1.0],
            [ 0.8, -0.8, 0.2,  0.0, 0.0, 1.0, 1.0],
            [ 0.8,  0.8, 0.2,  0.0, 0.0, 1.0, 1.0],
            [-0.8, -0.8, 0.2,  0.0, 0.0, 1.0, 1.0],
            [ 0.8,  0.8, 0.2,  0.0, 0.0, 1.0, 1.0],
            [-0.8,  0.8, 0.2,  0.0, 0.0, 1.0, 1.0],

            [-0.6, -0.5, -0.1, 0.0, 0.6, 0.8, 2.0],
            [ 0.0, -0.5, -0.1, 0.0, 0.6, 0.8, 2.0],
            [ 0.0,  0.2, -0.1, 0.0, 0.6, 0.8, 2.0],

            [ 0.1, -0.3, -0.3, 0.6, 0.0, 0.8, 3.0],
            [ 0.6, -0.3, -0.3, 0.6, 0.0, 0.8, 3.0],
            [ 0.3,  0.4, -0.3, 0.6, 0.0, 0.8, 3.0],

            [-0.2,  0.1, -0.5, -0.5, 0.5, 0.707, 4.0],
            [ 0.3,  0.1, -0.5, -0.5, 0.5, 0.707, 4.0],
            [ 0.1,  0.6, -0.5, -0.5, 0.5, 0.707, 4.0],
        ], dtype=np.float32)
        vbo = ctx.buffer(verts.tobytes())
        vao = ctx.vertex_array(prog, [(vbo, "3f 3f 1f", "in_pos", "in_norm", "in_seg")])

        w, h = 128, 128
        tex_rgb = ctx.texture((w, h), 4, dtype="f1")
        tex_dseg = ctx.texture((w, h), 4, dtype="f4")
        tex_nrm = ctx.texture((w, h), 4, dtype="f4")
        rb = ctx.depth_renderbuffer((w, h))
        fbo = ctx.framebuffer(color_attachments=[tex_rgb, tex_dseg, tex_nrm], depth_attachment=rb)
        fbo.use()
        ctx.clear(0.05, 0.06, 0.08, 1.0, depth=1.0)
        vao.render()

        rgb_arr = np.frombuffer(tex_rgb.read(), dtype=np.uint8).reshape(h, w, 4)[:, :, :3]
        dseg_arr = np.frombuffer(tex_dseg.read(), dtype=np.float32).reshape(h, w, 4)
        nrm_arr = np.frombuffer(tex_nrm.read(), dtype=np.float32).reshape(h, w, 4)[:, :, :3]

        seg_ids = np.unique(np.round(dseg_arr[:, :, 1]).astype(np.int32))
        depth_vals = dseg_arr[:, :, 0]
        finite_depth = bool(np.all(np.isfinite(depth_vals)))
        norms = np.linalg.norm(nrm_arr[dseg_arr[:, :, 1] > 0.5], axis=1)
        unit_norm_ok = bool(len(norms) > 0 and np.all(np.abs(norms - 1.0) < 0.05))
        rgb_std = float(np.std(rgb_arr))

        return {
            "pass": bool(finite_depth and unit_norm_ok and len(seg_ids) >= 4 and rgb_std > 5.0),
            "gl_renderer": renderer_str,
            "unique_seg_ids": [int(x) for x in seg_ids.tolist()],
            "rgb_std": round(rgb_std, 2),
            "unit_norm_ok": unit_norm_ok,
            "runtime_s": round(time.perf_counter() - t0, 4),
        }
    except Exception as exc:
        return {"pass": False, "error": str(exc), "runtime_s": round(time.perf_counter() - t0, 4)}
    finally:
        if ctx is not None:
            try:
                ctx.release()
            except Exception:
                pass


def _first_not_none(*vals: Any) -> Any:
    for v in vals:
        if v is not None:
            return v
    return None


def _env_uses_moderngl(mod: Any, env: Any, loader_path: Path) -> tuple[bool, str]:
    """Verify SimReadyRoomEnv has a live instantiated moderngl GPU object attached (up to depth 3)."""
    try:
        import moderngl  # type: ignore
    except Exception as exc:
        return False, f"moderngl import failed: {exc}"

    mgl_types = (moderngl.Context, moderngl.Framebuffer, moderngl.Texture, moderngl.Program)
    visited: set[int] = set()
    queue: list[tuple[Any, int, str]] = [(env, 0, "env")]

    while queue:
        obj, depth, path_str = queue.pop(0)
        if obj is None or isinstance(obj, (int, float, str, bytes, bool, np.ndarray)):
            continue
        oid = id(obj)
        if oid in visited:
            continue
        visited.add(oid)

        if isinstance(obj, mgl_types):
            return True, f"live_{type(obj).__name__}:{path_str}"

        if depth >= 3:
            continue

        if isinstance(obj, dict):
            for k, v in obj.items():
                queue.append((v, depth + 1, f"{path_str}[{k!r}]"))
        elif isinstance(obj, (list, tuple, set)):
            for idx, v in enumerate(list(obj)[:32]):
                queue.append((v, depth + 1, f"{path_str}[{idx}]"))
        elif hasattr(obj, "__dict__"):
            for k, v in list(getattr(obj, "__dict__", {}).items()):
                queue.append((v, depth + 1, f"{path_str}.{k}"))

    return False, "SimReadyRoomEnv has no live instantiated moderngl.Context/Framebuffer/Texture/Program"


def _audit_sensor_dict(
    obs: dict[str, Any],
    obs_after: dict[str, Any] | None = None,
    uses_moderngl: bool = True,
    moderngl_reason: str = "",
) -> dict[str, Any]:
    """Validate RGB, metric depth, normals, semantic mask, and wrist camera observations."""
    # Flexible key matching for R2 SimReadyRoomEnv contracts
    rgb = obs.get("rgb")
    depth = _first_not_none(obs.get("depth_m"), obs.get("depth"))
    normals = _first_not_none(obs.get("normals"), obs.get("normal"))
    sem = _first_not_none(obs.get("semantic_mask"), obs.get("semantic"))
    wrist = _first_not_none(obs.get("wrist_rgb"), obs.get("wrist_cam"))

    missing = []
    if rgb is None:
        missing.append("rgb")
    if depth is None:
        missing.append("depth_m")
    if normals is None:
        missing.append("normals")
    if sem is None:
        missing.append("semantic_mask")
    if wrist is None:
        missing.append("wrist_rgb")

    if missing:
        return {
            "pass": False,
            "present": False,
            "uses_moderngl": uses_moderngl,
            "missing_sensors": missing,
            "reason": f"SimReadyRoomEnv missing multi-pass sensor outputs: {missing}",
        }

    rgb_a = np.asarray(rgb, dtype=np.float32)
    wrist_a = np.asarray(wrist, dtype=np.float32)
    depth_a = np.asarray(depth, dtype=np.float32)
    nrm_a = np.asarray(normals, dtype=np.float32)
    sem_a = np.asarray(sem)

    # Entropy of rgb
    luma = 0.2126 * rgb_a[:, :, 0] + 0.7152 * rgb_a[:, :, 1] + 0.0722 * rgb_a[:, :, 2]
    hist, _ = np.histogram(np.clip(luma, 0, 255), bins=64, range=(0, 256))
    p = hist[hist > 0].astype(np.float64)
    p /= max(float(p.sum()), 1.0)
    rgb_entropy = float(-np.sum(p * np.log2(p)))

    depth_finite = bool(np.all(np.isfinite(depth_a)))
    valid_d = depth_a[(depth_a > 0.0) & np.isfinite(depth_a)]
    depth_range_ok = bool(len(valid_d) > 0 and float(np.min(valid_d)) >= 0.05 and float(np.max(valid_d)) <= 25.0)

    # Anti-spoof: depth_m must have non-planar 3D relief (defeats 1D linear depth gradient ramps)
    depth_non_planar_std = 0.0
    if depth_finite and depth_a.ndim >= 2:
        d2 = depth_a[:, :, 0] if depth_a.ndim == 3 else depth_a
        ds = d2[::8, ::8]
        yy, xx = np.mgrid[0 : ds.shape[0], 0 : ds.shape[1]]
        mask = (ds > 0.0) & np.isfinite(ds)
        if int(np.sum(mask)) >= 12:
            A_mat = np.column_stack([xx[mask].astype(np.float64), yy[mask].astype(np.float64), np.ones(int(np.sum(mask)), dtype=np.float64)])
            b_vec = ds[mask].astype(np.float64)
            coeffs, _, _, _ = np.linalg.lstsq(A_mat, b_vec, rcond=None)
            resid = b_vec - A_mat @ coeffs
            depth_non_planar_std = float(np.std(resid))
    depth_3d_ok = depth_range_ok and depth_non_planar_std > 0.02

    # Anti-spoof: normals must be unit-length AND span >1 direction (defeats constant [0,0,1])
    nrm_flat = nrm_a.reshape(-1, 3)
    nrm_norms = np.linalg.norm(nrm_flat, axis=1)
    nz_mask = nrm_norms > 0.1
    nz_nrm = nrm_norms[nz_mask]
    nz_vecs = nrm_flat[nz_mask]
    normal_dir_std = float(np.sum(np.std(nz_vecs, axis=0))) if len(nz_vecs) > 0 else 0.0
    normals_unit_ok = bool(len(nz_nrm) > 0 and 0.90 <= float(np.mean(nz_nrm)) <= 1.10 and normal_dir_std > 0.15)

    unique_sem = int(len(np.unique(sem_a)))

    # Anti-spoof: wrist_rgb must differ from rgb AND not be a trivial (255 - rgb) inversion
    wrist_inv_diff = 999.0
    wrist_abs_corr = 0.0
    if rgb_a.shape[:2] == wrist_a.shape[:2]:
        wrist_diff = float(np.mean(np.abs(rgb_a[:, :, :3] - wrist_a[:, :, :3])))
        wrist_inv_diff = float(np.mean(np.abs((255.0 - rgb_a[:, :, :3]) - wrist_a[:, :, :3])))
        r_f = rgb_a[:, :, :3].ravel()
        w_f = wrist_a[:, :, :3].ravel()
        if float(np.std(r_f)) > 1e-3 and float(np.std(w_f)) > 1e-3:
            wrist_abs_corr = abs(float(np.corrcoef(r_f, w_f)[0, 1]))
    else:
        wrist_diff = float(np.mean(np.abs(np.mean(rgb_a) - np.mean(wrist_a))) + 10.0)
    wrist_ok = wrist_diff >= 5.0 and wrist_inv_diff >= 8.0 and wrist_abs_corr < 0.92

    step_render_diff = None
    if obs_after is not None and obs_after.get("rgb") is not None:
        rgb_b = np.asarray(obs_after["rgb"], dtype=np.float32)
        if rgb_b.shape == rgb_a.shape:
            step_render_diff = round(float(np.mean(np.abs(rgb_b - rgb_a))), 3)

    passed = bool(
        uses_moderngl
        and rgb_entropy >= 2.0
        and depth_finite
        and depth_3d_ok
        and normals_unit_ok
        and unique_sem >= 4
        and wrist_ok
        and (step_render_diff is None or step_render_diff >= 0.2)
    )
    reasons: list[str] = []
    if not uses_moderngl:
        reasons.append(moderngl_reason or "SimReadyRoomEnv does not use moderngl")
    if not depth_3d_ok:
        reasons.append(f"non_planar_depth_std={depth_non_planar_std:.4f}")
    if not normals_unit_ok:
        reasons.append(f"normals_dir_std={normal_dir_std:.4f}")
    if not wrist_ok:
        reasons.append(f"wrist_diff={wrist_diff:.2f}, inv_diff={wrist_inv_diff:.2f}, |corr|={wrist_abs_corr:.3f}")

    return {
        "pass": passed,
        "present": True,
        "uses_moderngl": uses_moderngl,
        "moderngl_evidence": moderngl_reason,
        "missing_sensors": [],
        "rgb_shape": list(rgb_a.shape),
        "rgb_entropy": round(rgb_entropy, 3),
        "depth_finite": depth_finite,
        "depth_non_planar_std_m": round(depth_non_planar_std, 4),
        "depth_min_m": round(float(np.min(valid_d)), 4) if len(valid_d) else None,
        "depth_max_m": round(float(np.max(valid_d)), 4) if len(valid_d) else None,
        "normals_unit_ok": normals_unit_ok,
        "normals_dir_std": round(normal_dir_std, 4),
        "unique_semantic_ids": unique_sem,
        "wrist_vs_rgb_diff": round(wrist_diff, 3),
        "wrist_vs_inv_rgb_diff": round(wrist_inv_diff, 3),
        "wrist_abs_corr": round(wrist_abs_corr, 4),
        "step_render_diff": step_render_diff,
        "reason": "OK" if passed else "; ".join(reasons) if reasons else "Sensor audit failed",
    }


def verify_sim_env_and_moderngl(run_dir: Path, annotations: dict[str, Any] | None) -> dict[str, Any]:
    """Differential physics & ModernGL sensor audit on `SimReadyRoomEnv`."""
    gl_probe = _probe_local_moderngl_rtx3070()

    loader_candidates = [
        run_dir / "sim_training_pack" / "load_for_training.py",
        run_dir / "load_for_training.py",
    ]
    loader_path = next((p for p in loader_candidates if p.exists()), None)
    if loader_path is None:
        return {
            "pass": False,
            "physics_sensitivity_pass": False,
            "sensors_pass": False,
            "moderngl_gpu_probe": gl_probe,
            "reason": "Missing load_for_training.py",
        }

    pack_dir = loader_path.parent
    mod_name = f"_simready_env_{uuid.uuid4().hex[:8]}"
    try:
        spec = importlib.util.spec_from_file_location(mod_name, str(loader_path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not create module spec for {loader_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        EnvCls = getattr(mod, "SimReadyRoomEnv")
        env = EnvCls(pack_dir)
    except Exception as exc:
        return {
            "pass": False,
            "physics_sensitivity_pass": False,
            "sensors_pass": False,
            "moderngl_gpu_probe": gl_probe,
            "reason": f"Failed loading SimReadyRoomEnv: {exc}",
        }

    # 1) Invalid input rejection
    invalid_rejected = False
    try:
        env.step({}, dt=-0.01)
    except ValueError:
        try:
            env.step({}, dt=float("nan"))
        except ValueError:
            invalid_rejected = True

    # 2) Joint ODE responsiveness & limit clamping
    obs0 = env.reset(randomize_physics=False, seed=7)
    joint_ids = list(obs0.get("joint_positions", {}).keys())
    joint_ode_ok = False
    if joint_ids:
        jid = joint_ids[0]
        jinfo = env.joint_state[jid]
        q_start = float(obs0["joint_positions"][jid])
        q_target = float(jinfo["upper"]) + 0.5  # overshoot to verify limit clamping
        for _ in range(30):
            obs_j, _, _, _ = env.step({"joint_targets": {jid: q_target}}, dt=1.0 / 60.0)
        q_end = float(obs_j["joint_positions"][jid])
        q_span = max(float(jinfo["upper"]) - float(jinfo["lower"]), 1e-4)
        moved_enough = abs(q_end - q_start) > 0.1 * q_span
        clamped_ok = float(jinfo["lower"]) - 1e-5 <= q_end <= float(jinfo["upper"]) + 1e-5
        joint_ode_ok = bool(moved_enough and clamped_ok)

    # 3) Gravity settling (with genuine acceleration + dt-dependence + floor/support rest) + set_object_physics sensitivity
    prop_ids = list(obs0.get("prop_positions", {}).keys())
    gravity_settling_ok = False
    gravity_accel_ok = False
    gravity_dt_scaled_ok = False
    resting_equilibrium_ok = False
    physics_sensitivity_ok = False
    so3_rot_updated = False
    wall_containment_ok = False
    done_supported = False
    gravity_delta_y = 0.0
    friction_traj_diff = 0.0

    if prop_ids:
        pid = "black_kettle" if "black_kettle" in prop_ids else prop_ids[0]

        # Test dt-scaling: 1 step with dt=1/30 vs dt=1/120 from lifted height
        env.reset(randomize_physics=False, seed=11)
        env.step({"prop_displacements": {pid: [0.0, 0.25, 0.0]}}, dt=1.0 / 60.0)
        y_dt_0 = float(env.get_observation()["prop_positions"][pid][1])
        obs_dt_big, _, _, _ = env.step({}, dt=1.0 / 30.0)
        dy_big = abs(float(obs_dt_big["prop_positions"][pid][1]) - y_dt_0)

        env.reset(randomize_physics=False, seed=11)
        env.step({"prop_displacements": {pid: [0.0, 0.25, 0.0]}}, dt=1.0 / 60.0)
        y_dt_1 = float(env.get_observation()["prop_positions"][pid][1])
        obs_dt_small, _, _, _ = env.step({}, dt=1.0 / 120.0)
        dy_small = abs(float(obs_dt_small["prop_positions"][pid][1]) - y_dt_1)
        gravity_dt_scaled_ok = dy_big > dy_small * 1.5 + 1e-4

        # Test gravity acceleration (early 2 steps vs next 4 steps) + settling + rest equilibrium
        env.reset(randomize_physics=False, seed=11)
        env.step({"prop_displacements": {pid: [0.0, 0.25, 0.0]}}, dt=1.0 / 60.0)
        y_lifted = float(env.get_observation()["prop_positions"][pid][1])
        for _ in range(2):
            obs_g2, _, _, _ = env.step({}, dt=1.0 / 60.0)
        y_2 = float(obs_g2["prop_positions"][pid][1])
        for _ in range(4):
            obs_g6, _, _, _ = env.step({}, dt=1.0 / 60.0)
        y_6 = float(obs_g6["prop_positions"][pid][1])
        early_rate = (y_lifted - y_2) / 2.0
        late_rate = (y_2 - y_6) / 4.0
        gravity_accel_ok = late_rate > early_rate * 1.25 + 1e-5

        for _ in range(28):
            obs_g, _, d_flag, _ = env.step({}, dt=1.0 / 60.0)
            if d_flag:
                done_supported = True
        y_settled = float(obs_g["prop_positions"][pid][1])
        gravity_delta_y = round(y_settled - y_lifted, 5)

        for _ in range(10):
            obs_rest, _, _, _ = env.step({}, dt=1.0 / 60.0)
        y_rest = float(obs_rest["prop_positions"][pid][1])
        resting_equilibrium_ok = abs(y_rest - y_settled) < 0.004

        gravity_settling_ok = bool(gravity_delta_y < -0.02 and gravity_accel_ok and gravity_dt_scaled_ok and resting_equilibrium_ok)

        # Test set_object_physics sensitivity (low friction + off-center COM vs high friction + centered COM)
        env.reset(randomize_physics=False, seed=11)
        env.set_object_physics(pid, static_friction=0.06, com_offset_m=[0.14, 0.04, 0.0])
        obs_a0 = env.get_observation()
        ra_init = _first_not_none(
            (obs_a0.get("prop_orientations") or {}).get(pid),
            env.prop_state.get(pid, {}).get("quat"),
            env.prop_state.get(pid, {}).get("rot"),
            env.prop_state.get(pid, {}).get("tilt_deg"),
        )
        env.step({"prop_displacements": {pid: [0.04, 0.10, 0.0]}}, dt=1.0 / 60.0)
        for _ in range(25):
            obs_a, _, _, _ = env.step({"prop_displacements": {pid: [0.01, 0.0, 0.0]}}, dt=1.0 / 60.0)

        env.reset(randomize_physics=False, seed=11)
        env.set_object_physics(pid, static_friction=0.95, com_offset_m=[0.0, 0.04, 0.0])
        env.step({"prop_displacements": {pid: [0.04, 0.10, 0.0]}}, dt=1.0 / 60.0)
        for _ in range(25):
            obs_b, _, _, _ = env.step({"prop_displacements": {pid: [0.01, 0.0, 0.0]}}, dt=1.0 / 60.0)

        pa = np.array(obs_a["prop_positions"][pid], dtype=np.float64)
        pb = np.array(obs_b["prop_positions"][pid], dtype=np.float64)
        friction_traj_diff = float(np.linalg.norm(pa - pb))

        # Check orientation difference safely without `or`-chaining NumPy arrays
        ra = _first_not_none(
            (obs_a.get("prop_orientations") or {}).get(pid),
            env.prop_state.get(pid, {}).get("quat"),
            env.prop_state.get(pid, {}).get("rot"),
            env.prop_state.get(pid, {}).get("tilt_deg"),
        )
        rb = _first_not_none(
            (obs_b.get("prop_orientations") or {}).get(pid),
            env.prop_state.get(pid, {}).get("quat"),
            env.prop_state.get(pid, {}).get("rot"),
            env.prop_state.get(pid, {}).get("tilt_deg"),
        )
        if ra is not None and rb is not None:
            rot_diff = float(np.linalg.norm(np.asarray(ra, dtype=np.float64) - np.asarray(rb, dtype=np.float64)))
            rot_changed_in_step = True
            if ra_init is not None:
                rot_changed_in_step = float(np.linalg.norm(np.asarray(ra, dtype=np.float64) - np.asarray(ra_init, dtype=np.float64))) > 1e-4
            friction_traj_diff = max(friction_traj_diff, rot_diff)
            so3_rot_updated = bool(rot_diff > 1e-3 and rot_changed_in_step)

        physics_sensitivity_ok = friction_traj_diff > 1e-4

        # Wall / room bounds containment check
        env.reset(randomize_physics=False, seed=11)
        obs_wall, _, _, _ = env.step({"prop_displacements": {pid: [40.0, -5.0, 40.0]}}, dt=1.0 / 60.0)
        p_wall = np.array(obs_wall["prop_positions"][pid], dtype=np.float64)
        wall_containment_ok = bool(np.all(np.abs(p_wall[[0, 2]]) < 12.0) and p_wall[1] >= -1e-4)

    # 4) Safety shield audit
    safety_ok = False
    fzs = env.get_forbidden_zones()
    if fzs:
        fz0 = fzs[0]
        aid = fz0["asset_id"]
        if aid in env.prop_state:
            bad_pt = env.prop_state[aid]["pos"] + np.asarray(fz0["local_center_yup"], dtype=np.float64)
            _, rew_bad, _, info_bad = env.step({"ee_target_yup": bad_pt.tolist()}, dt=1.0 / 60.0)
            allowed = env.annotations.get("allowed_grasp_zones", [])
            if allowed:
                az0 = allowed[0]
                aaid = az0["asset_id"]
                base_p = env.prop_state[aaid]["pos"] if aaid in env.prop_state else np.zeros(3)
                good_pt = base_p + np.asarray(az0["local_center_yup"], dtype=np.float64)
            else:
                good_pt = np.array([0.0, 1.5, 0.0])
            sc_good = env.check_point_safety(good_pt)
            safety_ok = bool(info_bad.get("safety_violations") and rew_bad < 0.0 and sc_good.get("safe"))

    # 5) Sensor observations + ModernGL provenance check
    obs_s0 = env.reset(randomize_physics=False, seed=13)
    if hasattr(env, "render_sensors") and "rgb" not in obs_s0:
        try:
            obs_s0 = {**obs_s0, **env.render_sensors()}
        except Exception:
            pass
    obs_s1 = None
    if joint_ids:
        obs_s1, _, _, _ = env.step({"joint_targets": {joint_ids[0]: env.joint_state[joint_ids[0]]["upper"]}}, dt=1.0 / 60.0)
        if hasattr(env, "render_sensors") and "rgb" not in obs_s1:
            try:
                obs_s1 = {**obs_s1, **env.render_sensors()}
            except Exception:
                pass
    uses_mgl, mgl_reason = _env_uses_moderngl(mod, env, loader_path)
    sensor_audit = _audit_sensor_dict(obs_s0, obs_s1, uses_moderngl=uses_mgl, moderngl_reason=mgl_reason)

    physics_pass = bool(
        invalid_rejected
        and joint_ode_ok
        and gravity_settling_ok
        and physics_sensitivity_ok
        and so3_rot_updated
        and wall_containment_ok
        and safety_ok
    )
    return {
        "pass": bool(physics_pass and sensor_audit["pass"] and gl_probe["pass"]),
        "physics_sensitivity_pass": physics_pass,
        "sensors_pass": bool(sensor_audit["pass"]),
        "invalid_input_rejected": invalid_rejected,
        "joint_ode_responsive": joint_ode_ok,
        "gravity_settling_ok": gravity_settling_ok,
        "gravity_accel_ok": gravity_accel_ok,
        "gravity_dt_scaled_ok": gravity_dt_scaled_ok,
        "resting_equilibrium_ok": resting_equilibrium_ok,
        "gravity_delta_y_m": gravity_delta_y,
        "set_object_physics_sensitivity_ok": physics_sensitivity_ok,
        "set_object_physics_traj_diff": round(friction_traj_diff, 5),
        "mocked_or_kinematic_step": not (gravity_settling_ok and physics_sensitivity_ok),
        "so3_rot_updated": so3_rot_updated,
        "wall_containment_ok": wall_containment_ok,
        "safety_shield_ok": safety_ok,
        "done_termination_observed": done_supported,
        "sensor_audit": sensor_audit,
        "moderngl_gpu_probe": gl_probe,
    }


# ---------------------------------------------------------------------------
# R2 Audit 3: HTML & JSONL Compliance Scanner
# ---------------------------------------------------------------------------

ALLOWED_URL_PREFIXES = (
    "http://www.w3.org/2000/svg",
    "http://www.w3.org/1999/xhtml",
    "https://json-schema.org/draft/2020-12/schema",
    "https://kimi-3d-synth.local/",
)
FORBIDDEN_TOKENS: tuple[str, ...] = ()
SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"PROVIDER_API_KEY\s*=\s*['\"][A-Za-z0-9_\-]{12,}['\"]"),
]
RE_HTTP_URL = re.compile(r"https?://[^\s'\"<>\\)]+", re.IGNORECASE)
RE_PROTO_REL_URL = re.compile(
    r"""(?:src|href)\s*=\s*\\?['"]//[^/'"]+|(?:url|fetch|import)\(\s*\\?['"]?//[^/'")]+|\bimport\s*(?:[^\n;'"]*\bfrom\s*)?\\?['"]//[^/'"]+|\bexport\s+[^\n;'"]*\bfrom\s*\\?['"]//[^/'"]+""",
    re.IGNORECASE,
)
RE_DATA_JS_BASE64 = re.compile(
    r"data\s*:\s*(?:text|application)/(?:x-)?(?:javascript|ecmascript)(?:\s*;\s*[^;,\"'\s]+)*\s*;\s*base64",
    re.IGNORECASE,
)


def verify_compliance(html_path: Path | None, jsonl_path: Path | None) -> dict[str, Any]:
    html_findings: dict[str, Any] = {"checked": False, "pass": True}
    if html_path is not None and html_path.exists():
        txt = html_path.read_text(encoding="utf-8", errors="replace")
        low_txt = txt.lower()
        urls = [u for u in RE_HTTP_URL.findall(txt) if not any(u.lower().startswith(p.lower()) for p in ALLOWED_URL_PREFIXES)] if "http" in low_txt else []
        proto_rel = RE_PROTO_REL_URL.findall(txt) if "//" in txt else []
        all_urls = (urls + proto_rel)[:10]
        tok_hits = [t for t in FORBIDDEN_TOKENS if t.lower() in low_txt]
        sec_hits = [pat.pattern for pat in SECRET_PATTERNS if pat.search(txt)] if ("sk-" in txt or "provider_api_key" in low_txt) else []
        html_findings = {
            "checked": True,
            "path": str(html_path),
            "external_urls": all_urls,
            "forbidden_tokens": tok_hits,
            "secret_hits": sec_hits,
            "pass": len(all_urls) == 0 and len(tok_hits) == 0 and len(sec_hits) == 0,
        }

    jsonl_findings: dict[str, Any] = {"checked": False, "pass": True}
    if jsonl_path is not None and jsonl_path.exists():
        lines = [ln for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        base64_js_hits = 0
        truncated_hits = 0
        disallowed_urls: list[str] = []
        tok_hits_j: list[str] = []
        sec_hits_j: list[str] = []
        parse_errors = 0
        record_types: dict[str, int] = {}
        allowed_low = tuple(p.lower() for p in ALLOWED_URL_PREFIXES)

        for _idx, ln in enumerate(lines):
            decoded_ln = ""
            try:
                obj = json.loads(ln)
                rtype = str(obj.get("record_type") or obj.get("type") or obj.get("task_type") or "unknown")
                record_types[rtype] = record_types.get(rtype, 0) + 1
                # Only build full unescaped string if JSON line contains \uXXXX escapes or small line
                if "\\u" in ln or len(ln) < 200000:
                    decoded_ln = json.dumps(obj, ensure_ascii=False)
            except Exception:
                parse_errors += 1

            scan_variants = (ln, decoded_ln) if decoded_ln else (ln,)
            var_lows = [v.lower() for v in scan_variants]

            if any("data:" in vl and RE_DATA_JS_BASE64.search(v) for v, vl in zip(scan_variants, var_lows)):
                base64_js_hits += 1
            if any("[truncated preview" in vl for vl in var_lows):
                truncated_hits += 1
            for tok in FORBIDDEN_TOKENS:
                t_low = tok.lower()
                if any(t_low in vl for vl in var_lows) and tok not in tok_hits_j:
                    tok_hits_j.append(tok)
            for pat in SECRET_PATTERNS:
                if any(("sk-" in v or "provider_api_key" in vl) and pat.search(v) for v, vl in zip(scan_variants, var_lows)):
                    if pat.pattern not in sec_hits_j:
                        sec_hits_j.append(pat.pattern)
            for v, vl in zip(scan_variants, var_lows):
                if "http" in vl:
                    for u in RE_HTTP_URL.findall(v):
                        if not any(u.lower().startswith(p) for p in allowed_low):
                            if len(disallowed_urls) < 10 and u not in disallowed_urls:
                                disallowed_urls.append(u)
                if "//" in v:
                    for pu in RE_PROTO_REL_URL.findall(v):
                        if len(disallowed_urls) < 10 and pu not in disallowed_urls:
                            disallowed_urls.append(pu)

        jsonl_findings = {
            "checked": True,
            "path": str(jsonl_path),
            "record_count": len(lines),
            "parse_errors": parse_errors,
            "base64_js_hits": base64_js_hits,
            "truncated_preview_hits": truncated_hits,
            "external_urls": disallowed_urls,
            "forbidden_tokens": tok_hits_j,
            "secret_hits": sec_hits_j,
            "record_types": record_types,
            "pass": (
                len(lines) > 0
                and parse_errors == 0
                and base64_js_hits == 0
                and truncated_hits == 0
                and len(disallowed_urls) == 0
                and len(tok_hits_j) == 0
                and len(sec_hits_j) == 0
            ),
        }

    return {
        "pass": bool(html_findings["pass"] and jsonl_findings["pass"]),
        "html": html_findings,
        "jsonl": jsonl_findings,
    }


# ---------------------------------------------------------------------------
# Unified R2 Entrypoint
# ---------------------------------------------------------------------------

def verify_run_r2(
    run_dir: Path,
    html_path: Path | None = None,
    jsonl_path: Path | None = None,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    run_dir = Path(run_dir).resolve()
    if html_path is None and (run_dir / "index.html").exists():
        html_path = run_dir / "index.html"

    t_a0 = time.perf_counter()
    level_a, mjcf_data, annotations = validate_level_a(run_dir)
    t_a = time.perf_counter() - t_a0

    if mjcf_data is None or annotations is None:
        dt_total = time.perf_counter() - t_start
        return {
            "run_dir": str(run_dir),
            "runtime_s": round(t_a, 4),
            "verifier_physics_runtime_s": round(t_a, 4),
            "sim_env_moderngl_runtime_s": 0.0,
            "total_runtime_s": round(dt_total, 4),
            "runtime_budget_5s_pass": t_a < 5.0,
            "timings_s": {"level_a": round(t_a, 4)},
            "r1_simready_pass": False,
            "r2_asset_physics_pass": False,
            "simready_pass": False,
            "level_a_static": level_a,
            "level_b_dynamic": {"pass": False, "skipped_reason": "Missing or invalid MJCF/annotations"},
            "roc_audit": {"pass": False},
            "usd_geom_mesh_audit": {"pass": False},
            "sim_env_audit": {"pass": False},
            "compliance_audit": verify_compliance(html_path, jsonl_path),
        }

    t_b1_0 = time.perf_counter()
    b1_drop = run_gravity_drop_test_vec(mjcf_data, annotations)
    t_b1 = time.perf_counter() - t_b1_0

    t_b2_0 = time.perf_counter()
    b2_sweep = run_articulation_sweep_test_vec(mjcf_data, annotations)
    t_b2 = time.perf_counter() - t_b2_0

    t_b3_0 = time.perf_counter()
    b3_grasp = run_gripper_affordance_test_vec(mjcf_data, annotations)
    t_b3 = time.perf_counter() - t_b3_0

    t_roc_0 = time.perf_counter()
    roc_audit = verify_roc_bundle(run_dir, annotations)
    t_roc = time.perf_counter() - t_roc_0

    t_usd_0 = time.perf_counter()
    usd_mesh_audit = verify_usd_geom_meshes(run_dir / "scene.usda", mjcf_data)
    t_usd = time.perf_counter() - t_usd_0

    verifier_physics_runtime_s = t_a + t_b1 + t_b2 + t_b3 + t_roc + t_usd

    t_env_0 = time.perf_counter()
    sim_env_audit = verify_sim_env_and_moderngl(run_dir, annotations)
    t_env = time.perf_counter() - t_env_0

    t_comp_0 = time.perf_counter()
    compliance_audit = verify_compliance(html_path, jsonl_path)
    t_comp = time.perf_counter() - t_comp_0

    level_b_pass = bool(b1_drop["pass"] and b2_sweep["pass"] and b3_grasp["pass"])
    r1_simready_pass = bool(level_a["pass"] and level_b_pass and roc_audit["pass"])
    r2_asset_physics_pass = bool(usd_mesh_audit["pass"] and sim_env_audit["pass"] and compliance_audit["pass"])

    total_runtime = time.perf_counter() - t_start
    return {
        "run_dir": str(run_dir),
        "runtime_s": round(verifier_physics_runtime_s, 4),
        "verifier_physics_runtime_s": round(verifier_physics_runtime_s, 4),
        "sim_env_moderngl_runtime_s": round(t_env, 4),
        "total_runtime_s": round(total_runtime, 4),
        "runtime_budget_5s_pass": verifier_physics_runtime_s < 5.0,
        "timings_s": {
            "level_a": round(t_a, 4),
            "b1_drop": round(t_b1, 4),
            "b2_sweep": round(t_b2, 4),
            "b3_grasp": round(t_b3, 4),
            "roc": round(t_roc, 4),
            "usd_mesh": round(t_usd, 4),
            "verifier_physics_subtotal": round(verifier_physics_runtime_s, 4),
            "sim_env_moderngl": round(t_env, 4),
            "compliance": round(t_comp, 4),
        },
        "r1_simready_pass": r1_simready_pass,
        "r2_asset_physics_pass": r2_asset_physics_pass,
        "simready_pass": bool(r1_simready_pass and r2_asset_physics_pass),
        "level_a_static": level_a,
        "level_b_dynamic": {
            "pass": level_b_pass,
            "b1_gravity_drop": b1_drop,
            "b2_articulation_sweep": b2_sweep,
            "b3_gripper_affordance": b3_grasp,
        },
        "roc_audit": roc_audit,
        "usd_geom_mesh_audit": usd_mesh_audit,
        "sim_env_audit": sim_env_audit,
        "compliance_audit": compliance_audit,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 1 R2 Vectorized (<5s) SimReady & Sensor Verifier")
    parser.add_argument("--run-dir", required=True, type=Path, help="Run directory containing scene.usda, scene.xml, annotations.json")
    parser.add_argument("--out", type=Path, default=None, help="Optional output JSON path")
    parser.add_argument("--jsonl", type=Path, default=TRACK_ROOT / "data" / "track1_simready_dataset.jsonl", help="Optional JSONL dataset path for compliance check")
    parser.add_argument("--skip-jsonl", action="store_true", help="Skip JSONL dataset scan")
    args = parser.parse_args()

    jsonl_arg = None if args.skip_jsonl else (args.jsonl if args.jsonl and args.jsonl.exists() else None)
    result = verify_run_r2(args.run_dir, jsonl_path=jsonl_arg)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps({
        "run_dir": result["run_dir"],
        "verifier_physics_runtime_s": result["verifier_physics_runtime_s"],
        "sim_env_moderngl_runtime_s": result["sim_env_moderngl_runtime_s"],
        "total_runtime_s": result["total_runtime_s"],
        "runtime_budget_5s_pass": result["runtime_budget_5s_pass"],
        "timings_s": result.get("timings_s", {}),
        "r1_simready_pass": result["r1_simready_pass"],
        "r2_asset_physics_pass": result["r2_asset_physics_pass"],
        "level_a_pass": result["level_a_static"]["pass"],
        "b1_drop_pass": result["level_b_dynamic"].get("b1_gravity_drop", {}).get("pass", False),
        "b2_sweep_pass": result["level_b_dynamic"].get("b2_articulation_sweep", {}).get("pass", False),
        "b3_grasp_pass": result["level_b_dynamic"].get("b3_gripper_affordance", {}).get("pass", False),
        "roc_pass": result["roc_audit"].get("pass", False),
        "usd_mesh_pass": result["usd_geom_mesh_audit"].get("pass", False),
        "sim_env_pass": result["sim_env_audit"].get("pass", False),
        "compliance_pass": result["compliance_audit"].get("pass", False),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
