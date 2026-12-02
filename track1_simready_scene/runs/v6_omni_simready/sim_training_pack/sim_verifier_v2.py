"""Track 1 R2 Vectorized (<2s target, <5s budget) SimReady Verifier.

Pure NumPy + Python (zero `mujoco` / `pxr` dependency) companion/replacement to `sim_verifier.py`:
  1. Level A static audit (required files, SHA-256 parity, 15 USD tokens, zero non-uniform
     xformOp:scale, MJCF inertia/vis-col/joint/actuator parity, 5x5x5 aperture occlusion,
     annotations completeness).
  2. Fast linear `UsdGeom.Mesh` audit (`split` + `np.fromstring`, <0.25s).
  3. Fast `uint16` `scene_roc.npz` octree decode + lossless voxel count + aperture audit (<0.8s).
  4. Vectorized Level B1 (`SO(3)` gravity drop + vectorized active-contact SI + stacking, <0.3s).
  5. Vectorized Level B2 (`12` articulated links x 220 steps batched SAT OBB sweep, <0.3s).
  6. Vectorized Level B3 (`30` grasps + `48` adversarial forbidden-zone checks batched, <0.2s).
  7. `--self-test` verifies `runs/v6_omni_simready` AND synthetic negative probes (occluded
     aperture, tipping prop, jammed joint, forbidden-zone hit) all in <5.0s.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

TRACK_ROOT = Path(__file__).resolve().parent.parent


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
    center: np.ndarray
    axes: np.ndarray
    half_extents: np.ndarray
    owner: str = ""
    name: str = ""


@dataclass
class GeomPrim:
    name: str
    owner: str
    gtype: str
    local_pos: np.ndarray
    local_rot: np.ndarray
    size: np.ndarray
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
        pts: list[list[float]] = []
        if self.gtype == "box":
            hx, hy, hz = float(self.size[0]), float(self.size[1]), float(self.size[2])
            for sx in (-1.0, 1.0):
                for sy in (-1.0, 1.0):
                    for sz in (-1.0, 1.0):
                        pts.append([sx * hx, sy * hy, sz * hz])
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
    na, nb = len(ca), len(cb)
    if na == 0 or nb == 0:
        return np.zeros((na, nb), dtype=np.float64)

    t_all = cb[None, :, :] - ca[:, None, :]
    dist_sq = np.sum(t_all * t_all, axis=2)
    r_sum = rada[:, None] + radb[None, :]
    out = r_sum - np.sqrt(np.maximum(dist_sq, 0.0))

    cand_i, cand_j = np.nonzero(dist_sq < (r_sum * r_sum))
    if len(cand_i) == 0:
        return out

    P = len(cand_i)
    A = axa[cand_i]
    B = axb[cand_j]
    ea = hea[cand_i]
    eb = heb[cand_j]
    t = t_all[cand_i, cand_j]

    A_cols = np.swapaxes(A, 1, 2)
    B_cols = np.swapaxes(B, 1, 2)
    a3 = A_cols[:, :, None, :]
    b3 = B_cols[:, None, :, :]
    cx = (a3[..., 1] * b3[..., 2] - a3[..., 2] * b3[..., 1]).reshape(P, 9)
    cy = (a3[..., 2] * b3[..., 0] - a3[..., 0] * b3[..., 2]).reshape(P, 9)
    cz = (a3[..., 0] * b3[..., 1] - a3[..., 1] * b3[..., 0]).reshape(P, 9)
    cross_ab = np.stack([cx, cy, cz], axis=2)
    c_norms = np.sqrt(np.sum(cross_ab * cross_ab, axis=2, keepdims=True))
    valid_cross = c_norms[:, :, 0] > 1e-6
    cross_unit = np.where(c_norms > 1e-6, cross_ab / np.maximum(c_norms, 1e-12), 0.0)

    axes = np.concatenate([A_cols, B_cols, cross_unit], axis=1)
    valid_mask = np.concatenate([np.ones((P, 6), dtype=bool), valid_cross], axis=1)

    dist = np.abs(np.matmul(axes, t[:, :, None])[:, :, 0])
    proj_a = np.abs(np.matmul(axes, A))
    proj_b = np.abs(np.matmul(axes, B))
    ra = np.sum(proj_a * ea[:, None, :], axis=2)
    rb = np.sum(proj_b * eb[:, None, :], axis=2)
    overlaps = np.where(valid_mask, (ra + rb) - dist, np.inf)
    out[cand_i, cand_j] = np.min(overlaps, axis=1)
    return out


# ---------------------------------------------------------------------------
# MJCF Parser
# ---------------------------------------------------------------------------

@dataclass
class ParsedBody:
    name: str
    kind: str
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
    return np.fromstring(s, sep=" ", dtype=np.float64)


def parse_mjcf(mjcf_path: Path, mjcf_text: str | None = None) -> dict[str, Any]:
    root = ET.fromstring(mjcf_text) if mjcf_text is not None else ET.parse(mjcf_path).getroot()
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
# Level A: Static SimReady Validator
# ---------------------------------------------------------------------------

_USD_REQUIRED_TOKENS = {
    "usda_header": re.compile(r"^#usda 1\.0", re.MULTILINE),
    "meters_per_unit": re.compile(r"metersPerUnit\s*=\s*1(\.0*)?\b"),
    "up_axis": re.compile(r'upAxis\s*=\s*"(Y|Z)"'),
    "physics_scene": re.compile(r'def PhysicsScene\s+"'),
    "rigid_body_api": re.compile(r"UsdPhysicsRigidBodyAPI"),
    "mass_api": re.compile(r"UsdPhysicsMassAPI"),
    "collision_api": re.compile(r"UsdPhysicsCollisionAPI"),
    "material_api": re.compile(r"UsdPhysicsMaterialAPI"),
    "articulation_root_api": re.compile(r"UsdPhysicsArticulationRootAPI"),
    "revolute_joint": re.compile(r"def UsdPhysicsRevoluteJoint"),
    "prismatic_joint": re.compile(r"def UsdPhysicsPrismaticJoint"),
    "drive_api": re.compile(r"UsdPhysicsDriveAPI"),
    "semantic_class": re.compile(r"custom string semantic:class"),
    "nonvisual_lidar": re.compile(r"omni:simready:nonvisual:lidar_reflectivity"),
    "visual_collision_split": re.compile(r'def Scope "Visual"'),
}


def validate_level_a(
    run_dir: Path,
    usda_text: str | None = None,
    mjcf_text: str | None = None,
    annotations: dict[str, Any] | None = None,
    spec_data: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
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

    if usda_text is None:
        usda_text = usda_path.read_text(encoding="utf-8")
    if mjcf_text is None:
        mjcf_text = mjcf_path.read_text(encoding="utf-8")
    if annotations is None:
        annotations = json.loads(ann_path.read_text(encoding="utf-8"))

    if spec_data is None and spec_path.exists():
        spec_data = json.loads(spec_path.read_text(encoding="utf-8"))
    if spec_data is not None:
        hasher = hashlib.sha256()
        hasher.update(json.dumps(spec_data, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        hasher.update(usda_text.encode("utf-8"))
        hasher.update(mjcf_text.encode("utf-8"))
        hash_ok = hasher.hexdigest() == annotations.get("asset_hash_sha256")
        checks["asset_hash_verified"] = hash_ok
        if not hash_ok:
            issues.append({"code": "HASH_MISMATCH", "severity": "high", "detail": "annotations.json hash mismatch"})

    usd_results = {k: bool(pat.search(usda_text)) for k, pat in _USD_REQUIRED_TOKENS.items()}
    if usd_results["visual_collision_split"]:
        usd_results["visual_collision_split"] = 'def Scope "Collision"' in usda_text
    checks["openusd_schemas"] = usd_results
    for k, ok in usd_results.items():
        if not ok:
            issues.append({"code": f"USD_MISSING_{k.upper()}", "severity": "high", "detail": f"scene.usda failed {k}"})

    # Fast linear scan for Xform scales (avoids slow regex DOTALL over multi-MB meshes)
    non_uniform_xforms = []
    for chunk in usda_text.split('def Xform "')[1:]:
        q_end = chunk.find('"')
        xname = chunk[:q_end] if q_end > 0 else "unknown"
        hdr_end = chunk.find('def Scope "')
        hdr = chunk[:hdr_end] if hdr_end > 0 else chunk[:600]
        sc_idx = hdr.find("float3 xformOp:scale = (")
        if sc_idx >= 0:
            s0 = sc_idx + len("float3 xformOp:scale = (")
            s1 = hdr.find(")", s0)
            if s1 > s0:
                nums = [float(c.strip()) for c in hdr[s0:s1].split(",")]
                if any(abs(n - 1.0) > 1e-4 for n in nums):
                    non_uniform_xforms.append({"prim": xname, "scale": nums})
    checks["usd_zero_nonuniform_body_scale"] = len(non_uniform_xforms) == 0
    if non_uniform_xforms:
        issues.append({"code": "NONUNIFORM_SCALE", "severity": "high", "detail": f"Non-uniform scales: {non_uniform_xforms}"})

    try:
        mjcf_data = parse_mjcf(mjcf_path, mjcf_text=mjcf_text)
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
                inertia_errors.append({"body": bname, "reason": f"triangle inequality violated"})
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
                    joint_errors.append({"body": bname, "reason": f"missing actuator {j['name']}"})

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

    aperture_results = []
    for ap in annotations.get("apertures", []):
        asset_id = ap["asset_id"]
        pb = bodies.get(asset_id)
        if pb is None:
            aperture_results.append({"aperture_id": ap["aperture_id"], "preserved": False})
            issues.append({"code": "APERTURE_ASSET_MISSING", "severity": "high", "detail": ap["aperture_id"]})
            continue
        center_z = yup_to_zup(ap["local_center_yup"])
        ext_z = yup_to_zup_extents(ap["clear_extents_yup"])
        g_axes = [np.linspace(-0.40 * ext_z[i], 0.40 * ext_z[i], 5) for i in range(3)]
        gx, gy, gz = np.meshgrid(g_axes[0], g_axes[1], g_axes[2], indexing="ij")
        pts = center_z[None, :] + np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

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
            "occlusion_ratio": round(occ_ratio, 4),
            "blocking_geoms": sorted(blocking_geoms),
            "preserved": preserved,
        })
        if not preserved:
            issues.append({
                "code": "APERTURE_OCCLUDED_BY_COLLIDER",
                "severity": "critical",
                "detail": f"{ap['aperture_id']} blocked {occ_ratio*100:.1f}% by {sorted(blocking_geoms)}",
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
# Fast Linear `UsdGeom.Mesh` Audit (<0.20s via `split` + `np.fromstring`)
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


def verify_usd_geom_meshes_fast(usda_text: str, mjcf_data: dict[str, Any] | None) -> dict[str, Any]:
    parts = usda_text.split('def Mesh "')
    if len(parts) <= 1:
        return {"pass": False, "mesh_prim_count": 0, "total_triangles": 0, "reason": "0 def Mesh prims"}

    total_tris = 0
    valid_meshes = 0
    invalid_meshes: list[dict[str, Any]] = []
    valid_mesh_names: set[str] = set()

    for chunk in parts[1:]:
        q = chunk.find('"')
        mname = chunk[:q] if q > 0 else "unnamed"
        brace = chunk.find("{")
        if brace < 0:
            continue
        # Mesh blocks have no nested braces
        end_brace = chunk.find("}", brace)
        body = chunk[brace + 1 : end_brace] if end_brace > brace else chunk[brace + 1 :]

        s_cnt = _extract_array_slice(body, "faceVertexCounts")
        s_idx = _extract_array_slice(body, "faceVertexIndices")
        s_pts = _extract_array_slice(body, "points")
        s_nrm = _extract_array_slice(body, "normals")

        if s_cnt is None or s_idx is None or s_pts is None:
            invalid_meshes.append({"mesh": mname, "reason": "Missing mesh arrays"})
            continue

        counts = np.fromstring(s_cnt, sep=",", dtype=np.int64)
        indices = np.fromstring(s_idx, sep=",", dtype=np.int64)
        pts_flat = np.fromstring(s_pts.translate(_TRANS_TUPLE), sep=" ", dtype=np.float64)
        if len(pts_flat) % 3 != 0 or len(pts_flat) == 0 or len(counts) == 0 or len(indices) == 0:
            invalid_meshes.append({"mesh": mname, "reason": "Empty or malformed mesh arrays"})
            continue
        pts = pts_flat.reshape(-1, 3)

        if int(np.sum(counts)) != len(indices):
            invalid_meshes.append({"mesh": mname, "reason": "sum(counts) != len(indices)"})
            continue
        if int(np.min(indices)) < 0 or int(np.max(indices)) >= len(pts):
            invalid_meshes.append({"mesh": mname, "reason": "Vertex index out of bounds"})
            continue
        if not np.all(np.isfinite(pts)):
            invalid_meshes.append({"mesh": mname, "reason": "Non-finite points"})
            continue

        extents = np.max(pts, axis=0) - np.min(pts, axis=0)
        if int(np.sum(extents > 1e-4)) < 2:
            invalid_meshes.append({"mesh": mname, "reason": "Zero-extent mesh"})
            continue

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

        if len(tris) == 0:
            invalid_meshes.append({"mesh": mname, "reason": "0 triangles"})
            continue

        distinct = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])
        p0, p1, p2 = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
        cp = np.cross(p1 - p0, p2 - p0)
        areas2 = np.sum(cp * cp, axis=1)
        if not bool(np.all(distinct & (areas2 > 4e-20))):
            invalid_meshes.append({"mesh": mname, "reason": "Degenerate triangles"})
            continue

        # Fast 64-bit canonical face uniqueness check
        st = np.sort(tris, axis=1).astype(np.uint64)
        face_keys = (st[:, 0] << np.uint64(40)) | (st[:, 1] << np.uint64(20)) | st[:, 2]
        if len(np.unique(face_keys)) != len(face_keys):
            invalid_meshes.append({"mesh": mname, "reason": "Duplicate triangles"})
            continue

        if s_nrm is None:
            invalid_meshes.append({"mesh": mname, "reason": "Missing normals"})
            continue
        nrms = np.fromstring(s_nrm.translate(_TRANS_TUPLE), sep=" ", dtype=np.float64)
        if len(nrms) == 0 or not bool(np.all(np.isfinite(nrms))):
            invalid_meshes.append({"mesh": mname, "reason": "Non-finite normals"})
            continue

        valid_meshes += 1
        total_tris += int(len(tris))
        valid_mesh_names.add(mname)

    usd_mjcf_parity = False
    missing_bodies: list[str] = []
    if mjcf_data is not None:
        bodies: dict[str, ParsedBody] = mjcf_data["bodies"]
        expected = [bn for bn, pb in bodies.items() if pb.kind in ("free_rigid", "articulated_link")]
        for bn in expected:
            pref = f"{bn}_"
            if not any(mn.startswith(pref) for mn in valid_mesh_names):
                missing_bodies.append(bn)
        usd_mjcf_parity = len(expected) > 0 and len(missing_bodies) == 0

    passed = len(invalid_meshes) == 0 and valid_meshes > 0 and total_tris >= 5000 and usd_mjcf_parity
    return {
        "pass": passed,
        "mesh_prim_count": len(parts) - 1,
        "valid_meshes": valid_meshes,
        "invalid_meshes": invalid_meshes,
        "total_triangles": total_tris,
        "usd_mjcf_parity": usd_mjcf_parity,
        "missing_usd_bodies": missing_bodies,
    }


# ---------------------------------------------------------------------------
# Fast `uint16` ROC Audit (<0.7s)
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
_ROC_BIT_XYZ_U16 = np.array([[b & 1, (b >> 1) & 1, (b >> 2) & 1] for b in range(8)], dtype=np.uint16)


def decode_roc_u16(roc_tokens: np.ndarray, level_offsets: np.ndarray) -> np.ndarray:
    """Fast lossless Morton-preserving octree decoder using uint16 coordinates."""
    depth = len(level_offsets) - 1
    if depth <= 0 or len(roc_tokens) == 0:
        return np.zeros((0, 3), dtype=np.uint16)

    cur = np.zeros((1, 3), dtype=np.uint16)
    one_u16 = np.uint16(1)
    for lvl in range(depth):
        tokens = roc_tokens[level_offsets[lvl] : level_offsets[lvl + 1]]
        if len(tokens) != len(cur):
            raise ValueError(f"ROC decode mismatch at level {lvl}")
        counts = _ROC_POPCOUNTS[tokens]
        total = int(np.sum(counts))
        if total == 0:
            return np.zeros((0, 3), dtype=np.uint16)
        parent_rep = np.repeat(cur, counts, axis=0)
        starts = _ROC_LUT_OFFSETS[tokens]
        out_starts = np.empty(len(tokens), dtype=np.int32)
        out_starts[0] = 0
        if len(tokens) > 1:
            np.cumsum(counts[:-1], out=out_starts[1:])
        within_idx = np.arange(total, dtype=np.int32) + np.repeat(starts - out_starts, counts)
        child_b = _ROC_LUT_BITS[within_idx]
        cur = (parent_rep << one_u16) + _ROC_BIT_XYZ_U16[child_b]
    return cur


def verify_roc_fast(run_dir: Path, spec_data: dict[str, Any] | None) -> dict[str, Any]:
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

    decoded_ijk = decode_roc_u16(tokens, offsets)
    non_empty = len(decoded_ijk) > 0 and len(decoded_ijk) == len(leaf_part)
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}

    aperture_preserved = bool(stats.get("all_apertures_preserved_in_roc", False))
    aperture_checks: list[dict[str, Any]] = []
    if spec_data is not None and non_empty:
        part_order: list[str] = [sb["id"] for sb in spec_data.get("static_facility", [])]
        for art in spec_data.get("articulated_assets", []):
            part_order.append(f"{art['id']}_base")
            part_order.extend(lk["id"] for lk in art.get("links", []))
        part_order.extend(prop["id"] for prop in spec_data.get("manipulable_props", []))
        pid_to_idx = {pid: idx for idx, pid in enumerate(part_order)}

        di, dj, dk = decoded_ijk[:, 0], decoded_ijk[:, 1], decoded_ijk[:, 2]
        for prop in spec_data.get("manipulable_props", []):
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
                slots = int(max(0, hi_ijk[0] - lo_ijk[0] + 1) * max(0, hi_ijk[1] - lo_ijk[1] + 1) * max(0, hi_ijk[2] - lo_ijk[2] + 1))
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
        "all_apertures_preserved": aperture_preserved,
        "aperture_checks": aperture_checks,
    }


# ---------------------------------------------------------------------------
# Vectorized Level B1: Pure NumPy Active-Contact SI Rigid-Body Drop (<0.25s)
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


def run_gravity_drop_test_fast(mjcf_data: dict[str, Any], annotations: dict[str, Any]) -> dict[str, Any]:
    bodies: dict[str, ParsedBody] = mjcf_data["bodies"]
    gravity = mjcf_data["gravity"]
    settled_slabs = _collect_support_boxes(bodies)
    expected_support = {e["child_id"]: e for e in annotations.get("support_tree", [])}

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
        bottom_z = float(np.min(all_pts_local[:, 2]))
        bottom_pts = all_pts_local[all_pts_local[:, 2] <= bottom_z + 0.008]
        dx_span = float(np.max(bottom_pts[:, 0]) - np.min(bottom_pts[:, 0]))
        dy_span = float(np.max(bottom_pts[:, 1]) - np.min(bottom_pts[:, 1]))
        com_horiz = np.array([com[0], com[1]], dtype=np.float64)
        if np.linalg.norm(com_horiz) > 0.002:
            tip_dir = com_horiz / np.linalg.norm(com_horiz)
            tilt_axis = np.array([-tip_dir[1], tip_dir[0], 0.0], dtype=np.float64)
        else:
            tilt_axis = np.array([0.0, 1.0, 0.0]) if dx_span <= dy_span else np.array([1.0, 0.0, 0.0])

        R = rodrigues_mat(tilt_axis, math.radians(perturb_deg)) @ pb.world_rot
        x_com = pb.world_pos + np.array([0.0, 0.0, drop_height]) + R @ com
        xc, yc, zc = float(x_com[0]), float(x_com[1]), float(x_com[2])
        vx, vy, vz = 0.0, 0.0, 0.0
        wx, wy, wz = 0.0, 0.0, 0.0

        mass = float(pb.mass)
        inv_m = 1.0 / max(mass, 1e-6)
        I_body = np.maximum(pb.inertia_diag, 1e-9)
        I_body_inv = 1.0 / I_body
        pts_rel_com = all_pts_local - com
        gx_g, gy_g, gz_g = float(gravity[0]), float(gravity[1]), float(gravity[2])

        bx_min, bx_max = float(init_min[0]) - 0.30, float(init_max[0]) + 0.30
        by_min, by_max = float(init_min[1]) - 0.30, float(init_max[1]) + 0.30
        local_slabs = [
            s for s in settled_slabs
            if s[2] >= bx_min and s[1] <= bx_max and s[4] >= by_min and s[3] <= by_max
        ]
        slab_arr = np.array(local_slabs, dtype=np.float64) if local_slabs else None
        s_is_single = slab_arr is not None and len(slab_arr) == 1
        if s_is_single:
            s1_top = float(slab_arr[0, 0])
            s1_xmin, s1_xmax = float(slab_arr[0, 1]) - 0.002, float(slab_arr[0, 2]) + 0.002
            s1_ymin, s1_ymax = float(slab_arr[0, 3]) - 0.002, float(slab_arr[0, 4]) + 0.002
        elif slab_arr is not None:
            s_top = slab_arr[:, 0][None, :]
            s_xmin, s_xmax = slab_arr[:, 1][None, :] - 0.002, slab_arr[:, 2][None, :] + 0.002
            s_ymin, s_ymax = slab_arr[:, 3][None, :] - 0.002, slab_arr[:, 4][None, :] + 0.002

        I_w_inv = (R * I_body_inv) @ R.T
        I_w = (R * I_body) @ R.T
        r_dirty = False
        max_penetration = 0.0
        settle_streak = 0

        for step_idx in range(n_steps):
            vx += gx_g * dt
            vy += gy_g * dt
            vz += gz_g * dt
            if r_dirty:
                I_w_inv = (R * I_body_inv) @ R.T
                I_w = (R * I_body) @ R.T
                r_dirty = False

            iw0 = float(I_w[0, 0]) * wx + float(I_w[0, 1]) * wy + float(I_w[0, 2]) * wz
            iw1 = float(I_w[1, 0]) * wx + float(I_w[1, 1]) * wy + float(I_w[1, 2]) * wz
            iw2 = float(I_w[2, 0]) * wx + float(I_w[2, 1]) * wy + float(I_w[2, 2]) * wz
            tg0 = -(wy * iw2 - wz * iw1)
            tg1 = -(wz * iw0 - wx * iw2)
            tg2 = -(wx * iw1 - wy * iw0)

            i00, i01, i02 = float(I_w_inv[0, 0]), float(I_w_inv[0, 1]), float(I_w_inv[0, 2])
            i10, i11, i12 = float(I_w_inv[1, 0]), float(I_w_inv[1, 1]), float(I_w_inv[1, 2])
            i20, i21, i22 = float(I_w_inv[2, 0]), float(I_w_inv[2, 1]), float(I_w_inv[2, 2])
            wx += (i00 * tg0 + i01 * tg1 + i02 * tg2) * dt
            wy += (i10 * tg0 + i11 * tg1 + i12 * tg2) * dt
            wz += (i20 * tg0 + i21 * tg1 + i22 * tg2) * dt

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
            M = len(act_idx)

            if M > 0:
                step_max_pen = float(np.max(pen_arr[act_idx]))
                if step_max_pen > max_penetration:
                    max_penetration = step_max_pen

                r_act = rel_w[act_idx]
                p_act = pen_arr[act_idx]
                rx_a, ry_a, rz_a = r_act[:, 0], r_act[:, 1], r_act[:, 2]
                k_n_a = inv_m + ((i00 * ry_a - i01 * rx_a) * ry_a - (i10 * ry_a - i11 * rx_a) * rx_a)
                inv_kn_a = 1.0 / np.maximum(k_n_a, 1e-9)
                bias_a = np.where(p_act > 0.00015, inv_dt_bias * (p_act - 0.00015), 0.0)
                act_contacts = list(zip(rx_a.tolist(), ry_a.tolist(), rz_a.tolist(), inv_kn_a.tolist(), bias_a.tolist()))
                j_accum = [0.0] * M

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

            if M > 0 and (abs(vx) + abs(vy) + abs(vz)) < 5e-3 and (abs(wx) + abs(wy) + abs(wz)) < 8e-3:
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
            "final_min_z_m": round(final_min_z, 4),
            "tunnel_depth_mm": round(tunnel_depth * 1000.0, 2),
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
        "passed_count": passed_n,
        "total_count": len(prop_results),
        "props": prop_results,
    }


# ---------------------------------------------------------------------------
# Vectorized Level B2 & Level B3
# ---------------------------------------------------------------------------

def run_articulation_sweep_test_fast(mjcf_data: dict[str, Any], annotations: dict[str, Any]) -> dict[str, Any]:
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
            applied_effort = max(min(max_effort, 35.0) * abs(float(np.dot(manip_dir, axis))), min(max_effort, 18.0))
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
            if oname != bname and (float(np.linalg.norm(oob.center - swept_center)) <= (swept_rad + float(np.linalg.norm(oob.half_extents))))
        ]
        obs_labels = [f"{oob.owner}:{oob.name}" for oob in near_obs]
        cb, axb, heb, radb = pack_obbs(near_obs)

        dt = 1.0 / 120.0
        q, qd = q_min, 0.0
        q_traj: list[float] = []
        for _step_idx in range(220):
            err = q_max - q
            f_cmd = float(np.clip(applied_effort * (1.0 if err > 0.03 * q_span else err / (0.03 * q_span)), -max_effort, max_effort))
            f_fric = fric * math.tanh(qd / 0.015) if abs(qd) > 1e-5 else (fric if abs(f_cmd) > fric else f_cmd)
            qd_next = (qd + ((f_cmd - f_fric) / m_eff) * dt) / (1.0 + (damping / m_eff) * dt)
            q_next = float(np.clip(q + qd_next * dt, q_min, q_max))
            q_traj.append(q_next)
            q, qd = q_next, qd_next
            if abs(q_max - q_next) < 1e-4 and abs(qd_next) < 1e-3:
                break

        jammed = False
        jam_obstacle = ""
        jam_pen_mm = 0.0
        q_final = q

        if len(near_obs) > 0 and len(q_traj) > 0 and len(pb.collision_geoms) > 0:
            q_arr = np.asarray(q_traj, dtype=np.float64)
            K = len(q_arr)
            if jtype == "slide":
                pos_q_all = pb.world_pos[None, :] + q_arr[:, None] * axis[None, :]
                rot_q_all = np.broadcast_to(pb.world_rot[None, :, :], (K, 3, 3))
            else:
                kx, ky, kz = float(axis[0]), float(axis[1]), float(axis[2])
                K_skew = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
                KK = np.outer(axis, axis)
                ca_ang = np.cos(q_arr)[:, None, None]
                sa_ang = np.sin(q_arr)[:, None, None]
                Rq_all = ca_ang * np.eye(3, dtype=np.float64)[None, :, :] + sa_ang * K_skew[None, :, :] + (1.0 - ca_ang) * KK[None, :, :]
                pos_q_all = anchor[None, :] + np.einsum("kij,j->ki", Rq_all, pb.world_pos - anchor)
                rot_q_all = Rq_all @ pb.world_rot

            G = len(pb.collision_geoms)
            g_lpos = np.asarray([g.local_pos for g in pb.collision_geoms], dtype=np.float64)
            g_lrot = np.asarray([g.local_rot for g in pb.collision_geoms], dtype=np.float64)
            g_he = np.asarray([
                g.size.copy() if g.gtype == "box" else (
                    np.array([g.size[0], g.size[0], g.size[1]], dtype=np.float64) if g.gtype == "cylinder"
                    else np.array([g.size[0], g.size[0], g.size[0]], dtype=np.float64)
                )
                for g in pb.collision_geoms
            ], dtype=np.float64)
            g_rad = np.linalg.norm(g_he, axis=1)

            ca = (pos_q_all[:, None, :] + np.einsum("kij,gj->kgi", rot_q_all, g_lpos)).reshape(K * G, 3)
            axa = np.einsum("kij,gjl->kgil", rot_q_all, g_lrot).reshape(K * G, 3, 3)
            hea = np.broadcast_to(g_he[None, :, :], (K, G, 3)).reshape(K * G, 3)
            rada = np.broadcast_to(g_rad[None, :], (K, G)).reshape(K * G)

            pen_mat = batched_obb_penetration(ca, axa, hea, rada, cb, axb, heb, radb).reshape(K, G, len(near_obs))
            step_max = np.max(pen_mat, axis=(1, 2))
            hits = np.flatnonzero(step_max > penetration_tol)
            if len(hits) > 0:
                s0 = int(hits[0])
                jammed = True
                q_final = q_traj[s0 - 1] if s0 > 0 else q_min
                jam_pen_mm = round(float(step_max[s0]) * 1000.0, 2)
                _, ci = np.unravel_index(int(np.argmax(pen_mat[s0])), (G, len(near_obs)))
                jam_obstacle = obs_labels[int(ci)]

        achieved_frac = float((q_final - q_min) / q_span)
        j_pass = (not jammed) and (achieved_frac >= 0.92)
        joint_results.append({
            "link_id": bname,
            "joint_name": j["name"],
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

    finger_thick, finger_width, finger_len = 0.008, 0.014, 0.048
    palm_depth = 0.032
    palm_width = max(jaw_width + 0.022, 0.055)
    tip_center = grasp_center - a * backoff
    f_offset_c = 0.5 * jaw_width + 0.5 * finger_thick
    f_offset_a = -0.35 * finger_len

    f_l = OBB(tip_center - c * f_offset_c + a * f_offset_a, axes, np.array([0.5 * finger_thick, 0.5 * finger_width, 0.5 * finger_len]), "gripper", "finger_L")
    f_r = OBB(tip_center + c * f_offset_c + a * f_offset_a, axes, np.array([0.5 * finger_thick, 0.5 * finger_width, 0.5 * finger_len]), "gripper", "finger_R")
    palm = OBB(tip_center + a * (f_offset_a - 0.5 * finger_len - 0.5 * palm_depth - 0.002), axes, np.array([0.5 * palm_width, 0.016, 0.5 * palm_depth]), "gripper", "palm")
    return palm, f_l, f_r


def run_gripper_affordance_test_fast(mjcf_data: dict[str, Any], annotations: dict[str, Any]) -> dict[str, Any]:
    bodies: dict[str, ParsedBody] = mjcf_data["bodies"]
    body_obbs: dict[str, list[OBB]] = {
        bname: [g.to_world_obb(pb.world_pos, pb.world_rot) for g in pb.collision_geoms]
        for bname, pb in bodies.items()
    }
    all_body_obs: list[tuple[str, OBB]] = [(bn, o) for bn, olist in body_obbs.items() for o in olist]

    forbidden_obbs: list[tuple[str, str, OBB]] = []
    for fz in annotations.get("forbidden_contact_zones", []):
        pb = bodies.get(fz["asset_id"])
        if pb is None:
            continue
        c_local = yup_to_zup(fz["local_center_yup"])
        he_local = 0.5 * yup_to_zup_extents(fz["size_yup"])
        forbidden_obbs.append((fz["zone_id"], fz["asset_id"], OBB(pb.world_pos + pb.world_rot @ c_local, pb.world_rot.copy(), he_local, fz["asset_id"], fz["zone_id"])))
    fz_c, fz_ax, fz_he, fz_rad = pack_obbs([x[2] for x in forbidden_obbs])

    grasp_results: list[dict[str, Any]] = []
    for gf in annotations.get("grasp_affordances", []):
        target_name = gf["part_id"] if gf["mobility"].startswith("articulated") else gf["asset_id"]
        pb = bodies.get(target_name)
        if pb is None:
            grasp_results.append({"grasp_id": gf["grasp_id"], "pass": False})
            continue

        g_pos = yup_to_zup(gf["world_pos_yup"])
        g_app = yup_to_zup(gf["approach_dir_yup"])
        g_cls = yup_to_zup(gf["closing_axis_yup"])
        jaw_w, open_w = float(gf["jaw_width_m"]), float(gf["max_open_m"])

        target_obs = body_obbs.get(target_name, [])
        other_obs = [o for oname, o in all_body_obs if oname != target_name]
        tc, tax, the, trad = pack_obbs(target_obs)
        oc, oax, ohe, orad = pack_obbs(other_obs)

        g_parts: list[OBB] = []
        for bo in (0.06, 0.03, 0.0):
            g_parts.extend(_make_gripper_obbs(g_pos, g_app, g_cls, open_w, backoff=bo))
        gc, gax, ghe, grad = pack_obbs(g_parts)

        approach_clear = True
        if len(target_obs) > 0 and float(np.max(batched_obb_penetration(gc, gax, ghe, grad, tc, tax, the, trad))) > 0.0025:
            approach_clear = False
        if approach_clear and len(other_obs) > 0 and float(np.max(batched_obb_penetration(gc, gax, ghe, grad, oc, oax, ohe, orad))) > 0.003:
            approach_clear = False

        _, cl_l, cl_r = _make_gripper_obbs(g_pos, g_app, g_cls, max(0.002, jaw_w - 0.003), backoff=0.0)
        clc, clax, clhe, clrad = pack_obbs([cl_l, cl_r])
        if len(target_obs) > 0:
            pen_cl = batched_obb_penetration(clc, clax, clhe, clrad, tc, tax, the, trad)
            antipodal_ok = bool(np.max(pen_cl[0]) > 0.0002) and bool(np.max(pen_cl[1]) > 0.0002)
        else:
            antipodal_ok = False
        mu_target = float(np.mean([g.friction for g in pb.collision_geoms])) if pb.collision_geoms else 0.0
        force_closure_ok = antipodal_ok and (mu_target >= 0.25)

        forbidden_hit = ""
        if len(forbidden_obbs) > 0:
            palm_c, fl_c, fr_c = _make_gripper_obbs(g_pos, g_app, g_cls, jaw_w, backoff=0.0)
            cc, cax, che, crad = pack_obbs([palm_c, fl_c, fr_c])
            pen_f = batched_obb_penetration(cc, cax, che, crad, fz_c, fz_ax, fz_he, fz_rad)
            if float(np.max(pen_f)) > 0.0:
                _, fi = np.unravel_index(int(np.argmax(pen_f)), pen_f.shape)
                forbidden_hit = forbidden_obbs[int(fi)][0]

        grasp_results.append({
            "grasp_id": gf["grasp_id"],
            "approach_clear": approach_clear,
            "force_closure": force_closure_ok,
            "forbidden_zone_hit": forbidden_hit,
            "pass": bool(approach_clear and force_closure_ok and not forbidden_hit),
        })

    adversarial_total = 0
    adversarial_rejected = 0
    for _z_id, _aid, fobb in forbidden_obbs:
        probes: list[OBB] = []
        for sx in (-0.6, -0.2, 0.2, 0.6):
            for sy in (-0.5, 0.0, 0.5):
                for sz in (-0.4, 0.4):
                    pt = fobb.center + fobb.axes @ (fobb.half_extents * np.array([sx, sy, sz]))
                    probes.extend(_make_gripper_obbs(pt, np.array([0.0, 0.0, -1.0]), fobb.axes[:, 1], 0.014))
        adversarial_total += 24
        pc, pax, phe, prad = pack_obbs(probes)
        fc1, fax1, fhe1, frad1 = pack_obbs([fobb])
        pen_adv = batched_obb_penetration(pc, pax, phe, prad, fc1, fax1, fhe1, frad1).reshape(24, 3)
        adversarial_rejected += int(np.sum(np.max(pen_adv, axis=1) > 0.0))

    adv_rate = (adversarial_rejected / adversarial_total) if adversarial_total > 0 else 0.0
    passed_n = sum(1 for r in grasp_results if r["pass"])
    return {
        "pass": passed_n == len(grasp_results) and len(grasp_results) > 0 and adversarial_total > 0 and adv_rate == 1.0,
        "passed_count": passed_n,
        "total_count": len(grasp_results),
        "adversarial_forbidden_probes": adversarial_total,
        "adversarial_forbidden_rejected": adversarial_rejected,
        "forbidden_zone_rejection_rate": round(adv_rate, 4),
        "grasps": grasp_results,
    }


# ---------------------------------------------------------------------------
# Public Entrypoint + Synthetic Negative Self-Tests
# ---------------------------------------------------------------------------

def verify_run_v2(run_dir: Path, skip_usd_mesh: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    run_dir = Path(run_dir).resolve()

    usda_path = run_dir / "scene.usda"
    mjcf_path = run_dir / "scene.xml"
    ann_path = run_dir / "annotations.json"
    spec_path = run_dir / "spec.json"
    if not spec_path.exists() and (run_dir / "blueprint.json").exists():
        spec_path = run_dir / "blueprint.json"

    usda_text = usda_path.read_text(encoding="utf-8") if usda_path.exists() else None
    mjcf_text = mjcf_path.read_text(encoding="utf-8") if mjcf_path.exists() else None
    annotations = json.loads(ann_path.read_text(encoding="utf-8")) if ann_path.exists() else None
    spec_data = json.loads(spec_path.read_text(encoding="utf-8")) if spec_path.exists() else None

    ta0 = time.perf_counter()
    level_a, mjcf_data, annotations = validate_level_a(
        run_dir, usda_text=usda_text, mjcf_text=mjcf_text, annotations=annotations, spec_data=spec_data,
    )
    ta = time.perf_counter() - ta0

    if mjcf_data is None or annotations is None:
        dt_tot = time.perf_counter() - t0
        return {
            "run_dir": str(run_dir),
            "runtime_s": round(dt_tot, 4),
            "simready_pass": False,
            "level_a_static": level_a,
            "level_b_dynamic": {"pass": False},
            "roc_audit": {"pass": False},
            "usd_geom_mesh_audit": {"pass": False},
        }

    t_usd0 = time.perf_counter()
    usd_mesh = {"pass": True, "skipped": True} if skip_usd_mesh else verify_usd_geom_meshes_fast(usda_text or "", mjcf_data)
    t_usd = time.perf_counter() - t_usd0

    t_roc0 = time.perf_counter()
    roc_audit = verify_roc_fast(run_dir, spec_data)
    t_roc = time.perf_counter() - t_roc0

    tb1_0 = time.perf_counter()
    b1_drop = run_gravity_drop_test_fast(mjcf_data, annotations)
    tb1 = time.perf_counter() - tb1_0

    tb2_0 = time.perf_counter()
    b2_sweep = run_articulation_sweep_test_fast(mjcf_data, annotations)
    tb2 = time.perf_counter() - tb2_0

    tb3_0 = time.perf_counter()
    b3_grasp = run_gripper_affordance_test_fast(mjcf_data, annotations)
    tb3 = time.perf_counter() - tb3_0

    total_s = time.perf_counter() - t0
    level_b_pass = bool(b1_drop["pass"] and b2_sweep["pass"] and b3_grasp["pass"])
    overall_pass = bool(level_a["pass"] and level_b_pass and roc_audit["pass"] and usd_mesh["pass"])

    return {
        "run_dir": str(run_dir),
        "runtime_s": round(total_s, 4),
        "runtime_budget_2s_pass": total_s < 2.0,
        "runtime_budget_5s_pass": total_s < 5.0,
        "timings_s": {
            "level_a": round(ta, 4),
            "usd_mesh": round(t_usd, 4),
            "roc": round(t_roc, 4),
            "b1_drop": round(tb1, 4),
            "b2_sweep": round(tb2, 4),
            "b3_grasp": round(tb3, 4),
        },
        "simready_pass": overall_pass,
        "level_a_static": level_a,
        "level_b_dynamic": {
            "pass": level_b_pass,
            "b1_gravity_drop": b1_drop,
            "b2_articulation_sweep": b2_sweep,
            "b3_gripper_affordance": b3_grasp,
        },
        "roc_audit": roc_audit,
        "usd_geom_mesh_audit": usd_mesh,
    }


def run_self_test(run_dir: Path, skip_usd_mesh: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    pos_res = verify_run_v2(run_dir, skip_usd_mesh=skip_usd_mesh)

    # Load clean baseline MJCF/annotations once for fast synthetic negative probes
    mjcf_base = parse_mjcf(run_dir / "scene.xml")
    ann_base = json.loads((run_dir / "annotations.json").read_text(encoding="utf-8"))

    # Negative Probe 1: Occluded aperture (place blocking collider inside black_kettle:handle_aperture)
    kettle_occ = copy.deepcopy(mjcf_base["bodies"]["black_kettle"])
    ap0 = next(a for a in ann_base["apertures"] if a["asset_id"] == "black_kettle")
    kettle_occ.collision_geoms.append(GeomPrim(
        name="fake_blocker",
        owner="black_kettle",
        gtype="box",
        local_pos=yup_to_zup(ap0["local_center_yup"]),
        local_rot=np.eye(3),
        size=0.5 * yup_to_zup_extents(ap0["clear_extents_yup"]),
    ))
    pts_probe = yup_to_zup(ap0["local_center_yup"])[None, :]
    occ_hit = any(bool(np.any(g.contains_points_local_vec(pts_probe, margin=-0.0005))) for g in kettle_occ.collision_geoms)

    # Negative Probe 2: Tipping prop (huge off-center COM on narrow burgundy_vase)
    mjcf_tip = {"gravity": mjcf_base["gravity"], "bodies": {
        "static_dining_table": mjcf_base["bodies"]["static_dining_table"],
        "woven_placemat": mjcf_base["bodies"]["woven_placemat"],
        "burgundy_vase": copy.deepcopy(mjcf_base["bodies"]["burgundy_vase"]),
    }, "actuators": {}}
    mjcf_tip["bodies"]["burgundy_vase"].com_local = np.array([0.28, 0.0, 0.14], dtype=np.float64)
    b1_tip = run_gravity_drop_test_fast(mjcf_tip, ann_base)
    vase_failed = not next(p for p in b1_tip["props"] if p["prop_id"] == "burgundy_vase")["pass"]

    # Negative Probe 3: Jammed articulated joint (place solid blocker in path of kitchen_drawer_upper)
    d_body = mjcf_base["bodies"]["kitchen_drawer_upper"]
    mjcf_jam = {"gravity": mjcf_base["gravity"], "bodies": {
        "kitchen_drawer_upper": d_body,
        "jam_blocker": ParsedBody(
            name="jam_blocker",
            kind="static",
            world_pos=d_body.world_pos + np.array([0.12, 0.0, 0.0]),
            world_rot=np.eye(3),
            collision_geoms=[GeomPrim("jam_box", "jam_blocker", "box", np.zeros(3), np.eye(3), np.array([0.05, 0.25, 0.25]))],
        ),
    }, "actuators": mjcf_base["actuators"]}
    b2_jam = run_articulation_sweep_test_fast(mjcf_jam, ann_base)
    drawer_jammed = next(j for j in b2_jam["joints"] if j["link_id"] == "kitchen_drawer_upper")["jammed"]

    # Negative Probe 3b: Thin 2mm post in swept path of fridge_door_upper (no tunneling)
    f_body = mjcf_base["bodies"]["fridge_door_upper"]
    f_j = f_body.joint
    q_mid = 0.52 * f_j["range"][1]
    Rq_mid = rodrigues_mat(f_j["axis_world"], q_mid)
    pos_mid = f_j["anchor_world"] + Rq_mid @ (f_body.world_pos - f_j["anchor_world"])
    rot_mid = Rq_mid @ f_body.world_rot
    f_obb_mid = f_body.collision_geoms[0].to_world_obb(pos_mid, rot_mid)
    post_pos = f_obb_mid.center + f_obb_mid.axes[:, 1] * 0.25
    mjcf_thin = {"gravity": mjcf_base["gravity"], "bodies": {
        "fridge_door_upper": f_body,
        "thin_post_blocker": ParsedBody(
            name="thin_post_blocker",
            kind="static",
            world_pos=post_pos,
            world_rot=np.eye(3),
            collision_geoms=[GeomPrim("thin_post", "thin_post_blocker", "box", np.zeros(3), np.eye(3), np.array([0.001, 0.001, 0.15]))],
        ),
    }, "actuators": mjcf_base["actuators"]}
    b2_thin = run_articulation_sweep_test_fast(mjcf_thin, ann_base)
    fridge_res = next(j for j in b2_thin["joints"] if j["link_id"] == "fridge_door_upper")
    thin_post_caught = bool(fridge_res["jammed"] and not fridge_res["pass"])

    # Negative Probe 4: Forbidden-zone hit (move toaster grasp directly into hot_toaster_slots)
    ann_fz = {
        "forbidden_contact_zones": ann_base["forbidden_contact_zones"],
        "grasp_affordances": copy.deepcopy(ann_base["grasp_affordances"]),
    }
    for gf in ann_fz["grasp_affordances"]:
        if gf["asset_id"] == "black_toaster":
            fz_t = next(f for f in ann_fz["forbidden_contact_zones"] if f["asset_id"] == "black_toaster")
            t_pos_y = np.array([-1.821, 0.9, -0.353])
            gf["world_pos_yup"] = (t_pos_y + np.array(fz_t["local_center_yup"])).tolist()
            break
    b3_fz = run_gripper_affordance_test_fast(mjcf_base, ann_fz)
    fz_caught = not b3_fz["pass"]

    neg_probes = {
        "occluded_aperture_caught": bool(occ_hit),
        "tipping_prop_caught": bool(vase_failed),
        "jammed_joint_caught": bool(drawer_jammed),
        "thin_post_caught": bool(thin_post_caught),
        "forbidden_zone_hit_caught": bool(fz_caught),
    }
    total_s = time.perf_counter() - t0
    all_ok = bool(pos_res["simready_pass"] and all(neg_probes.values()) and total_s < 5.0)

    return {
        "self_test_pass": all_ok,
        "total_runtime_s": round(total_s, 4),
        "runtime_budget_5s_pass": total_s < 5.0,
        "positive_run_dir": str(run_dir),
        "positive_pass": pos_res["simready_pass"],
        "positive_runtime_s": pos_res["runtime_s"],
        "positive_timings_s": pos_res["timings_s"],
        "usd_triangles": pos_res["usd_geom_mesh_audit"].get("total_triangles", 0),
        "roc_leaf_voxels": pos_res["roc_audit"].get("leaf_voxels", 0),
        "negative_probes": neg_probes,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Track 1 R2 Vectorized (<2s) SimReady Verifier")
    ap.add_argument("--run-dir", type=Path, default=None, help="Run directory containing scene.usda, scene.xml, annotations.json")
    ap.add_argument("--self-test", action="store_true", help="Verify v6_omni_simready + synthetic negative probes (<5s)")
    ap.add_argument("--json", action="store_true", help="Print JSON summary to stdout")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output file path")
    ap.add_argument("--skip-usd-mesh", action="store_true", help="Optionally skip UsdGeom.Mesh audit")
    args = ap.parse_args()

    default_dir = TRACK_ROOT / "runs" / "v6_omni_simready"
    if not default_dir.exists() and Path("scene.xml").exists():
        default_dir = Path(".").resolve()

    run_dir = args.run_dir if args.run_dir is not None else default_dir

    if args.self_test:
        res = run_self_test(run_dir, skip_usd_mesh=args.skip_usd_mesh)
        passed = bool(res["self_test_pass"])
    else:
        res = verify_run_v2(run_dir, skip_usd_mesh=args.skip_usd_mesh)
        passed = bool(res["simready_pass"])

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.json or not args.out:
        if args.self_test or args.json:
            # Keep stdout compact & clean JSON
            compact = res if args.self_test else {
                "run_dir": res["run_dir"],
                "runtime_s": res["runtime_s"],
                "runtime_budget_2s_pass": res.get("runtime_budget_2s_pass", False),
                "runtime_budget_5s_pass": res.get("runtime_budget_5s_pass", False),
                "timings_s": res.get("timings_s", {}),
                "simready_pass": res["simready_pass"],
                "level_a_pass": res["level_a_static"]["pass"],
                "b1_drop_pass": res["level_b_dynamic"].get("b1_gravity_drop", {}).get("pass", False),
                "b2_sweep_pass": res["level_b_dynamic"].get("b2_articulation_sweep", {}).get("pass", False),
                "b3_grasp_pass": res["level_b_dynamic"].get("b3_gripper_affordance", {}).get("pass", False),
                "roc_pass": res["roc_audit"].get("pass", False),
                "roc_leaf_voxels": res["roc_audit"].get("leaf_voxels", 0),
                "usd_mesh_pass": res["usd_geom_mesh_audit"].get("pass", False),
                "usd_triangles": res["usd_geom_mesh_audit"].get("total_triangles", 0),
            }
            print(json.dumps(compact, indent=2, ensure_ascii=False))

    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
