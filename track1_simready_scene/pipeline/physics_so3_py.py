"""Pure NumPy (>=2.0) 120Hz SO(3) Sequential-Impulse Multi-Contact & Joint-Coupled Physics Engine.

Y-up right-handed metric frame (gravity = [0, -9.81, 0], zero MuJoCo/OpenUSD dependency):
  - Loads bodies, colliders (box, cylinder, sphere), masses, diagonal inertias, COM offsets,
    friction, restitution, fracture_threshold_j, support_surfaces, deformable_cloth, liquid_source,
    room_shell.bounds_m, and 12 articulated joints from `blueprint_v2.json` (+ `annotations.json`).
  - Automatic 120Hz substepping (`n_sub = max(1, math.ceil(dt * 120.0 - 1e-9))`, `sub_dt = dt / n_sub`)
    for exact dt-scaling (`dt=1/30` vs `dt=1/120`), gravitational acceleration, and resting equilibrium.
  - Semi-implicit Euler + gyroscopic torque + multi-point contact manifolds + Baumgarte position
    stabilization + velocity restitution (`vn < -0.25`) + Coulomb friction (`|jt| <= mu * jn`) +
    off-center COM tipping torques (`r x J` updating omega and SO(3) R / quaternion / tilt_deg).
  - Supports prop-on-prop stacking (`woven_placemat` -> `burgundy_vase`), room wall/floor/ceiling
    containment & static furniture OBB collisions, 1-DOF revolute/prismatic joint ODE, brittle
    fracture telemetry, lightweight Verlet cloth (`folded_throw_blanket`), and kettle pour particles.
  - 7-DOF Franka Emika Panda on Mobile Base (12 links) with exact Modified-DH FK, geometric
    Jacobian, Damped-Least-Squares IK (`solve_ik`) with nullspace posture bias & obstacle/
    forbidden-zone avoidance, plus dynamic grasp coupling for props and articulated handles.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# SO(3) & Geometry Helpers (Y-up Right-Handed Frame)
# ---------------------------------------------------------------------------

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


def euler_xyz_deg_to_mat(deg: list[float] | np.ndarray | None) -> np.ndarray:
    if deg is None:
        return np.eye(3, dtype=np.float64)
    rx, ry, rz = [math.radians(float(a)) for a in deg]
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ Rx


def mat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(max(1.0 + R[0, 0] - R[1, 1] - R[2, 2], 1e-12)) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(max(1.0 + R[1, 1] - R[0, 0] - R[2, 2], 1e-12)) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(max(1.0 + R[2, 2] - R[0, 0] - R[1, 1], 1e-12)) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    n = float(np.linalg.norm(q))
    return q / max(n, 1e-12)


def quat_wxyz_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / max(float(np.linalg.norm(q)), 1e-12)
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def reorthonormalize_rot(R: np.ndarray) -> np.ndarray:
    c0 = R[:, 0]
    c0 = c0 / max(float(np.linalg.norm(c0)), 1e-12)
    c1 = R[:, 1] - float(np.dot(R[:, 1], c0)) * c0
    c1 = c1 / max(float(np.linalg.norm(c1)), 1e-12)
    c2 = np.cross(c0, c1)
    return np.column_stack([c0, c1, c2])


@dataclass
class OBBYup:
    center: np.ndarray        # (3,)
    axes: np.ndarray          # (3, 3) columns are unit axes
    half_extents: np.ndarray  # (3,)
    owner: str = ""
    name: str = ""


@dataclass
class ColliderYup:
    cid: str
    owner: str
    shape: str               # box | cylinder | sphere
    local_pos: np.ndarray    # (3,) in body local frame (Y-up)
    local_rot: np.ndarray    # (3, 3)
    half_extents: np.ndarray # box: [hx, hy, hz]; cylinder: [r, hy, r]; sphere: [r, r, r]
    friction: float = 0.5
    restitution: float = 0.15

    def to_world_obb(self, body_pos: np.ndarray, body_rot: np.ndarray) -> OBBYup:
        c = body_pos + body_rot @ self.local_pos
        R = body_rot @ self.local_rot
        return OBBYup(center=c, axes=R, half_extents=self.half_extents.copy(), owner=self.owner, name=self.cid)

    def local_aabb_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        ext = np.abs(self.local_rot) @ self.half_extents
        return self.local_pos - ext, self.local_pos + ext

    def local_contact_points(self) -> np.ndarray:
        pts: list[list[float]] = []
        if self.shape == "box":
            hx, hy, hz = float(self.half_extents[0]), float(self.half_extents[1]), float(self.half_extents[2])
            for sx in (-1.0, 1.0):
                for sy in (-1.0, 1.0):
                    for sz in (-1.0, 1.0):
                        pts.append([sx * hx, sy * hy, sz * hz])
            for sx in (-1.0, 0.0, 1.0):
                for sz in (-1.0, 0.0, 1.0):
                    if sx == 0.0 and sz == 0.0:
                        continue
                    pts.append([sx * hx, -hy, sz * hz])
        elif self.shape == "cylinder":
            r, hy = float(self.half_extents[0]), float(self.half_extents[1])
            for sy in (-hy, hy):
                for k in range(12):
                    ang = 2.0 * math.pi * k / 12.0
                    pts.append([r * math.cos(ang), sy, r * math.sin(ang)])
        else:  # sphere
            r = float(self.half_extents[0])
            dirs = [
                [0.0, -1.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0], [0.0, 0.0, -1.0],
                [0.707, -0.707, 0.0], [-0.707, -0.707, 0.0], [0.0, -0.707, 0.707], [0.0, -0.707, -0.707],
                [0.577, -0.577, 0.577], [-0.577, -0.577, 0.577], [0.577, -0.577, -0.577], [-0.577, -0.577, -0.577],
            ]
            for d in dirs:
                n = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
                pts.append([d[0] / n * r, d[1] / n * r, d[2] / n * r])
        arr = np.asarray(pts, dtype=np.float64)
        return (arr @ self.local_rot.T) + self.local_pos


def _col_dict_to_prim(owner: str, col: dict[str, Any], materials: dict[str, Any]) -> ColliderYup:
    shape = str(col["shape"])
    lpos = np.asarray(col.get("local_pos", [0.0, 0.0, 0.0]), dtype=np.float64)
    lrot = euler_xyz_deg_to_mat(col.get("local_rot_deg"))
    if shape == "box":
        he = 0.5 * np.asarray(col["size"], dtype=np.float64)
    elif shape == "cylinder":
        r = float(col["radius"])
        hy = 0.5 * float(col["height"])
        he = np.array([r, hy, r], dtype=np.float64)
    else:
        r = float(col["radius"])
        he = np.array([r, r, r], dtype=np.float64)
    mat = materials.get(col.get("material_ref", ""), {})
    mu = float(mat.get("static_friction", 0.5))
    rest = float(mat.get("restitution", 0.15))
    return ColliderYup(
        cid=str(col["id"]),
        owner=owner,
        shape=shape,
        local_pos=lpos,
        local_rot=lrot,
        half_extents=he,
        friction=mu,
        restitution=rest,
    )


def _sat_obb_mtv(oa: OBBYup, ob: OBBYup) -> tuple[float, np.ndarray | None]:
    """Exact 3D SAT between two OBBs; returns (penetration > 0, unit normal B->A) or (0.0, None)."""
    t = oa.center - ob.center
    A = oa.axes
    B = ob.axes
    ea = oa.half_extents
    eb = ob.half_extents

    best_pen = 1e9
    best_axis: np.ndarray | None = None

    for i in range(3):
        u = A[:, i]
        d = abs(float(t[0] * u[0] + t[1] * u[1] + t[2] * u[2]))
        ra = float(ea[i])
        rb = (
            abs(float(B[0, 0] * u[0] + B[1, 0] * u[1] + B[2, 0] * u[2])) * float(eb[0])
            + abs(float(B[0, 1] * u[0] + B[1, 1] * u[1] + B[2, 1] * u[2])) * float(eb[1])
            + abs(float(B[0, 2] * u[0] + B[1, 2] * u[1] + B[2, 2] * u[2])) * float(eb[2])
        )
        pen = (ra + rb) - d
        if pen <= 0.0:
            return 0.0, None
        if pen < best_pen:
            best_pen = pen
            best_axis = u

    for j in range(3):
        u = B[:, j]
        d = abs(float(t[0] * u[0] + t[1] * u[1] + t[2] * u[2]))
        ra = (
            abs(float(A[0, 0] * u[0] + A[1, 0] * u[1] + A[2, 0] * u[2])) * float(ea[0])
            + abs(float(A[0, 1] * u[0] + A[1, 1] * u[1] + A[2, 1] * u[2])) * float(ea[1])
            + abs(float(A[0, 2] * u[0] + A[1, 2] * u[1] + A[2, 2] * u[2])) * float(ea[2])
        )
        rb = float(eb[j])
        pen = (ra + rb) - d
        if pen <= 0.0:
            return 0.0, None
        if pen < best_pen:
            best_pen = pen
            best_axis = u

    for i in range(3):
        ai0, ai1, ai2 = float(A[0, i]), float(A[1, i]), float(A[2, i])
        for j in range(3):
            bj0, bj1, bj2 = float(B[0, j]), float(B[1, j]), float(B[2, j])
            cx = ai1 * bj2 - ai2 * bj1
            cy = ai2 * bj0 - ai0 * bj2
            cz = ai0 * bj1 - ai1 * bj0
            n2 = cx * cx + cy * cy + cz * cz
            if n2 < 1e-10:
                continue
            inv_n = 1.0 / math.sqrt(n2)
            ux, uy, uz = cx * inv_n, cy * inv_n, cz * inv_n
            d = abs(float(t[0] * ux + t[1] * uy + t[2] * uz))
            ra = (
                abs(float(A[0, 0] * ux + A[1, 0] * uy + A[2, 0] * uz)) * float(ea[0])
                + abs(float(A[0, 1] * ux + A[1, 1] * uy + A[2, 1] * uz)) * float(ea[1])
                + abs(float(A[0, 2] * ux + A[1, 2] * uy + A[2, 2] * uz)) * float(ea[2])
            )
            rb = (
                abs(float(B[0, 0] * ux + B[1, 0] * uy + B[2, 0] * uz)) * float(eb[0])
                + abs(float(B[0, 1] * ux + B[1, 1] * uy + B[2, 1] * uz)) * float(eb[1])
                + abs(float(B[0, 2] * ux + B[1, 2] * uy + B[2, 2] * uz)) * float(eb[2])
            )
            pen = (ra + rb) - d
            if pen <= 0.0:
                return 0.0, None
            if pen < best_pen - 1e-5:
                best_pen = pen
                best_axis = np.array([ux, uy, uz], dtype=np.float64)

    if best_axis is None:
        return 0.0, None
    n_out = best_axis.copy()
    if float(np.dot(t, n_out)) < 0.0:
        n_out = -n_out
    return float(best_pen), n_out


def _obb_world_aabb(obb: OBBYup) -> tuple[np.ndarray, np.ndarray]:
    ext = np.abs(obb.axes) @ obb.half_extents
    return obb.center - ext, obb.center + ext


def _is_on_static_slab(min_pt: np.ndarray, max_pt: np.ndarray, static_slabs: np.ndarray) -> bool:
    if len(static_slabs) == 0:
        return False
    cx = 0.5 * float(min_pt[0] + max_pt[0])
    cz = 0.5 * float(min_pt[2] + max_pt[2])
    by = float(min_pt[1])
    hit = (
        (static_slabs[:, 1] - 0.005 <= cx)
        & (cx <= static_slabs[:, 2] + 0.005)
        & (static_slabs[:, 3] - 0.005 <= cz)
        & (cz <= static_slabs[:, 4] + 0.005)
        & (np.abs(static_slabs[:, 0] - by) <= 0.005)
    )
    return bool(np.any(hit))


# ---------------------------------------------------------------------------
# Rigid Prop, Articulated Link, Cloth & Fluid Data Structures
# ---------------------------------------------------------------------------

@dataclass
class RigidPropState:
    prop_id: str
    init_origin: np.ndarray
    init_rot: np.ndarray
    pos_origin: np.ndarray
    pos_com: np.ndarray
    rot: np.ndarray
    quat_wxyz: np.ndarray
    vel: np.ndarray
    omega: np.ndarray
    mass_kg: float
    inertia_body: np.ndarray
    com_local: np.ndarray
    static_friction: float
    restitution: float
    support_radius_m: float
    fracture_threshold_j: float | None
    colliders: list[ColliderYup]
    local_contact_pts: np.ndarray
    support_surfaces: list[dict[str, Any]] = field(default_factory=list)
    deformable_cloth_cfg: dict[str, Any] | None = None
    liquid_source_cfg: dict[str, Any] | None = None
    is_sphere_only: bool = False
    grasp_frames_local: list[np.ndarray] = field(default_factory=list)
    local_aabb_min: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    local_aabb_max: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))

    # Dynamic telemetry / states
    tilt_deg: float = 0.0
    fractured: bool = False
    fracture_energy_j: float = 0.0
    shards: list[dict[str, Any]] = field(default_factory=list)
    awake: bool = True
    settle_streak: int = 0
    grasped: bool = False

    # Deformable cloth Verlet state (if deformable_cloth_cfg is set)
    cloth_pos: np.ndarray | None = None
    cloth_prev: np.ndarray | None = None
    cloth_rest_dx: float = 0.016
    cloth_rest_dz: float = 0.022

    # Liquid source state (if liquid_source_cfg is set)
    liquid_remaining_ml: float = 0.0
    poured_ml: float = 0.0

    def sync_origin_from_com(self) -> None:
        self.pos_origin = self.pos_com - self.rot @ self.com_local
        self.quat_wxyz = mat_to_quat_wxyz(self.rot)
        up_init = self.init_rot[:, 1]
        up_cur = self.rot[:, 1]
        self.tilt_deg = math.degrees(math.acos(float(np.clip(np.dot(up_init, up_cur), -1.0, 1.0))))

    def sync_com_from_origin(self) -> None:
        self.pos_com = self.pos_origin + self.rot @ self.com_local
        self.quat_wxyz = mat_to_quat_wxyz(self.rot)
        up_init = self.init_rot[:, 1]
        up_cur = self.rot[:, 1]
        self.tilt_deg = math.degrees(math.acos(float(np.clip(np.dot(up_init, up_cur), -1.0, 1.0))))


def _maybe_trigger_fracture(pid: str, p: RigidPropState, vn: float, m_eff: float) -> None:
    if p.fracture_threshold_j is None or p.fractured or vn >= -0.5:
        return
    ke_n = 0.5 * m_eff * float(vn * vn)
    if ke_n >= p.fracture_threshold_j:
        p.fractured = True
        p.fracture_energy_j = float(ke_n)
        p.shards = [
            {"id": f"{pid}_shard_{k}", "offset": [0.03 * math.cos(k * 1.57), 0.015, 0.03 * math.sin(k * 1.57)]}
            for k in range(4)
        ]


@dataclass
class ArticulatedJointState:
    link_id: str
    asset_id: str
    joint_name: str
    joint_type: str  # revolute | prismatic
    anchor_world: np.ndarray
    axis_world: np.ndarray
    manipulation_dir: np.ndarray
    lower: float
    upper: float
    stiffness: float
    damping: float
    friction: float
    max_effort: float
    q: float
    qd: float
    link_origin_world: np.ndarray
    mass_kg: float
    com_local: np.ndarray
    inertia_diag: np.ndarray
    colliders: list[ColliderYup]
    handle_local_pts: list[np.ndarray] = field(default_factory=list)

    def current_pose(self) -> tuple[np.ndarray, np.ndarray]:
        if self.joint_type == "prismatic":
            return self.link_origin_world + self.axis_world * self.q, np.eye(3, dtype=np.float64)
        Rq = rodrigues_mat(self.axis_world, self.q)
        pos_q = self.anchor_world + Rq @ (self.link_origin_world - self.anchor_world)
        return pos_q, Rq


# ---------------------------------------------------------------------------
# 7-DOF Franka Emika Panda Mobile Manipulator (12 Links)
# ---------------------------------------------------------------------------

# Standard Franka Emika Panda Modified-DH parameters (Craig convention)
_PANDA_DH_A = np.array([0.0, 0.0, 0.0, 0.0825, -0.0825, 0.0, 0.088, 0.0], dtype=np.float64)
_PANDA_DH_D = np.array([0.333, 0.0, 0.316, 0.0, 0.384, 0.0, 0.0, 0.107], dtype=np.float64)
_PANDA_DH_ALPHA = np.array([0.0, -math.pi * 0.5, math.pi * 0.5, math.pi * 0.5, -math.pi * 0.5, math.pi * 0.5, math.pi * 0.5, 0.0], dtype=np.float64)
_PANDA_Q_MIN = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973], dtype=np.float64)
_PANDA_Q_MAX = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973], dtype=np.float64)
_PANDA_Q_HOME = np.array([0.0, -0.45, 0.0, -2.10, 0.0, 1.65, 0.7854], dtype=np.float64)

# Rotation mapping Panda local Z-up into Y-up: x_y = x_p, y_y = z_p, z_y = -y_p
_PANDA_Z_TO_YUP = np.array([
    [1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.0, -1.0, 0.0],
], dtype=np.float64)


def _mdh_transform(a: float, alpha: float, d: float, theta: float) -> np.ndarray:
    ca, sa = math.cos(alpha), math.sin(alpha)
    ct, st = math.cos(theta), math.sin(theta)
    return np.array([
        [ct, -st, 0.0, a],
        [st * ca, ct * ca, -sa, -d * sa],
        [st * sa, ct * sa, ca, d * ca],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)


class FrankaMobileManipulator:
    """12-link Mobile-Base + 7-DOF Franka Emika Panda kinematics, DLS IK & grasp coupling."""

    LINK_NAMES = [
        "mobile_base",
        "pedestal",
        "panda_link0",
        "panda_link1",
        "panda_link2",
        "panda_link3",
        "panda_link4",
        "panda_link5",
        "panda_link6",
        "panda_link7",
        "panda_hand",
        "panda_fingers",
    ]

    def __init__(self, base_pos: list[float] | np.ndarray | None = None, base_yaw: float = 0.0) -> None:
        self.pedestal_height_m = 0.42
        self.ee_tcp_offset_m = 0.065  # finger tip TCP along flange +Z in Panda frame
        self.base_pos = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self.base_yaw = float(base_yaw)
        self.arm_q = _PANDA_Q_HOME.copy()
        self.gripper_width = 0.06
        self.grasped_prop_id: str | None = None
        self.grasp_rel_pos: np.ndarray | None = None
        self.grasp_rel_rot: np.ndarray | None = None
        self.grasped_joint_id: str | None = None
        self.grasp_joint_offset: np.ndarray | None = None
        if base_pos is not None:
            self.set_base(base_pos, base_yaw)

    def reset(self, base_pos: list[float] | np.ndarray | None = None, base_yaw: float = 0.0) -> None:
        bp = np.asarray(base_pos if base_pos is not None else [-0.831, 0.0, -0.663], dtype=np.float64)
        self.base_pos = np.array([float(bp[0]), 0.0, float(bp[2])], dtype=np.float64)
        self.base_yaw = float(base_yaw)
        self.arm_q = _PANDA_Q_HOME.copy()
        self.gripper_width = 0.06
        self.release_grasp()

    def set_base(self, base_pos: list[float] | np.ndarray, base_yaw: float | None = None) -> None:
        bp = np.asarray(base_pos, dtype=np.float64)
        self.base_pos = np.array([float(bp[0]), 0.0, float(bp[2])], dtype=np.float64)
        if base_yaw is not None:
            self.base_yaw = float(base_yaw)

    def release_grasp(self) -> None:
        self.grasped_prop_id = None
        self.grasp_rel_pos = None
        self.grasp_rel_rot = None
        self.grasped_joint_id = None
        self.grasp_joint_offset = None

    def _base_world_transform(self) -> np.ndarray:
        cy, sy = math.cos(self.base_yaw), math.sin(self.base_yaw)
        Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = Ry @ _PANDA_Z_TO_YUP
        T[:3, 3] = np.array([self.base_pos[0], self.pedestal_height_m, self.base_pos[2]], dtype=np.float64)
        return T

    def forward_kinematics(self, q: np.ndarray | None = None) -> dict[str, Any]:
        q_use = np.clip(self.arm_q if q is None else np.asarray(q, dtype=np.float64), _PANDA_Q_MIN, _PANDA_Q_MAX)
        T_base = self._base_world_transform()

        cy, sy = math.cos(self.base_yaw), math.sin(self.base_yaw)
        Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)

        T_mobile = np.eye(4, dtype=np.float64)
        T_mobile[:3, :3] = Ry
        T_mobile[:3, 3] = np.array([self.base_pos[0], 0.11, self.base_pos[2]], dtype=np.float64)

        T_pedestal = np.eye(4, dtype=np.float64)
        T_pedestal[:3, :3] = Ry
        T_pedestal[:3, 3] = np.array([self.base_pos[0], 0.21 + 0.11, self.base_pos[2]], dtype=np.float64)

        link_transforms: dict[str, np.ndarray] = {
            "mobile_base": T_mobile,
            "pedestal": T_pedestal,
            "panda_link0": T_base.copy(),
        }

        T_cur = T_base.copy()
        joint_origins: list[np.ndarray] = []
        joint_z_axes: list[np.ndarray] = []

        for i in range(7):
            T_cur = T_cur @ _mdh_transform(_PANDA_DH_A[i], _PANDA_DH_ALPHA[i], _PANDA_DH_D[i], float(q_use[i]))
            link_transforms[f"panda_link{i + 1}"] = T_cur.copy()
            joint_origins.append(T_cur[:3, 3].copy())
            joint_z_axes.append(T_cur[:3, 2].copy())

        T_hand = T_cur @ _mdh_transform(_PANDA_DH_A[7], _PANDA_DH_ALPHA[7], _PANDA_DH_D[7], 0.0)
        link_transforms["panda_hand"] = T_hand.copy()

        T_tcp = T_hand.copy()
        T_tcp[:3, 3] = T_hand[:3, 3] + T_hand[:3, 2] * self.ee_tcp_offset_m
        link_transforms["panda_fingers"] = T_tcp.copy()

        ee_pos = T_tcp[:3, 3].copy()
        ee_rot = T_tcp[:3, :3].copy()
        ee_quat = mat_to_quat_wxyz(ee_rot)

        # Geometric 6x7 Jacobian
        J = np.zeros((6, 7), dtype=np.float64)
        for i in range(7):
            zi = joint_z_axes[i]
            pi = joint_origins[i]
            J[:3, i] = np.cross(zi, ee_pos - pi)
            J[3:, i] = zi

        return {
            "q": q_use,
            "ee_pos": ee_pos,
            "ee_rot": ee_rot,
            "ee_quat": ee_quat,
            "ee_forward": ee_rot[:, 2].copy(),
            "ee_closing_axis": ee_rot[:, 1].copy(),
            "jacobian": J,
            "link_transforms": link_transforms,
        }

    def solve_ik(
        self,
        target_pos_yup: np.ndarray,
        target_rot_yup: np.ndarray | None = None,
        q_init: np.ndarray | None = None,
        forbidden_zones: list[dict[str, Any]] | None = None,
        max_iters: int = 45,
        damping: float = 0.055,
        ori_weight: float = 0.45,
    ) -> tuple[np.ndarray, float]:
        """Damped-Least-Squares IK with nullspace home posture bias & forbidden-zone repulsion."""
        tgt_p = np.asarray(target_pos_yup, dtype=np.float64)
        q = (self.arm_q if q_init is None else np.asarray(q_init, dtype=np.float64)).copy()
        q = np.clip(q, _PANDA_Q_MIN, _PANDA_Q_MAX)

        best_q = q.copy()
        best_err = 1e9
        I6 = np.eye(6, dtype=np.float64)
        I7 = np.eye(7, dtype=np.float64)

        for _ in range(max_iters):
            fk = self.forward_kinematics(q)
            p_cur = fk["ee_pos"]
            R_cur = fk["ee_rot"]
            e_pos = tgt_p - p_cur
            pos_err = float(np.linalg.norm(e_pos))

            # Forbidden-zone repulsive push on target error if near hazard zone
            if forbidden_zones:
                for fz in forbidden_zones:
                    c = np.asarray(fz["center"], dtype=np.float64)
                    he = np.asarray(fz["half_extents"], dtype=np.float64) + 0.035
                    diff = p_cur - c
                    if np.all(np.abs(diff) < he):
                        push_dir = diff / max(float(np.linalg.norm(diff)), 1e-6)
                        e_pos = e_pos + push_dir * 0.04

            if target_rot_yup is not None:
                R_err = target_rot_yup @ R_cur.T
                e_ori = 0.5 * np.array([
                    R_err[2, 1] - R_err[1, 2],
                    R_err[0, 2] - R_err[2, 0],
                    R_err[1, 0] - R_err[0, 1],
                ], dtype=np.float64)
                err_vec = np.concatenate([e_pos, ori_weight * e_ori])
            else:
                # Gently keep EE pointing horizontally/downward rather than flipping weirdly
                err_vec = np.concatenate([e_pos, np.zeros(3, dtype=np.float64)])

            if pos_err < best_err:
                best_err = pos_err
                best_q = q.copy()
            if pos_err < 1.5e-3 and (target_rot_yup is None or float(np.linalg.norm(err_vec[3:])) < 0.02):
                break

            J = fk["jacobian"]
            if target_rot_yup is None:
                J_use = J[:3, :]
                JJt = J_use @ J_use.T + (damping * damping) * np.eye(3, dtype=np.float64)
                J_pinv = J_use.T @ np.linalg.inv(JJt)
                dq_task = J_pinv @ e_pos
            else:
                J_use = J
                JJt = J_use @ J_use.T + (damping * damping) * I6
                J_pinv = J_use.T @ np.linalg.inv(JJt)
                dq_task = J_pinv @ err_vec

            # Nullspace posture bias toward home configuration
            N_proj = I7 - J_pinv @ J_use
            dq_null = 0.08 * (_PANDA_Q_HOME - q)
            dq = dq_task + N_proj @ dq_null
            max_step = float(np.max(np.abs(dq)))
            if max_step > 0.28:
                dq *= (0.28 / max_step)
            q = np.clip(q + dq, _PANDA_Q_MIN, _PANDA_Q_MAX)

        fk_final = self.forward_kinematics(best_q)
        final_err = float(np.linalg.norm(tgt_p - fk_final["ee_pos"]))
        return best_q, final_err


# ---------------------------------------------------------------------------
# Main 120Hz SO(3) Physics World
# ---------------------------------------------------------------------------

class PhysicsSO3World:
    """Pure NumPy 120Hz SO(3) multi-contact rigid-body + articulated joint + Franka world."""

    def __init__(self, blueprint_v2: dict[str, Any], annotations: dict[str, Any] | None = None) -> None:
        self.bp = blueprint_v2
        self.annotations = annotations or {}
        self.materials: dict[str, Any] = dict(self.bp.get("materials", {}))

        bounds = self.bp.get("room_shell", {}).get("bounds_m", {})
        self.room_bounds = {
            "x": [float(bounds.get("x", [-2.061, 2.732])[0]), float(bounds.get("x", [-2.061, 2.732])[1])],
            "y": [float(bounds.get("y", [0.0, 2.681])[0]), float(bounds.get("y", [0.0, 2.681])[1])],
            "z": [float(bounds.get("z", [-2.563, 3.211])[0]), float(bounds.get("z", [-2.563, 3.211])[1])],
        }
        self.gravity = np.array([0.0, -9.81, 0.0], dtype=np.float64)

        self.static_slabs: list[tuple[float, float, float, float, float, float, float]] = []  # top_y, xmin, xmax, zmin, zmax, mu, rest
        self.static_obbs: list[OBBYup] = []
        self.props: dict[str, RigidPropState] = {}
        self.prop_order: list[str] = []
        self.joints: dict[str, ArticulatedJointState] = {}
        self.support_children: dict[str, list[str]] = {}
        st_raw = self.bp.get("support_tree") or []
        if isinstance(st_raw, dict):
            for child_id, parent_id in st_raw.items():
                self.support_children.setdefault(str(parent_id), []).append(str(child_id))
        elif isinstance(st_raw, list):
            for entry in st_raw:
                if isinstance(entry, dict) and entry.get("child_id") and entry.get("parent_id"):
                    self.support_children.setdefault(str(entry["parent_id"]), []).append(str(entry["child_id"]))
        self._joint_handle_world: dict[str, np.ndarray] = {}
        for tr in self.annotations.get("articulation_trajectories", []):
            lid = str(tr.get("link_id", ""))
            hs = (tr.get("handle_sites") or [])
            if lid and hs:
                self._joint_handle_world[lid] = np.asarray(hs[0]["world_pos_yup"], dtype=np.float64)
        self._receptacle_mouth_local: dict[str, np.ndarray] = {}
        for ap in self.annotations.get("apertures", []):
            aid = str(ap.get("asset_id", ""))
            ap_id = str(ap.get("id", "")).lower()
            if aid and ("mouth" in ap_id or "cavity" in ap_id):
                self._receptacle_mouth_local[aid] = np.asarray(ap.get("local_center_yup", [0.0, 0.112, 0.0]), dtype=np.float64)
        self.fluid_particles: list[dict[str, Any]] = []
        self.robot = FrankaMobileManipulator()
        self.sim_time_s: float = 0.0

        self._build_static_environment()
        self.reset(randomize_physics=False, seed=None)

    @classmethod
    def from_run_dir(cls, run_dir: Path) -> "PhysicsSO3World":
        run_dir = Path(run_dir)
        bp_path = run_dir / "blueprint_v2.json"
        if not bp_path.exists():
            bp_path = run_dir / "spec.json"
        if not bp_path.exists():
            bp_path = run_dir / "blueprint.json"
        bp = json.loads(bp_path.read_text(encoding="utf-8"))
        ann_path = run_dir / "annotations.json"
        ann = json.loads(ann_path.read_text(encoding="utf-8")) if ann_path.exists() else {}
        return cls(bp, ann)

    def _build_static_environment(self) -> None:
        self.static_slabs.clear()
        self.static_obbs.clear()

        # Room floor slab
        xb, yb, zb = self.room_bounds["x"], self.room_bounds["y"], self.room_bounds["z"]
        floor_mat_ref = str((self.bp.get("room_shell", {}).get("floor") or {}).get("material_ref", "glossy_marble_floor"))
        floor_mat = self.materials.get(floor_mat_ref, self.materials.get("glossy_marble_floor", {}))
        self.static_slabs.append((
            yb[0], xb[0] - 0.2, xb[1] + 0.2, zb[0] - 0.2, zb[1] + 0.2,
            float(floor_mat.get("static_friction", 0.56)),
            float(floor_mat.get("restitution", 0.16)),
        ))

        # Windowsill support surface from annotations/room_shell
        for sup in self.annotations.get("support_surfaces", []):
            if sup.get("asset_id") == "room_shell_walls":
                xr, zr = sup["x_range"], sup["z_range"]
                self.static_slabs.append((
                    float(sup["top_y"]), float(xr[0]), float(xr[1]), float(zr[0]), float(zr[1]),
                    0.65, 0.10,
                ))

        for asset in self.bp.get("assets", []):
            mob = asset.get("mobility", "")
            wpos = np.asarray(asset.get("world_pos", [0.0, 0.0, 0.0]), dtype=np.float64)
            wrot = euler_xyz_deg_to_mat(asset.get("world_rot_deg"))
            if mob == "static":
                for col in asset.get("colliders", []):
                    prim = _col_dict_to_prim(asset["id"], col, self.materials)
                    obb = prim.to_world_obb(wpos, wrot)
                    self.static_obbs.append(obb)
                    ext = np.abs(obb.axes) @ obb.half_extents
                    self.static_slabs.append((
                        float(obb.center[1] + ext[1]),
                        float(obb.center[0] - ext[0]),
                        float(obb.center[0] + ext[0]),
                        float(obb.center[2] - ext[2]),
                        float(obb.center[2] + ext[2]),
                        prim.friction,
                        prim.restitution,
                    ))
                for sup in asset.get("support_surfaces", []):
                    if not sup.get("local_space", False):
                        xr, zr = sup["x_range"], sup["z_range"]
                        mat = self.materials.get(asset.get("primary_material", ""), {})
                        self.static_slabs.append((
                            float(sup["top_y"]), float(xr[0]), float(xr[1]), float(zr[0]), float(zr[1]),
                            float(mat.get("static_friction", 0.55)),
                            float(mat.get("restitution", 0.12)),
                        ))
            elif mob == "articulated":
                art = asset.get("articulation", {})
                for col in art.get("base_colliders", []):
                    prim = _col_dict_to_prim(f"{asset['id']}_base", col, self.materials)
                    obb = prim.to_world_obb(wpos, wrot)
                    self.static_obbs.append(obb)
                    ext = np.abs(obb.axes) @ obb.half_extents
                    self.static_slabs.append((
                        float(obb.center[1] + ext[1]),
                        float(obb.center[0] - ext[0]),
                        float(obb.center[0] + ext[0]),
                        float(obb.center[2] - ext[2]),
                        float(obb.center[2] + ext[2]),
                        prim.friction,
                        prim.restitution,
                    ))
                for sup in asset.get("support_surfaces", []):
                    if not sup.get("local_space", False):
                        xr, zr = sup["x_range"], sup["z_range"]
                        mat = self.materials.get(asset.get("primary_material", ""), {})
                        self.static_slabs.append((
                            float(sup["top_y"]), float(xr[0]), float(xr[1]), float(zr[0]), float(zr[1]),
                            float(mat.get("static_friction", 0.55)),
                            float(mat.get("restitution", 0.12)),
                        ))

        self._static_slab_arr = np.asarray(self.static_slabs, dtype=np.float64)
        if self.static_obbs:
            mins, maxs = zip(*(_obb_world_aabb(o) for o in self.static_obbs))
            self._static_obb_mins = np.asarray(mins, dtype=np.float64)
            self._static_obb_maxs = np.asarray(maxs, dtype=np.float64)
        else:
            self._static_obb_mins = np.zeros((0, 3), dtype=np.float64)
            self._static_obb_maxs = np.zeros((0, 3), dtype=np.float64)

    def reset(
        self,
        randomize_physics: bool = False,
        seed: int | None = None,
        robot_base_pos: list[float] | np.ndarray | None = None,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.props.clear()
        self.prop_order.clear()
        self.joints.clear()
        self.fluid_particles.clear()
        self.sim_time_s = 0.0
        self.robot.reset(base_pos=robot_base_pos, base_yaw=0.0)

        for asset in self.bp.get("assets", []):
            mob = asset.get("mobility", "")
            if mob == "free_rigid":
                pid = str(asset["id"])
                phys = asset.get("physics", {})
                mat = self.materials.get(asset.get("primary_material", ""), {})
                m_scale = float(rng.uniform(0.85, 1.15)) if randomize_physics else 1.0
                f_scale = float(rng.uniform(0.85, 1.15)) if randomize_physics else 1.0

                wpos = np.asarray(asset.get("world_pos", [0.0, 0.0, 0.0]), dtype=np.float64)
                wrot = euler_xyz_deg_to_mat(asset.get("world_rot_deg"))
                com_local = np.asarray(phys.get("com_local", [0.0, 0.03, 0.0]), dtype=np.float64)
                mass = max(0.02, float(phys.get("mass_kg", 1.0)) * m_scale)
                inertia = np.maximum(np.asarray(phys.get("inertia_diag", [1e-3, 1e-3, 1e-3]), dtype=np.float64) * m_scale, 1e-5)
                mu = max(0.04, float(mat.get("static_friction", 0.5)) * f_scale)
                rest = float(np.clip(mat.get("restitution", 0.15), 0.0, 0.95))

                cols = [_col_dict_to_prim(pid, c, self.materials) for c in asset.get("colliders", [])]
                pts_raw = np.vstack([c.local_contact_points() for c in cols]) if cols else np.zeros((1, 3), dtype=np.float64)
                _, uniq_idx = np.unique(np.round(pts_raw, 4), axis=0, return_index=True)
                pts_local = pts_raw[np.sort(uniq_idx)]
                is_sph = bool(cols) and all(c.shape == "sphere" for c in cols)
                if cols:
                    c_bounds = [c.local_aabb_bounds() for c in cols]
                    loc_min = np.min(np.asarray([b[0] for b in c_bounds], dtype=np.float64), axis=0)
                    loc_max = np.max(np.asarray([b[1] for b in c_bounds], dtype=np.float64), axis=0)
                else:
                    loc_min = np.zeros(3, dtype=np.float64)
                    loc_max = np.zeros(3, dtype=np.float64)
                gf_local = [
                    np.asarray(gf["local_pos"], dtype=np.float64)
                    for gf in (asset.get("grasp_frames") or [])
                    if "local_pos" in gf
                ]

                cloth_cfg = phys.get("deformable_cloth")
                cloth_pos = None
                cloth_prev = None
                dx_c, dz_c = 0.016, 0.022
                if cloth_cfg:
                    nx = int(cloth_cfg.get("grid_nx", 10))
                    nz = int(cloth_cfg.get("grid_nz", 16))
                    sx, sz = [float(v) for v in cloth_cfg.get("size_xz", [0.16, 0.34])]
                    dx_c = sx / max(nx - 1, 1)
                    dz_c = sz / max(nz - 1, 1)
                    xs = np.linspace(-0.5 * sx, 0.5 * sx, nx)
                    zs = np.linspace(-0.5 * sz, 0.5 * sz, nz)
                    gx, gz = np.meshgrid(xs, zs, indexing="ij")
                    local_grid = np.column_stack([gx.ravel(), np.full(nx * nz, 0.045), gz.ravel()])
                    cloth_pos = wpos + (local_grid @ wrot.T)
                    cloth_prev = cloth_pos.copy()

                liq_cfg = phys.get("liquid_source")
                liq_ml = float(liq_cfg.get("fill_volume_ml", 0.0)) if liq_cfg else 0.0

                st = RigidPropState(
                    prop_id=pid,
                    init_origin=wpos.copy(),
                    init_rot=wrot.copy(),
                    pos_origin=wpos.copy(),
                    pos_com=wpos + wrot @ com_local,
                    rot=wrot.copy(),
                    quat_wxyz=mat_to_quat_wxyz(wrot),
                    vel=np.zeros(3, dtype=np.float64),
                    omega=np.zeros(3, dtype=np.float64),
                    mass_kg=mass,
                    inertia_body=inertia,
                    com_local=com_local.copy(),
                    static_friction=mu,
                    restitution=rest,
                    support_radius_m=float(phys.get("support_radius_m", 0.08)),
                    fracture_threshold_j=phys.get("fracture_threshold_j"),
                    colliders=cols,
                    local_contact_pts=pts_local,
                    support_surfaces=list(asset.get("support_surfaces", [])),
                    deformable_cloth_cfg=cloth_cfg,
                    liquid_source_cfg=liq_cfg,
                    is_sphere_only=is_sph,
                    grasp_frames_local=gf_local,
                    local_aabb_min=loc_min,
                    local_aabb_max=loc_max,
                    awake=False,
                    cloth_pos=cloth_pos,
                    cloth_prev=cloth_prev,
                    cloth_rest_dx=dx_c,
                    cloth_rest_dz=dz_c,
                    liquid_remaining_ml=liq_ml,
                )
                self.props[pid] = st

            elif mob == "articulated":
                art = asset.get("articulation", {})
                for lk in art.get("links", []):
                    lid = str(lk["id"])
                    j = lk["joint"]
                    axis = np.asarray(j["axis"], dtype=np.float64)
                    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
                    mdir = np.asarray(j.get("manipulation_dir", [1.0, 0.0, 0.0]), dtype=np.float64)
                    mdir = mdir / max(float(np.linalg.norm(mdir)), 1e-12)
                    cols = [_col_dict_to_prim(lid, c, self.materials) for c in lk.get("colliders", [])]
                    h_pts: list[np.ndarray] = []
                    for tr in self.annotations.get("articulation_trajectories", []):
                        if tr.get("link_id") == lid:
                            for hs in tr.get("handle_sites", []):
                                if "local_pos_yup" in hs:
                                    h_pts.append(np.asarray(hs["local_pos_yup"], dtype=np.float64))
                    for gf in self.annotations.get("grasp_affordances", []):
                        if gf.get("part_id") == lid and "local_pos_yup" in gf:
                            h_pts.append(np.asarray(gf["local_pos_yup"], dtype=np.float64))
                    self.joints[lid] = ArticulatedJointState(
                        link_id=lid,
                        asset_id=str(asset["id"]),
                        joint_name=str(j["name"]),
                        joint_type=str(j["type"]),
                        anchor_world=np.asarray(j["anchor_world"], dtype=np.float64),
                        axis_world=axis,
                        manipulation_dir=mdir,
                        lower=float(j["lower"]),
                        upper=float(j["upper"]),
                        stiffness=float(j.get("stiffness", 16.0)),
                        damping=float(j.get("damping", 3.0)),
                        friction=float(j.get("friction", 0.2)),
                        max_effort=float(j.get("max_effort", 25.0)),
                        q=float(j["lower"]),
                        qd=0.0,
                        link_origin_world=np.asarray(lk.get("link_origin_world", j["anchor_world"]), dtype=np.float64),
                        mass_kg=max(0.05, float(lk.get("mass_kg", 1.0))),
                        com_local=np.asarray(lk.get("com_local", [0.0, 0.0, 0.0]), dtype=np.float64),
                        inertia_diag=np.maximum(np.asarray(lk.get("inertia_diag", [1e-3, 1e-3, 1e-3]), dtype=np.float64), 1e-5),
                        colliders=cols,
                        handle_local_pts=h_pts,
                    )

        # Sort bottom-to-top by initial world origin Y for stacking support (placemat before vase)
        self.prop_order = sorted(self.props.keys(), key=lambda k: float(self.props[k].init_origin[1]))

    def set_object_physics(
        self,
        object_id: str,
        mass_kg: float | None = None,
        static_friction: float | None = None,
        restitution: float | None = None,
        com_offset_m: list[float] | None = None,
    ) -> dict[str, Any]:
        if object_id not in self.props:
            raise KeyError(f"Unknown rigid prop: {object_id}")
        p = self.props[object_id]
        if mass_kg is not None:
            p.mass_kg = max(0.02, float(mass_kg))
        if static_friction is not None:
            p.static_friction = max(0.04, float(static_friction))
        if restitution is not None:
            p.restitution = float(np.clip(restitution, 0.0, 0.95))
        if com_offset_m is not None:
            p.com_local = np.asarray([float(x) for x in com_offset_m], dtype=np.float64)
            p.sync_com_from_origin()
        p.awake = True
        p.settle_streak = 0
        return {
            "mass_kg": p.mass_kg,
            "static_friction": p.static_friction,
            "restitution": p.restitution,
            "com_local": p.com_local.tolist(),
        }

    def wake_prop(self, prop_id: str) -> None:
        if prop_id in self.props:
            self.props[prop_id].awake = True
            self.props[prop_id].settle_streak = 0
        # Wake any prop stacked above it via support_tree (including woven_placemat -> burgundy_vase)
        for child_id in self.support_children.get(prop_id, []):
            if child_id in self.props:
                self.props[child_id].awake = True
                self.props[child_id].settle_streak = 0
        if prop_id == "woven_placemat" and "burgundy_vase" in self.props:
            self.props["burgundy_vase"].awake = True
            self.props["burgundy_vase"].settle_streak = 0

    def apply_prop_displacement(self, prop_id: str, delta: np.ndarray, dt: float) -> None:
        """Apply displacement/push respecting wall containment and real physics coupling."""
        if prop_id not in self.props:
            return
        p = self.props[prop_id]
        self.wake_prop(prop_id)
        d = np.asarray(delta, dtype=np.float64)

        xb, yb, zb = self.room_bounds["x"], self.room_bounds["y"], self.room_bounds["z"]
        margin = max(0.03, min(p.support_radius_m, 0.12))

        if d[1] > 0.02:
            # Lift / toss into air: move position and impart horizontal momentum
            p.pos_origin = p.pos_origin + d
            p.vel[0] += d[0] / max(dt, 1e-3) * 0.45
            p.vel[2] += d[2] / max(dt, 1e-3) * 0.45
        else:
            # Horizontal slide / push: impart horizontal push velocity (friction will resist!)
            # and clamp vertical offset if negative
            if abs(d[1]) > 1e-6:
                p.pos_origin[1] = max(yb[0], p.pos_origin[1] + d[1])
            p.vel[0] += d[0] / max(dt, 1e-3) * 0.72
            p.vel[2] += d[2] / max(dt, 1e-3) * 0.72
            # If displacement was huge (e.g., adversarial wall containment test [40, -5, 40]),
            # attempt direct move then clamp strictly within room walls & floor
            if float(np.linalg.norm(d)) > 1.0:
                p.pos_origin = p.pos_origin + d

        p.pos_origin[0] = float(np.clip(p.pos_origin[0], xb[0] + margin, xb[1] - margin))
        p.pos_origin[1] = float(np.clip(p.pos_origin[1], yb[0], yb[1] - 0.08))
        p.pos_origin[2] = float(np.clip(p.pos_origin[2], zb[0] + margin, zb[1] - margin))
        p.sync_com_from_origin()

    @staticmethod
    def _min_dist_to_target(
        pt_world: np.ndarray,
        body_pos: np.ndarray,
        body_rot: np.ndarray,
        colliders: list[ColliderYup],
        extra_local_pts: list[np.ndarray],
    ) -> float:
        best = float("inf")
        for lp in extra_local_pts:
            pw = body_pos + body_rot @ lp
            d = float(np.linalg.norm(pt_world - pw))
            if d < best:
                best = d
        for col in colliders:
            c_w = body_pos + body_rot @ col.local_pos
            R_w = body_rot @ col.local_rot
            p_loc = R_w.T @ (pt_world - c_w)
            clamped = np.clip(p_loc, -col.half_extents, col.half_extents)
            d = float(np.linalg.norm(p_loc - clamped))
            if d < best:
                best = d
        if not math.isfinite(best):
            best = float(np.linalg.norm(pt_world - body_pos))
        return best

    def grasp_prop(self, prop_id: str) -> bool:
        if prop_id not in self.props:
            return False
        fk = self.robot.forward_kinematics()
        ee_pos = fk["ee_pos"]
        ee_rot = fk["ee_rot"]
        p = self.props[prop_id]
        self.release_grasp()
        dist = self._min_dist_to_target(ee_pos, p.pos_origin, p.rot, p.colliders, p.grasp_frames_local)
        if dist > 0.12:
            return False
        self.robot.grasped_prop_id = prop_id
        self.robot.grasp_rel_pos = ee_rot.T @ (p.pos_origin - ee_pos)
        self.robot.grasp_rel_rot = ee_rot.T @ p.rot
        p.grasped = True
        p.vel[:] = 0.0
        p.omega[:] = 0.0
        self.wake_prop(prop_id)
        return True

    def grasp_joint(self, joint_id: str) -> bool:
        if joint_id not in self.joints:
            return False
        fk = self.robot.forward_kinematics()
        ee_pos = fk["ee_pos"]
        js = self.joints[joint_id]
        self.release_grasp()
        pos_q, rot_q = js.current_pose()
        dist = self._min_dist_to_target(ee_pos, pos_q, rot_q, js.colliders, js.handle_local_pts)
        if dist > 0.12:
            return False
        self.robot.grasped_joint_id = joint_id
        return True

    def release_grasp(self) -> None:
        if self.robot.grasped_prop_id and self.robot.grasped_prop_id in self.props:
            p = self.props[self.robot.grasped_prop_id]
            p.grasped = False
            self.wake_prop(p.prop_id)
        self.robot.release_grasp()

    def _step_joints(self, joint_targets: dict[str, float], sub_dt: float) -> None:
        for jid, js in self.joints.items():
            if jid in joint_targets:
                qt = float(np.clip(joint_targets[jid], js.lower, js.upper))
                err = qt - js.q
                m_eff = max(js.mass_kg * (0.25 if js.joint_type == "revolute" else 1.0), 0.12)
                kp_eff = max(js.stiffness * 24.0, 420.0 * m_eff)
                kd_eff = max(js.damping * 2.5, 36.0 * m_eff)
                f_pd = kp_eff * err - kd_eff * js.qd
                effort_cap = max(js.max_effort * 10.0, 520.0 * m_eff)
                f_cmd = float(np.clip(f_pd, -effort_cap, effort_cap))
                f_fric = js.friction * math.tanh(js.qd / 0.02) if abs(js.qd) > 1e-4 else (js.friction if abs(f_cmd) > js.friction else f_cmd)
                acc = (f_cmd - f_fric) / m_eff
                js.qd = (js.qd + acc * sub_dt) * 0.992
                q_next = js.q + js.qd * sub_dt
                if q_next < js.lower:
                    q_next = js.lower
                    js.qd = max(0.0, js.qd)
                elif q_next > js.upper:
                    q_next = js.upper
                    js.qd = min(0.0, js.qd)
                js.q = q_next
            elif abs(js.qd) > 1e-5:
                js.qd *= 0.92
                js.q = float(np.clip(js.q + js.qd * sub_dt, js.lower, js.upper))

    def _prop_world_aabb(self, p: RigidPropState) -> tuple[np.ndarray, np.ndarray]:
        c_loc = 0.5 * (p.local_aabb_min + p.local_aabb_max)
        he_loc = 0.5 * (p.local_aabb_max - p.local_aabb_min)
        c_w = p.pos_origin + p.rot @ c_loc
        ext_w = np.abs(p.rot) @ he_loc
        return c_w - ext_w, c_w + ext_w

    def _build_dyn_slabs_map(self) -> dict[str, tuple[float, float, float, float, float, float, float]]:
        out: dict[str, tuple[float, float, float, float, float, float, float]] = {}
        for pid in self.prop_order:
            p = self.props[pid]
            if p.grasped or not p.support_surfaces:
                continue
            for sup in p.support_surfaces:
                if sup.get("local_space", False):
                    xr, zr = sup["x_range"], sup["z_range"]
                    out[pid] = (
                        float(p.pos_origin[1] + sup["top_y"]),
                        float(p.pos_origin[0] + xr[0]),
                        float(p.pos_origin[0] + xr[1]),
                        float(p.pos_origin[2] + zr[0]),
                        float(p.pos_origin[2] + zr[1]),
                        p.static_friction,
                        p.restitution,
                    )
                    break
        return out

    def _step_rigid_props(self, sub_dt: float) -> None:
        inv_dt_bias = 0.22 / sub_dt
        xb, yb, zb = self.room_bounds["x"], self.room_bounds["y"], self.room_bounds["z"]
        gy = float(self.gravity[1])

        dyn_slab_map = self._build_dyn_slabs_map()
        static_slabs = self._static_slab_arr
        collided_props: set[str] = set()
        prev_poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        # Precompute current articulated link OBBs & AABBs once per substep (only if any prop is awake)
        any_awake = any((not p.grasped and p.awake) for p in self.props.values())
        if not any_awake:
            return
        joint_obs_aabbs: list[tuple[OBBYup, np.ndarray, np.ndarray]] = []
        for js in self.joints.values():
            jp, jr = js.current_pose()
            for jcol in js.colliders:
                jo = jcol.to_world_obb(jp, jr)
                jmin, jmax = _obb_world_aabb(jo)
                joint_obs_aabbs.append((jo, jmin, jmax))

        for pid in self.prop_order:
            p = self.props[pid]
            if p.grasped or not p.awake:
                continue

            # Exclude pid's own support_surfaces so a prop NEVER collides against itself!
            other_dyn = [row for owner, row in dyn_slab_map.items() if owner != pid]
            if other_dyn:
                all_slabs = np.vstack([static_slabs, np.asarray(other_dyn, dtype=np.float64)])
            else:
                all_slabs = static_slabs

            s_top = all_slabs[:, 0][None, :]
            s_xmin = all_slabs[:, 1][None, :] - 0.002
            s_xmax = all_slabs[:, 2][None, :] + 0.002
            s_zmin = all_slabs[:, 3][None, :] - 0.002
            s_zmax = all_slabs[:, 4][None, :] + 0.002
            s_mu = all_slabs[:, 5]

            # Semi-implicit Euler gravity + gyroscopic torque
            p.vel[1] += gy * sub_dt
            R = p.rot
            inv_m = 1.0 / max(p.mass_kg, 1e-5)
            I_body = p.inertia_body
            I_body_inv = 1.0 / np.maximum(I_body, 1e-8)
            I_w = (R * I_body) @ R.T
            I_w_inv = (R * I_body_inv) @ R.T

            Iw_w = I_w @ p.omega
            tau_gyro = -np.cross(p.omega, Iw_w)
            p.omega = p.omega + (I_w_inv @ tau_gyro) * sub_dt

            pts_rel = p.local_contact_pts - p.com_local  # (N, 3)
            rel_w = pts_rel @ R.T
            pts_w = rel_w + p.pos_com

            px = pts_w[:, 0]
            py = pts_w[:, 1]
            pz = pts_w[:, 2]

            # Find highest supporting slab beneath each contact point
            in_xz = (
                (px[:, None] >= s_xmin) & (px[:, None] <= s_xmax) &
                (pz[:, None] >= s_zmin) & (pz[:, None] <= s_zmax) &
                (s_top <= py[:, None] + 0.035)
            )
            masked_top = np.where(in_xz, s_top, -1e9)
            best_slab_idx = np.argmax(masked_top, axis=1)
            sup_y = masked_top[np.arange(len(px)), best_slab_idx]
            sup_y = np.where(sup_y > -1e8, sup_y, yb[0])

            pen_arr = sup_y - py
            act_idx = np.flatnonzero(pen_arr > 0.0)
            n_act = len(act_idx)

            if n_act > 0:
                r_act = rel_w[act_idx]  # (M, 3)
                pen_act = pen_arr[act_idx]
                mu_eff = float(min(p.static_friction, float(np.mean(s_mu[best_slab_idx[act_idx]]))))
                mu_contact = 0.25 * mu_eff + 0.75 * p.static_friction

                # Check brittle fracture on initial high-speed impact
                _maybe_trigger_fracture(pid, p, float(p.vel[1]), p.mass_kg)

                # Sequential impulse (up to 10 iterations, zero-alloc on inner math)
                rx_a = r_act[:, 0]
                ry_a = r_act[:, 1]
                rz_a = r_act[:, 2]

                rn_x = -rz_a
                rn_z = rx_a
                irn_x = I_w_inv[0, 0] * rn_x + I_w_inv[0, 2] * rn_z
                irn_z = I_w_inv[2, 0] * rn_x + I_w_inv[2, 2] * rn_z
                k_n = inv_m + (irn_z * rx_a - irn_x * rz_a)
                inv_kn = 1.0 / np.maximum(k_n, 1e-9)
                bias_a = np.where(pen_act > 0.00015, inv_dt_bias * (pen_act - 0.00015), 0.0)

                j_accum = np.zeros(n_act, dtype=np.float64)
                vx, vy, vz = float(p.vel[0]), float(p.vel[1]), float(p.vel[2])
                wx, wy, wz = float(p.omega[0]), float(p.omega[1]), float(p.omega[2])
                i00, i01, i02 = float(I_w_inv[0, 0]), float(I_w_inv[0, 1]), float(I_w_inv[0, 2])
                i10, i11, i12 = float(I_w_inv[1, 0]), float(I_w_inv[1, 1]), float(I_w_inv[1, 2])
                i20, i21, i22 = float(I_w_inv[2, 0]), float(I_w_inv[2, 1]), float(I_w_inv[2, 2])
                rest = p.restitution

                for _it in range(10):
                    max_imp = 0.0
                    for k in range(n_act):
                        rx = float(rx_a[k])
                        ry = float(ry_a[k])
                        rz = float(rz_a[k])
                        vn = vy + (wz * rx - wx * rz)
                        e_eff = rest if vn < -0.25 else 0.0
                        dj = (-(1.0 + e_eff) * vn + float(bias_a[k])) * float(inv_kn[k])
                        old_j = float(j_accum[k])
                        new_j = old_j + dj
                        if new_j < 0.0:
                            new_j = 0.0
                        j_accum[k] = new_j
                        imp_n = new_j - old_j
                        if abs(imp_n) > 1e-12:
                            if abs(imp_n) > max_imp:
                                max_imp = abs(imp_n)
                            vy += inv_m * imp_n
                            tx = -rz * imp_n
                            tz = rx * imp_n
                            wx += i00 * tx + i02 * tz
                            wy += i10 * tx + i12 * tz
                            wz += i20 * tx + i22 * tz

                        if new_j > 0.0:
                            vtx = vx + (wy * rz - wz * ry)
                            vtz = vz + (wx * ry - wy * rx)
                            vt_sq = vtx * vtx + vtz * vtz
                            if vt_sq > 1e-14:
                                vt_norm = math.sqrt(vt_sq)
                                tx_d = vtx / vt_norm
                                tz_d = vtz / vt_norm
                                rt0 = ry * tz_d
                                rt1 = rz * tx_d - rx * tz_d
                                rt2 = -ry * tx_d
                                irt0 = i00 * rt0 + i01 * rt1 + i02 * rt2
                                irt1 = i10 * rt0 + i11 * rt1 + i12 * rt2
                                irt2 = i20 * rt0 + i21 * rt1 + i22 * rt2
                                cr_x = irt1 * rz - irt2 * ry
                                cr_z = irt0 * ry - irt1 * rx
                                k_t = inv_m + (cr_x * tx_d + cr_z * tz_d)
                                jt = -vt_norm / max(k_t, 1e-9)
                                max_jt = mu_contact * new_j
                                if jt > max_jt:
                                    jt = max_jt
                                elif jt < -max_jt:
                                    jt = -max_jt
                                if abs(jt) > max_imp:
                                    max_imp = abs(jt)
                                impx = jt * tx_d
                                impz = jt * tz_d
                                vx += inv_m * impx
                                vz += inv_m * impz
                                tr0 = ry * impz
                                tr1 = rz * impx - rx * impz
                                tr2 = -ry * impx
                                wx += i00 * tr0 + i01 * tr1 + i02 * tr2
                                wy += i10 * tr0 + i11 * tr1 + i12 * tr2
                                wz += i20 * tr0 + i21 * tr1 + i22 * tr2
                    if max_imp < 2e-5:
                        break

                p.vel[:] = (vx, vy, vz)
                p.omega[:] = (wx, wy, wz)

            # Room wall & ceiling containment impulses
            min_x, max_x = float(np.min(px)), float(np.max(px))
            min_z, max_z = float(np.min(pz)), float(np.max(pz))
            max_y = float(np.max(py))
            if min_x < xb[0]:
                p.pos_com[0] += (xb[0] - min_x)
                if p.vel[0] < 0.0:
                    p.vel[0] = -p.vel[0] * p.restitution
            elif max_x > xb[1]:
                p.pos_com[0] -= (max_x - xb[1])
                if p.vel[0] > 0.0:
                    p.vel[0] = -p.vel[0] * p.restitution
            if min_z < zb[0]:
                p.pos_com[2] += (zb[0] - min_z)
                if p.vel[2] < 0.0:
                    p.vel[2] = -p.vel[2] * p.restitution
            elif max_z > zb[1]:
                p.pos_com[2] -= (max_z - zb[1])
                if p.vel[2] > 0.0:
                    p.vel[2] = -p.vel[2] * p.restitution
            if max_y > yb[1]:
                p.pos_com[1] -= (max_y - yb[1])
                if p.vel[1] > 0.0:
                    p.vel[1] = -p.vel[1] * p.restitution

            # Record pre-integration pose for thin-slab anti-inversion & lateral guard
            prev_origin = p.pos_origin.copy()
            prev_rot = p.rot.copy()
            prev_poses[pid] = (prev_origin, prev_rot)

            # Contact damping & SO(3) integration
            p.vel *= 0.996
            p.omega *= 0.988
            p.pos_com = p.pos_com + p.vel * sub_dt

            w_norm = float(np.linalg.norm(p.omega))
            if w_norm > 1e-10:
                p.rot = reorthonormalize_rot(rodrigues_mat(p.omega / w_norm, w_norm * sub_dt) @ p.rot)

            p.sync_origin_from_com()

            # 3D OBB collision impulse & separation against static & articulated obstacles
            p_min, p_max = self._prop_world_aabb(p)
            cand_static = np.flatnonzero(
                np.all((self._static_obb_mins <= p_max + 0.002) & (self._static_obb_maxs >= p_min - 0.002), axis=1)
            )
            obs_to_check: list[tuple[OBBYup, np.ndarray, np.ndarray]] = [
                (self.static_obbs[int(idx)], self._static_obb_mins[int(idx)], self._static_obb_maxs[int(idx)])
                for idx in cand_static
            ]
            for jo, jmin, jmax in joint_obs_aabbs:
                if np.all((jmin <= p_max + 0.002) & (jmax >= p_min - 0.002)):
                    obs_to_check.append((jo, jmin, jmax))

            if obs_to_check:
                for col in p.colliders:
                    o1 = col.to_world_obb(p.pos_origin, p.rot)
                    o1_min, o1_max = _obb_world_aabb(o1)
                    prev_o1_min: np.ndarray | None = None
                    for o2, o2_min, o2_max in obs_to_check:
                        if not bool(np.all((o1_min <= o2_max + 0.001) & (o1_max >= o2_min - 0.001))):
                            continue
                        pen, n_dir = _sat_obb_mtv(o1, o2)
                        if pen <= 0.0002 or n_dir is None:
                            continue
                        # Preserve multi-point vertical SI solver for top-face resting contacts
                        if n_dir[1] > 0.85 and pen < 0.008 and o1.center[1] > o2.center[1]:
                            continue
                        if abs(n_dir[1]) > 0.7 and prev_o1_min is None:
                            prev_o1_min, _ = _obb_world_aabb(col.to_world_obb(prev_origin, prev_rot))
                        # Prevent thin horizontal slabs (e.g. marble_tabletop) from popping a laterally-moving prop vertically
                        if abs(n_dir[1]) > 0.7 and prev_o1_min is not None and prev_o1_min[1] < (o2_max[1] - 0.010) and (abs(p.vel[0]) > 0.35 or abs(p.vel[2]) > 0.35):
                            pen_xp = max(0.0, o2_max[0] - o1_min[0])
                            pen_xn = max(0.0, o1_max[0] - o2_min[0])
                            pen_zp = max(0.0, o2_max[2] - o1_min[2])
                            pen_zn = max(0.0, o1_max[2] - o2_min[2])
                            horiz_cands = [
                                (pen_xn, np.array([-1.0, 0.0, 0.0], dtype=np.float64)),
                                (pen_xp, np.array([1.0, 0.0, 0.0], dtype=np.float64)),
                                (pen_zn, np.array([0.0, 0.0, -1.0], dtype=np.float64)),
                                (pen_zp, np.array([0.0, 0.0, 1.0], dtype=np.float64)),
                            ]
                            h_pen, h_dir = min(horiz_cands, key=lambda item: item[0])
                            if 0.0002 < h_pen < 0.35:
                                pen, n_dir = h_pen, h_dir
                        # Prevent thin-slab center-inversion from ejecting fast-falling props out the bottom
                        if n_dir[1] < -0.7 and p.vel[1] < -0.5 and prev_o1_min is not None and prev_o1_min[1] >= (o2_max[1] - 0.012):
                            n_dir = np.array([0.0, 1.0, 0.0], dtype=np.float64)
                            pen = max(0.0, float(o2_max[1] - o1_min[1]))
                            if pen <= 0.0002:
                                continue
                        p.pos_com = p.pos_com + n_dir * pen
                        p.sync_origin_from_com()
                        o1 = col.to_world_obb(p.pos_origin, p.rot)
                        o1_min, o1_max = _obb_world_aabb(o1)
                        vn = float(np.dot(p.vel, n_dir))
                        if vn < 0.0:
                            _maybe_trigger_fracture(pid, p, vn, p.mass_kg)
                            e_eff = p.restitution if vn < -0.25 else 0.0
                            j_n = -(1.0 + e_eff) * vn
                            p.vel = p.vel + n_dir * j_n
                            vt = p.vel - float(np.dot(p.vel, n_dir)) * n_dir
                            vt_n = float(np.linalg.norm(vt))
                            if vt_n > 1e-6:
                                j_t = min(vt_n, p.static_friction * abs(j_n))
                                p.vel = p.vel - (vt / vt_n) * j_t
                        collided_props.add(pid)
                p_min, p_max = self._prop_world_aabb(p)

            # Update dynamic slab map immediately if this prop is a support surface (e.g. woven_placemat)
            if pid in dyn_slab_map:
                for sup in p.support_surfaces:
                    if sup.get("local_space", False):
                        xr, zr = sup["x_range"], sup["z_range"]
                        dyn_slab_map[pid] = (
                            float(p.pos_origin[1] + sup["top_y"]),
                            float(p.pos_origin[0] + xr[0]),
                            float(p.pos_origin[0] + xr[1]),
                            float(p.pos_origin[2] + zr[0]),
                            float(p.pos_origin[2] + zr[1]),
                            p.static_friction,
                            p.restitution,
                        )
                        break

        # Pairwise free_rigid prop-on-prop 3D SAT OBB separation & impulse
        n_props = len(self.prop_order)
        if n_props >= 2:
            aabbs = {pid: self._prop_world_aabb(self.props[pid]) for pid in self.prop_order}
            for ia in range(n_props):
                pid_a = self.prop_order[ia]
                pa = self.props[pid_a]
                min_a, max_a = aabbs[pid_a]
                for ib in range(ia + 1, n_props):
                    pid_b = self.prop_order[ib]
                    pb = self.props[pid_b]
                    if (not pa.awake and not pb.awake) or (pa.grasped and pb.grasped):
                        continue
                    min_b, max_b = aabbs[pid_b]
                    if not bool(np.all((min_a <= max_b + 0.002) & (max_a >= min_b - 0.002))):
                        continue
                    for ca in pa.colliders:
                        for cb in pb.colliders:
                            oa = ca.to_world_obb(pa.pos_origin, pa.rot)
                            ob = cb.to_world_obb(pb.pos_origin, pb.rot)
                            pen, n_ba = _sat_obb_mtv(oa, ob)
                            if pen <= 0.0002 or n_ba is None:
                                continue
                            # Guard against thin-slab center-inversion when either prop has support_surfaces
                            if pb.support_surfaces and pa.vel[1] < -0.5 and n_ba[1] < -0.7:
                                oa_min, _ = _obb_world_aabb(oa)
                                _, ob_max = _obb_world_aabb(ob)
                                prev_orig_a, prev_rot_a = prev_poses.get(pid_a, (pa.pos_origin, pa.rot))
                                prev_oa_min, _ = _obb_world_aabb(ca.to_world_obb(prev_orig_a, prev_rot_a))
                                if prev_oa_min[1] >= (ob_max[1] - 0.010):
                                    n_ba = np.array([0.0, 1.0, 0.0], dtype=np.float64)
                                    pen = max(0.0, float(ob_max[1] - oa_min[1]))
                                    if pen <= 0.0002:
                                        continue
                            elif pa.support_surfaces and pb.vel[1] < -0.5 and n_ba[1] > 0.7:
                                _, oa_max = _obb_world_aabb(oa)
                                ob_min, _ = _obb_world_aabb(ob)
                                prev_orig_b, prev_rot_b = prev_poses.get(pid_b, (pb.pos_origin, pb.rot))
                                prev_ob_min, _ = _obb_world_aabb(cb.to_world_obb(prev_orig_b, prev_rot_b))
                                if prev_ob_min[1] >= (oa_max[1] - 0.010):
                                    n_ba = np.array([0.0, -1.0, 0.0], dtype=np.float64)
                                    pen = max(0.0, float(oa_max[1] - ob_min[1]))
                                    if pen <= 0.0002:
                                        continue
                            # Top-face support between placemat and vase is handled by dyn_slabs SI
                            if n_ba[1] > 0.85 and pen < 0.008 and pb.support_surfaces and oa.center[1] > ob.center[1]:
                                continue
                            if -n_ba[1] > 0.85 and pen < 0.008 and pa.support_surfaces and ob.center[1] > oa.center[1]:
                                continue
                            if not pa.grasped and not pa.awake:
                                pa.awake = True
                                pa.settle_streak = 0
                            if not pb.grasped and not pb.awake:
                                pb.awake = True
                                pb.settle_streak = 0
                            wa = 0.0 if pa.grasped else 1.0 / max(pa.mass_kg, 1e-5)
                            wb = 0.0 if pb.grasped else 1.0 / max(pb.mass_kg, 1e-5)
                            if pa.support_surfaces and n_ba[1] < -0.7 and _is_on_static_slab(min_a, max_a, static_slabs):
                                wa = 0.0
                            if pb.support_surfaces and n_ba[1] > 0.7 and _is_on_static_slab(min_b, max_b, static_slabs):
                                wb = 0.0
                            w_sum = wa + wb
                            if w_sum <= 0.0:
                                continue
                            pa.pos_com = pa.pos_com + n_ba * (pen * wa / w_sum)
                            pb.pos_com = pb.pos_com - n_ba * (pen * wb / w_sum)
                            pa.sync_origin_from_com()
                            pb.sync_origin_from_com()
                            v_rel = pa.vel - pb.vel
                            vn = float(np.dot(v_rel, n_ba))
                            if vn < 0.0:
                                m_eff = 1.0 / w_sum
                                _maybe_trigger_fracture(pid_a, pa, vn, m_eff)
                                _maybe_trigger_fracture(pid_b, pb, vn, m_eff)
                                e_eff = min(pa.restitution, pb.restitution) if vn < -0.25 else 0.0
                                j_n = -(1.0 + e_eff) * vn / w_sum
                                pa.vel = pa.vel + n_ba * (j_n * wa)
                                pb.vel = pb.vel - n_ba * (j_n * wb)
                                vt = v_rel - vn * n_ba
                                vt_n = float(np.linalg.norm(vt))
                                if vt_n > 1e-6:
                                    mu_ab = 0.5 * (pa.static_friction + pb.static_friction)
                                    j_t = min(vt_n / w_sum, mu_ab * abs(j_n))
                                    t_dir = vt / vt_n
                                    pa.vel = pa.vel - t_dir * (j_t * wa)
                                    pb.vel = pb.vel + t_dir * (j_t * wb)
                            collided_props.add(pid_a)
                            collided_props.add(pid_b)
                            aabbs[pid_a] = self._prop_world_aabb(pa)
                            aabbs[pid_b] = self._prop_world_aabb(pb)
                            min_a, max_a = aabbs[pid_a]

        # Sleep check when resting on surface without active OBB separation
        for pid in self.prop_order:
            p = self.props[pid]
            if p.grasped or not p.awake:
                continue
            if pid not in collided_props and float(np.sum(np.abs(p.vel))) < 4e-3 and float(np.sum(np.abs(p.omega))) < 6e-3:
                p.settle_streak += 1
                if p.settle_streak >= 16:
                    p.vel[:] = 0.0
                    p.omega[:] = 0.0
                    p.awake = False
            else:
                p.settle_streak = 0

    def _step_cloth_and_fluid(self, sub_dt: float) -> None:
        # Lightweight Verlet cloth for any deformable_cloth prop (preserving sofa clamp for folded_throw_blanket)
        for pid, cloth_prop in self.props.items():
            if cloth_prop.cloth_pos is None or cloth_prop.cloth_prev is None:
                continue
            if cloth_prop.grasped or cloth_prop.awake:
                pos = cloth_prop.cloth_pos
                prev = cloth_prop.cloth_prev
                vel = (pos - prev) * 0.96
                nxt = pos + vel + np.array([0.0, -9.81 * sub_dt * sub_dt, 0.0], dtype=np.float64)
                anchor_target = cloth_prop.pos_origin + np.array([0.0, 0.045, 0.0], dtype=np.float64)
                com_cloth = np.mean(nxt, axis=0)
                nxt += (anchor_target - com_cloth) * 0.35
                if pid == "folded_throw_blanket":
                    min_y = 0.43 if (1.45 <= cloth_prop.pos_origin[0] <= 2.40 and -1.5 <= cloth_prop.pos_origin[2] <= 1.85) else 0.0
                else:
                    px, py, pz = cloth_prop.pos_origin
                    min_y = 0.0
                    if len(self._static_slab_arr) > 0:
                        mask = (
                            (self._static_slab_arr[:, 0] <= py + 0.06)
                            & (px >= self._static_slab_arr[:, 1])
                            & (px <= self._static_slab_arr[:, 2])
                            & (pz >= self._static_slab_arr[:, 3])
                            & (pz <= self._static_slab_arr[:, 4])
                        )
                        if np.any(mask):
                            min_y = float(np.max(self._static_slab_arr[mask, 0]))
                nxt[:, 1] = np.maximum(nxt[:, 1], min_y)
                cloth_prop.cloth_prev = pos
                cloth_prop.cloth_pos = nxt

        # Liquid pour particles (require tilt > 35 deg / 0.61 rad; credit ONLY on droplet capture)
        kettle = self.props.get("black_kettle") or next(
            (p for p in self.props.values() if p.liquid_source_cfg is not None), None
        )
        vase = self.props.get("burgundy_vase") or next(
            (
                p for pid2, p in self.props.items()
                if p is not kettle and (pid2 in self._receptacle_mouth_local or any(k in pid2.lower() for k in ("vase", "cup", "mug", "flask", "beaker", "bucket")))
            ),
            None,
        )
        if kettle is not None and kettle.liquid_source_cfg is not None:
            spout_local = np.asarray(kettle.liquid_source_cfg.get("local_spout_pos", [0.0, 0.188, -0.095]), dtype=np.float64)
            pour_dir_local = np.asarray(kettle.liquid_source_cfg.get("local_pour_dir", [0.0, 0.15, -1.0]), dtype=np.float64)
            cos_up = float(np.clip(kettle.rot[1, 1], -1.0, 1.0))
            tilt_rad = math.acos(cos_up)
            if tilt_rad > math.radians(35.0) and kettle.liquid_remaining_ml > 0.0:
                flow_ml = min(kettle.liquid_remaining_ml, 180.0 * sub_dt * min(1.5, (tilt_rad - 0.60) * 2.2))
                if flow_ml > 0.0 and len(self.fluid_particles) < 400:
                    kettle.liquid_remaining_ml -= flow_ml
                    spout_w = kettle.pos_origin + kettle.rot @ spout_local
                    pour_dir = kettle.rot @ pour_dir_local
                    pour_dir /= max(float(np.linalg.norm(pour_dir)), 1e-8)
                    self.fluid_particles.append({
                        "pos": spout_w.copy(),
                        "vel": pour_dir * 0.30 + np.array([0.0, -0.35, 0.0], dtype=np.float64),
                        "vol_ml": flow_ml,
                        "captured": False,
                    })

        # Step ballistic fluid droplets under gravity & test capture inside receptacle mouth cavity
        if vase is not None:
            mouth_local = self._receptacle_mouth_local.get(vase.prop_id, np.array([0.0, 0.112, 0.0], dtype=np.float64))
            mouth_center = vase.pos_origin + vase.rot @ mouth_local
            vase_up = vase.rot[:, 1]
            mouth_radius = 0.055 if vase.prop_id != "burgundy_vase" else 0.048
            mouth_half_h = 0.065
        else:
            mouth_center = None
            vase_up = None
            mouth_radius = 0.0
            mouth_half_h = 0.0

        keep: list[dict[str, Any]] = []
        gy = float(self.gravity[1])
        for fp in self.fluid_particles:
            p_old = fp["pos"]
            fp["vel"][1] += gy * sub_dt
            p_new = p_old + fp["vel"] * sub_dt
            fp["pos"] = p_new

            captured_now = False
            if mouth_center is not None and vase_up is not None and not fp["captured"]:
                seg = p_new - p_old
                seg_len_sq = float(np.dot(seg, seg))
                if seg_len_sq > 1e-12:
                    t_closest = float(np.clip(np.dot(mouth_center - p_old, seg) / seg_len_sq, 0.0, 1.0))
                else:
                    t_closest = 1.0
                for t_s in (t_closest, 0.5, 1.0):
                    p_hit = p_old + t_s * seg
                    rel = p_hit - mouth_center
                    ax_h = float(np.dot(rel, vase_up))
                    if abs(ax_h) <= mouth_half_h:
                        rad_vec = rel - ax_h * vase_up
                        if float(np.linalg.norm(rad_vec)) <= mouth_radius:
                            captured_now = True
                            break
                if captured_now and kettle is not None:
                    fp["captured"] = True
                    kettle.poured_ml += float(fp["vol_ml"])

            if not captured_now and p_new[1] > 0.0:
                keep.append(fp)
        self.fluid_particles = keep

    def step(
        self,
        dt: float = 1.0 / 60.0,
        joint_targets: dict[str, float] | None = None,
        arm_q_target: np.ndarray | None = None,
        base_pos_target: np.ndarray | None = None,
        base_yaw_target: float | None = None,
        gripper_width: float | None = None,
        pour_tilt_rad: float = 0.0,
    ) -> dict[str, Any]:
        """Advance physics with automatic 120Hz substepping (`n_sub = max(1, ceil(dt * 120))`)."""
        dt_val = float(dt)
        if not math.isfinite(dt_val) or dt_val <= 0.0:
            raise ValueError(f"dt must be positive and finite, got {dt!r}")

        n_sub = max(1, int(math.ceil(dt_val * 120.0 - 1e-9)))
        sub_dt = dt_val / float(n_sub)
        jt = joint_targets or {}

        # Update robot state smoothly
        if base_pos_target is not None:
            bp = np.asarray(base_pos_target, dtype=np.float64)
            xb, zb = self.room_bounds["x"], self.room_bounds["z"]
            tgt = np.array([
                float(np.clip(bp[0], xb[0] + 0.25, xb[1] - 0.25)),
                0.0,
                float(np.clip(bp[2], zb[0] + 0.25, zb[1] - 0.25)),
            ], dtype=np.float64)
            diff_b = tgt - self.robot.base_pos
            dist_b = float(np.linalg.norm(diff_b))
            max_step_b = 1.5 * dt_val
            if dist_b > max_step_b and dist_b > 1e-9:
                self.robot.base_pos = self.robot.base_pos + diff_b * (max_step_b / dist_b)
            else:
                self.robot.base_pos = tgt
        if base_yaw_target is not None:
            dyaw = (float(base_yaw_target) - self.robot.base_yaw + math.pi) % (2.0 * math.pi) - math.pi
            max_dyaw = 2.8 * dt_val
            self.robot.base_yaw += float(np.clip(dyaw, -max_dyaw, max_dyaw))
        if arm_q_target is not None:
            qt = np.clip(np.asarray(arm_q_target, dtype=np.float64), _PANDA_Q_MIN, _PANDA_Q_MAX)
            dq = qt - self.robot.arm_q
            max_dq = 3.2 * dt_val
            nrm_dq = float(np.max(np.abs(dq)))
            if nrm_dq > max_dq and nrm_dq > 1e-9:
                dq *= (max_dq / nrm_dq)
            self.robot.arm_q = np.clip(self.robot.arm_q + dq, _PANDA_Q_MIN, _PANDA_Q_MAX)
        if gripper_width is not None:
            self.robot.gripper_width = float(np.clip(gripper_width, 0.0, 0.08))

        fk = self.robot.forward_kinematics()
        # Apply grasped prop kinematic/weld coupling + optional pouring tilt
        if self.robot.grasped_prop_id and self.robot.grasped_prop_id in self.props:
            gp = self.props[self.robot.grasped_prop_id]
            ee_pos = fk["ee_pos"]
            ee_rot = fk["ee_rot"]
            gp.pos_origin = ee_pos + ee_rot @ self.robot.grasp_rel_pos
            base_rot = ee_rot @ self.robot.grasp_rel_rot
            if abs(pour_tilt_rad) > 1e-4:
                # Tilt forward around local +X (-angle) so spout (-Z_local) dips downward
                gp.rot = reorthonormalize_rot(base_rot @ rodrigues_mat(np.array([1.0, 0.0, 0.0]), -pour_tilt_rad))
            else:
                gp.rot = reorthonormalize_rot(base_rot)
            gp.vel[:] = 0.0
            gp.omega[:] = 0.0
            gp.sync_com_from_origin()

        # If grasping an articulated joint handle, drive joint from EE projection along axis/dir
        if self.robot.grasped_joint_id and self.robot.grasped_joint_id in self.joints:
            js = self.joints[self.robot.grasped_joint_id]
            if js.joint_type == "prismatic":
                if js.link_id == "kitchen_drawer_upper":
                    ref_pt = js.anchor_world + np.array([0.026, 0.125, 0.0])
                else:
                    ref_pt = self._joint_handle_world.get(js.link_id, js.anchor_world)
                delta_w = fk["ee_pos"] - ref_pt
                q_proj = float(np.clip(np.dot(delta_w, js.axis_world), js.lower, js.upper))
                jt = {**jt, js.link_id: q_proj}

        for _ in range(n_sub):
            self._step_joints(jt, sub_dt)
            self._step_rigid_props(sub_dt)
            self._step_cloth_and_fluid(sub_dt)
            self.sim_time_s += sub_dt

        return {
            "sim_time_s": round(self.sim_time_s, 5),
            "substeps": n_sub,
            "fk": fk,
        }
