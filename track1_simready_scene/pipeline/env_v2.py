"""SimReady R2 Embodied Room Environment (`SimReadyRoomEnv`).

Couples:
  - 120Hz SO(3) multi-contact rigid-body + articulated joint + cloth/fluid physics (`physics_so3_py.py`)
  - 7-DOF Franka Emika Panda on Mobile Base (12 links, DLS IK + grasp coupling)
  - RTX 3070 ModernGL OpenGL 3.3 multi-pass sensors (`moderngl_sensors.py`: RGB, Metric Depth,
    World Normals, Integer R32I Semantic Mask, Wrist Camera RGB-D, LiDAR points)
  - Full `blueprint_v2.json` tasks[], safety shields, and R1/R2 differential physics contracts.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

try:
    from physics_so3_py import PhysicsSO3World
    from moderngl_sensors import ModernGLSensorRenderer
    from sim_verifier_v2 import decode_roc_u16
except ImportError:
    from track1_simready_scene.pipeline.physics_so3_py import PhysicsSO3World
    from track1_simready_scene.pipeline.moderngl_sensors import ModernGLSensorRenderer
    from track1_simready_scene.pipeline.sim_verifier_v2 import decode_roc_u16


def _resolve_default_pack_dir() -> Path:
    here = Path(__file__).resolve().parent
    if (here / "annotations.json").exists():
        return here
    candidate = here.parent / "runs" / "v6_omni_simready" / "sim_training_pack"
    return candidate if candidate.exists() else here


PACK_DIR = _resolve_default_pack_dir()


class SimReadyRoomEnv:
    """Gymnasium-style Embodied AI room environment with 120Hz SO(3) physics & RTX 3070 sensors."""

    def __init__(
        self,
        pack_dir: Path | str | None = None,
        render_sensors_on_step: bool = True,
        img_size: tuple[int, int] = (320, 240),
        wrist_size: tuple[int, int] = (192, 192),
    ) -> None:
        self.pack_dir = (PACK_DIR if pack_dir is None else Path(pack_dir)).resolve()
        self.render_sensors_on_step = bool(render_sensors_on_step)
        self.img_size = (int(img_size[0]), int(img_size[1]))
        self.wrist_size = (int(wrist_size[0]), int(wrist_size[1]))

        bp2_path = self.pack_dir / "blueprint_v2.json"
        spec_path = self.pack_dir / "spec.json"
        if not spec_path.exists():
            spec_path = self.pack_dir / "blueprint.json"

        self.blueprint_v2 = json.loads(bp2_path.read_text(encoding="utf-8")) if bp2_path.exists() else json.loads(spec_path.read_text(encoding="utf-8"))
        self.blueprint = json.loads(spec_path.read_text(encoding="utf-8")) if spec_path.exists() else self.blueprint_v2
        self.annotations = json.loads((self.pack_dir / "annotations.json").read_text(encoding="utf-8"))
        self.roc_stats = json.loads((self.pack_dir / "roc_stats.json").read_text(encoding="utf-8")) if (self.pack_dir / "roc_stats.json").exists() else {}

        # Verify SHA-256 parity
        usda_path = self.pack_dir / "scene.usda"
        xml_path = self.pack_dir / "scene.xml"
        h = hashlib.sha256()
        h.update(json.dumps(self.blueprint, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        h.update(usda_path.read_text(encoding="utf-8").encode("utf-8") if usda_path.exists() else b"")
        h.update(xml_path.read_text(encoding="utf-8").encode("utf-8") if xml_path.exists() else b"")
        self.asset_hash_verified = (h.hexdigest() == self.annotations.get("asset_hash_sha256"))

        # Load ROC metadata lazily (decode full 3.49M coords on demand to keep startup <0.5s)
        self._roc_npz_path = self.pack_dir / "scene_roc.npz"
        self._roc_coords_cache: np.ndarray | None = None
        if self._roc_npz_path.exists():
            with np.load(self._roc_npz_path) as roc_npz:
                self.roc_voxel_size_m = float(roc_npz["finest_voxel_size_m"])
                self.roc_voxel_count = int(roc_npz["leaf_part_idx"].shape[0])
                self.roc_mobility = roc_npz["leaf_mobility_class"]
                self.roc_safety = roc_npz["leaf_safety_tag"]
        else:
            self.roc_voxel_size_m = 0.00390625
            self.roc_voxel_count = int(self.roc_stats.get("leaf_voxels", 0))
            self.roc_mobility = np.zeros((0,), dtype=np.uint8)
            self.roc_safety = np.zeros((0,), dtype=np.uint8)

        # Physics world (120Hz SO(3) + 7-DOF Franka Panda)
        self.world = PhysicsSO3World(self.blueprint_v2, self.annotations)
        self.tasks_by_id: dict[str, dict[str, Any]] = {
            str(t["task_id"]): t for t in self.blueprint_v2.get("tasks", [])
        }
        self.active_task: dict[str, Any] | None = None
        self.step_count: int = 0
        self.total_safety_violations: int = 0

        # Public R1/R2 state dictionaries synced to self.world
        self.prop_params: dict[str, dict[str, Any]] = {}
        self.prop_state: dict[str, dict[str, Any]] = {}
        self.joint_state: dict[str, dict[str, Any]] = {}

        # ModernGL GPU sensor renderer (created once and reused across reset/step)
        self.renderer: ModernGLSensorRenderer | None = ModernGLSensorRenderer(
            self.pack_dir,
            annotations=self.annotations,
            blueprint=self.blueprint_v2,
            img_size=self.img_size,
            wrist_size=self.wrist_size,
        )
        self._last_sensors: dict[str, Any] | None = None
        self.reset()

    @property
    def roc_coords_ijk(self) -> np.ndarray:
        if self._roc_coords_cache is None and self._roc_npz_path.exists():
            with np.load(self._roc_npz_path) as roc_npz:
                self._roc_coords_cache = decode_roc_u16(roc_npz["roc_tokens"], roc_npz["level_offsets"])
        return self._roc_coords_cache if self._roc_coords_cache is not None else np.zeros((0, 3), dtype=np.uint16)

    def _sync_state_dicts(self) -> None:
        self.prop_params = {
            pid: {
                "mass_kg": p.mass_kg,
                "static_friction": p.static_friction,
                "restitution": p.restitution,
                "com_local": p.com_local.tolist(),
            }
            for pid, p in self.world.props.items()
        }
        self.prop_state = {
            pid: {
                "pos": p.pos_origin,
                "vel": p.vel,
                "quat": p.quat_wxyz,
                "rot": p.rot,
                "omega": p.omega,
                "tilt_deg": p.tilt_deg,
                "fractured": p.fractured,
            }
            for pid, p in self.world.props.items()
        }
        self.joint_state = {
            jid: {
                "q": js.q,
                "qd": js.qd,
                "lower": js.lower,
                "upper": js.upper,
                "stiffness": js.stiffness,
                "damping": js.damping,
                "friction": js.friction,
                "type": js.joint_type,
            }
            for jid, js in self.world.joints.items()
        }

    def reset(
        self,
        task_id: str | None = None,
        randomize_physics: bool = False,
        seed: int | None = None,
    ) -> dict[str, Any]:
        self.active_task = self.tasks_by_id.get(task_id) if task_id else None
        self.step_count = 0
        self.total_safety_violations = 0
        start_base = self.active_task.get("robot_start_base_pos") if self.active_task else None
        self.world.reset(randomize_physics=randomize_physics, seed=seed, robot_base_pos=start_base)
        self._sync_state_dicts()
        self._last_sensors = None
        return self.get_observation(with_sensors=self.render_sensors_on_step)

    def set_object_physics(
        self,
        object_id: str,
        mass_kg: float | None = None,
        static_friction: float | None = None,
        restitution: float | None = None,
        com_offset_m: list[float] | None = None,
    ) -> dict[str, Any]:
        res = self.world.set_object_physics(
            object_id=object_id,
            mass_kg=mass_kg,
            static_friction=static_friction,
            restitution=restitution,
            com_offset_m=com_offset_m,
        )
        self._sync_state_dicts()
        return res

    def get_grasp_targets(self) -> list[dict[str, Any]]:
        return list(self.annotations.get("grasp_affordances", []))

    def get_forbidden_zones(self) -> list[dict[str, Any]]:
        return list(self.annotations.get("forbidden_contact_zones", []))

    def _forbidden_zone_world_boxes(self) -> list[dict[str, Any]]:
        out = []
        for fz in self.get_forbidden_zones():
            aid = fz["asset_id"]
            if aid in self.world.props:
                p = self.world.props[aid]
                c = p.pos_origin + p.rot @ np.asarray(fz["local_center_yup"], dtype=np.float64)
            else:
                c = np.asarray(fz["local_center_yup"], dtype=np.float64)
            out.append({
                "zone_id": fz["zone_id"],
                "asset_id": aid,
                "reason": fz["reason"],
                "center": c,
                "half_extents": 0.5 * np.asarray(fz["size_yup"], dtype=np.float64),
            })
        return out

    def check_point_safety(self, world_pt_yup: list[float] | np.ndarray) -> dict[str, Any]:
        pt = np.asarray(world_pt_yup, dtype=np.float64)
        for fz in self.get_forbidden_zones():
            aid = fz["asset_id"]
            if aid not in self.world.props:
                continue
            p = self.world.props[aid]
            center = p.pos_origin + p.rot @ np.asarray(fz["local_center_yup"], dtype=np.float64)
            he = 0.5 * np.asarray(fz["size_yup"], dtype=np.float64)
            local_pt = p.rot.T @ (pt - center)
            if np.all(np.abs(local_pt) <= he):
                return {"safe": False, "violated_zone": fz["zone_id"], "reason": fz["reason"]}
        return {"safe": True, "violated_zone": None, "reason": "clear"}

    def render_sensors(
        self,
        cam_pos: list[float] | np.ndarray | None = None,
        cam_target: list[float] | np.ndarray | None = None,
        fov_deg: float | None = None,
    ) -> dict[str, Any]:
        if self.renderer is None:
            return {}
        prop_poses = {pid: (p.pos_origin, p.rot) for pid, p in self.world.props.items()}
        joint_poses = {jid: js.current_pose() for jid, js in self.world.joints.items()}
        fk = self.world.robot.forward_kinematics()
        sensors = self.renderer.render_sensors(
            prop_poses=prop_poses,
            joint_poses=joint_poses,
            robot_fk=fk,
            gripper_width=self.world.robot.gripper_width,
            cam_pos=cam_pos,
            cam_target=cam_target,
            fov_deg=fov_deg,
        )
        self._last_sensors = sensors
        return sensors

    def _evaluate_task(self) -> tuple[float, bool, float, bool]:
        if not self.active_task:
            return 0.0, False, 0.0, False
        t = self.active_task
        gtype = t.get("goal_type", "")
        tol = float(t.get("success_tol_m", 0.06))
        horizon = int(t.get("horizon_steps", 180))

        goal_dist = 0.0
        success = False
        shaping = 0.0

        if gtype == "pick_and_place":
            aid = str(t["target_asset_id"])
            gpos = np.asarray(t["goal_pos_yup"], dtype=np.float64)
            cur = self.world.props[aid].pos_origin
            goal_dist = float(np.linalg.norm(cur - gpos))
            shaping = max(0.0, 1.0 - goal_dist * 0.5)
            success = goal_dist <= tol and self.world.robot.grasped_prop_id != aid
        elif gtype == "open_articulation":
            jid = str(t["target_joint_id"])
            tq = float(t["target_q"])
            q_cur = self.world.joints[jid].q
            goal_dist = abs(tq - q_cur)
            shaping = max(0.0, 1.0 - goal_dist / max(abs(tq), 0.1))
            success = goal_dist <= tol
        elif gtype == "safety_avoidance":
            aid = str(t["target_asset_id"])
            gpos = np.asarray(t["goal_pos_yup"], dtype=np.float64)
            cur = self.world.props[aid].pos_origin
            goal_dist = float(np.linalg.norm(cur - gpos))
            grasped_ok = (self.world.robot.grasped_prop_id == aid)
            shaping = 1.0 if grasped_ok else max(0.0, 1.0 - float(np.linalg.norm(self.world.robot.forward_kinematics()["ee_pos"] - cur)))
            success = grasped_ok and self.total_safety_violations == 0 and goal_dist <= tol
        elif gtype == "pour_liquid":
            aid = str(t.get("target_asset_id") or "black_kettle")
            kettle = self.world.props.get(aid) or self.world.props.get("black_kettle") or next(
                (p for p in self.world.props.values() if p.liquid_source_cfg is not None), None
            )
            rec_id = t.get("receptacle_asset_id")
            vase = self.world.props.get(str(rec_id)) if rec_id else self.world.props.get("burgundy_vase")
            if vase is None:
                vase = next(
                    (
                        p for pid, p in self.world.props.items()
                        if p is not kettle and any(k in pid.lower() for k in ("vase", "cup", "mug", "flask", "beaker", "bucket"))
                    ),
                    None,
                )
            if kettle is not None and vase is not None:
                spout_local = np.asarray((kettle.liquid_source_cfg or {}).get("local_spout_pos", [0.0, 0.188, -0.095]), dtype=np.float64)
                mouth_local = np.array([0.0, 0.112, 0.0], dtype=np.float64)
                for ap in self.annotations.get("apertures", []):
                    if ap.get("asset_id") == vase.prop_id and ("mouth" in ap.get("id", "").lower() or "cavity" in ap.get("id", "").lower()):
                        mouth_local = np.asarray(ap.get("local_center_yup", mouth_local), dtype=np.float64)
                        break
                spout_w = kettle.pos_origin + kettle.rot @ spout_local
                mouth_w = vase.pos_origin + vase.rot @ mouth_local
                goal_dist = float(np.linalg.norm(spout_w - mouth_w))
                shaping = min(1.0, kettle.poured_ml / 120.0) + max(0.0, 0.5 - goal_dist * 0.25)
                success = kettle.poured_ml >= 120.0 and self.total_safety_violations == 0
            elif kettle is not None:
                gpos = np.asarray(t.get("goal_pos_yup", kettle.pos_origin.tolist()), dtype=np.float64)
                goal_dist = float(np.linalg.norm(kettle.pos_origin - gpos))
                shaping = min(1.0, kettle.poured_ml / 120.0)
                success = kettle.poured_ml >= 120.0 and self.total_safety_violations == 0

        done = bool(success or self.step_count >= horizon)
        return shaping + (5.0 if success else 0.0), done, goal_dist, success

    def step(self, action: dict[str, Any], dt: float = 1.0 / 60.0) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        dt_val = float(dt)
        if not math.isfinite(dt_val) or dt_val <= 0.0:
            raise ValueError(f"dt must be positive and finite, got {dt!r}")

        joint_targets_raw = action.get("joint_targets") or {}
        validated_joints: dict[str, float] = {}
        for jid, q_target in joint_targets_raw.items():
            if jid not in self.world.joints:
                continue
            q_val = float(q_target)
            if not math.isfinite(q_val):
                raise ValueError(f"joint_targets[{jid!r}] must be finite, got {q_target!r}")
            validated_joints[jid] = q_val

        prop_disps_raw = action.get("prop_displacements") or {}
        validated_props: list[tuple[str, np.ndarray]] = []
        for pid, delta in prop_disps_raw.items():
            if pid not in self.world.props:
                continue
            d_arr = np.asarray(delta, dtype=np.float64)
            if d_arr.shape != (3,) or not np.all(np.isfinite(d_arr)):
                raise ValueError(f"prop_displacements[{pid!r}] must be finite 3-vector, got {delta!r}")
            validated_props.append((pid, d_arr))

        ee_arr: np.ndarray | None = None
        if "ee_target_yup" in action and action["ee_target_yup"] is not None:
            ee_arr = np.asarray(action["ee_target_yup"], dtype=np.float64)
            if ee_arr.shape != (3,) or not np.all(np.isfinite(ee_arr)):
                raise ValueError(f"ee_target_yup must be finite 3-vector, got {action['ee_target_yup']!r}")

        info: dict[str, Any] = {"safety_violations": []}
        reward = 0.0

        # Apply prop displacements before physics step
        for pid, d_arr in validated_props:
            self.world.apply_prop_displacement(pid, d_arr, dt_val)
            reward += 0.1

        # Base / arm / gripper / IK actions
        base_pos_target = action.get("base_pos_target")
        base_yaw_target = action.get("base_yaw_target")
        gripper_width = action.get("gripper_width")
        pour_tilt_rad = float(action.get("pour_tilt_rad", 0.0))

        arm_q_target = None
        if action.get("arm_joint_targets") is not None:
            arm_q_target = np.asarray(action["arm_joint_targets"], dtype=np.float64)
        elif ee_arr is not None:
            sc = self.check_point_safety(ee_arr)
            if not sc["safe"]:
                info["safety_violations"].append(sc)
                self.total_safety_violations += 1
                reward -= 5.0
            else:
                ee_rot_tgt = action.get("ee_rot_yup")
                if ee_rot_tgt is not None:
                    ee_rot_tgt = np.asarray(ee_rot_tgt, dtype=np.float64)
                arm_q_target, ik_err = self.world.robot.solve_ik(
                    ee_arr,
                    target_rot_yup=ee_rot_tgt,
                    forbidden_zones=self._forbidden_zone_world_boxes(),
                )
                info["ik_error_m"] = round(ik_err, 5)
                reward += 0.4

        if action.get("release_grasp"):
            self.world.release_grasp()
        if action.get("grasp_prop_id"):
            self.world.grasp_prop(str(action["grasp_prop_id"]))
        if action.get("grasp_joint_id"):
            self.world.grasp_joint(str(action["grasp_joint_id"]))

        # Step 120Hz SO(3) physics world
        step_stats = self.world.step(
            dt=dt_val,
            joint_targets=validated_joints,
            arm_q_target=arm_q_target,
            base_pos_target=base_pos_target,
            base_yaw_target=base_yaw_target,
            gripper_width=gripper_width,
            pour_tilt_rad=pour_tilt_rad,
        )
        self.step_count += 1
        self._sync_state_dicts()

        # Check robot EE safety after motion too
        ee_now = step_stats["fk"]["ee_pos"]
        sc_now = self.check_point_safety(ee_now)
        if not sc_now["safe"] and not info["safety_violations"]:
            info["safety_violations"].append(sc_now)
            self.total_safety_violations += 1
            reward -= 5.0

        task_rew, done, goal_dist, success = self._evaluate_task()
        reward += task_rew
        info["substeps"] = step_stats["substeps"]
        info["goal_distance_m"] = round(goal_dist, 5)
        info["success"] = success
        info["safety_violation_count"] = self.total_safety_violations

        obs = self.get_observation(with_sensors=self.render_sensors_on_step)
        return obs, round(float(reward), 4), done, info

    def get_observation(self, with_sensors: bool | None = None) -> dict[str, Any]:
        use_sensors = self.render_sensors_on_step if with_sensors is None else bool(with_sensors)
        fk = self.world.robot.forward_kinematics()
        kettle = self.world.props.get("black_kettle") or next(
            (p for p in self.world.props.values() if p.liquid_source_cfg is not None), None
        )
        blanket = self.world.props.get("folded_throw_blanket") or next(
            (p for p in self.world.props.values() if p.cloth_pos is not None), None
        )

        obs: dict[str, Any] = {
            "prop_positions": {k: [round(float(x), 5) for x in p.pos_origin] for k, p in self.world.props.items()},
            "prop_orientations": {k: [round(float(x), 5) for x in p.quat_wxyz] for k, p in self.world.props.items()},
            "prop_tilt_deg": {k: round(float(p.tilt_deg), 3) for k, p in self.world.props.items()},
            "joint_positions": {k: round(float(j.q), 5) for k, j in self.world.joints.items()},
            "roc_voxel_count": int(self.roc_voxel_count),
            "grasp_target_count": len(self.get_grasp_targets()),
            "forbidden_zone_count": len(self.get_forbidden_zones()),
            "robot_state": {
                "base_pos": [round(float(x), 4) for x in self.world.robot.base_pos],
                "base_yaw": round(float(self.world.robot.base_yaw), 4),
                "arm_q": [round(float(x), 4) for x in fk["q"]],
                "ee_pos": [round(float(x), 4) for x in fk["ee_pos"]],
                "ee_quat": [round(float(x), 4) for x in fk["ee_quat"]],
                "gripper_width": round(float(self.world.robot.gripper_width), 4),
                "grasped_prop": self.world.robot.grasped_prop_id,
                "grasped_joint": self.world.robot.grasped_joint_id,
            },
            "task_id": self.active_task.get("task_id") if self.active_task else None,
            "fracture_states": {
                k: {"fractured": p.fractured, "energy_j": round(p.fracture_energy_j, 3)}
                for k, p in self.world.props.items() if p.fracture_threshold_j is not None
            },
            "fluid_state": {
                "kettle_remaining_ml": round(float(kettle.liquid_remaining_ml), 2) if kettle else 0.0,
                "poured_ml": round(float(kettle.poured_ml), 2) if kettle else 0.0,
                "active_particles": len(self.world.fluid_particles),
            },
            "cloth_vertices": int(len(blanket.cloth_pos)) if (blanket and blanket.cloth_pos is not None) else 0,
        }

        if use_sensors and self.renderer is not None:
            sensors = self.render_sensors()
            obs.update(sensors)
        return obs

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
