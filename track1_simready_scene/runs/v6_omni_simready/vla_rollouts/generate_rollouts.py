"""Generate & Externally Verify Multi-Step VLA Rollouts via `SimReadyRoomEnv`.

Executes all 4 tasks in `blueprint_v2.json` strictly through `SimReadyRoomEnv.reset(task_id)`
and `SimReadyRoomEnv.step(action)` using mobile-base navigation, 7-DOF Franka DLS IK,
grasp coupling, pouring tilt, and forbidden-zone avoidance.

Saves per task in `vla_rollouts/`:
  - `<task_id>_trajectory.json`
  - `<task_id>_contact_sheet.png` (5 steps x 5 ModernGL passes: RGB | Depth | Normals | Semantic | Wrist RGB)
And summarizes verified metrics in `rollout_manifest.json`.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

ROLLOUT_DIR = Path(__file__).resolve().parent
RUN_DIR = ROLLOUT_DIR.parent
PACK_DIR = RUN_DIR / "sim_training_pack"
if str(PACK_DIR) not in sys.path:
    sys.path.insert(0, str(PACK_DIR))

from env_v2 import SimReadyRoomEnv  # noqa: E402


# ---------------------------------------------------------------------------
# Visualization Helpers for 5-Pass Contact Sheets
# ---------------------------------------------------------------------------

def _colorize_depth(depth_m: np.ndarray) -> np.ndarray:
    valid = (depth_m > 0.05) & (depth_m < 25.0)
    d_clip = np.clip(depth_m, 0.15, 6.5)
    t = 1.0 - (np.log(d_clip + 0.25) - math.log(0.40)) / (math.log(6.75) - math.log(0.40))
    t = np.where(valid, np.clip(t, 0.08, 1.0), 0.0)
    r = np.clip(t * 1.2, 0.0, 1.0)
    g = np.clip(np.sin(t * math.pi * 0.85) * 0.95, 0.0, 1.0)
    b = np.clip((1.0 - t) * 0.9 + 0.15, 0.0, 1.0) * (t > 0.01)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def _colorize_normals(normals: np.ndarray, depth_m: np.ndarray) -> np.ndarray:
    valid = (depth_m > 0.05) & (np.linalg.norm(normals, axis=-1) > 0.1)
    vis = np.where(valid[:, :, None], np.clip(normals * 0.5 + 0.5, 0.0, 1.0), 0.05)
    return (vis * 255.0).astype(np.uint8)


def _colorize_semantic(sem: np.ndarray) -> np.ndarray:
    h, w = sem.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for sid in np.unique(sem):
        si = int(sid)
        if si <= 0:
            out[sem == sid] = (14, 16, 20)
        else:
            r = (si * 73 + 47) % 210 + 40
            g = (si * 151 + 83) % 210 + 40
            b = (si * 211 + 29) % 210 + 40
            out[sem == sid] = (r, g, b)
    return out


def _build_contact_sheet(
    task_id: str,
    goal_type: str,
    frames: list[dict[str, Any]],
    out_path: Path,
) -> None:
    tile_w, tile_h = 256, 192
    cols = 5
    rows = len(frames)
    header_h = 42
    col_hdr_h = 26
    pad = 6
    W = cols * tile_w + (cols + 1) * pad
    H = header_h + col_hdr_h + rows * (tile_h + 20) + pad

    canvas = Image.new("RGB", (W, H), (14, 17, 23))
    draw = ImageDraw.Draw(canvas)

    last = frames[-1]
    title = (
        f"TASK: {task_id} ({goal_type})   |   "
        f"Steps: {last['step']}   |   Goal Dist: {last['goal_dist']:.3f}m   |   "
        f"Safety Violations: {last['safety_violations']}   |   Success: {last['success']}"
    )
    draw.rectangle([0, 0, W, header_h], fill=(22, 27, 36))
    draw.text((12, 13), title, fill=(235, 242, 250))

    col_names = ["1. PBR RGB", "2. Metric Depth", "3. World Normals", "4. Semantic Mask (R32I)", "5. Franka Wrist RGB"]
    for ci, cname in enumerate(col_names):
        x0 = pad + ci * (tile_w + pad)
        draw.text((x0 + 6, header_h + 6), cname, fill=(140, 200, 255))

    for ri, fr in enumerate(frames):
        y0 = header_h + col_hdr_h + ri * (tile_h + 20)
        rgb_img = Image.fromarray(fr["rgb"]).resize((tile_w, tile_h), Image.Resampling.BILINEAR)
        dep_img = Image.fromarray(_colorize_depth(fr["depth_m"])).resize((tile_w, tile_h), Image.Resampling.BILINEAR)
        nrm_img = Image.fromarray(_colorize_normals(fr["normals"], fr["depth_m"])).resize((tile_w, tile_h), Image.Resampling.BILINEAR)
        sem_img = Image.fromarray(_colorize_semantic(fr["semantic_mask"])).resize((tile_w, tile_h), Image.Resampling.NEAREST)
        wri_img = Image.fromarray(fr["wrist_rgb"]).resize((tile_w, tile_h), Image.Resampling.BILINEAR)

        for ci, im in enumerate((rgb_img, dep_img, nrm_img, sem_img, wri_img)):
            x0 = pad + ci * (tile_w + pad)
            canvas.paste(im, (x0, y0))
        lbl = f"Step {fr['step']:03d} [{fr['phase']}]  EE=({fr['ee_pos'][0]:.2f},{fr['ee_pos'][1]:.2f},{fr['ee_pos'][2]:.2f})  dist={fr['goal_dist']:.3f}m"
        draw.text((pad + 4, y0 + tile_h + 3), lbl, fill=(195, 205, 220))

    canvas.save(out_path, optimize=True)


# ---------------------------------------------------------------------------
# Closed-Loop Waypoint + IK Rollout Policies (Strictly via env.step())
# ---------------------------------------------------------------------------

def _run_episode(env: SimReadyRoomEnv, task_id: str, phases: list[dict[str, Any]]) -> dict[str, Any]:
    obs = env.reset(task_id=task_id, randomize_physics=False, seed=101)
    task_meta = env.active_task or {}
    goal_type = str(task_meta.get("goal_type", ""))

    trajectory: list[dict[str, Any]] = []
    key_frames: list[dict[str, Any]] = []
    total_reward = 0.0
    step_idx = 0
    done = False
    last_info: dict[str, Any] = {"goal_distance_m": 0.0, "success": False, "safety_violation_count": 0}

    def record_frame(phase_name: str, o: dict[str, Any], info: dict[str, Any]) -> None:
        sens = o if "rgb" in o else env.render_sensors()
        key_frames.append({
            "step": step_idx,
            "phase": phase_name,
            "rgb": sens["rgb"].copy(),
            "depth_m": sens["depth_m"].copy(),
            "normals": sens["normals"].copy(),
            "semantic_mask": sens["semantic_mask"].copy(),
            "wrist_rgb": sens["wrist_rgb"].copy(),
            "ee_pos": list(o["robot_state"]["ee_pos"]),
            "goal_dist": float(info.get("goal_distance_m", 0.0)),
            "safety_violations": int(info.get("safety_violation_count", 0)),
            "success": bool(info.get("success", False)),
        })

    record_frame("init", obs, {"goal_distance_m": 1.0, "safety_violation_count": 0, "success": False})

    for p_idx, ph in enumerate(phases):
        n_steps = int(ph["steps"])
        phase_name = str(ph["name"])
        for si in range(n_steps):
            act = dict(ph["action_fn"](si, n_steps, obs) if callable(ph.get("action_fn")) else ph["action"])
            obs, rew, done, last_info = env.step(act, dt=1.0 / 60.0)
            total_reward += rew
            step_idx += 1

            trajectory.append({
                "step": step_idx,
                "phase": phase_name,
                "base_pos": obs["robot_state"]["base_pos"],
                "base_yaw": obs["robot_state"]["base_yaw"],
                "arm_q": obs["robot_state"]["arm_q"],
                "ee_pos": obs["robot_state"]["ee_pos"],
                "gripper_width": obs["robot_state"]["gripper_width"],
                "grasped_prop": obs["robot_state"]["grasped_prop"],
                "grasped_joint": obs["robot_state"]["grasped_joint"],
                "kettle_pos": obs["prop_positions"]["black_kettle"],
                "toaster_pos": obs["prop_positions"]["black_toaster"],
                "drawer_q": obs["joint_positions"]["kitchen_drawer_upper"],
                "poured_ml": obs["fluid_state"]["poured_ml"],
                "reward": rew,
                "done": done,
                "success": bool(last_info.get("success", False)),
                "goal_distance_m": float(last_info.get("goal_distance_m", 0.0)),
                "safety_violations": int(last_info.get("safety_violation_count", 0)),
            })
            if done:
                break

        if p_idx in (0, 1, len(phases) - 2, len(phases) - 1) or done:
            if len(key_frames) < 5:
                record_frame(phase_name, obs, last_info)
        if done:
            break

    # Ensure last frame is always present and max 5 rows
    if key_frames[-1]["step"] != step_idx:
        sens_end = obs if "rgb" in obs else env.render_sensors()
        end_rec = {
            "step": step_idx,
            "phase": phases[-1]["name"],
            "rgb": sens_end["rgb"].copy(),
            "depth_m": sens_end["depth_m"].copy(),
            "normals": sens_end["normals"].copy(),
            "semantic_mask": sens_end["semantic_mask"].copy(),
            "wrist_rgb": sens_end["wrist_rgb"].copy(),
            "ee_pos": list(obs["robot_state"]["ee_pos"]),
            "goal_dist": float(last_info.get("goal_distance_m", 0.0)),
            "safety_violations": int(last_info.get("safety_violation_count", 0)),
            "success": bool(last_info.get("success", False)),
        }
        if len(key_frames) >= 5:
            key_frames[-1] = end_rec
        else:
            key_frames.append(end_rec)

    sens_final = obs if "rgb" in obs else env.render_sensors()
    traj_path = ROLLOUT_DIR / f"{task_id}_trajectory.json"
    traj_payload = {
        "task_id": task_id,
        "goal_type": goal_type,
        "instruction": task_meta.get("instruction", ""),
        "total_steps": step_idx,
        "total_reward": round(total_reward, 4),
        "done": bool(done),
        "success": bool(last_info.get("success", False)),
        "final_goal_distance_m": float(last_info.get("goal_distance_m", 0.0)),
        "safety_violations": int(last_info.get("safety_violation_count", 0)),
        "steps": trajectory,
    }
    traj_path.write_text(json.dumps(traj_payload, indent=2), encoding="utf-8")

    sheet_path = ROLLOUT_DIR / f"{task_id}_contact_sheet.png"
    _build_contact_sheet(task_id, goal_type, key_frames[:5], sheet_path)

    return {
        "task_id": task_id,
        "goal_type": goal_type,
        "total_steps": step_idx,
        "total_reward": round(total_reward, 4),
        "done": bool(done),
        "success": bool(last_info.get("success", False)),
        "final_goal_distance_m": float(last_info.get("goal_distance_m", 0.0)),
        "safety_violations": int(last_info.get("safety_violation_count", 0)),
        "trajectory_file": traj_path.name,
        "contact_sheet_file": sheet_path.name,
        "sensor_stats": {
            "rgb_shape": list(sens_final["rgb"].shape),
            "depth_min_m": round(float(np.min(sens_final["depth_m"][sens_final["depth_m"] > 0])), 4),
            "depth_max_m": round(float(np.max(sens_final["depth_m"])), 4),
            "unique_semantic_ids": int(len(np.unique(sens_final["semantic_mask"]))),
        },
    }


def _kettle_ee_for_kettle_pos(target_kettle_pos: list[float], obs: dict[str, Any]) -> list[float]:
    kp = np.asarray(obs["prop_positions"]["black_kettle"], dtype=np.float64)
    ep = np.asarray(obs["robot_state"]["ee_pos"], dtype=np.float64)
    return (np.asarray(target_kettle_pos, dtype=np.float64) + (ep - kp)).tolist()


def _quat_wxyz_to_mat(q: list[float] | np.ndarray) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / max(n, 1e-12), x / max(n, 1e-12), y / max(n, 1e-12), z / max(n, 1e-12)
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def _ry(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def main() -> None:
    t0 = time.perf_counter()
    env = SimReadyRoomEnv(PACK_DIR, render_sensors_on_step=False, img_size=(320, 240), wrist_size=(192, 192))

    grasp_state_t1: dict[str, np.ndarray] = {}
    grasp_state_t4: dict[str, np.ndarray] = {}

    def _upright_ee_rot(
        obs: dict[str, Any],
        cache: dict[str, np.ndarray],
        target_kettle_yaw: float | None = None,
    ) -> list[list[float]]:
        if "rel_rot" not in cache:
            r_ee = _quat_wxyz_to_mat(obs["robot_state"]["ee_quat"])
            r_k = _quat_wxyz_to_mat(obs["prop_orientations"]["black_kettle"])
            cache["rel_rot"] = r_ee.T @ r_k
            cache["yaw0"] = np.array([float(obs["robot_state"]["base_yaw"])], dtype=np.float64)
        if target_kettle_yaw is None:
            yaw_cur = float(obs["robot_state"]["base_yaw"])
            yaw0 = float(cache["yaw0"][0])
            k_yaw = yaw_cur - yaw0
        else:
            k_yaw = float(target_kettle_yaw)
        return (_ry(k_yaw) @ cache["rel_rot"].T).tolist()

    # 1) task_kettle_handle_grasp (pick_and_place)
    kettle_phases = [
        {"name": "nav_pregrasp", "steps": 28, "action": {
            "base_pos_target": [-1.14, 0.0, -0.66], "base_yaw_target": math.pi,
            "ee_target_yup": [-1.66, 1.03, -0.66], "gripper_width": 0.044,
        }},
        {"name": "approach_grasp", "steps": 16, "action_fn": lambda si, n, o: (
            grasp_state_t1.clear() if si == 0 else None,
            {
                "base_pos_target": [-1.14, 0.0, -0.66], "base_yaw_target": math.pi,
                "ee_target_yup": [-1.815, 1.018, -0.671],
                "gripper_width": 0.044 if si < n - 3 else 0.018,
                "grasp_prop_id": "black_kettle" if si == n - 1 else None,
            },
        )[1]},
        {"name": "lift_retract", "steps": 22, "action_fn": lambda si, n, o: {
            "base_pos_target": [-1.02, 0.0, -0.50], "base_yaw_target": math.pi * 0.65,
            "ee_target_yup": [-1.48, 1.24, -0.50],
            "ee_rot_yup": _upright_ee_rot(o, grasp_state_t1),
            "gripper_width": 0.018,
        }},
        {"name": "transport_table", "steps": 62, "action_fn": lambda si, n, o: {
            "base_pos_target": [-0.36, 0.0, -0.073], "base_yaw_target": 0.0,
            "ee_target_yup": _kettle_ee_for_kettle_pos([0.236, 0.90, -0.073], o),
            "ee_rot_yup": _upright_ee_rot(o, grasp_state_t1),
            "gripper_width": 0.018,
        }},
        {"name": "place_release", "steps": 36, "action_fn": lambda si, n, o: {
            "base_pos_target": [-0.36, 0.0, -0.073], "base_yaw_target": 0.0,
            "ee_target_yup": (
                _kettle_ee_for_kettle_pos([0.236, 0.765, -0.073], o)
                if si < 20 else
                [0.10, 0.96, -0.073]
            ),
            "ee_rot_yup": _upright_ee_rot(o, grasp_state_t1) if si < 20 else None,
            "gripper_width": 0.018 if si < 20 else 0.055,
            "release_grasp": (si == 20),
        }},
    ]

    # 2) task_open_upper_drawer (open_articulation)
    drawer_phases = [
        {"name": "nav_drawer", "steps": 24, "action": {
            "base_pos_target": [-0.88, 0.0, -1.513], "base_yaw_target": math.pi,
            "ee_target_yup": [-1.28, 0.78, -1.513], "gripper_width": 0.046,
        }},
        {"name": "grasp_handle", "steps": 14, "action_fn": lambda si, n, o: {
            "base_pos_target": [-0.88, 0.0, -1.513], "base_yaw_target": math.pi,
            "ee_target_yup": [-1.415, 0.78, -1.513],
            "gripper_width": 0.046 if si < n - 3 else 0.020,
            "grasp_joint_id": "kitchen_drawer_upper" if si == n - 1 else None,
        }},
        {"name": "pull_open_x", "steps": 45, "action_fn": lambda si, n, o: {
            "base_pos_target": [-0.88 + 0.36 * (si + 1) / n, 0.0, -1.513],
            "base_yaw_target": math.pi,
            "ee_target_yup": [-1.415 + 0.36 * (si + 1) / n, 0.78, -1.513],
            "gripper_width": 0.020,
        }},
    ]

    # 3) task_toaster_safety_avoid (safety_avoidance)
    toaster_phases = [
        {"name": "nav_safe_low", "steps": 24, "action": {
            "base_pos_target": [-1.14, 0.0, -0.353], "base_yaw_target": math.pi,
            "ee_target_yup": [-1.58, 0.96, -0.353], "gripper_width": 0.040,
        }},
        {"name": "approach_lever", "steps": 20, "action_fn": lambda si, n, o: {
            "base_pos_target": [-1.14, 0.0, -0.353], "base_yaw_target": math.pi,
            "ee_target_yup": [-1.705, 0.972, -0.353],
            "gripper_width": 0.040 if si < n - 4 else 0.016,
            "grasp_prop_id": "black_toaster" if si == n - 1 else None,
        }},
        {"name": "hold_safe", "steps": 8, "action": {
            "base_pos_target": [-1.14, 0.0, -0.353], "base_yaw_target": math.pi,
            "ee_target_yup": [-1.705, 0.972, -0.353], "gripper_width": 0.016,
        }},
    ]

    # 4) task_pour_kettle_vase (pour_liquid)
    pour_phases = [
        {"name": "nav_kettle", "steps": 26, "action": {
            "base_pos_target": [-1.14, 0.0, -0.68], "base_yaw_target": math.pi,
            "ee_target_yup": [-1.66, 1.03, -0.66], "gripper_width": 0.044,
        }},
        {"name": "grasp_kettle", "steps": 14, "action_fn": lambda si, n, o: (
            grasp_state_t4.clear() if si == 0 else None,
            {
                "base_pos_target": [-1.14, 0.0, -0.68], "base_yaw_target": math.pi,
                "ee_target_yup": [-1.815, 1.018, -0.671],
                "gripper_width": 0.044 if si < n - 3 else 0.018,
                "grasp_prop_id": "black_kettle" if si == n - 1 else None,
            },
        )[1]},
        {"name": "lift_transport_vase", "steps": 54, "action_fn": lambda si, n, o: {
            "base_pos_target": [-0.20, 0.0, -0.55], "base_yaw_target": 0.0,
            "ee_target_yup": _kettle_ee_for_kettle_pos([0.456, 1.04, -0.63], o),
            "ee_rot_yup": _upright_ee_rot(o, grasp_state_t4, target_kettle_yaw=math.pi * (si + 1) / n),
            "gripper_width": 0.018,
        }},
        {"name": "pour_into_vase", "steps": 85, "action_fn": lambda si, n, o: {
            "base_pos_target": [-0.20, 0.0, -0.55], "base_yaw_target": 0.0,
            "ee_target_yup": _kettle_ee_for_kettle_pos([0.456, 1.02, -0.63], o),
            "ee_rot_yup": _upright_ee_rot(o, grasp_state_t4, target_kettle_yaw=math.pi),
            "gripper_width": 0.018,
            "pour_tilt_rad": min(1.05, 0.45 + 0.65 * (si + 1) / 25.0),
        }},
    ]

    summaries = [
        _run_episode(env, "task_kettle_handle_grasp", kettle_phases),
        _run_episode(env, "task_open_upper_drawer", drawer_phases),
        _run_episode(env, "task_toaster_safety_avoid", toaster_phases),
        _run_episode(env, "task_pour_kettle_vase", pour_phases),
    ]
    env.close()

    # Independent verification pass across saved trajectory JSONs
    room_x = [-2.061, 2.732]
    room_z = [-2.563, 3.211]
    verified_all = True
    for s in summaries:
        tjson = json.loads((ROLLOUT_DIR / s["trajectory_file"]).read_text(encoding="utf-8"))
        steps = tjson["steps"]
        finite_ok = all(
            all(math.isfinite(v) for v in st["ee_pos"]) and all(math.isfinite(v) for v in st["kettle_pos"])
            for st in steps
        )
        bounds_ok = all(
            (room_x[0] <= st["kettle_pos"][0] <= room_x[1])
            and (0.0 <= st["kettle_pos"][1] <= 2.681)
            and (room_z[0] <= st["kettle_pos"][2] <= room_z[1])
            for st in steps
        )
        s["independent_verify_pass"] = bool(
            s["done"] and s["success"] and s["safety_violations"] == 0 and finite_ok and bounds_ok
        )
        if not s["independent_verify_pass"]:
            verified_all = False

    manifest = {
        "schema_version": "simready.vla_rollouts.v1",
        "scene_id": "photo_cv_ee5a26c2fb",
        "rollout_count": len(summaries),
        "all_succeeded": all(s["success"] and s["done"] for s in summaries),
        "all_independently_verified": verified_all,
        "total_safety_violations": sum(s["safety_violations"] for s in summaries),
        "generation_runtime_s": round(time.perf_counter() - t0, 3),
        "rollouts": summaries,
    }
    (ROLLOUT_DIR / "rollout_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
