"""Out-of-the-Box Standalone Embodied AI Training Loader & R2 SimReady Environment.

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
