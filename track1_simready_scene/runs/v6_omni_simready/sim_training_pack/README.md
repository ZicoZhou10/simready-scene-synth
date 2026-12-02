# SimReady R2 Standalone Embodied Training Pack (`v6_omni_simready`)

100% self-contained embodied manipulation environment (`scene_id=v6_omni_simready`, `archetype=photo_reconstructed`, Y-up right-handed meters, `simready.blueprint.v2`).

## Contents
- **Environment & Physics Engine**:
  - `load_for_training.py` — standalone entrypoint (`SimReadyRoomEnv` + `--self-test`)
  - `env_v2.py` — Gymnasium-style `SimReadyRoomEnv` coupling physics, tasks, safety shield, and ModernGL sensors
  - `physics_so3_py.py` — pure NumPy 120Hz `SO(3)` sequential-impulse multi-contact + 12-joint + cloth/fluid + 7-DOF Franka Panda mobile manipulator IK engine
  - `moderngl_sensors.py` — RTX 3070 OpenGL 3.3 MRT offscreen renderer (`rgb`, `depth_m`, `normals`, `semantic_mask` via `R32I`, `wrist_rgb`, `wrist_depth_m`, `lidar_points`)
  - `sim_verifier_v2.py` — vectorized `<2s` SimReady static + dynamic + `UsdGeom.Mesh` + ROC verifier
- **SimReady Scene Artifacts**:
  - `blueprint_v2.json`, `spec.json`, `blueprint.json`
  - `scene.usda` (8,690 `UsdGeom.Mesh` triangles)
  - `scene.xml` (MuJoCo MJCF with Z-up conversion `Rx(+90deg)`)
  - `annotations.json` (31 parts, 2 apertures, 30 grasp affordances, 2 forbidden zones, 4 tasks, 15 free rigid props)
  - `scene_roc.npz`, `roc_stats.json` (571,674 lossless Morton octree voxels @ 3.90625 mm)

## Quickstart
```bash
python load_for_training.py --self-test
```

```python
from pathlib import Path
from load_for_training import SimReadyRoomEnv

env = SimReadyRoomEnv(Path("."))
obs = env.reset(task_id='task_kettle_handle_grasp', randomize_physics=True, seed=42)
obs, reward, done, info = env.step({
    "base_pos_target": [-0.831, 0.0, -0.663],
    "ee_target_yup": [-1.413, 1.33, 0.7320000000000001],
    "gripper_width": 0.04,
})
```
