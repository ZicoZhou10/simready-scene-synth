# simready-scene-synth

**English** | [简体中文](README_zh.md)

[![Live Demo](https://img.shields.io/badge/Live_Demo-Launch_3D_Workbench-2563eb?style=for-the-badge)](https://zicozhou10.github.io/simready-scene-synth/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)](LICENSE)

Single-photo to **SimReady 3D Scene Compiler** — **100% procedural code, zero Diffusion-generated 3D assets, zero runtime CDN dependencies**, compiling one unified Structured IR into **two synchronized deliverables**:

1. **Out-of-the-Box Embodied Training Pack (`sim_training_pack/`)**: Zero-divergence single-source export of `84` OpenUSD `UsdGeom.Mesh` prims (`.usda`) + MuJoCo MJCF (`.xml`) + Depth-11 (`3.90625 mm` / `571,674` voxels) Part-Aware Morton ROC + headless RTX ModernGL multi-pass sensors (RGB / Metric Depth / World Normals / 37-ID part/instance segmentation across 22 annotated part classes plus articulated bases & robot / Franka Wrist RGB) and `4/4` successful closed-loop 7-DOF IK oracle manipulation trajectories validating the VLA-ready 5-channel sensor & safety-shield API.
2. **Interactive WebGL2 Workbench ([Live Browser Demo](https://zicozhou10.github.io/simready-scene-synth/))**: Double-click `file:///` offline capable, featuring photo wipe-curtain overlay, 12 articulated joints, free 3D drag/drop physics (`120 Hz` `SO(3)` rigid body / Verlet cloth / `232`-particle pouring / brittle fracture), 7-DOF Franka Panda IK point-and-grasp, and real-time SSR / GTAO / volumetric sunlight toggles.

![Photo to SimReady 3D Reconstruction](track1_simready_scene/runs/v6_omni_simready/eval_r2/eval_shots_r2/hero_t1.png)

![VLA Franka Kettle Handle Grasp 5-Channel Rollout](track1_simready_scene/runs/v6_omni_simready/vla_rollouts/task_kettle_handle_grasp_contact_sheet.png)

---

## Quick Start

- **Play Live in Browser**: [https://zicozhou10.github.io/simready-scene-synth/](https://zicozhou10.github.io/simready-scene-synth/)
- **Run Offline (`file:///` double-click)**: [`track1_simready_scene/runs/v6_omni_simready/index.html`](track1_simready_scene/runs/v6_omni_simready/index.html)
- **Verify Embodied Training Pack (`USD / MJCF / ROC / ModernGL / SO(3)`)**:
  ```bash
  python track1_simready_scene/runs/v6_omni_simready/sim_training_pack/load_for_training.py --self-test
  ```

---

## Verified Benchmarks

| Metric | Verified Result |
| :--- | :--- |
| **4-Tier Anti-Reward-Hacking Auto-Eval** | **`32 / 32 (100%)`** · `139.3 FPS` · `343` Draw Calls · `99,260` Tris |
| **Single-Source Multi-Format Export** | `84` `UsdGeom.Mesh` (`8,690` USD/collider tris) · `15` rigid props · `12` 1-DOF joints · `30` grasp affordances · `571,674` Depth-11 ROC voxels (`3.91 mm`) |
| **Physics & Offscreen GPU Sensors** | Physics verification `0.80–2.83 s` (`2.83 s` flagship, `1.17 s` 13-room suite mean) · 7-DOF Franka IK error `0.0011 m` · ModernGL MRT (`240×320`) · **`4 / 4` scripted IK oracle tasks passed (`0` safety-zone violations)** |
| **Combinatorial Room Generalization** | **`13 / 13` PASS** (`6` canonical archetypes + `7` held-out variants; see [`generalization_eval.json`](track1_simready_scene/runs/v6_multi_archetype/generalization_eval.json)) |
| **3-Way AB/BA Blind Arena** | **`30.00 / 40` (`8W-0L-0T` isolated dual-subagent AB/BA blind arena; see [`blind_arena_summary_r2.md`](track1_simready_scene/eval/blind_arena_summary_r2.md))** vs R1 (`23.25`) & single-shot `v0` baseline (`20.50`) |
| **Synthetic Training Dataset** | [`track1_simready_dataset.jsonl`](track1_simready_scene/data/track1_simready_dataset.jsonl) (**`64` records · `3.77 MB`**, SFT / Agentic RSI / DPO / RLVR) |

---

## Repository Layout

```text
simready-scene-synth/
├── index.html                                         # GitHub Pages live demo redirect
├── vendor/three/                                      # Vendored Three.js r170 (13 files, 100% offline)
└── track1_simready_scene/
    ├── pipeline/                                      # IR v2 compiler, CV reconstruction, physics/sensors & room factory
    │   ├── photo_to_ir.py                             # Real photograph -> Blueprint v2 structured IR
    │   ├── ir_compiler_v2.py                          # Single-source compiler -> USD / MJCF / ROC / WebGL2
    │   ├── archetype_factory_v2.py                    # 6 canonical + 7 held-out room archetype factory
    │   ├── env_v2.py                                  # Embodied RL/VLA environment (ModernGL + SO(3))
    │   ├── physics_so3_py.py                          # 120 Hz SO(3) rigid-body / cloth / liquid solver
    │   ├── moderngl_sensors.py                        # Headless GPU multi-pass sensor renderer
    │   ├── roc_compiler.py                            # Depth-11 Part-Aware Morton ROC codec
    │   ├── sim_verifier_v2.py                         # Fast physics / contact / clearance verifier
    │   └── web_v2/                                    # WebGL2 workbench frontend source & compiler
    ├── eval/                                          # External 4-Tier anti-cheat evaluation suite
    ├── data/                                          # 64-record synthetic training JSONL + manifest
    └── runs/
        ├── v6_omni_simready/                          # Flagship workbench, USD/MJCF/ROC, sim_training_pack, 4/4 VLA rollouts
        └── v6_multi_archetype/generalization_eval.json # 13/13 generalization verification log
```

---

## Reproduction Commands

> Prerequisites: Python 3.10+ (`pip install -r requirements.txt`), plus `Node.js 22+` and local Chrome/Edge (or `CHROME_PATH`) for headless browser verification.

```bash
# 1. Self-test the embodied simulation pack
python track1_simready_scene/runs/v6_omni_simready/sim_training_pack/load_for_training.py --self-test

# 2. Regenerate and compile the 13-room combinatorial generalization suite (6 canonical + 7 held-out; add --verify for full suite audit)
python track1_simready_scene/pipeline/archetype_factory_v2.py --out-dir _tmp_eval/multi_archetype --compile

# 3. Run external 4-Tier automated verification (32/32 checks including multi-archetype suite & file:/// bundle check)
python track1_simready_scene/eval/run_eval_r2.py \
  --target track1_simready_scene/runs/v6_omni_simready \
  --out-dir _tmp_eval/eval_r2 --serve-root . --suite-dir _tmp_eval/multi_archetype --check-file-url
```

---

## Attribution & License

- Reference photograph (`reference_photo.jpg`): *"Modern kitchen and dining area in a simple home setting showing light colors and minimal decor"*, Wikimedia Commons, licensed under **CC BY 2.0**.
- Code & procedural assets: [MIT License](LICENSE).
