# simready-scene-synth

[English](README.md) | **简体中文**

[![Live Demo](https://img.shields.io/badge/Live_Demo-浏览器直开_3D_工作台-2563eb?style=for-the-badge)](https://zicozhou10.github.io/simready-scene-synth/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)](LICENSE)

从单张室内实拍照片出发，以 **100% 纯代码（零 Diffusion 3D 资产、零外部 CDN）** 通过单一真源结构化 IR 编译输出 **SimReady 3D 场景双交付物**：

1. **具身训练开箱包（`sim_training_pack/`）**：零分裂同步导出 `84` 个 OpenUSD `UsdGeom.Mesh`（`.usda`）+ MuJoCo MJCF（`.xml`）+ Depth-11（`3.90625 mm` / `571,674` 体素）Part-Aware Morton ROC + 离屏 RTX ModernGL 多通道传感器（RGB / 真实深度 / 法线 / 37 路部件实例分割（22 类标注部件含铰接基座与机械臂） / Franka 腕部相机）及 `4/4` 闭环 7-DOF IK 专家示范轨迹（验证 VLA 5 通道传感器与安全护盾接口）；
2. **WebGL2 实机交互工作台（[在线浏览器直玩](https://zicozhou10.github.io/simready-scene-synth/)）**：同时支持双击 `file:///` 离线直开，提供原图卷帘对比、12 关节逐一驱动、自由 3D 拖拉拽（120Hz `SO(3)` 刚体/布料/232 粒子倒水/脆裂）、7-DOF Franka Panda IK 点选抓取，以及 SSR / GTAO / 体积光实时切换。

![Photo to SimReady 3D Reconstruction](track1_simready_scene/runs/v6_omni_simready/eval_r2/eval_shots_r2/hero_t1.png)

![VLA Franka Kettle Handle Grasp 5-Channel Rollout](track1_simready_scene/runs/v6_omni_simready/vla_rollouts/task_kettle_handle_grasp_contact_sheet.png)

---

## 10 秒快速体验

- **在线浏览器直开**：[https://zicozhou10.github.io/simready-scene-synth/](https://zicozhou10.github.io/simready-scene-synth/)
- **本地离线双击 `file:///` 直开**：[`track1_simready_scene/runs/v6_omni_simready/index.html`](track1_simready_scene/runs/v6_omni_simready/index.html)
- **具身训练包一键自检**：
  ```bash
  python track1_simready_scene/runs/v6_omni_simready/sim_training_pack/load_for_training.py --self-test
  ```

---

## 核心实测指标

| 维度 | 实测结果 |
| :--- | :--- |
| **R2 4-Tier 反作弊 Auto-Eval** | **`32 / 32 (100%)`** · `139.3 FPS` · `343` Draw Calls · `99,260` Tris |
| **单一真源多格式编译** | `84` `UsdGeom.Mesh`（`8,690` 碰撞/USD 三角面）· `15` 刚体 · `12` 1-DOF 关节 · `30` 抓取位姿 · `571,674` Depth-11 ROC 体素（`3.91 mm`） |
| **物理校核与离屏 GPU 传感器** | 物理校核 `0.80–2.83 s`（旗舰 `2.83 s`、13 场景均值 `1.17 s`） · 7-DOF Franka IK 误差 `0.0011 m` · ModernGL MRT 离屏渲染 · **`4 / 4` 闭环 IK 专家任务通过（0 禁区违规）** |
| **多原型泛化** | **`13 / 13` PASS**（6 套规范原型 + 7 套参数扰动变体，详见 [`generalization_eval.json`](track1_simready_scene/runs/v6_multi_archetype/generalization_eval.json)） |
| **3-Way AB/BA 独立盲评** | **`30.00 / 40`（隔离双子评委 AB/BA 盲评 `8W-0L-0T`，详见 [`blind_arena_summary_r2.md`](track1_simready_scene/eval/blind_arena_summary_r2.md)）**，胜过 R1 终版（`23.25`）与 `v0` 单轮基线（`20.50`） |
| **合成训练数据** | [`track1_simready_dataset.jsonl`](track1_simready_scene/data/track1_simready_dataset.jsonl)（**`64` 条 · `3.77 MB`**，覆盖 SFT / Agent RSI / DPO / RLVR） |

---

## 复现命令

> 环境依赖：Python 3.10+（`pip install -r requirements.txt`），无头浏览器评测另需 `Node.js 22+` 与本地 Chrome/Edge（或设置 `CHROME_PATH`）。

```bash
# 1. 验证开箱即用的具身训练包（USD / MJCF / ROC / ModernGL / SO(3)）
python track1_simready_scene/runs/v6_omni_simready/sim_training_pack/load_for_training.py --self-test

# 2. 批量重生成并编译 13 室内原型泛化集（6 规范 + 7 Held-out；加 --verify 可顺带跑完整套件校验）
python track1_simready_scene/pipeline/archetype_factory_v2.py --out-dir _tmp_eval/multi_archetype --compile

# 3. 运行 R2 4-Tier 全自动评测（含多原型套件与 file:/// 离线校验，32/32 全过）
python track1_simready_scene/eval/run_eval_r2.py \
  --target track1_simready_scene/runs/v6_omni_simready \
  --out-dir _tmp_eval/eval_r2 --serve-root . --suite-dir _tmp_eval/multi_archetype --check-file-url
```

---

## 图片来源与开源协议

- 参考实拍图 `reference_photo.jpg` 来自 Wikimedia Commons（*"Modern kitchen and dining area in a simple home setting showing light colors and minimal decor"*，**CC BY 2.0**）。
- 本项目代码与程序化资产采用 [MIT License](LICENSE)。
