"""Track 1 R2 Unified Anti-Reward-Hacking 4-Tier Evaluator.

CLI Contract:
  python track1_simready_scene/eval/run_eval_r2.py \
    --target <path_to_run_or_html> \
    --out-dir <output_dir> \
    --serve-root . \
    [--suite-dir <dir> | --suite-targets <d1> <d2> ...] \
    [--skip-suite] [--jsonl <path>] [--check-file-url]

Emits `<out-dir>/eval_report_r2.json` with:
  - overall_pass, r1_pass, r2_pass, suite_pass, verifier_runtime_s
  - 4-tier breakdown: tier1_feature, tier2_boundary, tier3_cross_feature, tier4_workload
  - per-check structured diagnostics
  - anti_reward_hacking metrics (framebuffer variance, DOM/WebGL parity, USD mesh tris,
    SimReadyRoomEnv differential physics audit, console/JS/shader/network errors, NaN blocks)
  - exit code 0 iff overall_pass == true, 1 otherwise.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
TRACK_ROOT = EVAL_DIR.parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from image_metrics_r2 import evaluate_shots_r2, make_contact_sheet  # noqa: E402
from sim_verifier_r2 import verify_run_r2  # noqa: E402


def _resolve_target(target: Path) -> tuple[Path, Path]:
    t = target.resolve()
    if t.is_file():
        return t.parent, t
    return t, t / "index.html"


def _run_cdp_eval(
    html_path: Path,
    serve_root: Path,
    shots_dir: Path,
    check_file_url: bool = False,
) -> dict[str, Any]:
    shots_dir.mkdir(parents=True, exist_ok=True)
    if not html_path.exists():
        return {"error": f"HTML file not found: {html_path}"}
    cmd = [
        "node",
        str(EVAL_DIR / "eval_scene_r2.mjs"),
        "--target",
        str(html_path),
        "--serve-root",
        str(serve_root),
        "--out-dir",
        str(shots_dir),
    ]
    if check_file_url:
        cmd.append("--check-file-url")
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    cdp_json = shots_dir / "cdp_eval_r2.json"
    if cdp_json.exists():
        return json.loads(cdp_json.read_text(encoding="utf-8"))
    return {
        "error": f"eval_scene_r2.mjs failed ({res.returncode}): {res.stderr.strip() or res.stdout.strip()}"
    }


def _build_contact_sheets(shots: dict[str, str], sheets_dir: Path, tag: str) -> dict[str, str]:
    sheets: dict[str, str] = {}
    if not shots:
        return sheets

    bb_items = [
        ("Angle 0 — Initial Hero", Path(shots["bb_angle_0"])) if "bb_angle_0" in shots else None,
        ("Angle 1 — Front-Left 3/4 Orbit", Path(shots["bb_angle_1"])) if "bb_angle_1" in shots else None,
        ("Angle 2 — Side Profile Orbit", Path(shots["bb_angle_2"])) if "bb_angle_2" in shots else None,
        ("Angle 3 — Elevated 3/4 Overview", Path(shots["bb_angle_3"])) if "bb_angle_3" in shots else None,
    ]
    s_bb = make_contact_sheet(
        [x for x in bb_items if x],
        sheets_dir / "sheet_blackbox_4view_r2.jpg",
        cols=2,
        title=f"{tag} — Symmetric Black-Box 4-Angle Capture",
    )
    if s_bb:
        sheets["blackbox_4view"] = str(s_bb)

    mv_keys = [
        ("Hero (3/4)", "view_hero"),
        ("Front Elevation", "view_front"),
        ("Side Profile", "view_side"),
        ("Rear Volumetric Check", "view_rear"),
        ("Top-Down Plan", "view_top"),
        ("Close-up", "view_closeup"),
    ]
    mv_items = [(lbl, Path(shots[k])) for lbl, k in mv_keys if k in shots]
    s_mv = make_contact_sheet(
        mv_items,
        sheets_dir / "sheet_multiview_6_r2.jpg",
        cols=3,
        tile_w=520,
        tile_h=292,
        title=f"{tag} — Canonical 6-View Multi-Angle Inspection",
    )
    if s_mv:
        sheets["multiview_6"] = str(s_mv)

    pass_keys = [
        ("1. PBR Beauty Pass", "pass_beauty"),
        ("2. Collision Hulls + Apertures", "pass_colliders"),
        ("3. Joints, Grasps & Forbidden Zones", "pass_affordances"),
        ("4. Semantic Segmentation Mask", "pass_semantics"),
    ]
    pass_items = [(lbl, Path(shots[k])) for lbl, k in pass_keys if k in shots]
    s_pass = make_contact_sheet(
        pass_items,
        sheets_dir / "sheet_simready_4pass_r2.jpg",
        cols=2,
        title=f"{tag} — Industrial SimReady 4-Pass Inspection",
    )
    if s_pass:
        sheets["simready_4pass"] = str(s_pass)

    act_keys = [
        ("Gravity Drop — Mid-Fall", "action_drop_mid"),
        ("Gravity Drop — Settled", "action_drop_settled"),
        ("Articulated Joints Open", "action_articulated"),
        ("Gripper — Handle Grasp", "action_grasp_mug"),
        ("Gripper — Safety Guard", "action_grasp_knife"),
        ("Part-Aware Voxel ROC" if "pass_roc" in shots else "Inspector Drawer", "pass_roc" if "pass_roc" in shots else "ui_inspector"),
    ]
    act_items = [(lbl, Path(shots[k])) for lbl, k in act_keys if k in shots]
    s_act = make_contact_sheet(
        act_items,
        sheets_dir / "sheet_actions_r2.jpg",
        cols=3,
        tile_w=520,
        tile_h=292,
        title=f"{tag} — Live Physics, Articulation, Grasp & ROC",
    )
    if s_act:
        sheets["actions"] = str(s_act)

    r2_keys = [
        ("Prop Mouse Drag", "r2_prop_drag"),
        ("COM-Offset Tipping", "r2_com_tip"),
        ("7-DOF Franka IK", "r2_franka_ik"),
        ("Verlet Cloth Sim", "r2_cloth_sim"),
        ("Kettle Liquid Pour", "r2_liquid_pour"),
        ("SSR On", "r2_ssr_on"),
    ]
    r2_items = [(lbl, Path(shots[k])) for lbl, k in r2_keys if k in shots]
    s_r2 = make_contact_sheet(
        r2_items,
        sheets_dir / "sheet_r2_features.jpg",
        cols=3,
        tile_w=520,
        tile_h=292,
        title=f"{tag} — R2 Manipulation, Deformables & Shaders",
    )
    if s_r2:
        sheets["r2_features"] = str(s_r2)

    return sheets


def _archetype_fingerprint(run_dir: Path) -> str:
    for fname in ("spec.json", "blueprint.json", "scene.usda", "scene.xml"):
        fp = run_dir / fname
        if fp.exists():
            return f"{fname}:{hashlib.sha256(fp.read_bytes()).hexdigest()}"
    return f"path:{run_dir.resolve()}"


def _deduplicate_suite_dirs(raw_dirs: list[Path]) -> tuple[list[Path], dict[str, Any]]:
    unique: list[Path] = []
    seen_paths: set[Path] = set()
    seen_names: set[str] = set()
    seen_fps: set[str] = set()
    for p in raw_dirs:
        if not p.exists() or not p.is_dir():
            continue
        rp = p.resolve()
        fp = _archetype_fingerprint(rp)
        if rp in seen_paths or rp.name in seen_names or fp in seen_fps:
            continue
        seen_paths.add(rp)
        seen_names.add(rp.name)
        seen_fps.add(fp)
        unique.append(rp)
    return unique, {
        "submitted_count": len(raw_dirs),
        "unique_count": len(unique),
        "duplicates_removed": len(raw_dirs) - len(unique),
    }


def _evaluate_suite(
    suite_dirs: list[Path],
    out_dir: Path,
    serve_root: Path,
    jsonl_path: Path | None,
    dedup_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if len(suite_dirs) < 6:
        return {
            "pass": False,
            "archetype_count": len(suite_dirs),
            "required_count": 6,
            "deduplication": dedup_info or {"submitted_count": len(suite_dirs), "unique_count": len(suite_dirs), "duplicates_removed": 0},
            "results": [],
            "reason": f"Missing >=6 distinct archetype suite (found {len(suite_dirs)} unique; pass --suite-dir or --suite-targets with >=6 distinct archetypes)",
        }

    results: list[dict[str, Any]] = []
    all_ok = True
    for sdir in suite_dirs:
        s_out = out_dir / "suite_eval" / sdir.name
        s_out.mkdir(parents=True, exist_ok=True)
        sim_r = verify_run_r2(sdir, jsonl_path=jsonl_path)
        cdp_r = _run_cdp_eval(sdir / "index.html", serve_root, s_out / "shots")
        cv_r = evaluate_shots_r2(cdp_r.get("shots", {})) if cdp_r.get("shots") else {"gates": {"cv_pass": False}}
        l1_ok = bool(cdp_r.get("l1_runtime", {}).get("l1Pass", False))
        cv_ok = bool(cv_r.get("gates", {}).get("cv_pass", False))
        sim_ok = bool(sim_r.get("simready_pass", False))
        ok = bool(l1_ok and cv_ok and sim_ok and sim_r.get("runtime_budget_5s_pass", False))
        if not ok:
            all_ok = False
        results.append({
            "archetype": sdir.name,
            "pass": ok,
            "l1_pass": l1_ok,
            "cv_pass": cv_ok,
            "r1_simready_pass": sim_r.get("r1_simready_pass", False),
            "r2_asset_physics_pass": sim_r.get("r2_asset_physics_pass", False),
            "verifier_physics_runtime_s": sim_r.get("verifier_physics_runtime_s", sim_r.get("runtime_s", None)),
            "total_runtime_s": sim_r.get("total_runtime_s", None),
        })

    return {
        "pass": all_ok,
        "archetype_count": len(suite_dirs),
        "required_count": 6,
        "passed_archetypes": sum(1 for r in results if r["pass"]),
        "deduplication": dedup_info or {"submitted_count": len(suite_dirs), "unique_count": len(suite_dirs), "duplicates_removed": 0},
        "results": results,
        "reason": "OK" if all_ok else "One or more suite archetypes failed R1/R2 checks",
    }


def run_eval_r2(
    target: Path,
    out_dir: Path,
    serve_root: Path,
    suite_dir: Path | None = None,
    suite_targets: list[Path] | None = None,
    skip_suite: bool = False,
    jsonl_path: Path | None = None,
    check_file_url: bool = False,
) -> dict[str, Any]:
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir, html_path = _resolve_target(target)

    # 1) External Vectorized Python SimReady + USD Mesh + SimReadyRoomEnv + ModernGL + Compliance Verifier
    sim_report = verify_run_r2(run_dir, html_path=html_path, jsonl_path=jsonl_path)
    (out_dir / "sim_eval_r2.json").write_text(json.dumps(sim_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 2) Headless Chrome CDP Visual + WebGL2 + Anti-Reward-Hacking Probe
    shots_dir = out_dir / "eval_shots_r2"
    cdp_report = _run_cdp_eval(html_path, serve_root, shots_dir, check_file_url=check_file_url)
    shots = cdp_report.get("shots", {})
    cv_report = evaluate_shots_r2(shots) if shots else {"gates": {}, "per_shot": {}, "mode_diffs": {}, "action_diffs": {}, "r2_diffs": {}}
    sheets = _build_contact_sheets(shots, shots_dir, run_dir.name)

    # 3) Multi-Archetype Generalization Suite (strictly deduplicated)
    discovered_suite: list[Path] = []
    dedup_info: dict[str, Any] = {"submitted_count": 0, "unique_count": 0, "duplicates_removed": 0}
    if not skip_suite:
        raw_suite: list[Path] = []
        if suite_targets:
            raw_suite = [Path(p) for p in suite_targets]
        elif suite_dir and suite_dir.exists():
            raw_suite = sorted([
                p for p in suite_dir.iterdir()
                if p.is_dir() and (p / "scene.usda").exists() and (p / "scene.xml").exists() and (p / "index.html").exists()
            ])
        discovered_suite, dedup_info = _deduplicate_suite_dirs(raw_suite)
    suite_report = _evaluate_suite(discovered_suite, out_dir, serve_root, jsonl_path, dedup_info=dedup_info)

    # 4) Assemble 4-Tier Checks & R1 / R2 / Suite Verdicts
    l1 = cdp_report.get("l1_runtime", {})
    gl_stats = cdp_report.get("external_webgl_stats", {})
    r1_int = cdp_report.get("r1_interactions", {})
    r2_tel = cdp_report.get("r2_telemetry", {})
    hud = cdp_report.get("hud_audit", {})
    cv_gates = cv_report.get("gates", {})

    la = sim_report.get("level_a_static", {})
    lb = sim_report.get("level_b_dynamic", {})
    b1 = lb.get("b1_gravity_drop", {})
    b2 = lb.get("b2_articulation_sweep", {})
    b3 = lb.get("b3_gripper_affordance", {})
    roc = sim_report.get("roc_audit", {})
    usd_mesh = sim_report.get("usd_geom_mesh_audit", {})
    senv = sim_report.get("sim_env_audit", {})
    comp = sim_report.get("compliance_audit", {})

    # Parity check: window.__SIM_STATE__ vs MJCF & WebGL
    mjcf_counts = la.get("checks", {}).get("mjcf_counts", {})
    exp_props = int(mjcf_counts.get("free_rigid_props", 0))
    exp_joints = int(mjcf_counts.get("articulated_links", 0))
    sim_props = int(r2_tel.get("sim_state_props_count", 0))
    sim_joints = int(r2_tel.get("sim_state_joints_count", 0))
    ext_tris = int(gl_stats.get("maxTrianglesPerFrame", 0))
    ext_dc = int(gl_stats.get("maxDrawCallsPerFrame", 0))
    dom_webgl_parity = bool(
        r2_tel.get("window_sim_state")
        and sim_props == exp_props and exp_props > 0
        and sim_joints == exp_joints and exp_joints > 0
        and ext_tris >= 40000 and ext_dc >= 30
    )

    hud_d = hud.get("desktop") or {}
    hud_m = hud.get("mobile") or {}
    hud_ok = bool(
        hud_d.get("overlapCount", 99) == 0
        and hud_d.get("clippedCount", 99) == 0
        and hud_d.get("occlusionPct", 100) <= 22.0
        and hud_d.get("lowContrastCount", 99) == 0
        and hud_m.get("overlapCount", 99) == 0
        and hud_m.get("clippedCount", 99) == 0
        and hud_m.get("occlusionPct", 100) <= 32.0
        and hud_m.get("lowContrastCount", 99) == 0
    )

    fb_deltas = cdp_report.get("webglFramebufferDeltas") or {}
    fb_orbit = fb_deltas.get("orbit") or {}
    fb_modes = fb_deltas.get("modes") or {}
    fb_r2 = fb_deltas.get("r2_demos") or {}
    fb_sh = fb_deltas.get("shader_toggles") or {}

    def _fb_changed(d: dict[str, Any] | None, min_abs_diff: float = 0.05, min_changed_pixels: int = 6) -> bool:
        if not d or not d.get("sampled"):
            return False
        changed_cnt = int(d.get("changedPixelCount", 0))
        unchanged_frac = float(d.get("unchangedFrac", 1.0))
        spatial_std = float(d.get("deltaSpatialStd", 0.0))
        return (
            bool(d.get("hashChanged"))
            and float(d.get("sampleMeanAbsDiff", 0.0)) >= min_abs_diff
            and changed_cnt >= min_changed_pixels
            and (unchanged_frac <= 0.92 or spatial_std >= 1.5)
        )

    r2_diffs = cv_report.get("r2_diffs", {})
    r2_spatial = cv_report.get("r2_spatial_diffs", {})

    def _r2_localized_ok(key: str, min_diff: float) -> bool:
        return (
            float(r2_diffs.get(key, 0.0)) >= min_diff
            and bool(r2_spatial.get(key, {}).get("localized_motion_pass", False))
        )

    # Check dictionary with 4 tiers
    checks: dict[str, dict[str, Any]] = {}

    def add_chk(cid: str, tier: str, passed: bool, value: Any, threshold: str, detail: str) -> None:
        checks[cid] = {
            "tier": tier,
            "passed": bool(passed),
            "value": value,
            "threshold": threshold,
            "detail": detail,
        }

    # --- Tier 1: Feature Gates ---
    add_chk("r1_l1_runtime", "tier1_feature", bool(l1.get("l1Pass", False)), {
        "exceptions": len(l1.get("exceptions", [])),
        "console_errors": len(l1.get("consoleErrors", [])),
        "external_requests": len(l1.get("externalRequests", [])),
        "desktop_overflow": l1.get("desktopOverflow"),
        "mobile_overflow": l1.get("mobileOverflow"),
    }, "0 errors, 0 external reqs, 0 overflow", "Headless Chrome L1 runtime gate")

    add_chk("r1_cv_visual_gates", "tier1_feature", bool(cv_gates.get("cv_pass", False)), {
        "non_blank": cv_gates.get("all_views_non_blank"),
        "bloom_nan_free": cv_gates.get("all_views_bloom_nan_free"),
        "exposure_balanced": cv_gates.get("hero_exposure_balanced"),
        "orbit_diff": cv_report.get("orbit_drag_pixel_diff"),
        "rear_edge_ratio": cv_report.get("rear_to_hero_edge_ratio"),
    }, "non-blank, 0 NaN blocks, orbit>=3.5, rear>=0.45", "R1 external CV gates")

    act_diffs = cv_report.get("action_diffs", {})
    r1_action_motion_ok = bool(
        float(act_diffs.get("gravity_drop_motion", 0.0)) >= 0.4
        and float(act_diffs.get("grasp_demo_motion", 0.0)) >= 0.5
        and float(act_diffs.get("articulation_motion", 0.0)) >= 0.5
    )
    add_chk("r1_action_motion", "tier1_feature", r1_action_motion_ok, act_diffs,
            "drop>=0.4, grasp>=0.5, articulation>=0.5 (isolated pre-action diff)",
            "R1 gravity drop, grasp demo, and articulation pixel motion")

    add_chk("r1_level_a_static", "tier1_feature", bool(la.get("pass", False)), {
        "issues": len(la.get("issues", [])),
        "free_props": exp_props,
        "art_links": exp_joints,
    }, "15 USD tokens, valid MJCF, 0% aperture occlusion", "R1 Level A static SimReady compliance")

    add_chk("r1_b1_gravity_drop", "tier1_feature", bool(b1.get("pass", False)),
            f"{b1.get('passed_count', 0)}/{b1.get('total_count', 0)}", "all props settle <=8deg, <6mm tunnel",
            "Vectorized 120Hz 240-step rigid-body gravity drop")

    add_chk("r1_b2_articulation_sweep", "tier1_feature", bool(b2.get("pass", False)),
            f"{b2.get('passed_count', 0)}/{b2.get('total_count', 0)}", "achieved >=0.92, SAT pen <=1.8mm",
            "Vectorized 120Hz 220-step 1-DOF joint sweep")

    add_chk("r1_b3_gripper_affordance", "tier1_feature", bool(b3.get("pass", False)),
            f"{b3.get('passed_count', 0)}/{b3.get('total_count', 0)} (rej={b3.get('forbidden_zone_rejection_rate', 0)})",
            "all grasps pass, 1.0 forbidden rejection", "Vectorized parallel-jaw grasp & safety audit")

    add_chk("r1_roc_roundtrip", "tier1_feature", bool(roc.get("pass", False)),
            {"voxels": roc.get("leaf_voxels"), "apertures_preserved": roc.get("all_apertures_preserved")},
            "exact decode & aperture preservation", "Morton-ordered ROC lossless roundtrip")

    add_chk("usd_geom_mesh_tris", "tier1_feature", bool(usd_mesh.get("pass", False)),
            {"meshes": usd_mesh.get("mesh_prim_count", 0), "valid_meshes": usd_mesh.get("valid_meshes", 0), "triangles": usd_mesh.get("total_triangles", 0), "parity": usd_mesh.get("usd_mjcf_parity", False)},
            "meshes > 0, unique valid triangles >= 5000, 1:1 per-body Visual mesh parity", usd_mesh.get("reason", ""))

    add_chk("window_sim_state", "tier1_feature", bool(r2_tel.get("window_sim_state", False)),
            {"has_sim_state": r2_tel.get("window_sim_state", False), "has_legacy_v5": r2_tel.get("has_legacy_v5_api", False)},
            "window.__SIM_STATE__ present", "Missing window.__SIM_STATE__ R2 telemetry contract" if not r2_tel.get("window_sim_state") else "OK")

    franka_ok = bool(
        r2_tel.get("franka_dof", 0) == 7
        and r2_tel.get("franka_ik_error_m") is not None and float(r2_tel["franka_ik_error_m"]) < 0.02
        and float(r2_tel.get("franka_max_joint_delta_rad", 0.0)) > 0.15
        and _r2_localized_ok("r2_franka_ik", 0.8)
        and _fb_changed(fb_r2.get("franka_ik"), 0.08)
    )
    add_chk("franka_7dof_ik", "tier1_feature", franka_ok, {
        "dof": r2_tel.get("franka_dof", 0),
        "ik_error_m": r2_tel.get("franka_ik_error_m"),
        "max_delta_rad": r2_tel.get("franka_max_joint_delta_rad", 0.0),
        "pixel_diff": r2_diffs.get("r2_franka_ik", 0.0),
        "spatial_edge": r2_spatial.get("r2_franka_ik"),
        "webgl_fb_delta": fb_r2.get("franka_ik"),
    }, "dof=7, ikError<0.02m, delta>0.15rad, localized pixel_diff>=0.8 & edge delta, gl.readPixels changed>=6px", "7-DOF Franka Panda IK & WebGL-pixel-verified motion")

    so3_stack_ok = bool(
        int(r2_tel.get("so3_contacts", 0)) > 0
        and int(r2_tel.get("so3_stacking_pairs", 0)) > 0
        and int(r2_tel.get("wall_collisions", 0)) > 0
        and _r2_localized_ok("r2_stacking_wall", 0.5)
        and _fb_changed(fb_r2.get("stacking_wall"), 0.05)
    )
    add_chk("so3_stacking_walls", "tier1_feature", so3_stack_ok, {
        "so3_contacts": r2_tel.get("so3_contacts", 0),
        "stacking_pairs": r2_tel.get("so3_stacking_pairs", 0),
        "wall_collisions": r2_tel.get("wall_collisions", 0),
        "stacking_pixel_diff": r2_diffs.get("r2_stacking_wall", 0.0),
        "spatial_edge": r2_spatial.get("r2_stacking_wall"),
        "webgl_fb_delta": fb_r2.get("stacking_wall"),
    }, "so3Contacts>0, stackingPairs>0, wallCollisions>0, localized pixel_diff>=0.5 & edge delta, gl.readPixels changed>=6px", "Browser SO(3) prop-on-prop stacking & wall collision physics")

    deform_ok = bool(
        int(r2_tel.get("cloth_vertices", 0)) >= 32
        and float(r2_tel.get("cloth_displacement_m", 0.0)) > 0.005
        and int(r2_tel.get("liquid_particles", 0)) >= 20
        and _r2_localized_ok("r2_cloth_sim", 0.5)
        and _r2_localized_ok("r2_liquid_pour", 0.5)
        and _fb_changed(fb_r2.get("cloth_sim"), 0.05)
        and _fb_changed(fb_r2.get("liquid_pour"), 0.05)
    )
    add_chk("cloth_and_liquid_pour", "tier1_feature", deform_ok, {
        "cloth_vertices": r2_tel.get("cloth_vertices", 0),
        "cloth_disp_m": r2_tel.get("cloth_displacement_m", 0.0),
        "liquid_particles": r2_tel.get("liquid_particles", 0),
        "cloth_pixel_diff": r2_diffs.get("r2_cloth_sim", 0.0),
        "pour_pixel_diff": r2_diffs.get("r2_liquid_pour", 0.0),
        "cloth_spatial_edge": r2_spatial.get("r2_cloth_sim"),
        "pour_spatial_edge": r2_spatial.get("r2_liquid_pour"),
        "cloth_fb_delta": fb_r2.get("cloth_sim"),
        "pour_fb_delta": fb_r2.get("liquid_pour"),
    }, "clothVerts>=32, fluidParticles>=20, localized pixel_diff>=0.5 & edge delta, gl.readPixels changed>=6px", "Verlet cloth simulation & kettle liquid particle pour")

    sf = r2_tel.get("shader_flags", {})
    shaders_ok = bool(
        sf.get("ssr") and sf.get("gtao") and sf.get("volumetric") and sf.get("nanSanitizer")
        and cv_report.get("r2_diffs", {}).get("ssr_toggle", 0.0) >= 0.8
        and cv_report.get("r2_diffs", {}).get("gtao_toggle", 0.0) >= 0.8
        and _fb_changed(fb_sh.get("ssr_toggle"), 0.05)
        and _fb_changed(fb_sh.get("gtao_toggle"), 0.05)
    )
    add_chk("shaders_ssr_gtao_volumetric_nan", "tier1_feature", shaders_ok, {
        "flags": sf,
        "ssr_toggle_diff": cv_report.get("r2_diffs", {}).get("ssr_toggle", 0.0),
        "gtao_toggle_diff": cv_report.get("r2_diffs", {}).get("gtao_toggle", 0.0),
        "ssr_fb_delta": fb_sh.get("ssr_toggle"),
        "gtao_fb_delta": fb_sh.get("gtao_toggle"),
    }, "SSR+GTAO+Volumetric+NaNSanitizer active, toggle pixel_diff>=0.8, gl.readPixels changed", "WebGL2 SSR, GTAO, volumetric daylight & Pre-Bloom NaN sanitizer")

    add_chk("sim_env_physics_sensitivity", "tier1_feature", bool(senv.get("physics_sensitivity_pass", False)), {
        "gravity_settling": senv.get("gravity_settling_ok"),
        "gravity_accel": senv.get("gravity_accel_ok"),
        "gravity_dt_scaled": senv.get("gravity_dt_scaled_ok"),
        "resting_equilibrium": senv.get("resting_equilibrium_ok"),
        "gravity_delta_y_m": senv.get("gravity_delta_y_m"),
        "friction_com_sensitivity": senv.get("set_object_physics_sensitivity_ok"),
        "traj_diff": senv.get("set_object_physics_traj_diff"),
        "mocked_step": senv.get("mocked_or_kinematic_step"),
    }, "gravity_delta_y<-0.02m + accel + dt-scaling + rest, set_object_physics traj_diff>1e-4, SO(3) rot updated",
            "Mocked/kinematic SimReadyRoomEnv.step() detected" if senv.get("mocked_or_kinematic_step") else "OK")

    add_chk("sim_env_moderngl_sensors", "tier1_feature", bool(senv.get("sensors_pass", False) and senv.get("moderngl_gpu_probe", {}).get("pass", False)), {
        "sensors": senv.get("sensor_audit", {}),
        "gpu_probe": senv.get("moderngl_gpu_probe", {}),
    }, "moderngl provenance + non-trivial rgb/depth_m/normals/semantic_mask/wrist_rgb + RTX 3070 ModernGL FBO pass",
            senv.get("sensor_audit", {}).get("reason", "OK"))

    # --- Tier 2: Boundary Gates ---
    add_chk("aperture_cavity_zero_occlusion", "tier2_boundary", bool(la.get("checks", {}).get("all_apertures_preserved", False)),
            la.get("checks", {}).get("apertures", []), "0.0% inner-80% occlusion", "Hollow cavity & handle aperture preservation")

    add_chk("forbidden_zone_safety_100pct", "tier2_boundary", float(b3.get("forbidden_zone_rejection_rate", 0.0)) == 1.0,
            b3.get("forbidden_zone_rejection_rate", 0.0), "1.0 (100% of 24 probes/zone)", "Adversarial forbidden thermal/blade rejection")

    add_chk("hud_geometry_wcag_legibility", "tier2_boundary", hud_ok, {
        "desktop": hud_d,
        "mobile": hud_m,
    }, "0 overlaps, 0 clips, occlusion<=22%(desktop)/32%(mobile), WCAG pass on desktop & mobile", "DOM HUD layout & contrast check")

    add_chk("bloom_nan_blocks_zero", "tier2_boundary", bool(cv_gates.get("all_views_bloom_nan_free", False)),
            max((m.get("nan_black_blocks", 0) for m in cv_report.get("per_shot", {}).values()), default=0),
            "0 blocks across all shots", "Pre-Bloom HDR NaN sanitizer verification")

    add_chk("rear_360_enclosure", "tier2_boundary", bool(cv_gates.get("non_25d_rear_geometry_r2", False) and cv_gates.get("low_perimeter_void", False)), {
        "rear_to_hero_edge_ratio": cv_report.get("rear_to_hero_edge_ratio"),
        "max_perimeter_void_ratio": cv_report.get("max_perimeter_void_ratio"),
    }, "rear_edge_ratio>=0.55, perimeter_void<=0.15", "360-degree enclosure completeness (no cutaway side/rear voids)")

    if check_file_url:
        fa = cdp_report.get("file_url_audit") or {}
        add_chk("file_url_offline_bundle", "tier2_boundary", bool(fa.get("pass", False)), fa,
                "0 exceptions, 0 console errors, 0 external reqs, non-blank WebGL over file:///", "Standalone file:/// execution check")

    add_chk("sim_env_invalid_input_rejection", "tier2_boundary", bool(senv.get("invalid_input_rejected", False)),
            senv.get("invalid_input_rejected", False), "ValueError on dt<=0 and NaN", "SimReadyRoomEnv.step() invalid input guard")

    # --- Tier 3: Cross-Feature Gates ---
    orbit_safe_ok = bool(cv_gates.get("blackbox_orbit_responsive", False) and float(gl_stats.get("orbitPropShiftMaxM", 1.0)) < 1e-4)
    add_chk("orbit_without_prop_drift", "tier3_cross_feature", orbit_safe_ok, {
        "orbit_pixel_diff": cv_report.get("orbit_drag_pixel_diff"),
        "orbit_prop_shift_max_m": gl_stats.get("orbitPropShiftMaxM"),
    }, "orbit_diff>=3.5 and orbitPropShiftMaxM<1e-4", "Black-box orbit moves camera without dragging props")

    prop_drag_com_ok = bool(
        r1_int.get("pass", False)
        and _fb_changed(fb_r2.get("prop_drag"), 0.05)
        and _fb_changed(fb_r2.get("com_tip"), 0.05)
        and _r2_localized_ok("r2_prop_drag", 0.3)
        and _r2_localized_ok("r2_com_tip", 0.3)
    )
    add_chk("prop_drag_and_com_tipping", "tier3_cross_feature", prop_drag_com_ok, {
        **r1_int,
        "prop_drag_pixel_diff": r2_diffs.get("r2_prop_drag", 0.0),
        "com_tip_pixel_diff": r2_diffs.get("r2_com_tip", 0.0),
        "prop_drag_spatial_edge": r2_spatial.get("r2_prop_drag"),
        "com_tip_spatial_edge": r2_spatial.get("r2_com_tip"),
        "prop_drag_fb_delta": fb_r2.get("prop_drag"),
        "com_tip_fb_delta": fb_r2.get("com_tip"),
    }, "chairDisp>0.15m, tablePropDisp>0.20m, kettleComTip>45deg, localized pixel_diff>=0.3 & edge delta, gl.readPixels changed>=6px", "Live mouse 3D drag-and-drop & COM-offset tipping")

    add_chk("dom_webgl_state_parity", "tier3_cross_feature", dom_webgl_parity, {
        "exp_props": exp_props, "sim_props": sim_props,
        "exp_joints": exp_joints, "sim_joints": sim_joints,
        "ext_triangles": ext_tris, "ext_draw_calls": ext_dc,
    }, "props & joints match MJCF, tris>=40k, drawCalls>=30", "Anti-reward-hacking cross-check between __SIM_STATE__, MJCF, and __EXT_WEBGL__")

    add_chk("distinct_render_passes", "tier3_cross_feature", bool(cv_gates.get("distinct_render_modes", False)),
            cv_report.get("mode_diffs", {}), ">=3 modes with pixel_diff>=0.8", "Beauty vs Colliders/Affordances/Semantics/ROC visual distinction")

    fb_modes_changed = sum(1 for m in fb_modes.values() if _fb_changed(m, 0.2))
    fb_delta_ok = bool(
        _fb_changed(fb_orbit, 1.0)
        and fb_modes_changed >= 3
        and _fb_changed(fb_r2.get("prop_drag"), 0.05)
        and _fb_changed(fb_r2.get("com_tip"), 0.05)
        and _fb_changed(fb_r2.get("franka_ik"), 0.08)
        and _fb_changed(fb_r2.get("cloth_sim"), 0.05)
        and _fb_changed(fb_r2.get("liquid_pour"), 0.05)
        and _fb_changed(fb_r2.get("stacking_wall"), 0.05)
        and _fb_changed(fb_sh.get("ssr_toggle"), 0.05)
        and _fb_changed(fb_sh.get("gtao_toggle"), 0.05)
    )
    add_chk("webgl_framebuffer_delta", "tier3_cross_feature", fb_delta_ok, {
        "orbit": fb_orbit,
        "modes_changed_count": fb_modes_changed,
        "r2_demos": {k: fb_r2.get(k) for k in ("prop_drag", "com_tip", "franka_ik", "cloth_sim", "liquid_pour", "stacking_wall")},
        "shader_toggles": {k: fb_sh.get(k) for k in ("ssr_toggle", "gtao_toggle")},
    }, "gl.readPixels hashChanged, changedPixelCount>=6 & luma/RGB delta across orbit, >=3 modes, prop_drag, com_tip, R2 demos & SSR/GTAO toggles",
            "WebGL2 gl.readPixels framebuffer anti-DOM-spoof verification")

    add_chk("compliance_html_and_jsonl", "tier3_cross_feature", bool(comp.get("pass", False)), comp,
            "0 base64-JS in JSONL, 0 external CDN URLs, 0 forbidden tokens", "Offline & dataset compliance audit")

    # --- Tier 4: Workload & Generalization Gates ---
    v_phys_s = sim_report.get("verifier_physics_runtime_s", sim_report.get("runtime_s"))
    v_total_s = sim_report.get("total_runtime_s", sim_report.get("runtime_s"))
    add_chk("verifier_runtime_under_5s", "tier4_workload", bool(sim_report.get("runtime_budget_5s_pass", False)), {
        "verifier_physics_runtime_s": v_phys_s,
        "sim_env_moderngl_runtime_s": sim_report.get("sim_env_moderngl_runtime_s"),
        "total_runtime_s": v_total_s,
    }, "verifier_physics_runtime_s < 5.0s", "Vectorized Level A + B1/B2/B3 + ROC + UsdGeom.Mesh verifier budget")

    fps_val = float(l1.get("estFps", 0.0))
    add_chk("webgl_fps_budget", "tier4_workload", fps_val >= 30.0 and ext_dc < 1000, {
        "est_fps": fps_val, "draw_calls": ext_dc, "triangles": ext_tris,
    }, "FPS >= 30 (SwiftShader headless), draw_calls < 1000", "Runtime rendering budget")

    add_chk("suite_6_archetypes", "tier4_workload", bool(suite_report.get("pass", False)), {
        "archetype_count": suite_report.get("archetype_count", 0),
        "passed_archetypes": suite_report.get("passed_archetypes", 0),
        "required_count": 6,
        "deduplication": suite_report.get("deduplication", {}),
    }, ">= 6 distinct archetypes passing all R1+R2 checks", suite_report.get("reason", ""))

    # Compute tier summaries
    tiers: dict[str, dict[str, Any]] = {}
    for tname in ("tier1_feature", "tier2_boundary", "tier3_cross_feature", "tier4_workload"):
        t_chks = [c for c in checks.values() if c["tier"] == tname]
        p_cnt = sum(1 for c in t_chks if c["passed"])
        tiers[tname] = {"passed": p_cnt, "total": len(t_chks), "pass": p_cnt == len(t_chks) and len(t_chks) > 0}

    r1_gate_ids = (
        "r1_l1_runtime", "r1_cv_visual_gates", "r1_action_motion", "r1_level_a_static",
        "r1_b1_gravity_drop", "r1_b2_articulation_sweep", "r1_b3_gripper_affordance",
        "r1_roc_roundtrip", "prop_drag_and_com_tipping", "orbit_without_prop_drift",
    )
    r1_pass = all(checks[k]["passed"] for k in r1_gate_ids if k in checks)

    r2_gate_ids = (
        "usd_geom_mesh_tris", "window_sim_state", "franka_7dof_ik", "so3_stacking_walls",
        "cloth_and_liquid_pour", "shaders_ssr_gtao_volumetric_nan", "sim_env_physics_sensitivity",
        "sim_env_moderngl_sensors", "hud_geometry_wcag_legibility", "bloom_nan_blocks_zero",
        "rear_360_enclosure", "sim_env_invalid_input_rejection", "dom_webgl_state_parity",
        "distinct_render_passes", "webgl_framebuffer_delta", "compliance_html_and_jsonl",
        "verifier_runtime_under_5s",
    )
    if check_file_url:
        r2_gate_ids = r2_gate_ids + ("file_url_offline_bundle",)
    r2_pass = all(checks[k]["passed"] for k in r2_gate_ids if k in checks)

    suite_pass = bool(suite_report.get("pass", False))
    overall_pass = bool(r1_pass and r2_pass and suite_pass and all(t["pass"] for t in tiers.values()))

    report = {
        "schema_version": "eval_report_r2.v1",
        "target": str(target),
        "run_dir": str(run_dir),
        "overall_pass": overall_pass,
        "r1_pass": r1_pass,
        "r2_pass": r2_pass,
        "suite_pass": suite_pass,
        "verifier_runtime_s": v_phys_s,
        "verifier_physics_runtime_s": v_phys_s,
        "sim_env_moderngl_runtime_s": sim_report.get("sim_env_moderngl_runtime_s"),
        "total_runtime_s": v_total_s,
        "tiers": tiers,
        "checks": checks,
        "anti_reward_hacking": {
            "framebuffer_variance": {
                "framebuffer_sample": gl_stats.get("framebufferSample"),
                "webgl_framebuffer_deltas": fb_deltas,
                "orbit_pixel_diff": cv_report.get("orbit_drag_pixel_diff"),
                "mode_diffs": cv_report.get("mode_diffs", {}),
                "action_diffs": cv_report.get("action_diffs", {}),
                "r2_diffs": cv_report.get("r2_diffs", {}),
                "r2_spatial_diffs": cv_report.get("r2_spatial_diffs", {}),
            },
            "dom_webgl_state_parity": {
                "pass": dom_webgl_parity,
                "max_draw_calls": ext_dc,
                "max_triangles": ext_tris,
                "sim_state_props": sim_props,
                "mjcf_props": exp_props,
                "sim_state_joints": sim_joints,
                "mjcf_joints": exp_joints,
                "orbit_prop_shift_max_m": gl_stats.get("orbitPropShiftMaxM"),
            },
            "usd_mesh_triangle_audit": {
                "pass": usd_mesh.get("pass", False),
                "mesh_prim_count": usd_mesh.get("mesh_prim_count", 0),
                "valid_meshes": usd_mesh.get("valid_meshes", 0),
                "total_triangles": usd_mesh.get("total_triangles", 0),
                "primitive_counts": usd_mesh.get("primitive_counts", {}),
                "usd_mjcf_parity": usd_mesh.get("usd_mjcf_parity", False),
            },
            "simready_env_step_audit": {
                "pass": senv.get("pass", False),
                "mocked_or_kinematic_step": senv.get("mocked_or_kinematic_step", True),
                "gravity_delta_y_m": senv.get("gravity_delta_y_m", 0.0),
                "set_object_physics_traj_diff": senv.get("set_object_physics_traj_diff", 0.0),
                "sensors_pass": senv.get("sensors_pass", False),
                "moderngl_gpu": senv.get("moderngl_gpu_probe", {}),
            },
            "console_errors": len(l1.get("consoleErrors", [])),
            "js_exceptions": len(l1.get("exceptions", [])),
            "shader_errors": len(l1.get("shaderErrors", [])) + len(l1.get("linkErrors", [])),
            "external_requests": len(l1.get("externalRequests", [])),
            "nan_black_blocks": max((m.get("nan_black_blocks", 0) for m in cv_report.get("per_shot", {}).values()), default=0),
        },
        "suite_summary": suite_report,
        "contact_sheets": sheets,
    }

    report_path = out_dir / "eval_report_r2.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 1 R2 Unified 4-Tier Auto-Eval Orchestrator")
    parser.add_argument("--target", required=True, type=Path, help="Run directory or index.html path")
    parser.add_argument("--out-dir", required=True, type=Path, help="Output directory for eval_report_r2.json and shots")
    parser.add_argument("--serve-root", type=Path, default=TRACK_ROOT.parent, help="Static HTTP serve root")
    parser.add_argument("--suite-dir", type=Path, default=None, help="Directory containing >=6 archetype run subdirs")
    parser.add_argument("--suite-targets", nargs="*", type=Path, default=None, help="Explicit list of >=6 archetype dirs")
    parser.add_argument("--skip-suite", action="store_true", help="Skip multi-archetype suite (suite_pass remains False)")
    parser.add_argument("--jsonl", type=Path, default=TRACK_ROOT / "data" / "track1_simready_dataset.jsonl")
    parser.add_argument("--check-file-url", action="store_true", help="Also verify standalone file:/// URL execution")
    args = parser.parse_args()

    jsonl_arg = args.jsonl if args.jsonl and args.jsonl.exists() else None
    rep = run_eval_r2(
        target=args.target,
        out_dir=args.out_dir,
        serve_root=args.serve_root.resolve(),
        suite_dir=args.suite_dir.resolve() if args.suite_dir else None,
        suite_targets=args.suite_targets,
        skip_suite=args.skip_suite,
        jsonl_path=jsonl_arg,
        check_file_url=args.check_file_url,
    )
    print(json.dumps({
        "target": rep["target"],
        "overall_pass": rep["overall_pass"],
        "r1_pass": rep["r1_pass"],
        "r2_pass": rep["r2_pass"],
        "suite_pass": rep["suite_pass"],
        "verifier_runtime_s": rep["verifier_runtime_s"],
        "verifier_physics_runtime_s": rep["verifier_physics_runtime_s"],
        "sim_env_moderngl_runtime_s": rep["sim_env_moderngl_runtime_s"],
        "total_runtime_s": rep["total_runtime_s"],
        "tiers": rep["tiers"],
        "failed_checks": [k for k, v in rep["checks"].items() if not v["passed"]],
        "contact_sheets": rep["contact_sheets"],
    }, indent=2, ensure_ascii=False))
    sys.exit(0 if rep["overall_pass"] else 1)


if __name__ == "__main__":
    main()
