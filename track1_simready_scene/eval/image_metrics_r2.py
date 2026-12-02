"""Track 1 R2 Anti-Reward-Hacking Computer Vision Metrics & Contact Sheet Builder.

Extends R1 `image_metrics.py` without modifying it:
  - Non-blank Shannon entropy & p95-p05 dynamic range
  - Bloom NaN / pure-black block detector
  - Exposure balance (mean luma, highlight clip, dark crush)
  - Perimeter void band detector (catches cutaway missing walls on side/rear views)
  - Silhouette edge density & non-2.5D rear-to-hero edge ratio (>= 0.45 R1, >= 0.55 R2)
  - Cross-shot pixel diffs for R1 modes/actions AND R2 SSR/GTAO/Franka IK/cloth/pour toggles
  - Clean labeled contact sheets
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)


def _luma(rgb: np.ndarray) -> np.ndarray:
    return 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]


def _shannon_entropy(luma: np.ndarray) -> float:
    hist, _ = np.histogram(np.clip(luma, 0, 255), bins=64, range=(0, 256))
    p = hist[hist > 0].astype(np.float64)
    p /= max(float(p.sum()), 1.0)
    return float(-np.sum(p * np.log2(p)))


def _sobel_mag(luma: np.ndarray) -> np.ndarray:
    gx = (
        -luma[:-2, :-2] + luma[:-2, 2:]
        - 2.0 * luma[1:-1, :-2] + 2.0 * luma[1:-1, 2:]
        - luma[2:, :-2] + luma[2:, 2:]
    )
    gy = (
        -luma[:-2, :-2] - 2.0 * luma[:-2, 1:-1] - luma[:-2, 2:]
        + luma[2:, :-2] + 2.0 * luma[2:, 1:-1] + luma[2:, 2:]
    )
    return np.sqrt(gx * gx + gy * gy) / 4.0


def _sobel_edge_density(luma: np.ndarray) -> float:
    return float(np.mean(_sobel_mag(luma)))


def _detect_bloom_nan_blocks(rgb: np.ndarray) -> dict[str, Any]:
    h, w, _ = rgb.shape
    y0, y1 = int(h * 0.08), int(h * 0.92)
    x0, x1 = int(w * 0.08), int(w * 0.92)
    roi = rgb[y0:y1, x0:x1]
    luma = _luma(roi)
    if float(np.mean(luma)) < 15.0:
        return {"nan_black_blocks": 0, "pure_black_ratio": round(float(np.mean(luma < 1.0)), 5)}

    bs = 24
    bh = roi.shape[0] // bs
    bw = roi.shape[1] // bs
    if bh < 3 or bw < 3:
        return {"nan_black_blocks": 0, "pure_black_ratio": 0.0}

    block_zero = np.zeros((bh, bw), dtype=bool)
    block_luma = np.zeros((bh, bw), dtype=np.float32)
    for r in range(bh):
        for c in range(bw):
            patch = roi[r * bs : (r + 1) * bs, c * bs : (c + 1) * bs]
            zero_frac = float(np.mean(np.all(patch <= 1.0, axis=2)))
            block_zero[r, c] = zero_frac > 0.96
            block_luma[r, c] = float(np.mean(_luma(patch)))

    nan_blocks = 0
    for r in range(1, bh - 1):
        for c in range(1, bw - 1):
            if block_zero[r, c]:
                neigh = [
                    block_luma[r - 1, c], block_luma[r + 1, c],
                    block_luma[r, c - 1], block_luma[r, c + 1],
                ]
                if max(neigh) > 28.0:
                    nan_blocks += 1

    return {
        "nan_black_blocks": nan_blocks,
        "pure_black_ratio": round(float(np.mean(np.all(roi <= 1.0, axis=2))), 5),
    }


def _perimeter_void_ratio(luma: np.ndarray) -> float:
    """Measure dark OR flat-background cutaway void ratio in left/right perimeter strips."""
    h, w = luma.shape
    dx6 = max(1, int(w * 0.06))
    dx16 = max(4, int(w * 0.16))
    # Exclude top/bottom 12% UI chrome; check middle 76% height for left/right edge cutaway voids
    mid_y0, mid_y1 = int(h * 0.12), int(h * 0.88)
    if mid_y1 <= mid_y0 + 2:
        return 0.0

    ratios: list[float] = []
    for xs6, xs16 in ((slice(0, dx6), slice(0, dx16)), (slice(-dx6, None), slice(-dx16, None))):
        sl6 = luma[mid_y0:mid_y1, xs6]
        dark_void = float(np.mean(sl6 <= 6.0))

        sl16 = luma[mid_y0:mid_y1, xs16]
        row_ptp = np.ptp(sl16, axis=1)
        row_std = np.std(sl16, axis=1)
        dy = np.abs(np.diff(np.mean(sl16, axis=1), prepend=np.mean(sl16[0])))
        flat_cutaway = float(np.mean((row_ptp <= 2.2) & (row_std <= 0.7) & (dy <= 1.0)))
        ratios.append(max(dark_void, flat_cutaway))

    return round(max(ratios), 4)


def analyze_image_r2(path: Path) -> dict[str, Any]:
    rgb = _load_rgb(path)
    luma = _luma(rgb)
    ent = _shannon_entropy(luma)
    edge = _sobel_edge_density(luma)
    nan_info = _detect_bloom_nan_blocks(rgb)
    mean_l = float(np.mean(luma))
    p05 = float(np.percentile(luma, 5))
    p95 = float(np.percentile(luma, 95))
    hi_clip = float(np.mean(luma >= 250.0))
    dark_crush = float(np.mean(luma <= 8.0))
    perim_void = _perimeter_void_ratio(luma)
    return {
        "entropy": round(ent, 3),
        "mean_luma": round(mean_l, 2),
        "p05_luma": round(p05, 2),
        "p95_luma": round(p95, 2),
        "dynamic_range_p95_p05": round(p95 - p05, 2),
        "highlight_clip_ratio": round(hi_clip, 4),
        "dark_crush_ratio": round(dark_crush, 4),
        "perimeter_void_ratio": perim_void,
        "cutaway_void_ratio": perim_void,
        "edge_density": round(edge, 3),
        "nan_black_blocks": nan_info["nan_black_blocks"],
        "pure_black_ratio": nan_info["pure_black_ratio"],
        "non_blank": ent >= 1.5 and (p95 - p05) >= 16.0,
        "bloom_nan_free": nan_info["nan_black_blocks"] == 0,
    }


def mean_abs_diff(path_a: Path, path_b: Path) -> float:
    a = _load_rgb(path_a)
    b = _load_rgb(path_b)
    if a.shape != b.shape:
        b = np.asarray(Image.open(path_b).convert("RGB").resize((a.shape[1], a.shape[0])), dtype=np.float32)
    return round(float(np.mean(np.abs(a - b))), 3)


def action_spatial_edge_diff(path_a: Path, path_b: Path, grid: int = 8) -> dict[str, Any]:
    """Compute localized 8x8 tile stats + Sobel edge delta to defeat global uTint color-flip spoofs."""
    a = _load_rgb(path_a)
    b = _load_rgb(path_b)
    if a.shape != b.shape:
        b = np.asarray(Image.open(path_b).convert("RGB").resize((a.shape[1], a.shape[0])), dtype=np.float32)

    diff = np.mean(np.abs(a - b), axis=2)
    mean_abs = float(np.mean(diff))
    h, w = diff.shape
    th, tw = max(1, h // grid), max(1, w // grid)
    tiles = np.array(
        [float(np.mean(diff[r * th : (r + 1) * th, c * tw : (c + 1) * tw])) for r in range(grid) for c in range(grid)],
        dtype=np.float64,
    )
    tile_median = float(np.median(tiles))
    tile_peak = float(np.max(tiles))
    peak_over_median = float(tile_peak / max(tile_median, 1e-4))
    quiet_tile_frac = float(np.mean(tiles < 0.5))

    ea = _sobel_mag(_luma(a))
    eb = _sobel_mag(_luma(b))
    edge_diff = float(np.mean(np.abs(ea - eb)))
    edge_to_color_ratio = float(edge_diff / max(mean_abs, 1e-4))

    localized_motion_pass = bool(
        edge_diff >= 0.25
        and edge_to_color_ratio >= 0.12
        and quiet_tile_frac >= 0.20
        and peak_over_median >= 2.2
    )
    return {
        "mean_abs_diff": round(mean_abs, 3),
        "edge_diff": round(edge_diff, 3),
        "edge_to_color_ratio": round(edge_to_color_ratio, 3),
        "tile_median": round(tile_median, 3),
        "tile_peak": round(tile_peak, 3),
        "peak_over_median": round(peak_over_median, 3),
        "quiet_tile_frac": round(quiet_tile_frac, 4),
        "localized_motion_pass": localized_motion_pass,
    }


def evaluate_shots_r2(shots: dict[str, str]) -> dict[str, Any]:
    per_shot: dict[str, Any] = {}
    for key, pstr in shots.items():
        if not pstr:
            continue
        p = Path(pstr)
        if p.exists():
            per_shot[key] = analyze_image_r2(p)

    orbit_diff = 0.0
    if "bb_angle_0" in shots and "bb_angle_1" in shots and Path(shots["bb_angle_0"]).exists() and Path(shots["bb_angle_1"]).exists():
        orbit_diff = mean_abs_diff(Path(shots["bb_angle_0"]), Path(shots["bb_angle_1"]))

    rear_edge_ratio = None
    hero_key = "view_hero" if "view_hero" in per_shot else "bb_angle_0"
    rear_key = "view_rear" if "view_rear" in per_shot else ("bb_angle_2" if "bb_angle_2" in per_shot else None)
    if hero_key in per_shot and rear_key and rear_key in per_shot:
        h_edge = max(per_shot[hero_key]["edge_density"], 1e-4)
        rear_edge_ratio = round(per_shot[rear_key]["edge_density"] / h_edge, 3)

    mode_diffs: dict[str, float] = {}
    if "pass_beauty" in shots and Path(shots["pass_beauty"]).exists():
        for mk in ("pass_colliders", "pass_affordances", "pass_semantics", "pass_roc"):
            if mk in shots and Path(shots[mk]).exists():
                mode_diffs[mk] = mean_abs_diff(Path(shots["pass_beauty"]), Path(shots[mk]))

    action_diffs: dict[str, float] = {}
    if "action_drop_mid" in shots and "action_drop_settled" in shots:
        if Path(shots["action_drop_mid"]).exists() and Path(shots["action_drop_settled"]).exists():
            action_diffs["gravity_drop_motion"] = mean_abs_diff(
                Path(shots["action_drop_mid"]), Path(shots["action_drop_settled"])
            )
    grasp_pre = shots.get("pre_grasp") or shots.get("pass_beauty")
    if grasp_pre and "action_grasp_mug" in shots:
        if Path(grasp_pre).exists() and Path(shots["action_grasp_mug"]).exists():
            action_diffs["grasp_demo_motion"] = mean_abs_diff(
                Path(grasp_pre), Path(shots["action_grasp_mug"])
            )
    art_pre = shots.get("pre_articulate") or shots.get("pass_beauty")
    if art_pre and "action_articulated" in shots:
        if Path(art_pre).exists() and Path(shots["action_articulated"]).exists():
            action_diffs["articulation_motion"] = mean_abs_diff(
                Path(art_pre), Path(shots["action_articulated"])
            )

    r2_diffs: dict[str, float] = {}
    r2_spatial_diffs: dict[str, dict[str, Any]] = {}
    r2_pre_pairs = (
        ("r2_franka_ik", "pre_r2_franka_ik"),
        ("r2_cloth_sim", "pre_r2_cloth_sim"),
        ("r2_liquid_pour", "pre_r2_liquid_pour"),
        ("r2_stacking_wall", "pre_r2_stacking_wall"),
        ("r2_prop_drag", "pre_r2_prop_drag"),
        ("r2_com_tip", "pre_r2_com_tip"),
    )
    for rk, pre_k in r2_pre_pairs:
        if rk in shots and shots[rk] and Path(shots[rk]).exists():
            pre_path = shots.get(pre_k)
            if pre_path and Path(pre_path).exists():
                sp = action_spatial_edge_diff(Path(pre_path), Path(shots[rk]))
                r2_diffs[rk] = sp["mean_abs_diff"]
                r2_spatial_diffs[rk] = sp
            else:
                r2_diffs[rk] = 0.0
                r2_spatial_diffs[rk] = {"mean_abs_diff": 0.0, "localized_motion_pass": False}
    if shots.get("r2_ssr_off") and shots.get("r2_ssr_on"):
        if Path(shots["r2_ssr_off"]).exists() and Path(shots["r2_ssr_on"]).exists():
            r2_diffs["ssr_toggle"] = mean_abs_diff(Path(shots["r2_ssr_off"]), Path(shots["r2_ssr_on"]))
    if shots.get("r2_gtao_off") and shots.get("r2_gtao_on"):
        if Path(shots["r2_gtao_off"]).exists() and Path(shots["r2_gtao_on"]).exists():
            r2_diffs["gtao_toggle"] = mean_abs_diff(Path(shots["r2_gtao_off"]), Path(shots["r2_gtao_on"]))

    hero_m = per_shot.get(hero_key, {})
    all_non_blank = len(per_shot) > 0 and all(m["non_blank"] for k, m in per_shot.items() if k != "mobile_390")
    all_bloom_nan_free = len(per_shot) > 0 and all(m["bloom_nan_free"] for m in per_shot.values())
    exposure_balanced = (
        32.0 <= hero_m.get("mean_luma", 0.0) <= 210.0
        and hero_m.get("highlight_clip_ratio", 1.0) <= 0.14
        and hero_m.get("dark_crush_ratio", 1.0) <= 0.45
    )
    orbit_responsive = orbit_diff >= 3.5
    non_25d_rear_r1 = (rear_edge_ratio is None) or (rear_edge_ratio >= 0.45)
    non_25d_rear_r2 = (rear_edge_ratio is not None) and (rear_edge_ratio >= 0.55)
    max_perim_void = max(
        (m.get("perimeter_void_ratio", 0.0) for k, m in per_shot.items() if k.startswith(("bb_angle_", "view_"))),
        default=0.0,
    )
    distinct_modes_ok = len(mode_diffs) >= 3 and all(v >= 0.8 for v in mode_diffs.values())

    gates = {
        "all_views_non_blank": all_non_blank,
        "all_views_bloom_nan_free": all_bloom_nan_free,
        "hero_exposure_balanced": exposure_balanced,
        "blackbox_orbit_responsive": orbit_responsive,
        "non_25d_rear_geometry": non_25d_rear_r1,
        "non_25d_rear_geometry_r2": non_25d_rear_r2,
        "distinct_render_modes": distinct_modes_ok,
        "low_perimeter_void": max_perim_void <= 0.15,
        "cv_pass": bool(all_non_blank and all_bloom_nan_free and exposure_balanced and orbit_responsive and non_25d_rear_r1),
    }
    return {
        "gates": gates,
        "orbit_drag_pixel_diff": orbit_diff,
        "rear_to_hero_edge_ratio": rear_edge_ratio,
        "max_perimeter_void_ratio": round(max_perim_void, 4),
        "mode_diffs": mode_diffs,
        "action_diffs": action_diffs,
        "r2_diffs": r2_diffs,
        "r2_spatial_diffs": r2_spatial_diffs,
        "per_shot": per_shot,
    }


def make_contact_sheet(
    items: list[tuple[str, Path]],
    out_path: Path,
    cols: int = 2,
    tile_w: int = 640,
    tile_h: int = 360,
    title: str = "",
) -> Path | None:
    valid = [(lbl, p) for lbl, p in items if p.exists()]
    if not valid:
        return None
    rows = math.ceil(len(valid) / cols)
    pad = 10
    header_h = 38 if title else 0
    label_h = 26
    total_w = cols * tile_w + (cols + 1) * pad
    total_h = header_h + rows * (tile_h + label_h) + (rows + 1) * pad

    canvas = Image.new("RGB", (total_w, total_h), (16, 18, 22))
    draw = ImageDraw.Draw(canvas)
    try:
        font_title = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 19)
        font_label = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 14)
    except Exception:
        font_title = ImageFont.load_default()
        font_label = ImageFont.load_default()

    if title:
        draw.rectangle([0, 0, total_w, header_h], fill=(24, 28, 35))
        draw.text((pad + 4, 8), title, fill=(235, 240, 248), font=font_title)

    for idx, (label, path) in enumerate(valid):
        r = idx // cols
        c = idx % cols
        x = pad + c * (tile_w + pad)
        y = header_h + pad + r * (tile_h + label_h + pad)
        img = Image.open(path).convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        canvas.paste(img, (x, y))
        draw.rectangle([x, y + tile_h, x + tile_w, y + tile_h + label_h], fill=(28, 32, 40))
        draw.text((x + 8, y + tile_h + 5), label, fill=(210, 220, 235), font=font_label)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)
    return out_path
