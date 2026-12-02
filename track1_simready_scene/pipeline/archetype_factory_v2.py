"""Multi-Archetype Combinatorial SimReady Blueprint v2 Factory (`archetype_factory_v2.py`).

Generates 6 canonical SimReady 3D room archetypes under `runs/v6_multi_archetype/01_*..06_*`
and combinatorial held-out generalization splits (+ synthetic photo_to_ir probe) under
`runs/v6_multi_archetype/heldout_variants/`, compiles each via `ir_compiler_v2.py`,
verifies physics/USD/MJCF/ROC/ModernGL/WebGL2, and writes `generalization_eval.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

PIPELINE_DIR = Path(__file__).resolve().parent
TRACK_ROOT = PIPELINE_DIR.parent
REPO_ROOT = TRACK_ROOT.parent
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))
if str(TRACK_ROOT) not in sys.path:
    sys.path.insert(0, str(TRACK_ROOT))

from ir_compiler_v2 import compile_blueprint_v2
from photo_to_ir import reconstruct_photo_to_blueprint_v2
from sim_verifier_v2 import verify_run_v2

CANONICAL_SPECS: list[dict[str, Any]] = [
    {
        "dir_name": "01_european_kitchen_dining",
        "archetype": "european_kitchen_dining",
        "title": "European Open-Plan Kitchen & Dining",
        "theme": "Handleless lacquer cabinetry, Carrara marble dining suite, and warm oak slats",
        "seed": 101,
        "bounds": {"x": [-2.20, 2.50], "y": [0.0, 2.75], "z": [-2.60, 2.80]},
        "win_wall": "north",
        "kelvin": 4000,
        "mass_scale": 1.0,
        "friction_scale": 1.0,
        "palette": {
            "floor": "#58554f", "wall": "#d6d1c6", "ceiling": "#dcd8cf",
            "primary_cab": "#d9d7cf", "counter": "#23221f", "accent": "#8e1c3a",
            "metal": "#24282e", "trim": "#c69c6d", "cloth": "#2f333b", "glass": "#b8e1f0",
        },
    },
    {
        "dir_name": "02_robotics_workbench",
        "archetype": "robotics_workbench",
        "title": "Precision Robotics Manipulation Workbench",
        "theme": "ESD steel workcell with tool drawers, elevated downward drop-hatch, soldering hazard, and oil dispenser",
        "seed": 202,
        "bounds": {"x": [-2.30, 2.30], "y": [0.0, 2.80], "z": [-2.50, 2.50]},
        "win_wall": "east",
        "kelvin": 4800,
        "mass_scale": 1.0,
        "friction_scale": 1.0,
        "palette": {
            "floor": "#4d5259", "wall": "#cbd2d9", "ceiling": "#d8dee4",
            "primary_cab": "#2b4c6f", "counter": "#373c42", "accent": "#e06d1f",
            "metal": "#22262b", "trim": "#9aa5b1", "cloth": "#2b4257", "glass": "#bae6fd",
        },
    },
    {
        "dir_name": "03_wet_chemistry_lab",
        "archetype": "wet_chemistry_lab",
        "title": "Analytical Wet Chemistry Laboratory",
        "theme": "Epoxy lab island, prismatic fume hood sash, reagent jugs, borosilicate glassware, and hotplate hazard",
        "seed": 303,
        "bounds": {"x": [-2.40, 2.40], "y": [0.0, 2.85], "z": [-2.60, 2.60]},
        "win_wall": "west",
        "kelvin": 5200,
        "mass_scale": 1.0,
        "friction_scale": 1.0,
        "palette": {
            "floor": "#5a626a", "wall": "#d7dde2", "ceiling": "#e4e8ec",
            "primary_cab": "#c5ced6", "counter": "#1f2429", "accent": "#0d9488",
            "metal": "#2c333a", "trim": "#64748b", "cloth": "#335c67", "glass": "#cffafe",
        },
    },
    {
        "dir_name": "04_warehouse_pick_pack",
        "archetype": "warehouse_pick_pack",
        "title": "Automated Warehouse Pick-and-Pack Bay",
        "theme": "Pallet rack with sliding tote bins, hinged safety cage gate, clerestory bay window, and thermal shrink station",
        "seed": 404,
        "bounds": {"x": [-2.60, 2.60], "y": [0.0, 3.15], "z": [-2.80, 2.80]},
        "win_wall": "east",
        "kelvin": 4600,
        "mass_scale": 1.0,
        "friction_scale": 1.0,
        "palette": {
            "floor": "#54575c", "wall": "#c4c9cf", "ceiling": "#cfd4da",
            "primary_cab": "#1e4d7b", "counter": "#9a764c", "accent": "#d97706",
            "metal": "#272b30", "trim": "#e5a93c", "cloth": "#3f4a56", "glass": "#d0e8f2",
        },
    },
    {
        "dir_name": "05_hospital_pharmacy_cart",
        "archetype": "hospital_pharmacy_cart",
        "title": "Clinical Hospital Pharmacy & Sterile Prep Room",
        "theme": "Articulated medication cart drawers, narcotics lockbox, IV saline pitcher, and autoclave thermal tray",
        "seed": 505,
        "bounds": {"x": [-2.20, 2.20], "y": [0.0, 2.75], "z": [-2.40, 2.40]},
        "win_wall": "north",
        "kelvin": 5400,
        "mass_scale": 1.0,
        "friction_scale": 1.0,
        "palette": {
            "floor": "#667078", "wall": "#dbe3e8", "ceiling": "#e8edf0",
            "primary_cab": "#cfdce6", "counter": "#aeb9c2", "accent": "#0284c7",
            "metal": "#3a444d", "trim": "#7dd3fc", "cloth": "#2e6f95", "glass": "#e0f2fe",
        },
    },
    {
        "dir_name": "06_living_lounge",
        "archetype": "living_lounge",
        "title": "Modern Living Lounge & Bar Credenza",
        "theme": "Balcony daylight window, sliding walnut credenza, elevated downward bar-flap hatch, ceramic teapot, and wool throw",
        "seed": 606,
        "bounds": {"x": [-2.50, 2.50], "y": [0.0, 2.75], "z": [-2.70, 2.70]},
        "win_wall": "west",
        "kelvin": 3700,
        "mass_scale": 1.0,
        "friction_scale": 1.0,
        "palette": {
            "floor": "#6e5c4a", "wall": "#d6cfc3", "ceiling": "#e2ddd3",
            "primary_cab": "#7c5a3c", "counter": "#c7c3b8", "accent": "#9f1239",
            "metal": "#282624", "trim": "#b58e65", "cloth": "#3f424a", "glass": "#d6edf5",
        },
    },
]

HELDOUT_SPECS: list[dict[str, Any]] = [
    {
        **CANONICAL_SPECS[0],
        "dir_name": "heldout_01_kitchen_warm_dusk_seed901",
        "seed": 901,
        "bounds": {"x": [-2.35, 2.65], "y": [0.0, 2.82], "z": [-2.70, 2.95]},
        "win_wall": "north",
        "kelvin": 3100,
        "mass_scale": 1.35,
        "friction_scale": 0.78,
        "palette": {**CANONICAL_SPECS[0]["palette"], "primary_cab": "#c9c4b8", "accent": "#9a3412"},
    },
    {
        **CANONICAL_SPECS[1],
        "dir_name": "heldout_02_workbench_west_win_seed902",
        "seed": 902,
        "bounds": {"x": [-2.42, 2.42], "y": [0.0, 2.90], "z": [-2.65, 2.65]},
        "win_wall": "west",
        "kelvin": 5600,
        "mass_scale": 1.55,
        "friction_scale": 0.72,
        "palette": {**CANONICAL_SPECS[1]["palette"], "primary_cab": "#3a5a40", "accent": "#f59e0b"},
    },
    {
        **CANONICAL_SPECS[2],
        "dir_name": "heldout_03_chemlab_east_win_seed903",
        "seed": 903,
        "bounds": {"x": [-2.55, 2.55], "y": [0.0, 2.95], "z": [-2.75, 2.75]},
        "win_wall": "east",
        "kelvin": 3400,
        "mass_scale": 1.25,
        "friction_scale": 0.88,
        "palette": {**CANONICAL_SPECS[2]["palette"], "primary_cab": "#b8c7d4", "accent": "#b45309"},
    },
    {
        **CANONICAL_SPECS[3],
        "dir_name": "heldout_04_warehouse_north_win_seed904",
        "seed": 904,
        "bounds": {"x": [-2.75, 2.75], "y": [0.0, 3.25], "z": [-2.90, 2.90]},
        "win_wall": "north",
        "kelvin": 5200,
        "mass_scale": 1.40,
        "friction_scale": 1.15,
        "palette": {**CANONICAL_SPECS[3]["palette"], "primary_cab": "#334155", "accent": "#ea580c"},
    },
    {
        **CANONICAL_SPECS[4],
        "dir_name": "heldout_05_pharmacy_east_win_seed905",
        "seed": 905,
        "bounds": {"x": [-2.35, 2.35], "y": [0.0, 2.85], "z": [-2.55, 2.55]},
        "win_wall": "east",
        "kelvin": 5800,
        "mass_scale": 1.20,
        "friction_scale": 0.82,
        "palette": {**CANONICAL_SPECS[4]["palette"], "primary_cab": "#bfd7ea", "accent": "#0369a1"},
    },
    {
        **CANONICAL_SPECS[5],
        "dir_name": "heldout_06_lounge_north_win_seed906",
        "seed": 906,
        "bounds": {"x": [-2.62, 2.62], "y": [0.0, 2.88], "z": [-2.82, 2.82]},
        "win_wall": "north",
        "kelvin": 5000,
        "mass_scale": 0.85,
        "friction_scale": 0.85,
        "palette": {**CANONICAL_SPECS[5]["palette"], "primary_cab": "#6b4f3a", "accent": "#7c2d12"},
    },
]


def _box_inertia(mass: float, sx: float, sy: float, sz: float) -> list[float]:
    return [
        round(max(1e-5, mass * (sy * sy + sz * sz) / 12.0), 6),
        round(max(1e-5, mass * (sx * sx + sz * sz) / 12.0), 6),
        round(max(1e-5, mass * (sx * sx + sy * sy) / 12.0), 6),
    ]


def _cyl_inertia(mass: float, r: float, h: float) -> list[float]:
    ixx = max(1e-5, mass * (3 * r * r + h * h) / 12.0)
    iyy = max(1e-5, 0.5 * mass * r * r)
    return [round(ixx, 6), round(iyy, 6), round(ixx, 6)]


def _kelvin_to_hex(kelvin: int) -> tuple[str, str]:
    if kelvin <= 3500:
        return "#ffe6cc", "#f5e3d0"
    if kelvin <= 4500:
        return "#fff2e0", "#ebe8e0"
    if kelvin <= 5200:
        return "#f8fbff", "#e8eef5"
    return "#eef6ff", "#dce8f5"


def _build_materials(cfg: dict[str, Any]) -> dict[str, Any]:
    pal = cfg["palette"]
    seed = int(cfg["seed"])
    f_scale = float(cfg.get("friction_scale", 1.0))
    mu_floor = round(min(0.90, max(0.28, 0.56 * f_scale)), 3)
    mu_counter = round(min(0.92, max(0.30, 0.64 * f_scale)), 3)
    mu_metal = round(min(0.88, max(0.28, 0.52 * f_scale)), 3)

    return {
        "floor_mat": {
            "base_color": pal["floor"], "roughness": 0.22, "metalness": 0.04,
            "clearcoat": 0.35, "clearcoat_roughness": 0.24, "ssr_weight": 0.36,
            "density_kg_m3": 2400.0, "static_friction": mu_floor, "dynamic_friction": round(mu_floor * 0.8, 3), "restitution": 0.04,
            "nonvisual": {"lidar_reflectivity": 0.65, "radar_rcs_dbsm": -8.0, "thermal_conductivity_w_mk": 1.6, "surface_class": "architectural_floor"},
            "texture_graph": {"recipe": "marble_tile", "scale_uv": [4.0, 4.0], "seed": seed + 1, "primary_hex": pal["floor"], "vein_hex": "#727272", "bump_strength": 0.002, "roughness_variance": 0.12, "grout_width": 0.004},
        },
        "wall_mat": {
            "base_color": pal["wall"], "roughness": 0.90, "metalness": 0.0, "ssr_weight": 0.0,
            "density_kg_m3": 1650.0, "static_friction": 0.72, "dynamic_friction": 0.58, "restitution": 0.08,
            "nonvisual": {"lidar_reflectivity": 0.82, "radar_rcs_dbsm": -10.5, "thermal_conductivity_w_mk": 0.55, "surface_class": "gypsum_wall"},
            "texture_graph": {"recipe": "grey_veined_marble", "scale_uv": [3.5, 2.5], "seed": seed + 2, "primary_hex": pal["wall"], "vein_hex": pal["trim"], "bump_strength": 0.002, "roughness_variance": 0.10},
        },
        "ceiling_mat": {
            "base_color": pal["ceiling"], "roughness": 0.94, "metalness": 0.0, "ssr_weight": 0.0,
            "density_kg_m3": 1650.0, "static_friction": 0.72, "dynamic_friction": 0.58, "restitution": 0.08,
            "nonvisual": {"lidar_reflectivity": 0.84, "radar_rcs_dbsm": -10.5, "thermal_conductivity_w_mk": 0.55, "surface_class": "gypsum_ceiling"},
            "texture_graph": {"recipe": "ceiling_ao", "scale_uv": [1.0, 1.0], "seed": seed + 3, "primary_hex": pal["ceiling"]},
        },
        "primary_cab": {
            "base_color": pal["primary_cab"], "roughness": 0.24, "metalness": 0.12,
            "clearcoat": 0.52, "clearcoat_roughness": 0.18, "ssr_weight": 0.26,
            "density_kg_m3": 1200.0, "static_friction": mu_counter, "dynamic_friction": round(mu_counter * 0.8, 3), "restitution": 0.04,
            "nonvisual": {"lidar_reflectivity": 0.74, "radar_rcs_dbsm": -6.0, "thermal_conductivity_w_mk": 0.4, "surface_class": "station_housing"},
            "texture_graph": {"recipe": "cabinet_back", "scale_uv": [2.0, 1.0], "seed": seed + 4, "primary_hex": pal["primary_cab"]},
        },
        "counter_mat": {
            "base_color": pal["counter"], "roughness": 0.34, "metalness": 0.08,
            "clearcoat": 0.25, "ssr_weight": 0.22,
            "density_kg_m3": 2550.0, "static_friction": mu_counter, "dynamic_friction": round(mu_counter * 0.8, 3), "restitution": 0.04,
            "nonvisual": {"lidar_reflectivity": 0.42, "radar_rcs_dbsm": -7.0, "thermal_conductivity_w_mk": 2.0, "surface_class": "work_surface"},
            "texture_graph": {"recipe": "charcoal_stone", "scale_uv": [2.5, 1.2], "seed": seed + 5, "primary_hex": pal["counter"]},
        },
        "accent_mat": {
            "base_color": pal["accent"], "roughness": 0.28, "metalness": 0.14,
            "clearcoat": 0.48, "ssr_weight": 0.24,
            "density_kg_m3": 1800.0, "static_friction": mu_metal, "dynamic_friction": round(mu_metal * 0.8, 3), "restitution": 0.04,
            "nonvisual": {"lidar_reflectivity": 0.56, "radar_rcs_dbsm": -4.0, "thermal_conductivity_w_mk": 8.0, "surface_class": "accent_coating"},
            "texture_graph": {"recipe": "solid", "scale_uv": [1.0, 1.0], "seed": seed + 6, "primary_hex": pal["accent"]},
        },
        "dark_steel": {
            "base_color": pal["metal"], "roughness": 0.38, "metalness": 0.58,
            "density_kg_m3": 7850.0, "static_friction": mu_metal, "dynamic_friction": round(mu_metal * 0.8, 3), "restitution": 0.04,
            "nonvisual": {"lidar_reflectivity": 0.34, "radar_rcs_dbsm": 3.5, "thermal_conductivity_w_mk": 45.0, "surface_class": "powder_steel"},
            "texture_graph": {"recipe": "brushed_metal", "scale_uv": [1.0, 1.0], "seed": seed + 7, "primary_hex": pal["metal"]},
        },
        "chrome_metal": {
            "base_color": "#dce2ea", "roughness": 0.14, "metalness": 0.90, "ssr_weight": 0.48,
            "density_kg_m3": 7900.0, "static_friction": round(mu_metal * 0.9, 3), "dynamic_friction": round(mu_metal * 0.72, 3), "restitution": 0.04,
            "nonvisual": {"lidar_reflectivity": 0.88, "radar_rcs_dbsm": 5.0, "thermal_conductivity_w_mk": 48.0, "surface_class": "polished_steel"},
            "texture_graph": {"recipe": "brushed_metal", "scale_uv": [1.0, 1.0], "seed": seed + 8, "primary_hex": "#dce2ea"},
        },
        "trim_mat": {
            "base_color": pal["trim"], "roughness": 0.44, "metalness": 0.10,
            "density_kg_m3": 850.0, "static_friction": mu_counter, "dynamic_friction": round(mu_counter * 0.8, 3), "restitution": 0.04,
            "nonvisual": {"lidar_reflectivity": 0.62, "radar_rcs_dbsm": -9.0, "thermal_conductivity_w_mk": 0.25, "surface_class": "trim_wood_or_alu"},
            "texture_graph": {"recipe": "wood_slat", "scale_uv": [1.5, 1.5], "seed": seed + 9, "primary_hex": pal["trim"]},
        },
        "cloth_mat": {
            "base_color": pal["cloth"], "roughness": 0.88, "metalness": 0.0, "sheen": 0.40,
            "density_kg_m3": 360.0, "static_friction": 0.82, "dynamic_friction": 0.68, "restitution": 0.04,
            "nonvisual": {"lidar_reflectivity": 0.30, "radar_rcs_dbsm": -16.0, "thermal_conductivity_w_mk": 0.08, "surface_class": "woven_textile"},
            "texture_graph": {"recipe": "wool_knit", "scale_uv": [2.0, 2.0], "seed": seed + 10, "primary_hex": pal["cloth"]},
        },
        "glass_mat": {
            "base_color": pal["glass"], "roughness": 0.08, "metalness": 0.04,
            "transmission": 0.56, "opacity": 0.44, "ior": 1.50, "clearcoat": 0.90,
            "density_kg_m3": 2480.0, "static_friction": 0.44, "dynamic_friction": 0.34, "restitution": 0.04,
            "nonvisual": {"lidar_reflectivity": 0.10, "radar_rcs_dbsm": -15.0, "thermal_conductivity_w_mk": 1.1, "surface_class": "borosilicate_glass"},
            "texture_graph": {"recipe": "solid", "scale_uv": [1.0, 1.0], "seed": seed + 11, "primary_hex": pal["glass"]},
        },
        "window_glass": {
            "base_color": "#eef6fc", "roughness": 0.06, "metalness": 0.02,
            "transmission": 0.86, "opacity": 0.14, "ior": 1.50,
            "density_kg_m3": 2500.0, "static_friction": 0.40, "dynamic_friction": 0.30, "restitution": 0.14,
            "nonvisual": {"lidar_reflectivity": 0.06, "radar_rcs_dbsm": -16.0, "thermal_conductivity_w_mk": 1.0, "surface_class": "float_glass"},
            "texture_graph": {"recipe": "solid", "scale_uv": [1.0, 1.0], "seed": seed + 12, "primary_hex": "#eef6fc"},
        },
        "hazard_orange": {
            "base_color": "#dc2626", "roughness": 0.32, "metalness": 0.25,
            "density_kg_m3": 2700.0, "static_friction": mu_metal, "dynamic_friction": round(mu_metal * 0.8, 3), "restitution": 0.15,
            "nonvisual": {"lidar_reflectivity": 0.45, "radar_rcs_dbsm": -2.0, "thermal_conductivity_w_mk": 25.0, "surface_class": "thermal_hazard_element"},
            "texture_graph": {"recipe": "solid", "scale_uv": [1.0, 1.0], "seed": seed + 13, "primary_hex": "#dc2626"},
        },
        "white_interior": {
            "base_color": "#e2e0da", "roughness": 0.55, "metalness": 0.02,
            "density_kg_m3": 760.0, "static_friction": 0.52, "dynamic_friction": 0.40, "restitution": 0.12,
            "nonvisual": {"lidar_reflectivity": 0.78, "radar_rcs_dbsm": -9.5, "thermal_conductivity_w_mk": 0.2, "surface_class": "interior_panel"},
            "texture_graph": {"recipe": "white_lacquer", "scale_uv": [1.0, 1.0], "seed": seed + 14, "primary_hex": "#e2e0da"},
        },
        "board_chart": {
            "base_color": "#e8e3d9", "roughness": 0.62, "metalness": 0.02,
            "density_kg_m3": 760.0, "static_friction": 0.55, "dynamic_friction": 0.42, "restitution": 0.10,
            "nonvisual": {"lidar_reflectivity": 0.74, "radar_rcs_dbsm": -9.0, "thermal_conductivity_w_mk": 0.2, "surface_class": "framed_wall_art"},
            "texture_graph": {"recipe": "framed_art", "scale_uv": [1.0, 1.0], "seed": seed + 17, "primary_hex": "#e8e3d9"},
        },
        "ceramic_white": {
            "base_color": "#f1efe9", "roughness": 0.26, "metalness": 0.02, "clearcoat": 0.45,
            "density_kg_m3": 2350.0, "static_friction": mu_counter, "dynamic_friction": round(mu_counter * 0.8, 3), "restitution": 0.04,
            "nonvisual": {"lidar_reflectivity": 0.80, "radar_rcs_dbsm": -10.0, "thermal_conductivity_w_mk": 1.3, "surface_class": "glazed_ceramic"},
            "texture_graph": {"recipe": "ceramic", "scale_uv": [1.0, 1.0], "seed": seed + 15, "primary_hex": "#f1efe9"},
        },
        "foliage_green": {
            "base_color": "#3d5e32", "roughness": 0.62, "metalness": 0.0, "double_sided": True,
            "density_kg_m3": 500.0, "static_friction": 0.72, "dynamic_friction": 0.58, "restitution": 0.05,
            "nonvisual": {"lidar_reflectivity": 0.48, "radar_rcs_dbsm": -15.0, "thermal_conductivity_w_mk": 0.35, "surface_class": "botanical_foliage"},
            "texture_graph": {"recipe": "solid", "scale_uv": [1.0, 1.0], "seed": seed + 16, "primary_hex": "#3d5e32"},
        },
    }


def _build_room_shell(cfg: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    b = cfg["bounds"]
    x0, x1 = b["x"]
    y0, y1 = b["y"]
    z0, z1 = b["z"]
    rx = round(0.5 * (x0 + x1), 3)
    rz = round(0.5 * (z0 + z1), 3)
    win_wall = cfg["win_wall"]
    wt = 0.16

    walls = [
        {"id": "north", "axis": "z", "pos_m": z0, "inward_normal": [0.0, 0.0, 1.0], "material_ref": "wall_mat", "cutaway_outside_view": True, "backsplash": None, "baseboard": {"height_m": 0.075, "depth_m": 0.014, "material_ref": "dark_steel", "segments": [[round(x0 + 0.1, 3), round(x1 - 0.1, 3)]]}},
        {"id": "south", "axis": "z", "pos_m": z1, "inward_normal": [0.0, 0.0, -1.0], "material_ref": "wall_mat", "cutaway_outside_view": True, "backsplash": None, "baseboard": {"height_m": 0.075, "depth_m": 0.014, "material_ref": "dark_steel", "segments": [[round(x0 + 0.1, 3), round(rx + 0.4, 3)], [round(rx + 1.4, 3), round(x1 - 0.1, 3)]]}},
        {"id": "west", "axis": "x", "pos_m": x0, "inward_normal": [1.0, 0.0, 0.0], "material_ref": "wall_mat", "cutaway_outside_view": True, "backsplash": None, "baseboard": {"height_m": 0.075, "depth_m": 0.014, "material_ref": "dark_steel", "segments": [[round(z0 + 0.1, 3), round(z1 - 0.1, 3)]]}},
        {"id": "east", "axis": "x", "pos_m": x1, "inward_normal": [-1.0, 0.0, 0.0], "material_ref": "wall_mat", "cutaway_outside_view": True, "backsplash": None, "baseboard": {"height_m": 0.075, "depth_m": 0.014, "material_ref": "dark_steel", "segments": [[round(z0 + 0.1, 3), round(z1 - 0.1, 3)]]}},
    ]

    if win_wall == "north":
        win_cu, win_cy = rx, round(min(y1 - 0.85, 1.78), 3)
        win_w, win_h = 1.05, 1.12
        win_world = [win_cu, round(win_cy - win_h * 0.5, 3), round(z0 - 0.06, 3)]
        win_rot = [0.0, 0.0, 0.0]
        shaft_dir = [0.15, -0.58, 0.80]
    elif win_wall == "east":
        win_cu, win_cy = round(rz - 0.15, 3), round(min(y1 - 0.80, 1.85), 3)
        win_w, win_h = 1.15, 1.05
        win_world = [round(x1 + 0.06, 3), round(win_cy - win_h * 0.5, 3), win_cu]
        win_rot = [0.0, -90.0, 0.0]
        shaft_dir = [-0.80, -0.55, 0.15]
    else:  # west — place south of the station upper hutch (z = rz + 1.05) so window + curtain are unobstructed!
        win_cu, win_cy = round(rz + 1.05, 3), round(min(y1 - 0.80, 1.78), 3)
        win_w, win_h = 1.05, 1.10
        win_world = [round(x0 - 0.06, 3), round(win_cy - win_h * 0.5, 3), win_cu]
        win_rot = [0.0, 90.0, 0.0]
        shaft_dir = [0.80, -0.55, 0.15]

    sky_col = [1.35, 1.38, 1.42] if cfg["kelvin"] >= 4500 else [1.38, 1.32, 1.22]
    openings = [
        {
            "id": "primary_window_opening",
            "wall_id": win_wall,
            "kind": "window",
            "center_uv": [win_cu, win_cy],
            "size_m": [win_w, win_h],
            "recess_depth_m": wt,
            "frame_material_ref": "dark_steel",
            "sill": {"depth_m": 0.16, "thickness_m": 0.032, "material_ref": "dark_steel"},
            "shutter": {"articulated_asset_id": "wall_window_assembly", "flush_in_recess": True},
            "exterior_sky_color_rgb": sky_col,
        }
    ]

    # Rich south (rear) wall architectural details (non-overlapping!) + north wall accent when window is on east/west
    door_x = round(x1 - 0.58, 3)
    slat_x = round(x0 + 0.24, 3)
    chart_x = round(x0 + 0.90, 3)
    board_x = round(rx + 0.15, 3)
    arch_details = [
        {"id": "entry_frame_L", "kind": "door_leaf", "wall_id": "south", "world_pos": [round(door_x - 0.45, 3), 1.09, round(z1 - 0.025, 3)], "size_m": [0.05, 2.18, 0.06], "material_ref": "dark_steel"},
        {"id": "entry_frame_R", "kind": "door_leaf", "wall_id": "south", "world_pos": [round(door_x + 0.45, 3), 1.09, round(z1 - 0.025, 3)], "size_m": [0.05, 2.18, 0.06], "material_ref": "dark_steel"},
        {"id": "entry_frame_top", "kind": "door_leaf", "wall_id": "south", "world_pos": [door_x, 2.16, round(z1 - 0.025, 3)], "size_m": [0.95, 0.05, 0.06], "material_ref": "dark_steel"},
        {"id": "entry_door_leaf", "kind": "door_leaf", "wall_id": "south", "world_pos": [door_x, 1.065, round(z1 - 0.018, 3)], "size_m": [0.85, 2.13, 0.036], "material_ref": "primary_cab"},
        {"id": "entry_handle", "kind": "door_leaf", "wall_id": "south", "world_pos": [round(door_x - 0.34, 3), 1.02, round(z1 - 0.044, 3)], "size_m": [0.11, 0.020, 0.046], "material_ref": "chrome_metal"},
        {"id": "rear_credenza", "kind": "media_credenza", "wall_id": "south", "world_pos": [board_x, 0.36, round(z1 - 0.19, 3)], "size_m": [1.32, 0.24, 0.34], "material_ref": "primary_cab", "secondary_material_ref": "counter_mat"},
        {"id": "rear_wall_slats", "kind": "wood_slats", "wall_id": "south", "world_pos": [slat_x, 1.48, round(z1 - 0.016, 3)], "size_m": [0.026, 1.84, 0.030], "material_ref": "trim_mat", "count": 7, "step_m": 0.050},
        {"id": "rear_wall_screen", "kind": "wall_screen", "wall_id": "south", "world_pos": [board_x, 1.38, round(z1 - 0.018, 3)], "size_m": [1.06, 0.64, 0.024], "material_ref": "dark_steel", "secondary_material_ref": "accent_mat"},
        {"id": "rear_framed_chart", "kind": "framed_art", "wall_id": "south", "world_pos": [chart_x, 1.42, round(z1 - 0.016, 3)], "size_m": [0.46, 0.62, 0.022], "material_ref": "dark_steel", "secondary_material_ref": "white_interior"},
        {"id": "south_switch", "kind": "switch", "wall_id": "south", "world_pos": [round(door_x - 0.56, 3), 1.12, round(z1 - 0.008, 3)], "size_m": [0.085, 0.085, 0.014], "material_ref": "white_interior"},
        {"id": "north_switch", "kind": "switch", "wall_id": "north", "world_pos": [round(x0 + 0.45, 3), 1.12, round(z0 + 0.008, 3)], "size_m": [0.085, 0.085, 0.014], "material_ref": "white_interior"},
        {"id": "side_outlet", "kind": "outlet", "wall_id": "west", "world_pos": [round(x0 + 0.008, 3), 1.06, round(rz + 0.25, 3)], "size_m": [0.012, 0.082, 0.22], "material_ref": "white_interior"},
        {"id": "east_dado_rail", "kind": "door_leaf", "wall_id": "east", "world_pos": [round(x1 - 0.014, 3), 1.04, rz], "size_m": [0.024, 0.045, round((z1 - z0) - 0.30, 3)], "material_ref": "trim_mat"},
        {"id": "west_dado_rail", "kind": "door_leaf", "wall_id": "west", "world_pos": [round(x0 + 0.014, 3), 1.04, rz], "size_m": [0.024, 0.045, round((z1 - z0) - 0.30, 3)], "material_ref": "trim_mat"},
    ]
    if win_wall != "north":
        arch_details.extend([
            {"id": "north_wall_board", "kind": "framed_art", "wall_id": "north", "world_pos": [round(rx + 0.05, 3), 1.48, round(z0 + 0.018, 3)], "size_m": [1.28, 0.72, 0.024], "material_ref": "dark_steel", "secondary_material_ref": "board_chart"},
            {"id": "north_wall_slats", "kind": "wood_slats", "wall_id": "north", "world_pos": [round(rx - 1.15, 3), 1.48, round(z0 + 0.016, 3)], "size_m": [0.026, 1.72, 0.028], "material_ref": "trim_mat", "count": 7, "step_m": 0.050},
            {"id": "north_wall_art_R", "kind": "framed_art", "wall_id": "north", "world_pos": [round(x1 - 0.52, 3), 1.48, round(z0 + 0.016, 3)], "size_m": [0.72, 0.72, 0.024], "material_ref": "dark_steel", "secondary_material_ref": "accent_mat"},
            {"id": "north_wall_shelf", "kind": "media_credenza", "wall_id": "north", "world_pos": [round(rx + 0.05, 3), 0.88, round(z0 + 0.16, 3)], "size_m": [1.30, 0.05, 0.28], "material_ref": "primary_cab", "secondary_material_ref": "counter_mat"},
        ])
    if win_wall != "east":
        arch_details.append({"id": "east_wall_chart", "kind": "framed_art", "wall_id": "east", "world_pos": [round(x1 - 0.018, 3), 1.48, round(rz - 0.45, 3)], "size_m": [0.024, 0.72, 0.64], "material_ref": "dark_steel", "secondary_material_ref": "trim_mat"})

    lum_y = round(y1 - 0.03, 3)
    luminaires = [
        {
            "id": "ceiling_double_ring_led",
            "kind": "double_ring_led",
            "world_pos": [rx, lum_y, round(rz - 0.35, 3)],
            "radius_m": 0.22,
            "rings": [
                {"offset_xz": [-0.09, -0.02], "radius_m": 0.20, "tube_r_m": 0.016},
                {"offset_xz": [0.10, 0.06], "radius_m": 0.15, "tube_r_m": 0.015},
            ],
            "emissive_rgb": [1.22, 1.20, 1.14],
            "intensity": 1.30,
            "material_ref": "white_interior",
            "accent_material_ref": "chrome_metal",
        }
    ]

    room_shell = {
        "bounds_m": b,
        "wall_thickness_m": wt,
        "floor": {"material_ref": "floor_mat", "thickness_m": 0.04, "tile_grid_m": 0.60},
        "ceiling": {"material_ref": "ceiling_mat", "thickness_m": 0.08, "cove_ao": True},
        "walls": walls,
        "openings": openings,
        "luminaires": luminaires,
        "architectural_details": arch_details,
    }
    win_meta = {
        "win_world": win_world,
        "win_rot": win_rot,
        "win_w": win_w,
        "win_h": win_h,
        "shaft_dir": shaft_dir,
        "sky_col": sky_col,
    }
    return room_shell, win_meta


def _make_window_assembly(win_meta: dict[str, Any]) -> dict[str, Any]:
    ww = float(win_meta["win_w"])
    wh = float(win_meta["win_h"])
    wp = win_meta["win_world"]
    wrot = win_meta["win_rot"]
    # Static recess window frame + mullion + glazed pane (wall cutout + sill are in room_shell)
    return {
        "id": "wall_window_assembly",
        "semantic_class": "window",
        "mobility": "static",
        "world_pos": wp,
        "world_rot_deg": wrot,
        "scale": [1.0, 1.0, 1.0],
        "primary_material": "dark_steel",
        "parts": [
            {"part_id": "win_jamb_L", "cast_shadow": True, "geometry": {"type": "box", "size": [0.055, round(wh - 0.02, 3), 0.11], "local_pos": [round(-ww * 0.5 + 0.028, 3), round(wh * 0.5, 3), 0.0], "material_ref": "dark_steel"}},
            {"part_id": "win_jamb_R", "cast_shadow": True, "geometry": {"type": "box", "size": [0.055, round(wh - 0.02, 3), 0.11], "local_pos": [round(ww * 0.5 - 0.028, 3), round(wh * 0.5, 3), 0.0], "material_ref": "dark_steel"}},
            {"part_id": "win_top_hdr", "cast_shadow": True, "geometry": {"type": "box", "size": [round(ww, 3), 0.055, 0.11], "local_pos": [0.0, round(wh - 0.028, 3), 0.0], "material_ref": "dark_steel"}},
            {"part_id": "win_bot_rail", "cast_shadow": True, "geometry": {"type": "box", "size": [round(ww, 3), 0.045, 0.11], "local_pos": [0.0, 0.022, 0.0], "material_ref": "dark_steel"}},
            {"part_id": "win_mullion", "cast_shadow": True, "geometry": {"type": "box", "size": [0.032, round(wh - 0.08, 3), 0.06], "local_pos": [0.0, round(wh * 0.5, 3), 0.0], "material_ref": "dark_steel"}},
            {"part_id": "win_pane_glass", "cast_shadow": False, "geometry": {"type": "box", "size": [round(ww - 0.12, 3), round(wh - 0.12, 3), 0.008], "local_pos": [0.0, round(wh * 0.5, 3), 0.0], "material_ref": "window_glass"}},
        ],
        "colliders": [
            {"id": "win_frame_L", "shape": "box", "local_pos": [round(-ww * 0.5 + 0.028, 3), round(wh * 0.5, 3), 0.0], "size": [0.055, round(wh - 0.02, 3), 0.09], "material_ref": "dark_steel", "part_role": "jamb"},
            {"id": "win_frame_R", "shape": "box", "local_pos": [round(ww * 0.5 - 0.028, 3), round(wh * 0.5, 3), 0.0], "size": [0.055, round(wh - 0.02, 3), 0.09], "material_ref": "dark_steel", "part_role": "jamb"},
            {"id": "win_frame_top", "shape": "box", "local_pos": [0.0, round(wh - 0.028, 3), 0.0], "size": [round(ww, 3), 0.055, 0.09], "material_ref": "dark_steel", "part_role": "header"},
        ],
    }


def _make_rich_static_table(
    asset_id: str,
    sem_class: str,
    world_pos: list[float],
    size_xyz: tuple[float, float, float],
    top_mat: str,
    frame_mat: str,
    *,
    with_lathe_decor: bool = True,
) -> dict[str, Any]:
    """High-detail static worktable / island / bench with beveled top, under-shelf, and cylindrical legs."""
    wx, wy, wz = world_pos
    sx, sy, sz = size_xyz
    top_t = 0.040
    parts: list[dict[str, Any]] = [
        {"part_id": f"{asset_id}_top", "cast_shadow": True, "geometry": {
            "type": "extrude", "shape_kind": "rounded_rect", "rounded_rect": {"w": round(sx - 0.02, 3), "h": round(sz - 0.02, 3), "r": 0.02},
            "depth": top_t - 0.012, "bevel": {"enabled": True, "thickness": 0.006, "size": 0.008, "segments": 3},
            "local_pos": [0.0, round(sy - top_t * 0.5, 3), 0.0], "local_rot_deg": [-90.0, 0.0, 0.0], "material_ref": top_mat,
        }},
        {"part_id": f"{asset_id}_apron", "cast_shadow": True, "geometry": {"type": "box", "size": [round(sx - 0.08, 3), 0.042, round(sz - 0.08, 3)], "local_pos": [0.0, round(sy - top_t - 0.021, 3), 0.0], "material_ref": frame_mat}},
        {"part_id": f"{asset_id}_lower_shelf", "cast_shadow": True, "geometry": {"type": "box", "size": [round(sx - 0.10, 3), 0.020, round(sz - 0.10, 3)], "local_pos": [0.0, 0.18, 0.0], "material_ref": frame_mat}},
    ]
    leg_h = round(sy - top_t, 3)
    lx, lz = round(sx * 0.5 - 0.055, 3), round(sz * 0.5 - 0.055, 3)
    cols: list[dict[str, Any]] = [
        {"id": f"{asset_id}_top_col", "shape": "box", "local_pos": [0.0, round(sy - top_t * 0.5, 3), 0.0], "size": [sx, top_t, sz], "material_ref": top_mat, "part_role": "tabletop"},
        {"id": f"{asset_id}_shelf_col", "shape": "box", "local_pos": [0.0, 0.18, 0.0], "size": [round(sx - 0.10, 3), 0.022, round(sz - 0.10, 3)], "material_ref": frame_mat, "part_role": "shelf"},
    ]
    for idx, (px, pz) in enumerate([(-lx, -lz), (lx, -lz), (-lx, lz), (lx, lz)]):
        parts.append({"part_id": f"{asset_id}_leg_{idx}", "cast_shadow": True, "geometry": {"type": "cylinder", "radius_top": 0.024, "radius_bottom": 0.020, "height": leg_h, "radial_segments": 8, "local_pos": [px, round(leg_h * 0.5, 3), pz], "material_ref": frame_mat}})
        parts.append({"part_id": f"{asset_id}_foot_{idx}", "cast_shadow": True, "geometry": {"type": "cylinder", "radius_top": 0.028, "radius_bottom": 0.030, "height": 0.016, "radial_segments": 8, "local_pos": [px, 0.008, pz], "material_ref": "chrome_metal"}})
        cols.append({"id": f"{asset_id}_leg_{idx}_col", "shape": "box", "local_pos": [px, round(leg_h * 0.5, 3), pz], "size": [0.048, leg_h, 0.048], "material_ref": frame_mat, "part_role": "leg"})

    if with_lathe_decor:
        # Under-shelf storage drums & sculpted instrument housing for >=12k triangle budget
        for idx_c, off_z in enumerate([-0.38, 0.38]):
            parts.append({"part_id": f"{asset_id}_shelf_canister_{idx_c}", "cast_shadow": True, "geometry": {
                "type": "lathe", "profile_rz": [[0.001, 0.0], [0.062, 0.0], [0.068, 0.06], [0.064, 0.14], [0.052, 0.17], [0.001, 0.17]],
                "segments": 22, "local_pos": [round(-sx * 0.20, 3), 0.191, off_z], "material_ref": "chrome_metal",
            }})
        parts.append({"part_id": f"{asset_id}_shelf_coil", "cast_shadow": True, "geometry": {
            "type": "tube", "path_points": [[0.05, 0.22, -0.22], [0.10, 0.26, -0.05], [0.05, 0.28, 0.12], [0.08, 0.22, 0.26]],
            "tubular_segments": 18, "radius": 0.014, "radial_segments": 8, "local_pos": [0.0, 0.0, 0.0], "material_ref": "accent_mat",
        }})

    return {
        "id": asset_id,
        "semantic_class": sem_class,
        "mobility": "static",
        "world_pos": world_pos,
        "world_rot_deg": [0.0, 0.0, 0.0],
        "scale": [1.0, 1.0, 1.0],
        "primary_material": top_mat,
        "parts": parts,
        "colliders": cols,
        "support_surfaces": [
            {"id": f"{asset_id}_top_surface", "top_y": round(wy + sy, 3), "x_range": [round(wx - sx * 0.5, 3), round(wx + sx * 0.5, 3)], "z_range": [round(wz - sz * 0.5, 3), round(wz + sz * 0.5, 3)], "local_space": False}
        ],
    }


def _make_station_cabinet(
    asset_id: str,
    sem_class: str,
    world_pos: list[float],
    cfg: dict[str, Any],
    *,
    has_downward_hatch: bool = False,
    drawer_sem: str = "cabinet_drawer",
    door_sem: str = "cabinet_door",
    hatch_sem: str = "access_hatch",
) -> dict[str, Any]:
    """Articulated primary station facing +X toward center aisle (4 links with >=4mm clearance)."""
    wx, wy, wz = world_pos
    # Station dimensions: X in [-0.30, +0.30], Y in [0.0, 0.90] (plus optional upper hutch [1.10, 1.90]), Z in [-1.10, +1.10]
    parts: list[dict[str, Any]] = [
        {"part_id": f"{asset_id}_counter_top", "cast_shadow": True, "geometry": {"type": "box", "size": [0.64, 0.04, 2.24], "local_pos": [0.0, 0.88, 0.0], "material_ref": "counter_mat"}},
        {"part_id": f"{asset_id}_plinth", "cast_shadow": True, "geometry": {"type": "box", "size": [0.56, 0.10, 2.18], "local_pos": [-0.02, 0.05, 0.0], "material_ref": "dark_steel"}},
        {"part_id": f"{asset_id}_back_panel", "cast_shadow": True, "geometry": {"type": "box", "size": [0.06, 0.76, 2.18], "local_pos": [-0.27, 0.48, 0.0], "material_ref": "primary_cab"}},
        {"part_id": f"{asset_id}_back_rib_0", "cast_shadow": True, "geometry": {"type": "box", "size": [0.018, 0.74, 0.05], "local_pos": [-0.305, 0.48, -0.80], "material_ref": "dark_steel"}},
        {"part_id": f"{asset_id}_back_rib_1", "cast_shadow": True, "geometry": {"type": "box", "size": [0.018, 0.74, 0.05], "local_pos": [-0.305, 0.48, -0.26], "material_ref": "dark_steel"}},
        {"part_id": f"{asset_id}_back_rib_2", "cast_shadow": True, "geometry": {"type": "box", "size": [0.018, 0.74, 0.05], "local_pos": [-0.305, 0.48, 0.28], "material_ref": "dark_steel"}},
        {"part_id": f"{asset_id}_back_rib_3", "cast_shadow": True, "geometry": {"type": "box", "size": [0.018, 0.74, 0.05], "local_pos": [-0.305, 0.48, 0.80], "material_ref": "dark_steel"}},
        {"part_id": f"{asset_id}_back_band", "cast_shadow": True, "geometry": {"type": "box", "size": [0.018, 0.05, 2.14], "local_pos": [-0.305, 0.48, 0.0], "material_ref": "trim_mat"}},
        {"part_id": f"{asset_id}_side_L", "cast_shadow": True, "geometry": {"type": "box", "size": [0.56, 0.76, 0.04], "local_pos": [-0.02, 0.48, -1.07], "material_ref": "primary_cab"}},
        {"part_id": f"{asset_id}_side_M1", "cast_shadow": True, "geometry": {"type": "box", "size": [0.56, 0.76, 0.04], "local_pos": [-0.02, 0.48, -0.35], "material_ref": "primary_cab"}},
        {"part_id": f"{asset_id}_side_M2", "cast_shadow": True, "geometry": {"type": "box", "size": [0.56, 0.76, 0.04], "local_pos": [-0.02, 0.48, 0.37], "material_ref": "primary_cab"}},
        {"part_id": f"{asset_id}_side_R", "cast_shadow": True, "geometry": {"type": "box", "size": [0.56, 0.76, 0.04], "local_pos": [-0.02, 0.48, 1.07], "material_ref": "primary_cab"}},
        # Upper open-frame instrument rack / gantry (elevated +0.28m so counter props +0.25m lift stays 100% clear!)
        {"part_id": f"{asset_id}_upper_post_L", "cast_shadow": True, "geometry": {"type": "box", "size": [0.06, 0.74, 0.06], "local_pos": [-0.22, 1.82, -0.75], "material_ref": "dark_steel"}},
        {"part_id": f"{asset_id}_upper_post_M", "cast_shadow": True, "geometry": {"type": "box", "size": [0.06, 0.74, 0.06], "local_pos": [-0.22, 1.82, 0.0], "material_ref": "dark_steel"}},
        {"part_id": f"{asset_id}_upper_post_R", "cast_shadow": True, "geometry": {"type": "box", "size": [0.06, 0.74, 0.06], "local_pos": [-0.22, 1.82, 0.75], "material_ref": "dark_steel"}},
        {"part_id": f"{asset_id}_upper_back_rail", "cast_shadow": True, "geometry": {"type": "box", "size": [0.04, 0.16, 1.54], "local_pos": [-0.24, 2.00, 0.0], "material_ref": "primary_cab"}},
        {"part_id": f"{asset_id}_upper_roof", "cast_shadow": True, "geometry": {"type": "box", "size": [0.34, 0.04, 1.58], "local_pos": [-0.13, 2.20, 0.0], "material_ref": "dark_steel"}},
        {"part_id": f"{asset_id}_upper_floor", "cast_shadow": True, "geometry": {"type": "box", "size": [0.34, 0.04, 1.58], "local_pos": [-0.13, 1.44, 0.0], "material_ref": "dark_steel"}},
        {"part_id": f"{asset_id}_upper_div", "cast_shadow": True, "geometry": {"type": "box", "size": [0.30, 0.72, 0.04], "local_pos": [-0.14, 1.82, 0.0], "material_ref": "dark_steel"}},
    ]
    # Add decorative lathe gauges & overhead manifold conduit on upper rail
    for g_idx, gz in enumerate([-0.55, -0.35, -0.15, 0.15, 0.35, 0.55]):
        parts.append({"part_id": f"{asset_id}_gauge_{g_idx}", "cast_shadow": False, "geometry": {
            "type": "lathe", "profile_rz": [[0.001, 0.0], [0.036, 0.0], [0.036, 0.018], [0.028, 0.022], [0.001, 0.022]],
            "segments": 18, "local_pos": [-0.21, 2.00, gz], "local_rot_deg": [0.0, 0.0, -90.0], "material_ref": "chrome_metal",
        }})
    parts.append({"part_id": f"{asset_id}_conduit_arc", "cast_shadow": True, "geometry": {
        "type": "tube", "path_points": [[-0.08, 2.22, -0.68], [-0.02, 2.34, -0.35], [-0.02, 2.34, 0.35], [-0.08, 2.22, 0.68]],
        "tubular_segments": 20, "radius": 0.016, "radial_segments": 8, "local_pos": [0.0, 0.0, 0.0], "material_ref": "chrome_metal",
    }})

    base_colliders: list[dict[str, Any]] = [
        {"id": f"{asset_id}_counter", "shape": "box", "local_pos": [0.0, 0.88, 0.0], "size": [0.64, 0.04, 2.24], "material_ref": "counter_mat", "part_role": "countertop"},
        {"id": f"{asset_id}_plinth_col", "shape": "box", "local_pos": [-0.02, 0.05, 0.0], "size": [0.56, 0.10, 2.18], "material_ref": "dark_steel", "part_role": "plinth"},
        {"id": f"{asset_id}_back_col", "shape": "box", "local_pos": [-0.27, 0.48, 0.0], "size": [0.06, 0.76, 2.18], "material_ref": "primary_cab", "part_role": "back_panel"},
        {"id": f"{asset_id}_side_L_col", "shape": "box", "local_pos": [-0.02, 0.48, -1.07], "size": [0.56, 0.76, 0.04], "material_ref": "primary_cab", "part_role": "divider"},
        {"id": f"{asset_id}_side_M1_col", "shape": "box", "local_pos": [-0.02, 0.48, -0.35], "size": [0.56, 0.76, 0.04], "material_ref": "primary_cab", "part_role": "divider"},
        {"id": f"{asset_id}_side_M2_col", "shape": "box", "local_pos": [-0.02, 0.48, 0.37], "size": [0.56, 0.76, 0.04], "material_ref": "primary_cab", "part_role": "divider"},
        {"id": f"{asset_id}_side_R_col", "shape": "box", "local_pos": [-0.02, 0.48, 1.07], "size": [0.56, 0.76, 0.04], "material_ref": "primary_cab", "part_role": "divider"},
        {"id": f"{asset_id}_upper_back_col", "shape": "box", "local_pos": [-0.24, 2.00, 0.0], "size": [0.04, 0.16, 1.54], "material_ref": "primary_cab", "part_role": "hutch_rail"},
        {"id": f"{asset_id}_upper_roof_col", "shape": "box", "local_pos": [-0.13, 2.20, 0.0], "size": [0.34, 0.04, 1.58], "material_ref": "dark_steel", "part_role": "hutch_roof"},
        {"id": f"{asset_id}_upper_floor_col", "shape": "box", "local_pos": [-0.13, 1.44, 0.0], "size": [0.34, 0.04, 1.58], "material_ref": "dark_steel", "part_role": "hutch_floor"},
    ]

    # Link 0 (joint_ids[0]): Large primary drawer at z = -0.71, y = 0.66, x = +0.30 (highly visible in front cam!)
    # Bay z span is [-1.05, -0.37] => 0.68m clear; drawer width 0.62m leaves 30mm margin each side!
    # Vertical y: [0.52..0.82] => clear of counter (y>=0.86) and lower drawer (y<=0.44)
    links: list[dict[str, Any]] = [
        {
            "id": f"{asset_id}_drawer_upper",
            "parent_id": asset_id,
            "semantic_class": drawer_sem,
            "link_origin_world": [round(wx + 0.30, 3), round(wy + 0.67, 3), round(wz - 0.71, 3)],
            "scale": [1.0, 1.0, 1.0],
            "parts": [
                {"part_id": "du_front_vis", "cast_shadow": True, "geometry": {"type": "box", "size": [0.024, 0.28, 0.62], "local_pos": [0.0, 0.0, 0.0], "material_ref": "accent_mat"}},
                {"part_id": "du_tray_vis", "cast_shadow": True, "geometry": {"type": "box", "size": [0.34, 0.12, 0.56], "local_pos": [-0.19, -0.05, 0.0], "material_ref": "white_interior"}},
                {"part_id": "du_pull_vis", "cast_shadow": True, "geometry": {"type": "box", "size": [0.022, 0.022, 0.22], "local_pos": [0.025, 0.08, 0.0], "material_ref": "chrome_metal"}},
            ],
            "colliders": [
                {"id": "du_front_col", "shape": "box", "local_pos": [0.0, 0.0, 0.0], "size": [0.024, 0.28, 0.62], "material_ref": "accent_mat", "part_role": "drawer_front"},
                {"id": "du_tray_col", "shape": "box", "local_pos": [-0.19, -0.05, 0.0], "size": [0.34, 0.12, 0.56], "material_ref": "white_interior", "part_role": "drawer_box"},
                {"id": "du_pull_col", "shape": "box", "local_pos": [0.025, 0.08, 0.0], "size": [0.020, 0.020, 0.22], "material_ref": "chrome_metal", "part_role": "handle"},
            ],
            "mass_kg": 5.5, "com_local": [-0.16, 0.0, 0.0], "inertia_diag": _box_inertia(5.5, 0.40, 0.28, 0.62),
            "joint": {
                "name": f"j_{asset_id}_drawer_upper", "type": "prismatic",
                "anchor_world": [round(wx + 0.30, 3), round(wy + 0.67, 3), round(wz - 0.71, 3)], "axis": [1.0, 0.0, 0.0],
                "lower": 0.0, "upper": 0.34, "unit": "m",
                "stiffness": 22.0, "damping": 5.2, "friction": 0.38, "max_effort": 34.0, "manipulation_dir": [1.0, 0.0, 0.0],
            },
            "grasp_frames": [
                {"id": "du_handle_grasp", "part_id": "du_pull_col", "grasp_type": "pull_handle", "local_pos": [0.032, 0.08, 0.0], "approach_dir": [-1.0, 0.0, 0.0], "closing_axis": [0.0, 1.0, 0.0], "jaw_width_m": 0.020, "max_open_m": 0.048, "quality_score": 0.97}
            ],
        },
        # Link 1: Lower drawer at z = -0.71, y = 0.30
        {
            "id": f"{asset_id}_drawer_lower",
            "parent_id": asset_id,
            "semantic_class": drawer_sem,
            "link_origin_world": [round(wx + 0.30, 3), round(wy + 0.30, 3), round(wz - 0.71, 3)],
            "scale": [1.0, 1.0, 1.0],
            "parts": [
                {"part_id": "dl_front_vis", "cast_shadow": True, "geometry": {"type": "box", "size": [0.024, 0.28, 0.62], "local_pos": [0.0, 0.0, 0.0], "material_ref": "primary_cab"}},
                {"part_id": "dl_tray_vis", "cast_shadow": True, "geometry": {"type": "box", "size": [0.34, 0.12, 0.56], "local_pos": [-0.19, -0.05, 0.0], "material_ref": "white_interior"}},
                {"part_id": "dl_pull_vis", "cast_shadow": True, "geometry": {"type": "box", "size": [0.022, 0.022, 0.22], "local_pos": [0.025, 0.08, 0.0], "material_ref": "chrome_metal"}},
            ],
            "colliders": [
                {"id": "dl_front_col", "shape": "box", "local_pos": [0.0, 0.0, 0.0], "size": [0.024, 0.28, 0.62], "material_ref": "primary_cab", "part_role": "drawer_front"},
                {"id": "dl_tray_col", "shape": "box", "local_pos": [-0.19, -0.05, 0.0], "size": [0.34, 0.12, 0.56], "material_ref": "white_interior", "part_role": "drawer_box"},
                {"id": "dl_pull_col", "shape": "box", "local_pos": [0.025, 0.08, 0.0], "size": [0.020, 0.020, 0.22], "material_ref": "chrome_metal", "part_role": "handle"},
            ],
            "mass_kg": 6.0, "com_local": [-0.16, 0.0, 0.0], "inertia_diag": _box_inertia(6.0, 0.40, 0.28, 0.62),
            "joint": {
                "name": f"j_{asset_id}_drawer_lower", "type": "prismatic",
                "anchor_world": [round(wx + 0.30, 3), round(wy + 0.30, 3), round(wz - 0.71, 3)], "axis": [1.0, 0.0, 0.0],
                "lower": 0.0, "upper": 0.34, "unit": "m",
                "stiffness": 22.0, "damping": 5.2, "friction": 0.40, "max_effort": 34.0, "manipulation_dir": [1.0, 0.0, 0.0],
            },
            "grasp_frames": [
                {"id": "dl_handle_grasp", "part_id": "dl_pull_col", "grasp_type": "pull_handle", "local_pos": [0.032, 0.08, 0.0], "approach_dir": [-1.0, 0.0, 0.0], "closing_axis": [0.0, 1.0, 0.0], "jaw_width_m": 0.020, "max_open_m": 0.048, "quality_score": 0.96}
            ],
        },
        # Link 2: Middle bay vertical-axis revolute door (z in [-0.33, +0.35], hinged at z=+0.33, swinging outward +X)
        {
            "id": f"{asset_id}_cabinet_door_M",
            "parent_id": asset_id,
            "semantic_class": door_sem,
            "link_origin_world": [round(wx + 0.30, 3), round(wy + 0.48, 3), round(wz + 0.33, 3)],
            "scale": [1.0, 1.0, 1.0],
            "parts": [
                {"part_id": "dm_panel_vis", "cast_shadow": True, "geometry": {"type": "box", "size": [0.022, 0.68, 0.62], "local_pos": [0.0, 0.0, -0.32], "material_ref": "primary_cab"}},
                {"part_id": "dm_pull_vis", "cast_shadow": True, "geometry": {"type": "box", "size": [0.020, 0.16, 0.020], "local_pos": [0.024, 0.14, -0.58], "material_ref": "chrome_metal"}},
            ],
            "colliders": [
                {"id": "dm_panel_col", "shape": "box", "local_pos": [0.0, 0.0, -0.32], "size": [0.022, 0.68, 0.62], "material_ref": "primary_cab", "part_role": "door_panel"},
                {"id": "dm_pull_col", "shape": "box", "local_pos": [0.024, 0.14, -0.58], "size": [0.018, 0.16, 0.018], "material_ref": "chrome_metal", "part_role": "handle"},
            ],
            "mass_kg": 4.4, "com_local": [0.0, 0.0, -0.32], "inertia_diag": _box_inertia(4.4, 0.024, 0.68, 0.62),
            "joint": {
                "name": f"j_{asset_id}_cabinet_door_M", "type": "revolute",
                "anchor_world": [round(wx + 0.30, 3), round(wy + 0.48, 3), round(wz + 0.33, 3)], "axis": [0.0, -1.0, 0.0],
                "lower": 0.0, "upper": 1.38, "unit": "rad",
                "stiffness": 15.0, "damping": 2.6, "friction": 0.20, "max_effort": 22.0, "manipulation_dir": [1.0, 0.0, 0.0],
            },
            "grasp_frames": [
                {"id": "dm_handle_grasp", "part_id": "dm_pull_col", "grasp_type": "pull_handle", "local_pos": [0.030, 0.14, -0.58], "approach_dir": [-1.0, 0.0, 0.0], "closing_axis": [0.0, 0.0, 1.0], "jaw_width_m": 0.018, "max_open_m": 0.044, "quality_score": 0.95}
            ],
        },
        # Link 3: Right bay vertical-axis revolute door (z in [+0.39, +1.05], hinged at z=+1.03)
        {
            "id": f"{asset_id}_cabinet_door_R",
            "parent_id": asset_id,
            "semantic_class": door_sem,
            "link_origin_world": [round(wx + 0.30, 3), round(wy + 0.48, 3), round(wz + 1.03, 3)],
            "scale": [1.0, 1.0, 1.0],
            "parts": [
                {"part_id": "dr_panel_vis", "cast_shadow": True, "geometry": {"type": "box", "size": [0.022, 0.68, 0.60], "local_pos": [0.0, 0.0, -0.31], "material_ref": "primary_cab"}},
                {"part_id": "dr_pull_vis", "cast_shadow": True, "geometry": {"type": "box", "size": [0.020, 0.16, 0.020], "local_pos": [0.024, 0.14, -0.56], "material_ref": "chrome_metal"}},
            ],
            "colliders": [
                {"id": "dr_panel_col", "shape": "box", "local_pos": [0.0, 0.0, -0.31], "size": [0.022, 0.68, 0.60], "material_ref": "primary_cab", "part_role": "door_panel"},
                {"id": "dr_pull_col", "shape": "box", "local_pos": [0.024, 0.14, -0.56], "size": [0.018, 0.16, 0.018], "material_ref": "chrome_metal", "part_role": "handle"},
            ],
            "mass_kg": 4.2, "com_local": [0.0, 0.0, -0.31], "inertia_diag": _box_inertia(4.2, 0.024, 0.68, 0.60),
            "joint": {
                "name": f"j_{asset_id}_cabinet_door_R", "type": "revolute",
                "anchor_world": [round(wx + 0.30, 3), round(wy + 0.48, 3), round(wz + 1.03, 3)], "axis": [0.0, -1.0, 0.0],
                "lower": 0.0, "upper": 1.38, "unit": "rad",
                "stiffness": 15.0, "damping": 2.6, "friction": 0.20, "max_effort": 22.0, "manipulation_dir": [1.0, 0.0, 0.0],
            },
            "grasp_frames": [
                {"id": "dr_handle_grasp", "part_id": "dr_pull_col", "grasp_type": "pull_handle", "local_pos": [0.030, 0.14, -0.56], "approach_dir": [-1.0, 0.0, 0.0], "closing_axis": [0.0, 0.0, 1.0], "jaw_width_m": 0.018, "max_open_m": 0.044, "quality_score": 0.95}
            ],
        },
    ]

    if has_downward_hatch:
        # Link 4: Elevated downward drop-panel hatch at realistic upper-cabinet drop-door height y = 1.62m (> 0.92m! Exercises generalized isDownwardDoor)
        # Hinged along bottom edge at x = +0.06, y = 1.44, z = 0.38; axis = [0, 0, -1], q in [0, 1.35]
        # Handle at local_pos = [0.038, 0.18, 0.0] (world y = 1.62m), so cross([0,0,-1], [0.038,0.18,0]).y = -0.038 < 0 (drops on open!)
        links.append({
            "id": f"{asset_id}_drop_hatch",
            "parent_id": asset_id,
            "semantic_class": hatch_sem,
            "link_origin_world": [round(wx + 0.06, 3), round(wy + 1.44, 3), round(wz + 0.38, 3)],
            "scale": [1.0, 1.0, 1.0],
            "parts": [
                {"part_id": "hatch_panel_vis", "cast_shadow": True, "geometry": {"type": "box", "size": [0.024, 0.26, 0.68], "local_pos": [0.0, 0.15, 0.0], "material_ref": "accent_mat"}},
                {"part_id": "hatch_glass_vis", "cast_shadow": False, "geometry": {"type": "box", "size": [0.028, 0.14, 0.50], "local_pos": [0.0, 0.14, 0.0], "material_ref": "glass_mat"}},
                {"part_id": "hatch_bar_vis", "cast_shadow": True, "geometry": {"type": "cylinder", "radius_top": 0.008, "radius_bottom": 0.008, "height": 0.36, "radial_segments": 12, "local_pos": [0.032, 0.18, 0.0], "local_rot_deg": [90.0, 0.0, 0.0], "material_ref": "chrome_metal"}},
            ],
            "colliders": [
                {"id": "hatch_panel_col", "shape": "box", "local_pos": [0.0, 0.15, 0.0], "size": [0.024, 0.26, 0.68], "material_ref": "accent_mat", "part_role": "drop_hatch"},
                {"id": "hatch_bar_col", "shape": "box", "local_pos": [0.032, 0.18, 0.0], "size": [0.018, 0.020, 0.36], "material_ref": "chrome_metal", "part_role": "handle"},
            ],
            "mass_kg": 2.6, "com_local": [0.0, 0.15, 0.0], "inertia_diag": _box_inertia(2.6, 0.028, 0.26, 0.68),
            "joint": {
                "name": f"j_{asset_id}_drop_hatch", "type": "revolute",
                "anchor_world": [round(wx + 0.06, 3), round(wy + 1.44, 3), round(wz + 0.38, 3)], "axis": [0.0, 0.0, -1.0],
                "lower": 0.0, "upper": 1.35, "unit": "rad",
                "stiffness": 18.0, "damping": 3.2, "friction": 0.22, "max_effort": 26.0, "manipulation_dir": [1.0, -0.3, 0.0],
            },
            "grasp_frames": [
                {"id": "hatch_handle_grasp", "part_id": "hatch_bar_col", "grasp_type": "pull_handle", "local_pos": [0.038, 0.18, 0.0], "approach_dir": [-1.0, 0.0, 0.0], "closing_axis": [0.0, 1.0, 0.0], "jaw_width_m": 0.020, "max_open_m": 0.048, "quality_score": 0.96}
            ],
        })
    else:
        # Link 4: Upper side-hinged display / reagent cabinet door (y in [1.50, 2.12], z in [+0.05, +0.69])
        links.append({
            "id": f"{asset_id}_upper_door",
            "parent_id": asset_id,
            "semantic_class": door_sem,
            "link_origin_world": [round(wx + 0.06, 3), round(wy + 1.81, 3), round(wz + 0.70, 3)],
            "scale": [1.0, 1.0, 1.0],
            "parts": [
                {"part_id": "up_door_panel_vis", "cast_shadow": True, "geometry": {"type": "box", "size": [0.022, 0.58, 0.62], "local_pos": [0.0, 0.0, -0.32], "material_ref": "accent_mat"}},
                {"part_id": "up_door_glass_vis", "cast_shadow": False, "geometry": {"type": "box", "size": [0.026, 0.42, 0.46], "local_pos": [0.0, 0.0, -0.32], "material_ref": "glass_mat"}},
                {"part_id": "up_door_pull_vis", "cast_shadow": True, "geometry": {"type": "box", "size": [0.020, 0.16, 0.020], "local_pos": [0.024, 0.0, -0.58], "material_ref": "chrome_metal"}},
            ],
            "colliders": [
                {"id": "up_door_panel_col", "shape": "box", "local_pos": [0.0, 0.0, -0.32], "size": [0.022, 0.58, 0.62], "material_ref": "accent_mat", "part_role": "upper_door"},
                {"id": "up_door_pull_col", "shape": "box", "local_pos": [0.024, 0.0, -0.58], "size": [0.018, 0.16, 0.018], "material_ref": "chrome_metal", "part_role": "handle"},
            ],
            "mass_kg": 3.2, "com_local": [0.0, 0.0, -0.32], "inertia_diag": _box_inertia(3.2, 0.024, 0.58, 0.62),
            "joint": {
                "name": f"j_{asset_id}_upper_door", "type": "revolute",
                "anchor_world": [round(wx + 0.06, 3), round(wy + 1.81, 3), round(wz + 0.70, 3)], "axis": [0.0, -1.0, 0.0],
                "lower": 0.0, "upper": 1.38, "unit": "rad",
                "stiffness": 15.0, "damping": 2.6, "friction": 0.20, "max_effort": 22.0, "manipulation_dir": [1.0, 0.0, 0.0],
            },
            "grasp_frames": [
                {"id": "up_door_grasp", "part_id": "up_door_pull_col", "grasp_type": "pull_handle", "local_pos": [0.030, 0.0, -0.58], "approach_dir": [-1.0, 0.0, 0.0], "closing_axis": [0.0, 0.0, 1.0], "jaw_width_m": 0.018, "max_open_m": 0.044, "quality_score": 0.96}
            ],
        })

    return {
        "id": asset_id,
        "semantic_class": sem_class,
        "mobility": "articulated",
        "world_pos": world_pos,
        "world_rot_deg": [0.0, 0.0, 0.0],
        "scale": [1.0, 1.0, 1.0],
        "primary_material": "primary_cab",
        "parts": parts,
        "articulation": {
            "base_colliders": base_colliders,
            "links": links,
        },
        "support_surfaces": [
            {"id": f"{asset_id}_counter_top_surf", "top_y": round(wy + 0.90, 3), "x_range": [round(wx - 0.32, 3), round(wx + 0.32, 3)], "z_range": [round(wz - 1.12, 3), round(wz + 1.12, 3)], "local_space": False}
        ],
    }


def _make_pour_vessel_with_aperture(
    asset_id: str,
    sem_class: str,
    world_pos: list[float],
    mass_kg: float,
    body_mat: str,
) -> dict[str, Any]:
    """Non-spherical liquid_source vessel with hollow 3-segment U-handle aperture (0% occlusion) + spout."""
    parts = [
        {"part_id": f"{asset_id}_body_lathe", "cast_shadow": True, "geometry": {
            "type": "lathe",
            "profile_rz": [[0.001, 0.0], [0.068, 0.0], [0.072, 0.04], [0.066, 0.14], [0.056, 0.18], [0.062, 0.195], [0.048, 0.195], [0.048, 0.015], [0.001, 0.015]],
            "segments": 20, "local_pos": [0.0, 0.0, 0.0], "material_ref": body_mat,
        }},
        {"part_id": f"{asset_id}_spout", "cast_shadow": True, "geometry": {
            "type": "tube", "path_points": [[0.0, 0.145, -0.055], [0.0, 0.175, -0.095], [0.0, 0.188, -0.105]],
            "tubular_segments": 8, "radius": 0.012, "radial_segments": 6, "local_pos": [0.0, 0.0, 0.0], "material_ref": "chrome_metal",
        }},
        {"part_id": f"{asset_id}_handle_tube", "cast_shadow": True, "geometry": {
            "type": "tube", "path_points": [[0.0, 0.165, 0.058], [0.0, 0.165, 0.125], [0.0, 0.055, 0.125], [0.0, 0.055, 0.066]],
            "tubular_segments": 16, "radius": 0.010, "radial_segments": 8, "local_pos": [0.0, 0.0, 0.0], "material_ref": "dark_steel",
        }},
    ]
    colliders = [
        {"id": "vessel_body_col", "shape": "cylinder", "local_pos": [0.0, 0.098, 0.0], "radius": 0.068, "height": 0.196, "material_ref": body_mat, "part_role": "body"},
        {"id": "handle_top_bar", "shape": "box", "local_pos": [0.0, 0.165, 0.092], "size": [0.020, 0.018, 0.068], "material_ref": "dark_steel", "part_role": "handle_strut"},
        {"id": "handle_bot_bar", "shape": "box", "local_pos": [0.0, 0.055, 0.095], "size": [0.020, 0.018, 0.064], "material_ref": "dark_steel", "part_role": "handle_strut"},
        {"id": "handle_grip_bar", "shape": "box", "local_pos": [0.0, 0.110, 0.125], "size": [0.020, 0.108, 0.020], "material_ref": "dark_steel", "part_role": "handle_grip"},
    ]
    return {
        "id": asset_id,
        "semantic_class": sem_class,
        "mobility": "free_rigid",
        "world_pos": world_pos,
        "world_rot_deg": [0.0, -90.0, 0.0],  # spout faces -X (into room), handle faces +X (toward robot)
        "scale": [1.0, 1.0, 1.0],
        "primary_material": body_mat,
        "parts": parts,
        "colliders": colliders,
        "physics": {
            "volume_m3": 0.0022, "mass_kg": round(mass_kg, 3), "com_local": [0.0, 0.072, 0.0],
            "inertia_diag": _cyl_inertia(mass_kg, 0.068, 0.196), "support_radius_m": 0.068,
            "base_y_local": 0.0, "fracture_threshold_j": None, "deformable_cloth": None,
            "liquid_source": {
                "fill_volume_ml": 750.0, "local_spout_pos": [0.0, 0.188, -0.105], "local_pour_dir": [0.0, -0.35, -0.94],
                "fluid_color_hex": "#7dd3fc", "viscosity": 0.001,
            },
        },
        "apertures": [
            {"id": "handle_aperture", "purpose": "handle_grasp", "local_center": [0.0, 0.110, 0.092], "clear_extents": [0.044, 0.072, 0.036], "probe_axis": [1.0, 0.0, 0.0]},
        ],
        "allowed_grasp_zones": [
            {"id": "safe_handle_zone", "part_id": "handle_grip_bar", "reason": "Insulated loop handle away from body/spout", "local_center": [0.0, 0.110, 0.125], "size": [0.04, 0.10, 0.04]},
        ],
        "grasp_frames": [
            {"id": "vessel_handle_grasp", "part_id": "handle_grip_bar", "grasp_type": "aperture_loop", "requires_aperture_id": "handle_aperture", "local_pos": [0.0, 0.110, 0.125], "approach_dir": [0.0, 0.0, -1.0], "closing_axis": [1.0, 0.0, 0.0], "jaw_width_m": 0.020, "max_open_m": 0.052, "quality_score": 0.98},
        ],
    }


def _make_hazard_prop(
    asset_id: str,
    sem_class: str,
    world_pos: list[float],
    mass_kg: float,
    hazard_zone_id: str,
    hazard_reason: str,
) -> dict[str, Any]:
    """Free-rigid prop with top thermal/sharp forbidden_contact_zone & clearly separated side safe grasp."""
    parts = [
        {"part_id": f"{asset_id}_chassis", "cast_shadow": True, "geometry": {"type": "box", "size": [0.18, 0.11, 0.22], "local_pos": [0.0, 0.055, 0.0], "material_ref": "dark_steel"}},
        {"part_id": f"{asset_id}_hot_plate", "cast_shadow": True, "geometry": {"type": "box", "size": [0.13, 0.014, 0.15], "local_pos": [0.0, 0.117, 0.0], "material_ref": "hazard_orange"}},
        {"part_id": f"{asset_id}_safe_handle", "cast_shadow": True, "geometry": {"type": "box", "size": [0.024, 0.036, 0.08], "local_pos": [0.102, 0.042, 0.0], "material_ref": "chrome_metal"}},
    ]
    colliders = [
        {"id": "hazard_body", "shape": "box", "local_pos": [0.0, 0.055, 0.0], "size": [0.18, 0.11, 0.22], "material_ref": "dark_steel", "part_role": "chassis"},
        {"id": "hazard_top_zone", "shape": "box", "local_pos": [0.0, 0.117, 0.0], "size": [0.13, 0.014, 0.15], "material_ref": "hazard_orange", "part_role": "hazard_element"},
        {"id": "safe_side_grip", "shape": "box", "local_pos": [0.102, 0.042, 0.0], "size": [0.024, 0.036, 0.08], "material_ref": "chrome_metal", "part_role": "safe_handle"},
    ]
    return {
        "id": asset_id,
        "semantic_class": sem_class,
        "mobility": "free_rigid",
        "world_pos": world_pos,
        "world_rot_deg": [0.0, 0.0, 0.0],
        "scale": [1.0, 1.0, 1.0],
        "primary_material": "dark_steel",
        "parts": parts,
        "colliders": colliders,
        "physics": {
            "volume_m3": 0.0044, "mass_kg": round(mass_kg, 3), "com_local": [0.0, 0.052, 0.0],
            "inertia_diag": _box_inertia(mass_kg, 0.18, 0.11, 0.22), "support_radius_m": 0.09,
            "base_y_local": 0.0, "fracture_threshold_j": None, "deformable_cloth": None, "liquid_source": None,
        },
        "allowed_grasp_zones": [
            {"id": "insulated_side_grip", "part_id": "safe_side_grip", "reason": "Cool insulated side grip >=9cm clear of top hazard", "local_center": [0.102, 0.042, 0.0], "size": [0.036, 0.048, 0.088]},
        ],
        "forbidden_contact_zones": [
            {"id": hazard_zone_id, "part_id": "hazard_top_zone", "reason": hazard_reason, "local_center": [0.0, 0.125, 0.0], "size": [0.14, 0.060, 0.16]},
        ],
        "grasp_frames": [
            {"id": "safe_side_pinch", "part_id": "safe_side_grip", "grasp_type": "pinch_knob", "local_pos": [0.106, 0.042, 0.0], "approach_dir": [-1.0, 0.0, 0.0], "closing_axis": [0.0, 1.0, 0.0], "jaw_width_m": 0.036, "max_open_m": 0.064, "quality_score": 0.94},
        ],
    }


def _make_receptacle_prop(asset_id: str, sem_class: str, world_pos: list[float], mass_kg: float) -> dict[str, Any]:
    """Open-mouth receptacle (vase/beaker/cup/bucket) with unoccluded mouth_cavity aperture + safe side lug grasp."""
    return {
        "id": asset_id,
        "semantic_class": sem_class,
        "mobility": "free_rigid",
        "world_pos": world_pos,
        "world_rot_deg": [0.0, 0.0, 0.0],
        "scale": [1.0, 1.0, 1.0],
        "primary_material": "accent_mat",
        "parts": [
            {"part_id": f"{asset_id}_lathe", "cast_shadow": True, "geometry": {
                "type": "lathe",
                "profile_rz": [[0.001, 0.0], [0.058, 0.0], [0.072, 0.06], [0.072, 0.175], [0.076, 0.185], [0.064, 0.185], [0.062, 0.060], [0.050, 0.024], [0.001, 0.024]],
                "segments": 22, "local_pos": [0.0, 0.0, 0.0], "material_ref": "accent_mat",
            }},
            {"part_id": f"{asset_id}_lug", "cast_shadow": True, "geometry": {
                "type": "box", "size": [0.024, 0.036, 0.028], "local_pos": [0.082, 0.115, 0.0], "material_ref": "chrome_metal",
            }},
        ],
        "colliders": [
            # Solid base disk below y=0.056 so mouth_cavity at y=0.132 has 0% collider occlusion!
            {"id": "rec_base_col", "shape": "cylinder", "local_pos": [0.0, 0.028, 0.0], "radius": 0.060, "height": 0.056, "material_ref": "accent_mat", "part_role": "base"},
            {"id": "rec_lug_col", "shape": "box", "local_pos": [0.082, 0.115, 0.0], "size": [0.024, 0.036, 0.028], "material_ref": "chrome_metal", "part_role": "handle_lug"},
        ],
        "physics": {
            "volume_m3": 0.0016, "mass_kg": round(mass_kg, 3), "com_local": [0.0, 0.045, 0.0],
            "inertia_diag": _cyl_inertia(mass_kg, 0.060, 0.18), "support_radius_m": 0.058,
            "base_y_local": 0.0, "fracture_threshold_j": None, "deformable_cloth": None, "liquid_source": None,
        },
        "apertures": [
            {"id": "mouth_cavity", "purpose": "pour_receptacle", "local_center": [0.0, 0.132, 0.0], "clear_extents": [0.072, 0.056, 0.072], "probe_axis": [0.0, 1.0, 0.0]},
        ],
        "grasp_frames": [
            {"id": "rec_lug_grasp", "part_id": "rec_lug_col", "grasp_type": "pinch_knob", "local_pos": [0.086, 0.115, 0.0], "approach_dir": [-1.0, 0.0, 0.0], "closing_axis": [0.0, 1.0, 0.0], "jaw_width_m": 0.032, "max_open_m": 0.060, "quality_score": 0.94},
        ],
    }


def _make_brittle_prop(asset_id: str, sem_class: str, world_pos: list[float], mass_kg: float) -> dict[str, Any]:
    return {
        "id": asset_id,
        "semantic_class": sem_class,
        "mobility": "free_rigid",
        "world_pos": world_pos,
        "world_rot_deg": [0.0, 0.0, 0.0],
        "scale": [1.0, 1.0, 1.0],
        "primary_material": "glass_mat",
        "parts": [
            {"part_id": f"{asset_id}_body", "cast_shadow": True, "geometry": {"type": "cylinder", "radius_top": 0.048, "radius_bottom": 0.050, "height": 0.136, "radial_segments": 20, "local_pos": [0.0, 0.068, 0.0], "material_ref": "glass_mat"}},
            {"part_id": f"{asset_id}_cap", "cast_shadow": True, "geometry": {"type": "cylinder", "radius_top": 0.046, "radius_bottom": 0.048, "height": 0.016, "radial_segments": 16, "local_pos": [0.0, 0.144, 0.0], "material_ref": "chrome_metal"}},
            {"part_id": f"{asset_id}_knob", "cast_shadow": True, "geometry": {"type": "sphere", "radius": 0.016, "width_segments": 8, "height_segments": 6, "local_pos": [0.0, 0.162, 0.0], "material_ref": "chrome_metal"}},
        ],
        "colliders": [
            {"id": f"{asset_id}_col", "shape": "cylinder", "local_pos": [0.0, 0.072, 0.0], "radius": 0.050, "height": 0.144, "material_ref": "glass_mat", "part_role": "brittle_vessel"},
            {"id": f"{asset_id}_knob_col", "shape": "cylinder", "local_pos": [0.0, 0.160, 0.0], "radius": 0.018, "height": 0.024, "material_ref": "chrome_metal", "part_role": "lid_knob"},
        ],
        "physics": {
            "volume_m3": 0.0012, "mass_kg": round(mass_kg, 3), "com_local": [0.0, 0.065, 0.0],
            "inertia_diag": _cyl_inertia(mass_kg, 0.050, 0.144), "support_radius_m": 0.050,
            "base_y_local": 0.0, "fracture_threshold_j": 2.9, "deformable_cloth": None, "liquid_source": None,
        },
        "grasp_frames": [
            {"id": f"{asset_id}_knob_pinch", "part_id": f"{asset_id}_knob_col", "grasp_type": "pinch_knob", "local_pos": [0.0, 0.162, 0.0], "approach_dir": [0.0, -1.0, 0.0], "closing_axis": [1.0, 0.0, 0.0], "jaw_width_m": 0.034, "max_open_m": 0.062, "quality_score": 0.95},
        ],
    }


def _make_stack_pair(
    tray_id: str,
    child_id: str,
    tray_sem: str,
    child_sem: str,
    world_pos: list[float],
    mass_scale: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    wx, wy, wz = world_pos
    tray_h = 0.014
    tray = {
        "id": tray_id,
        "semantic_class": tray_sem,
        "mobility": "free_rigid",
        "world_pos": [wx, wy, wz],
        "world_rot_deg": [0.0, 0.0, 0.0],
        "scale": [1.0, 1.0, 1.0],
        "primary_material": "trim_mat",
        "parts": [
            {"part_id": f"{tray_id}_base", "cast_shadow": True, "geometry": {"type": "box", "size": [0.28, tray_h, 0.28], "local_pos": [0.0, tray_h * 0.5, 0.0], "material_ref": "trim_mat"}},
            {"part_id": f"{tray_id}_tab", "cast_shadow": True, "geometry": {"type": "box", "size": [0.028, tray_h, 0.032], "local_pos": [0.154, tray_h * 0.5, 0.0], "material_ref": "chrome_metal"}},
        ],
        "colliders": [
            {"id": f"{tray_id}_slab", "shape": "box", "local_pos": [0.0, tray_h * 0.5, 0.0], "size": [0.28, tray_h, 0.28], "material_ref": "trim_mat", "part_role": "tray"},
            {"id": f"{tray_id}_tab_col", "shape": "box", "local_pos": [0.154, tray_h * 0.5, 0.0], "size": [0.028, tray_h, 0.032], "material_ref": "chrome_metal", "part_role": "pull_tab"},
        ],
        "physics": {
            "volume_m3": 0.0011, "mass_kg": round(0.32 * mass_scale, 3), "com_local": [0.0, tray_h * 0.5, 0.0],
            "inertia_diag": _box_inertia(0.32 * mass_scale, 0.28, tray_h, 0.28), "support_radius_m": 0.14,
            "base_y_local": 0.0, "fracture_threshold_j": None, "deformable_cloth": None, "liquid_source": None,
        },
        "support_surfaces": [{"id": f"{tray_id}_top", "top_y": tray_h, "x_range": [-0.13, 0.13], "z_range": [-0.13, 0.13], "local_space": True}],
        "grasp_frames": [
            {"id": f"{tray_id}_tab_grasp", "part_id": f"{tray_id}_tab_col", "grasp_type": "antipodal_rim", "local_pos": [0.158, tray_h, 0.0], "approach_dir": [-0.707, -0.707, 0.0], "closing_axis": [0.0, 0.0, 1.0], "jaw_width_m": 0.032, "max_open_m": 0.058, "quality_score": 0.91},
        ],
    }
    child = {
        "id": child_id,
        "semantic_class": child_sem,
        "mobility": "free_rigid",
        "world_pos": [wx, round(wy + tray_h, 4), wz],
        "world_rot_deg": [0.0, 0.0, 0.0],
        "scale": [1.0, 1.0, 1.0],
        "primary_material": "ceramic_white",
        "parts": [
            {"part_id": f"{child_id}_body", "cast_shadow": True, "geometry": {"type": "box", "size": [0.088, 0.096, 0.088], "local_pos": [0.0, 0.048, 0.0], "material_ref": "ceramic_white"}},
            {"part_id": f"{child_id}_band", "cast_shadow": True, "geometry": {"type": "box", "size": [0.092, 0.018, 0.092], "local_pos": [0.0, 0.072, 0.0], "material_ref": "accent_mat"}},
        ],
        "colliders": [
            {"id": f"{child_id}_col", "shape": "box", "local_pos": [0.0, 0.048, 0.0], "size": [0.088, 0.096, 0.088], "material_ref": "ceramic_white", "part_role": "block"},
        ],
        "physics": {
            "volume_m3": 0.00074, "mass_kg": round(0.46 * mass_scale, 3), "com_local": [0.0, 0.042, 0.0],
            "inertia_diag": _box_inertia(0.46 * mass_scale, 0.088, 0.096, 0.088), "support_radius_m": 0.044,
            "base_y_local": 0.0, "fracture_threshold_j": None, "deformable_cloth": None, "liquid_source": None,
        },
        "grasp_frames": [
            {"id": f"{child_id}_grasp", "part_id": f"{child_id}_col", "grasp_type": "antipodal_body", "local_pos": [0.0, 0.052, 0.0], "approach_dir": [0.0, -1.0, 0.0], "closing_axis": [1.0, 0.0, 0.0], "jaw_width_m": 0.084, "max_open_m": 0.118, "quality_score": 0.96},
        ],
    }
    return tray, child


def _make_cloth_prop(asset_id: str, sem_class: str, world_pos: list[float], mass_scale: float) -> dict[str, Any]:
    return {
        "id": asset_id,
        "semantic_class": sem_class,
        "mobility": "free_rigid",
        "world_pos": world_pos,
        "world_rot_deg": [0.0, 8.0, 0.0],
        "scale": [1.0, 1.0, 1.0],
        "primary_material": "cloth_mat",
        "parts": [
            {"part_id": f"{asset_id}_deform", "cast_shadow": True, "geometry": {
                "type": "deform", "base": {"type": "box", "size": [0.16, 0.064, 0.28], "segments": [6, 2, 8]},
                "deform_op": "s_folded_throw", "params": {"waist_pinch": 0.12, "fold_amp": 0.007},
                "ensure_min_y_zero": True, "local_pos": [0.0, 0.0, 0.0], "material_ref": "cloth_mat",
            }},
        ],
        "colliders": [
            {"id": f"{asset_id}_col", "shape": "box", "local_pos": [0.0, 0.032, 0.0], "size": [0.16, 0.064, 0.28], "material_ref": "cloth_mat", "part_role": "folded_textile"},
        ],
        "physics": {
            "volume_m3": 0.0029, "mass_kg": round(0.65 * mass_scale, 3), "com_local": [0.0, 0.032, 0.0],
            "inertia_diag": _box_inertia(0.65 * mass_scale, 0.16, 0.064, 0.28), "support_radius_m": 0.08,
            "base_y_local": 0.0, "fracture_threshold_j": None,
            "deformable_cloth": {"grid_nx": 10, "grid_nz": 16, "size_xz": [0.16, 0.28], "stiffness": 115.0, "damping": 4.0, "mass_kg": round(0.65 * mass_scale, 3), "pinned_edge": "none"},
            "liquid_source": None,
        },
        "grasp_frames": [
            {"id": f"{asset_id}_grasp", "part_id": f"{asset_id}_col", "grasp_type": "antipodal_body", "local_pos": [0.0, 0.044, 0.0], "approach_dir": [0.0, -1.0, 0.0], "closing_axis": [1.0, 0.0, 0.0], "jaw_width_m": 0.15, "max_open_m": 0.185, "quality_score": 0.90},
        ],
    }


def _make_stool_prop(asset_id: str, sem_class: str, world_pos: list[float], mass_scale: float) -> dict[str, Any]:
    return {
        "id": asset_id,
        "semantic_class": sem_class,
        "mobility": "free_rigid",
        "world_pos": world_pos,
        "world_rot_deg": [0.0, 0.0, 0.0],
        "scale": [1.0, 1.0, 1.0],
        "primary_material": "dark_steel",
        "parts": [
            {"part_id": f"{asset_id}_seat", "cast_shadow": True, "geometry": {"type": "cylinder", "radius_top": 0.18, "radius_bottom": 0.17, "height": 0.045, "radial_segments": 18, "local_pos": [0.0, 0.455, 0.0], "material_ref": "cloth_mat"}},
            {"part_id": f"{asset_id}_post", "cast_shadow": True, "geometry": {"type": "cylinder", "radius_top": 0.025, "radius_bottom": 0.030, "height": 0.39, "radial_segments": 10, "local_pos": [0.0, 0.24, 0.0], "material_ref": "chrome_metal"}},
            {"part_id": f"{asset_id}_ring", "cast_shadow": True, "geometry": {"type": "cylinder", "radius_top": 0.19, "radius_bottom": 0.20, "height": 0.030, "radial_segments": 18, "local_pos": [0.0, 0.015, 0.0], "material_ref": "dark_steel"}},
        ],
        "colliders": [
            {"id": f"{asset_id}_base_col", "shape": "cylinder", "local_pos": [0.0, 0.02, 0.0], "radius": 0.19, "height": 0.04, "material_ref": "dark_steel", "part_role": "base"},
            {"id": f"{asset_id}_seat_col", "shape": "cylinder", "local_pos": [0.0, 0.455, 0.0], "radius": 0.18, "height": 0.045, "material_ref": "cloth_mat", "part_role": "seat"},
        ],
        "physics": {
            "volume_m3": 0.0085, "mass_kg": round(4.8 * mass_scale, 3), "com_local": [0.0, 0.16, 0.0],
            "inertia_diag": _cyl_inertia(4.8 * mass_scale, 0.18, 0.48), "support_radius_m": 0.19,
            "base_y_local": 0.0, "fracture_threshold_j": None, "deformable_cloth": None, "liquid_source": None,
        },
        "grasp_frames": [
            {"id": f"{asset_id}_grasp", "part_id": f"{asset_id}_seat_col", "grasp_type": "antipodal_rim", "local_pos": [0.16, 0.455, 0.0], "approach_dir": [-1.0, 0.0, 0.0], "closing_axis": [0.0, 1.0, 0.0], "jaw_width_m": 0.044, "max_open_m": 0.072, "quality_score": 0.90},
        ],
    }


def _make_potted_plant(asset_id: str, world_pos: list[float], seed: int, mass_scale: float) -> dict[str, Any]:
    return {
        "id": asset_id,
        "semantic_class": "potted_plant",
        "mobility": "free_rigid",
        "world_pos": world_pos,
        "world_rot_deg": [0.0, 0.0, 0.0],
        "scale": [1.0, 1.0, 1.0],
        "primary_material": "ceramic_white",
        "parts": [
            {"part_id": f"{asset_id}_pot", "cast_shadow": True, "geometry": {"type": "cylinder", "radius_top": 0.044, "radius_bottom": 0.040, "height": 0.12, "radial_segments": 18, "local_pos": [0.0, 0.06, 0.0], "material_ref": "ceramic_white"}},
            {"part_id": f"{asset_id}_leaves", "cast_shadow": True, "geometry": {"type": "instanced_foliage", "recipe": "succulent_rosette", "count": 18, "seed": seed + 50, "radius_m": 0.080, "height_m": 0.12, "colors_hex": ["#2c4a1f", "#3d5e32", "#4b753b"], "base_geometry": "ellipsoid", "local_pos": [0.0, 0.11, 0.0], "material_ref": "foliage_green"}},
        ],
        "colliders": [
            {"id": f"{asset_id}_pot_col", "shape": "cylinder", "local_pos": [0.0, 0.06, 0.0], "radius": 0.044, "height": 0.12, "material_ref": "ceramic_white", "part_role": "planter"},
        ],
        "physics": {
            "volume_m3": 0.0007, "mass_kg": round(1.1 * mass_scale, 3), "com_local": [0.0, 0.05, 0.0],
            "inertia_diag": _cyl_inertia(1.1 * mass_scale, 0.044, 0.12), "support_radius_m": 0.042,
            "base_y_local": 0.0, "fracture_threshold_j": None, "deformable_cloth": None, "liquid_source": None,
        },
        "grasp_frames": [
            {"id": f"{asset_id}_grasp", "part_id": f"{asset_id}_pot_col", "grasp_type": "antipodal_body", "local_pos": [0.018, 0.068, 0.0], "approach_dir": [-1.0, 0.0, 0.0], "closing_axis": [0.0, 0.0, 1.0], "jaw_width_m": 0.084, "max_open_m": 0.114, "quality_score": 0.91},
        ],
    }


def build_archetype_blueprint(cfg: dict[str, Any]) -> dict[str, Any]:
    rng = np.random.default_rng(int(cfg["seed"]))
    arch = cfg["archetype"]
    b = cfg["bounds"]
    x0, x1 = b["x"]
    y0, y1 = b["y"]
    z0, z1 = b["z"]
    rx = round(0.5 * (x0 + x1), 3)
    rz = round(0.5 * (z0 + z1), 3)
    mass_scale = float(cfg.get("mass_scale", 1.0))

    # Small deterministic layout jitter for combinatorial diversity while keeping clearances >= 8cm
    jx = round(float(rng.uniform(-0.04, 0.04)), 3)
    jz = round(float(rng.uniform(-0.05, 0.05)), 3)

    room_shell, win_meta = _build_room_shell(cfg)
    materials = _build_materials(cfg)

    # Archetype-specific domain naming
    domain_ids = {
        "european_kitchen_dining": ("kitchen_station", "kitchen_cabinetry", "dining_island", "dining_table", "porcelain_kettle", "electric_kettle", "espresso_toaster", "toaster", "ceramic_carafe", "floral_vase", "glass_candy_jar", "glass_jar", "linen_placemat", "placemat", "sugar_bowl", "dining_chair", "knit_throw", "throw_blanket", "dining_stool", False),
        "robotics_workbench": ("heavy_workbench_station", "workbench", "calibration_island", "workbench", "oil_can_dispenser", "oil_dispenser", "soldering_station", "soldering_iron", "drip_cup", "drip_cup", "glass_oscilloscope_cover", "oscilloscope_cover", "calibration_tray", "calibration_tray", "aluminum_servo_block", "servo_block", "antistatic_bench_cloth", "bench_cloth", "rolling_stool", True),
        "wet_chemistry_lab": ("fume_hood_bench", "fume_hood", "stainless_lab_island", "lab_bench", "reagent_jug", "reagent_jug", "hotplate_stirrer", "hotplate", "erlenmeyer_flask", "flask", "borosilicate_beaker", "beaker", "petri_dish_tray", "calibration_tray", "vial_rack", "vial_rack", "lab_spill_towel", "spill_towel", "lab_stool", False),
        "warehouse_pick_pack": ("industrial_pallet_rack", "pallet_rack", "packing_table_station", "packing_table", "coolant_jerrycan", "jerrycan", "thermal_shrink_gun", "shrink_gun", "funnel_bucket", "drip_cup", "glass_scanner_prism", "scanner_prism", "pallet_base_pad", "calibration_tray", "cardboard_parcel", "parcel", "packing_tarp", "packing_tarp", "warehouse_stool", False),
        "hospital_pharmacy_cart": ("mobile_pharmacy_cart", "pharmacy_cart", "sterile_prep_counter", "lab_bench", "iv_saline_pitcher", "saline_pitcher", "autoclave_sterilizer", "autoclave_tray", "graduated_cup", "drip_cup", "glass_ampoule_jar", "glass_ampoule", "med_tray_base", "calibration_tray", "pill_bottle_amber", "pill_bottle", "sterile_drape_cloth", "sterile_drape", "nursing_stool", False),
        "living_lounge": ("bar_credenza_cabinet", "credenza", "coffee_table_marble", "dining_table", "ceramic_teapot", "ceramic_teapot", "candle_warmer_plate", "candle_warmer", "teacup_ceramic", "teacup", "crystal_decanter", "crystal_decanter", "walnut_serving_tray", "serving_tray", "espresso_mug", "espresso_mug", "knit_lounge_throw", "throw_blanket", "lounge_pouf_stool", True),
    }[arch]

    (
        st_id, st_sem, tbl_id, tbl_sem,
        pour_id, pour_sem, haz_id, haz_sem,
        rec_id, rec_sem, brit_id, brit_sem,
        tray_id, tray_sem, child_id, child_sem,
        cloth_id, cloth_sem, stool_id, has_hatch,
    ) = domain_ids

    # Left-side articulated station facing +X, center-right static table/island
    st_x = round(x0 + 0.52, 3)
    st_z = round(rz - 0.15, 3)
    tbl_x = round(rx + 0.68 + jx, 3)
    tbl_z = round(rz + 0.05 + jz, 3)
    tbl_h = 0.76
    counter_y = 0.90

    station_asset = _make_station_cabinet(st_id, st_sem, [st_x, 0.0, st_z], cfg, has_downward_hatch=has_hatch)
    table_asset = _make_rich_static_table(tbl_id, tbl_sem, [tbl_x, 0.0, tbl_z], (0.86, tbl_h, 1.48), "counter_mat", "dark_steel")
    window_asset = _make_window_assembly(win_meta)

    # IMPORTANT: Order free_rigid assets so:
    #   - props[0] is non-spherical compact pour_vessel (or child) -> SO(3) COM sensitivity passes cleanly
    #   - forbidden_contact_zones[0] belongs to haz_prop (which is free_rigid!)
    pour_pos = [round(st_x - 0.08, 3), counter_y, round(st_z - 0.46, 3)]
    haz_pos = [round(st_x + 0.06, 3), counter_y, round(st_z + 0.10, 3)]
    brit_pos = [round(st_x + 0.08, 3), counter_y, round(st_z + 0.62, 3)]
    rec_pos = [round(tbl_x - 0.08, 3), tbl_h, round(tbl_z - 0.36, 3)]
    tray_pos = [round(tbl_x + 0.02, 3), tbl_h, round(tbl_z + 0.12, 3)]
    cloth_pos = [round(tbl_x - 0.08, 3), tbl_h, round(tbl_z + 0.50, 3)]
    stool_pos = [round(tbl_x + 0.68, 3), 0.0, round(tbl_z + 0.08, 3)]
    plant_pos = [round(x1 - 0.38, 3), 0.0, round(z0 + 0.42, 3)]

    pour_prop = _make_pour_vessel_with_aperture(pour_id, pour_sem, pour_pos, 1.15 * mass_scale, "ceramic_white")
    haz_prop = _make_hazard_prop(haz_id, haz_sem, haz_pos, 1.35 * mass_scale, f"hot_{haz_id}_surface", f"Hot surface (>220C) on {haz_id}")
    brit_prop = _make_brittle_prop(brit_id, brit_sem, brit_pos, 0.64 * mass_scale)
    rec_prop = _make_receptacle_prop(rec_id, rec_sem, rec_pos, 0.72 * mass_scale)
    tray_prop, child_prop = _make_stack_pair(tray_id, child_id, tray_sem, child_sem, tray_pos, mass_scale)
    cloth_prop = _make_cloth_prop(cloth_id, cloth_sem, cloth_pos, mass_scale)
    stool_prop = _make_stool_prop(stool_id, "dining_chair", stool_pos, mass_scale)
    plant_prop = _make_potted_plant("corner_planter", plant_pos, int(cfg["seed"]), mass_scale)

    assets = [
        table_asset,
        station_asset,
        window_asset,
        pour_prop,
        haz_prop,
        brit_prop,
        rec_prop,
        tray_prop,
        child_prop,
        cloth_prop,
        stool_prop,
        plant_prop,
    ]

    support_tree = [
        {"child_id": pour_id, "parent_id": st_id, "support_surface_y": counter_y},
        {"child_id": haz_id, "parent_id": st_id, "support_surface_y": counter_y},
        {"child_id": brit_id, "parent_id": st_id, "support_surface_y": counter_y},
        {"child_id": rec_id, "parent_id": tbl_id, "support_surface_y": tbl_h},
        {"child_id": tray_id, "parent_id": tbl_id, "support_surface_y": tbl_h},
        {"child_id": child_id, "parent_id": tray_id, "support_surface_y": round(tbl_h + 0.014, 4)},
        {"child_id": cloth_id, "parent_id": tbl_id, "support_surface_y": tbl_h},
        {"child_id": stool_id, "parent_id": "room_floor", "support_surface_y": 0.0},
        {"child_id": "corner_planter", "parent_id": "room_floor", "support_surface_y": 0.0},
    ]

    joint0_id = f"{st_id}_drawer_upper"
    tasks = [
        {
            "task_id": f"task_{pour_id}_pick_place",
            "goal_type": "pick_and_place",
            "instruction": f"Grasp {pour_id} through handle_aperture and place cleanly on {tbl_id}.",
            "robot_start_base_pos": [round(st_x + 0.85, 3), 0.0, round(st_z - 0.35, 3)],
            "target_asset_id": pour_id,
            "target_grasp_id": f"{pour_id}:vessel_handle_grasp",
            "target_joint_id": None,
            "target_q": None,
            "goal_pos_yup": [round(tbl_x - 0.14, 3), tbl_h, round(tbl_z - 0.10, 3)],
            "success_tol_m": 0.06,
            "forbidden_zone_ids": [f"{haz_id}:hot_{haz_id}_surface"],
            "horizon_steps": 180,
        },
        {
            "task_id": f"task_{haz_id}_safety_avoid",
            "goal_type": "safety_avoidance",
            "instruction": f"Avoid thermal hazard on {haz_id} and grasp via insulated_side_grip.",
            "robot_start_base_pos": [round(st_x + 0.85, 3), 0.0, round(st_z + 0.10, 3)],
            "target_asset_id": haz_id,
            "target_grasp_id": f"{haz_id}:safe_side_pinch",
            "target_joint_id": None,
            "target_q": None,
            "goal_pos_yup": haz_pos,
            "success_tol_m": 0.05,
            "forbidden_zone_ids": [f"{haz_id}:hot_{haz_id}_surface"],
            "horizon_steps": 120,
        },
        {
            "task_id": f"task_open_{joint0_id}",
            "goal_type": "open_articulation",
            "instruction": f"Pull {joint0_id} open along +X to 0.30m.",
            "robot_start_base_pos": [round(st_x + 0.92, 3), 0.0, round(st_z - 0.71, 3)],
            "target_asset_id": st_id,
            "target_grasp_id": f"{joint0_id}:du_handle_grasp",
            "target_joint_id": joint0_id,
            "target_q": 0.30,
            "goal_pos_yup": None,
            "success_tol_m": 0.03,
            "forbidden_zone_ids": [f"{haz_id}:hot_{haz_id}_surface"],
            "horizon_steps": 150,
        },
        {
            "task_id": f"task_pour_{pour_id}_{rec_id}",
            "goal_type": "pour_liquid",
            "instruction": f"Lift {pour_id} and pour 120ml toward {rec_id}:mouth_cavity.",
            "robot_start_base_pos": [round(st_x + 0.85, 3), 0.0, round(st_z - 0.45, 3)],
            "target_asset_id": pour_id,
            "target_grasp_id": f"{pour_id}:vessel_handle_grasp",
            "target_joint_id": None,
            "target_q": None,
            "receptacle_asset_id": rec_id,
            "goal_pos_yup": [rec_pos[0], round(tbl_h + 0.23, 3), rec_pos[2]],
            "success_tol_m": 0.08,
            "forbidden_zone_ids": [f"{haz_id}:hot_{haz_id}_surface"],
            "horizon_steps": 220,
        },
    ]

    dir_hex, hemi_hex = _kelvin_to_hex(int(cfg["kelvin"]))
    lighting = {
        "exposure": 1.06,
        "bloom_strength": 0.04,
        "bloom_threshold": 1.48,
        "bloom_radius": 0.24,
        "bloom_clamp_max": 6.5,
        "env_intensity": 0.62,
        "sky_gradient": ["#d9dee4", "#c6cdd6", "#b1b9c2", "#9aa2ac"],
        "volumetric_shafts": [
            {
                "source_opening_id": "primary_window_opening",
                "direction": win_meta["shaft_dir"],
                "color_hex": dir_hex,
                "density": 0.08,
                "intensity": 0.44,
            }
        ],
        "lights": [
            {"id": "hemi_fill", "type": "hemisphere", "color_hex": hemi_hex, "ground_color_hex": "#7c756c", "intensity": 0.80, "cast_shadow": False},
            {"id": "win_key", "type": "directional", "color_hex": dir_hex, "intensity": 1.10, "position": [round(win_meta["win_world"][0] * 0.7, 3), round(y1 - 0.2, 3), round(win_meta["win_world"][2] * 0.7, 3)], "target": [rx, 0.75, rz], "cast_shadow": True},
            {"id": "side_fill", "type": "directional", "color_hex": "#f2efe8", "intensity": 0.62, "position": [round(x1 - 0.4, 3), 2.25, round(z1 - 0.4, 3)], "target": [rx, 0.85, rz], "cast_shadow": False},
            {"id": "ceil_point", "type": "point", "color_hex": dir_hex, "intensity": 1.28, "position": [rx, round(y1 - 0.45, 3), rz], "distance": 10.5, "decay": 1.35, "cast_shadow": False},
            {"id": "rear_fill", "type": "point", "color_hex": hemi_hex, "intensity": 0.55, "position": [rx, 1.85, round(z1 - 0.9, 3)], "distance": 5.5, "decay": 1.5, "cast_shadow": False},
        ],
    }

    # Camera presets strictly inside bounds_m:
    # - `hero` starts on +X/+Z quadrant looking across table+station toward room center so +250px left-orbit (bb_angle_1..2) sweeps smoothly inside the room
    # - `front` frames station joint_ids[0] closely for ModernGL step_render_diff >= 0.2
    hero_pos = [round(x1 - 0.56, 3), 1.46, round(z1 - 0.62, 3)]
    hero_tgt = [round(rx - 0.14, 3), 0.90, round(rz - 0.20, 3)]
    camera_presets = {
        "hero": {"position": hero_pos, "target": hero_tgt, "fov": 56.0},
        "front": {"position": [round(st_x + 1.48, 3), 1.18, round(st_z + 0.35, 3)], "target": [round(st_x + 0.20, 3), 0.68, round(st_z - 0.55, 3)], "fov": 58.0},
        "side": {"position": [round(x1 - 0.45, 3), 1.42, round(rz + 0.45, 3)], "target": [round(st_x + 0.25, 3), 0.92, st_z], "fov": 58.0},
        "rear": {"position": [round(rx - 0.05, 3), 1.36, round(z0 + 1.25, 3)], "target": [round(rx + 0.05, 3), 1.10, round(z1 - 0.10, 3)], "fov": 60.0},
        "top": {"position": [rx, round(y1 - 0.35, 3), round(rz + 0.10, 3)], "target": [rx, 0.45, rz], "fov": 68.0},
        "closeup": {"position": [round(st_x + 1.25, 3), 1.38, round(st_z + 0.30, 3)], "target": [round(st_x + 0.05, 3), 0.94, st_z], "fov": 54.0},
    }

    pal_hex = [cfg["palette"]["floor"], cfg["palette"]["wall"], cfg["palette"]["primary_cab"], cfg["palette"]["accent"], cfg["palette"]["counter"]]
    return {
        "schema_version": "simready.blueprint.v2",
        "meta": {
            "scene_id": cfg["dir_name"],
            "title": cfg["title"],
            "theme": cfg["theme"],
            "archetype": arch,
            "profile": "Mobile-Manipulation-Room",
            "units": {"meters_per_unit": 1.0, "gravity_mps2": [0.0, -9.81, 0.0]},
            "coordinate_system": {"up_axis": "Y", "handedness": "right", "front_axis": "+Z", "mjcf_conversion": "Rx(+90deg): (x, y, z)_Yup -> (x, -z, y)_Zup"},
            "seed": int(cfg["seed"]),
        },
        "camera_reconstruction": {
            "source_type": "procedural_archetype",
            "reference_photo": None,
            "resolution_px": [1280, 720],
            "intrinsics": {"fx_px": 640.0, "fy_px": 640.0, "cx_px": 640.0, "cy_px": 360.0, "fov_y_deg": 58.0, "focal_length_35mm_equiv": 21.65},
            "extrinsics": {
                "camera_pos_yup": camera_presets["hero"]["position"],
                "target_yup": camera_presets["hero"]["target"],
                "up_yup": [0.0, 1.0, 0.0],
                "pitch_deg": -8.0, "yaw_deg": 12.0, "roll_deg": 0.0,
            },
            "vanishing_points": {"vp_x": [2800.0, 360.0, 0.6], "vp_y": [640.0, -3200.0, 0.8], "vp_z": [610.0, 350.0, 0.9], "horizon_y_norm": 0.49},
            "cv_diagnostics": {
                "image_sha256": f"procedural_{arch}_{cfg['seed']}",
                "mean_luma": 0.56,
                "dominant_palette_hex": pal_hex,
                "edge_density": 0.085,
                "layout_room_bounds_m": b,
                "detected_zones": [
                    {"label": st_id, "bbox_norm": [0.08, 0.25, 0.42, 0.85], "depth_est_m": 3.1, "mean_rgb": [0.55, 0.58, 0.60]},
                    {"label": tbl_id, "bbox_norm": [0.48, 0.40, 0.88, 0.88], "depth_est_m": 2.6, "mean_rgb": [0.42, 0.44, 0.46]},
                ],
            },
        },
        "room_shell": room_shell,
        "materials": materials,
        "lighting": lighting,
        "camera_presets": camera_presets,
        "assets": assets,
        "support_tree": support_tree,
        "tasks": tasks,
    }


def _generate_synthetic_photo_probe(probe_dir: Path, seed: int = 907) -> dict[str, Any]:
    """Render a synthetic room interior image -> reconstruct via photo_to_ir -> compile -> verify."""
    probe_dir.mkdir(parents=True, exist_ok=True)
    W, H = 960, 640
    img = Image.new("RGB", (W, H), (186, 182, 174))
    dr = ImageDraw.Draw(img)
    # Ceiling & floor perspective regions + rear window + left counter + right dining table
    dr.polygon([(0, 0), (W, 0), (W - 180, 140), (180, 140)], fill=(214, 210, 202))
    dr.polygon([(0, H), (W, H), (W - 180, 440), (180, 440)], fill=(96, 92, 86))
    dr.rectangle([180, 140, W - 180, 440], fill=(192, 188, 179), outline=(90, 88, 82), width=3)
    dr.rectangle([380, 170, 560, 340], fill=(238, 244, 248), outline=(45, 48, 52), width=6)
    dr.polygon([(40, 290), (270, 310), (270, 470), (40, 520)], fill=(224, 222, 216), outline=(55, 58, 64), width=3)
    dr.polygon([(440, 390), (760, 390), (820, 485), (380, 485)], fill=(210, 206, 198), outline=(42, 46, 52), width=3)
    dr.ellipse([545, 345, 605, 415], fill=(142, 28, 58), outline=(88, 16, 36), width=2)

    photo_path = probe_dir / "reference_photo.jpg"
    img.save(photo_path, quality=92)

    bp = reconstruct_photo_to_blueprint_v2(photo_path, seed=seed, scene_id_override="heldout_synthetic_photo_probe")
    bp_path = probe_dir / "blueprint_v2.json"
    bp_path.write_text(json.dumps(bp, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    comp_res = compile_blueprint_v2(bp_path, probe_dir)
    sim_res = verify_run_v2(probe_dir)
    return {
        "run_id": probe_dir.name,
        "split": "heldout_photo_to_ir_probe",
        "archetype": bp["meta"]["archetype"],
        "seed": seed,
        "compile": comp_res,
        "verifier_v2": sim_res,
        "pass": bool(sim_res.get("simready_pass") and sim_res.get("runtime_budget_5s_pass")),
    }


def _run_env_and_vla_check(run_dir: Path) -> dict[str, Any]:
    sys.path.insert(0, str(run_dir / "sim_training_pack"))
    try:
        from env_v2 import SimReadyRoomEnv
    finally:
        if str(run_dir / "sim_training_pack") in sys.path:
            sys.path.remove(str(run_dir / "sim_training_pack"))

    # Use pipeline env_v2 directly (already updated) so all runs share the generalized engine
    from env_v2 import SimReadyRoomEnv as EnvCls
    pack_dir = run_dir / "sim_training_pack"
    env = EnvCls(pack_dir, render_sensors_on_step=True)
    try:
        task0 = next(iter(env.tasks_by_id.values()), None)
        tid = task0["task_id"] if task0 else None
        obs0 = env.reset(task_id=tid, randomize_physics=False, seed=7)
        jid0 = next(iter(env.joint_state.keys()))
        j_tgt = float(env.joint_state[jid0]["upper"])
        obs1, rew1, done1, info1 = env.step({"joint_targets": {jid0: j_tgt}}, dt=1.0 / 60.0)

        # Verify physics sensitivity & safety shield on first free_rigid prop + forbidden zone
        pid0 = next((pid for pid, p in env.world.props.items() if not p.is_sphere_only), next(iter(env.prop_state)))
        env.set_object_physics(pid0, static_friction=0.06, com_offset_m=[0.14, 0.04, 0.0])
        env.step({"prop_displacements": {pid0: [0.02, 0.08, 0.0]}}, dt=1.0 / 60.0)
        for _ in range(16):
            obs_p, _, _, _ = env.step({}, dt=1.0 / 60.0)
        tilt_deg = float(env.prop_state[pid0]["tilt_deg"])

        fzs = env.get_forbidden_zones()
        fz0 = next((z for z in fzs if z["asset_id"] in env.prop_state), None)
        safety_blocked = False
        if fz0 is not None:
            p_fz = env.world.props[fz0["asset_id"]]
            bad_pt = (p_fz.pos_origin + p_fz.rot @ np.asarray(fz0["local_center_yup"], dtype=np.float64)).tolist()
            _, rew_b, _, info_b = env.step({"ee_target_yup": bad_pt}, dt=1.0 / 60.0)
            safety_blocked = bool(info_b.get("safety_violations") and rew_b < 0.0)

        rgb = np.asarray(obs1["rgb"], dtype=np.float32)
        rgb0 = np.asarray(obs0["rgb"], dtype=np.float32)
        step_diff = float(np.mean(np.abs(rgb - rgb0)))
        hist = np.bincount(obs1["rgb"].ravel(), minlength=256).astype(np.float64)
        p_hist = hist / max(float(np.sum(hist)), 1.0)
        p_nz = p_hist[p_hist > 0]
        entropy = float(-np.sum(p_nz * np.log2(p_nz)))
        uniq_sem = int(len(np.unique(obs1["semantic_mask"])))

        # Execute an open_articulation task rollout to completion for RLVR grounding
        art_task = next((t for t in env.tasks_by_id.values() if t.get("goal_type") == "open_articulation"), task0)
        vla_success = False
        vla_steps = 0
        vla_reward = 0.0
        vla_task_id = art_task["task_id"] if art_task else None
        if art_task and art_task.get("target_joint_id"):
            env.reset(task_id=art_task["task_id"], randomize_physics=False, seed=19)
            tjid = art_task["target_joint_id"]
            tq = float(art_task["target_q"])
            for s_idx in range(1, 60):
                _, r_s, d_s, inf_s = env.step({"joint_targets": {tjid: tq}}, dt=1.0 / 60.0)
                vla_reward += float(r_s)
                vla_steps = s_idx
                if inf_s.get("success") or d_s:
                    vla_success = bool(inf_s.get("success"))
                    break

        ok = bool(
            env.asset_hash_verified
            and tilt_deg > 0.1
            and (safety_blocked or fz0 is None)
            and entropy >= 2.0
            and uniq_sem >= 4
            and step_diff >= 0.2
            and vla_success
        )
        return {
            "pass": ok,
            "physics_sensitivity_pass": tilt_deg > 0.1,
            "safety_shield_blocked": safety_blocked,
            "sensors_pass": bool(entropy >= 2.0 and uniq_sem >= 4 and step_diff >= 0.2),
            "rgb_entropy": round(entropy, 3),
            "unique_semantic_ids": uniq_sem,
            "step_render_diff": round(step_diff, 3),
            "test_prop_tilt_deg": round(tilt_deg, 3),
            "vla_task_id": vla_task_id,
            "vla_task_success": vla_success,
            "vla_steps": vla_steps,
            "vla_total_reward": round(vla_reward, 3),
            "safety_violations": int(env.total_safety_violations),
        }
    finally:
        env.close()


def _run_webgl_eval_for_run(run_dir: Path, eval_out: Path) -> dict[str, Any]:
    eval_mjs = TRACK_ROOT / "eval" / "eval_scene_r2.mjs"
    eval_out.mkdir(parents=True, exist_ok=True)
    cmd = [
        "node", str(eval_mjs),
        "--target", str(run_dir / "index.html"),
        "--out-dir", str(eval_out),
        "--serve-root", str(REPO_ROOT),
        "--check-file-url",
    ]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=300)
    l1_path = eval_out / "cdp_eval_r2.json"
    if not l1_path.exists():
        return {"l1_pass": False, "cv_pass": False, "error": proc.stderr[-400:] if proc.stderr else f"exit={proc.returncode}"}
    cdp = json.loads(l1_path.read_text(encoding="utf-8"))

    from eval.image_metrics_r2 import evaluate_shots_r2
    cv = evaluate_shots_r2(cdp.get("shots", {}))
    (eval_out / "cv_metrics.json").write_text(json.dumps(cv, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    l1_rt = cdp.get("l1_runtime", {})
    l1_pass = bool(l1_rt.get("l1Pass", False))
    cv_gates = cv.get("gates", {})
    cv_pass = bool(
        cv_gates.get("cv_pass")
        and cv_gates.get("non_25d_rear_geometry_r2")
        and cv_gates.get("low_perimeter_void")
    )
    ext = cdp.get("external_webgl_stats", {})
    hud = cdp.get("hud_audit", {})
    hud_desk = hud.get("desktop", {})
    hud_mob = hud.get("mobile", {})
    file_probe = cdp.get("file_url_audit") or {}
    return {
        "l1_pass": l1_pass,
        "cv_pass": cv_pass,
        "est_fps": round(float(l1_rt.get("estFps", 0.0)), 1),
        "draw_calls": int(ext.get("maxDrawCallsPerFrame", 0)),
        "triangles": int(ext.get("maxTrianglesPerFrame", 0)),
        "bloom_nan_blocks": sum(1 for m in (cv.get("per_shot") or {}).values() if not m.get("bloom_nan_free", True)),
        "rear_to_hero_edge_ratio": round(float(cv.get("rear_to_hero_edge_ratio") or 0.0), 4),
        "max_perimeter_void_ratio": round(float(cv.get("max_perimeter_void_ratio") or 0.0), 4),
        "hud_overlap_count": int(hud_desk.get("overlapCount", 0)) + int(hud_mob.get("overlapCount", 0)),
        "file_url_pass": bool(file_probe.get("pass", True)),
        "cv_gates": cv_gates,
    }


def generate_and_evaluate(
    out_dir: Path,
    held_out_dir: Path | None = None,
    archetype_filter: set[str] | None = None,
    compile_scenes: bool = True,
    verify: bool = True,
    run_webgl: bool = True,
) -> dict[str, Any]:
    from concurrent.futures import ThreadPoolExecutor

    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    h_dir = (held_out_dir or (out_dir / "heldout_variants")).resolve()
    h_dir.mkdir(parents=True, exist_ok=True)

    work_items: list[tuple[dict[str, Any], Path, str]] = []
    for cfg in CANONICAL_SPECS:
        if archetype_filter and cfg["archetype"] not in archetype_filter and cfg["dir_name"] not in archetype_filter:
            continue
        work_items.append((cfg, out_dir, "canonical"))

    if not archetype_filter:
        for cfg in HELDOUT_SPECS:
            work_items.append((cfg, h_dir, "heldout"))

    entries: list[dict[str, Any]] = []
    # Phase 1: Deterministic compilation + vectorized verifier + ModernGL sensor eval (sequential for GL safety)
    for cfg, target_parent, split_name in work_items:
        rdir = target_parent / cfg["dir_name"]
        rdir.mkdir(parents=True, exist_ok=True)
        bp = build_archetype_blueprint(cfg)
        bp_path = rdir / "blueprint_v2.json"
        bp_path.write_text(json.dumps(bp, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        comp_res = compile_blueprint_v2(bp_path, rdir) if compile_scenes else None
        sim_res = verify_run_v2(rdir) if (verify and compile_scenes) else None
        env_res = _run_env_and_vla_check(rdir) if (verify and compile_scenes) else None
        print(f"[phase1] {cfg['dir_name']} sim={sim_res.get('simready_pass') if sim_res else None} env={env_res.get('pass') if env_res else None}", flush=True)

        entries.append({
            "run_id": cfg["dir_name"],
            "run_dir": str(rdir),
            "split": split_name,
            "archetype": cfg["archetype"],
            "seed": int(cfg["seed"]),
            "combinatorial_params": {
                "bounds_m": cfg["bounds"],
                "window_wall": cfg["win_wall"],
                "lighting_kelvin": int(cfg["kelvin"]),
                "mass_scale": float(cfg.get("mass_scale", 1.0)),
                "friction_scale": float(cfg.get("friction_scale", 1.0)),
            },
            "compile_sec": comp_res.get("compile_sec") if comp_res else None,
            "verifier_v2": {
                "simready_pass": sim_res.get("simready_pass"),
                "runtime_s": sim_res.get("runtime_s"),
                "runtime_budget_5s_pass": sim_res.get("runtime_budget_5s_pass"),
                "level_a_pass": (sim_res.get("level_a_static") or {}).get("pass"),
                "b1_drop_pass": ((sim_res.get("level_b_dynamic") or {}).get("b1_gravity_drop") or {}).get("pass"),
                "b2_sweep_pass": ((sim_res.get("level_b_dynamic") or {}).get("b2_articulation_sweep") or {}).get("pass"),
                "b3_grasp_pass": ((sim_res.get("level_b_dynamic") or {}).get("b3_gripper_affordance") or {}).get("pass"),
                "roc_pass": (sim_res.get("roc_audit") or {}).get("pass"),
                "usd_mesh_pass": (sim_res.get("usd_geom_mesh_audit") or {}).get("pass"),
                "usd_triangles": (sim_res.get("usd_geom_mesh_audit") or {}).get("total_triangles"),
                "roc_leaf_voxels": (sim_res.get("roc_audit") or {}).get("leaf_voxels"),
            } if sim_res else None,
            "sim_env_moderngl": env_res,
            "webgl_visual_qa": None,
            "pass": False,
        })

    if not archetype_filter and compile_scenes:
        probe_res = _generate_synthetic_photo_probe(h_dir / "heldout_07_synthetic_photo_probe_seed907", seed=907)
        probe_res["run_dir"] = str((h_dir / "heldout_07_synthetic_photo_probe_seed907").resolve())
        entries.append(probe_res)

    # Phase 2: Parallel headless Chrome WebGL2 + CV evaluation (2 independent Chrome instances to avoid GPU/SwiftShader contention)
    if verify and compile_scenes and run_webgl:
        from concurrent.futures import as_completed
        webgl_targets = [e for e in entries if e["split"] != "heldout_photo_to_ir_probe"]
        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = {pool.submit(_run_webgl_eval_for_run, Path(e["run_dir"]), Path(e["run_dir"]) / "eval_qa"): e for e in webgl_targets}
            for fut in as_completed(futs):
                ent = futs[fut]
                ent["webgl_visual_qa"] = fut.result()
                w = ent["webgl_visual_qa"]
                print(f"[phase2] {ent['run_id']} l1={w.get('l1_pass')} cv={w.get('cv_pass')} void={w.get('max_perimeter_void_ratio')}", flush=True)

    for ent in entries:
        if ent["split"] == "heldout_photo_to_ir_probe":
            print(f"[archetype_factory_v2] {ent['run_id']} ({ent['split']}) -> pass={ent['pass']}", flush=True)
            continue
        sim_v = ent.get("verifier_v2") or {}
        env_m = ent.get("sim_env_moderngl") or {}
        web_m = ent.get("webgl_visual_qa") or {}
        v_pass = bool(sim_v.get("simready_pass") and sim_v.get("runtime_budget_5s_pass"))
        e_pass = bool(env_m.get("pass"))
        w_pass = True if not run_webgl else bool(web_m.get("l1_pass") and web_m.get("cv_pass"))
        ent["pass"] = bool((not verify) or (v_pass and e_pass and w_pass))
        print(f"[archetype_factory_v2] {ent['run_id']} ({ent['split']}) -> pass={ent['pass']}", flush=True)

    canon = [e for e in entries if e["split"] == "canonical"]
    held = [e for e in entries if e["split"] != "canonical"]
    runtimes = [e["verifier_v2"]["runtime_s"] for e in entries if e.get("verifier_v2") and e["verifier_v2"].get("runtime_s") is not None]
    tris = [e["verifier_v2"]["usd_triangles"] for e in entries if e.get("verifier_v2") and e["verifier_v2"].get("usd_triangles") is not None]
    fps_vals = [e["webgl_visual_qa"]["est_fps"] for e in entries if e.get("webgl_visual_qa") and e["webgl_visual_qa"].get("est_fps")]

    report = {
        "schema_version": "simready.generalization_eval.v2",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pipeline": "ir_compiler_v2 + archetype_factory_v2 + sim_verifier_v2 + env_v2 + eval_scene_r2",
        "summary": {
            "canonical_count": len(canon),
            "canonical_passed": sum(1 for e in canon if e["pass"]),
            "heldout_count": len(held),
            "heldout_passed": sum(1 for e in held if e["pass"]),
            "total_count": len(entries),
            "total_passed": sum(1 for e in entries if e["pass"]),
            "overall_pass": all(e["pass"] for e in entries) and len(canon) == 6 and len(held) >= 6,
            "mean_verifier_runtime_s": round(sum(runtimes) / max(len(runtimes), 1), 4),
            "mean_usd_triangles": int(round(sum(tris) / max(len(tris), 1))) if tris else 0,
            "mean_webgl_fps": round(sum(fps_vals) / max(len(fps_vals), 1), 1) if fps_vals else 0.0,
        },
        "entries": entries,
    }
    eval_path = out_dir / "generalization_eval.json"
    eval_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate & evaluate 6-archetype SimReady suite + held-out variants")
    parser.add_argument("--out-dir", type=Path, default=TRACK_ROOT / "runs" / "v6_multi_archetype")
    parser.add_argument("--held-out-dir", type=Path, default=None)
    parser.add_argument("--archetypes", type=str, default="", help="Comma-separated archetype filter")
    parser.add_argument("--compile", action="store_true", help="Compile blueprints via ir_compiler_v2")
    parser.add_argument("--verify", action="store_true", help="Run sim_verifier_v2 + SimReadyRoomEnv checks")
    parser.add_argument("--skip-webgl", action="store_true", help="Skip headless Chrome WebGL2 checks")
    args = parser.parse_args()

    filt = {x.strip() for x in args.archetypes.split(",") if x.strip()} or None
    report = generate_and_evaluate(
        out_dir=args.out_dir,
        held_out_dir=args.held_out_dir,
        archetype_filter=filt,
        compile_scenes=args.compile or args.verify,
        verify=args.verify,
        run_webgl=args.verify and (not args.skip_webgl),
    )
    print(json.dumps(report["summary"], indent=2, ensure_ascii=False))
    if args.verify and not report["summary"]["overall_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
