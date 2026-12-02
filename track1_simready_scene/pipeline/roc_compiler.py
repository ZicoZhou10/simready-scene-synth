"""Theme-Agnostic Part-Aware Recursive Octree Coding (ROC) Sparse Voxel Compiler.

Compiles any `simready.blueprint.v1` JSON specification into a multi-resolution
sparse voxel octree using deterministic Recursive Octree Coding (ROC):
  - Child bit packing: `bit = (x & 1) + 2*(y & 1) + 4*(z & 1)` -> 8 children per `uint8` token.
  - Morton Z-order traversal across all octree levels (root -> finest leaf level).
  - Exact lossless encode <-> decode roundtrip self-verification.
  - Optional Part-Aware SimReady provenance per occupied leaf voxel:
      * `part_idx`       (maps to part_id in `scene.usda` / `scene.xml` / `annotations.json`)
      * `mobility_class` (0=static, 1=articulated, 2=free_rigid)
      * `safety_tag`     (0=neutral, 1=allowed_grasp, 2=forbidden_hazard)
  - Direct aperture voxel-bridging audit comparing coarse room-scale ROC (`1/64 m = 15.625 mm`)
    against fine manipulation-scale SimReady ROC (`1/128 m = 7.8125 mm`).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def _morton_key_3d(coords: np.ndarray) -> np.ndarray:
    """Compute 64-bit Morton Z-order keys for non-negative int32 (N, 3) coordinates."""
    c = coords.astype(np.uint64)
    x, y, z = c[:, 0], c[:, 1], c[:, 2]

    def split3(v: np.ndarray) -> np.ndarray:
        v = v & np.uint64(0x1FFFFF)
        v = (v | (v << np.uint64(32))) & np.uint64(0x1F00000000FFFF)
        v = (v | (v << np.uint64(16))) & np.uint64(0x1F0000FF0000FF)
        v = (v | (v << np.uint64(8))) & np.uint64(0x100F00F00F00F00F)
        v = (v | (v << np.uint64(4))) & np.uint64(0x10C30C30C30C30C3)
        v = (v | (v << np.uint64(2))) & np.uint64(0x1249249249249249)
        return v

    return split3(x) | (split3(y) << np.uint64(1)) | (split3(z) << np.uint64(2))


def encode_roc(coords_ijk: np.ndarray, depth: int) -> tuple[np.ndarray, np.ndarray]:
    """Encode unique int32 (N, 3) leaf voxel coordinates into Morton-ordered uint8 ROC stream.

    Returns (roc_tokens_uint8, level_offsets_int64) from coarse level 0 (root) down to level depth-1.
    """
    if len(coords_ijk) == 0:
        return np.zeros((0,), dtype=np.uint8), np.zeros((depth + 1,), dtype=np.int64)

    # Deduplicate and sort finest level by Morton order
    keys = _morton_key_3d(coords_ijk)
    _, uniq_idx = np.unique(keys, return_index=True)
    cur = coords_ijk[uniq_idx].astype(np.int32)

    level_tokens_rev: list[np.ndarray] = []
    for _lvl in range(depth):
        parents = cur >> 1
        bits = (cur[:, 0] & 1) | ((cur[:, 1] & 1) << 1) | ((cur[:, 2] & 1) << 2)
        p_keys = _morton_key_3d(parents)
        # Since cur is Morton-sorted, identical parents are already contiguous!
        order = np.argsort(p_keys, kind="mergesort")
        p_keys = p_keys[order]
        parents = parents[order]
        bits = bits[order]

        change = np.empty(len(p_keys), dtype=bool)
        change[0] = True
        change[1:] = p_keys[1:] != p_keys[:-1]
        starts = np.flatnonzero(change)
        masks = np.bitwise_or.reduceat((np.uint8(1) << bits.astype(np.uint8)), starts)
        level_tokens_rev.append(masks.astype(np.uint8))
        cur = parents[starts]

    level_tokens = list(reversed(level_tokens_rev))
    offsets = np.zeros((len(level_tokens) + 1,), dtype=np.int64)
    for i, arr in enumerate(level_tokens):
        offsets[i + 1] = offsets[i] + len(arr)
    stream = np.concatenate(level_tokens) if level_tokens else np.zeros((0,), dtype=np.uint8)
    return stream, offsets


def decode_roc(roc_tokens: np.ndarray, level_offsets: np.ndarray) -> np.ndarray:
    """Losslessly decode uint8 ROC token stream back into Morton-sorted int32 (N, 3) leaf coords."""
    depth = len(level_offsets) - 1
    if depth <= 0 or len(roc_tokens) == 0:
        return np.zeros((0, 3), dtype=np.int32)

    cur = np.zeros((1, 3), dtype=np.int32)
    bit_lut = np.array([[b & 1, (b >> 1) & 1, (b >> 2) & 1] for b in range(8)], dtype=np.int32)

    for lvl in range(depth):
        tokens = roc_tokens[level_offsets[lvl] : level_offsets[lvl + 1]]
        if len(tokens) != len(cur):
            raise ValueError(f"ROC decode mismatch at level {lvl}: {len(tokens)} tokens vs {len(cur)} nodes")
        # Vectorized child expansion in bit order 0..7 (preserves exact Morton order!)
        expanded_parts = []
        for b in range(8):
            mask = (tokens & np.uint8(1 << b)) != 0
            if np.any(mask):
                pts = (cur[mask] << 1) + bit_lut[b]
                expanded_parts.append(pts)
        if not expanded_parts:
            return np.zeros((0, 3), dtype=np.int32)
        # Re-sort by Morton key to maintain canonical order across siblings
        cur = np.vstack(expanded_parts)
        cur = cur[np.argsort(_morton_key_3d(cur), kind="mergesort")]
    return cur


def _rot_y_deg(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _sample_primitive_surface_world(
    col: dict[str, Any],
    parent_pos: np.ndarray,
    parent_rot: np.ndarray,
    step: float,
    surface_only: bool = True,
) -> np.ndarray:
    """Sample world-space Y-up points on the surface (or volume) of a collider primitive."""
    lpos = np.array(col["local_pos"], dtype=np.float64)
    lrot_deg = col.get("local_rot_deg", [0.0, 0.0, 0.0])
    lrot = _rot_y_deg(lrot_deg[1]) if abs(lrot_deg[1]) > 1e-6 else np.eye(3)
    R = parent_rot @ lrot
    center = parent_pos + parent_rot @ lpos
    shape = col["shape"]

    pts_local: list[np.ndarray] = []
    if shape == "box":
        sx, sy, sz = [float(x) for x in col["size"]]
        hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
        nx = max(2, int(math.ceil(sx / step)) + 1)
        ny = max(2, int(math.ceil(sy / step)) + 1)
        nz = max(2, int(math.ceil(sz / step)) + 1)
        xs = np.linspace(-hx, hx, nx)
        ys = np.linspace(-hy, hy, ny)
        zs = np.linspace(-hz, hz, nz)

        if surface_only and nx > 2 and ny > 2 and nz > 2:
            # 6 surface faces
            Y, Z = np.meshgrid(ys, zs, indexing="ij")
            pts_local.append(np.column_stack([np.full(Y.size, -hx), Y.ravel(), Z.ravel()]))
            pts_local.append(np.column_stack([np.full(Y.size, hx), Y.ravel(), Z.ravel()]))
            X, Z = np.meshgrid(xs, zs, indexing="ij")
            pts_local.append(np.column_stack([X.ravel(), np.full(X.size, -hy), Z.ravel()]))
            pts_local.append(np.column_stack([X.ravel(), np.full(X.size, hy), Z.ravel()]))
            X, Y = np.meshgrid(xs, ys, indexing="ij")
            pts_local.append(np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, -hz)]))
            pts_local.append(np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, hz)]))
        else:
            X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
            pts_local.append(np.column_stack([X.ravel(), Y.ravel(), Z.ravel()]))

    elif shape == "cylinder":
        r = float(col["radius"])
        h = float(col["height"])
        hh = h * 0.5
        ny = max(2, int(math.ceil(h / step)) + 1)
        n_ang = max(12, int(math.ceil(2.0 * math.pi * r / step)))
        ys = np.linspace(-hh, hh, ny)
        angs = np.linspace(0.0, 2.0 * math.pi, n_ang, endpoint=False)
        A, Y = np.meshgrid(angs, ys, indexing="ij")
        pts_local.append(np.column_stack([r * np.cos(A.ravel()), Y.ravel(), r * np.sin(A.ravel())]))
        # Top and bottom caps
        nr = max(2, int(math.ceil(r / step)) + 1)
        rs = np.linspace(0.0, r, nr)
        R_g, A_g = np.meshgrid(rs, angs, indexing="ij")
        cx = (R_g * np.cos(A_g)).ravel()
        cz = (R_g * np.sin(A_g)).ravel()
        pts_local.append(np.column_stack([cx, np.full(cx.size, -hh), cz]))
        pts_local.append(np.column_stack([cx, np.full(cx.size, hh), cz]))

    elif shape == "sphere":
        r = float(col["radius"])
        n_lat = max(8, int(math.ceil(math.pi * r / step)))
        n_lon = max(12, int(math.ceil(2.0 * math.pi * r / step)))
        lats = np.linspace(-0.5 * math.pi, 0.5 * math.pi, n_lat)
        lons = np.linspace(0.0, 2.0 * math.pi, n_lon, endpoint=False)
        LA, LO = np.meshgrid(lats, lons, indexing="ij")
        px = r * np.cos(LA) * np.cos(LO)
        py = r * np.sin(LA)
        pz = r * np.cos(LA) * np.sin(LO)
        pts_local.append(np.column_stack([px.ravel(), py.ravel(), pz.ravel()]))

    if not pts_local:
        return np.zeros((0, 3), dtype=np.float64)
    local_arr = np.vstack(pts_local)
    return (local_arr @ R.T) + center


def compile_scene_roc(
    spec_path: Path,
    out_dir: Path,
    voxel_size_m: float = 1.0 / 128.0,
    part_aware: bool = True,
    roi_bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = ((-1.25, 1.25), (0.0, 1.90), (-0.65, 0.65)),
) -> dict[str, Any]:
    """Compile a SimReady Blueprint IR into a verified multi-level sparse octree ROC bundle."""
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # Workstation ROI origin so all island + articulated + tabletop props fit cleanly in power-of-2 grid
    origin = np.array([roi_bounds[0][0], roi_bounds[1][0], roi_bounds[2][0]], dtype=np.float64)
    spans = np.array([
        roi_bounds[0][1] - roi_bounds[0][0],
        roi_bounds[1][1] - roi_bounds[1][0],
        roi_bounds[2][1] - roi_bounds[2][0],
    ], dtype=np.float64)
    max_cells = int(math.ceil(float(np.max(spans)) / voxel_size_m))
    depth = max(6, int(math.ceil(math.log2(max(2, max_cells)))))
    grid_n = 1 << depth

    step = voxel_size_m * 0.62  # oversample surface slightly to guarantee watertight surface occupancy

    voxel_chunks: list[np.ndarray] = []
    part_chunks: list[np.ndarray] = []
    mob_chunks: list[np.ndarray] = []
    safety_chunks: list[np.ndarray] = []
    part_table: list[dict[str, Any]] = []

    def add_body_voxels(
        part_id: str,
        sem_class: str,
        mobility_code: int,
        world_pos: list[float],
        world_rot_deg: list[float],
        colliders: list[dict[str, Any]],
        allowed_zones: list[dict[str, Any]] | None = None,
        forbidden_zones: list[dict[str, Any]] | None = None,
    ) -> None:
        pidx = len(part_table)
        part_table.append({"part_idx": pidx, "part_id": part_id, "semantic_class": sem_class, "mobility_code": mobility_code})
        wpos = np.array(world_pos, dtype=np.float64)
        wrot = _rot_y_deg(world_rot_deg[1]) if abs(world_rot_deg[1]) > 1e-6 else np.eye(3)

        pts_list = []
        for col in colliders:
            pts_list.append(_sample_primitive_surface_world(col, wpos, wrot, step, surface_only=True))
        if not pts_list:
            return
        pts = np.vstack(pts_list)
        # Filter to workstation ROI
        in_roi = (
            (pts[:, 0] >= roi_bounds[0][0]) & (pts[:, 0] < roi_bounds[0][1]) &
            (pts[:, 1] >= roi_bounds[1][0]) & (pts[:, 1] < roi_bounds[1][1]) &
            (pts[:, 2] >= roi_bounds[2][0]) & (pts[:, 2] < roi_bounds[2][1])
        )
        pts = pts[in_roi]
        if len(pts) == 0:
            return
        ijk = np.floor((pts - origin) / voxel_size_m).astype(np.int32)
        ijk = np.clip(ijk, 0, grid_n - 1)
        # Deduplicate within this part
        keys = _morton_key_3d(ijk)
        _, uidx = np.unique(keys, return_index=True)
        ijk = ijk[uidx]

        # Tag safety zones (0=neutral, 1=allowed_grasp, 2=forbidden_hazard)
        s_tag = np.zeros(len(ijk), dtype=np.uint8)
        if part_aware and (allowed_zones or forbidden_zones):
            centers_w = origin + (ijk.astype(np.float64) + 0.5) * voxel_size_m
            local_c = (centers_w - wpos) @ wrot  # inverse rot
            for az in (allowed_zones or []):
                c0 = np.array(az["local_center"], dtype=np.float64)
                he = np.array(az["size"], dtype=np.float64) * 0.5 + voxel_size_m * 0.6
                m = np.all(np.abs(local_c - c0) <= he, axis=1)
                s_tag[m] = 1
            for fz in (forbidden_zones or []):
                c0 = np.array(fz["local_center"], dtype=np.float64)
                he = np.array(fz["size"], dtype=np.float64) * 0.5 + voxel_size_m * 0.6
                m = np.all(np.abs(local_c - c0) <= he, axis=1)
                s_tag[m] = 2

        voxel_chunks.append(ijk)
        part_chunks.append(np.full(len(ijk), pidx if part_aware else 0, dtype=np.uint16))
        mob_chunks.append(np.full(len(ijk), mobility_code if part_aware else 0, dtype=np.uint8))
        safety_chunks.append(s_tag)

    # 1) Static facility (cropped to workstation ROI)
    for sb in spec["static_facility"]:
        add_body_voxels(sb["id"], sb["semantic_class"], 0, sb["world_pos"], sb.get("world_rot_deg", [0, 0, 0]), sb["colliders"])

    # 2) Articulated assets (base static + moving links)
    for art in spec["articulated_assets"]:
        add_body_voxels(f"{art['id']}_base", art["semantic_class"], 0, art["root_world_pos"], [0, 0, 0], art.get("base_colliders", []))
        for link in art["links"]:
            origin_w = link.get("link_origin_world", link["joint"]["anchor_world"])
            add_body_voxels(link["id"], link["semantic_class"], 1, origin_w, [0, 0, 0], link["colliders"])

    # 3) Manipulable rigid props (higher priority on overlap than static!)
    for prop in spec["manipulable_props"]:
        add_body_voxels(
            prop["id"],
            prop["semantic_class"],
            2,
            prop["world_pos"],
            prop.get("world_rot_deg", [0, 0, 0]),
            prop["colliders"],
            allowed_zones=prop.get("allowed_grasp_zones"),
            forbidden_zones=prop.get("forbidden_contact_zones"),
        )

    all_ijk = np.vstack(voxel_chunks)
    all_part = np.concatenate(part_chunks)
    all_mob = np.concatenate(mob_chunks)
    all_safe = np.concatenate(safety_chunks)

    # Deduplicate globally keeping highest mobility/safety priority (props > articulated > static)
    all_keys = _morton_key_3d(all_ijk)
    # Sort by (key asc, mobility desc, safety desc) so first occurrence wins!
    order = np.lexsort((-all_safe.astype(np.int32), -all_mob.astype(np.int32), all_keys))
    all_keys = all_keys[order]
    all_ijk = all_ijk[order]
    all_part = all_part[order]
    all_mob = all_mob[order]
    all_safe = all_safe[order]

    change = np.empty(len(all_keys), dtype=bool)
    change[0] = True
    change[1:] = all_keys[1:] != all_keys[:-1]
    keep = np.flatnonzero(change)

    leaf_ijk = all_ijk[keep]
    leaf_part = all_part[keep]
    leaf_mob = all_mob[keep]
    leaf_safe = all_safe[keep]

    # Encode to Morton-ordered uint8 ROC stream & verify 100% lossless roundtrip!
    roc_tokens, level_offsets = encode_roc(leaf_ijk, depth)
    decoded_ijk = decode_roc(roc_tokens, level_offsets)
    roundtrip_exact = bool(decoded_ijk.shape == leaf_ijk.shape and np.array_equal(decoded_ijk, leaf_ijk))

    # Aperture voxel-bridging audit directly on decoded ROC voxels!
    # For part-aware ROC, check only voxels belonging to the asset itself (so apples resting inside fruit_bowl don't count as bowl occlusion);
    # for monolithic geometry-only ROC (where part IDs don't exist!), check all voxels indiscriminately.
    part_id_to_idx = {p["part_id"]: p["part_idx"] for p in part_table}
    leaf_keys_arr = _morton_key_3d(decoded_ijk)
    key_to_part = dict(zip(leaf_keys_arr.tolist(), leaf_part.tolist()))
    aperture_voxel_audit: list[dict[str, Any]] = []
    for prop in spec["manipulable_props"]:
        wpos = np.array(prop["world_pos"], dtype=np.float64)
        prop_pidx = part_id_to_idx.get(prop["id"], -1)
        for ap in prop.get("apertures", []):
            wc = wpos + np.array(ap["local_center"], dtype=np.float64)
            # Test voxel cells whose centers lie cleanly inside the aperture opening (shrunk by 0.5 voxel for cell boundary)
            he = np.maximum(np.array(ap["clear_extents"], dtype=np.float64) * 0.5 - voxel_size_m * 0.55, 0.0)
            if np.any(he <= 0.0):
                aperture_voxel_audit.append({
                    "aperture_id": f"{prop['id']}:{ap['id']}",
                    "interior_voxel_slots": 0,
                    "occupied_blocking_voxels": 0,
                    "voxel_occlusion_ratio": 1.0,
                    "preserved_at_voxel_pitch": False,
                    "note": "Aperture narrower than voxel Nyquist pitch (bridged/collapsed!)",
                })
                continue
            lo_ijk = np.ceil((wc - he - origin) / voxel_size_m - 0.5).astype(np.int32)
            hi_ijk = np.floor((wc + he - origin) / voxel_size_m - 0.5).astype(np.int32)
            xs = np.arange(max(0, lo_ijk[0]), min(grid_n, hi_ijk[0] + 1))
            ys = np.arange(max(0, lo_ijk[1]), min(grid_n, hi_ijk[1] + 1))
            zs = np.arange(max(0, lo_ijk[2]), min(grid_n, hi_ijk[2] + 1))
            if len(xs) == 0 or len(ys) == 0 or len(zs) == 0:
                aperture_voxel_audit.append({
                    "aperture_id": f"{prop['id']}:{ap['id']}",
                    "interior_voxel_slots": 0,
                    "occupied_blocking_voxels": 0,
                    "voxel_occlusion_ratio": 1.0,
                    "preserved_at_voxel_pitch": False,
                    "note": "Zero strictly-interior open voxel slots at this voxel pitch!",
                })
                continue
            X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
            cand = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()]).astype(np.int32)
            c_keys = _morton_key_3d(cand).tolist()
            if part_aware:
                blocked = sum(1 for k in c_keys if key_to_part.get(k, -999) == prop_pidx)
            else:
                blocked = sum(1 for k in c_keys if k in key_to_part)
            occ = blocked / len(c_keys)
            aperture_voxel_audit.append({
                "aperture_id": f"{prop['id']}:{ap['id']}",
                "interior_voxel_slots": len(c_keys),
                "occupied_blocking_voxels": blocked,
                "voxel_occlusion_ratio": round(occ, 4),
                "preserved_at_voxel_pitch": blocked == 0 and len(c_keys) >= 4,
            })

    # Save binary NPZ (exact ROC format)
    npz_path = out_dir / "scene_roc.npz"
    np.savez_compressed(
        npz_path,
        roc_tokens=roc_tokens,
        level_offsets=level_offsets,
        origin_world_m=origin,
        finest_voxel_size_m=np.float64(voxel_size_m),
        octree_depth=np.int32(depth),
        leaf_part_idx=leaf_part,
        leaf_mobility_class=leaf_mob,
        leaf_safety_tag=leaf_safe,
    )

    # Save crisp multi-resolution WebGL InstancedMesh preview payload:
    # - Manipulable rigid props (mob=2) & safety tags: 100% dense at finest octree level (e.g. 7.8125mm)
    # - Articulated links (mob=1): 100% dense at level D-1 (or finest if <=18k)
    # - Static carcass (mob=0): coarsened 1 octree level (2x voxel pitch, 100% solid zero-pinhole adaptive LOD!)
    above_floor = leaf_ijk[:, 1] >= 1
    prop_idx = np.flatnonzero(above_floor & (leaf_mob == 2))
    art_idx = np.flatnonzero(above_floor & (leaf_mob == 1))
    stat_idx = np.flatnonzero(above_floor & (leaf_mob == 0))

    # Build adaptive LOD preview list: [ix, iy, iz, scale_mult, mob, safe]
    preview_voxels: list[list[int]] = []
    # 1) Fine manipulable prop voxels: keep small props & safety-tagged voxels at scale=1 (7.8mm);
    #    for large multi-meter room furniture props (>4000 voxels/part when total > 26k), use scale=2 (15.6mm) for crisp 120 FPS WebGL!
    if len(prop_idx) > 26000 and part_aware:
        prop_parts = leaf_part[prop_idx]
        uniq_p, counts_p = np.unique(prop_parts, return_counts=True)
        large_parts = set(uniq_p[counts_p > 4000].tolist())
        large_mask = np.isin(prop_parts, list(large_parts)) & (leaf_safe[prop_idx] == 0)
        fine_prop_idx = prop_idx[~large_mask]
        coarse_prop_idx = prop_idx[large_mask]
        for idx in fine_prop_idx:
            p = leaf_ijk[idx]
            preview_voxels.append([int(p[0]), int(p[1]), int(p[2]), 1, int(leaf_mob[idx]), int(leaf_safe[idx])])
        if len(coarse_prop_idx):
            pr_coarse = leaf_ijk[coarse_prop_idx] >> 1
            _, u_pr = np.unique(_morton_key_3d(pr_coarse), return_index=True)
            for p in pr_coarse[u_pr]:
                preview_voxels.append([int(p[0]), int(p[1]), int(p[2]), 2, 2, 0])
    else:
        for idx in prop_idx:
            p = leaf_ijk[idx]
            preview_voxels.append([int(p[0]), int(p[1]), int(p[2]), 1, int(leaf_mob[idx]), int(leaf_safe[idx])])

    # 2) Articulated voxels: use scale=2 (1 level up in octree) if > 18k so 100% solid with zero pinholes!
    if len(art_idx) > 18000 and part_aware:
        art_coarse = leaf_ijk[art_idx] >> 1
        _, u_art = np.unique(_morton_key_3d(art_coarse), return_index=True)
        for p in art_coarse[u_art]:
            preview_voxels.append([int(p[0]), int(p[1]), int(p[2]), 2, 1, 0])
    else:
        for idx in art_idx:
            p = leaf_ijk[idx]
            preview_voxels.append([int(p[0]), int(p[1]), int(p[2]), 1, int(leaf_mob[idx]), int(leaf_safe[idx])])

    # 3) Static voxels: coarsen by 2 levels (scale=4, 31.25mm) for full-room shells (>120k), or 1 level (>32k)
    if len(stat_idx) > 120000 and part_aware:
        st_coarse = leaf_ijk[stat_idx] >> 2
        _, u_st = np.unique(_morton_key_3d(st_coarse), return_index=True)
        for p in st_coarse[u_st]:
            preview_voxels.append([int(p[0]), int(p[1]), int(p[2]), 4, 0, 0])
    elif len(stat_idx) > 32000 and part_aware:
        st_coarse = leaf_ijk[stat_idx] >> 1
        _, u_st = np.unique(_morton_key_3d(st_coarse), return_index=True)
        for p in st_coarse[u_st]:
            preview_voxels.append([int(p[0]), int(p[1]), int(p[2]), 2, 0, 0])
    else:
        cap = stat_idx if len(stat_idx) <= 45000 else stat_idx[np.linspace(0, len(stat_idx) - 1, 45000, dtype=np.int64)]
        for idx in cap:
            p = leaf_ijk[idx]
            preview_voxels.append([int(p[0]), int(p[1]), int(p[2]), 1, int(leaf_mob[idx]), int(leaf_safe[idx])])

    vis_payload = {
        "voxel_size_m": voxel_size_m,
        "origin_world_m": origin.tolist(),
        "octree_depth": depth,
        "part_aware": part_aware,
        "adaptive_lod": part_aware,
        "total_occupied_voxels": int(len(leaf_ijk)),
        "total_roc_uint8_tokens": int(len(roc_tokens)),
        "preview_voxel_count": int(len(preview_voxels)),
        "ijk": [[v[0], v[1], v[2]] for v in preview_voxels],
        "scale": [v[3] for v in preview_voxels],
        "mob": [v[4] for v in preview_voxels],
        "safe": [v[5] for v in preview_voxels],
    }
    (out_dir / "roc_preview.json").write_text(json.dumps(vis_payload, separators=(",", ":")), encoding="utf-8")

    stats = {
        "scene_id": spec["scene_id"],
        "mode": "part_aware_simready_roc" if part_aware else "monolithic_geometry_only_roc",
        "voxel_size_m": voxel_size_m,
        "voxel_size_mm": round(voxel_size_m * 1000.0, 4),
        "octree_depth": depth,
        "grid_resolution": grid_n,
        "origin_world_m": origin.tolist(),
        "occupied_leaf_voxels": int(len(leaf_ijk)),
        "total_roc_uint8_tokens": int(len(roc_tokens)),
        "compression_bytes_per_voxel": round(len(roc_tokens) / max(1, len(leaf_ijk)), 4),
        "npz_file_bytes": int(npz_path.stat().st_size),
        "lossless_roundtrip_verified": roundtrip_exact,
        "level_token_counts": [int(level_offsets[i + 1] - level_offsets[i]) for i in range(depth)],
        "mobility_voxel_breakdown": {
            "static": int(np.sum(leaf_mob == 0)),
            "articulated": int(np.sum(leaf_mob == 1)),
            "free_rigid": int(np.sum(leaf_mob == 2)),
        },
        "safety_voxel_breakdown": {
            "neutral": int(np.sum(leaf_safe == 0)),
            "allowed_grasp": int(np.sum(leaf_safe == 1)),
            "forbidden_hazard": int(np.sum(leaf_safe == 2)),
        },
        "aperture_voxel_audit": aperture_voxel_audit,
        "all_apertures_preserved_in_roc": bool(aperture_voxel_audit and all(a["preserved_at_voxel_pitch"] for a in aperture_voxel_audit)),
    }
    (out_dir / "roc_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile SimReady Blueprint IR into Morton-ordered uint8 ROC Sparse Voxel Octree")
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--voxel-size", type=float, default=1.0 / 128.0, help="Finest voxel pitch in meters (default 1/128 m = 7.8125mm)")
    parser.add_argument("--monolithic", action="store_true", help="Compile geometry-only monolithic ROC (no part/mobility/safety provenance)")
    args = parser.parse_args()
    stats = compile_scene_roc(args.spec, args.out_dir, voxel_size_m=args.voxel_size, part_aware=not args.monolithic)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
