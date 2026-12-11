#!/usr/bin/env python3
"""Extract the exact painted river centerline from the 5 stone-stage ground plates
(`scratch/sources/ground_{1..5}.jpg`), place all 26 river stones dead-center in the water,
bake smooth C1 arc-length-uniform Hermite span tables (`src/game/river_path_data.sx`),
and save `scratch/blueprints/baked_river_geometry.json` for `build_stage_art.py`.

Usage:
    /opt/homebrew/bin/uv run --with pillow --with numpy --with opencv-python-headless --with scipy \
        python3 tools/map_cutouts/bake_river_path.py \
        --sources <dir_with_ground_plates>
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import CubicSpline

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_SX = REPO_ROOT / "src" / "game" / "river_path_data.sx"

MAP_CORRIDOR_W = 768.0
MAP_PANO_MULT = 2688.0 / 768.0  # 3.5
MAP_ASPECT = 13.0
MAP_WORLD_W = MAP_CORRIDOR_W * MAP_PANO_MULT  # 2688.0
MAP_WORLD_H = MAP_CORRIDOR_W * MAP_ASPECT     # 9984.0
STAGE_COUNT = 6
RIVER_PLATES = 5
STONE_STAGES = 4
STAGE_STONES = [7, 7, 6, 6]
LEVEL_COUNT = 26
RIVER_SPAN_SEGS = 16
SHRINE_V = 0.1867
SHRINE_U_PANO = 0.5000


def pano_u_to_corr_x(u: float) -> float:
    return 0.5 + (u - 0.5) * MAP_PANO_MULT


def corr_x_to_pano_u(nx: float) -> float:
    return 0.5 + (nx - 0.5) / MAP_PANO_MULT


def compute_water_mask(arr: np.ndarray, st: int) -> np.ndarray:
    """Clean binary mask of the main painted turquoise/cerulean river channel for stage `st` (0..4)."""
    r = arr[:, :, 0].astype(np.float32)
    g = arr[:, :, 1].astype(np.float32)
    b = arr[:, :, 2].astype(np.float32)
    if st == 0:
        # Winter: cyan/turquoise river vs white/blue-grey snow
        teal = np.maximum(0.0, (b - r) * 0.9 + (g - r) * 0.85)
        lum = (r + g + b) / 3.0
        sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
        score = teal * np.clip((sat - 16.0) / 26.0, 0.0, 1.0) * np.clip((232.0 - lum) / 55.0, 0.15, 1.0)
        raw = (score > 14.0).astype(np.uint8)
    elif st == 1:
        # Spring: aqua stream vs green grass
        score = (b - r) * 1.1 + (b - g) * 0.9
        raw = (score > 18.0).astype(np.uint8)
    elif st == 2:
        # Summer: turquoise river vs yellow-green meadow
        score = (b - r) * 1.1 + (b - g) * 0.95
        raw = (score > 20.0).astype(np.uint8)
    elif st == 3:
        # Autumn: deep teal-slate river vs gold/crimson harvest fields
        score = (b - r) * 1.2 + (g - r) * 0.55
        raw = (score > 10.0).astype(np.uint8)
    else:
        # Sky: cyan-blue sky-river vs clouds, excluding dark indigo sky above the Shrine plaza.
        score = (b - r) * 0.85 + (g - r) * 1.15 - np.maximum(0.0, r - g) * 1.1
        # Mask out top 11% (above Shrine plaza) so dark indigo starry sky is never merged with river
        raw = (score > 24.0).astype(np.uint8)
        raw[: int(arr.shape[0] * 0.115), :] = 0

    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    wm = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, k9)
    wm = cv2.morphologyEx(wm, cv2.MORPH_OPEN, k5)

    # Keep the largest connected water component.
    n_cc, lbls, stats, _ = cv2.connectedComponentsWithStats(wm, connectivity=8)
    if n_cc <= 1:
        raise RuntimeError(f"Stage {st + 1}: no river detected")
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    wm = (lbls == best).astype(np.uint8)
    # Fill tiny interior bright foam highlights inside the river
    inv = 1 - wm
    n_h, hlbl, hst, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    for hl in range(1, n_h):
        if int(hst[hl, cv2.CC_STAT_AREA]) < 2500:
            wm[hlbl == hl] = 1
    return wm


def trace_medial_centerline(wm: np.ndarray, st: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trace an exact centerline from the bottom of the stage's painted river to the top (or Shrine mouth)
    using Dijkstra on the squared inverse distance transform."""
    H, W = wm.shape
    dist = cv2.distanceTransform(wm, cv2.DIST_L2, 5).astype(np.float32)

    # Find start pixel (max distance along bottom rows where river enters)
    bot_band = dist[H - 12 : H, :]
    if bot_band.max() < 1.0:
        # Stage 5 sometimes has subtle cloud mist on the very bottom 12 px — expand upward slightly
        bot_band = dist[H - 36 : H, :]
        by_off = H - 36
    else:
        by_off = H - 12
    by_rel, bx = np.unravel_index(int(np.argmax(bot_band)), bot_band.shape)
    start = (by_off + int(by_rel), int(bx))

    # Find goal pixel (max distance along top rows, or straight at the Shrine waterfall throat for Stage 5)
    if st == 4:
        # Stage 5 v in [1/6, 2/6]; Shrine stone rim/waterfall throat sits right below the circular plaza at v ~ 0.198
        throat_y = int(round((0.198 - 1.0 / 6.0) / (1.0 / 6.0) * H))
        top_band = dist[throat_y : throat_y + 20, int(W * 0.45) : int(W * 0.55)]
        ty_rel, tx_rel = np.unravel_index(int(np.argmax(top_band)), top_band.shape)
        goal = (throat_y + int(ty_rel), int(W * 0.45) + int(tx_rel))
    else:
        top_band = dist[0:12, :]
        ty_rel, tx = np.unravel_index(int(np.argmax(top_band)), top_band.shape)
        goal = (int(ty_rel), int(tx))

    # Downsample 4x (256 x 128) for 8-connected Dijkstra along the distance-transform ridge.
    ds = 4
    d_small = cv2.resize(dist, (W // ds, H // ds), interpolation=cv2.INTER_AREA)
    sH, sW = d_small.shape
    sy, sx = min(sH - 1, start[0] // ds), min(sW - 1, start[1] // ds)
    gy, gx = min(sH - 1, goal[0] // ds), min(sW - 1, goal[1] // ds)

    # Ridge cost favors staying on the medial axis.
    d_max = float(max(d_small.max(), 1.0))
    # Per-row / local normalization prevents wide pools from pulling path toward edges
    d_blur = cv2.GaussianBlur(d_small, (15, 15), 0)
    local_peak = np.maximum(d_blur, 2.0)
    # Cost per cell: penalize leaving water heavily, strongly reward riding the distance ridge
    cell_cost = np.where(
        d_small > 0.5,
        0.15 + 6.0 * np.power(np.clip(1.0 - d_small / (d_max * 0.72), 0.0, 1.0), 2.2)
        + 2.5 * np.maximum(0.0, 1.0 - d_small / (local_peak * 1.15)),
        800.0,
    ).astype(np.float32)

    g_cost = np.full((sH, sW), 1e18, dtype=np.float64)
    parent = np.full((sH, sW, 2), -1, dtype=np.int32)
    g_cost[sy, sx] = 0.0
    pq: list[tuple[float, int, int]] = [(0.0, sy, sx)]

    # 8-neighbor steps with a mild penalty on downward steps so the river runs upward.
    nbrs = [
        (-1, 0, 1.0), (-1, -1, 1.414), (-1, 1, 1.414),
        (0, -1, 1.02), (0, 1, 1.02),
        (1, 0, 2.4), (1, -1, 2.6), (1, 1, 2.6),
    ]
    while pq:
        c, y, x = heapq.heappop(pq)
        if c > g_cost[y, x]:
            continue
        if y == gy and x == gx:
            break
        for dy, dx, step_w in nbrs:
            ny, nx = y + dy, x + dx
            if 0 <= ny < sH and 0 <= nx < sW:
                nc = c + step_w * float(cell_cost[ny, nx])
                if nc < g_cost[ny, nx]:
                    g_cost[ny, nx] = nc
                    parent[ny, nx] = (y, x)
                    heapq.heappush(pq, (nc, ny, nx))

    path = []
    cy, cx = gy, gx
    while cy >= 0 and cx >= 0:
        path.append((cx * ds + ds * 0.5, cy * ds + ds * 0.5))
        if (cy, cx) == (sy, sx):
            break
        py, px = parent[cy, cx]
        cy, cx = int(py), int(px)
    path.reverse()

    pts = np.array(path, dtype=np.float64)
    # Sample local river half-width from dist map at each path point (in image pixels)
    hw_px = np.array([
        float(dist[min(H - 1, max(0, int(y))), min(W - 1, max(0, int(x)))])
        for x, y in pts
    ], dtype=np.float64)
    return pts[:, 0] / W, pts[:, 1] / H, hw_px / W


def build_global_river_spline(sources_dir: Path):
    """Extract per-stage painted river centerlines, join across stage seams, smooth to C2
    in isotropic corridor units, place all 26 stones dead-center in the water, and compute
    exact 17-knot arc-length-uniform Hermite tables."""
    all_u = []
    all_v = []
    all_hw_u = []
    stage_imgs = []
    stage_masks = []

    for st in range(RIVER_PLATES):
        im = Image.open(sources_dir / f"ground_{st + 1}.jpg").convert("RGB")
        arr = np.array(im.resize((1024, 512), Image.Resampling.LANCZOS), dtype=np.uint8)
        stage_imgs.append(arr)
        wm = compute_water_mask(arr, st)
        stage_masks.append(wm)
        u_pts, v_rel, hw_u = trace_medial_centerline(wm, st)
        v_top = (5 - st) / 6.0
        v_bot = (6 - st) / 6.0
        v_map = v_top + v_rel * (v_bot - v_top)
        # Drop exact first point of stages 1..4 to avoid duplicate seam knot
        if st > 0 and len(u_pts) > 2:
            u_pts, v_map, hw_u = u_pts[1:], v_map[1:], hw_u[1:]
        all_u.append(u_pts)
        all_v.append(v_map)
        all_hw_u.append(hw_u)

    u_raw = np.concatenate(all_u)
    v_raw = np.concatenate(all_v)
    hw_raw = np.concatenate(all_hw_u)

    # Append smooth final entry straight up from the waterfall throat into Shrine mouth (0.5000, SHRINE_V)
    u_raw = np.append(u_raw, [0.5 * (u_raw[-1] + SHRINE_U_PANO), SHRINE_U_PANO])
    v_raw = np.append(v_raw, [0.5 * (v_raw[-1] + SHRINE_V), SHRINE_V])
    hw_raw = np.append(hw_raw, [hw_raw[-1], hw_raw[-1]])

    # Enforce strict upward monotonicity in v (tiny local flat plateaus smoothed gently)
    # Parameterize in isotropic corridor-width units: X = u * 3.5, Y = v * 13.0
    X = u_raw * MAP_PANO_MULT
    Y = v_raw * MAP_ASPECT
    # Smooth polyline with Laplacian passes while keeping endpoints pinned.
    Xs, Ys, hws = X.copy(), Y.copy(), hw_raw.copy()
    for _ in range(44):
        Xs[1:-1] = 0.25 * Xs[:-2] + 0.50 * Xs[1:-1] + 0.25 * Xs[2:]
        Ys[1:-1] = 0.25 * Ys[:-2] + 0.50 * Ys[1:-1] + 0.25 * Ys[2:]
        hws[1:-1] = 0.25 * hws[:-2] + 0.50 * hws[1:-1] + 0.25 * hws[2:]
        # Keep Ys strictly decreasing so v decreases monotonically upward.
        for i in range(1, len(Ys)):
            if Ys[i] >= Ys[i - 1] - 1e-4:
                Ys[i] = Ys[i - 1] - 1e-4

    # Re-parameterize by exact arc length and fit C2 cubic spline at clean ~76 knots
    dseg = np.hypot(np.diff(Xs), np.diff(Ys))
    arc = np.concatenate([[0.0], np.cumsum(dseg)])
    total_len = float(arc[-1])

    n_ctrl = 76
    s_ctrl = np.linspace(0.0, total_len, n_ctrl)
    X_ctrl = np.interp(s_ctrl, arc, Xs)
    Y_ctrl = np.interp(s_ctrl, arc, Ys)
    hw_ctrl = np.interp(s_ctrl, arc, hws)
    # Ensure strict monotonicity on Y_ctrl
    for i in range(1, len(Y_ctrl)):
        if Y_ctrl[i] >= Y_ctrl[i - 1] - 3e-3:
            Y_ctrl[i] = Y_ctrl[i - 1] - 3e-3

    cs_X = CubicSpline(s_ctrl, X_ctrl, bc_type="natural")
    cs_Y = CubicSpline(s_ctrl, Y_ctrl, bc_type="natural")
    cs_hw = CubicSpline(s_ctrl, hw_ctrl, bc_type="natural")

    # Fine uniform arc-length re-sampling (4000 pts)
    s_dense = np.linspace(0.0, total_len, 4000)
    Xd, Yd = cs_X(s_dense), cs_Y(s_dense)
    # Eliminate any micro cubic overshoot so Yd (and v_d) is strictly decreasing everywhere
    for i in range(1, len(Yd)):
        if Yd[i] >= Yd[i - 1] - 1e-5:
            Yd[i] = Yd[i - 1] - 1e-5
    hwd = np.clip(cs_hw(s_dense), 0.022, 0.090)
    # True arc length on dense curve
    dd = np.hypot(np.diff(Xd), np.diff(Yd))
    arc_d = np.concatenate([[0.0], np.cumsum(dd)])
    tot_arc = float(arc_d[-1])

    # Analytical derivatives and signed curvature kappa(s) in isotropic corridor units
    dX = np.gradient(Xd, arc_d)
    dY = np.gradient(Yd, arc_d)
    spd = np.hypot(dX, dY)
    tx_d = dX / np.maximum(spd, 1e-6)
    ty_d = dY / np.maximum(spd, 1e-6)
    dtx = np.gradient(tx_d, arc_d)
    dty = np.gradient(ty_d, arc_d)
    # Signed curvature kappa = tx * dty - ty * dtx (in 1 / col_w)
    kappa_d = tx_d * dty - ty_d * dtx

    u_d = Xd / MAP_PANO_MULT
    v_d = Yd / MAP_ASPECT

    # Check monotonicity of v_d
    dv_max = float(np.diff(v_d).max())
    print(f"Global river spline: total_arc={tot_arc:.3f} col_w, max_dv={dv_max:.6f}, max_|kappa|={np.abs(kappa_d).max():.2f}/col_w")

    # Place 26 river stones evenly by arc length inside each stage band.
    stone_arcs: list[float] = []
    stone_uvs: list[tuple[float, float]] = []  # (u_pano, v_map)
    seam_uvs: list[tuple[float, float]] = []

    for st in range(STONE_STAGES):
        v_top = (5 - st) / 6.0
        v_bot = (6 - st) / 6.0
        v_lo = v_top + 0.015
        v_hi = 0.974 if st == 0 else (v_bot - 0.015)
        idxs = np.where((v_d >= v_lo) & (v_d <= v_hi))[0]
        a0, a1 = float(arc_d[idxs[0]]), float(arc_d[idxs[-1]])
        n_st = STAGE_STONES[st]
        targets = np.linspace(a0, a1, n_st)
        for ta in targets:
            j = int(np.argmin(np.abs(arc_d - ta)))
            stone_arcs.append(float(arc_d[j]))
            stone_uvs.append((float(u_d[j]), float(v_d[j])))
        if st < STONE_STAGES - 1:
            # Gate pass sits just inside stage `st` near its top seam.
            js = int(np.argmin(np.abs(v_d - (v_top + 0.004))))
            seam_uvs.append((float(u_d[js]), float(v_d[js])))

    # Check that each stone lies inside the painted water mask.
    water_hits = 0
    for idx, (u, v) in enumerate(stone_uvs):
        st = min(4, max(0, int(math.floor((1.0 - v) * 6.0))))
        v_top, v_bot = (5 - st) / 6.0, (6 - st) / 6.0
        px = int(np.clip(round(u * 1024), 0, 1023))
        py = int(np.clip(round((v - v_top) / (v_bot - v_top) * 512), 0, 511))
        in_w = bool(stage_masks[st][py, px] > 0)
        if in_w:
            water_hits += 1
        else:
            print(f"  WARN: Stone {idx+1} at (u={u:.4f}, v={v:.4f}) is outside water mask")
    print(f"Water check: {water_hits}/{LEVEL_COUNT} stones inside painted water")

    # Verify minimum pairwise distance between stones in corridor pixels (768 px = 1 col_w)
    min_d_px = min(
        math.hypot((stone_uvs[i][0] - stone_uvs[j][0]) * MAP_WORLD_W, (stone_uvs[i][1] - stone_uvs[j][1]) * MAP_WORLD_H)
        for i in range(LEVEL_COUNT) for j in range(i + 1, LEVEL_COUNT)
    )
    print(f"Min pairwise stone spacing: {min_d_px:.1f} corridor px")

    # Compute 26 continuous river spans:
    #   Span lv (1..25): Stone lv -> Stone lv+1.
    #   Span 26:         Stone 26 -> Shrine (u=0.5000, v=SHRINE_V)
    # Note: 5-wire half-width at full flat spread is ~2.0 * MAP_STAFF_GAP / 402 ~ 0.0225 col_w
    d_edge_max = 0.036  # max half-ribbon lateral reach in col_w units
    spans = []
    anchor_sides = []  # +1 river-right or -1 river-left shoulder for each stone's glowing anchor column/tree

    for lv in range(1, LEVEL_COUNT + 1):
        a_start = stone_arcs[lv - 1]
        a_end = tot_arc if lv == LEVEL_COUNT else stone_arcs[lv]
        span_len = max(1e-4, a_end - a_start)

        knots = []
        raw_scales = []
        for k in range(RIVER_SPAN_SEGS + 1):
            frac = k / RIVER_SPAN_SEGS
            ta = a_start + frac * span_len
            j = int(np.argmin(np.abs(arc_d - ta)))
            # Corridor-normalized x matching MAP_NODE_NORMS.x.
            cx_norm = pano_u_to_corr_x(float(u_d[j]))
            vy = float(v_d[j])
            tx = float(tx_d[j])
            ty = float(ty_d[j])
            hw_corr = float(hwd[j]) * MAP_PANO_MULT  # half-width in col_w units
            kap = abs(float(kappa_d[j]))
            # Guarantee 1 - |kappa| * d >= 0.35 AND stay cleanly within 0.85 * painted river half-width
            d_safe = min(0.60 / (kap + 1e-4), 0.88 * hw_corr)
            r_scale = max(0.45, min(1.0, d_safe / d_edge_max))
            raw_scales.append(r_scale)
            knots.append({
                "x": cx_norm,
                "v": vy,
                "tx": tx,
                "ty": ty,
                "half_w": hw_corr,
                "ribbon_scale": r_scale,
            })
        # Smooth ribbon_scale with 3-tap blur so wire spacing breathes softly around bends
        for k in range(1, RIVER_SPAN_SEGS):
            knots[k]["ribbon_scale"] = 0.25 * raw_scales[k - 1] + 0.50 * raw_scales[k] + 0.25 * raw_scales[k + 1]

        spans.append({
            "lv": lv,
            "arc_len_corr": span_len,
            "knots": knots,
        })

        # Pick clean shoulder side for stone `lv`'s glowing anchor column/tree:
        # Place it on the outer/back flank away from the river bend interior (or gently alternating)
        j0 = int(np.argmin(np.abs(arc_d - a_start)))
        # Keep away from outer edges and away from tight inner bend
        k_signed = float(kappa_d[j0])
        if abs(k_signed) > 0.45:
            side = -1.0 if k_signed > 0 else 1.0  # outer bank of curve
        else:
            side = 1.0 if (lv % 2 == 1) else -1.0
        anchor_sides.append(side)

    # Also bake a clean 128-entry v-lookup table for map_river_x_at(v) (v in [SHRINE_V .. 1.0])
    # so MapPanRail and cutouts query painted river x(v) in O(1).
    v_samples = np.linspace(SHRINE_V, 1.0, 128)
    # v_d is strictly decreasing from 1.0 down to SHRINE_V; flip for np.interp
    v_asc = v_d[::-1]
    u_asc = u_d[::-1]
    x_corr_table = [pano_u_to_corr_x(float(np.interp(vs, v_asc, u_asc))) for vs in v_samples]

    return {
        "stone_uvs": stone_uvs,
        "stone_norms": [(pano_u_to_corr_x(u), v) for u, v in stone_uvs],
        "seam_uvs": seam_uvs,
        "seam_norms": [(pano_u_to_corr_x(u), v) for u, v in seam_uvs],
        "spans": spans,
        "anchor_sides": anchor_sides,
        "v_table_min": SHRINE_V,
        "v_table_max": 1.0,
        "x_corr_table": x_corr_table,
        "u_dense": u_d,
        "v_dense": v_d,
        "stage_imgs": stage_imgs,
    }


def emit_river_path_sx(data: dict) -> str:
    lines = [
        "// Auto-generated by tools/map_cutouts/bake_river_path.py from the painted 5-stage watercolor rivers.",
        "// Exact C1 arc-length-uniform Hermite centerline tables for all 26 spans + O(1) river-x lookup.",
        "",
        "@import \"modules/std.sx\";",
        "@import \"modules/std/math.sx\";",
        "@import \"levels.sx\";",
        "",
        f"RIVER_SPAN_SEGS    :: {RIVER_SPAN_SEGS};",
        "RIVER_SPAN_SAMPLES :: RIVER_SPAN_SEGS + 1;",
        "RIVER_LOOKUP_N     :: 128;",
        f"RIVER_LOOKUP_V_MIN :f32: {data['v_table_min']:.6f};",
        f"RIVER_LOOKUP_V_MAX :f32: {data['v_table_max']:.6f};",
        "",
        "RiverKnot :: struct {",
        "    // Corridor-normalized x (same coordinate space as MAP_NODE_NORMS.x) and map v in [0..1].",
        "    x: f32;",
        "    v: f32;",
        "    // Unit upstream flow tangent in isotropic corridor-width space (ty < 0 moving up toward Shrine).",
        "    tx: f32;",
        "    ty: f32;",
        "    // Painted river half-width in corridor-width units.",
        "    half_w: f32;",
        "    // Pre-baked anti-pinch lateral ribbon scale in [0.45, 1.0].",
        "    ribbon_scale: f32;",
        "}",
        "",
        "RiverSpanPath :: struct {",
        "    // Exact arc length of this span in isotropic corridor-width units.",
        "    arc_len_corr: f32;",
        "    knots: [RIVER_SPAN_SAMPLES]RiverKnot;",
        "}",
        "",
        "// Side (+1 right, -1 left) on each stone's upper shoulder where its glowing anchor column/tree stands.",
        "RIVER_ANCHOR_SIDES : [LEVEL_COUNT]f32 : .[",
    ]
    sides_str = ", ".join(f"{s:.1f}" for s in data["anchor_sides"])
    lines.append(f"    {sides_str},")
    lines.append("];")
    lines.append("")
    lines.append("// Uniform v-table [RIVER_LOOKUP_V_MIN .. RIVER_LOOKUP_V_MAX] -> corridor-normalized river center x.")
    lines.append("RIVER_CENTER_X_TABLE : [RIVER_LOOKUP_N]f32 : .[")
    row = []
    for i, xv in enumerate(data["x_corr_table"]):
        row.append(f"{xv:.4f}")
        if len(row) == 8 or i == len(data["x_corr_table"]) - 1:
            lines.append("    " + ", ".join(row) + ",")
            row = []
    lines.append("];")
    lines.append("")
    lines.append("// Exact corridor-normalized x of the painted river centerline at vertical coordinate `v`.")
    lines.append("river_center_x_at_v :: (v: f32) -> f32 {")
    lines.append("    t := math.clamp((v - RIVER_LOOKUP_V_MIN) / (RIVER_LOOKUP_V_MAX - RIVER_LOOKUP_V_MIN), 0.0, 1.0);")
    lines.append("    f := t * ((RIVER_LOOKUP_N - 1) as f32);")
    lines.append("    i := math.clamp(math.floor(f) as i64, 0, RIVER_LOOKUP_N - 2);")
    lines.append("    a := f - (i as f32);")
    lines.append("    math.lerp(RIVER_CENTER_X_TABLE[i], RIVER_CENTER_X_TABLE[i + 1], a)")
    lines.append("}")
    lines.append("")
    lines.append("// Exact C1 painted river centerline spans: index (lv - 1) connects Stone lv -> Stone lv+1 (and Stone 26 -> Shrine).")
    lines.append("RIVER_SPAN_PATHS : [LEVEL_COUNT]RiverSpanPath : .[")
    for sp in data["spans"]:
        lines.append(f"    .{{ // Span {sp['lv']}")
        lines.append(f"        arc_len_corr = {sp['arc_len_corr']:.5f},")
        lines.append("        knots = .[")
        for k in sp["knots"]:
            lines.append(
                f"            .{{ x = {k['x']:.5f}, v = {k['v']:.5f}, tx = {k['tx']:.5f}, ty = {k['ty']:.5f}, "
                f"half_w = {k['half_w']:.5f}, ribbon_scale = {k['ribbon_scale']:.4f} }},"
            )
        lines.append("        ],")
        lines.append("    },")
    lines.append("];")
    lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", type=Path, required=True)
    args = ap.parse_args()

    data = build_global_river_spline(args.sources)
    OUT_SX.write_text(emit_river_path_sx(data))

    # Save JSON for build_stage_art.py + map_zoom.sx update
    bp_dir = args.sources.parent / "blueprints"
    bp_dir.mkdir(parents=True, exist_ok=True)
    export_json = {
        "stone_norms": data["stone_norms"],
        "stone_uvs": data["stone_uvs"],
        "seam_norms": data["seam_norms"],
        "seam_uvs": data["seam_uvs"],
        "v_table_min": data["v_table_min"],
        "v_table_max": data["v_table_max"],
        "x_corr_table": data["x_corr_table"],
    }
    (bp_dir / "baked_river_geometry.json").write_text(json.dumps(export_json, indent=2))

    # Render verification overlay on stitched stone stages.
    stacked = np.vstack([data["stage_imgs"][4], data["stage_imgs"][3], data["stage_imgs"][2], data["stage_imgs"][1], data["stage_imgs"][0]])
    im = Image.fromarray(stacked)
    W, H = im.size
    draw = ImageDraw.Draw(im)

    def uv_to_px(u: float, v: float) -> tuple[float, float]:
        return (u * W, (v - 1.0 / 6.0) / (5.0 / 6.0) * H)

    # Draw golden centerline + ribbon width bounds
    pts = [uv_to_px(float(u), float(v)) for u, v in zip(data["u_dense"][::8], data["v_dense"][::8])]
    draw.line(pts, fill=(255, 232, 120), width=5)

    # Draw all 26 rocks + anchor column shoulder markers
    for idx, (u, v) in enumerate(data["stone_uvs"]):
        px, py = uv_to_px(u, v)
        draw.ellipse([px - 11, py - 11, px + 11, py + 11], fill=(255, 196, 56), outline=(55, 32, 12), width=3)
        draw.text((px + 14, py - 6), str(idx + 1), fill=(255, 255, 255))

    prev_path = args.sources.parent / "previews/baked_river_and_26_rocks_verify.jpg"
    im.resize((720, 1800), Image.Resampling.LANCZOS).save(prev_path, quality=92)
    print("MAP_NODE_NORMS:")
    for i, (nx, ny) in enumerate(data["stone_norms"]):
        print(f"    .{{ x = {nx: .4f}, y = {ny:.4f} }}, // {i + 1}")
    print("MAP_GATE_PASS_NORMS:")
    for nx, ny in data["seam_norms"]:
        print(f"    .{{ x = {nx: .4f}, y = {ny:.4f} }},")
    print(f"Wrote {OUT_SX} ({OUT_SX.stat().st_size // 1024} KiB) and preview {prev_path}")


if __name__ == "__main__":
    main()
