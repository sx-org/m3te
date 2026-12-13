#!/usr/bin/env python3
"""Build 6-stage watercolor ground tiles, RGBA pop-up cutout atlases, zoom/ext maps,
and src/game/map_cutouts_data.sx from the 6 high-detail ground plates and 6 cutout sprite sheets.

Usage:
    /opt/homebrew/bin/uv run --with pillow --with numpy --with opencv-python-headless \
        python3 tools/map_cutouts/build_stage_art.py --sources <dir_with_ground_and_cutouts>
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

REPO_ROOT = Path(__file__).resolve().parents[2]
MAP_DIR = REPO_ROOT / "assets" / "map"
DATA_SX_PATH = REPO_ROOT / "src" / "game" / "map_cutouts_data.sx"

STAGE_COUNT = 6
STAGE_TILE_PX = 2048
STAGE_W_PX = STAGE_TILE_PX * 2  # 4096
STAGE_H_PX = STAGE_TILE_PX      # 2048

# Exact world coordinate system from src/game/map_zoom.sx
MAP_CORRIDOR_W = 768.0
MAP_PANO_MULT = 2688.0 / 768.0  # 3.5
MAP_WORLD_W = 2688.0
MAP_ASPECT = 13.0
MAP_WORLD_H = MAP_CORRIDOR_W * MAP_ASPECT  # 9984.0

# Exact MAP_NODE_NORMS from src/game/map_zoom.sx (nx in center corridor, ny in [0,1] top->bot)
MAP_NODE_NORMS: list[tuple[float, float]] = [
    (0.3255, 0.9733), (0.5223, 0.9393), (0.5223, 0.9053), (0.7191, 0.8713),
    (0.4427, 0.8213), (0.3062, 0.7998), (0.2867, 0.7783), (0.3997, 0.7568),
    (0.3802, 0.7352), (0.5166, 0.7137), (0.5362, 0.6922),
    (0.4297, 0.6547), (0.5889, 0.6296), (0.6003, 0.6044), (0.7739, 0.5793),
    (0.7625, 0.5542), (0.6033, 0.5291),
    (0.3255, 0.4880), (0.5643, 0.4503), (0.4603, 0.4127), (0.6991, 0.3750),
    (0.3385, 0.3213), (0.4788, 0.2971), (0.4898, 0.2729), (0.6435, 0.2486),
    (0.6656, 0.2244),
]

MAP_GATE_PASS_NORMS: list[tuple[float, float]] = [
    (0.7191, 0.8373),  # Gate 0: Winter -> Spring (gv = 5/6)
    (0.6850, 0.6707),  # Gate 1: Spring -> Summer (gv = 4/6)
    (0.5804, 0.5040),  # Gate 2: Summer -> Autumn (gv = 3/6)
    (0.5950, 0.3373),  # Gate 3: Autumn -> Sky    (gv = 2/6)
    (0.4872, 0.1707),  # Gate 4: Sky -> Stars     (gv = 1/6, framed around Shrine)
]

SHRINE_NORM = (0.4872, 0.1867)

STAGE_ZONES = [
    "winter_gorge",     # Stage 1 (st=0)
    "sakura_bend",      # Stage 2 (st=1)
    "summer_orchard",   # Stage 3 (st=2)
    "autumn_terraces",  # Stage 4 (st=3)
    "sky_rapids",       # Stage 5 (st=4)
    "sky_rapids",       # Stage 6 (st=5)
]

# Indices (0..9, row-major: top 0..1, mid 2..5, bot 6..9) whose interior pure-white gaps should be punched transparent.
STAGE_HOLE_INDICES: dict[int, set[int]] = {
    0: set(),        # Winter: solid snow/pines/rocks
    1: {4, 7},       # Spring: twin sakura trunk gap & arching wooden footbridge railings/arch
    2: set(),        # Summer: lush solid foliage/walls
    3: {3, 4, 6},    # Autumn: golden poplar trunk gaps, grapevine trellis arbor & wooden vineyard fence
    4: {4},          # Sky: carved stone shrine archway
    5: {3, 8},       # Stars: crescent moon filigree & gold astrolabe rings
}


def nx_to_pano_u(nx: float) -> float:
    return 0.5 + (nx - 0.5) / MAP_PANO_MULT


def stage_v_span(st: int) -> tuple[float, float]:
    return (1.0 - (st + 1.0) / STAGE_COUNT, 1.0 - st / STAGE_COUNT)


def stage_of_v(v: float) -> int:
    pos = (1.0 - max(0.0, min(1.0, v))) * STAGE_COUNT
    return max(0, min(STAGE_COUNT - 1, int(math.floor(pos))))


def build_river_polyline() -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = [(nx_to_pano_u(0.30), 1.0)]
    stage_last_nodes = {3: 0, 10: 1, 16: 2, 20: 3}
    for idx, (nx, ny) in enumerate(MAP_NODE_NORMS):
        pts.append((nx_to_pano_u(nx), ny))
        if idx in stage_last_nodes:
            gx, gy = MAP_GATE_PASS_NORMS[stage_last_nodes[idx]]
            pts.append((nx_to_pano_u(gx), gy))
    pts.append((nx_to_pano_u(SHRINE_NORM[0]), SHRINE_NORM[1]))
    pts.sort(key=lambda p: p[1])  # ascending v (top -> bottom)
    return pts


RIVER_POLY = build_river_polyline()
RIVER_V_TABLE: tuple[float, float, list[float]] | None = None


def load_baked_river_geometry(sources_dir: Path) -> None:
    """If baked_river_geometry.json exists alongside sources, override MAP_NODE_NORMS,
    MAP_GATE_PASS_NORMS, SHRINE_NORM, and exact river_u_at(v) with the painted river centerline."""
    global MAP_NODE_NORMS, MAP_GATE_PASS_NORMS, SHRINE_NORM, RIVER_POLY, RIVER_V_TABLE
    bp_json = sources_dir.parent / "blueprints" / "baked_river_geometry.json"
    if not bp_json.exists():
        return
    d = json.loads(bp_json.read_text())
    MAP_NODE_NORMS = [(float(x), float(y)) for x, y in d["stone_norms"]]
    seams = [(float(x), float(y)) for x, y in d["seam_norms"]]
    MAP_GATE_PASS_NORMS = seams + [(0.5000, 0.1707)]
    SHRINE_NORM = (0.5000, 0.1867)
    RIVER_V_TABLE = (float(d["v_table_min"]), float(d["v_table_max"]), [float(x) for x in d["x_corr_table"]])
    RIVER_POLY = build_river_polyline()
    print(f"    Loaded baked river geometry ({len(MAP_NODE_NORMS)} stones, {len(d['x_corr_table'])} centerline samples)")


def river_u_at(v: float) -> float:
    if RIVER_V_TABLE is not None:
        vmin, vmax, xtab = RIVER_V_TABLE
        t = max(0.0, min(1.0, (v - vmin) / max(1e-6, vmax - vmin)))
        f = t * (len(xtab) - 1)
        i = max(0, min(len(xtab) - 2, int(math.floor(f))))
        a = f - i
        nx = xtab[i] * (1.0 - a) + xtab[i + 1] * a
        return nx_to_pano_u(nx)
    if v <= RIVER_POLY[0][1]:
        return RIVER_POLY[0][0]
    if v >= RIVER_POLY[-1][1]:
        return RIVER_POLY[-1][0]
    for i in range(len(RIVER_POLY) - 1):
        u0, v0 = RIVER_POLY[i]
        u1, v1 = RIVER_POLY[i + 1]
        if v0 <= v <= v1:
            t = (v - v0) / max(1e-6, v1 - v0)
            return u0 + (u1 - u0) * t
    return 0.5


def river_u_band(v: float, half_dv: float = 0.015) -> tuple[float, float]:
    """Min and max panoramic river u across [v - half_dv, v + half_dv] so cutouts clear horizontal passes too."""
    us = [river_u_at(v + d) for d in np.linspace(-half_dv, half_dv, 13)]
    return (min(us), max(us))


def boost_watercolor_vibrance(img: Image.Image, sat: float = 1.14, contrast: float = 1.04) -> Image.Image:
    """Gentle vibrance boost so hues remain luminous after board_view.sx apply_moody_map_grade."""
    img = ImageEnhance.Color(img).enhance(sat)
    img = ImageEnhance.Contrast(img).enhance(contrast)
    return img


def add_subtle_paper_tooth(arr: np.ndarray, seed: int, strength: float = 3.2) -> np.ndarray:
    """Add delicate cold-press watercolor paper grain at 4096x2048 so upscales look crisp & painterly."""
    rng = np.random.default_rng(seed)
    h, w, _ = arr.shape
    # Multi-scale fine paper grain
    g_lo = rng.normal(0.0, 1.0, (h // 4, w // 4)).astype(np.float32)
    g_lo = cv2.resize(g_lo, (w, h), interpolation=cv2.INTER_LINEAR)
    g_hi = rng.normal(0.0, 0.55, (h // 2, w // 2)).astype(np.float32)
    g_hi = cv2.resize(g_hi, (w, h), interpolation=cv2.INTER_LINEAR)
    grain = (g_lo * 0.65 + g_hi * 0.35) * strength
    out = arr.astype(np.float32) + grain[:, :, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def build_ground_tiles(sources_dir: Path, preview_dir: Path | None) -> list[np.ndarray]:
    """Upscale, enhance, cross-blend boundaries between stages, split into 2048x2048 tiles, and
    generate matching world_map.jpg, world_map_blur.jpg, world_map_top_ext.jpg, world_map_bot_ext.jpg."""
    plates: list[np.ndarray] = []
    for st in range(STAGE_COUNT):
        src_path = sources_dir / f"ground_{st + 1}.jpg"
        im = Image.open(src_path).convert("RGB")
        im = im.resize((STAGE_W_PX, STAGE_H_PX), Image.Resampling.LANCZOS)
        # Subtle crispness so fine-liner ink survives upscaling cleanly
        im = im.filter(ImageFilter.UnsharpMask(radius=1.6, percent=55, threshold=3))
        im = boost_watercolor_vibrance(im, sat=1.12 if st < 5 else 1.15, contrast=1.03)
        arr = add_subtle_paper_tooth(np.array(im, dtype=np.uint8), seed=101 + st * 37, strength=2.6)
        plates.append(arr)

    # Organic wavy cross-blend at each stage join: top of stage `st` (y=0) <-> bottom of stage `st+1` (y=H-1).
    band = 104
    xs = np.linspace(0.0, 1.0, STAGE_W_PX, dtype=np.float32)
    for st in range(STAGE_COUNT - 1):
        low = plates[st].astype(np.float32)      # lower stage (below join); its y=0..band touches join
        high = plates[st + 1].astype(np.float32) # upper stage (above join); its y=H-band..H touches join

        # Gentle organic modulation of blend width so no ruler-straight line can appear.
        wobble = 1.0 + 0.14 * np.sin(xs * math.tau * 3.0 + st * 1.7) + 0.08 * np.sin(xs * math.tau * 7.0 + st * 0.9)
        band_x = np.clip(band * wobble, 64.0, band * 1.25)

        # Boundary target is the 50/50 mix of low's top rows (flipped) and high's bottom rows.
        low_edge = low[:band, :, :]
        high_edge = high[STAGE_H_PX - band :, :, :]

        # At d=0 (exact join line): low_out[0] == high_out[H-1] == 0.5 * (low[0] + high[H-1])
        # As d increases away from join, weight decays smoothly from 0.5 -> 0.0.
        y_idx = np.arange(band, dtype=np.float32)[:, None]
        t_low = np.clip(y_idx / band_x[None, :], 0.0, 1.0)
        w_low = 0.5 * (1.0 - (t_low * t_low * (3.0 - 2.0 * t_low)))  # 0.5 at y=0, 0.0 at y=band

        # Match distance from join for the opposite plate: row d in low mixes with row (H-1-d) in high.
        low_new = low_edge * (1.0 - w_low[:, :, None]) + high_edge[::-1, :, :] * w_low[:, :, None]

        d_high = (band - 1 - np.arange(band, dtype=np.float32))[:, None]
        t_high = np.clip(d_high / band_x[None, :], 0.0, 1.0)
        w_high = 0.5 * (1.0 - (t_high * t_high * (3.0 - 2.0 * t_high)))  # 0.5 at y=H-1, 0.0 at y=H-band
        high_new = high_edge * (1.0 - w_high[:, :, None]) + low_edge[::-1, :, :] * w_high[:, :, None]

        plates[st][:band, :, :] = np.clip(low_new, 0, 255).astype(np.uint8)
        plates[st + 1][STAGE_H_PX - band :, :, :] = np.clip(high_new, 0, 255).astype(np.uint8)

    # Save 2 tiles of 2048x2048 per stage
    MAP_DIR.mkdir(parents=True, exist_ok=True)
    for st in range(STAGE_COUNT):
        arr = plates[st]
        for half in range(2):
            x0 = half * STAGE_TILE_PX
            tile_im = Image.fromarray(arr[:, x0 : x0 + STAGE_TILE_PX, :], mode="RGB")
            out_path = MAP_DIR / f"stage_{st + 1}_ground_{half}.jpg"
            tile_im.save(out_path, format="JPEG", quality=88, optimize=True, progressive=True)

    # Build matching composite world_map.jpg (2688x3098) & world_map_blur.jpg (896x1033) for zoom/board backdrop
    strip_h = 516  # 6 * 516 = 3096 -> resize cleanly to 3098
    stacked = np.vstack([
        np.array(Image.fromarray(plates[st]).resize((2688, strip_h), Image.Resampling.LANCZOS))
        for st in reversed(range(STAGE_COUNT))  # top=Stage 6, bottom=Stage 1
    ])
    full_im = Image.fromarray(stacked, mode="RGB").resize((2688, 3098), Image.Resampling.LANCZOS)
    full_im.save(MAP_DIR / "world_map.jpg", format="JPEG", quality=88, optimize=True, progressive=True)

    blur_im = full_im.resize((896, 1033), Image.Resampling.LANCZOS).filter(ImageFilter.GaussianBlur(radius=11.0))
    blur_im.save(MAP_DIR / "world_map_blur.jpg", format="JPEG", quality=84, optimize=True)

    # Build seamless world_map_top_ext.jpg (2688x1512) extending Stage 6 Stars upward into tranquil cosmos
    s6_top = Image.fromarray(plates[5][:620, :, :], mode="RGB").resize((2688, 504), Image.Resampling.LANCZOS)
    s6_arr = np.array(s6_top, dtype=np.float32)
    ext_h = 1512
    top_ext = np.zeros((ext_h, 2688, 3), dtype=np.float32)
    # Deep twilight indigo sky gradient (matches top edge of Stage 6 cleanly)
    mean_top = s6_arr[:24, :, :].mean(axis=(0, 1))
    zenith = np.array([18.0, 22.0, 56.0], dtype=np.float32)
    y_norm = np.linspace(0.0, 1.0, ext_h, dtype=np.float32)[:, None, None]
    top_ext[:] = zenith * (1.0 - y_norm) + mean_top * y_norm
    # Mirror-blend top 504 rows of Stage 6 onto the bottom of top_ext.
    mir = s6_arr[::-1, :, :]
    fade = np.linspace(0.0, 1.0, 504, dtype=np.float32)[:, None, None]
    fade = fade * fade * (3.0 - 2.0 * fade)
    top_ext[ext_h - 504 :, :, :] = top_ext[ext_h - 504 :, :, :] * (1.0 - fade) + mir * fade
    # Sprinkle subtle watercolor stars in upper cosmos
    rng = np.random.default_rng(777)
    for _ in range(420):
        sx = int(rng.integers(8, 2680))
        sy = int(rng.integers(8, ext_h - 140))
        br = float(rng.uniform(0.35, 1.0))
        r = int(rng.choice([1, 1, 1, 2]))
        col = np.array([248.0, 240.0, 205.0]) * br + top_ext[sy, sx] * (1.0 - br)
        cv2.circle(top_ext, (sx, sy), r, col.tolist(), -1, lineType=cv2.LINE_AA)
    top_ext_u8 = add_subtle_paper_tooth(np.clip(top_ext, 0, 255).astype(np.uint8), seed=808, strength=2.2)
    Image.fromarray(top_ext_u8, mode="RGB").save(MAP_DIR / "world_map_top_ext.jpg", format="JPEG", quality=88, optimize=True)

    # Build seamless world_map_bot_ext.jpg (2688x503) extending Stage 1 Winter downward into glacial frost
    s1_bot = Image.fromarray(plates[0][STAGE_H_PX - 620 :, :, :], mode="RGB").resize((2688, 503), Image.Resampling.LANCZOS)
    s1_arr = np.array(s1_bot, dtype=np.float32)
    mir_bot = s1_arr[::-1, :, :]
    mist_col = np.array([204.0, 220.0, 238.0], dtype=np.float32)
    yb = np.linspace(0.0, 1.0, 503, dtype=np.float32)[:, None, None]
    fb = yb * yb * (3.0 - 2.0 * yb) * 0.78
    bot_ext = mir_bot * (1.0 - fb) + mist_col * fb
    bot_ext_u8 = add_subtle_paper_tooth(np.clip(bot_ext, 0, 255).astype(np.uint8), seed=909, strength=2.2)
    Image.fromarray(bot_ext_u8, mode="RGB").save(MAP_DIR / "world_map_bot_ext.jpg", format="JPEG", quality=88, optimize=True)

    if preview_dir is not None:
        # Save vertical stitched full-map preview so seams & river flow can be inspected visually
        mini = full_im.resize((720, 1800), Image.Resampling.LANCZOS)
        mini.save(preview_dir / "ground_stitched_preview.jpg", format="JPEG", quality=88)

    return plates


@dataclass
class ExtractedProp:
    stage: int
    index: int
    rgba: np.ndarray  # H x W x 4 uint8


def extract_sheet_props(sheet_path: Path, stage_idx: int) -> list[ExtractedProp]:
    """Extract all 10 isolated watercolor cutouts from a pure-white 3-row sprite sheet."""
    im = Image.open(sheet_path).convert("RGB")
    im = boost_watercolor_vibrance(im, sat=1.12 if stage_idx < 5 else 1.14, contrast=1.03)
    rgb = np.array(im, dtype=np.uint8)
    h, w, _ = rgb.shape

    dist_white = np.linalg.norm(255.0 - rgb.astype(np.float32), axis=2)

    # Build a leak-proof silhouette mask: anything clearly off-white is ink/paint.
    # Slight closing bridges 1-2px JPEG gaps in delicate snow/cloud outlines.
    non_bg = (dist_white > 16.0).astype(np.uint8)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closed = cv2.morphologyEx(non_bg, cv2.MORPH_CLOSE, k3)

    # Flood-fill exterior white from a 1px white border around the whole sheet.
    padded = cv2.copyMakeBorder(closed, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    ff = padded.copy()
    mask = np.zeros((h + 4, w + 4), dtype=np.uint8)
    cv2.floodFill(ff, mask, (0, 0), 2)
    exterior = (ff[1:-1, 1:-1] == 2).astype(np.uint8)
    solid = (1 - exterior).astype(np.uint8)

    # Connected components of solid objects
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(solid, connectivity=8)
    major = []
    minor = []
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area >= 1400:
            major.append(lbl)
        elif area >= 12:
            minor.append(lbl)

    if len(major) != 10:
        raise RuntimeError(
            f"Stage {stage_idx + 1} expected 10 major props, found {len(major)} "
            f"(areas={sorted([int(stats[l, cv2.CC_STAT_AREA]) for l in major], reverse=True)})"
        )

    # Merge tiny detached wisps/petals (like wind curls near Stage 5 clouds) into nearest major prop within 34px.
    merged_labels = labels.copy()
    for ml in minor:
        mx, my, mw, mh, _ = stats[ml]
        mcx, mcy = mx + mw * 0.5, my + mh * 0.5
        best_lbl = None
        best_dist = 36.0
        for jl in major:
            jx, jy, jw, jh, _ = stats[jl]
            dx = max(0.0, max(jx - mcx, mcx - (jx + jw)))
            dy = max(0.0, max(jy - mcy, mcy - (jy + jh)))
            d = math.hypot(dx, dy)
            if d < best_dist:
                best_dist = d
                best_lbl = jl
        if best_lbl is not None:
            merged_labels[labels == ml] = best_lbl
        else:
            merged_labels[labels == ml] = 0

    # Sort major props into 3 horizontal rows (2 top, 4 middle, 4 bottom), left-to-right within each row.
    major_sorted_y = sorted(major, key=lambda l: float(centroids[l][1]))
    row0 = sorted(major_sorted_y[0:2], key=lambda l: float(centroids[l][0]))
    row1 = sorted(major_sorted_y[2:6], key=lambda l: float(centroids[l][0]))
    row2 = sorted(major_sorted_y[6:10], key=lambda l: float(centroids[l][0]))
    ordered = row0 + row1 + row2

    hole_set = STAGE_HOLE_INDICES.get(stage_idx, set())
    props: list[ExtractedProp] = []

    for prop_idx, lbl in enumerate(ordered):
        ys, xs = np.where(merged_labels == lbl)
        pad = 4
        y0 = max(0, int(ys.min()) - pad)
        y1 = min(h, int(ys.max()) + 1 + pad)
        x0 = max(0, int(xs.min()) - pad)
        x1 = min(w, int(xs.max()) + 1 + pad)

        sub_rgb = rgb[y0:y1, x0:x1, :].copy()
        sub_dist = dist_white[y0:y1, x0:x1]
        sub_fg = (merged_labels[y0:y1, x0:x1] == lbl).astype(np.uint8)

        # Punch explicit interior transparent archways/fence gaps/astrolabe openings.
        if prop_idx in hole_set:
            inner_white = ((sub_fg > 0) & (sub_dist < 17.0)).astype(np.uint8)
            hl_n, hl_lbl, hl_stats, _ = cv2.connectedComponentsWithStats(inner_white, connectivity=4)
            for hl in range(1, hl_n):
                if hl_stats[hl, cv2.CC_STAT_AREA] >= 28:
                    sub_fg[hl_lbl == hl] = 0

        # Smooth anti-aliased edge ramp + inward color-bleed decontamination to eliminate white halo
        # around intricate grass, rose petals, and foliage silhouettes.
        sub_ext = (1 - sub_fg).astype(np.uint8)
        # Slightly tighten the silhouette by eroding bright near-white fringe pixels on the outer 1px rim
        dil_ext1 = cv2.dilate(sub_ext, k3, iterations=1)
        fringe_cut = (sub_fg > 0) & (dil_ext1 > 0) & (sub_dist < (28.0 if stage_idx in (0, 4) else 44.0))
        sub_fg[fringe_cut] = 0
        sub_ext = (1 - sub_fg).astype(np.uint8)

        dil_ext = cv2.dilate(sub_ext, k3, iterations=1)
        dil_fg = cv2.dilate(sub_fg, k3, iterations=1)
        rim = (dil_ext > 0) & (dil_fg > 0)

        alpha_f = sub_fg.astype(np.float32)
        ramp_lo = 12.0 if stage_idx in (0, 4) else 20.0
        ramp_span = 34.0 if stage_idx in (0, 4) else 46.0
        soft_ramp = np.clip((sub_dist - ramp_lo) / ramp_span, 0.0, 1.0)
        alpha_f = np.where(rim, np.minimum(alpha_f, soft_ramp) if stage_idx in (0, 4) else soft_ramp, alpha_f)
        alpha_blur = cv2.GaussianBlur(alpha_f, (0, 0), 0.55)
        alpha_f = np.where(rim, alpha_blur, alpha_f)
        alpha_f = np.where(sub_ext > 0, np.where(rim, np.minimum(alpha_f, soft_ramp), 0.0), alpha_f)

        # Pull clean interior ink/paint RGB outward onto the 2px rim so zero white background fringe survives.
        rgb_f = sub_rgb.astype(np.float32)
        core_fg = cv2.erode(sub_fg, k3, iterations=2)
        if core_fg.any():
            # Distance transform on inverted core gives nearest clean interior pixel index for every rim pixel.
            _, labels_dt = cv2.distanceTransformWithLabels(
                (1 - core_fg).astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
            )
            core_ys, core_xs = np.where(core_fg > 0)
            # OpenCV pixel labels are 1-based indices into raster-order zero pixels of the input (i.e. core_fg > 0).
            lbl_idx = np.clip(labels_dt - 1, 0, len(core_ys) - 1)
            nearest_rgb = rgb_f[core_ys[lbl_idx], core_xs[lbl_idx], :]
            edge_zone = (alpha_f > 0.01) & (core_fg == 0)
            # Un-premultiply first, then blend gently toward nearest clean interior pigment where whitish
            a_safe = np.maximum(alpha_f, 0.30)[:, :, None]
            unpre = np.clip((rgb_f - (1.0 - alpha_f[:, :, None]) * 255.0) / a_safe, 0.0, 255.0)
            # Stronger pull on Stages 1,2,3,5 (non-snow/cloud) to kill white bloom on rose walls & grass
            pull = np.where(alpha_f < 0.85, 0.72, 0.35 if stage_idx not in (0, 4) else 0.12)[:, :, None]
            rgb_clean = np.where(edge_zone[:, :, None], unpre * (1.0 - pull) + nearest_rgb * pull, rgb_f)
        else:
            rgb_clean = rgb_f
        rgb_clean = np.where(alpha_f[:, :, None] <= 0.02, 0.0, rgb_clean)

        rgba = np.dstack([
            np.clip(rgb_clean, 0, 255).astype(np.uint8),
            np.clip(alpha_f * 255.0, 0, 255).astype(np.uint8),
        ])

        # Tight crop to non-zero alpha + 1px transparent border
        nz = np.where(rgba[:, :, 3] > 6)
        cy0, cy1 = max(0, int(nz[0].min()) - 1), min(rgba.shape[0], int(nz[0].max()) + 2)
        cx0, cx1 = max(0, int(nz[1].min()) - 1), min(rgba.shape[1], int(nz[1].max()) + 2)
        cropped = rgba[cy0:cy1, cx0:cx1, :].copy()

        # Softly feather wide flat grass/snow saucer bases with subtle contact AO.
        ch, cw, _ = cropped.shape
        if ch > 28:
            # Trim hard straight horizontal bottom border line if present
            bot_cov = float((cropped[-4:, :, 3] > 180).mean())
            if prop_idx in (0, 1) or stage_idx in (0, 4, 5) or bot_cov > 0.50:
                trim_bot = 4 if (stage_idx in (0, 4, 5) or prop_idx in (0, 1)) else 2
                if ch > trim_bot + 16:
                    cropped = cropped[:-trim_bot, :, :]
                    ch = cropped.shape[0]
            # Trim 2px straight outer vertical cut-line on gate ridges (prop 0 left, prop 1 right)
            if prop_idx == 0 and cw > 24:
                cropped = cropped[:, 2:, :]
                cw = cropped.shape[1]
            elif prop_idx == 1 and cw > 24:
                cropped = cropped[:, :-2, :]
                cw = cropped.shape[1]

            # Organic radial+vertical base feather: tuck outer lower mound edges & softly melt bottom rows
            is_gate_prop = prop_idx in (0, 1)
            band_frac = 0.19 if is_gate_prop else 0.24
            fade_h = max(12, min(int(round(ch * band_frac)), ch // 3))
            xs_w = np.linspace(0.0, 1.0, cw, dtype=np.float32)
            # Distance from horizontal center (0 at center trunk/wall, 1 at outer mound tails)
            edge_r = np.abs(xs_w - 0.5) * 2.0
            wave = 1.0 + 0.14 * np.sin(xs_w * math.tau * 3.0 + prop_idx) + 0.08 * np.sin(xs_w * math.tau * 7.0)
            # Outer mound tails feather higher than the central trunk or plinth.
            corner_boost = (1.0 + (0.25 if is_gate_prop else 0.72) * (edge_r ** 1.8)) * wave
            y_dist = np.arange(fade_h - 1, -1, -1, dtype=np.float32)[:, None]  # fade_h-1 at top -> 0 at bottom
            eff_band = np.maximum(3.0, (fade_h * (0.68 if not is_gate_prop else 0.80)) * corner_boost[None, :])
            t = np.clip(y_dist / eff_band, 0.0, 1.0)
            t = t * t * (3.0 - 2.0 * t)
            cropped[-fade_h:, :, 3] = np.clip(
                cropped[-fade_h:, :, 3].astype(np.float32) * t, 0, 255
            ).astype(np.uint8)
            # Subtle ground contact darkening right along the seated roots (except glowing Stage 6 Stars)
            if stage_idx < 5:
                ao = 1.0 - 0.14 * (1.0 - t) * (1.0 - 0.5 * edge_r[None, :])
                cropped[-fade_h:, :, :3] = np.clip(
                    cropped[-fade_h:, :, :3].astype(np.float32) * ao[:, :, None], 0, 255
                ).astype(np.uint8)

        props.append(ExtractedProp(stage=stage_idx, index=prop_idx, rgba=cropped))

    return props


def save_extraction_preview(all_props: list[list[ExtractedProp]], out_path: Path) -> None:
    """Save a bright-magenta contact sheet of all 60 extracted props to visually check alpha quality."""
    cell_w, cell_h = 220, 150
    cols, rows = 10, STAGE_COUNT
    canvas = np.zeros((rows * cell_h, cols * cell_w, 3), dtype=np.uint8)
    canvas[:, :, 0] = 255  # magenta (#FF00FF) exposes white halos and alpha holes
    canvas[:, :, 2] = 255
    for st in range(STAGE_COUNT):
        for idx, prop in enumerate(all_props[st]):
            ph, pw, _ = prop.rgba.shape
            sc = min((cell_w - 14) / pw, (cell_h - 14) / ph)
            nw, nh = max(1, int(pw * sc)), max(1, int(ph * sc))
            resized = cv2.resize(prop.rgba, (nw, nh), interpolation=cv2.INTER_AREA)
            ox = idx * cell_w + (cell_w - nw) // 2
            oy = st * cell_h + (cell_h - nh) // 2
            a = resized[:, :, 3:4].astype(np.float32) / 255.0
            bg = canvas[oy : oy + nh, ox : ox + nw, :].astype(np.float32)
            comp = resized[:, :, :3].astype(np.float32) * a + bg * (1.0 - a)
            canvas[oy : oy + nh, ox : ox + nw, :] = np.clip(comp, 0, 255).astype(np.uint8)
    Image.fromarray(canvas, mode="RGB").save(out_path, format="JPEG", quality=92)


def make_shadow_sprite(alpha: np.ndarray, scale: float = 0.45) -> Image.Image:
    """Vertically pre-flipped, softly blurred cast shadow matching extract_cutouts.py."""
    pad = 8
    padded = cv2.copyMakeBorder(alpha, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    sw = max(10, int(round(padded.shape[1] * scale)))
    sh = max(10, int(round(padded.shape[0] * scale)))
    small = cv2.resize(padded, (sw, sh), interpolation=cv2.INTER_AREA)
    flipped = small[::-1, :]
    blurred = cv2.GaussianBlur(flipped.astype(np.float32), (0, 0), 3.6)
    fade = np.linspace(1.0, 0.18, sh, dtype=np.float32)[:, None]
    rgba = np.zeros((sh, sw, 4), dtype=np.uint8)
    rgba[:, :, 0] = 42
    rgba[:, :, 1] = 26
    rgba[:, :, 2] = 74
    rgba[:, :, 3] = np.clip(blurred * fade, 0, 255).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def make_paper_edge_sprite(alpha: np.ndarray, scale: float = 0.68, suppress_bottom: bool = True) -> Image.Image:
    """Delicate muted parchment cardstock rim fading smoothly across the lower 30% so grounded bases
    never show a bright outline on grassy or dark terrain."""
    pad = 3
    padded = cv2.copyMakeBorder(alpha, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dilated = cv2.dilate(padded, k, iterations=1)
    soft = cv2.GaussianBlur(dilated.astype(np.float32), (0, 0), 0.55)
    fade_h = min(soft.shape[0], max(28, int(round(soft.shape[0] * 0.30))) if suppress_bottom else 12)
    if fade_h > 2:
        t = np.linspace(1.0, 0.0, fade_h, dtype=np.float32)
        t = t * t * (3.0 - 2.0 * t)
        soft[-fade_h:, :] *= t[:, None]
    sw = max(8, int(round(dilated.shape[1] * scale)))
    sh = max(8, int(round(dilated.shape[0] * scale)))
    small = cv2.resize(soft, (sw, sh), interpolation=cv2.INTER_AREA)
    rgba = np.zeros((sh, sw, 4), dtype=np.uint8)
    rgba[:, :, 0] = 214
    rgba[:, :, 1] = 202
    rgba[:, :, 2] = 184
    rgba[:, :, 3] = np.clip(small * 0.80, 0, 255).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def vary_prop_rgba(rgba: np.ndarray, flip: bool, warm_shift: float, scale_up: float) -> np.ndarray:
    """Create a subtly distinct high-res variant (mirror, gentle warmth tint, crisp upscale)."""
    out = rgba[:, ::-1, :].copy() if flip else rgba.copy()
    if abs(warm_shift) > 1e-4:
        rgb_f = out[:, :, :3].astype(np.float32)
        rgb_f[:, :, 0] = np.clip(rgb_f[:, :, 0] * (1.0 + warm_shift), 0, 255)
        rgb_f[:, :, 2] = np.clip(rgb_f[:, :, 2] * (1.0 - warm_shift * 0.8), 0, 255)
        out[:, :, :3] = rgb_f.astype(np.uint8)
    h, w, _ = out.shape
    nw = max(16, int(round(w * scale_up)))
    nh = max(16, int(round(h * scale_up)))
    im = Image.fromarray(out, mode="RGBA").resize((nw, nh), Image.Resampling.LANCZOS)
    # Sharpen RGB channels gently while preserving smooth alpha
    r, g, b, a = im.split()
    rgb_im = Image.merge("RGB", (r, g, b)).filter(ImageFilter.UnsharpMask(radius=1.0, percent=45, threshold=3))
    r2, g2, b2 = rgb_im.split()
    return np.array(Image.merge("RGBA", (r2, g2, b2, a)), dtype=np.uint8)


@dataclass
class CutoutPlacement:
    name: str
    stage: int
    prop_idx: int
    zone: str
    u0: float
    v0: float
    u1: float
    v1: float
    v_base: float
    wind_amp: float
    pop_lift: float
    phase: float
    cast_shadow: bool
    occlude_z: float = 0.0
    perch_uv: tuple[float, float] | None = None
    flip: bool = False
    warm_shift: float = 0.0
    is_gate: bool = False
    # Filled after atlas packing:
    au0: float = 0.0
    av0: float = 0.0
    au1: float = 0.0
    av1: float = 0.0
    sh_u0: float = 0.0
    sh_v0: float = 0.0
    sh_u1: float = 0.0
    sh_v1: float = 0.0
    ed_u0: float = 0.0
    ed_v0: float = 0.0
    ed_u1: float = 0.0
    ed_v1: float = 0.0


def build_stage_placements(all_props: list[list[ExtractedProp]]) -> list[CutoutPlacement]:
    """Compose ~110 well-spaced diorama cutouts across all 6 stages, with towering mountain/cloud
    gate walls blocking each stage pass and lush flanking trees/props clearing all stones & wires."""
    placements: list[CutoutPlacement] = []
    phase_counter = 0

    def prop_aspect(st: int, pidx: int) -> float:
        h, w, _ = all_props[st][pidx].rgba.shape
        return w / max(1.0, float(h))

    def add_prop(
        name: str,
        st: int,
        pidx: int,
        u_center: float,
        v_base: float,
        world_h_px: float,
        *,
        stretch_h: float = 1.0,
        wind_amp: float = 0.012,
        pop_lift: float = 1.12,
        cast_shadow: bool = True,
        perch_uv: tuple[float, float] | None = None,
        flip: bool = False,
        warm_shift: float = 0.0,
        is_gate: bool = False,
        clamp_u_edge: bool = True,
    ) -> None:
        nonlocal phase_counter
        asp = prop_aspect(st, pidx)
        dv = world_h_px / MAP_WORLD_H
        world_w_px = (world_h_px / stretch_h) * asp
        du = world_w_px / MAP_WORLD_W
        u0 = u_center - du * 0.5
        u1 = u_center + du * 0.5
        if clamp_u_edge:
            if u0 < 0.004:
                shift = 0.004 - u0
                u0 += shift
                u1 = min(0.996, u1 + shift)
            if u1 > 0.996:
                shift = u1 - 0.996
                u1 -= shift
                u0 = max(0.004, u0 - shift)
        else:
            u0 = max(0.0, u0)
            u1 = min(1.0, u1)

        # Seat base slightly above bottom edge (96% of height above v_base, 4% grounded base below).
        v0 = max(0.002, v_base - dv * 0.96)
        v1 = min(0.998, v_base + dv * 0.04)
        # Clamp v_base inside stage `st`.
        s_v0, s_v1 = stage_v_span(st)
        v_base_clamped = max(s_v0 + 0.0015, min(s_v1 - 0.0015, v_base))
        if v_base_clamped > v1:
            v1 = min(0.999, v_base_clamped + 0.001)
        if v0 >= v_base_clamped:
            v0 = max(0.001, v_base_clamped - 0.01)

        phase = (phase_counter * 1.17) % math.tau
        phase_counter += 1
        placements.append(CutoutPlacement(
            name=name,
            stage=st,
            prop_idx=pidx,
            zone=STAGE_ZONES[st],
            u0=u0,
            v0=v0,
            u1=u1,
            v1=v1,
            v_base=v_base_clamped,
            wind_amp=wind_amp,
            pop_lift=pop_lift,
            phase=phase,
            cast_shadow=cast_shadow,
            perch_uv=perch_uv,
            flip=flip,
            warm_shift=warm_shift,
            is_gate=is_gate,
        ))

    # 1. TOWERING STAGE-GATE MOUNTAIN / CLOUD BLOCKERS at all 5 stage gates (gi = 0..4).
    # One continuous monumental left mountain wall (flush at u=0.0 -> pass_u - gap_half) and one continuous
    # right mountain wall (pass_u + gap_half -> flush at u=1.0) eliminate any mid-mountain cut edges, while
    # Two foreground shoulder props seated below each gate ridge.
    gate_shoulder_props: list[tuple[int, int]] = [
        (4, 3),  # Stage 1 Winter: rocky snow pinnacle + triple pines
        (5, 2),  # Stage 2 Spring: sakura cliff spire + weeping sakura
        (4, 5),  # Stage 3 Summer: Mediterranean cypresses + broad sunlit oak
        (3, 2),  # Stage 4 Autumn: golden poplars + crimson maple
        (2, 5),  # Stage 5 Sky: cloud spire + twin cloud towers
    ]
    for gi in range(5):
        gv = stage_v_span(gi)[0]
        pass_nx, _ = MAP_GATE_PASS_NORMS[gi]
        pass_u = nx_to_pano_u(pass_nx)
        gap_half = 0.082 if gi == 4 else 0.052
        gate_shadow = gi < 4

        # Left continuous wall spanning u = [0.0, pass_u - gap_half]
        left_end = max(0.14, pass_u - gap_half)
        left_w_world = left_end * MAP_WORLD_W
        left_asp = prop_aspect(gi, 0)
        left_h_world = 960.0 if gi < 4 else 880.0
        add_prop(
            f"s{gi+1}_gate_wall_l", gi, 0, left_end * 0.5, gv + 0.0055, left_h_world,
            stretch_h=(left_h_world * left_asp) / max(1.0, left_w_world),
            wind_amp=0.0, pop_lift=1.35, cast_shadow=gate_shadow, is_gate=True, clamp_u_edge=False,
        )

        # Right continuous wall spanning u = [pass_u + gap_half, 1.0]
        right_start = min(0.86, pass_u + gap_half)
        right_w_world = (1.0 - right_start) * MAP_WORLD_W
        right_asp = prop_aspect(gi, 1)
        right_h_world = 960.0 if gi < 4 else 880.0
        add_prop(
            f"s{gi+1}_gate_wall_r", gi, 1, 0.5 * (right_start + 1.0), gv + 0.0065, right_h_world,
            stretch_h=(right_h_world * right_asp) / max(1.0, right_w_world),
            wind_amp=0.0, pop_lift=1.35, cast_shadow=gate_shadow, is_gate=True, clamp_u_edge=False,
        )

        # Two tall foreground ridge-shoulder cutouts seated slightly below the wall (v_base > gv, v0 < gv)
        sh_l, sh_r = gate_shoulder_props[gi]
        add_prop(
            f"s{gi+1}_gate_shoulder_l", gi, sh_l, max(0.08, left_end - 0.11), gv + 0.013, 440.0,
            wind_amp=0.012 if gi in (1, 2, 3) else 0.006, pop_lift=1.24, cast_shadow=gate_shadow, warm_shift=-0.02, is_gate=True,
        )
        add_prop(
            f"s{gi+1}_gate_shoulder_r", gi, sh_r, min(0.92, right_start + 0.14), gv + 0.014, 440.0,
            wind_amp=0.012 if gi in (1, 2, 3) else 0.006, pop_lift=1.24, cast_shadow=gate_shadow, warm_shift=0.02, is_gate=True,
        )

    # 2. Stage flanking diorama props (14 per stage in Stages 1-5, 18 in Stage 6).
    # Helper to place a prop safely on either the left or right flank of the river at a stage-local v_frac (0=top, 1=bot).
    def place_bank(
        name: str,
        st: int,
        pidx: int,
        v_frac: float,
        side: str,          # "L_near", "R_near", "L_mid", "R_mid", "L_far", "R_far"
        world_h_px: float,
        *,
        wind_amp: float = 0.016,
        pop_lift: float = 1.12,
        cast_shadow: bool = True,
        perch_uv: tuple[float, float] | None = None,
        flip: bool = False,
        warm_shift: float = 0.0,
    ) -> None:
        s_v0, s_v1 = stage_v_span(st)
        v_base = s_v0 + v_frac * (s_v1 - s_v0)
        ru_min, ru_max = river_u_band(v_base, half_dv=0.014)
        asp = prop_aspect(st, pidx)
        half_du = (world_h_px * asp / MAP_WORLD_W) * 0.5
        margin = 0.068
        if side == "L_near":
            u_c = ru_min - margin - half_du * 0.85
            if u_c < 0.07:
                u_c = min(0.92, ru_max + margin + half_du * 0.85)
        elif side == "R_near":
            u_c = ru_max + margin + half_du * 0.85
            if u_c > 0.93:
                u_c = max(0.08, ru_min - margin - half_du * 0.85)
        elif side == "L_mid":
            u_c = ru_min - 0.145 - half_du * 0.55
            if u_c < 0.08:
                u_c = min(0.90, ru_max + 0.145 + half_du * 0.55)
        elif side == "R_mid":
            u_c = ru_max + 0.145 + half_du * 0.55
            if u_c > 0.92:
                u_c = max(0.10, ru_min - 0.145 - half_du * 0.55)
        elif side == "L_far":
            u_c = min(0.095, max(0.055, ru_min - margin - half_du * 0.6))
        elif side == "R_far":
            u_c = max(0.905, min(0.945, ru_max + margin + half_du * 0.6))
        else:
            raise ValueError(side)
        add_prop(
            name, st, pidx, u_c, v_base, world_h_px,
            wind_amp=wind_amp, pop_lift=pop_lift, cast_shadow=cast_shadow,
            perch_uv=perch_uv, flip=flip, warm_shift=warm_shift,
        )

    # --- Stage 1: Winter — Morning Dew (st=0, v in [0.8333, 1.0]) ---
    # Props: 2=tall spruce, 3=triple pines, 4=crag+pine, 5=leaning fir, 6=pine cluster, 7=icicle boulders, 8=stump, 9=frozen waterfall
    place_bank("s1_crag_l_top",      0, 4, 0.19, "L_near", 360.0, wind_amp=0.004, pop_lift=1.22)
    place_bank("s1_triple_pines_r1", 0, 3, 0.24, "R_near", 330.0, wind_amp=0.015, pop_lift=1.18)
    place_bank("s1_spruce_l_wing",   0, 2, 0.28, "L_mid",  390.0, wind_amp=0.018, pop_lift=1.20)
    place_bank("s1_waterfall_r_mid", 0, 9, 0.36, "R_mid",  270.0, wind_amp=0.000, pop_lift=1.15)
    place_bank("s1_leaning_fir_l",   0, 5, 0.42, "L_near", 350.0, wind_amp=0.020, pop_lift=1.18)
    place_bank("s1_pines_fl",        0, 6, 0.47, "L_far",  290.0, wind_amp=0.014, pop_lift=1.14, flip=True)
    place_bank("s1_spruce_r_near",   0, 2, 0.52, "R_near", 370.0, wind_amp=0.018, pop_lift=1.20, flip=True, warm_shift=-0.02)
    place_bank("s1_boulders_l_mid",  0, 7, 0.59, "L_mid",  255.0, wind_amp=0.000, pop_lift=1.12)
    place_bank("s1_crag_r_wing",     0, 4, 0.63, "R_far",  370.0, wind_amp=0.004, pop_lift=1.22, flip=True)
    place_bank("s1_stump_r_near",    0, 8, 0.69, "R_near", 230.0, wind_amp=0.000, pop_lift=1.08)
    place_bank("s1_triple_pines_l2", 0, 3, 0.75, "L_near", 340.0, wind_amp=0.016, pop_lift=1.18, flip=True, warm_shift=0.02)
    place_bank("s1_leaning_fir_r2",  0, 5, 0.82, "R_mid",  345.0, wind_amp=0.020, pop_lift=1.18, flip=True)
    place_bank("s1_waterfall_l_bot", 0, 9, 0.87, "L_mid",  265.0, wind_amp=0.000, pop_lift=1.14, flip=True)
    place_bank("s1_pines_r_bot",     0, 6, 0.92, "R_near", 285.0, wind_amp=0.014, pop_lift=1.12)

    # --- Stage 2: Spring — Friendship (st=1, v in [0.6667, 0.8333]) ---
    # Props: 2=weeping sakura, 3=broad sakura, 4=twin sakura, 5=sakura cliff spire, 6=stone lantern, 7=footbridge, 8=azalea, 9=bamboo waterfall
    place_bank("s2_cliff_sakura_l",  1, 5, 0.17, "L_near", 390.0, wind_amp=0.012, pop_lift=1.24)
    place_bank("s2_weeping_r_top",   1, 2, 0.23, "R_near", 365.0, wind_amp=0.024, pop_lift=1.20)
    place_bank("s2_twin_sakura_lm",  1, 4, 0.29, "L_mid",  350.0, wind_amp=0.020, pop_lift=1.18)
    place_bank("s2_lantern_l_near",  1, 6, 0.35, "L_near", 245.0, wind_amp=0.000, pop_lift=1.12)
    place_bank("s2_broad_sakura_rm", 1, 3, 0.40, "R_mid",  360.0, wind_amp=0.020, pop_lift=1.18)
    place_bank("s2_bamboo_fall_fl",  1, 9, 0.45, "L_far",  290.0, wind_amp=0.012, pop_lift=1.14)
    place_bank("s2_bridge_r_near",   1, 7, 0.50, "R_near", 230.0, wind_amp=0.000, pop_lift=1.10)
    place_bank("s2_weeping_l_mid",   1, 2, 0.56, "L_near", 360.0, wind_amp=0.024, pop_lift=1.20, flip=True, warm_shift=0.02)
    place_bank("s2_cliff_sakura_fr", 1, 5, 0.62, "R_far",  395.0, wind_amp=0.010, pop_lift=1.24, flip=True)
    place_bank("s2_azalea_r_near",   1, 8, 0.68, "R_near", 235.0, wind_amp=0.012, pop_lift=1.08)
    place_bank("s2_broad_sakura_l2", 1, 3, 0.74, "L_mid",  355.0, wind_amp=0.020, pop_lift=1.18, flip=True, warm_shift=-0.02)
    place_bank("s2_lantern_r_mid",   1, 6, 0.80, "R_mid",  245.0, wind_amp=0.000, pop_lift=1.12, flip=True)
    place_bank("s2_twin_sakura_r2",  1, 4, 0.86, "R_near", 345.0, wind_amp=0.020, pop_lift=1.18, flip=True)
    place_bank("s2_bamboo_fall_lb",  1, 9, 0.91, "L_near", 280.0, wind_amp=0.012, pop_lift=1.14, flip=True)

    # --- Stage 3: Summer — Defeat (st=2, v in [0.5000, 0.6667]) ---
    # Props: 2=apple tree, 3=peach tree, 4=cypress pair, 5=broad oak, 6=poppies/lavender, 7=rose wall, 8=berry baskets, 9=wildflower boulders
    # Keep hero trees around v=0.52..0.58 on both flanks (`tests/map_cutouts.test.sx` checks wind_amp > 0.018).
    place_bank("s3_cypress_l_top",   2, 4, 0.16, "L_near", 415.0, wind_amp=0.022, pop_lift=1.24)
    place_bank("s3_oak_r_top",       2, 5, 0.21, "R_near", 395.0, wind_amp=0.022, pop_lift=1.22)
    place_bank("s3_apple_l_mid",     2, 2, 0.27, "L_mid",  375.0, wind_amp=0.022, pop_lift=1.20)
    place_bank("s3_peach_r_mid",     2, 3, 0.30, "R_mid",  375.0, wind_amp=0.022, pop_lift=1.20)
    place_bank("s3_rose_wall_l",     2, 7, 0.36, "L_near", 245.0, wind_amp=0.006, pop_lift=1.10)
    place_bank("s3_cypress_r_far",   2, 4, 0.40, "R_far",  420.0, wind_amp=0.022, pop_lift=1.24, flip=True)
    place_bank("s3_baskets_r_near",  2, 8, 0.46, "R_near", 250.0, wind_amp=0.010, pop_lift=1.10)
    place_bank("s3_oak_l_far",       2, 5, 0.50, "L_far",  395.0, wind_amp=0.022, pop_lift=1.22, flip=True)
    place_bank("s3_peach_l_near",    2, 3, 0.56, "L_near", 365.0, wind_amp=0.022, pop_lift=1.20, flip=True, warm_shift=0.02)
    place_bank("s3_poppies_r_near",  2, 6, 0.62, "R_near", 230.0, wind_amp=0.016, pop_lift=1.08)
    place_bank("s3_apple_r_mid",     2, 2, 0.68, "R_mid",  370.0, wind_amp=0.022, pop_lift=1.20, flip=True, warm_shift=-0.02)
    place_bank("s3_boulders_l_mid",  2, 9, 0.74, "L_mid",  245.0, wind_amp=0.000, pop_lift=1.12, perch_uv=(0.392, 0.235))
    place_bank("s3_cypress_l_bot",   2, 4, 0.82, "L_near", 405.0, wind_amp=0.022, pop_lift=1.24, flip=True)
    place_bank("s3_rose_wall_r_bot", 2, 7, 0.90, "R_near", 240.0, wind_amp=0.006, pop_lift=1.10, flip=True)

    # --- Stage 4: Autumn — Endure (st=3, v in [0.3333, 0.5000]) ---
    # Props: 2=crimson maple, 3=golden poplars, 4=grape trellis arbor, 5=sunflowers+wheat, 6=vineyard fence, 7=wheat sheaf, 8=5 sunflowers, 9=terracotta boulders
    place_bank("s4_poplars_l_top",   3, 3, 0.18, "L_near", 390.0, wind_amp=0.024, pop_lift=1.24)
    place_bank("s4_maple_r_top",     3, 2, 0.23, "R_near", 375.0, wind_amp=0.020, pop_lift=1.20)
    place_bank("s4_arbor_l_mid",     3, 4, 0.25, "L_mid",  300.0, wind_amp=0.006, pop_lift=1.16)
    place_bank("s4_sun_wheat_r",     3, 5, 0.35, "R_mid",  305.0, wind_amp=0.018, pop_lift=1.14)
    place_bank("s4_fence_l_near",    3, 6, 0.43, "L_near", 225.0, wind_amp=0.004, pop_lift=1.10)
    place_bank("s4_maple_l_far",     3, 2, 0.46, "L_far",  390.0, wind_amp=0.020, pop_lift=1.20, flip=True, warm_shift=0.03)
    place_bank("s4_sunflowers_rn",   3, 8, 0.51, "R_near", 275.0, wind_amp=0.018, pop_lift=1.12)
    place_bank("s4_poplars_r_far",   3, 3, 0.58, "R_far",  415.0, wind_amp=0.024, pop_lift=1.24, flip=True)
    place_bank("s4_sheaf_l_near",    3, 7, 0.63, "L_near", 265.0, wind_amp=0.012, pop_lift=1.10)
    place_bank("s4_arbor_r_mid",     3, 4, 0.70, "R_mid",  310.0, wind_amp=0.006, pop_lift=1.16, flip=True)
    place_bank("s4_boulders_l_mid",  3, 9, 0.76, "L_mid",  245.0, wind_amp=0.000, pop_lift=1.12)
    place_bank("s4_maple_l_bot",     3, 2, 0.82, "L_near", 375.0, wind_amp=0.020, pop_lift=1.20, warm_shift=-0.02)
    place_bank("s4_fence_r_bot",     3, 6, 0.87, "R_near", 230.0, wind_amp=0.004, pop_lift=1.10, flip=True)
    place_bank("s4_sun_wheat_lb",    3, 5, 0.92, "L_mid",  295.0, wind_amp=0.018, pop_lift=1.14, flip=True)

    # --- Stage 5: Sky — Duel (st=4, v in [0.1667, 0.3333]) ---
    # Props: 2=cloud spire, 3=weathered column, 4=stone arch, 5=twin clouds, 6=cloud ledge, 7=obelisk, 8=wind cloud, 9=floating cairn
    # Keep Shrine area around (u=0.4963, v=0.1867) unobstructed.
    place_bank("s5_arch_l_shrine",   4, 4, 0.26, "L_mid",  330.0, wind_amp=0.000, pop_lift=1.22, cast_shadow=True)
    place_bank("s5_column_r_shrine", 4, 3, 0.27, "R_mid",  340.0, wind_amp=0.000, pop_lift=1.22, cast_shadow=True)
    place_bank("s5_spire_l_far",     4, 2, 0.29, "L_far",  370.0, wind_amp=0.014, pop_lift=1.12, cast_shadow=False)
    place_bank("s5_twin_cloud_rf",   4, 5, 0.31, "R_far",  360.0, wind_amp=0.014, pop_lift=1.12, cast_shadow=False)
    place_bank("s5_obelisk_l_near",  4, 7, 0.39, "L_near", 300.0, wind_amp=0.000, pop_lift=1.18, cast_shadow=True)
    place_bank("s5_cairn_r_near",    4, 9, 0.45, "R_near", 285.0, wind_amp=0.006, pop_lift=1.16, cast_shadow=True)
    place_bank("s5_ledge_l_mid",     4, 6, 0.52, "L_mid",  280.0, wind_amp=0.008, pop_lift=1.10, cast_shadow=False)
    place_bank("s5_spire_r_near",    4, 2, 0.58, "R_near", 345.0, wind_amp=0.016, pop_lift=1.12, cast_shadow=False, flip=True)
    place_bank("s5_column_l_near",   4, 3, 0.65, "L_near", 345.0, wind_amp=0.000, pop_lift=1.22, cast_shadow=True, flip=True)
    place_bank("s5_wind_cloud_rm",   4, 8, 0.71, "R_mid",  275.0, wind_amp=0.016, pop_lift=1.08, cast_shadow=False)
    place_bank("s5_arch_r_far",      4, 4, 0.76, "R_far",  340.0, wind_amp=0.000, pop_lift=1.20, cast_shadow=True, flip=True)
    place_bank("s5_cairn_l_mid",     4, 9, 0.82, "L_mid",  280.0, wind_amp=0.006, pop_lift=1.16, cast_shadow=True, flip=True)
    place_bank("s5_obelisk_r_bot",   4, 7, 0.87, "R_near", 295.0, wind_amp=0.000, pop_lift=1.18, cast_shadow=True, flip=True)
    place_bank("s5_twin_cloud_lb",   4, 5, 0.91, "L_near", 325.0, wind_amp=0.014, pop_lift=1.10, cast_shadow=False, flip=True)

    # --- Stage 6: Stars — Breathe (st=5, v in [0.0000, 0.1667]) ---
    # Keep central star-pool (u in [0.34, 0.66], v in [0.025, 0.155]) clear for the mated swallows.
    # Flush outer cloud-ridges to u=0.0 / u=1.0 so no vertical edge shows anywhere on the panorama.
    s6_l_asp = prop_aspect(5, 0)
    s6_r_asp = prop_aspect(5, 1)
    s6_w = 0.36 * MAP_WORLD_W
    add_prop("s6_ridge_top_l",       5, 0, 0.18, 0.044, s6_w / s6_l_asp, wind_amp=0.008, pop_lift=1.08, cast_shadow=False, clamp_u_edge=False)
    add_prop("s6_ridge_top_r",       5, 1, 0.82, 0.045, s6_w / s6_r_asp, wind_amp=0.008, pop_lift=1.08, cast_shadow=False, clamp_u_edge=False)
    add_prop("s6_crescent_l_upper",  5, 3, 0.25, 0.060, 330.0, wind_amp=0.006, pop_lift=1.16, cast_shadow=False)
    add_prop("s6_lantern_r_upper",   5, 5, 0.75, 0.061, 345.0, wind_amp=0.004, pop_lift=1.18, cast_shadow=False)
    add_prop("s6_aurora_fl",         5, 4, 0.10, 0.075, 370.0, wind_amp=0.014, pop_lift=1.10, cast_shadow=False)
    add_prop("s6_spire_fr",          5, 2, 0.90, 0.077, 360.0, wind_amp=0.000, pop_lift=1.20, cast_shadow=False)
    add_prop("s6_astrolabe_l_pool",  5, 8, 0.27, 0.090, 255.0, wind_amp=0.000, pop_lift=1.16, cast_shadow=False)
    add_prop("s6_crescent_r_pool",   5, 3, 0.73, 0.091, 325.0, wind_amp=0.006, pop_lift=1.16, cast_shadow=False, flip=True)
    add_prop("s6_spire_l_mid",       5, 2, 0.17, 0.105, 350.0, wind_amp=0.000, pop_lift=1.20, cast_shadow=False, flip=True)
    add_prop("s6_aurora_r_mid",      5, 4, 0.83, 0.106, 365.0, wind_amp=0.014, pop_lift=1.10, cast_shadow=False, flip=True)
    add_prop("s6_crystal_l_near",    5, 6, 0.27, 0.123, 255.0, wind_amp=0.000, pop_lift=1.16, cast_shadow=False)
    add_prop("s6_astrolabe_r_near",  5, 8, 0.73, 0.125, 255.0, wind_amp=0.000, pop_lift=1.16, cast_shadow=False, flip=True)
    add_prop("s6_stardust_fl",       5, 7, 0.11, 0.137, 280.0, wind_amp=0.012, pop_lift=1.08, cast_shadow=False)
    add_prop("s6_aurora_mound_fr",   5, 9, 0.89, 0.139, 265.0, wind_amp=0.012, pop_lift=1.08, cast_shadow=False)
    add_prop("s6_lantern_l_bot",     5, 5, 0.24, 0.150, 320.0, wind_amp=0.004, pop_lift=1.18, cast_shadow=False, flip=True)
    add_prop("s6_crystal_r_bot",     5, 6, 0.76, 0.152, 255.0, wind_amp=0.000, pop_lift=1.16, cast_shadow=False, flip=True)
    add_prop("s6_ridge_bot_l",       5, 0, 0.16, 0.159, (0.32 * MAP_WORLD_W) / s6_l_asp, wind_amp=0.008, pop_lift=1.08, cast_shadow=False, warm_shift=-0.03, clamp_u_edge=False)
    add_prop("s6_ridge_bot_r",       5, 1, 0.84, 0.160, (0.32 * MAP_WORLD_W) / s6_r_asp, wind_amp=0.008, pop_lift=1.08, cast_shadow=False, warm_shift=0.03, clamp_u_edge=False)

    # Sort strictly ascending by v_base (back-to-front painter order)
    placements.sort(key=lambda p: (p.v_base, p.u0))
    return placements


def _uv_nested(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    eps = 2e-4
    a_in_b = a[0] >= b[0] - eps and a[2] <= b[2] + eps and a[1] >= b[1] - eps and a[3] <= b[3] + eps
    b_in_a = b[0] >= a[0] - eps and b[2] <= a[2] + eps and b[1] >= a[1] - eps and b[3] <= a[3] + eps
    return a_in_b or b_in_a


def pack_stage_atlas(
    stage_idx: int,
    stage_placements: list[CutoutPlacement],
    props: list[ExtractedProp],
    forbidden_uvs: list[tuple[float, float, float, float]],
) -> tuple[Image.Image, int, list[tuple[float, float, float, float]]]:
    """Pack every placement's art, cast shadow, and paper edge into a 2048xH RGBA atlas with unique,
    cross-stage non-nested UV slots."""
    atlas_w = 2048
    pad = 4

    for scale_up in (1.06, 0.94, 0.84, 0.72):
        items: list[tuple[str, Image.Image]] = []
        for idx, pl in enumerate(stage_placements):
            src_rgba = props[pl.prop_idx].rgba
            eff_scale = scale_up * (1.08 if pl.is_gate else 0.92)
            var_rgba = vary_prop_rgba(src_rgba, pl.flip, pl.warm_shift, eff_scale)
            art_im = Image.fromarray(var_rgba, mode="RGBA")
            sh_im = make_shadow_sprite(var_rgba[:, :, 3], scale=0.40)
            ed_im = make_paper_edge_sprite(var_rgba[:, :, 3], scale=0.62, suppress_bottom=True)
            items.append((f"{idx}:art", art_im))
            items.append((f"{idx}:sh", sh_im))
            items.append((f"{idx}:ed", ed_im))

        order = sorted(items, key=lambda kv: (-kv[1].height, -kv[1].width))
        # First pass to estimate atlas height cleanly, then pack with exact fixed atlas_h so UV check is exact.
        est_h = 1792
        for atlas_h in (1600, 1792, 1920, 2048):
            x = pad + (stage_idx * 19)
            y = pad
            row_h = 0
            placed: dict[str, tuple[int, int, int, int]] = {}
            new_uvs: list[tuple[float, float, float, float]] = []
            ok = True
            for key, im in order:
                w, h = im.size
                while True:
                    if x + w + pad > atlas_w:
                        x = pad
                        y += row_h + pad
                        row_h = 0
                    if y + h + pad > atlas_h:
                        ok = False
                        break
                    cand = (x / atlas_w, y / atlas_h, (x + w) / atlas_w, (y + h) / atlas_h)
                    if any(_uv_nested(cand, fuv) for fuv in forbidden_uvs):
                        x += 28
                        continue
                    new_uvs.append(cand)
                    placed[key] = (x, y, w, h)
                    x += w + pad
                    row_h = max(row_h, h)
                    break
                if not ok:
                    break
            if ok:
                atlas = Image.new("RGBA", (atlas_w, atlas_h), (0, 0, 0, 0))
                for key, im in order:
                    px, py, _, _ = placed[key]
                    atlas.paste(im, (px, py))

                for idx, pl in enumerate(stage_placements):
                    ax, ay, aw, ah = placed[f"{idx}:art"]
                    sx, sy, sw, sh = placed[f"{idx}:sh"]
                    ex, ey, ew, eh = placed[f"{idx}:ed"]
                    pl.au0, pl.av0 = ax / atlas_w, ay / atlas_h
                    pl.au1, pl.av1 = (ax + aw) / atlas_w, (ay + ah) / atlas_h
                    pl.sh_u0, pl.sh_v0 = sx / atlas_w, sy / atlas_h
                    pl.sh_u1, pl.sh_v1 = (sx + sw) / atlas_w, (sy + sh) / atlas_h
                    pl.ed_u0, pl.ed_v0 = ex / atlas_w, ey / atlas_h
                    pl.ed_u1, pl.ed_v1 = (ex + ew) / atlas_w, (ey + eh) / atlas_h

                return atlas, atlas_h, new_uvs

    raise RuntimeError("Could not pack stage atlas without UV nesting")


def verify_uv_disjointness(placements: list[CutoutPlacement]) -> None:
    """Verify tests/map_cutouts.test.sx:329-333 invariant: no cutouts have nested art/edge/shadow UVs."""
    def inside(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
        return a[0] >= b[0] - 1e-5 and a[2] <= b[2] + 1e-5 and a[1] >= b[1] - 1e-5 and a[3] <= b[3] + 1e-5

    for i, a in enumerate(placements):
        a_boxes = [
            (a.au0, a.av0, a.au1, a.av1),
            (a.ed_u0, a.ed_v0, a.ed_u1, a.ed_v1),
            (a.sh_u0, a.sh_v0, a.sh_u1, a.sh_v1),
        ]
        for j, b in enumerate(placements):
            if i == j:
                continue
            b_targets = [
                (b.au0, b.av0, b.au1, b.av1),
                (b.ed_u0, b.ed_v0, b.ed_u1, b.ed_v1),
            ]
            for ab in a_boxes:
                for bt in b_targets:
                    if inside(ab, bt):
                        raise RuntimeError(
                            f"Nested UV box between {a.name} (stage {a.stage+1}) and {b.name} (stage {b.stage+1})"
                        )


def emit_map_cutouts_data(placements: list[CutoutPlacement]) -> None:
    lines = [
        "// Generated by tools/map_cutouts/build_stage_art.py for the 6-stage watercolor world map (2688x9984).",
        "",
        '@import "modules/ui/types.sx";',
        '@import "levels.sx";',
        "",
        "MapCutoutSprite :: struct {",
        "    zone: Zone;",
        "    u0: f32;",
        "    v0: f32;",
        "    u1: f32;",
        "    v1: f32;",
        "    v_base: f32;",
        "    au0: f32;",
        "    av0: f32;",
        "    au1: f32;",
        "    av1: f32;",
        "    sh_u0: f32;",
        "    sh_v0: f32;",
        "    sh_u1: f32;",
        "    sh_v1: f32;",
        "    ed_u0: f32;",
        "    ed_v0: f32;",
        "    ed_u1: f32;",
        "    ed_v1: f32;",
        "    wind_amp: f32;",
        "    pop_lift: f32;",
        "    phase: f32;",
        "    cast_shadow: bool;",
        "    occlude_z: f32 = 0.0;",
        "    perch_uv: ?Point = null;",
        "}",
        "",
        f"MAP_CUTOUT_COUNT :: {len(placements)};",
        "",
        "// Strictly ascending by v_base for automatic back-to-front painter's order.",
        "MAP_CUTOUTS : [MAP_CUTOUT_COUNT]MapCutoutSprite : .[",
    ]
    for p in placements:
        cs = "true" if p.cast_shadow else "false"
        puv = "null" if p.perch_uv is None else f"Point{{ x = {p.perch_uv[0]:.4f}, y = {p.perch_uv[1]:.4f} }}"
        lines.extend([
            f"    .{{ // {p.name}",
            f"        zone = .{p.zone},",
            f"        u0 = {p.u0:.6f}, v0 = {p.v0:.6f}, u1 = {p.u1:.6f}, v1 = {p.v1:.6f}, v_base = {p.v_base:.6f},",
            f"        au0 = {p.au0:.6f}, av0 = {p.av0:.6f}, au1 = {p.au1:.6f}, av1 = {p.av1:.6f},",
            f"        sh_u0 = {p.sh_u0:.6f}, sh_v0 = {p.sh_v0:.6f}, sh_u1 = {p.sh_u1:.6f}, sh_v1 = {p.sh_v1:.6f},",
            f"        ed_u0 = {p.ed_u0:.6f}, ed_v0 = {p.ed_v0:.6f}, ed_u1 = {p.ed_u1:.6f}, ed_v1 = {p.ed_v1:.6f},",
            f"        wind_amp = {p.wind_amp:.4f}, pop_lift = {p.pop_lift:.3f}, phase = {p.phase:.3f}, cast_shadow = {cs},",
            f"        occlude_z = {p.occlude_z:.2f}, perch_uv = {puv},",
            "    },",
        ])
    lines.append("];")
    lines.append("")
    DATA_SX_PATH.write_text("\n".join(lines), encoding="utf-8")


def save_composite_map_preview(
    plates: list[np.ndarray],
    placements: list[CutoutPlacement],
    stage_atlases: list[Image.Image],
    out_path: Path,
) -> None:
    """Render a vertical preview of all 6 stages with placed cutouts + river nodes for visual verification."""
    pw, ph = 900, 3342  # 2688 : 9984 aspect
    stage_h = ph // STAGE_COUNT
    canvas = np.vstack([
        np.array(Image.fromarray(plates[st]).resize((pw, stage_h), Image.Resampling.LANCZOS))
        for st in reversed(range(STAGE_COUNT))
    ])
    canvas_im = Image.fromarray(canvas, mode="RGB").convert("RGBA")

    for pl in placements:
        atlas = stage_atlases[pl.stage]
        aw, ah = atlas.size
        crop = atlas.crop((
            int(round(pl.au0 * aw)),
            int(round(pl.av0 * ah)),
            int(round(pl.au1 * aw)),
            int(round(pl.av1 * ah)),
        ))
        x0 = int(round(pl.u0 * pw))
        x1 = int(round(pl.u1 * pw))
        y0 = int(round(pl.v0 * ph))
        y1 = int(round(pl.v1 * ph))
        tw, th = max(1, x1 - x0), max(1, y1 - y0)
        sprite = crop.resize((tw, th), Image.Resampling.LANCZOS)
        canvas_im.alpha_composite(sprite, dest=(x0, y0))

    # Draw subtle gold rings at the 26 stone locations to confirm zero occlusion
    out_rgb = np.array(canvas_im.convert("RGB"), dtype=np.uint8)
    for idx, (nx, ny) in enumerate(MAP_NODE_NORMS):
        cx = int(round(nx_to_pano_u(nx) * pw))
        cy = int(round(ny * ph))
        cv2.circle(out_rgb, (cx, cy), 8, (255, 224, 96), 2, lineType=cv2.LINE_AA)
    # Shrine marker
    sx = int(round(nx_to_pano_u(SHRINE_NORM[0]) * pw))
    sy = int(round(SHRINE_NORM[1] * ph))
    cv2.circle(out_rgb, (sx, sy), 14, (255, 255, 200), 2, lineType=cv2.LINE_AA)

    Image.fromarray(out_rgb, mode="RGB").save(out_path, format="JPEG", quality=90)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--preview-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.preview_dir is not None:
        args.preview_dir.mkdir(parents=True, exist_ok=True)

    load_baked_river_geometry(args.sources)
    print("1/4 Building 6-stage 4096x2048 watercolor ground tiles + extensions...")
    plates = build_ground_tiles(args.sources, args.preview_dir)

    print("2/4 Extracting 60 watercolor pop-up cutouts from 6 sprite sheets...")
    all_props: list[list[ExtractedProp]] = []
    for st in range(STAGE_COUNT):
        props = extract_sheet_props(args.sources / f"cutouts_{st + 1}.jpg", st)
        all_props.append(props)
        print(f"    Stage {st + 1}: extracted {len(props)} props")

    if args.preview_dir is not None:
        save_extraction_preview(all_props, args.preview_dir / "cutout_extraction_preview.jpg")

    print("3/4 Composing panoramic diorama placements & packing 6 RGBA cutout atlases...")
    placements = build_stage_placements(all_props)
    stage_atlases: list[Image.Image] = []
    forbidden_uvs: list[tuple[float, float, float, float]] = []
    for st in range(STAGE_COUNT):
        st_pls = [p for p in placements if p.stage == st]
        atlas, atlas_h, st_uvs = pack_stage_atlas(st, st_pls, all_props[st], forbidden_uvs)
        forbidden_uvs.extend(st_uvs)
        stage_atlases.append(atlas)
        out_png = MAP_DIR / f"stage_{st + 1}_cutouts.png"
        atlas.save(out_png, format="PNG", optimize=True)
        sz_kb = os.path.getsize(out_png) // 1024
        print(f"    stage_{st + 1}_cutouts.png: 2048x{atlas_h} ({len(st_pls)} cutouts, {sz_kb} KiB)")

    # Verify cross-stage UV disjointness and gate ridge counts
    verify_uv_disjointness(placements)
    nearer_over = 0
    for gi in range(5):
        gv = stage_v_span(gi)[0]
        for p in placements:
            if p.v_base > gv and p.v0 < gv:
                nearer_over += 1
    left_n = sum(1 for p in placements if 0.5 * (p.u0 + p.u1) < 0.35)
    center_n = sum(1 for p in placements if 0.35 <= 0.5 * (p.u0 + p.u1) <= 0.65)
    right_n = sum(1 for p in placements if 0.5 * (p.u0 + p.u1) > 0.65)
    print(f"    Total cutouts: {len(placements)} (L={left_n}, C={center_n}, R={right_n}, gate_over_ridge={nearer_over})")
    assert nearer_over >= 16, f"Expected >= 16 cutouts rising over gate ridges, got {nearer_over}"
    assert left_n >= 8 and center_n >= 20 and right_n >= 5

    print("4/4 Writing src/game/map_cutouts_data.sx...")
    emit_map_cutouts_data(placements)

    if args.preview_dir is not None:
        save_composite_map_preview(plates, placements, stage_atlases, args.preview_dir / "full_map_composite_preview.jpg")
        print(f"    Previews saved to {args.preview_dir}")

    print("Done.")


if __name__ == "__main__":
    main()
