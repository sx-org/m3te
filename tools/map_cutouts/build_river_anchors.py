#!/usr/bin/env python3
"""Extract the 10 hand-painted watercolor glowing biome anchor columns & trees (2 variants x 5 biomes)
from a pure-white 2x5 sprite sheet, pack them into assets/map/river_anchors.png, and emit
src/game/river_anchors_data.sx.

Usage:
    /opt/homebrew/bin/uv run --with pillow --with numpy --with opencv-python-headless \
        python3 tools/map_cutouts/build_river_anchors.py --sheet <path>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageEnhance

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_ATLAS = REPO_ROOT / "assets" / "map" / "river_anchors.png"
OUT_SX = REPO_ROOT / "src" / "game" / "river_anchors_data.sx"

# Hand-tuned semantic anchor points (normalized within each tight cropped sprite bbox:
#   glow_u, glow_v   = warm golden lantern / crystal / sun / star glow center
#   crown_u, crown_v = swallow perch point near summit / bough
#   base_v           = ground-contact footprint center
#   tie_v_bot, tie_v_top = clear lower-middle shaft/trunk band (height = 0.177 matching 4 * gap / H)
#   is_tree          = whether gentle breeze sway applies naturally)
ANCHOR_META = [
    # Row 0 (primary variants A: Winter, Spring, Summer, Autumn, Sky)
    # High upper-middle shaft tie bands (height = 0.160 matching 4 * MAP_STAFF_GAP / MAP_ANCHOR_H_NOM)
    # so the 5 strings span above the river below each lantern or crown.
    ("winter_lantern_post",  0.50, 0.16, 0.50, 0.03, 0.960, 0.495, 0.335, False),
    ("spring_sakura_pillar", 0.50, 0.30, 0.50, 0.16, 0.945, 0.560, 0.400, True),
    ("summer_rose_column",   0.50, 0.14, 0.50, 0.06, 0.960, 0.500, 0.340, False),
    ("autumn_vine_lantern",  0.50, 0.16, 0.49, 0.03, 0.960, 0.500, 0.340, False),
    ("sky_star_obelisk",     0.50, 0.14, 0.52, 0.04, 0.965, 0.480, 0.320, False),
    # Row 1 (secondary variants B: Winter, Spring, Summer, Autumn, Sky)
    ("winter_crystal_cairn", 0.50, 0.18, 0.50, 0.05, 0.955, 0.520, 0.360, False),
    ("spring_torii_bough",   0.50, 0.18, 0.49, 0.09, 0.950, 0.590, 0.430, True),
    ("summer_sun_column",    0.50, 0.14, 0.50, 0.05, 0.965, 0.500, 0.340, False),
    ("autumn_maple_sapling", 0.52, 0.25, 0.51, 0.08, 0.945, 0.620, 0.460, True),
    ("sky_crescent_column",  0.53, 0.22, 0.52, 0.12, 0.965, 0.550, 0.390, False),
]


def measure_anchor_geom(alpha: np.ndarray, tie_v_bot: float, tie_v_top: float, is_tree: bool) -> tuple[float, float, float, float, float]:
    """Measure (base_cx, base_w_frac, tie_u_bot, tie_u_top, tie_hw) from an anchor sprite's alpha mask."""
    sub = alpha > 140
    sh, sw = sub.shape
    bws, bcxs = [], []
    for vf in np.linspace(0.90, 0.98, 9):
        ry = min(sh - 1, int(round(vf * sh)))
        xs = np.where(sub[ry])[0]
        if len(xs) > 2:
            bws.append((xs[-1] - xs[0]) / sw)
            bcxs.append(0.5 * (xs[0] + xs[-1]) / sw)
    base_cx = float(np.median(bcxs)) if bcxs else 0.5
    base_w_frac = float(max(bws)) if bws else 0.6

    # Measure core shaft centerline using median x of opaque pixels.
    # and core half-width via inner interquartile span.
    def band_cx_hw(vf0: float, vf1: float) -> tuple[float, float]:
        cxs, hws = [], []
        for vf in np.linspace(vf0, vf1, 5):
            ry = min(sh - 1, int(round(vf * sh)))
            xs = np.where(sub[ry])[0]
            if len(xs) > 2:
                cxs.append(float(np.median(xs)) / sw)
                # Core half-width covering central 80% of opaque pixels (ignores stray floating leaves/petals)
                q10, q90 = np.percentile(xs, [10, 90])
                hws.append(0.5 * float(q90 - q10) / sw)
        return (float(np.median(cxs)) if cxs else base_cx, float(np.median(hws)) if hws else 0.20)

    mid_v = 0.5 * (tie_v_bot + tie_v_top)
    cx_bot, hw_bot = band_cx_hw(mid_v, tie_v_bot)
    cx_top, hw_top = band_cx_hw(tie_v_top, mid_v)
    if not is_tree:
        # Architectural stone/wood columns have strictly vertical central shafts aligned to base_cx.
        tie_u_bot = base_cx
        tie_u_top = base_cx
    else:
        tie_u_bot = cx_bot
        tie_u_top = cx_top
    tie_hw = max(0.05, 0.5 * (hw_bot + hw_top))
    return (base_cx, base_w_frac, tie_u_bot, tie_u_top, tie_hw)


def extract_single_cell(cell: np.ndarray, label: str = "single") -> np.ndarray:
    ch, cw, _ = cell.shape
    dist_white = np.linalg.norm(255.0 - cell.astype(np.float32), axis=2)
    lum = cell.mean(axis=2)
    sat = cell.max(axis=2).astype(np.float32) - cell.min(axis=2).astype(np.float32)
    is_bg_like = (dist_white <= 22.0) | ((lum > 236.0) & (sat < 44.0))
    non_bg = (~is_bg_like).astype(np.uint8)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closed = cv2.morphologyEx(non_bg, cv2.MORPH_CLOSE, k3)

    padded = cv2.copyMakeBorder(closed, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    ff = padded.copy()
    mask = np.zeros((ch + 4, cw + 4), dtype=np.uint8)
    cv2.floodFill(ff, mask, (0, 0), 2)
    solid = (1 - (ff[1:-1, 1:-1] == 2).astype(np.uint8))

    white_holes = ((dist_white < 14.0) & (solid > 0)).astype(np.uint8)
    nh, hlabels, hstats, _ = cv2.connectedComponentsWithStats(white_holes, connectivity=4)
    for hl in range(1, nh):
        if int(hstats[hl, cv2.CC_STAT_AREA]) >= 120:
            solid[hlabels == hl] = 0

    solid = cv2.erode(solid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    ys, xs = np.where(solid > 0)
    if len(xs) < 200:
        raise RuntimeError(f"Cell {label} has too few foreground pixels ({len(xs)})")
    pad = 4
    by0 = max(0, int(ys.min()) - pad)
    by1 = min(ch, int(ys.max()) + pad + 1)
    bx0 = max(0, int(xs.min()) - pad)
    bx1 = min(cw, int(xs.max()) + pad + 1)

    sub_rgb = cell[by0:by1, bx0:bx1].astype(np.float32)
    sub_solid = solid[by0:by1, bx0:bx1]

    dist_in = cv2.distanceTransform(sub_solid, cv2.DIST_L2, 3)
    dist_out = cv2.distanceTransform(1 - sub_solid, cv2.DIST_L2, 3)
    sub_dw = np.linalg.norm(255.0 - sub_rgb, axis=2)

    alpha = np.zeros_like(dist_in, dtype=np.float32)
    alpha[sub_solid > 0] = 1.0
    rim = (sub_solid > 0) & (dist_in <= 1.8)
    alpha[rim] = np.clip((sub_dw[rim] - 18.0) / 42.0, 0.0, 1.0)
    outer_rim = (sub_solid == 0) & (dist_out <= 1.1) & (sub_dw > 24.0)
    alpha[outer_rim] = np.clip((sub_dw[outer_rim] - 24.0) / 56.0, 0.0, 0.55)

    dehalo_rgb = sub_rgb.copy()
    semi = (alpha > 0.05) & (alpha < 0.98)
    if np.any(semi):
        a_safe = np.maximum(alpha[semi, None], 0.28)
        dehalo_rgb[semi] = np.clip((sub_rgb[semi] - 255.0 * (1.0 - a_safe)) / a_safe, 0.0, 255.0)

    core = (alpha > 0.65).astype(np.uint8)
    if core.any():
        _, nearest_idx = cv2.distanceTransformWithLabels(
            1 - core, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
        )
        coords = np.argwhere(core > 0)
        flat_rgb = dehalo_rgb[coords[:, 0], coords[:, 1]]
        lbl_map = np.clip(nearest_idx - 1, 0, len(coords) - 1)
        filled = flat_rgb[lbl_map]
        dehalo_rgb = np.where(alpha[:, :, None] > 0.35, dehalo_rgb, filled)

    rgba = np.zeros((by1 - by0, bx1 - bx0, 4), dtype=np.uint8)
    rgba[:, :, :3] = np.clip(dehalo_rgb, 0, 255).astype(np.uint8)
    rgba[:, :, 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    return rgba


def extract_anchors(sheet_path: Path) -> list[np.ndarray]:
    im = Image.open(sheet_path).convert("RGB")
    im = ImageEnhance.Color(im).enhance(1.10)
    im = ImageEnhance.Contrast(im).enhance(1.04)
    rgb = np.array(im, dtype=np.uint8)
    h, w, _ = rgb.shape

    row_h = h / 2.0
    col_w = w / 5.0
    crops: list[np.ndarray] = []

    for r in range(2):
        for c in range(5):
            y0 = int(round(r * row_h))
            y1 = int(round((r + 1) * row_h))
            x0 = int(round(c * col_w))
            x1 = int(round((c + 1) * col_w))
            crops.append(extract_single_cell(rgb[y0:y1, x0:x1], f"({r},{c})"))

    return crops


def pack_atlas(crops: list[np.ndarray]) -> tuple[Image.Image, list[dict]]:
    # Pack 2 rows x 5 cols into a 1024 x 1024 atlas with 8 px gutters.
    atlas_w, atlas_h = 1024, 1024
    gutter = 10
    slot_w = (atlas_w - gutter * 6) // 5  # 192
    slot_h = (atlas_h - gutter * 3) // 2  # 497

    atlas = Image.new("RGBA", (atlas_w, atlas_h), (0, 0, 0, 0))
    entries = []

    for idx, rgba in enumerate(crops):
        r = idx // 5
        c = idx % 5
        im = Image.fromarray(rgba, "RGBA")
        sw, sh = im.size
        scale = min(slot_w / sw, slot_h / sh)
        nw = max(1, int(round(sw * scale)))
        nh = max(1, int(round(sh * scale)))
        rs = im.resize((nw, nh), Image.Resampling.LANCZOS)

        px = gutter + c * (slot_w + gutter) + (slot_w - nw) // 2
        py = gutter + r * (slot_h + gutter) + (slot_h - nh) // 2
        atlas.paste(rs, (px, py))

        name, gu, gv, cu, cv, bv, tb, tt, is_tree = ANCHOR_META[idx]
        bcx, bwf, tub, tut, thw = measure_anchor_geom(np.array(rs)[:, :, 3], tb, tt, is_tree)
        entries.append({
            "name": name,
            "u0": px / atlas_w,
            "v0": py / atlas_h,
            "u1": (px + nw) / atlas_w,
            "v1": (py + nh) / atlas_h,
            "aspect": nw / nh,
            "glow_u": gu,
            "glow_v": gv,
            "crown_u": cu,
            "crown_v": cv,
            "base_cx": bcx,
            "base_v": bv,
            "base_w_frac": bwf,
            "tie_u_bot": tub,
            "tie_v_bot": tb,
            "tie_u_top": tut,
            "tie_v_top": tt,
            "tie_hw": thw,
            "is_tree": is_tree,
        })

    return atlas, entries


def emit_sx(entries: list[dict]) -> str:
    lines = [
        "// Auto-generated by tools/map_cutouts/build_river_anchors.py",
        "// 10 unique hand-painted watercolor glowing biome anchor columns & trees (2 variants x 5 stone biomes)",
        "// packed in assets/map/river_anchors.png.",
        "",
        "@import \"modules/std.sx\";",
        "@import \"stages.sx\";",
        "",
        "RIVER_ANCHOR_COUNT :: 10;",
        "",
        "RiverAnchorSprite :: struct {",
        "    u0: f32;",
        "    v0: f32;",
        "    u1: f32;",
        "    v1: f32;",
        "    // width / height ratio of the tight cropped silhouette.",
        "    aspect: f32;",
        "    // Warm lantern/crystal/sun/star bloom center inside the sprite [0..1].",
        "    glow_u: f32;",
        "    glow_v: f32;",
        "    // Natural swallow perch seat near the crown [0..1].",
        "    crown_u: f32;",
        "    crown_v: f32;",
        "    // Measured ground-contact footprint center & width fraction in [0..1].",
        "    base_cx: f32;",
        "    base_v: f32;",
        "    base_w_frac: f32;",
        "    // Measured trunk/shaft tie band [tie_bot -> tie_top] & half silhouette width where the 5 strings lash on.",
        "    tie_u_bot: f32;",
        "    tie_v_bot: f32;",
        "    tie_u_top: f32;",
        "    tie_v_top: f32;",
        "    tie_hw: f32;",
        "    is_tree: bool;",
        "}",
        "",
        "RIVER_ANCHORS : [RIVER_ANCHOR_COUNT]RiverAnchorSprite : .[",
    ]
    for e in entries:
        b = "true" if e["is_tree"] else "false"
        lines.append(
            f"    .{{ u0 = {e['u0']:.6f}, v0 = {e['v0']:.6f}, u1 = {e['u1']:.6f}, v1 = {e['v1']:.6f}, "
            f"aspect = {e['aspect']:.4f}, glow_u = {e['glow_u']:.3f}, glow_v = {e['glow_v']:.3f}, "
            f"crown_u = {e['crown_u']:.3f}, crown_v = {e['crown_v']:.3f}, "
            f"base_cx = {e['base_cx']:.4f}, base_v = {e['base_v']:.3f}, base_w_frac = {e['base_w_frac']:.4f}, "
            f"tie_u_bot = {e['tie_u_bot']:.4f}, tie_v_bot = {e['tie_v_bot']:.3f}, "
            f"tie_u_top = {e['tie_u_top']:.4f}, tie_v_top = {e['tie_v_top']:.3f}, "
            f"tie_hw = {e['tie_hw']:.4f}, is_tree = {b} }}, // {e['name']}"
        )
    lines.extend([
        "];",
        "",
        "// Biome-matched anchor column/tree variant for stone `lv` (1..LEVEL_COUNT).",
        "// Alternates primary & secondary silhouette variants along each stage for organic variety.",
        "river_anchor_for_level :: (lv: i64) -> RiverAnchorSprite {",
        "    st := stage_of_stone(lv);",
        "    idx_in_stage := lv - stage_first_stone(st);",
        "    variant := idx_in_stage % 2;",
        "    RIVER_ANCHORS[variant * STONE_STAGE_COUNT + st]",
        "}",
        "",
    ])
    return "\n".join(lines)


def remeasure_existing() -> None:
    import re
    txt = OUT_SX.read_text(encoding="utf-8")
    rows = re.findall(
        r"u0 = ([\d.]+), v0 = ([\d.]+), u1 = ([\d.]+), v1 = ([\d.]+), aspect = ([\d.]+)",
        txt,
    )
    if len(rows) != 10:
        raise RuntimeError(f"Expected 10 anchors in {OUT_SX}, found {len(rows)}")
    atlas = np.array(Image.open(OUT_ATLAS).convert("RGBA"))
    ah, aw, _ = atlas.shape
    entries = []
    for idx, (u0, v0, u1, v1, asp) in enumerate(rows):
        x0, y0 = int(round(float(u0) * aw)), int(round(float(v0) * ah))
        x1, y1 = int(round(float(u1) * aw)), int(round(float(v1) * ah))
        name, gu, gv, cu, cv, bv, tb, tt, is_tree = ANCHOR_META[idx]
        bcx, bwf, tub, tut, thw = measure_anchor_geom(atlas[y0:y1, x0:x1, 3], tb, tt, is_tree)
        entries.append({
            "name": name,
            "u0": float(u0), "v0": float(v0), "u1": float(u1), "v1": float(v1),
            "aspect": float(asp),
            "glow_u": gu, "glow_v": gv, "crown_u": cu, "crown_v": cv,
            "base_cx": bcx, "base_v": bv, "base_w_frac": bwf,
            "tie_u_bot": tub, "tie_v_bot": tb, "tie_u_top": tut, "tie_v_top": tt,
            "tie_hw": thw, "is_tree": is_tree,
        })
    OUT_SX.write_text(emit_sx(entries), encoding="utf-8")
    print(f"Remeasured and wrote {OUT_SX}")


def replace_slot_and_remeasure(slot_idx: int, img_path: Path, preview_path: Path | None = None) -> None:
    import re
    txt = OUT_SX.read_text(encoding="utf-8")
    rows = re.findall(
        r"u0 = ([\d.]+), v0 = ([\d.]+), u1 = ([\d.]+), v1 = ([\d.]+), aspect = ([\d.]+)",
        txt,
    )
    if len(rows) != 10:
        raise RuntimeError(f"Expected 10 anchors in {OUT_SX}, found {len(rows)}")
    atlas = Image.open(OUT_ATLAS).convert("RGBA")
    atlas_w, atlas_h = atlas.size
    gutter = 10
    slot_w = (atlas_w - gutter * 6) // 5
    slot_h = (atlas_h - gutter * 3) // 2

    im = Image.open(img_path).convert("RGB")
    im = ImageEnhance.Color(im).enhance(1.10)
    im = ImageEnhance.Contrast(im).enhance(1.04)
    rgba = extract_single_cell(np.array(im, dtype=np.uint8), f"slot_{slot_idx}")

    r = slot_idx // 5
    c = slot_idx % 5
    sx0 = gutter + c * (slot_w + gutter)
    sy0 = gutter + r * (slot_h + gutter)
    # Clear old slot pixels completely
    clear = Image.new("RGBA", (slot_w, slot_h), (0, 0, 0, 0))
    atlas.paste(clear, (sx0, sy0))

    crop_im = Image.fromarray(rgba, "RGBA")
    sw, sh = crop_im.size
    scale = min(slot_w / sw, slot_h / sh)
    nw = max(1, int(round(sw * scale)))
    nh = max(1, int(round(sh * scale)))
    rs = crop_im.resize((nw, nh), Image.Resampling.LANCZOS)
    px = sx0 + (slot_w - nw) // 2
    py = sy0 + (slot_h - nh) // 2
    atlas.paste(rs, (px, py))
    atlas.save(OUT_ATLAS, optimize=True)

    arr = np.array(atlas)
    entries = []
    for idx, (u0_s, v0_s, u1_s, v1_s, asp_s) in enumerate(rows):
        if idx == slot_idx:
            u0, v0, u1, v1, asp = px / atlas_w, py / atlas_h, (px + nw) / atlas_w, (py + nh) / atlas_h, nw / nh
            x0, y0, x1, y1 = px, py, px + nw, py + nh
        else:
            u0, v0, u1, v1, asp = float(u0_s), float(v0_s), float(u1_s), float(v1_s), float(asp_s)
            x0, y0 = int(round(u0 * atlas_w)), int(round(v0 * atlas_h))
            x1, y1 = int(round(u1 * atlas_w)), int(round(v1 * atlas_h))
        name, gu, gv, cu, cv, bv, tb, tt, is_tree = ANCHOR_META[idx]
        bcx, bwf, tub, tut, thw = measure_anchor_geom(arr[y0:y1, x0:x1, 3], tb, tt, is_tree)
        entries.append({
            "name": name,
            "u0": u0, "v0": v0, "u1": u1, "v1": v1, "aspect": asp,
            "glow_u": gu, "glow_v": gv, "crown_u": cu, "crown_v": cv,
            "base_cx": bcx, "base_v": bv, "base_w_frac": bwf,
            "tie_u_bot": tub, "tie_v_bot": tb, "tie_u_top": tut, "tie_v_top": tt,
            "tie_hw": thw, "is_tree": is_tree,
        })
    OUT_SX.write_text(emit_sx(entries), encoding="utf-8")

    if preview_path is not None:
        bg = Image.new("RGBA", atlas.size, (52, 118, 134, 255))
        comp = Image.alpha_composite(bg, atlas).convert("RGB")
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        comp.save(preview_path, quality=92)
    print(f"Replaced slot {slot_idx} in {OUT_ATLAS}, wrote {OUT_SX}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", type=Path, default=None)
    ap.add_argument("--remeasure", action="store_true")
    ap.add_argument("--replace-slot", type=int, default=None)
    ap.add_argument("--slot-image", type=Path, default=None)
    ap.add_argument("--preview", type=Path, default=None)
    args = ap.parse_args()

    if args.replace_slot is not None:
        if args.slot_image is None:
            ap.error("--slot-image is required with --replace-slot")
        replace_slot_and_remeasure(args.replace_slot, args.slot_image, args.preview)
        return
    if args.remeasure:
        remeasure_existing()
        return
    if args.sheet is None:
        ap.error("--sheet is required unless --remeasure is set")

    crops = extract_anchors(args.sheet)
    atlas, entries = pack_atlas(crops)
    OUT_ATLAS.parent.mkdir(parents=True, exist_ok=True)
    atlas.save(OUT_ATLAS, optimize=True)
    OUT_SX.write_text(emit_sx(entries))

    if args.preview is not None:
        bg = Image.new("RGBA", atlas.size, (52, 118, 134, 255))
        comp = Image.alpha_composite(bg, atlas).convert("RGB")
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        comp.save(args.preview, quality=92)
    print(f"Wrote {OUT_ATLAS} ({OUT_ATLAS.stat().st_size // 1024} KiB), {OUT_SX}")


if __name__ == "__main__":
    main()
