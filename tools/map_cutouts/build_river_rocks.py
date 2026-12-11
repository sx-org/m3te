#!/usr/bin/env python3
"""Extract all 26 unique hand-painted watercolor river rocks from 3 pure-white sprite sheets,
pack them into assets/map/river_rocks.png, and emit src/game/river_rocks_data.sx.

Usage:
    /opt/homebrew/bin/uv run --with pillow --with numpy --with opencv-python-headless \
        python3 tools/map_cutouts/build_river_rocks.py \
        --sheet1 <10-rock sheet> --sheet2 <8-rock winter+spring sheet> --sheet3 <9-rock summer+autumn+sky sheet>
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_ATLAS = REPO_ROOT / "assets" / "map" / "river_rocks.png"
OUT_SX = REPO_ROOT / "src" / "game" / "river_rocks_data.sx"


def extract_grid_rocks(sheet_path: Path, rows: int, cols: int) -> list[np.ndarray]:
    """Extract `rows * cols` isolated watercolor rocks from a pure-white sheet in row-major order."""
    im = Image.open(sheet_path).convert("RGB")
    im = ImageEnhance.Color(im).enhance(1.12)
    im = ImageEnhance.Contrast(im).enhance(1.04)
    rgb = np.array(im, dtype=np.uint8)
    h, w, _ = rgb.shape

    dist_white = np.linalg.norm(255.0 - rgb.astype(np.float32), axis=2)
    non_bg = (dist_white > 16.0).astype(np.uint8)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closed = cv2.morphologyEx(non_bg, cv2.MORPH_CLOSE, k3)

    padded = cv2.copyMakeBorder(closed, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    ff = padded.copy()
    mask = np.zeros((h + 4, w + 4), dtype=np.uint8)
    cv2.floodFill(ff, mask, (0, 0), 2)
    exterior = (ff[1:-1, 1:-1] == 2).astype(np.uint8)
    solid = (1 - exterior).astype(np.uint8)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(solid, connectivity=8)
    major = [lbl for lbl in range(1, num_labels) if int(stats[lbl, cv2.CC_STAT_AREA]) >= 2200]
    minor = [lbl for lbl in range(1, num_labels) if 12 <= int(stats[lbl, cv2.CC_STAT_AREA]) < 2200]

    expected = rows * cols
    if len(major) != expected:
        raise RuntimeError(
            f"{sheet_path.name}: expected {expected} rocks, found {len(major)} "
            f"(areas={sorted([int(stats[l, cv2.CC_STAT_AREA]) for l in major], reverse=True)})"
        )

    # Merge any tiny detached moss/petal/pebble flecks into nearest rock within 30px
    merged = labels.copy()
    for ml in minor:
        mx, my, mw, mh, _ = stats[ml]
        mcx, mcy = mx + mw * 0.5, my + mh * 0.5
        best_lbl, best_d = None, 32.0
        for jl in major:
            jx, jy, jw, jh, _ = stats[jl]
            dx = max(0.0, max(jx - mcx, mcx - (jx + jw)))
            dy = max(0.0, max(jy - mcy, mcy - (jy + jh)))
            d = math.hypot(dx, dy)
            if d < best_d:
                best_d, best_lbl = d, jl
        merged[labels == ml] = best_lbl if best_lbl is not None else 0

    # Sort into `rows` horizontal rows, then left-to-right within each row
    by_y = sorted(major, key=lambda l: float(centroids[l][1]))
    ordered: list[int] = []
    for r in range(rows):
        row_lbls = sorted(by_y[r * cols : (r + 1) * cols], key=lambda l: float(centroids[l][0]))
        ordered.extend(row_lbls)

    rocks: list[np.ndarray] = []
    for lbl in ordered:
        ys, xs = np.where(merged == lbl)
        pad = 4
        y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + 1 + pad)
        x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + 1 + pad)

        sub_rgb = rgb[y0:y1, x0:x1, :].copy()
        sub_dist = dist_white[y0:y1, x0:x1]
        sub_fg = (merged[y0:y1, x0:x1] == lbl).astype(np.uint8)

        # Clean outer anti-aliased edge + inward pigment pull to prevent white halos on water
        sub_ext = (1 - sub_fg).astype(np.uint8)
        dil_ext1 = cv2.dilate(sub_ext, k3, iterations=1)
        sub_fg[(sub_fg > 0) & (dil_ext1 > 0) & (sub_dist < 30.0)] = 0
        sub_ext = (1 - sub_fg).astype(np.uint8)

        dil_ext = cv2.dilate(sub_ext, k3, iterations=1)
        dil_fg = cv2.dilate(sub_fg, k3, iterations=1)
        rim = (dil_ext > 0) & (dil_fg > 0)

        alpha_f = sub_fg.astype(np.float32)
        soft_ramp = np.clip((sub_dist - 12.0) / 38.0, 0.0, 1.0)
        alpha_f = np.where(rim, np.minimum(alpha_f, soft_ramp), alpha_f)
        alpha_blur = cv2.GaussianBlur(alpha_f, (0, 0), 0.55)
        alpha_f = np.where(rim, alpha_blur, alpha_f)
        alpha_f = np.where(sub_ext > 0, np.where(rim, np.minimum(alpha_f, soft_ramp), 0.0), alpha_f)

        rgb_f = sub_rgb.astype(np.float32)
        core_fg = cv2.erode(sub_fg, k3, iterations=2)
        if core_fg.any():
            _, labels_dt = cv2.distanceTransformWithLabels(
                (1 - core_fg).astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
            )
            core_ys, core_xs = np.where(core_fg > 0)
            lbl_idx = np.clip(labels_dt - 1, 0, len(core_ys) - 1)
            nearest_rgb = rgb_f[core_ys[lbl_idx], core_xs[lbl_idx], :]
            edge_zone = (alpha_f > 0.01) & (core_fg == 0)
            a_safe = np.maximum(alpha_f, 0.30)[:, :, None]
            unpre = np.clip((rgb_f - (1.0 - alpha_f[:, :, None]) * 255.0) / a_safe, 0.0, 255.0)
            pull = np.where(alpha_f < 0.85, 0.70, 0.25)[:, :, None]
            rgb_clean = np.where(edge_zone[:, :, None], unpre * (1.0 - pull) + nearest_rgb * pull, rgb_f)
        else:
            rgb_clean = rgb_f
        rgb_clean = np.where(alpha_f[:, :, None] <= 0.02, 0.0, rgb_clean)

        rgba = np.dstack([
            np.clip(rgb_clean, 0, 255).astype(np.uint8),
            np.clip(alpha_f * 255.0, 0, 255).astype(np.uint8),
        ])
        nz = np.where(rgba[:, :, 3] > 6)
        cy0, cy1 = max(0, int(nz[0].min()) - 1), min(rgba.shape[0], int(nz[0].max()) + 2)
        cx0, cx1 = max(0, int(nz[1].min()) - 1), min(rgba.shape[1], int(nz[1].max()) + 2)
        crop = rgba[cy0:cy1, cx0:cx1, :]

        # Normalize to crisp ~220px wide sprite while keeping exact sculpted aspect ratio
        ch, cw, _ = crop.shape
        target_max = 228
        sc = target_max / max(cw, ch)
        nw, nh = max(32, int(round(cw * sc))), max(32, int(round(ch * sc)))
        pil = Image.fromarray(crop, mode="RGBA").resize((nw, nh), Image.Resampling.LANCZOS)
        r_ch, g_ch, b_ch, a_ch = pil.split()
        rgb_sharp = Image.merge("RGB", (r_ch, g_ch, b_ch)).filter(ImageFilter.UnsharpMask(radius=0.9, percent=40, threshold=3))
        r2, g2, b2 = rgb_sharp.split()
        rocks.append(np.array(Image.merge("RGBA", (r2, g2, b2, a_ch)), dtype=np.uint8))

    return rocks


def measure_rock_plateau(alpha: np.ndarray, lv_1based: int) -> tuple[float, float, float, float]:
    """Measure the solid upper-face plateau ellipse (pcx, pcy, prx, pry) in normalized [0..1] sprite coords."""
    sub = alpha > 180
    sh, sw = sub.shape
    band: list[tuple[float, float, float, float, float]] = []
    for yf in np.linspace(0.20, 0.58, 39):
        ry = min(sh - 1, int(round(yf * sh)))
        xs = np.where(sub[ry])[0]
        if len(xs) > 4:
            band.append((float(yf), xs[0] / sw, xs[-1] / sw, (xs[-1] - xs[0]) / sw, 0.5 * (xs[0] + xs[-1]) / sw))
    crown = [b for b in band if 0.24 <= b[0] <= 0.52]
    pcx = float(np.median([b[4] for b in crown])) if crown else 0.5
    col_x = min(sw - 1, max(0, int(round(pcx * sw))))
    ys_col = np.where(sub[:, col_x])[0]
    y_top = ys_col[0] / sh if len(ys_col) else 0.1
    y_bot = ys_col[-1] / sh if len(ys_col) else 0.9
    # Tall cliff crag / stepped dais rocks have their flat landing table higher on the silhouette.
    top_frac = 0.31 if lv_1based in (3, 8, 14, 26) else 0.38
    pcy = y_top + top_frac * (y_bot - y_top)
    near = [b for b in band if abs(b[0] - pcy) <= 0.09]
    safe_l = max(b[1] for b in near) if near else 0.15
    safe_r = min(b[2] for b in near) if near else 0.85
    prx = max(0.22, 0.5 * (safe_r - safe_l) * 0.86)
    pcx_safe = 0.5 * (safe_l + safe_r)
    pry = max(0.14, 0.22 * (y_bot - y_top))
    return (pcx_safe, pcy, prx, pry)


RIVER_ROCK_CONTOUR_N = 16


def measure_rock_contour(alpha: np.ndarray, n_pts: int = RIVER_ROCK_CONTOUR_N) -> tuple[list[float], list[float], float, float]:
    """Extract a smooth clockwise `n_pts`-vertex normalized [0..1] outer silhouette contour of the rock
    plus `(sub_u0, sub_u1)`, the rock's exact left & right edges along the locked waterline `v = 0.72`."""
    sh, sw = alpha.shape
    mask = (alpha > 96).astype(np.uint8)
    # Close tiny pinholes so the outer contour cleanly hugs the silhouette.
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k5)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        angs = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
        return (
            [0.5 + 0.44 * math.cos(a) for a in angs],
            [0.5 + 0.42 * math.sin(a) for a in angs],
            0.10,
            0.90,
        )
    cnt = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    # Enforce clockwise order in screen coordinates (positive signed shoelace area when y grows down).
    x = cnt[:, 0]
    y = cnt[:, 1]
    area2 = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    if area2 < 0.0:
        cnt = cnt[::-1].copy()

    # Smooth raw pixel staircase with circular rolling average, then resample evenly by arc length.
    m = len(cnt)
    win = max(3, min(11, (m // 48) | 1))
    pad_w = win // 2
    ext = np.vstack([cnt[-pad_w:], cnt, cnt[:pad_w]])
    kernel = np.ones(win, dtype=np.float64) / float(win)
    sx = np.convolve(ext[:, 0], kernel, mode="valid")
    sy = np.convolve(ext[:, 1], kernel, mode="valid")
    smooth = np.column_stack([sx, sy])

    # Rotate contour start so vertex 0 is closest to the top-center of the rock (consistent phase).
    top_idx = int(np.argmin((smooth[:, 0] / max(1.0, sw) - 0.5) ** 2 + (smooth[:, 1] / max(1.0, sh)) ** 2))
    smooth = np.roll(smooth, -top_idx, axis=0)

    closed = np.vstack([smooth, smooth[0:1]])
    seg_d = np.hypot(np.diff(closed[:, 0]), np.diff(closed[:, 1]))
    cum = np.concatenate([[0.0], np.cumsum(seg_d)])
    total = float(cum[-1]) if cum[-1] > 1e-6 else 1.0
    targets = np.linspace(0.0, total, n_pts, endpoint=False)
    us = np.interp(targets, cum, closed[:, 0]) / max(1.0, float(sw))
    vs = np.interp(targets, cum, closed[:, 1]) / max(1.0, float(sh))

    # Measure exact left/right submerged waterline edges around v = 0.72.
    ry0 = max(0, int(round(0.68 * sh)))
    ry1 = min(sh, int(round(0.75 * sh)) + 1)
    band_xs = np.where(mask[ry0:ry1, :] > 0)[1]
    if len(band_xs) > 4:
        sub_u0 = float(np.percentile(band_xs, 2)) / max(1.0, float(sw))
        sub_u1 = float(np.percentile(band_xs, 98)) / max(1.0, float(sw))
    else:
        sub_u0, sub_u1 = 0.12, 0.88

    return (
        [float(np.clip(v, 0.01, 0.99)) for v in us],
        [float(np.clip(v, 0.01, 0.99)) for v in vs],
        float(np.clip(sub_u0, 0.02, 0.45)),
        float(np.clip(sub_u1, 0.55, 0.98)),
    )


def emit_rocks_sx(entries: list[dict]) -> None:
    lines = [
        "// Generated by tools/map_cutouts/build_river_rocks.py — 26 unique hand-painted watercolor river rocks.",
        "",
        '@import "levels.sx";',
        "",
        f"RIVER_ROCK_CONTOUR_N :: {RIVER_ROCK_CONTOUR_N};",
        "",
        "RiverRockSprite :: struct {",
        "    u0: f32;",
        "    v0: f32;",
        "    u1: f32;",
        "    v1: f32;",
        "    aspect: f32;",
        "    // Measured solid top-plateau ellipse (center & half-axes) in normalized [0..1] sprite coords.",
        "    pcx: f32;",
        "    pcy: f32;",
        "    prx: f32;",
        "    pry: f32;",
        "    // Exact left & right silhouette edges at the submerged locked waterline (v = 0.72).",
        "    sub_u0: f32;",
        "    sub_u1: f32;",
        "    // Measured 16-vertex clockwise outer rock silhouette contour in normalized [0..1] sprite coords.",
        "    cu: [RIVER_ROCK_CONTOUR_N]f32;",
        "    cv: [RIVER_ROCK_CONTOUR_N]f32;",
        "}",
        "",
        "RIVER_ROCKS : [LEVEL_COUNT]RiverRockSprite : .[",
    ]
    for e in entries:
        cu_s = ", ".join(f"{v:.4f}" for v in e["cu"])
        cv_s = ", ".join(f"{v:.4f}" for v in e["cv"])
        lines.append(
            f"    .{{ u0 = {e['u0']:.6f}, v0 = {e['v0']:.6f}, u1 = {e['u1']:.6f}, v1 = {e['v1']:.6f}, "
            f"aspect = {e['aspect']:.4f}, pcx = {e['pcx']:.4f}, pcy = {e['pcy']:.4f}, "
            f"prx = {e['prx']:.4f}, pry = {e['pry']:.4f}, sub_u0 = {e['sub_u0']:.4f}, sub_u1 = {e['sub_u1']:.4f}, "
            f"cu = .[ {cu_s} ], cv = .[ {cv_s} ] }}, // {e['lv']}: {e['name']}"
        )
    lines.append("];")
    lines.append("")
    OUT_SX.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT_SX}")


def remeasure_existing() -> None:
    import re
    txt = OUT_SX.read_text(encoding="utf-8")
    rows = re.findall(
        r"u0 = ([\d.]+), v0 = ([\d.]+), u1 = ([\d.]+), v1 = ([\d.]+), aspect = ([\d.]+).*?// (\d+): (\S+)",
        txt,
    )
    if len(rows) != 26:
        raise RuntimeError(f"Expected 26 rocks in {OUT_SX}, found {len(rows)}")
    atlas = np.array(Image.open(OUT_ATLAS).convert("RGBA"))
    ah, aw, _ = atlas.shape
    entries = []
    for u0, v0, u1, v1, asp, lv_s, name in rows:
        lv = int(lv_s)
        x0, y0 = int(round(float(u0) * aw)), int(round(float(v0) * ah))
        x1, y1 = int(round(float(u1) * aw)), int(round(float(v1) * ah))
        alpha_crop = atlas[y0:y1, x0:x1, 3]
        pcx, pcy, prx, pry = measure_rock_plateau(alpha_crop, lv)
        cu, cv, sub_u0, sub_u1 = measure_rock_contour(alpha_crop)
        entries.append({
            "lv": lv, "name": name,
            "u0": float(u0), "v0": float(v0), "u1": float(u1), "v1": float(v1),
            "aspect": float(asp), "pcx": pcx, "pcy": pcy, "prx": prx, "pry": pry,
            "sub_u0": sub_u0, "sub_u1": sub_u1, "cu": cu, "cv": cv,
        })
    emit_rocks_sx(entries)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sheet1", type=Path, default=None)
    parser.add_argument("--sheet2", type=Path, default=None)
    parser.add_argument("--sheet3", type=Path, default=None)
    parser.add_argument("--preview", type=Path, default=None)
    parser.add_argument("--remeasure", action="store_true")
    args = parser.parse_args()

    if args.remeasure:
        remeasure_existing()
        return

    if args.sheet1 is None or args.sheet2 is None or args.sheet3 is None:
        parser.error("--sheet1, --sheet2, and --sheet3 are required unless --remeasure is set")

    s1 = extract_grid_rocks(args.sheet1, rows=2, cols=5)  # row0: W1,Sp1,Su1,Au1,Sk1 ; row1: W2,Sp2,Su2,Au2,Sk2
    s2 = extract_grid_rocks(args.sheet2, rows=2, cols=4)  # row0: W3,W4,Sp3,Sp4 ; row1: Sp5,Sp6,Sp7,Sp8
    s3 = extract_grid_rocks(args.sheet3, rows=3, cols=3)  # row0: Su3,Su4,Su5 ; row1: Su6,Au3,Au4 ; row2: Sk3,Sk4,Sk5

    # Assemble all 26 unique rocks in exact level order (Stones 1..26):
    # Winter (4):  s1[0], s1[5], s2[0], s2[1]
    # Spring (7):  s1[1], s1[6], s2[2], s2[3], s2[4], s2[5], s2[6]
    # Summer (6):  s1[2], s1[7], s3[0], s3[1], s3[2], s3[3]
    # Autumn (4):  s1[3], s1[8], s3[4], s3[5]
    # Sky    (5):  s1[4], s1[9], s3[6], s3[7], s3[8]
    ordered_26: list[tuple[str, np.ndarray]] = [
        ("winter_1", s1[0]), ("winter_2", s1[5]), ("winter_3", s2[0]), ("winter_4", s2[1]),
        ("spring_1", s1[1]), ("spring_2", s1[6]), ("spring_3", s2[2]), ("spring_4", s2[3]),
        ("spring_5", s2[4]), ("spring_6", s2[5]), ("spring_7", s2[6]),
        ("summer_1", s1[2]), ("summer_2", s1[7]), ("summer_3", s3[0]), ("summer_4", s3[1]),
        ("summer_5", s3[2]), ("summer_6", s3[3]),
        ("autumn_1", s1[3]), ("autumn_2", s1[8]), ("autumn_3", s3[4]), ("autumn_4", s3[5]),
        ("sky_1",    s1[4]), ("sky_2",    s1[9]), ("sky_3",    s3[6]), ("sky_4",    s3[7]),
        ("sky_5",    s3[8]),
    ]
    assert len(ordered_26) == 26

    # Shelf-pack 26 rocks into a 1536xH RGBA atlas with 8 px gutters.
    atlas_w = 1536
    pad = 8
    x, y, row_h = pad, pad, 0
    placed: list[tuple[int, int, int, int]] = []
    for _, arr in ordered_26:
        rh, rw, _ = arr.shape
        if x + rw + pad > atlas_w:
            x = pad
            y += row_h + pad
            row_h = 0
        placed.append((x, y, rw, rh))
        x += rw + pad
        row_h = max(row_h, rh)

    atlas_h = ((y + row_h + pad + 63) // 64) * 64
    atlas = Image.new("RGBA", (atlas_w, atlas_h), (0, 0, 0, 0))
    for (_, arr), (px, py, _, _) in zip(ordered_26, placed):
        atlas.paste(Image.fromarray(arr, mode="RGBA"), (px, py))

    OUT_ATLAS.parent.mkdir(parents=True, exist_ok=True)
    atlas.save(OUT_ATLAS, format="PNG", optimize=True)
    print(f"Saved {OUT_ATLAS} ({atlas_w}x{atlas_h}, {os.path.getsize(OUT_ATLAS) // 1024} KiB, 26 unique rocks)")

    if args.preview is not None:
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        bg = Image.new("RGBA", (atlas_w, atlas_h), (78, 148, 168, 255))
        bg.alpha_composite(atlas)
        bg.convert("RGB").save(args.preview, format="JPEG", quality=92)
        print(f"Saved preview {args.preview}")

    entries = []
    for idx, ((name, arr), (px, py, rw, rh)) in enumerate(zip(ordered_26, placed)):
        alpha_crop = arr[:, :, 3]
        pcx, pcy, prx, pry = measure_rock_plateau(alpha_crop, idx + 1)
        cu, cv, sub_u0, sub_u1 = measure_rock_contour(alpha_crop)
        entries.append({
            "lv": idx + 1, "name": name,
            "u0": px / atlas_w, "v0": py / atlas_h,
            "u1": (px + rw) / atlas_w, "v1": (py + rh) / atlas_h,
            "aspect": rw / max(1.0, float(rh)),
            "pcx": pcx, "pcy": pcy, "prx": prx, "pry": pry,
            "sub_u0": sub_u0, "sub_u1": sub_u1, "cu": cu, "cv": cv,
        })
    emit_rocks_sx(entries)


if __name__ == "__main__":
    main()
