"""M3teCrystal Display Typeface Generator (Display + FacetLight + FacetDark).

Crafts the bespoke fairytale-jewel lapidary crystal glyph library for m3te
(ASCII U+0020..U+007E + × — – · ° … ‘ ’ “ ” + .notdef) and builds the three
perfectly registered TrueType faces via facet_engine.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from shapely.affinity import rotate as shp_rotate
from shapely.affinity import scale as shp_scale
from shapely.affinity import translate as shp_translate
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union
from shapely.validation import make_valid

# Support both `python3 tools/m3te_crystal/display_glyphs.py` and package import
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from facet_engine import (  # noqa: E402
    CAP_HEIGHT,
    X_HEIGHT,
    GlyphSpec,
    build_crystal_triplet,
    clean_multipolygon,
)


# ---------------------------------------------------------------------------
# Lapidary Master Proportions (UPM = 1000)
# ---------------------------------------------------------------------------

CAP = CAP_HEIGHT          # 700
XH = X_HEIGHT             # 500
BASE = 0
DESC = -180
OVER = 10                 # Peak crown/chin overshoot -> 710 / -10

# Lapidary stroke contrast (~1.48-1.51:1)
STEM = 160.0              # Vertical stems: 152-162 u (waists -6 u total -> 154 u mid)
BAR = 106.0               # Horizontals / crossbars: 98-112 u
DIAG = 118.0              # Diagonal / curved joins: 104-120 u

# Lowercase proportions (~1.51:1)
LC_STEM = 140.0
LC_BAR = 92.0
LC_DIAG = 104.0


# ---------------------------------------------------------------------------
# Core Geometry Helpers
# ---------------------------------------------------------------------------


def P(pts: Sequence[Tuple[float, float]]) -> Polygon:
    """Create a validated Shapely Polygon from 2D points."""
    poly = Polygon(pts)
    if not poly.is_valid:
        poly = make_valid(poly)
    return poly


def U(*geoms) -> Polygon | MultiPolygon:
    """Boolean union of valid non-empty geometries."""
    valid = []
    for g in geoms:
        if g is None or g.is_empty:
            continue
        if not g.is_valid:
            g = make_valid(g)
        valid.append(g)
    if not valid:
        return MultiPolygon()
    return clean_multipolygon(unary_union(valid), min_area=5.0)


def D(a, *subs) -> Polygon | MultiPolygon:
    """Boolean difference a - union(subs)."""
    if a is None or a.is_empty:
        return MultiPolygon()
    if not a.is_valid:
        a = make_valid(a)
    sub = U(*subs)
    if sub.is_empty:
        return clean_multipolygon(a, min_area=5.0)
    return clean_multipolygon(a.difference(sub), min_area=5.0)


def I(a, b) -> Polygon | MultiPolygon:
    """Boolean intersection of two geometries."""
    if a is None or a.is_empty or b is None or b.is_empty:
        return MultiPolygon()
    if not a.is_valid:
        a = make_valid(a)
    if not b.is_valid:
        b = make_valid(b)
    return clean_multipolygon(a.intersection(b), min_area=5.0)


def _norm(dx: float, dy: float) -> Tuple[float, float]:
    l = math.hypot(dx, dy)
    if l < 1e-9:
        return (0.0, 0.0)
    return (dx / l, dy / l)


def lozenge_dot(cx: float, cy: float, w: float = 152.0, h: float = 180.0) -> Polygon:
    """Tall faceted 4-point crystal lozenge dot (w:h = 1:1.184)."""
    hw = 0.5 * w
    hh = 0.5 * h
    return P([
        (cx, cy + hh),
        (cx + hw, cy),
        (cx, cy - hh),
        (cx - hw, cy),
    ])


def hollow_lozenge(
    cx: float, cy: float, w: float = 220.0, h: float = 260.0, wall: float = 56.0
) -> Polygon | MultiPolygon:
    """Hollow faceted crystal lozenge ring (used for degree ° & percent %)."""
    outer = lozenge_dot(cx, cy, w, h)
    iw = max(28.0, w - 2.0 * wall)
    ih = max(32.0, h - 2.0 * wall * (h / w))
    inner = lozenge_dot(cx, cy, iw, ih)
    return D(outer, inner)


def tapered_stem(
    cx: float,
    y0: float,
    y1: float,
    w: float = STEM,
    waist_total: float = 6.0,
    top_l: float = 24.0,
    top_r: float = 24.0,
    bot_l: float = 24.0,
    bot_r: float = 24.0,
    spur_h: float = 60.0,
    top_peak: float = 0.0,
    bot_peak: float = 0.0,
    top_bevel_l: float = 0.0,
    top_bevel_r: float = 0.0,
) -> Polygon:
    """Sculptural tapered crystal column with gentle -6u waist and chiseled wedge spurs.

    Spurs flare smoothly over `spur_h` (52-68u) into a solid engraved wedge bevel
    (never boxy rectangular slabs, never spiky barbs).
    """
    hw = 0.5 * w
    h = y1 - y0
    ym = 0.5 * (y0 + y1)
    sh = min(spur_h, 0.36 * h)
    # waist_total is total narrowing at mid-height (e.g. 6u -> 3u inward per side)
    ws = 0.5 * waist_total * (1.0 if h >= 220.0 else h / 220.0)
    toe_h = 18.0
    toe_ch = 8.0

    pts: List[Tuple[float, float]] = []

    # Top edge (left to right)
    if top_l > 0.0:
        pts.append((cx - hw - top_l + toe_ch, y1))
    else:
        pts.append((cx - hw + top_bevel_l, y1))
    if top_peak > 0.0:
        pts.append((cx, y1 + top_peak))
    if top_r > 0.0:
        pts.append((cx + hw + top_r - toe_ch, y1))
    else:
        pts.append((cx + hw - top_bevel_r, y1))

    # Right flank (top to bottom)
    if top_r > 0.0:
        pts.append((cx + hw + top_r, y1 - toe_ch))
        pts.append((cx + hw + top_r, y1 - toe_h))
        pts.append((cx + hw + 0.35 * top_r, y1 - 0.52 * sh))
        pts.append((cx + hw, y1 - sh))
    elif top_bevel_r > 0.0:
        pts.append((cx + hw, y1 - top_bevel_r))

    if ws > 0.4 and h >= 180.0:
        pts.append((cx + hw - 0.65 * ws, y1 - 0.32 * h))
        pts.append((cx + hw - ws, ym))
        pts.append((cx + hw - 0.65 * ws, y0 + 0.32 * h))

    if bot_r > 0.0:
        pts.append((cx + hw, y0 + sh))
        pts.append((cx + hw + 0.35 * bot_r, y0 + 0.52 * sh))
        pts.append((cx + hw + bot_r, y0 + toe_h))
        pts.append((cx + hw + bot_r, y0 + toe_ch))
        pts.append((cx + hw + bot_r - toe_ch, y0))
    else:
        pts.append((cx + hw, y0))

    # Bottom edge (right to left)
    if bot_peak > 0.0:
        pts.append((cx, y0 - bot_peak))

    if bot_l > 0.0:
        pts.append((cx - hw - bot_l + toe_ch, y0))
        pts.append((cx - hw - bot_l, y0 + toe_ch))
        pts.append((cx - hw - bot_l, y0 + toe_h))
        pts.append((cx - hw - 0.35 * bot_l, y0 + 0.52 * sh))
        pts.append((cx - hw, y0 + sh))
    else:
        pts.append((cx - hw, y0))

    # Left flank (bottom to top)
    if ws > 0.4 and h >= 180.0:
        pts.append((cx - hw + 0.65 * ws, y0 + 0.32 * h))
        pts.append((cx - hw + ws, ym))
        pts.append((cx - hw + 0.65 * ws, y1 - 0.32 * h))

    if top_l > 0.0:
        pts.append((cx - hw, y1 - sh))
        pts.append((cx - hw - 0.35 * top_l, y1 - 0.52 * sh))
        pts.append((cx - hw - top_l, y1 - toe_h))
        pts.append((cx - hw - top_l, y1 - toe_ch))
    elif top_bevel_l > 0.0:
        pts.append((cx - hw, y1 - top_bevel_l))

    return P(pts)


def pedestal_foot(
    cx: float,
    y0: float = 0.0,
    stem_w: float = STEM,
    extend: float = 55.0,
    base_h: float = 30.0,
    bevel_h: float = 54.0,
) -> Polygon:
    """Symmetrical faceted pedestal foot (+extend each side with 45° top bevels)."""
    hw = 0.5 * stem_w
    ox = hw + extend
    return P([
        (cx - hw, y0 + base_h + bevel_h),
        (cx + hw, y0 + base_h + bevel_h),
        (cx + ox, y0 + base_h),
        (cx + ox, y0 + 10.0),
        (cx + ox - 10.0, y0),
        (cx - ox + 10.0, y0),
        (cx - ox, y0 + 10.0),
        (cx - ox, y0 + base_h),
    ])


def pedestal_cap(
    cx: float,
    y1: float = CAP,
    stem_w: float = STEM,
    extend: float = 50.0,
    top_h: float = 28.0,
    bevel_h: float = 50.0,
    peak: float = 6.0,
) -> Polygon:
    """Symmetrical faceted crown pedestal cap (inverted pedestal_foot)."""
    hw = 0.5 * stem_w
    ox = hw + extend
    pts = [(cx - ox + 10.0, y1)]
    if peak > 0.0:
        pts.append((cx, y1 + peak))
    pts.extend([
        (cx + ox - 10.0, y1),
        (cx + ox, y1 - 10.0),
        (cx + ox, y1 - top_h),
        (cx + hw, y1 - top_h - bevel_h),
        (cx - hw, y1 - top_h - bevel_h),
        (cx - ox, y1 - top_h),
        (cx - ox, y1 - 10.0),
    ])
    return P(pts)


def beveled_bar(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    waist: float = 2.5,
    crown: float = 0.0,
    chamfer_tl: float = 0.0,
    chamfer_tr: float = 0.0,
    chamfer_bl: float = 0.0,
    chamfer_br: float = 0.0,
) -> Polygon:
    """Horizontal lapidary bar with subtle arch/waist and beveled corners."""
    xm = 0.5 * (x0 + x1)
    w = x1 - x0
    pts: List[Tuple[float, float]] = []

    pts.append((x0 + chamfer_tl, y1))
    if crown != 0.0 and w >= 120.0:
        pts.append((xm, y1 + crown))
    elif waist > 0.0 and w >= 180.0:
        pts.append((xm, y1 - waist))
    pts.append((x1 - chamfer_tr, y1))

    if chamfer_tr > 0.0:
        pts.append((x1, y1 - chamfer_tr))
    if chamfer_br > 0.0:
        pts.append((x1, y0 + chamfer_br))
    pts.append((x1 - chamfer_br, y0))

    if waist > 0.0 and w >= 180.0:
        pts.append((xm, y0 + waist))
    pts.append((x0 + chamfer_bl, y0))

    if chamfer_bl > 0.0:
        pts.append((x0, y0 + chamfer_bl))
    if chamfer_tl > 0.0:
        pts.append((x0, y1 - chamfer_tl))

    return P(pts)


def pendant_ear(
    x_outer: float,
    y_bar_top: float,
    y_bar_bot: float,
    side: str = "right",
    direction: str = "down",
    drop: float = 90.0,
    ear_w: float = 92.0,
) -> Polygon:
    """Sculptural diamond-cut drooping (or rising) fairytale wing ear.

    Solid jewel silhouette: beveled outer shoulder, gentle lapidary taper,
    crisp 45° chiseled diamond point (never a thin spiky barb).
    """
    sgn = 1.0 if side == "right" else -1.0
    if direction == "down":
        tip_y = y_bar_bot - drop
        return P([
            (x_outer - sgn * (ear_w + 56.0), y_bar_top),
            (x_outer - sgn * 24.0, y_bar_top),
            (x_outer, y_bar_top - 24.0),
            (x_outer, y_bar_bot - 0.34 * drop),
            (x_outer - sgn * 16.0, tip_y + 18.0),
            (x_outer - sgn * 36.0, tip_y),
            (x_outer - sgn * 56.0, tip_y + 24.0),
            (x_outer - sgn * (ear_w + 8.0), y_bar_bot),
            (x_outer - sgn * (ear_w + 56.0), y_bar_bot),
        ])
    else:
        tip_y = y_bar_top + drop
        return P([
            (x_outer - sgn * (ear_w + 56.0), y_bar_bot),
            (x_outer - sgn * 24.0, y_bar_bot),
            (x_outer, y_bar_bot + 24.0),
            (x_outer, y_bar_top + 0.34 * drop),
            (x_outer - sgn * 16.0, tip_y - 18.0),
            (x_outer - sgn * 36.0, tip_y),
            (x_outer - sgn * 56.0, tip_y - 24.0),
            (x_outer - sgn * (ear_w + 8.0), y_bar_top),
            (x_outer - sgn * (ear_w + 56.0), y_bar_top),
        ])


def diamond_tipped_bar(
    x0: float, x1: float, cy: float, h: float = BAR, tip_len: float = 72.0
) -> Polygon:
    """Horizontal bar ending on the right in a crisp chiseled diamond spearhead."""
    hh = 0.5 * h
    flare = 18.0
    xs = x1 - tip_len
    return P([
        (x0, cy + hh),
        (xs - 12.0, cy + hh),
        (xs + 6.0, cy + hh + flare),
        (x1, cy),
        (xs + 6.0, cy - hh - flare),
        (xs - 12.0, cy - hh),
        (x0, cy - hh),
    ])


def emerald_octagon(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    bx: float = 132.0,
    by: float = 142.0,
    bow_l: float = 12.0,
    bow_r: float = 12.0,
    peak_top: float = 10.0,
    peak_bot: float = 10.0,
    flat_left: bool = False,
    flat_right: bool = False,
) -> Polygon:
    """Emerald-cut jewel silhouette with arched flanks, broad 40-48° shoulders, and peaked crown/chin."""
    w = x1 - x0
    h = y1 - y0
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    bx = min(bx, 0.44 * w)
    by = min(by, 0.44 * h)

    pts: List[Tuple[float, float]] = []

    if flat_left:
        pts.append((x0, y1))
    else:
        pts.append((x0 + bx, y1))

    if peak_top > 0.0 and not (flat_left and flat_right):
        px = cx if not flat_left else (x0 + 0.44 * w)
        if flat_right:
            px = x0 + 0.56 * w
        pts.append((px, y1 + peak_top))

    if flat_right:
        pts.append((x1, y1))
        pts.append((x1, y0))
    else:
        pts.append((x1 - bx, y1))
        pts.append((x1 - 0.36 * bx, y1 - 0.32 * by))
        pts.append((x1, y1 - by))
        flank_h = h - 2.0 * by
        if flank_h > 40.0 and bow_r != 0.0:
            pts.append((x1 + 0.72 * bow_r, cy + 0.22 * flank_h))
            pts.append((x1 + bow_r, cy))
            pts.append((x1 + 0.72 * bow_r, cy - 0.22 * flank_h))
        pts.append((x1, y0 + by))
        pts.append((x1 - 0.36 * bx, y0 + 0.32 * by))
        pts.append((x1 - bx, y0))

    if peak_bot > 0.0 and not (flat_left and flat_right):
        px = cx if not flat_left else (x0 + 0.44 * w)
        if flat_right:
            px = x0 + 0.56 * w
        pts.append((px, y0 - peak_bot))

    if flat_left:
        pts.append((x0, y0))
    else:
        pts.append((x0 + bx, y0))
        pts.append((x0 + 0.36 * bx, y0 + 0.32 * by))
        pts.append((x0, y0 + by))
        flank_h = h - 2.0 * by
        if flank_h > 40.0 and bow_l != 0.0:
            pts.append((x0 - 0.72 * bow_l, cy - 0.22 * flank_h))
            pts.append((x0 - bow_l, cy))
            pts.append((x0 - 0.72 * bow_l, cy + 0.22 * flank_h))
        pts.append((x0, y1 - by))
        pts.append((x0 + 0.36 * bx, y1 - 0.32 * by))

    return P(pts)


def emerald_counter(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    bx_frac: float = 0.34,
    by_frac: float = 0.23,
    bow: float = 6.0,
    peak: float = 8.0,
    flat_left: bool = False,
) -> Polygon:
    """Elongated vertical stepped-emerald / diamond counter for bowls & ovals."""
    w = x1 - x0
    h = y1 - y0
    return emerald_octagon(
        x0,
        x1,
        y0,
        y1,
        bx=w * bx_frac,
        by=h * by_frac,
        bow_l=0.0 if flat_left else bow,
        bow_r=bow,
        peak_top=peak,
        peak_bot=peak,
        flat_left=flat_left,
    )


def stroke_ribbon(
    spine: Sequence[Tuple[float, float]],
    widths: Sequence[float],
    start_skew: float = 0.0,
    end_skew: float = 0.0,
) -> Polygon:
    """Spike-free faceted lapidary stroke ribbon from spine nodes + widths.

    start_skew / end_skew: tangent shift in units of half-width (clamped to [-0.65, +0.65])
    to create crisp ~32°-38° angled chisel terminals with ZERO shooting needles!
    Positive skew advances left corner forward along tangent; negative advances right.
    """
    n = len(spine)
    assert n >= 2 and len(widths) == n
    left_pts: List[Tuple[float, float]] = []
    right_pts: List[Tuple[float, float]] = []

    sk_s = max(-0.65, min(0.65, start_skew))
    sk_e = max(-0.65, min(0.65, end_skew))

    for i in range(n):
        p = spine[i]
        hw = 0.5 * widths[i]

        if i == 0:
            tx, ty = _norm(spine[1][0] - p[0], spine[1][1] - p[1])
            nx, ny = -ty, tx
            left_pts.append((p[0] + hw * nx + sk_s * hw * tx, p[1] + hw * ny + sk_s * hw * ty))
            right_pts.append((p[0] - hw * nx - sk_s * hw * tx, p[1] - hw * ny - sk_s * hw * ty))
        elif i == n - 1:
            tx, ty = _norm(p[0] - spine[n - 2][0], p[1] - spine[n - 2][1])
            nx, ny = -ty, tx
            left_pts.append((p[0] + hw * nx + sk_e * hw * tx, p[1] + hw * ny + sk_e * hw * ty))
            right_pts.append((p[0] - hw * nx - sk_e * hw * tx, p[1] - hw * ny - sk_e * hw * ty))
        else:
            t0 = _norm(p[0] - spine[i - 1][0], p[1] - spine[i - 1][1])
            t1 = _norm(spine[i + 1][0] - p[0], spine[i + 1][1] - p[1])
            n0 = (-t0[1], t0[0])
            n1 = (-t1[1], t1[0])
            bx, by = n0[0] + n1[0], n0[1] + n1[1]
            bl = math.hypot(bx, by)
            if bl < 1e-6:
                mx, my = n0
            else:
                bx, by = bx / bl, by / bl
                cos_half = max(0.55, bx * n0[0] + by * n0[1])
                scale = min(1.55, 1.0 / cos_half)
                mx, my = bx * scale, by * scale
            left_pts.append((p[0] + hw * mx, p[1] + hw * my))
            right_pts.append((p[0] - hw * mx, p[1] - hw * my))

    return P(left_pts + list(reversed(right_pts)))


def slant_leg(
    x_top: float,
    y_top: float,
    x_bot: float,
    y_bot: float,
    w_top: float,
    w_bot: float,
    top_spur_l: float = 0.0,
    top_spur_r: float = 0.0,
    bot_spur_l: float = 0.0,
    bot_spur_r: float = 0.0,
    spur_h: float = 56.0,
) -> Polygon:
    """Slanted tapered crystal leg with solid chiseled wedge spurs (zero barbs)."""
    ht = 0.5 * w_top
    hb = 0.5 * w_bot
    h = y_top - y_bot
    sh = min(spur_h, 0.35 * h)
    toe_h = 18.0
    toe_ch = 8.0

    def cx_at(y: float) -> float:
        t = (y - y_bot) / h
        return x_bot + t * (x_top - x_bot)

    def hw_at(y: float) -> float:
        t = (y - y_bot) / h
        return hb + t * (ht - hb)

    pts: List[Tuple[float, float]] = []
    # Top edge
    pts.append((x_top - ht - (top_spur_l - toe_ch if top_spur_l > 0 else 0.0), y_top))
    pts.append((x_top + ht + (top_spur_r - toe_ch if top_spur_r > 0 else 0.0), y_top))
    if top_spur_r > 0:
        pts.append((x_top + ht + top_spur_r, y_top - toe_ch))
        pts.append((x_top + ht + top_spur_r, y_top - toe_h))
        pts.append((cx_at(y_top - sh) + hw_at(y_top - sh), y_top - sh))

    # Bottom-right
    if bot_spur_r > 0:
        pts.append((cx_at(y_bot + sh) + hw_at(y_bot + sh), y_bot + sh))
        pts.append((cx_at(y_bot + 0.5 * sh) + hw_at(y_bot + 0.5 * sh) + 0.35 * bot_spur_r, y_bot + 0.5 * sh))
        pts.append((x_bot + hb + bot_spur_r, y_bot + toe_h))
        pts.append((x_bot + hb + bot_spur_r, y_bot + toe_ch))
        pts.append((x_bot + hb + bot_spur_r - toe_ch, y_bot))
    else:
        pts.append((x_bot + hb, y_bot))

    # Bottom-left
    if bot_spur_l > 0:
        pts.append((x_bot - hb - bot_spur_l + toe_ch, y_bot))
        pts.append((x_bot - hb - bot_spur_l, y_bot + toe_ch))
        pts.append((x_bot - hb - bot_spur_l, y_bot + toe_h))
        pts.append((cx_at(y_bot + 0.5 * sh) - hw_at(y_bot + 0.5 * sh) - 0.35 * bot_spur_l, y_bot + 0.5 * sh))
        pts.append((cx_at(y_bot + sh) - hw_at(y_bot + sh), y_bot + sh))
    else:
        pts.append((x_bot - hb, y_bot))

    if top_spur_l > 0:
        pts.append((cx_at(y_top - sh) - hw_at(y_top - sh), y_top - sh))
        pts.append((x_top - ht - top_spur_l, y_top - toe_h))
        pts.append((x_top - ht - top_spur_l, y_top - toe_ch))

    return P(pts)


def spire_cap_triangle(cx: float, y_base: float, y_peak: float, half_w: float) -> Polygon:
    """Crisp 32°-38° crystal-spire apex triangle."""
    return P([(cx - half_w, y_base), (cx, y_peak), (cx + half_w, y_base)])


# ---------------------------------------------------------------------------
# HERO NUMERALS (0-9) — Master Foundry Spec
# ---------------------------------------------------------------------------


def glyph_0() -> Polygon | MultiPolygon:
    """0 (adv 650): Tall emerald-cut octagon, arched flanks, peaked 710/-10, ~240u counter. NO slash/dot."""
    outer = emerald_octagon(
        52, 598, 0, CAP,
        bx=134, by=144, bow_l=13, bow_r=13, peak_top=10, peak_bot=10,
    )
    inner = emerald_counter(
        208, 442, 104, CAP - 104,  # 234 + 2*6 = 246 u counter width (~240 u)
        bx_frac=0.33, by_frac=0.22, bow=6, peak=10,
    )
    return D(outer, inner)


def glyph_1() -> Polygon | MultiPolygon:
    """1 (adv 450): Crystal-spire peak 710, graceful 34° left nose-flag, waisted stem, +55u pedestal foot."""
    cx = 236.0
    stem = tapered_stem(
        cx, 28, 616, w=STEM, waist_total=6.0,
        top_l=0, top_r=0, bot_l=0, bot_r=0,
    )
    # Crisp 34° crystal-spire crown peak at y=710 + sculpted 34° left nose-flag
    crown_and_flag = P([
        (256, 710),          # Crisp crystal spire apex
        (316, 616),          # Flush join to stem right edge (236+80=316)
        (316, 536),
        (156, 536),          # Inner left stem join (236-80=156)
        (156, 558),          # Clean under-flag nook
        (100, 514),          # Solid sculpted nose-flag underside
        (60, 538),           # Lower bevel of chiseled nose prow
        (58, 578),           # Upper corner of chiseled nose prow
        (170, 654),          # Graceful 34° crystal ridge climbing to spire peak
    ])
    foot = pedestal_foot(cx, 0.0, stem_w=STEM, extend=55.0, base_h=30.0, bevel_h=54.0)
    return U(stem, crown_and_flag, foot)


def glyph_2() -> Polygon | MultiPolygon:
    """2 (adv 620): Emerald-arched crest 710, faceted upper-right shoulder, sweeping diagonal, sculpted base + ~50u right spur."""
    # Upper emerald-cut arch (true emerald_octagon minus counter -> lush, never thin!)
    arch_outer = emerald_octagon(
        68, 554, 344, CAP,
        bx=130, by=124, bow_l=10, bow_r=12, peak_top=10, peak_bot=0,
    )
    arch_inner = emerald_counter(
        214, 396, 392, CAP - 106,
        bx_frac=0.35, by_frac=0.34, bow=5, peak=8,
    )
    arch_cut = P([
        (20, 496),
        (276, 496),
        (356, 418),
        (356, 300),
        (20, 300),
    ])
    arch_left_cut = P([(20, 536), (190, 494), (190, 300), (20, 300)])
    upper_arch = D(arch_outer, arch_inner, arch_cut, arch_left_cut)

    # Sweeping tapered crystal diagonal descending seamlessly from upper-right flank to lower-left baseline
    diag = P([
        (560, 480),
        (554, 412),
        (488, 326),
        (224, 106),
        (62, 106),
        (62, 134),
        (376, 396),
        (408, 474),
    ])
    # Clean continuous baseline bar (waist=0 -> zero micro-steps!) + upward chiseled right spur (~52u)
    base_bar = beveled_bar(62, 542, 0, BAR, waist=0.0, chamfer_bl=12, chamfer_br=16)
    right_spur = pendant_ear(
        564, BAR, 0, side="right", direction="up", drop=52.0, ear_w=84.0
    )
    return U(upper_arch, diag, base_bar, right_spur)


def glyph_3() -> Polygon | MultiPolygon:
    """3 (adv 615): Twin stacked octagonal-jewel bowls (upper 88% width of lower), crisp diamond waist y=375, 35° terminals."""
    # Upper emerald bowl (upper ~88% width of lower)
    up_outer = emerald_octagon(
        96, 522, 354, CAP,
        bx=112, by=108, bow_l=8, bow_r=11, peak_top=10, peak_bot=0,
    )
    up_inner = emerald_counter(
        214, 376, 418, CAP - 102,
        bx_frac=0.36, by_frac=0.34, bow=5, peak=8,
    )
    # Lower emerald bowl
    lo_outer = emerald_octagon(
        68, 558, 0, 396,
        bx=124, by=118, bow_l=10, bow_r=12, peak_top=0, peak_bot=10,
    )
    lo_inner = emerald_counter(
        204, 404, 104, 330,
        bx_frac=0.36, by_frac=0.32, bow=6, peak=8,
    )

    cut_upper_left = P([
        (20, 528),
        (264, 480),
        (264, 408),
        (194, 375),
        (20, 375),
    ])
    cut_lower_left = P([
        (20, 375),
        (194, 375),
        (264, 336),
        (264, 212),
        (20, 168),
    ])
    # Clean single-apex 45° outward V-wedge notch on right waist (ZERO double-step!)
    notch_r = P([(476, 376), (620, 444), (620, 308)])

    waist_bar = P([
        (194, 375),
        (260, 422),
        (444, 416),
        (444, 334),
        (260, 328),
    ])
    body = D(U(up_outer, lo_outer), up_inner, lo_inner, cut_upper_left, cut_lower_left, notch_r)
    return U(body, D(waist_bar, notch_r))


def glyph_4() -> Polygon | MultiPolygon:
    """4 (adv 645): Closed emerald-spire triangle peaking 710, taut diagonal to y=225, crossbar 225..325, flared base spur."""
    stem_cx = 432.0
    stem = tapered_stem(
        stem_cx, 0, 636, w=STEM, waist_total=6.0,
        top_l=0, top_r=0, bot_l=0, bot_r=0,
    )
    foot = pedestal_foot(stem_cx, 0.0, stem_w=STEM, extend=48.0, base_h=28.0, bevel_h=50.0)
    spire = P([
        (418, 710),
        (512, 632),
        (512, 550),
        (352, 550),
        (352, 650),
    ])
    diag = P([
        (418, 710),
        (444, 600),
        (216, 325),
        (52, 248),
        (52, 294),
        (354, 676),
    ])
    crossbar = P([
        (52, 294),
        (114, 325),
        (580, 325),
        (602, 296),
        (602, 250),
        (574, 225),
        (68, 225),
        (52, 248),
    ])
    return U(stem, foot, spire, diag, crossbar)


def glyph_5() -> Polygon | MultiPolygon:
    """5 (adv 615): Angled crystal roof y=700 with +20u upward right crest, tapered left stem to 390, emerald belly -10..435."""
    roof = P([
        (118, 700),
        (444, 700),
        (536, 720),
        (554, 694),
        (534, 616),
        (488, 594),
        (146, 594),
        (106, 680),
    ])
    left_stem = P([
        (118, 700),
        (264, 636),
        (252, 398),
        (104, 376),
        (106, 680),
    ])
    belly_outer = emerald_octagon(
        68, 558, 0, 425,
        bx=124, by=118, bow_l=10, bow_r=12, peak_top=10, peak_bot=10,
    )
    belly_inner = emerald_counter(
        206, 404, 102, 328,
        bx_frac=0.35, by_frac=0.30, bow=6, peak=8,
    )
    cut_left = P([
        (20, 382),
        (254, 354),
        (254, 206),
        (20, 162),
    ])
    belly = D(belly_outer, belly_inner, cut_left)
    return U(roof, left_stem, belly)


def glyph_6() -> Polygon | MultiPolygon:
    """6 (adv 640): True geometric twin of 9. Generous 445u faceted bowl + lozenge counter + sweeping emerald spine ending in 38° chisel."""
    # Single continuous full-height outer emerald arch on the left (zero double-bulge!)
    full_outer = emerald_octagon(
        60, 578, 0, CAP,
        bx=134, by=142, bow_l=12, bow_r=12, peak_top=10, peak_bot=10,
    )
    # Trim entire right side of full_outer below the 38° top-right terminal so bowl_outer
    # provides the clean beveled upper-right emerald shoulder of the lower bowl!
    cut_upper_right = P([
        (526, 720),
        (450, 580),
        (366, 550),
        (300, 380),
        (300, 220),
        (640, 220),
        (640, 720),
    ])
    # Lower emerald bowl (y = -10..435 -> 445u height) with clean beveled right shoulder
    bowl_outer = emerald_octagon(
        60, 578, 0, 425,
        bx=126, by=118, bow_l=0, bow_r=12, peak_top=10, peak_bot=10,
    )
    upper_void = emerald_counter(
        214, 480, 412, CAP - 104,
        bx_frac=0.34, by_frac=0.30, bow=6, peak=8,
    )
    bowl_inner = emerald_counter(
        216, 422, 100, 328,
        bx_frac=0.35, by_frac=0.28, bow=6, peak=10,
    )
    shell = D(full_outer, cut_upper_right, upper_void)
    return D(U(shell, bowl_outer), bowl_inner)


def glyph_9() -> Polygon | MultiPolygon:
    """9 (adv 640): Exact 180° geometric twin of 6 around (320, 350)."""
    return shp_rotate(glyph_6(), 180.0, origin=(320.0, 350.0))


def glyph_7() -> Polygon | MultiPolygon:
    """7 (adv 600): Crowned top bar y=700, delicate downward left crystal-drop bevel spur (~85u), sweeping curved-tapered diagonal."""
    top_bar = beveled_bar(66, 546, CAP - BAR, CAP, waist=0.0, crown=8.0, chamfer_tl=18, chamfer_tr=18)
    left_beak = pendant_ear(
        54, CAP, CAP - BAR, side="left", direction="down", drop=86.0, ear_w=86.0
    )
    diag_raw = stroke_ribbon(
        spine=[
            (516, 672),
            (464, 558),
            (374, 396),
            (294, 232),
            (242, 74),
            (234, 0),
        ],
        widths=[142, 146, 150, 154, 158, 160],
        start_skew=0.0,
        end_skew=0.0,
    )
    clip_box = P([(0, 0), (548, 0), (548, CAP - 18), (528, CAP), (0, CAP)])
    diag = I(diag_raw, clip_box)
    foot = pedestal_foot(234.0, 0.0, stem_w=160.0, extend=34.0, base_h=24.0, bevel_h=44.0)
    return U(top_bar, left_beak, diag, foot)


def glyph_8() -> Polygon | MultiPolygon:
    """8 (adv 640): Twin stacked emerald-cut bowls (upper 90% width of lower), pinched diamond nexus y=370, dual diamond-oval counters."""
    up_outer = emerald_octagon(
        92, 548, 356, CAP,
        bx=110, by=104, bow_l=10, bow_r=10, peak_top=10, peak_bot=0,
    )
    lo_outer = emerald_octagon(
        66, 574, 0, 388,
        bx=124, by=114, bow_l=12, bow_r=12, peak_top=0, peak_bot=10,
    )
    # Clean single-apex 45° outward V-wedge waist pinch notches (ZERO double-step!)
    notch_l = P([(152, 370), (20, 438), (20, 302)])
    notch_r = P([(488, 370), (620, 438), (620, 302)])
    body = D(U(up_outer, lo_outer), notch_l, notch_r)

    up_counter = emerald_counter(
        230, 410, 422, 608,
        bx_frac=0.36, by_frac=0.32, bow=6, peak=10,
    )
    lo_counter = emerald_counter(
        208, 432, 98, 322,
        bx_frac=0.36, by_frac=0.30, bow=6, peak=10,
    )
    return D(body, up_counter, lo_counter)


# ---------------------------------------------------------------------------
# HERO WORDMARK & UPPERCASE (A-Z)
# ---------------------------------------------------------------------------


def glyph_A() -> Polygon | MultiPolygon:
    """A (adv 700): Crystal-spire apex 710, splayed legs with chiseled wedge feet, beveled crossbar."""
    left_leg = slant_leg(336, 666, 128, 0, 120, 152, bot_spur_l=26, bot_spur_r=22)
    right_leg = slant_leg(364, 666, 572, 0, 120, 158, bot_spur_l=22, bot_spur_r=26)
    spire = spire_cap_triangle(350, 558, 710, 98)
    crossbar = beveled_bar(176, 524, 198, 298, waist=2.0)
    return U(left_leg, right_leg, spire, crossbar)


def glyph_B() -> Polygon | MultiPolygon:
    """B (adv 640): Waisted spine, twin stacked emerald-cut bowls (upper 88%), refined diamond waist."""
    spine = tapered_stem(158, 0, CAP, w=STEM, waist_total=6.0, top_l=24, top_r=0, bot_l=24, bot_r=0)
    up_outer = emerald_octagon(
        158, 542, 348, CAP,
        bx=112, by=104, bow_l=0, bow_r=10, peak_top=4, peak_bot=0, flat_left=True,
    )
    lo_outer = emerald_octagon(
        158, 584, 0, 392,
        bx=124, by=114, bow_l=0, bow_r=12, peak_top=0, peak_bot=4, flat_left=True,
    )
    notch_r = P([(484, 372), (620, 438), (620, 306)])
    body = D(U(spine, up_outer, lo_outer), notch_r)

    up_hole = emerald_counter(238, 402, 418, 600, bx_frac=0.34, by_frac=0.30, bow=4, peak=6, flat_left=True)
    lo_hole = emerald_counter(238, 434, 102, 326, bx_frac=0.34, by_frac=0.30, bow=5, peak=6, flat_left=True)
    return D(body, up_hole, lo_hole)


def glyph_C() -> Polygon | MultiPolygon:
    """C (adv 650): Open emerald-cut jewel oval with arched left flank & clean 36° chiseled terminals."""
    outer = emerald_octagon(
        54, 596, 0, CAP,
        bx=138, by=146, bow_l=13, bow_r=10, peak_top=10, peak_bot=10,
    )
    inner = emerald_counter(
        214, 466, 104, CAP - 104,
        bx_frac=0.34, by_frac=0.22, bow=6, peak=8,
    )
    # Clean 36° lapidary open mouth (no extra protruding hooks!)
    mouth = P([
        (362, 476),
        (650, 566),
        (650, 134),
        (362, 224),
    ])
    return D(outer, inner, mouth)


def glyph_D() -> Polygon | MultiPolygon:
    """D (adv 680): Waisted spine + broad emerald-cut right arch with arched flank."""
    spine = tapered_stem(158, 0, CAP, w=STEM, waist_total=6.0, top_l=24, top_r=0, bot_l=24, bot_r=0)
    arch = emerald_octagon(
        158, 618, 0, CAP,
        bx=148, by=150, bow_l=0, bow_r=13, peak_top=4, peak_bot=4, flat_left=True,
    )
    hole = emerald_counter(
        238, 466, 104, CAP - 104,
        bx_frac=0.34, by_frac=0.22, bow=6, peak=8, flat_left=True,
    )
    return D(U(spine, arch), hole)


def glyph_E() -> Polygon | MultiPolygon:
    """E (adv 610): Hero wordmark E — waisted spine, flared top/bottom wing-spurs, diamond-tipped center bar at y=370."""
    spine = tapered_stem(160, 0, CAP, w=STEM, waist_total=6.0, top_l=26, top_r=0, bot_l=26, bot_r=0)
    top_bar = beveled_bar(160, 536, CAP - BAR, CAP, waist=0.0, chamfer_tr=20)
    top_ear = pendant_ear(558, CAP, CAP - BAR, side="right", direction="down", drop=80.0, ear_w=88.0)
    bot_bar = beveled_bar(160, 552, 0, BAR, waist=0.0, chamfer_br=20)
    bot_ear = pendant_ear(574, BAR, 0, side="right", direction="up", drop=84.0, ear_w=90.0)
    mid_bar = diamond_tipped_bar(160, 508, 370.0, h=100.0, tip_len=72.0)
    return U(spine, top_bar, top_ear, bot_bar, bot_ear, mid_bar)


def glyph_F() -> Polygon | MultiPolygon:
    """F (adv 560): Matches E without bottom bar, stately pedestal foot on spine."""
    spine = tapered_stem(160, 26, CAP, w=STEM, waist_total=6.0, top_l=26, top_r=0, bot_l=0, bot_r=0)
    foot = pedestal_foot(160.0, 0.0, stem_w=STEM, extend=46.0, base_h=28.0, bevel_h=48.0)
    top_bar = beveled_bar(160, 504, CAP - BAR, CAP, waist=0.0, chamfer_tr=20)
    top_ear = pendant_ear(526, CAP, CAP - BAR, side="right", direction="down", drop=82.0, ear_w=88.0)
    mid_bar = diamond_tipped_bar(160, 476, 366.0, h=100.0, tip_len=68.0)
    return U(spine, foot, top_bar, top_ear, mid_bar)


def glyph_G() -> Polygon | MultiPolygon:
    """G (adv 680): Open emerald-cut oval + sculpted inner jewel shelf at y=330."""
    outer = emerald_octagon(
        54, 618, 0, CAP,
        bx=138, by=146, bow_l=13, bow_r=12, peak_top=10, peak_bot=10,
    )
    inner = emerald_counter(
        214, 468, 104, CAP - 104,
        bx_frac=0.34, by_frac=0.22, bow=6, peak=8,
    )
    mouth = P([
        (372, 476),
        (680, 566),
        (680, 330),
        (372, 330),
    ])
    ring = D(outer, inner, mouth)
    shelf = P([
        (344, 332),
        (396, 382),
        (622, 382),
        (634, 358),
        (618, 280),
        (396, 280),
    ])
    return U(ring, shelf)


def glyph_H() -> Polygon | MultiPolygon:
    """H (adv 700): Twin waisted crystal columns + beveled crossbar."""
    left = tapered_stem(158, 0, CAP, w=STEM, waist_total=6.0, top_l=24, top_r=24, bot_l=24, bot_r=24)
    right = tapered_stem(542, 0, CAP, w=STEM, waist_total=6.0, top_l=24, top_r=24, bot_l=24, bot_r=24)
    bar = beveled_bar(158, 542, 314, 314 + BAR, waist=2.5)
    return U(left, right, bar)


def glyph_I() -> Polygon | MultiPolygon:
    """I (adv 360): Waisted crystal obelisk with symmetrical faceted crown & pedestal foot."""
    cx = 180.0
    stem = tapered_stem(cx, 28, CAP - 26, w=STEM, waist_total=6.0, top_l=0, top_r=0, bot_l=0, bot_r=0)
    top_cap = pedestal_cap(cx, CAP, stem_w=STEM, extend=50.0, top_h=28.0, bevel_h=50.0, peak=6.0)
    bot_foot = pedestal_foot(cx, 0.0, stem_w=STEM, extend=50.0, base_h=28.0, bevel_h=52.0)
    return U(stem, top_cap, bot_foot)


def glyph_J() -> Polygon | MultiPolygon:
    """J (adv 500): Waisted right stem with crown cap sweeping into emerald bottom hook."""
    stem_cx = 354.0
    stem = tapered_stem(stem_cx, 180, CAP - 26, w=STEM, waist_total=6.0, top_l=0, top_r=0, bot_l=0, bot_r=0)
    top_cap = pedestal_cap(stem_cx, CAP, stem_w=STEM, extend=50.0, top_h=28.0, bevel_h=50.0, peak=6.0)
    hook = stroke_ribbon(
        spine=[
            (354, 232),
            (342, 134),
            (274, 58),
            (172, 46),
            (96, 104),
            (72, 178),
        ],
        widths=[160, 148, 122, 108, 106, 100],
        start_skew=0.0,
        end_skew=0.45,
    )
    return U(stem, top_cap, hook)


def glyph_K() -> Polygon | MultiPolygon:
    """K (adv 660): Waisted spine + faceted upper crystal arm + kicking tapered lower leg."""
    spine = tapered_stem(158, 0, CAP, w=STEM, waist_total=6.0, top_l=24, top_r=24, bot_l=24, bot_r=24)
    upper_arm = slant_leg(524, CAP, 224, 338, 134, 118, top_spur_l=18, top_spur_r=26)
    lower_leg = slant_leg(276, 396, 540, 0, 130, 156, bot_spur_l=18, bot_spur_r=26)
    return U(spine, upper_arm, lower_leg)


def glyph_L() -> Polygon | MultiPolygon:
    """L (adv 560): Waisted spine + sculpted baseline bar with rising right wing-ear."""
    spine = tapered_stem(160, 0, CAP, w=STEM, waist_total=6.0, top_l=26, top_r=26, bot_l=26, bot_r=0)
    base_bar = beveled_bar(160, 504, 0, BAR, waist=0.0, chamfer_br=20)
    ear = pendant_ear(526, BAR, 0, side="right", direction="up", drop=90.0, ear_w=90.0)
    return U(spine, base_bar, ear)


def glyph_M() -> Polygon | MultiPolygon:
    """M (adv 880): Hero wordmark M — splayed ~4° outer stems, twin spire peaks 710, deep central V to y=140."""
    left_stem = slant_leg(166, 650, 126, 0, 154, 160, bot_spur_l=26, bot_spur_r=24)
    right_stem = slant_leg(714, 650, 754, 0, 154, 160, bot_spur_l=24, bot_spur_r=26)

    # Crisp twin crystal-spire peaks at y=710
    left_spire = P([(89, 646), (170, 710), (246, 646), (246, 560), (89, 560)])
    right_spire = P([(634, 646), (710, 710), (791, 646), (791, 560), (634, 560)])

    # Deep central faceted V descending sharply to crystal point at (440, 140)
    v_left = P([
        (170, 710),
        (264, 634),
        (472, 204),
        (440, 140),
        (392, 208),
        (158, 636),
    ])
    v_right = P([
        (710, 710),
        (722, 636),
        (482, 204),
        (440, 140),
        (414, 214),
        (626, 636),
    ])
    return U(left_stem, right_stem, left_spire, right_spire, v_left, v_right)


def glyph_N() -> Polygon | MultiPolygon:
    """N (adv 700): Twin waisted stems, top-left crystal spire 710, bold faceted diagonal, bottom-right spire -10."""
    left = tapered_stem(158, 0, 648, w=STEM - 4, waist_total=6.0, top_l=0, top_r=0, bot_l=26, bot_r=26)
    right = tapered_stem(542, 52, CAP, w=STEM - 4, waist_total=6.0, top_l=26, top_r=26, bot_l=0, bot_r=0)
    top_spire = P([(80, 644), (168, 710), (246, 644), (246, 560), (80, 560)])
    bot_spire = P([(454, 56), (532, -10), (620, 56), (620, 140), (454, 140)])
    diag = P([
        (168, 710),
        (248, 642),
        (560, 120),
        (532, -10),
        (452, 58),
        (140, 580),
    ])
    return U(left, right, top_spire, bot_spire, diag)


def glyph_O() -> Polygon | MultiPolygon:
    """O (adv 720): Grand emerald-cut jewel oval with arched flanks & diamond-emerald counter."""
    outer = emerald_octagon(
        54, 666, 0, CAP,
        bx=146, by=150, bow_l=13, bow_r=13, peak_top=10, peak_bot=10,
    )
    inner = emerald_counter(
        214, 506, 104, CAP - 104,
        bx_frac=0.34, by_frac=0.22, bow=6, peak=10,
    )
    return D(outer, inner)


def glyph_P() -> Polygon | MultiPolygon:
    """P (adv 620): Waisted spine with pedestal foot + generous upper emerald-cut bowl."""
    spine = tapered_stem(160, 26, CAP, w=STEM, waist_total=6.0, top_l=26, top_r=0, bot_l=0, bot_r=0)
    foot = pedestal_foot(160.0, 0.0, stem_w=STEM, extend=46.0, base_h=28.0, bevel_h=48.0)
    bowl = emerald_octagon(
        160, 564, 296, CAP,
        bx=124, by=116, bow_l=0, bow_r=12, peak_top=4, peak_bot=4, flat_left=True,
    )
    hole = emerald_counter(
        240, 412, 394, CAP - 100,
        bx_frac=0.35, by_frac=0.30, bow=5, peak=6, flat_left=True,
    )
    return D(U(spine, foot, bowl), hole)


def glyph_Q() -> Polygon | MultiPolygon:
    """Q (adv 720): O + sculptural diamond crystal tail sweeping bottom-right."""
    o_ring = glyph_O()
    tail = P([
        (376, 188),
        (466, 200),
        (606, 26),
        (688, -68),
        (620, -96),
        (532, -52),
        (382, 114),
    ])
    return U(o_ring, tail)


def glyph_R() -> Polygon | MultiPolygon:
    """R (adv 650): P bowl + sweeping tapered crystal leg flaring cleanly to baseline."""
    spine = tapered_stem(160, 0, CAP, w=STEM, waist_total=6.0, top_l=26, top_r=0, bot_l=26, bot_r=26)
    bowl = emerald_octagon(
        160, 558, 306, CAP,
        bx=124, by=116, bow_l=0, bow_r=12, peak_top=4, peak_bot=4, flat_left=True,
    )
    hole = emerald_counter(
        240, 408, 404, CAP - 100,
        bx_frac=0.35, by_frac=0.30, bow=5, peak=6, flat_left=True,
    )
    p_part = D(U(spine, bowl), hole)
    leg = slant_leg(368, 360, 536, 0, 146, 158, bot_spur_l=16, bot_spur_r=28)
    return U(p_part, leg)


def glyph_S() -> Polygon | MultiPolygon:
    """S (adv 600): Smooth-faceted emerald jewel S-curve (-10..710) with bold central diagonal & 36° terminals."""
    return stroke_ribbon(
        spine=[
            (500, 570),
            (450, 622),
            (378, 650),
            (300, 656),   # Peak hits 710
            (214, 642),
            (150, 594),
            (132, 524),
            (164, 452),
            (242, 402),
            (340, 356),   # Bold sculpted crystal diagonal
            (434, 304),
            (484, 224),
            (474, 134),
            (408, 68),
            (300, 44),    # Chin hits -10
            (196, 58),
            (126, 98),
            (90, 142),
        ],
        widths=[102, 104, 106, 108, 120, 140, 150, 144, 134, 134, 142, 156, 150, 128, 108, 106, 104, 102],
        start_skew=-0.48,
        end_skew=0.48,
    )


def glyph_T() -> Polygon | MultiPolygon:
    """T (adv 640): Hero wordmark T — wide crowned roof with twin pendant diamond-cut drooping ears (~95u), pedestal foot."""
    cx = 320.0
    stem = tapered_stem(cx, 28, CAP - BAR + 14, w=STEM + 2, waist_total=6.0, top_l=0, top_r=0, bot_l=0, bot_r=0)
    foot = pedestal_foot(cx, 0.0, stem_w=STEM + 2, extend=56.0, base_h=30.0, bevel_h=54.0)
    roof = beveled_bar(52, 588, CAP - BAR, CAP, waist=0.0, crown=8.0, chamfer_tl=20, chamfer_tr=20)
    left_ear = pendant_ear(36, CAP, CAP - BAR, side="left", direction="down", drop=95.0, ear_w=92.0)
    right_ear = pendant_ear(604, CAP, CAP - BAR, side="right", direction="down", drop=95.0, ear_w=92.0)
    return U(stem, foot, roof, left_ear, right_ear)


def glyph_U() -> Polygon | MultiPolygon:
    """U (adv 690): Twin waisted columns meeting in a deep emerald-cut bottom cradle (-10)."""
    left = tapered_stem(154, 230, CAP, w=STEM, waist_total=6.0, top_l=24, top_r=24, bot_l=0, bot_r=0)
    right = tapered_stem(536, 230, CAP, w=STEM, waist_total=6.0, top_l=24, top_r=24, bot_l=0, bot_r=0)
    cradle_outer = emerald_octagon(
        74, 616, 0, 420,
        bx=138, by=142, bow_l=6, bow_r=6, peak_top=0, peak_bot=10,
    )
    cradle_inner = emerald_counter(
        234, 456, 104, 480,
        bx_frac=0.36, by_frac=0.30, bow=4, peak=8,
    )
    cradle = D(cradle_outer, cradle_inner)
    trim = P([(0, 260), (720, 260), (720, 500), (0, 500)])
    return U(left, right, D(cradle, trim))


def glyph_V() -> Polygon | MultiPolygon:
    """V (adv 680): Inverted crystal-spire V peaking at y=-10 with chiseled top spurs."""
    left_leg = slant_leg(126, CAP, 326, 38, 156, 118, top_spur_l=26, top_spur_r=20)
    right_leg = slant_leg(554, CAP, 354, 38, 138, 116, top_spur_l=20, top_spur_r=26)
    spire = P([(252, 144), (340, -10), (428, 144)])
    return U(left_leg, right_leg, spire)


def glyph_W() -> Polygon | MultiPolygon:
    """W (adv 940): Twin crystal-spire valleys at y=-10, rising central spire peak, splayed outer stems."""
    l_out = slant_leg(112, CAP, 252, 42, 152, 116, top_spur_l=26, top_spur_r=18)
    l_in = slant_leg(460, 560, 286, 42, 112, 112)
    r_in = slant_leg(480, 560, 654, 42, 130, 112)
    r_out = slant_leg(828, CAP, 688, 42, 140, 116, top_spur_l=18, top_spur_r=26)
    v1 = P([(194, 136), (268, -10), (346, 136)])
    v2 = P([(594, 136), (672, -10), (746, 136)])
    mid_spire = P([(396, 510), (470, 636), (544, 510)])
    return U(l_out, l_in, r_in, r_out, v1, v2, mid_spire)


def glyph_X() -> Polygon | MultiPolygon:
    """X (adv 660): Crossing faceted crystal diagonals with chiseled spurs."""
    d1 = slant_leg(138, CAP, 522, 0, 154, 156, top_spur_l=24, top_spur_r=20, bot_spur_l=20, bot_spur_r=24)
    d2 = slant_leg(522, CAP, 138, 0, 124, 126, top_spur_l=20, top_spur_r=24, bot_spur_l=24, bot_spur_r=20)
    return U(d1, d2)


def glyph_Y() -> Polygon | MultiPolygon:
    """Y (adv 650): Faceted upper crystal V joining waisted column + pedestal foot."""
    cx = 325.0
    stem = tapered_stem(cx, 28, 348, w=STEM, waist_total=4.0, top_l=0, top_r=0, bot_l=0, bot_r=0)
    foot = pedestal_foot(cx, 0.0, stem_w=STEM, extend=54.0, base_h=28.0, bevel_h=52.0)
    l_arm = slant_leg(120, CAP, 312, 310, 154, 132, top_spur_l=26, top_spur_r=20)
    r_arm = slant_leg(530, CAP, 338, 310, 128, 124, top_spur_l=20, top_spur_r=26)
    return U(stem, foot, l_arm, r_arm)


def glyph_Z() -> Polygon | MultiPolygon:
    """Z (adv 610): Beveled top bar + drooping left ear, sweeping faceted diagonal, bottom bar + rising right ear."""
    top_bar = beveled_bar(72, 546, CAP - BAR, CAP, waist=0.0, chamfer_tl=18, chamfer_tr=14)
    l_ear = pendant_ear(56, CAP, CAP - BAR, side="left", direction="down", drop=80.0, ear_w=84.0)
    bot_bar = beveled_bar(64, 538, 0, BAR, waist=0.0, chamfer_bl=14, chamfer_br=18)
    r_ear = pendant_ear(554, BAR, 0, side="right", direction="up", drop=84.0, ear_w=86.0)
    diag = P([
        (410, CAP - BAR + 12),
        (548, CAP - 16),
        (548, CAP - 94),
        (210, BAR - 12),
        (62, 16),
        (62, 94),
    ])
    return U(top_bar, l_ear, bot_bar, r_ear, diag)


# ---------------------------------------------------------------------------
# LOWERCASE (a-z) — Storybook Faceted Jewel Proportions (x-height = 500)
# ---------------------------------------------------------------------------


def glyph_a() -> Polygon | MultiPolygon:
    """a (adv 540): Sculpted double-story fairytale lowercase a with emerald belly & arching crown."""
    arch = stroke_ribbon(
        spine=[
            (108, 410),
            (168, 448),
            (242, 464),
            (318, 464),   # Peak hits 510
            (390, 434),
            (422, 370),
            (422, 306),
        ],
        widths=[88, 90, 92, 94, 114, 134, 140],
        start_skew=-0.42,
        end_skew=0.0,
    )
    stem = tapered_stem(420, 0, 340, w=LC_STEM, waist_total=4.0, top_l=0, top_r=0, bot_l=0, bot_r=22, spur_h=46)
    belly_outer = emerald_octagon(
        56, 440, 0, 296,
        bx=96, by=90, bow_l=10, bow_r=0, peak_top=4, peak_bot=10, flat_right=True,
    )
    belly_inner = emerald_counter(
        180, 356, 82, 218,
        bx_frac=0.35, by_frac=0.32, bow=4, peak=6,
    )
    belly = D(belly_outer, belly_inner)
    return U(arch, stem, belly)


def glyph_b() -> Polygon | MultiPolygon:
    """b (adv 570): Ascender stem + emerald-cut lowercase bowl."""
    stem = tapered_stem(148, 0, CAP + 10, w=LC_STEM, waist_total=5.0, top_l=24, top_r=0, bot_l=22, bot_r=0, spur_h=52)
    bowl = emerald_octagon(
        148, 514, 0, XH,
        bx=112, by=110, bow_l=0, bow_r=11, peak_top=10, peak_bot=10, flat_left=True,
    )
    hole = emerald_counter(218, 380, 92, XH - 92, bx_frac=0.34, by_frac=0.28, bow=5, peak=8, flat_left=True)
    return D(U(stem, bowl), hole)


def glyph_c() -> Polygon | MultiPolygon:
    """c (adv 510): Open emerald-cut lowercase c with clean 36° chiseled terminals."""
    outer = emerald_octagon(
        52, 464, 0, XH,
        bx=112, by=112, bow_l=11, bow_r=8, peak_top=10, peak_bot=10,
    )
    inner = emerald_counter(188, 368, 92, XH - 92, bx_frac=0.35, by_frac=0.28, bow=5, peak=8)
    mouth = P([(280, 344), (520, 412), (520, 88), (280, 156)])
    return D(outer, inner, mouth)


def glyph_d() -> Polygon | MultiPolygon:
    """d (adv 570): Mirror-harmonious emerald bowl + ascender stem."""
    stem = tapered_stem(422, 0, CAP + 10, w=LC_STEM, waist_total=5.0, top_l=24, top_r=0, bot_l=0, bot_r=24, spur_h=52)
    bowl = emerald_octagon(
        56, 422, 0, XH,
        bx=112, by=110, bow_l=11, bow_r=0, peak_top=10, peak_bot=10, flat_right=True,
    )
    hole = emerald_counter(190, 352, 92, XH - 92, bx_frac=0.34, by_frac=0.28, bow=5, peak=8)
    return D(U(stem, bowl), hole)


def glyph_e() -> Polygon | MultiPolygon:
    """e (adv 540): Emerald-cut lowercase e with crisp beveled crossbar."""
    outer = emerald_octagon(
        52, 488, 0, XH,
        bx=114, by=112, bow_l=11, bow_r=10, peak_top=10, peak_bot=10,
    )
    inner = emerald_counter(188, 358, 90, XH - 90, bx_frac=0.34, by_frac=0.28, bow=5, peak=8)
    mouth = P([(290, 238), (530, 238), (530, 114), (290, 146)])
    ring = D(outer, inner, mouth)
    bar = beveled_bar(144, 488, 236, 318, waist=2.0)
    return U(ring, bar)


def glyph_f() -> Polygon | MultiPolygon:
    """f (adv 390): Arching crystal shepherd-hook ascender + beveled crossbar."""
    stem = tapered_stem(196, 22, 520, w=LC_STEM, waist_total=5.0, top_l=0, top_r=0, bot_l=0, bot_r=0)
    foot = pedestal_foot(196.0, 0.0, stem_w=LC_STEM, extend=42.0, base_h=24.0, bevel_h=44.0)
    hook = stroke_ribbon(
        spine=[
            (196, 496),
            (204, 594),
            (256, 652),
            (318, 660),
            (366, 650),
        ],
        widths=[140, 130, 106, 98, 94],
        start_skew=0.0,
        end_skew=-0.42,
    )
    bar = beveled_bar(56, 356, XH - LC_BAR, XH, waist=1.5, chamfer_tl=12, chamfer_tr=12, chamfer_bl=12, chamfer_br=12)
    return U(stem, foot, hook, bar)


def glyph_g() -> Polygon | MultiPolygon:
    """g (adv 560): Emerald lowercase bowl + graceful faceted descender hook to -180."""
    stem = tapered_stem(418, -32, XH, w=LC_STEM, waist_total=4.0, top_l=0, top_r=22, bot_l=0, bot_r=0, spur_h=46)
    bowl = emerald_octagon(
        56, 418, 20, XH,
        bx=110, by=106, bow_l=11, bow_r=0, peak_top=10, peak_bot=8, flat_right=True,
    )
    hole = emerald_counter(190, 348, 110, XH - 90, bx_frac=0.34, by_frac=0.28, bow=5, peak=6)
    desc = stroke_ribbon(
        spine=[
            (418, 24),
            (402, -74),
            (324, -136),
            (218, -142),
            (108, -108),
        ],
        widths=[140, 128, 102, 96, 92],
        start_skew=0.0,
        end_skew=0.45,
    )
    return U(D(U(stem, bowl), hole), desc)


def glyph_h() -> Polygon | MultiPolygon:
    """h (adv 580): Tall ascender stem + faceted emerald arch into right leg."""
    left = tapered_stem(148, 0, CAP + 10, w=LC_STEM, waist_total=5.0, top_l=24, top_r=0, bot_l=22, bot_r=22, spur_h=52)
    right = tapered_stem(432, 0, 344, w=LC_STEM, waist_total=4.0, top_l=0, top_r=0, bot_l=22, bot_r=22, spur_h=48)
    arch = stroke_ribbon(
        spine=[(168, 362), (236, 442), (328, 464), (410, 422), (432, 326)],
        widths=[96, 94, 96, 120, 140],
        start_skew=0.0, end_skew=0.0,
    )
    return U(left, right, arch)


def glyph_i() -> Polygon | MultiPolygon:
    """i (adv 300): Waisted crystal stem + tall 4-point diamond lozenge tittle."""
    cx = 150.0
    stem = tapered_stem(cx, 0, XH, w=LC_STEM, waist_total=4.5, top_l=24, top_r=0, bot_l=26, bot_r=26, spur_h=48, top_bevel_r=14)
    tittle = lozenge_dot(cx, 636.0, w=142.0, h=168.0)
    return U(stem, tittle)


def glyph_j() -> Polygon | MultiPolygon:
    """j (adv 310): Descender crystal hook + tall diamond lozenge tittle."""
    cx = 186.0
    stem = tapered_stem(cx, -24, XH, w=LC_STEM, waist_total=4.5, top_l=24, top_r=0, bot_l=0, bot_r=0, spur_h=48, top_bevel_r=14)
    hook = stroke_ribbon(
        spine=[(cx, 10), (172, -88), (112, -140), (42, -138)],
        widths=[140, 126, 102, 94],
        start_skew=0.0, end_skew=0.45,
    )
    tittle = lozenge_dot(cx, 636.0, w=142.0, h=168.0)
    return U(stem, hook, tittle)


def glyph_k() -> Polygon | MultiPolygon:
    """k (adv 550): Tall ascender spine + faceted crystal upper arm + kicking lower leg."""
    spine = tapered_stem(148, 0, CAP + 10, w=LC_STEM, waist_total=5.0, top_l=24, top_r=0, bot_l=22, bot_r=22, spur_h=52)
    upper = slant_leg(436, XH, 206, 232, 118, 102, top_spur_l=16, top_spur_r=22, spur_h=40)
    lower = slant_leg(246, 288, 456, 0, 114, 138, bot_spur_l=14, bot_spur_r=22, spur_h=44)
    return U(spine, upper, lower)


def glyph_l() -> Polygon | MultiPolygon:
    """l (adv 300): Tall waisted crystal column with crown & pedestal spurs."""
    cx = 150.0
    return tapered_stem(cx, 0, CAP + 10, w=LC_STEM, waist_total=5.5, top_l=26, top_r=0, bot_l=30, bot_r=30, spur_h=54, top_bevel_r=14)


def glyph_m() -> Polygon | MultiPolygon:
    """m (adv 840): Three rhythmic waisted crystal stems joined by twin emerald arches."""
    s1 = tapered_stem(140, 0, XH, w=LC_STEM - 6, waist_total=4.0, top_l=22, top_r=0, bot_l=22, bot_r=20, spur_h=46)
    s2 = tapered_stem(420, 0, 342, w=LC_STEM - 6, waist_total=4.0, top_l=0, top_r=0, bot_l=20, bot_r=20, spur_h=46)
    s3 = tapered_stem(700, 0, 342, w=LC_STEM - 6, waist_total=4.0, top_l=0, top_r=0, bot_l=20, bot_r=22, spur_h=46)
    a1 = stroke_ribbon(
        spine=[(160, 366), (228, 444), (316, 464), (398, 422), (420, 326)],
        widths=[92, 92, 94, 118, 134],
        start_skew=0.0, end_skew=0.0,
    )
    a2 = stroke_ribbon(
        spine=[(440, 366), (508, 444), (596, 464), (678, 422), (700, 326)],
        widths=[92, 92, 94, 118, 134],
        start_skew=0.0, end_skew=0.0,
    )
    return U(s1, s2, s3, a1, a2)


def glyph_n() -> Polygon | MultiPolygon:
    """n (adv 580): Twin waisted stems + sculpted emerald arch."""
    left = tapered_stem(148, 0, XH, w=LC_STEM, waist_total=4.5, top_l=24, top_r=0, bot_l=22, bot_r=22, spur_h=48)
    right = tapered_stem(432, 0, 344, w=LC_STEM, waist_total=4.5, top_l=0, top_r=0, bot_l=22, bot_r=22, spur_h=48)
    arch = stroke_ribbon(
        spine=[(168, 362), (236, 442), (328, 464), (410, 422), (432, 326)],
        widths=[96, 94, 96, 120, 140],
        start_skew=0.0, end_skew=0.0,
    )
    return U(left, right, arch)


def glyph_o() -> Polygon | MultiPolygon:
    """o (adv 560): Faceted emerald-cut jewel lowercase o."""
    outer = emerald_octagon(
        52, 508, 0, XH,
        bx=114, by=112, bow_l=11, bow_r=11, peak_top=10, peak_bot=10,
    )
    inner = emerald_counter(190, 370, 92, XH - 92, bx_frac=0.36, by_frac=0.28, bow=5, peak=8)
    return D(outer, inner)


def glyph_p() -> Polygon | MultiPolygon:
    """p (adv 570): Descender stem + emerald lowercase bowl."""
    stem = tapered_stem(148, DESC, XH, w=LC_STEM, waist_total=5.0, top_l=24, top_r=0, bot_l=26, bot_r=26, spur_h=50)
    bowl = emerald_octagon(
        148, 514, 0, XH,
        bx=112, by=110, bow_l=0, bow_r=11, peak_top=10, peak_bot=10, flat_left=True,
    )
    hole = emerald_counter(218, 380, 92, XH - 92, bx_frac=0.34, by_frac=0.28, bow=5, peak=8, flat_left=True)
    return D(U(stem, bowl), hole)


def glyph_q() -> Polygon | MultiPolygon:
    """q (adv 570): Emerald lowercase bowl + descender stem."""
    stem = tapered_stem(422, DESC, XH, w=LC_STEM, waist_total=5.0, top_l=0, top_r=22, bot_l=26, bot_r=26, spur_h=50)
    bowl = emerald_octagon(
        56, 422, 0, XH,
        bx=112, by=110, bow_l=11, bow_r=0, peak_top=10, peak_bot=10, flat_right=True,
    )
    hole = emerald_counter(190, 352, 92, XH - 92, bx_frac=0.34, by_frac=0.28, bow=5, peak=8)
    return D(U(stem, bowl), hole)


def glyph_r() -> Polygon | MultiPolygon:
    """r (adv 420): Waisted stem + faceted crystal shoulder crest."""
    stem = tapered_stem(156, 0, XH, w=LC_STEM, waist_total=4.5, top_l=24, top_r=0, bot_l=26, bot_r=28, spur_h=48)
    crest = stroke_ribbon(
        spine=[(174, 358), (242, 444), (324, 464), (390, 440)],
        widths=[98, 96, 96, 94],
        start_skew=0.0, end_skew=-0.45,
    )
    return U(stem, crest)


def glyph_s() -> Polygon | MultiPolygon:
    """s (adv 490): Smooth-faceted emerald lowercase s with crisp 36° terminals."""
    return stroke_ribbon(
        spine=[
            (402, 412),
            (360, 446),
            (300, 462),
            (242, 464),
            (172, 450),
            (126, 414),
            (116, 366),
            (146, 314),
            (218, 274),
            (298, 236),
            (368, 192),
            (390, 134),
            (370, 78),
            (304, 44),
            (234, 38),
            (156, 52),
            (92, 96),
        ],
        widths=[86, 88, 90, 92, 106, 120, 128, 120, 112, 114, 124, 134, 126, 102, 94, 90, 86],
        start_skew=-0.46,
        end_skew=0.46,
    )


def glyph_t() -> Polygon | MultiPolygon:
    """t (adv 410): Tapered crystal spire stem + beveled crossbar + curved crystal toe."""
    stem = tapered_stem(196, 120, 628, w=LC_STEM, waist_total=4.0, top_l=0, top_r=0, bot_l=0, bot_r=0)
    spire = P([(126, 616), (222, 672), (266, 616), (266, 550), (126, 550)])
    bar = beveled_bar(48, 362, XH - LC_BAR, XH, waist=1.5, chamfer_tl=12, chamfer_tr=12, chamfer_bl=12, chamfer_br=12)
    toe = stroke_ribbon(
        spine=[(196, 152), (206, 80), (272, 44), (358, 56)],
        widths=[140, 126, 98, 90],
        start_skew=0.0, end_skew=0.42,
    )
    return U(stem, spire, bar, toe)


def glyph_u() -> Polygon | MultiPolygon:
    """u (adv 580): Twin waisted stems + deep emerald bottom cradle."""
    left = tapered_stem(148, 160, XH, w=LC_STEM, waist_total=4.0, top_l=24, top_r=0, bot_l=0, bot_r=0, spur_h=46)
    right = tapered_stem(432, 0, XH, w=LC_STEM, waist_total=4.5, top_l=22, top_r=0, bot_l=0, bot_r=24, spur_h=48)
    cradle = stroke_ribbon(
        spine=[(148, 180), (168, 86), (254, 44), (350, 68), (412, 146)],
        widths=[140, 124, 96, 94, 94],
        start_skew=0.0, end_skew=0.0,
    )
    return U(left, right, cradle)


def glyph_v() -> Polygon | MultiPolygon:
    """v (adv 540): Crystal-spire lowercase v peaking at y=-10."""
    l = slant_leg(104, XH, 258, 34, 134, 100, top_spur_l=22, top_spur_r=16, spur_h=42)
    r = slant_leg(436, XH, 282, 34, 118, 98, top_spur_l=16, top_spur_r=22, spur_h=42)
    tip = P([(198, 120), (270, -10), (342, 120)])
    return U(l, r, tip)


def glyph_w() -> Polygon | MultiPolygon:
    """w (adv 780): Twin crystal-spire valleys + rising central peak."""
    l1 = slant_leg(96, XH, 212, 36, 128, 96, top_spur_l=20, top_spur_r=14, spur_h=40)
    l2 = slant_leg(382, 424, 238, 36, 94, 94)
    r1 = slant_leg(398, 424, 542, 36, 110, 94)
    r2 = slant_leg(684, XH, 568, 36, 118, 96, top_spur_l=14, top_spur_r=20, spur_h=40)
    v1 = P([(162, 112), (225, -10), (290, 112)])
    v2 = P([(490, 112), (555, -10), (618, 112)])
    mid = P([(332, 384), (390, 480), (448, 384)])
    return U(l1, l2, r1, r2, v1, v2, mid)


def glyph_x() -> Polygon | MultiPolygon:
    """x (adv 530): Crossing faceted lowercase diagonals."""
    d1 = slant_leg(112, XH, 418, 0, 132, 134, top_spur_l=20, top_spur_r=16, bot_spur_l=16, bot_spur_r=20, spur_h=42)
    d2 = slant_leg(418, XH, 112, 0, 108, 110, top_spur_l=16, top_spur_r=20, bot_spur_l=20, bot_spur_r=16, spur_h=42)
    return U(d1, d2)


def glyph_y() -> Polygon | MultiPolygon:
    """y (adv 540): Faceted v + sweeping tapered descender crystal tail."""
    l = slant_leg(104, XH, 256, 30, 134, 104, top_spur_l=22, top_spur_r=16, spur_h=42)
    r = slant_leg(436, XH, 240, -64, 120, 108, top_spur_l=16, top_spur_r=22, spur_h=42)
    tail = stroke_ribbon(
        spine=[(264, -18), (218, -108), (146, -146), (72, -140)],
        widths=[116, 106, 96, 90],
        start_skew=0.0, end_skew=0.42,
    )
    return U(l, r, tail)


def glyph_z() -> Polygon | MultiPolygon:
    """z (adv 490): Beveled bars + sculpted jewel ears + bold crystal diagonal."""
    top_b = beveled_bar(60, 434, XH - LC_BAR, XH, waist=0.0, chamfer_tl=14, chamfer_tr=12)
    l_ear = pendant_ear(50, XH, XH - LC_BAR, side="left", direction="down", drop=56.0, ear_w=64.0)
    bot_b = beveled_bar(56, 430, 0, LC_BAR, waist=0.0, chamfer_bl=12, chamfer_br=14)
    r_ear = pendant_ear(440, LC_BAR, 0, side="right", direction="up", drop=58.0, ear_w=66.0)
    diag = P([
        (316, XH - LC_BAR + 10),
        (434, XH - 14),
        (434, XH - 78),
        (174, LC_BAR - 10),
        (56, 14),
        (56, 78),
    ])
    return U(top_b, l_ear, bot_b, r_ear, diag)


# ---------------------------------------------------------------------------
# PUNCTUATION, SYMBOLS & EXTENDED TYPOGRAPHY
# ---------------------------------------------------------------------------


def glyph_period() -> Polygon:
    """'.' (adv 260): Tall 4-point faceted crystal lozenge (w:h = 1:1.18)."""
    return lozenge_dot(130.0, 88.0, w=152.0, h=180.0)


def glyph_comma() -> Polygon | MultiPolygon:
    """',' (adv 260): Crystal lozenge head + sweeping tapered crystal tail."""
    head = lozenge_dot(134.0, 90.0, w=150.0, h=178.0)
    tail = P([
        (140, 80),
        (206, 80),
        (184, -32),
        (100, -142),
        (58, -124),
        (124, -18),
    ])
    return U(head, tail)


def glyph_exclam() -> Polygon | MultiPolygon:
    """'!' (adv 290): Tapered crystal obelisk dagger + tall diamond lozenge dot."""
    cx = 145.0
    dagger = P([
        (cx, 710),
        (cx + 82, 650),
        (cx + 74, 540),
        (cx + 38, 256),
        (cx, 218),
        (cx - 38, 256),
        (cx - 74, 540),
        (cx - 82, 650),
    ])
    dot = lozenge_dot(cx, 88.0, w=152.0, h=180.0)
    return U(dagger, dot)


def glyph_question() -> Polygon | MultiPolygon:
    """'?' (adv 540): Emerald-arched crystal hook + tall diamond lozenge dot."""
    hook = stroke_ribbon(
        spine=[
            (98, 548),
            (158, 626),
            (278, 656),
            (398, 622),
            (446, 528),
            (402, 426),
            (286, 338),
            (268, 248),
        ],
        widths=[98, 106, 110, 136, 150, 138, 120, 106],
        start_skew=-0.45,
        end_skew=0.0,
    )
    dot = lozenge_dot(268.0, 88.0, w=152.0, h=180.0)
    return U(hook, dot)


def glyph_colon() -> Polygon | MultiPolygon:
    """':' (adv 260): Twin stacked crystal lozenges."""
    return U(lozenge_dot(130.0, 88.0, 150.0, 178.0), lozenge_dot(130.0, 420.0, 150.0, 178.0))


def glyph_semicolon() -> Polygon | MultiPolygon:
    """';' (adv 260): Crystal lozenge over comma."""
    return U(glyph_comma(), lozenge_dot(134.0, 420.0, 150.0, 178.0))


def glyph_periodcentered() -> Polygon:
    """'·' U+00B7 (adv 280): Centered crystal lozenge dot."""
    return lozenge_dot(140.0, 350.0, w=152.0, h=180.0)


def glyph_degree() -> Polygon | MultiPolygon:
    """'°' U+00B0 (adv 380): Hollow faceted diamond lozenge ring."""
    return hollow_lozenge(190.0, 586.0, w=220.0, h=260.0, wall=56.0)


def glyph_ellipsis() -> Polygon | MultiPolygon:
    """'…' U+2026 (adv 720): Three rhythmic crystal lozenge dots."""
    return U(
        lozenge_dot(130.0, 88.0, 144.0, 170.0),
        lozenge_dot(360.0, 88.0, 144.0, 170.0),
        lozenge_dot(590.0, 88.0, 144.0, 170.0),
    )


def glyph_hyphen() -> Polygon:
    """'-' (adv 380): Faceted crystal dash with 45° diamond ends."""
    return P([
        (46, 350),
        (98, 402),
        (282, 402),
        (334, 350),
        (282, 298),
        (98, 298),
    ])


def glyph_endash() -> Polygon:
    """'–' U+2013 (adv 560): Faceted crystal en-dash."""
    return P([
        (42, 350),
        (94, 402),
        (466, 402),
        (518, 350),
        (466, 298),
        (94, 298),
    ])


def glyph_emdash() -> Polygon:
    """'—' U+2014 (adv 920): Grand faceted crystal em-dash."""
    return P([
        (40, 350),
        (94, 402),
        (826, 402),
        (880, 350),
        (826, 298),
        (94, 298),
    ])


def glyph_plus() -> Polygon | MultiPolygon:
    """'+' (adv 580): Sculpted crystal cross with chiseled faceted tips."""
    cx, cy = 290.0, 350.0
    v_arm = P([
        (cx, cy + 238),
        (cx + 64, cy + 186),
        (cx + 60, cy - 186),
        (cx, cy - 238),
        (cx - 60, cy - 186),
        (cx - 64, cy + 186),
    ])
    h_arm = P([
        (cx - 238, cy),
        (cx - 186, cy + 62),
        (cx + 186, cy + 62),
        (cx + 238, cy),
        (cx + 186, cy - 62),
        (cx - 186, cy - 62),
    ])
    return U(v_arm, h_arm)


def glyph_multiply() -> Polygon | MultiPolygon:
    """'×' U+00D7 (adv 580): 45°-rotated sculpted crystal cross."""
    return shp_rotate(glyph_plus(), 45.0, origin=(290.0, 350.0))


def glyph_equal() -> Polygon | MultiPolygon:
    """'=' (adv 580): Twin faceted crystal bars."""
    top = P([(58, 444), (106, 492), (474, 492), (522, 444), (474, 396), (106, 396)])
    bot = P([(58, 256), (106, 304), (474, 304), (522, 256), (474, 208), (106, 208)])
    return U(top, bot)


def glyph_slash() -> Polygon:
    """'/' (adv 420): Graceful tapered crystal diagonal slash."""
    return P([
        (292, 740),
        (376, 704),
        (134, -80),
        (48, -44),
    ])


def glyph_backslash() -> Polygon:
    """'\\' (adv 420): Mirror of slash."""
    return P([
        (44, 704),
        (128, 740),
        (372, -44),
        (286, -80),
    ])


def glyph_underscore() -> Polygon:
    """'_' (adv 540): Faceted baseline crystal underline."""
    return P([
        (24, -104),
        (68, -58),
        (472, -58),
        (516, -104),
        (472, -150),
        (68, -150),
    ])


def glyph_bar() -> Polygon:
    """'|' (adv 300): Tall slender crystal spire bar."""
    cx = 150.0
    return P([
        (cx, 760),
        (cx + 58, 700),
        (cx + 54, -90),
        (cx, -150),
        (cx - 54, -90),
        (cx - 58, 700),
    ])


def glyph_parenleft() -> Polygon:
    """'(' (adv 350): Faceted crystal crescent parenthesis."""
    return stroke_ribbon(
        spine=[
            (272, 722),
            (184, 606),
            (132, 464),
            (116, 300),
            (132, 136),
            (184, -6),
            (272, -122),
        ],
        widths=[88, 104, 120, 128, 120, 104, 88],
        start_skew=0.35,
        end_skew=-0.35,
    )


def glyph_parenright() -> Polygon:
    """')' (adv 350): Mirror of '('."""
    return shp_scale(glyph_parenleft(), xfact=-1.0, yfact=1.0, origin=(175.0, 300.0))


def glyph_bracketleft() -> Polygon | MultiPolygon:
    """'[' (adv 350): Beveled crystal square bracket."""
    stem = tapered_stem(146, -120, 720, w=122.0, waist_total=4.0, top_l=0, top_r=0, bot_l=0, bot_r=0)
    top_b = beveled_bar(85, 304, 632, 720, waist=0, chamfer_tl=18, chamfer_tr=14, chamfer_br=14)
    bot_b = beveled_bar(85, 304, -120, -32, waist=0, chamfer_bl=18, chamfer_tr=14, chamfer_br=14)
    return U(stem, top_b, bot_b)


def glyph_bracketright() -> Polygon | MultiPolygon:
    """']' (adv 350): Mirror of '['."""
    return shp_scale(glyph_bracketleft(), xfact=-1.0, yfact=1.0, origin=(175.0, 300.0))


def glyph_braceleft() -> Polygon | MultiPolygon:
    """'{' (adv 400): Sculpted faceted crystal curly brace."""
    return stroke_ribbon(
        spine=[
            (330, 718),
            (236, 686),
            (192, 608),
            (190, 412),
            (152, 336),
            (90, 300),
            (152, 264),
            (190, 188),
            (192, -8),
            (236, -86),
            (330, -118),
        ],
        widths=[86, 94, 110, 116, 104, 92, 104, 116, 110, 94, 86],
        start_skew=0.0,
        end_skew=0.0,
    )


def glyph_braceright() -> Polygon | MultiPolygon:
    """'}' (adv 400): Mirror of '{'."""
    return shp_scale(glyph_braceleft(), xfact=-1.0, yfact=1.0, origin=(200.0, 300.0))


def glyph_less() -> Polygon | MultiPolygon:
    """'<' (adv 540): Faceted crystal chevron."""
    return stroke_ribbon(
        spine=[(464, 562), (96, 350), (464, 138)],
        widths=[102, 112, 102],
        start_skew=0.35,
        end_skew=-0.35,
    )


def glyph_greater() -> Polygon | MultiPolygon:
    """'>' (adv 540): Mirror of '<'."""
    return shp_scale(glyph_less(), xfact=-1.0, yfact=1.0, origin=(270.0, 350.0))


def glyph_asciicircum() -> Polygon | MultiPolygon:
    """'^' (adv 500): Crystal spire caret."""
    return stroke_ribbon(
        spine=[(80, 434), (250, 686), (420, 434)],
        widths=[98, 114, 98],
        start_skew=-0.35,
        end_skew=0.35,
    )


def glyph_asciitilde() -> Polygon | MultiPolygon:
    """'~' (adv 580): Faceted jewel wave tilde."""
    return stroke_ribbon(
        spine=[
            (66, 316),
            (168, 406),
            (290, 350),
            (412, 294),
            (514, 384),
        ],
        widths=[90, 104, 106, 104, 90],
        start_skew=-0.35,
        end_skew=-0.35,
    )


def glyph_asterisk() -> Polygon | MultiPolygon:
    """'*' (adv 480): 6-pointed fairytale crystal star."""
    cx, cy = 240.0, 520.0
    arms = []
    for k in range(3):
        bar = P([
            (cx, cy + 190),
            (cx + 48, cy + 128),
            (cx + 44, cy - 128),
            (cx, cy - 190),
            (cx - 44, cy - 128),
            (cx - 48, cy + 128),
        ])
        arms.append(shp_rotate(bar, k * 60.0, origin=(cx, cy)))
    return U(*arms)


def glyph_quotesingle() -> Polygon:
    """'\'' (adv 240): Faceted crystal dagger apostrophe."""
    cx = 120.0
    return P([
        (cx, 720),
        (cx + 70, 646),
        (cx + 42, 488),
        (cx, 444),
        (cx - 42, 488),
        (cx - 70, 646),
    ])


def glyph_quotedbl() -> Polygon | MultiPolygon:
    """'"' (adv 410): Twin crystal dagger quotes."""
    q = glyph_quotesingle()
    return U(shp_translate(q, xoff=-10.0), shp_translate(q, xoff=170.0))


def glyph_grave() -> Polygon:
    """'`' (adv 340): Faceted downward-right crystal accent."""
    return P([
        (96, 718),
        (182, 704),
        (248, 560),
        (194, 536),
        (86, 650),
    ])


def glyph_quoteleft() -> Polygon | MultiPolygon:
    """'‘' U+2018 (adv 270): Curved crystal diamond quote (left)."""
    head = lozenge_dot(136.0, 524.0, w=138.0, h=162.0)
    tail = P([(126, 534), (72, 534), (92, 636), (170, 730), (206, 714), (146, 616)])
    return U(head, tail)


def glyph_quoteright() -> Polygon | MultiPolygon:
    """'’' U+2019 (adv 270): Curved crystal diamond quote (right)."""
    head = lozenge_dot(134.0, 646.0, w=138.0, h=162.0)
    tail = P([(142, 636), (196, 636), (176, 534), (98, 440), (62, 456), (122, 554)])
    return U(head, tail)


def glyph_quotedblleft() -> Polygon | MultiPolygon:
    """'“' U+201C (adv 460): Twin left crystal quotes."""
    q = glyph_quoteleft()
    return U(shp_translate(q, xoff=-4.0), shp_translate(q, xoff=184.0))


def glyph_quotedblright() -> Polygon | MultiPolygon:
    """'”' U+201D (adv 460): Twin right crystal quotes."""
    q = glyph_quoteright()
    return U(shp_translate(q, xoff=-4.0), shp_translate(q, xoff=184.0))


def glyph_numbersign() -> Polygon | MultiPolygon:
    """'#' (adv 640): Sculpted slanted crystal hash."""
    v1 = slant_leg(246, 700, 178, 0, 104, 104)
    v2 = slant_leg(462, 700, 394, 0, 104, 104)
    h1 = P([(68, 498), (106, 540), (574, 540), (602, 498), (564, 456), (96, 456)])
    h2 = P([(38, 222), (76, 264), (544, 264), (572, 222), (534, 180), (66, 180)])
    return U(v1, v2, h1, h2)


def glyph_dollar() -> Polygon | MultiPolygon:
    """'$' (adv 600): Jewel S + vertical faceted spire staff."""
    s = glyph_S()
    staff = P([
        (300, 774),
        (348, 720),
        (344, -20),
        (300, -74),
        (256, -20),
        (252, 720),
    ])
    return U(s, staff)


def glyph_percent() -> Polygon | MultiPolygon:
    """'%' (adv 760): Twin hollow diamond-emerald rings + graceful crystal slash."""
    slash = P([(540, 720), (628, 686), (220, -20), (132, 14)])
    top_ring = hollow_lozenge(206.0, 546.0, w=268.0, h=308.0, wall=66.0)
    bot_ring = hollow_lozenge(554.0, 154.0, w=268.0, h=308.0, wall=66.0)
    return U(slash, top_ring, bot_ring)


def glyph_ampersand() -> Polygon | MultiPolygon:
    """'&' (adv 680): Clean sculptural fairytale emerald ampersand."""
    # Upper closed emerald loop
    up = emerald_octagon(
        136, 452, 344, CAP,
        bx=94, by=94, bow_l=8, bow_r=8, peak_top=10, peak_bot=0,
    )
    up_h = emerald_counter(244, 346, 424, 608, bx_frac=0.38, by_frac=0.32, bow=4, peak=6)
    # Lower wide emerald belly
    lo = emerald_octagon(
        56, 514, 0, 396,
        bx=116, by=108, bow_l=12, bow_r=10, peak_top=0, peak_bot=10,
    )
    lo_h = emerald_counter(186, 378, 96, 306, bx_frac=0.36, by_frac=0.30, bow=5, peak=6)
    # Clean opening on right between upper loop & lower belly + left waist notch
    cut_r = P([(374, 392), (620, 446), (620, 294), (374, 314)])
    notch_l = P([(162, 376), (20, 442), (20, 310)])
    body = D(U(up, lo), up_h, lo_h, cut_r, notch_l)
    # Bold crossing crystal diagonal tail sweeping cleanly to bottom-right
    tail = slant_leg(232, 412, 566, 0, 122, 136, bot_spur_l=14, bot_spur_r=26, spur_h=44)
    # Clean right upright jewel spur catching the lower belly
    catch = slant_leg(562, 336, 434, 96, 108, 108, top_spur_l=14, top_spur_r=22, spur_h=38)
    return U(body, tail, catch)


def glyph_at() -> Polygon | MultiPolygon:
    """'@' (adv 760): Grand emerald crystal halo embracing a sculpted inner jewel 'a'."""
    outer = emerald_octagon(
        52, 708, -60, CAP,
        bx=152, by=158, bow_l=12, bow_r=12, peak_top=10, peak_bot=10,
    )
    inner = emerald_counter(166, 594, 34, CAP - 94, bx_frac=0.32, by_frac=0.22, bow=6, peak=8)
    gap = P([(454, 150), (740, 180), (740, -100), (454, 42)])
    halo = D(outer, inner, gap)
    a_bowl = emerald_octagon(
        214, 536, 150, 500,
        bx=88, by=86, bow_l=8, bow_r=0, peak_top=8, peak_bot=8, flat_right=True,
    )
    a_hole = emerald_counter(316, 444, 228, 422, bx_frac=0.36, by_frac=0.30, bow=4, peak=6)
    a_stem = tapered_stem(488, 150, 500, w=104.0, waist_total=3.0, top_l=0, top_r=0, bot_l=0, bot_r=16, spur_h=34)
    return U(halo, D(U(a_bowl, a_stem), a_hole))


def glyph_notdef() -> Polygon | MultiPolygon:
    """'.notdef' (adv 620): Faceted emerald crystal frame with inner diamond lozenge."""
    frame = D(
        emerald_octagon(60, 560, 0, CAP, bx=100, by=100, bow_l=8, bow_r=8, peak_top=8, peak_bot=8),
        emerald_counter(168, 452, 100, CAP - 100, bx_frac=0.28, by_frac=0.20, bow=4, peak=6),
    )
    gem = lozenge_dot(310.0, 350.0, w=144.0, h=206.0)
    return U(frame, gem)


# ---------------------------------------------------------------------------
# Complete Character Catalog & Kerning Table
# ---------------------------------------------------------------------------


def build_all_glyph_specs() -> List[GlyphSpec]:
    """Return ordered list of all GlyphSpecs for M3teCrystal Display."""
    specs: List[GlyphSpec] = [
        GlyphSpec(".notdef", None, 620, glyph_notdef()),
        GlyphSpec("space", 0x0020, 260, None),
    ]

    table: List[Tuple[str, int, int, callable, float]] = [
        # Digits 0-9 (exact target advances!)
        ("zero",  0x0030, 650, glyph_0, 42.0),
        ("one",   0x0031, 450, glyph_1, 42.0),
        ("two",   0x0032, 620, glyph_2, 42.0),
        ("three", 0x0033, 615, glyph_3, 42.0),
        ("four",  0x0034, 645, glyph_4, 42.0),
        ("five",  0x0035, 615, glyph_5, 42.0),
        ("six",   0x0036, 640, glyph_6, 42.0),
        ("seven", 0x0037, 600, glyph_7, 42.0),
        ("eight", 0x0038, 640, glyph_8, 42.0),
        ("nine",  0x0039, 640, glyph_9, 42.0),

        # Uppercase A-Z (hero wordmark M=880, T=640, E=610)
        ("A", 0x0041, 700, glyph_A, 42.0),
        ("B", 0x0042, 640, glyph_B, 42.0),
        ("C", 0x0043, 650, glyph_C, 42.0),
        ("D", 0x0044, 680, glyph_D, 42.0),
        ("E", 0x0045, 610, glyph_E, 42.0),
        ("F", 0x0046, 560, glyph_F, 42.0),
        ("G", 0x0047, 680, glyph_G, 42.0),
        ("H", 0x0048, 700, glyph_H, 42.0),
        ("I", 0x0049, 360, glyph_I, 42.0),
        ("J", 0x004A, 500, glyph_J, 42.0),
        ("K", 0x004B, 660, glyph_K, 42.0),
        ("L", 0x004C, 560, glyph_L, 42.0),
        ("M", 0x004D, 880, glyph_M, 42.0),
        ("N", 0x004E, 700, glyph_N, 42.0),
        ("O", 0x004F, 720, glyph_O, 42.0),
        ("P", 0x0050, 620, glyph_P, 42.0),
        ("Q", 0x0051, 720, glyph_Q, 42.0),
        ("R", 0x0052, 650, glyph_R, 42.0),
        ("S", 0x0053, 600, glyph_S, 42.0),
        ("T", 0x0054, 640, glyph_T, 42.0),
        ("U", 0x0055, 690, glyph_U, 42.0),
        ("V", 0x0056, 680, glyph_V, 42.0),
        ("W", 0x0057, 940, glyph_W, 42.0),
        ("X", 0x0058, 660, glyph_X, 42.0),
        ("Y", 0x0059, 650, glyph_Y, 42.0),
        ("Z", 0x005A, 610, glyph_Z, 42.0),

        # Lowercase a-z
        ("a", 0x0061, 540, glyph_a, 36.0),
        ("b", 0x0062, 570, glyph_b, 36.0),
        ("c", 0x0063, 510, glyph_c, 36.0),
        ("d", 0x0064, 570, glyph_d, 36.0),
        ("e", 0x0065, 540, glyph_e, 36.0),
        ("f", 0x0066, 390, glyph_f, 36.0),
        ("g", 0x0067, 560, glyph_g, 36.0),
        ("h", 0x0068, 580, glyph_h, 36.0),
        ("i", 0x0069, 300, glyph_i, 36.0),
        ("j", 0x006A, 310, glyph_j, 36.0),
        ("k", 0x006B, 550, glyph_k, 36.0),
        ("l", 0x006C, 300, glyph_l, 36.0),
        ("m", 0x006D, 840, glyph_m, 36.0),
        ("n", 0x006E, 580, glyph_n, 36.0),
        ("o", 0x006F, 560, glyph_o, 36.0),
        ("p", 0x0070, 570, glyph_p, 36.0),
        ("q", 0x0071, 570, glyph_q, 36.0),
        ("r", 0x0072, 420, glyph_r, 36.0),
        ("s", 0x0073, 490, glyph_s, 36.0),
        ("t", 0x0074, 410, glyph_t, 36.0),
        ("u", 0x0075, 580, glyph_u, 36.0),
        ("v", 0x0076, 540, glyph_v, 36.0),
        ("w", 0x0077, 780, glyph_w, 36.0),
        ("x", 0x0078, 530, glyph_x, 36.0),
        ("y", 0x0079, 540, glyph_y, 36.0),
        ("z", 0x007A, 490, glyph_z, 36.0),

        # ASCII Punctuation & Symbols (exact required advances!)
        ("exclam",       0x0021, 290, glyph_exclam,       36.0),
        ("quotedbl",     0x0022, 410, glyph_quotedbl,     28.0),
        ("numbersign",   0x0023, 640, glyph_numbersign,   34.0),
        ("dollar",       0x0024, 600, glyph_dollar,       36.0),
        ("percent",      0x0025, 760, glyph_percent,      32.0),
        ("ampersand",    0x0026, 680, glyph_ampersand,    36.0),
        ("quotesingle",  0x0027, 240, glyph_quotesingle,  28.0),
        ("parenleft",    0x0028, 350, glyph_parenleft,    36.0),
        ("parenright",   0x0029, 350, glyph_parenright,   36.0),
        ("asterisk",     0x002A, 480, glyph_asterisk,     28.0),
        ("plus",         0x002B, 580, glyph_plus,         36.0),
        ("comma",        0x002C, 260, glyph_comma,        32.0),
        ("hyphen",       0x002D, 380, glyph_hyphen,       34.0),
        ("period",       0x002E, 260, glyph_period,       32.0),
        ("slash",        0x002F, 420, glyph_slash,        36.0),
        ("colon",        0x003A, 260, glyph_colon,        32.0),
        ("semicolon",    0x003B, 260, glyph_semicolon,    32.0),
        ("less",         0x003C, 540, glyph_less,         34.0),
        ("equal",        0x003D, 580, glyph_equal,        34.0),
        ("greater",      0x003E, 540, glyph_greater,      34.0),
        ("question",     0x003F, 540, glyph_question,     36.0),
        ("at",           0x0040, 760, glyph_at,           32.0),
        ("bracketleft",  0x005B, 350, glyph_bracketleft,  34.0),
        ("backslash",    0x005C, 420, glyph_backslash,    36.0),
        ("bracketright", 0x005D, 350, glyph_bracketright, 34.0),
        ("asciicircum",  0x005E, 500, glyph_asciicircum,  34.0),
        ("underscore",   0x005F, 540, glyph_underscore,   32.0),
        ("grave",        0x0060, 340, glyph_grave,        28.0),
        ("braceleft",    0x007B, 400, glyph_braceleft,    32.0),
        ("bar",          0x007C, 300, glyph_bar,          34.0),
        ("braceright",   0x007D, 400, glyph_braceright,   32.0),
        ("asciitilde",   0x007E, 580, glyph_asciitilde,   32.0),

        # Extended typography
        ("degree",         0x00B0, 380, glyph_degree,         28.0),
        ("periodcentered", 0x00B7, 280, glyph_periodcentered, 32.0),
        ("multiply",       0x00D7, 580, glyph_multiply,       36.0),
        ("endash",         0x2013, 560, glyph_endash,         34.0),
        ("emdash",         0x2014, 920, glyph_emdash,         34.0),
        ("quoteleft",      0x2018, 270, glyph_quoteleft,      28.0),
        ("quoteright",     0x2019, 270, glyph_quoteright,     28.0),
        ("quotedblleft",   0x201C, 460, glyph_quotedblleft,   28.0),
        ("quotedblright",  0x201D, 460, glyph_quotedblright,  28.0),
        ("ellipsis",       0x2026, 720, glyph_ellipsis,       30.0),
    ]

    for name, cp, adv, fn, max_b in table:
        specs.append(GlyphSpec(name, cp, adv, fn(), max_bevel=max_b))
    return specs


def build_kern_pairs() -> Dict[Tuple[str, str], int]:
    """Optical kerning pairs shared identically across Display, FacetLight, and FacetDark."""
    return {
        # Wordmark rhythm
        ("M", "three"): -12,
        ("three", "T"): -18,
        ("T", "E"): -10,
        # Score, numeral, and ratio pairs
        ("one", "one"): -16,
        ("one", "zero"): -10,
        ("one", "four"): -14,
        ("one", "five"): -14,
        ("one", "six"): -10,
        ("one", "seven"): -14,
        ("one", "eight"): -10,
        ("one", "nine"): -10,
        ("one", "comma"): -22,
        ("one", "period"): -22,
        ("comma", "zero"): -10,
        ("comma", "one"): -16,
        ("comma", "two"): -10,
        ("comma", "three"): -10,
        ("comma", "five"): -14,
        ("comma", "seven"): -26,
        ("comma", "eight"): -10,
        ("zero", "comma"): -14,
        ("two", "comma"): -12,
        ("three", "comma"): -14,
        ("four", "one"): -14,
        ("four", "five"): -10,
        ("four", "seven"): -18,
        ("four", "comma"): -14,
        ("five", "comma"): -18,
        ("six", "comma"): -12,
        ("seven", "zero"): -18,
        ("seven", "two"): -16,
        ("seven", "four"): -48,
        ("seven", "six"): -24,
        ("seven", "comma"): -68,
        ("seven", "period"): -68,
        ("eight", "comma"): -12,
        ("nine", "comma"): -16,
        ("plus", "one"): -22,
        ("slash", "zero"): -20,
        ("slash", "one"): -14,
        ("slash", "two"): -16,
        ("slash", "three"): -16,
        ("slash", "four"): -42,
        ("slash", "five"): -18,
        ("slash", "six"): -20,
        ("slash", "eight"): -18,
        ("slash", "nine"): -16,
        ("two", "slash"): -12,
        ("five", "slash"): -12,
        ("seven", "slash"): -20,
        ("multiply", "one"): -14,
        ("multiply", "four"): -18,
        ("multiply", "seven"): -16,
        # Uppercase and banner pairs
        ("A", "V"): -56, ("V", "A"): -56,
        ("A", "W"): -46, ("W", "A"): -46,
        ("A", "T"): -48, ("T", "A"): -48,
        ("A", "Y"): -52, ("Y", "A"): -52,
        ("D", "A"): -22, ("D", "V"): -24, ("D", "Y"): -28,
        ("O", "A"): -18, ("O", "V"): -20, ("O", "Y"): -24,
        ("L", "T"): -42, ("L", "Y"): -48, ("L", "V"): -44, ("L", "W"): -36,
        ("L", "A"): -12, ("L", "L"): -18, ("L", "I"): -16,
        ("T", "O"): -22, ("O", "T"): -22,
        ("F", "A"): -44, ("P", "A"): -44,
        ("R", "I"): -6, ("I", "L"): -4, ("N", "T"): -18, ("T", "exclam"): -28,
        # Uppercase to punctuation
        ("P", "period"): -54, ("P", "comma"): -54,
        ("F", "period"): -44, ("F", "comma"): -44,
        ("T", "period"): -48, ("T", "comma"): -48,
        ("V", "period"): -54, ("V", "comma"): -54,
        ("W", "period"): -44, ("W", "comma"): -44,
        ("Y", "period"): -56, ("Y", "comma"): -56,
        # Cap-to-lowercase pairs
        ("A", "v"): -20, ("A", "w"): -16, ("A", "y"): -20,
        ("L", "e"): -12, ("L", "o"): -12, ("L", "a"): -12, ("L", "v"): -20, ("L", "y"): -24,
        ("T", "a"): -42, ("T", "e"): -42, ("T", "o"): -42, ("T", "c"): -38,
        ("T", "r"): -36, ("T", "s"): -30, ("T", "u"): -28, ("T", "y"): -28, ("T", "w"): -24,
        ("V", "a"): -38, ("V", "e"): -38, ("V", "o"): -38, ("V", "r"): -26, ("V", "u"): -22,
        ("W", "a"): -30, ("W", "e"): -30, ("W", "o"): -30, ("W", "r"): -22,
        ("Y", "a"): -44, ("Y", "e"): -44, ("Y", "o"): -44, ("Y", "u"): -32, ("Y", "p"): -32,
        ("F", "a"): -26, ("F", "e"): -24, ("F", "o"): -26, ("F", "r"): -18,
        ("P", "a"): -18, ("P", "e"): -16, ("P", "o"): -16,
        ("R", "a"): -12, ("R", "e"): -12, ("R", "o"): -12, ("R", "u"): -12, ("R", "y"): -14,
        ("K", "e"): -20, ("K", "o"): -20, ("K", "u"): -16, ("K", "y"): -18,
        ("D", "e"): -10, ("D", "o"): -10,
        ("C", "l"): -8, ("G", "l"): -8,
        ("S", "t"): -10, ("S", "h"): -6, ("S", "w"): -12, ("S", "u"): -8,
        # Lowercase rhythm pairs
        ("r", "a"): -14, ("r", "e"): -14, ("r", "o"): -14, ("r", "c"): -12,
        ("r", "d"): -12, ("r", "g"): -12, ("r", "y"): -6,
        ("r", "period"): -38, ("r", "comma"): -38,
        ("f", "a"): -14, ("f", "e"): -12, ("f", "o"): -14, ("f", "f"): -18,
        ("f", "i"): -8, ("f", "l"): -6, ("f", "s"): -10, ("f", "t"): -8,
        ("v", "a"): -16, ("v", "e"): -16, ("v", "o"): -16,
        ("v", "period"): -40, ("v", "comma"): -40,
        ("w", "a"): -14, ("w", "e"): -14, ("w", "o"): -14, ("w", "d"): -10,
        ("w", "period"): -34, ("w", "comma"): -34,
        ("y", "a"): -14, ("y", "e"): -14, ("y", "o"): -16, ("y", "s"): -8,
        ("y", "period"): -40, ("y", "comma"): -40,
        ("k", "e"): -14, ("k", "o"): -16,
        ("a", "v"): -14, ("a", "w"): -12, ("a", "y"): -14,
        ("e", "v"): -12, ("e", "w"): -10, ("e", "y"): -12,
        ("o", "v"): -14, ("o", "w"): -12, ("o", "y"): -14,
        ("t", "a"): -10, ("t", "e"): -10, ("t", "o"): -10,
        ("h", "y"): -8, ("b", "y"): -10, ("j", "a"): -10, ("d", "j"): -8,
    }


def build_display_fonts(
    out_dir: Optional[Path] = None,
) -> Tuple[Dict[str, Path], Dict[str, dict]]:
    """Generate M3teCrystal-Display.ttf, FacetLight.ttf, and FacetDark.ttf."""
    if out_dir is None:
        out_dir = _THIS_DIR.parent.parent / "assets" / "fonts"
    specs = build_all_glyph_specs()
    kern = build_kern_pairs()

    adv_map = {s.name: s.advance for s in specs}
    expected = {
        "zero": 650, "one": 450, "two": 620, "three": 615, "four": 645,
        "five": 615, "six": 640, "seven": 600, "eight": 640, "nine": 640,
        "comma": 260, "period": 260, "slash": 420, "plus": 580, "multiply": 580,
        "hyphen": 380, "emdash": 920, "exclam": 290, "space": 260,
        "M": 880, "T": 640, "E": 610,
    }
    for k, v in expected.items():
        assert adv_map[k] == v, f"Advance mismatch for {k}: got {adv_map[k]}, expected {v}"
    assert max(adv_map[d] for d in ["zero","one","two","three","four","five","six","seven","eight","nine"]) <= 660

    paths, diags = build_crystal_triplet(specs, kern, out_dir, base_name="M3teCrystal")
    return paths, diags


if __name__ == "__main__":
    paths, diags = build_display_fonts()
    max_overlap = max(d["overlap_area"] for d in diags.values())
    max_outside = max(d["outside_area"] for d in diags.values())
    total_glyphs = len(diags)
    empty_facets = [
        k for k, d in diags.items()
        if not d["empty"] and (d["lit_area"] <= 0.0 or d["dark_area"] <= 0.0)
    ]
    print(f"Built {total_glyphs} glyphs across 3 faces:")
    for face, p in paths.items():
        print(f"  {face:10s}: {p} ({p.stat().st_size:,} bytes)")
    print(f"Max Lit/Dark overlap area : {max_overlap:.4f} u^2")
    print(f"Max outside P_tuck area   : {max_outside:.4f} u^2")
    print(f"Non-empty glyphs missing lit or dark facets: {empty_facets}")
    if max_overlap > 0.5 or max_outside > 0.5 or empty_facets:
        sys.exit(1)
