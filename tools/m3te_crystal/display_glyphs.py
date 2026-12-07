"""M3teCrystal Display Typeface Generator (Display + FacetLight + FacetDark).

Builds the bespoke lapidary crystal glyph library for m3te
(ASCII U+0020..U+007E + × — – · ° … ‘ ’ “ ” + .notdef) and packages the three
registered TrueType faces via facet_engine.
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


CAP = CAP_HEIGHT          # 700
XH = X_HEIGHT             # 500
BASE = 0
DESC = -180
OVER = 12                 # Crown/chin overshoot -> 712 / -12

STEM = 188.0              # Vertical stems
BAR = 124.0               # Horizontals and crossbars
DIAG = 158.0              # Diagonal strokes

LC_STEM = 170.0           # Lowercase vertical stems
LC_BAR = 114.0            # Lowercase horizontals
LC_DIAG = 132.0           # Lowercase diagonals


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


def lozenge_dot(cx: float, cy: float, w: float = 174.0, h: float = 206.0) -> Polygon:
    """Tall faceted 4-point crystal lozenge dot."""
    hw = 0.5 * w
    hh = 0.5 * h
    return P([
        (cx, cy + hh),
        (cx + hw, cy),
        (cx, cy - hh),
        (cx - hw, cy),
    ])


def hollow_lozenge(
    cx: float, cy: float, w: float = 244.0, h: float = 288.0, wall: float = 64.0
) -> Polygon | MultiPolygon:
    """Hollow faceted crystal lozenge ring."""
    outer = lozenge_dot(cx, cy, w, h)
    iw = max(32.0, w - 2.0 * wall)
    ih = max(36.0, h - 2.0 * wall * (h / w))
    inner = lozenge_dot(cx, cy, iw, ih)
    return D(outer, inner)


def tapered_stem(
    cx: float,
    y0: float,
    y1: float,
    w: float = STEM,
    waist_total: float = 8.0,
    top_l: float = 28.0,
    top_r: float = 28.0,
    bot_l: float = 28.0,
    bot_r: float = 28.0,
    spur_h: float = 58.0,
    top_peak: float = 0.0,
    bot_peak: float = 0.0,
    top_bevel_l: float = 0.0,
    top_bevel_r: float = 0.0,
) -> Polygon:
    """Tapered crystal column with sculptural waist and sharp chiseled wedge spurs."""
    hw = 0.5 * w
    h = y1 - y0
    ym = 0.5 * (y0 + y1)
    sh = min(spur_h, 0.36 * h)
    ws = 0.5 * waist_total * (1.0 if h >= 220.0 else h / 220.0)
    toe_h = 13.0
    toe_ch = 3.0

    pts: List[Tuple[float, float]] = []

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

    if top_r > 0.0:
        pts.append((cx + hw + top_r, y1 - toe_ch))
        pts.append((cx + hw + top_r, y1 - toe_h))
        pts.append((cx + hw + 0.25 * top_r, y1 - 0.46 * sh))
        pts.append((cx + hw, y1 - sh))
    elif top_bevel_r > 0.0:
        pts.append((cx + hw, y1 - top_bevel_r))

    if ws > 0.4 and h >= 180.0:
        pts.append((cx + hw - 0.60 * ws, y1 - 0.32 * h))
        pts.append((cx + hw - ws, ym))
        pts.append((cx + hw - 0.60 * ws, y0 + 0.32 * h))

    if bot_r > 0.0:
        pts.append((cx + hw, y0 + sh))
        pts.append((cx + hw + 0.25 * bot_r, y0 + 0.46 * sh))
        pts.append((cx + hw + bot_r, y0 + toe_h))
        pts.append((cx + hw + bot_r, y0 + toe_ch))
        pts.append((cx + hw + bot_r - toe_ch, y0))
    else:
        pts.append((cx + hw, y0))

    if bot_peak > 0.0:
        pts.append((cx, y0 - bot_peak))

    if bot_l > 0.0:
        pts.append((cx - hw - bot_l + toe_ch, y0))
        pts.append((cx - hw - bot_l, y0 + toe_ch))
        pts.append((cx - hw - bot_l, y0 + toe_h))
        pts.append((cx - hw - 0.25 * bot_l, y0 + 0.46 * sh))
        pts.append((cx - hw, y0 + sh))
    else:
        pts.append((cx - hw, y0))

    if ws > 0.4 and h >= 180.0:
        pts.append((cx - hw + 0.60 * ws, y0 + 0.32 * h))
        pts.append((cx - hw + ws, ym))
        pts.append((cx - hw + 0.60 * ws, y1 - 0.32 * h))

    if top_l > 0.0:
        pts.append((cx - hw, y1 - sh))
        pts.append((cx - hw - 0.25 * top_l, y1 - 0.46 * sh))
        pts.append((cx - hw - top_l, y1 - toe_h))
        pts.append((cx - hw - top_l, y1 - toe_ch))
    elif top_bevel_l > 0.0:
        pts.append((cx - hw, y1 - top_bevel_l))

    return P(pts)


def pedestal_foot(
    cx: float,
    y0: float = 0.0,
    stem_w: float = STEM,
    extend: float = 52.0,
    base_h: float = 26.0,
    bevel_h: float = 56.0,
) -> Polygon:
    """Symmetrical faceted pedestal foot with sharp chiseled toes."""
    hw = 0.5 * stem_w
    ox = hw + extend
    return P([
        (cx - hw, y0 + base_h + bevel_h),
        (cx + hw, y0 + base_h + bevel_h),
        (cx + ox, y0 + base_h),
        (cx + ox, y0 + 4.0),
        (cx + ox - 4.0, y0),
        (cx - ox + 4.0, y0),
        (cx - ox, y0 + 4.0),
        (cx - ox, y0 + base_h),
    ])


def pedestal_cap(
    cx: float,
    y1: float = CAP,
    stem_w: float = STEM,
    extend: float = 50.0,
    top_h: float = 26.0,
    bevel_h: float = 54.0,
    peak: float = 8.0,
) -> Polygon:
    """Symmetrical faceted crown pedestal cap."""
    hw = 0.5 * stem_w
    ox = hw + extend
    pts = [(cx - ox + 4.0, y1)]
    if peak > 0.0:
        pts.append((cx, y1 + peak))
    pts.extend([
        (cx + ox - 4.0, y1),
        (cx + ox, y1 - 4.0),
        (cx + ox, y1 - top_h),
        (cx + hw, y1 - top_h - bevel_h),
        (cx - hw, y1 - top_h - bevel_h),
        (cx - ox, y1 - top_h),
        (cx - ox, y1 - 4.0),
    ])
    return P(pts)


def beveled_bar(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    waist: float = 2.0,
    crown: float = 0.0,
    chamfer_tl: float = 0.0,
    chamfer_tr: float = 0.0,
    chamfer_bl: float = 0.0,
    chamfer_br: float = 0.0,
) -> Polygon:
    """Horizontal lapidary bar with subtle arch or waist and chiseled corners."""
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
    drop: float = 96.0,
    ear_w: float = 98.0,
) -> Polygon:
    """Chiseled diamond-cut drooping or rising crystal wing ear."""
    sgn = 1.0 if side == "right" else -1.0
    if direction == "down":
        tip_y = y_bar_bot - drop
        return P([
            (x_outer - sgn * (ear_w + 56.0), y_bar_top),
            (x_outer - sgn * 14.0, y_bar_top),
            (x_outer, y_bar_top - 14.0),
            (x_outer, y_bar_bot - 0.24 * drop),
            (x_outer - sgn * 12.0, tip_y + 12.0),
            (x_outer - sgn * 28.0, tip_y),
            (x_outer - sgn * 50.0, tip_y + 20.0),
            (x_outer - sgn * (ear_w + 6.0), y_bar_bot),
            (x_outer - sgn * (ear_w + 56.0), y_bar_bot),
        ])
    else:
        tip_y = y_bar_top + drop
        return P([
            (x_outer - sgn * (ear_w + 56.0), y_bar_bot),
            (x_outer - sgn * 14.0, y_bar_bot),
            (x_outer, y_bar_bot + 14.0),
            (x_outer, y_bar_top + 0.24 * drop),
            (x_outer - sgn * 12.0, tip_y - 12.0),
            (x_outer - sgn * 28.0, tip_y),
            (x_outer - sgn * 50.0, tip_y - 20.0),
            (x_outer - sgn * (ear_w + 6.0), y_bar_top),
            (x_outer - sgn * (ear_w + 56.0), y_bar_top),
        ])


def diamond_tipped_bar(
    x0: float, x1: float, cy: float, h: float = BAR, tip_len: float = 82.0
) -> Polygon:
    """Horizontal bar terminating on the right in a forged diamond spearhead."""
    hh = 0.5 * h
    flare = 22.0
    xs = x1 - tip_len
    return P([
        (x0, cy + hh),
        (xs - 10.0, cy + hh),
        (xs + 6.0, cy + hh + flare),
        (x1, cy),
        (xs + 6.0, cy - hh - flare),
        (xs - 10.0, cy - hh),
        (x0, cy - hh),
    ])


def emerald_octagon(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    bx: float = 128.0,
    by: float = 136.0,
    bow_l: float = 9.0,
    bow_r: float = 9.0,
    peak_top: float = 12.0,
    peak_bot: float = 12.0,
    flat_left: bool = False,
    flat_right: bool = False,
) -> Polygon:
    """Sharp emerald-cut crystal silhouette with planar corner bevels and peaked crown/chin."""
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
        pts.append((x1, y1 - by))
        flank_h = h - 2.0 * by
        if flank_h > 40.0 and bow_r != 0.0:
            pts.append((x1 + bow_r, cy))
        pts.append((x1, y0 + by))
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
        pts.append((x0, y0 + by))
        flank_h = h - 2.0 * by
        if flank_h > 40.0 and bow_l != 0.0:
            pts.append((x0 - bow_l, cy))
        pts.append((x0, y1 - by))

    return P(pts)


def emerald_counter(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    bx_frac: float = 0.34,
    by_frac: float = 0.24,
    bow: float = 5.0,
    peak: float = 9.0,
    flat_left: bool = False,
) -> Polygon:
    """Vertical emerald-cut diamond counter for bowls and ovals."""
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
    """Faceted lapidary stroke ribbon from spine nodes and widths with angled chisel caps."""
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
    spur_h: float = 54.0,
) -> Polygon:
    """Slanted tapered crystal leg with sharp chiseled wedge spurs."""
    ht = 0.5 * w_top
    hb = 0.5 * w_bot
    h = y_top - y_bot
    sh = min(spur_h, 0.35 * h)
    toe_h = 13.0
    toe_ch = 3.0

    def cx_at(y: float) -> float:
        t = (y - y_bot) / h
        return x_bot + t * (x_top - x_bot)

    def hw_at(y: float) -> float:
        t = (y - y_bot) / h
        return hb + t * (ht - hb)

    pts: List[Tuple[float, float]] = []
    pts.append((x_top - ht - (top_spur_l - toe_ch if top_spur_l > 0 else 0.0), y_top))
    pts.append((x_top + ht + (top_spur_r - toe_ch if top_spur_r > 0 else 0.0), y_top))
    if top_spur_r > 0:
        pts.append((x_top + ht + top_spur_r, y_top - toe_ch))
        pts.append((x_top + ht + top_spur_r, y_top - toe_h))
        pts.append((cx_at(y_top - sh) + hw_at(y_top - sh), y_top - sh))

    if bot_spur_r > 0:
        pts.append((cx_at(y_bot + sh) + hw_at(y_bot + sh), y_bot + sh))
        pts.append((cx_at(y_bot + 0.46 * sh) + hw_at(y_bot + 0.46 * sh) + 0.25 * bot_spur_r, y_bot + 0.46 * sh))
        pts.append((x_bot + hb + bot_spur_r, y_bot + toe_h))
        pts.append((x_bot + hb + bot_spur_r, y_bot + toe_ch))
        pts.append((x_bot + hb + bot_spur_r - toe_ch, y_bot))
    else:
        pts.append((x_bot + hb, y_bot))

    if bot_spur_l > 0:
        pts.append((x_bot - hb - bot_spur_l + toe_ch, y_bot))
        pts.append((x_bot - hb - bot_spur_l, y_bot + toe_ch))
        pts.append((x_bot - hb - bot_spur_l, y_bot + toe_h))
        pts.append((cx_at(y_bot + 0.46 * sh) - hw_at(y_bot + 0.46 * sh) - 0.25 * bot_spur_l, y_bot + 0.46 * sh))
        pts.append((cx_at(y_bot + sh) - hw_at(y_bot + sh), y_bot + sh))
    else:
        pts.append((x_bot - hb, y_bot))

    if top_spur_l > 0:
        pts.append((cx_at(y_top - sh) - hw_at(y_top - sh), y_top - sh))
        pts.append((x_top - ht - top_spur_l, y_top - toe_h))
        pts.append((x_top - ht - top_spur_l, y_top - toe_ch))

    return P(pts)


def spire_cap_triangle(cx: float, y_base: float, y_peak: float, half_w: float) -> Polygon:
    """Crystal-spire apex triangle."""
    return P([(cx - half_w, y_base), (cx, y_peak), (cx + half_w, y_base)])


def glyph_0() -> Polygon | MultiPolygon:
    """0 (adv 660): Tall sharp emerald-cut octagon with open luminous counter."""
    outer = emerald_octagon(
        42, 618, 0, CAP,
        bx=128, by=138, bow_l=9, bow_r=9, peak_top=OVER, peak_bot=OVER,
    )
    inner = emerald_counter(
        226, 434, 122, CAP - 122,
        bx_frac=0.33, by_frac=0.22, bow=5, peak=10,
    )
    return D(outer, inner)


def glyph_1() -> Polygon | MultiPolygon:
    """1 (adv 470): Crystal-spire peak, chiseled 34-deg nose-flag, waisted stem, pedestal foot."""
    cx = 248.0
    stem = tapered_stem(
        cx, 24, 610, w=STEM, waist_total=8.0,
        top_l=0, top_r=0, bot_l=0, bot_r=0,
    )
    crown_and_flag = P([
        (268, 712),
        (342, 610),
        (342, 526),
        (154, 526),
        (154, 548),
        (94, 502),
        (50, 532),
        (48, 582),
        (176, 658),
    ])
    foot = pedestal_foot(cx, 0.0, stem_w=STEM, extend=52.0, base_h=26.0, bevel_h=56.0)
    return U(stem, crown_and_flag, foot)


def glyph_2() -> Polygon | MultiPolygon:
    """2 (adv 640): Emerald-arched crest, sweeping bold diagonal, sculpted base and spur."""
    arch_outer = emerald_octagon(
        56, 584, 336, CAP,
        bx=124, by=120, bow_l=8, bow_r=9, peak_top=OVER, peak_bot=0,
    )
    arch_inner = emerald_counter(
        234, 404, 392, CAP - 122,
        bx_frac=0.35, by_frac=0.34, bow=4, peak=8,
    )
    arch_cut = P([
        (16, 488),
        (280, 488),
        (366, 412),
        (366, 290),
        (16, 290),
    ])
    arch_left_cut = P([(16, 536), (206, 486), (206, 290), (16, 290)])
    upper_arch = D(arch_outer, arch_inner, arch_cut, arch_left_cut)

    diag = P([
        (590, 482),
        (582, 402),
        (508, 314),
        (246, 124),
        (54, 124),
        (54, 152),
        (382, 406),
        (410, 482),
    ])
    base_bar = beveled_bar(54, 566, 0, BAR, waist=0.0, chamfer_bl=10, chamfer_br=14)
    right_spur = pendant_ear(
        588, BAR, 0, side="right", direction="up", drop=58.0, ear_w=90.0
    )
    return U(upper_arch, diag, base_bar, right_spur)


def glyph_3() -> Polygon | MultiPolygon:
    """3 (adv 635): Twin stacked emerald bowls with crisp diamond waist."""
    up_outer = emerald_octagon(
        72, 546, 348, CAP,
        bx=108, by=104, bow_l=7, bow_r=9, peak_top=OVER, peak_bot=0,
    )
    up_inner = emerald_counter(
        228, 374, 424, CAP - 118,
        bx_frac=0.36, by_frac=0.34, bow=4, peak=8,
    )
    lo_outer = emerald_octagon(
        54, 584, 0, 402,
        bx=118, by=114, bow_l=8, bow_r=9, peak_top=0, peak_bot=OVER,
    )
    lo_inner = emerald_counter(
        214, 402, 120, 322,
        bx_frac=0.36, by_frac=0.32, bow=5, peak=8,
    )

    cut_upper_left = P([
        (16, 508),
        (268, 476),
        (268, 412),
        (190, 375),
        (16, 375),
    ])
    cut_lower_left = P([
        (16, 375),
        (190, 375),
        (268, 332),
        (268, 212),
        (16, 168),
    ])
    notch_r = P([(496, 376), (642, 446), (642, 306)])

    waist_bar = P([
        (190, 375),
        (260, 426),
        (460, 422),
        (460, 328),
        (260, 324),
    ])
    body = D(U(up_outer, lo_outer), up_inner, lo_inner, cut_upper_left, cut_lower_left, notch_r)
    return U(body, D(waist_bar, notch_r))


def glyph_4() -> Polygon | MultiPolygon:
    """4 (adv 660): Closed crystal-spire triangle, bold diagonal, heavy crossbar, pedestal foot."""
    stem_cx = 448.0
    stem = tapered_stem(
        stem_cx, 0, 628, w=STEM, waist_total=8.0,
        top_l=0, top_r=0, bot_l=0, bot_r=0,
    )
    foot = pedestal_foot(stem_cx, 0.0, stem_w=STEM, extend=44.0, base_h=26.0, bevel_h=52.0)
    spire = P([
        (434, 712),
        (542, 624),
        (542, 540),
        (354, 540),
        (354, 646),
    ])
    diag = P([
        (434, 712),
        (456, 588),
        (222, 340),
        (46, 250),
        (46, 302),
        (356, 676),
    ])
    crossbar = P([
        (46, 302),
        (114, 340),
        (596, 340),
        (618, 308),
        (618, 248),
        (590, 216),
        (64, 216),
        (46, 250),
    ])
    return U(stem, foot, spire, diag, crossbar)


def glyph_5() -> Polygon | MultiPolygon:
    """5 (adv 635): Angled crystal roof with right crest, tapered left stem, emerald belly."""
    roof = P([
        (106, 700),
        (462, 700),
        (556, 722),
        (574, 692),
        (550, 602),
        (502, 576),
        (140, 576),
        (96, 678),
    ])
    left_stem = P([
        (106, 700),
        (274, 628),
        (262, 396),
        (94, 372),
        (96, 678),
    ])
    belly_outer = emerald_octagon(
        56, 584, 0, 440,
        bx=118, by=114, bow_l=8, bow_r=9, peak_top=10, peak_bot=OVER,
    )
    belly_inner = emerald_counter(
        220, 404, 120, 326,
        bx_frac=0.35, by_frac=0.30, bow=5, peak=8,
    )
    cut_left = P([
        (16, 384),
        (262, 354),
        (262, 206),
        (16, 162),
    ])
    belly = D(belly_outer, belly_inner, cut_left)
    return U(roof, left_stem, belly)


def glyph_6() -> Polygon | MultiPolygon:
    """6 (adv 660): Emerald bowl with open diamond counter and sweeping emerald spine."""
    full_outer = emerald_octagon(
        48, 612, 0, CAP,
        bx=128, by=136, bow_l=9, bow_r=9, peak_top=OVER, peak_bot=OVER,
    )
    cut_upper_right = P([
        (552, 722),
        (466, 572),
        (376, 540),
        (308, 380),
        (308, 220),
        (660, 220),
        (660, 722),
    ])
    bowl_outer = emerald_octagon(
        64, 612, 0, 442,
        bx=122, by=116, bow_l=0, bow_r=9, peak_top=10, peak_bot=OVER,
    )
    upper_void = emerald_counter(
        232, 498, 422, CAP - 120,
        bx_frac=0.34, by_frac=0.30, bow=5, peak=8,
    )
    bowl_inner = emerald_counter(
        232, 424, 120, 326,
        bx_frac=0.35, by_frac=0.28, bow=5, peak=9,
    )
    shell = D(full_outer, cut_upper_right, upper_void)
    return D(U(shell, bowl_outer), bowl_inner)


def glyph_9() -> Polygon | MultiPolygon:
    """9 (adv 660): Exact 180-deg twin of 6 around (330, 350)."""
    return shp_rotate(glyph_6(), 180.0, origin=(330.0, 350.0))


def glyph_7() -> Polygon | MultiPolygon:
    """7 (adv 620): Crowned top bar, left pendant ear, curved-tapered bold diagonal."""
    top_bar = beveled_bar(58, 568, CAP - BAR, CAP, waist=0.0, crown=10.0, chamfer_tl=14, chamfer_tr=14)
    left_beak = pendant_ear(
        46, CAP, CAP - BAR, side="left", direction="down", drop=90.0, ear_w=92.0
    )
    diag_raw = stroke_ribbon(
        spine=[
            (536, 668),
            (480, 552),
            (384, 392),
            (300, 230),
            (246, 74),
            (238, 0),
        ],
        widths=[166, 170, 174, 178, 184, 188],
        start_skew=0.0,
        end_skew=0.0,
    )
    clip_box = P([(0, 0), (570, 0), (570, CAP - 14), (554, CAP), (0, CAP)])
    diag = I(diag_raw, clip_box)
    foot = pedestal_foot(238.0, 0.0, stem_w=188.0, extend=34.0, base_h=24.0, bevel_h=46.0)
    return U(top_bar, left_beak, diag, foot)


def glyph_8() -> Polygon | MultiPolygon:
    """8 (adv 660): Twin stacked emerald bowls with pinched diamond waist."""
    up_outer = emerald_octagon(
        76, 584, 352, CAP,
        bx=108, by=102, bow_l=8, bow_r=8, peak_top=OVER, peak_bot=0,
    )
    lo_outer = emerald_octagon(
        48, 612, 0, 394,
        bx=120, by=112, bow_l=9, bow_r=9, peak_top=0, peak_bot=OVER,
    )
    notch_l = P([(148, 370), (16, 442), (16, 298)])
    notch_r = P([(512, 370), (644, 442), (644, 298)])
    body = D(U(up_outer, lo_outer), notch_l, notch_r)

    up_counter = emerald_counter(
        246, 414, 434, 582,
        bx_frac=0.36, by_frac=0.32, bow=5, peak=8,
    )
    lo_counter = emerald_counter(
        228, 432, 118, 314,
        bx_frac=0.36, by_frac=0.30, bow=5, peak=9,
    )
    return D(body, up_counter, lo_counter)


def glyph_A() -> Polygon | MultiPolygon:
    """A (adv 720): Crystal-spire apex, bold splayed legs, beveled crossbar."""
    left_leg = slant_leg(344, 662, 134, 0, 142, 178, bot_spur_l=28, bot_spur_r=22)
    right_leg = slant_leg(376, 662, 586, 0, 142, 184, bot_spur_l=22, bot_spur_r=28)
    spire = spire_cap_triangle(360, 542, 712, 114)
    crossbar = beveled_bar(176, 544, 190, 310, waist=2.0)
    return U(left_leg, right_leg, spire, crossbar)


def glyph_B() -> Polygon | MultiPolygon:
    """B (adv 675): Waisted spine and twin stacked emerald bowls."""
    spine = tapered_stem(166, 0, CAP, w=STEM, waist_total=8.0, top_l=26, top_r=0, bot_l=26, bot_r=0)
    up_outer = emerald_octagon(
        166, 580, 344, CAP,
        bx=110, by=102, bow_l=0, bow_r=8, peak_top=4, peak_bot=0, flat_left=True,
    )
    lo_outer = emerald_octagon(
        166, 620, 0, 398,
        bx=120, by=112, bow_l=0, bow_r=9, peak_top=0, peak_bot=4, flat_left=True,
    )
    notch_r = P([(514, 372), (660, 442), (660, 302)])
    body = D(U(spine, up_outer, lo_outer), notch_r)

    up_hole = emerald_counter(256, 406, 428, 582, bx_frac=0.34, by_frac=0.30, bow=4, peak=6, flat_left=True)
    lo_hole = emerald_counter(256, 438, 120, 318, bx_frac=0.34, by_frac=0.30, bow=4, peak=6, flat_left=True)
    return D(body, up_hole, lo_hole)


def glyph_C() -> Polygon | MultiPolygon:
    """C (adv 670): Open emerald-cut oval with 36-deg chiseled terminals."""
    outer = emerald_octagon(
        46, 624, 0, CAP,
        bx=132, by=140, bow_l=9, bow_r=8, peak_top=OVER, peak_bot=OVER,
    )
    inner = emerald_counter(
        230, 482, 122, CAP - 122,
        bx_frac=0.34, by_frac=0.22, bow=5, peak=8,
    )
    mouth = P([
        (372, 470),
        (680, 562),
        (680, 138),
        (372, 230),
    ])
    return D(outer, inner, mouth)


def glyph_D() -> Polygon | MultiPolygon:
    """D (adv 700): Waisted spine and broad emerald-cut right arch."""
    spine = tapered_stem(166, 0, CAP, w=STEM, waist_total=8.0, top_l=26, top_r=0, bot_l=26, bot_r=0)
    arch = emerald_octagon(
        166, 646, 0, CAP,
        bx=142, by=146, bow_l=0, bow_r=9, peak_top=4, peak_bot=4, flat_left=True,
    )
    hole = emerald_counter(
        260, 464, 122, CAP - 122,
        bx_frac=0.34, by_frac=0.22, bow=5, peak=8, flat_left=True,
    )
    return D(U(spine, arch), hole)


def glyph_E() -> Polygon | MultiPolygon:
    """E (adv 630): Waisted spine, wing-spur top/bottom bars, diamond spearhead center bar."""
    spine = tapered_stem(168, 0, CAP, w=STEM, waist_total=8.0, top_l=28, top_r=0, bot_l=28, bot_r=0)
    top_bar = beveled_bar(168, 560, CAP - BAR, CAP, waist=0.0, chamfer_tr=14)
    top_ear = pendant_ear(582, CAP, CAP - BAR, side="right", direction="down", drop=84.0, ear_w=92.0)
    bot_bar = beveled_bar(168, 574, 0, BAR, waist=0.0, chamfer_br=14)
    bot_ear = pendant_ear(596, BAR, 0, side="right", direction="up", drop=88.0, ear_w=94.0)
    mid_bar = diamond_tipped_bar(168, 532, 368.0, h=116.0, tip_len=82.0)
    return U(spine, top_bar, top_ear, bot_bar, bot_ear, mid_bar)


def glyph_F() -> Polygon | MultiPolygon:
    """F (adv 580): Matches E without bottom bar, pedestal foot on spine."""
    spine = tapered_stem(168, 24, CAP, w=STEM, waist_total=8.0, top_l=28, top_r=0, bot_l=0, bot_r=0)
    foot = pedestal_foot(168.0, 0.0, stem_w=STEM, extend=46.0, base_h=26.0, bevel_h=50.0)
    top_bar = beveled_bar(168, 526, CAP - BAR, CAP, waist=0.0, chamfer_tr=14)
    top_ear = pendant_ear(548, CAP, CAP - BAR, side="right", direction="down", drop=86.0, ear_w=92.0)
    mid_bar = diamond_tipped_bar(168, 498, 364.0, h=116.0, tip_len=78.0)
    return U(spine, foot, top_bar, top_ear, mid_bar)


def glyph_G() -> Polygon | MultiPolygon:
    """G (adv 700): Open emerald-cut oval with sculpted inner jewel shelf."""
    outer = emerald_octagon(
        46, 646, 0, CAP,
        bx=134, by=142, bow_l=9, bow_r=9, peak_top=OVER, peak_bot=OVER,
    )
    inner = emerald_counter(
        230, 464, 122, CAP - 122,
        bx_frac=0.34, by_frac=0.22, bow=5, peak=8,
    )
    mouth = P([
        (382, 470),
        (710, 562),
        (710, 330),
        (382, 330),
    ])
    ring = D(outer, inner, mouth)
    shelf = P([
        (344, 332),
        (400, 392),
        (648, 392),
        (660, 364),
        (646, 272),
        (400, 272),
    ])
    return U(ring, shelf)


def glyph_H() -> Polygon | MultiPolygon:
    """H (adv 720): Twin waisted columns and beveled crossbar."""
    left = tapered_stem(166, 0, CAP, w=STEM, waist_total=8.0, top_l=26, top_r=26, bot_l=26, bot_r=26)
    right = tapered_stem(554, 0, CAP, w=STEM, waist_total=8.0, top_l=26, top_r=26, bot_l=26, bot_r=26)
    bar = beveled_bar(166, 554, 304, 304 + BAR, waist=2.0)
    return U(left, right, bar)


def glyph_I() -> Polygon | MultiPolygon:
    """I (adv 390): Waisted crystal obelisk with symmetrical crown and pedestal foot."""
    cx = 195.0
    stem = tapered_stem(cx, 26, CAP - 26, w=STEM, waist_total=8.0, top_l=0, top_r=0, bot_l=0, bot_r=0)
    top_cap = pedestal_cap(cx, CAP, stem_w=STEM, extend=52.0, top_h=26.0, bevel_h=54.0, peak=8.0)
    bot_foot = pedestal_foot(cx, 0.0, stem_w=STEM, extend=52.0, base_h=26.0, bevel_h=56.0)
    return U(stem, top_cap, bot_foot)


def glyph_J() -> Polygon | MultiPolygon:
    """J (adv 540): Waisted right stem with crown cap sweeping into emerald hook."""
    stem_cx = 376.0
    stem = tapered_stem(stem_cx, 180, CAP - 26, w=STEM, waist_total=8.0, top_l=0, top_r=0, bot_l=0, bot_r=0)
    top_cap = pedestal_cap(stem_cx, CAP, stem_w=STEM, extend=48.0, top_h=26.0, bevel_h=54.0, peak=8.0)
    hook = stroke_ribbon(
        spine=[
            (376, 236),
            (362, 134),
            (290, 58),
            (184, 48),
            (106, 108),
            (80, 182),
        ],
        widths=[188, 174, 144, 128, 124, 118],
        start_skew=0.0,
        end_skew=0.45,
    )
    return U(stem, top_cap, hook)


def glyph_K() -> Polygon | MultiPolygon:
    """K (adv 705): Waisted spine, faceted upper arm, kicking lower leg."""
    spine = tapered_stem(166, 0, CAP, w=STEM, waist_total=8.0, top_l=26, top_r=26, bot_l=26, bot_r=26)
    upper_arm = slant_leg(548, CAP, 244, 336, 158, 138, top_spur_l=18, top_spur_r=28)
    lower_leg = slant_leg(294, 404, 566, 0, 154, 184, bot_spur_l=18, bot_spur_r=28)
    return U(spine, upper_arm, lower_leg)


def glyph_L() -> Polygon | MultiPolygon:
    """L (adv 580): Waisted spine and baseline bar with rising right wing-ear."""
    spine = tapered_stem(168, 0, CAP, w=STEM, waist_total=8.0, top_l=28, top_r=28, bot_l=28, bot_r=0)
    base_bar = beveled_bar(168, 526, 0, BAR, waist=0.0, chamfer_br=14)
    ear = pendant_ear(548, BAR, 0, side="right", direction="up", drop=94.0, ear_w=94.0)
    return U(spine, base_bar, ear)


def glyph_M() -> Polygon | MultiPolygon:
    """M (adv 910): Splayed outer stems, twin spire peaks, deep central crystal V."""
    left_stem = slant_leg(176, 646, 134, 0, 178, 186, bot_spur_l=28, bot_spur_r=24)
    right_stem = slant_leg(734, 646, 776, 0, 178, 186, bot_spur_l=24, bot_spur_r=28)

    left_spire = P([(86, 642), (176, 712), (266, 642), (266, 548), (86, 548)])
    right_spire = P([(644, 642), (734, 712), (824, 642), (824, 548), (644, 548)])

    v_left = P([
        (176, 712),
        (286, 628),
        (492, 206),
        (455, 136),
        (402, 210),
        (164, 632),
    ])
    v_right = P([
        (734, 712),
        (746, 632),
        (506, 206),
        (455, 136),
        (422, 214),
        (626, 628),
    ])
    return U(left_stem, right_stem, left_spire, right_spire, v_left, v_right)


def glyph_N() -> Polygon | MultiPolygon:
    """N (adv 725): Twin waisted stems, opposed crystal spires, bold faceted diagonal."""
    left = tapered_stem(166, 0, 644, w=STEM - 4, waist_total=8.0, top_l=0, top_r=0, bot_l=28, bot_r=28)
    right = tapered_stem(559, 56, CAP, w=STEM - 4, waist_total=8.0, top_l=28, top_r=28, bot_l=0, bot_r=0)
    top_spire = P([(74, 640), (176, 712), (260, 640), (260, 548), (74, 548)])
    bot_spire = P([(465, 60), (549, -12), (651, 60), (651, 152), (465, 152)])
    diag = P([
        (176, 712),
        (268, 638),
        (582, 126),
        (549, -12),
        (458, 62),
        (144, 574),
    ])
    return U(left, right, top_spire, bot_spire, diag)


def glyph_O() -> Polygon | MultiPolygon:
    """O (adv 740): Grand emerald-cut jewel oval with wide diamond counter."""
    outer = emerald_octagon(
        46, 694, 0, CAP,
        bx=140, by=146, bow_l=10, bow_r=10, peak_top=OVER, peak_bot=OVER,
    )
    inner = emerald_counter(
        230, 510, 122, CAP - 122,
        bx_frac=0.34, by_frac=0.22, bow=5, peak=10,
    )
    return D(outer, inner)


def glyph_P() -> Polygon | MultiPolygon:
    """P (adv 640): Waisted spine with pedestal foot and upper emerald bowl."""
    spine = tapered_stem(168, 24, CAP, w=STEM, waist_total=8.0, top_l=28, top_r=0, bot_l=0, bot_r=0)
    foot = pedestal_foot(168.0, 0.0, stem_w=STEM, extend=46.0, base_h=26.0, bevel_h=50.0)
    bowl = emerald_octagon(
        168, 594, 290, CAP,
        bx=120, by=112, bow_l=0, bow_r=9, peak_top=4, peak_bot=4, flat_left=True,
    )
    hole = emerald_counter(
        262, 412, 408, CAP - 118,
        bx_frac=0.35, by_frac=0.30, bow=4, peak=6, flat_left=True,
    )
    return D(U(spine, foot, bowl), hole)


def glyph_Q() -> Polygon | MultiPolygon:
    """Q (adv 740): O with bold diamond crystal tail."""
    o_ring = glyph_O()
    tail = P([
        (382, 198),
        (484, 210),
        (634, 26),
        (716, -72),
        (638, -104),
        (542, -52),
        (388, 114),
    ])
    return U(o_ring, tail)


def glyph_R() -> Polygon | MultiPolygon:
    """R (adv 700): P bowl with kicking tapered crystal leg."""
    spine = tapered_stem(168, 0, CAP, w=STEM, waist_total=8.0, top_l=28, top_r=0, bot_l=28, bot_r=28)
    bowl = emerald_octagon(
        168, 588, 300, CAP,
        bx=120, by=112, bow_l=0, bow_r=9, peak_top=4, peak_bot=4, flat_left=True,
    )
    hole = emerald_counter(
        262, 408, 416, CAP - 118,
        bx_frac=0.35, by_frac=0.30, bow=4, peak=6, flat_left=True,
    )
    p_part = D(U(spine, bowl), hole)
    leg = slant_leg(384, 364, 560, 0, 168, 184, bot_spur_l=16, bot_spur_r=28)
    return U(p_part, leg)


def glyph_S() -> Polygon | MultiPolygon:
    """S (adv 620): Emerald jewel S-curve with bold central diagonal and 36-deg terminals."""
    return stroke_ribbon(
        spine=[
            (516, 566),
            (464, 616),
            (390, 642),
            (310, 648),
            (222, 634),
            (158, 588),
            (140, 520),
            (172, 450),
            (250, 402),
            (352, 356),
            (448, 304),
            (498, 224),
            (488, 136),
            (420, 72),
            (310, 52),
            (202, 66),
            (130, 104),
            (92, 148),
        ],
        widths=[120, 122, 124, 128, 142, 166, 178, 170, 158, 158, 168, 184, 176, 150, 128, 124, 122, 120],
        start_skew=-0.48,
        end_skew=0.48,
    )


def glyph_T() -> Polygon | MultiPolygon:
    """T (adv 660): Crowned roof with twin diamond-cut drooping ears and pedestal foot."""
    cx = 330.0
    stem = tapered_stem(cx, 24, CAP - BAR + 14, w=STEM + 2, waist_total=8.0, top_l=0, top_r=0, bot_l=0, bot_r=0)
    foot = pedestal_foot(cx, 0.0, stem_w=STEM + 2, extend=54.0, base_h=26.0, bevel_h=56.0)
    roof = beveled_bar(48, 612, CAP - BAR, CAP, waist=0.0, crown=10.0, chamfer_tl=14, chamfer_tr=14)
    left_ear = pendant_ear(34, CAP, CAP - BAR, side="left", direction="down", drop=98.0, ear_w=96.0)
    right_ear = pendant_ear(626, CAP, CAP - BAR, side="right", direction="down", drop=98.0, ear_w=96.0)
    return U(stem, foot, roof, left_ear, right_ear)


def glyph_U() -> Polygon | MultiPolygon:
    """U (adv 710): Twin waisted columns meeting in a deep emerald bottom cradle."""
    left = tapered_stem(164, 230, CAP, w=STEM, waist_total=8.0, top_l=26, top_r=26, bot_l=0, bot_r=0)
    right = tapered_stem(546, 230, CAP, w=STEM, waist_total=8.0, top_l=26, top_r=26, bot_l=0, bot_r=0)
    cradle_outer = emerald_octagon(
        70, 640, 0, 420,
        bx=134, by=138, bow_l=5, bow_r=5, peak_top=0, peak_bot=OVER,
    )
    cradle_inner = emerald_counter(
        258, 452, 122, 480,
        bx_frac=0.36, by_frac=0.30, bow=4, peak=8,
    )
    cradle = D(cradle_outer, cradle_inner)
    trim = P([(0, 260), (740, 260), (740, 500), (0, 500)])
    return U(left, right, D(cradle, trim))


def glyph_V() -> Polygon | MultiPolygon:
    """V (adv 700): Inverted crystal-spire V peaking at -12."""
    left_leg = slant_leg(132, CAP, 336, 40, 182, 140, top_spur_l=28, top_spur_r=20)
    right_leg = slant_leg(568, CAP, 364, 40, 162, 138, top_spur_l=20, top_spur_r=28)
    spire = P([(248, 162), (350, -12), (452, 162)])
    return U(left_leg, right_leg, spire)


def glyph_W() -> Polygon | MultiPolygon:
    """W (adv 1000): Twin crystal-spire valleys and rising central spire peak."""
    l_out = slant_leg(130, CAP, 274, 44, 178, 136, top_spur_l=28, top_spur_r=18)
    l_in = slant_leg(490, 560, 310, 44, 134, 132)
    r_in = slant_leg(510, 560, 690, 44, 152, 132)
    r_out = slant_leg(870, CAP, 726, 44, 164, 136, top_spur_l=18, top_spur_r=28)
    v1 = P([(206, 154), (292, -12), (380, 154)])
    v2 = P([(620, 154), (708, -12), (794, 154)])
    mid_spire = P([(416, 504), (500, 646), (584, 504)])
    return U(l_out, l_in, r_in, r_out, v1, v2, mid_spire)


def glyph_X() -> Polygon | MultiPolygon:
    """X (adv 685): Crossing faceted crystal diagonals."""
    d1 = slant_leg(144, CAP, 541, 0, 180, 182, top_spur_l=26, top_spur_r=20, bot_spur_l=20, bot_spur_r=26)
    d2 = slant_leg(541, CAP, 144, 0, 146, 148, top_spur_l=20, top_spur_r=26, bot_spur_l=26, bot_spur_r=20)
    return U(d1, d2)


def glyph_Y() -> Polygon | MultiPolygon:
    """Y (adv 685): Upper crystal V joining waisted column and pedestal foot."""
    cx = 342.5
    stem = tapered_stem(cx, 24, 350, w=STEM, waist_total=6.0, top_l=0, top_r=0, bot_l=0, bot_r=0)
    foot = pedestal_foot(cx, 0.0, stem_w=STEM, extend=52.0, base_h=26.0, bevel_h=54.0)
    l_arm = slant_leg(134, CAP, 328, 306, 180, 154, top_spur_l=28, top_spur_r=20)
    r_arm = slant_leg(551, CAP, 357, 306, 150, 144, top_spur_l=20, top_spur_r=28)
    return U(stem, foot, l_arm, r_arm)


def glyph_Z() -> Polygon | MultiPolygon:
    """Z (adv 630): Beveled bars, crystal ears, bold sweeping diagonal."""
    top_bar = beveled_bar(66, 568, CAP - BAR, CAP, waist=0.0, chamfer_tl=14, chamfer_tr=12)
    l_ear = pendant_ear(52, CAP, CAP - BAR, side="left", direction="down", drop=84.0, ear_w=88.0)
    bot_bar = beveled_bar(62, 560, 0, BAR, waist=0.0, chamfer_bl=12, chamfer_br=14)
    r_ear = pendant_ear(576, BAR, 0, side="right", direction="up", drop=88.0, ear_w=90.0)
    diag = P([
        (410, CAP - BAR + 12),
        (570, CAP - 14),
        (570, CAP - 108),
        (222, BAR - 12),
        (60, 14),
        (60, 108),
    ])
    return U(top_bar, l_ear, bot_bar, r_ear, diag)


def glyph_a() -> Polygon | MultiPolygon:
    """a (adv 570): Double-story lowercase a with emerald belly and arching crown."""
    arch = stroke_ribbon(
        spine=[
            (108, 404),
            (172, 444),
            (250, 456),
            (332, 454),
            (408, 424),
            (436, 366),
            (436, 300),
        ],
        widths=[108, 110, 112, 114, 138, 162, 170],
        start_skew=-0.42,
        end_skew=0.0,
    )
    stem = tapered_stem(436, 0, 336, w=LC_STEM, waist_total=5.0, top_l=0, top_r=0, bot_l=0, bot_r=24, spur_h=46)
    belly_outer = emerald_octagon(
        48, 464, 0, 322,
        bx=96, by=90, bow_l=8, bow_r=0, peak_top=4, peak_bot=10, flat_right=True,
    )
    belly_inner = emerald_counter(
        204, 356, 98, 222,
        bx_frac=0.35, by_frac=0.32, bow=4, peak=6,
    )
    belly = D(belly_outer, belly_inner)
    return U(arch, stem, belly)


def glyph_b() -> Polygon | MultiPolygon:
    """b (adv 600): Ascender stem and emerald-cut lowercase bowl."""
    stem = tapered_stem(156, 0, CAP + 10, w=LC_STEM, waist_total=6.0, top_l=26, top_r=0, bot_l=24, bot_r=0, spur_h=52)
    bowl = emerald_octagon(
        156, 550, 0, XH,
        bx=110, by=108, bow_l=0, bow_r=8, peak_top=10, peak_bot=10, flat_left=True,
    )
    hole = emerald_counter(242, 386, 110, XH - 110, bx_frac=0.34, by_frac=0.28, bow=4, peak=8, flat_left=True)
    return D(U(stem, bowl), hole)


def glyph_c() -> Polygon | MultiPolygon:
    """c (adv 540): Open emerald-cut lowercase c with 36-deg chiseled terminals."""
    outer = emerald_octagon(
        46, 498, 0, XH,
        bx=112, by=110, bow_l=8, bow_r=7, peak_top=10, peak_bot=10,
    )
    inner = emerald_counter(210, 388, 110, XH - 110, bx_frac=0.35, by_frac=0.28, bow=4, peak=8)
    mouth = P([(294, 336), (554, 410), (554, 90), (294, 164)])
    return D(outer, inner, mouth)


def glyph_d() -> Polygon | MultiPolygon:
    """d (adv 600): Emerald bowl and ascender stem."""
    stem = tapered_stem(444, 0, CAP + 10, w=LC_STEM, waist_total=6.0, top_l=26, top_r=0, bot_l=0, bot_r=26, spur_h=52)
    bowl = emerald_octagon(
        50, 444, 0, XH,
        bx=110, by=108, bow_l=8, bow_r=0, peak_top=10, peak_bot=10, flat_right=True,
    )
    hole = emerald_counter(214, 358, 110, XH - 110, bx_frac=0.34, by_frac=0.28, bow=4, peak=8)
    return D(U(stem, bowl), hole)


def glyph_e() -> Polygon | MultiPolygon:
    """e (adv 575): Emerald-cut lowercase e with crisp beveled crossbar."""
    outer = emerald_octagon(
        46, 528, 0, XH,
        bx=112, by=110, bow_l=8, bow_r=8, peak_top=10, peak_bot=10,
    )
    inner = emerald_counter(208, 372, 108, XH - 108, bx_frac=0.34, by_frac=0.28, bow=4, peak=8)
    mouth = P([(306, 232), (566, 232), (566, 110), (306, 146)])
    ring = D(outer, inner, mouth)
    bar = beveled_bar(154, 528, 228, 324, waist=1.5)
    return U(ring, bar)


def glyph_f() -> Polygon | MultiPolygon:
    """f (adv 420): Arching crystal hook ascender and beveled crossbar."""
    stem = tapered_stem(210, 22, 520, w=LC_STEM, waist_total=6.0, top_l=0, top_r=0, bot_l=0, bot_r=0)
    foot = pedestal_foot(210.0, 0.0, stem_w=LC_STEM, extend=42.0, base_h=24.0, bevel_h=46.0)
    hook = stroke_ribbon(
        spine=[
            (210, 492),
            (220, 590),
            (274, 646),
            (340, 654),
            (390, 642),
        ],
        widths=[170, 158, 128, 118, 114],
        start_skew=0.0,
        end_skew=-0.42,
    )
    bar = beveled_bar(50, 386, XH - LC_BAR, XH, waist=1.5, chamfer_tl=10, chamfer_tr=10, chamfer_bl=10, chamfer_br=10)
    return U(stem, foot, hook, bar)


def glyph_g() -> Polygon | MultiPolygon:
    """g (adv 595): Emerald lowercase bowl and faceted descender hook."""
    stem = tapered_stem(442, -32, XH, w=LC_STEM, waist_total=5.0, top_l=0, top_r=24, bot_l=0, bot_r=0, spur_h=46)
    bowl = emerald_octagon(
        48, 442, 24, XH,
        bx=108, by=104, bow_l=8, bow_r=0, peak_top=10, peak_bot=8, flat_right=True,
    )
    hole = emerald_counter(210, 356, 126, XH - 106, bx_frac=0.34, by_frac=0.28, bow=4, peak=6)
    desc = stroke_ribbon(
        spine=[
            (442, 26),
            (422, -74),
            (338, -130),
            (226, -134),
            (110, -100),
        ],
        widths=[170, 154, 124, 116, 112],
        start_skew=0.0,
        end_skew=0.45,
    )
    return U(D(U(stem, bowl), hole), desc)


def glyph_h() -> Polygon | MultiPolygon:
    """h (adv 615): Tall ascender stem and emerald arch into right leg."""
    left = tapered_stem(156, 0, CAP + 10, w=LC_STEM, waist_total=6.0, top_l=26, top_r=0, bot_l=24, bot_r=22, spur_h=52)
    right = tapered_stem(460, 0, 336, w=LC_STEM, waist_total=5.0, top_l=0, top_r=0, bot_l=22, bot_r=24, spur_h=48)
    arch = stroke_ribbon(
        spine=[(180, 356), (252, 434), (348, 454), (434, 412), (460, 318)],
        widths=[116, 114, 116, 146, 170],
        start_skew=0.0, end_skew=0.0,
    )
    return U(left, right, arch)


def glyph_i() -> Polygon | MultiPolygon:
    """i (adv 330): Waisted crystal stem and tall diamond lozenge tittle."""
    cx = 165.0
    stem = tapered_stem(cx, 0, XH, w=LC_STEM, waist_total=5.5, top_l=26, top_r=0, bot_l=28, bot_r=28, spur_h=48, top_bevel_r=12)
    tittle = lozenge_dot(cx, 646.0, w=164.0, h=192.0)
    return U(stem, tittle)


def glyph_j() -> Polygon | MultiPolygon:
    """j (adv 340): Descender crystal hook and tall diamond lozenge tittle."""
    cx = 204.0
    stem = tapered_stem(cx, -24, XH, w=LC_STEM, waist_total=5.5, top_l=26, top_r=0, bot_l=0, bot_r=0, spur_h=48, top_bevel_r=12)
    hook = stroke_ribbon(
        spine=[(cx, 12), (186, -86), (122, -134), (44, -130)],
        widths=[170, 152, 124, 114],
        start_skew=0.0, end_skew=0.45,
    )
    tittle = lozenge_dot(cx, 646.0, w=164.0, h=192.0)
    return U(stem, hook, tittle)


def glyph_k() -> Polygon | MultiPolygon:
    """k (adv 605): Tall ascender spine, faceted upper arm, kicking lower leg."""
    spine = tapered_stem(156, 0, CAP + 10, w=LC_STEM, waist_total=6.0, top_l=26, top_r=0, bot_l=24, bot_r=22, spur_h=52)
    upper = slant_leg(466, XH, 232, 234, 140, 122, top_spur_l=16, top_spur_r=24, spur_h=40)
    lower = slant_leg(272, 294, 488, 0, 136, 166, bot_spur_l=14, bot_spur_r=24, spur_h=44)
    return U(spine, upper, lower)


def glyph_l() -> Polygon | MultiPolygon:
    """l (adv 330): Tall waisted crystal column with crown and pedestal spurs."""
    cx = 165.0
    return tapered_stem(cx, 0, CAP + 10, w=LC_STEM, waist_total=6.5, top_l=28, top_r=0, bot_l=32, bot_r=32, spur_h=54, top_bevel_r=12)


def glyph_m() -> Polygon | MultiPolygon:
    """m (adv 900): Three waisted crystal stems joined by twin emerald arches."""
    s1 = tapered_stem(148, 0, XH, w=LC_STEM - 10, waist_total=5.0, top_l=24, top_r=0, bot_l=24, bot_r=18, spur_h=46)
    s2 = tapered_stem(450, 0, 336, w=LC_STEM - 10, waist_total=5.0, top_l=0, top_r=0, bot_l=18, bot_r=18, spur_h=46)
    s3 = tapered_stem(752, 0, 336, w=LC_STEM - 10, waist_total=5.0, top_l=0, top_r=0, bot_l=18, bot_r=24, spur_h=46)
    a1 = stroke_ribbon(
        spine=[(172, 360), (244, 438), (336, 456), (424, 412), (450, 318)],
        widths=[112, 112, 114, 142, 160],
        start_skew=0.0, end_skew=0.0,
    )
    a2 = stroke_ribbon(
        spine=[(474, 360), (546, 438), (638, 456), (726, 412), (752, 318)],
        widths=[112, 112, 114, 142, 160],
        start_skew=0.0, end_skew=0.0,
    )
    return U(s1, s2, s3, a1, a2)


def glyph_n() -> Polygon | MultiPolygon:
    """n (adv 615): Twin waisted stems and sculpted emerald arch."""
    left = tapered_stem(156, 0, XH, w=LC_STEM, waist_total=5.5, top_l=26, top_r=0, bot_l=24, bot_r=22, spur_h=48)
    right = tapered_stem(460, 0, 336, w=LC_STEM, waist_total=5.5, top_l=0, top_r=0, bot_l=22, bot_r=24, spur_h=48)
    arch = stroke_ribbon(
        spine=[(180, 356), (252, 434), (348, 454), (434, 412), (460, 318)],
        widths=[116, 114, 116, 146, 170],
        start_skew=0.0, end_skew=0.0,
    )
    return U(left, right, arch)


def glyph_o() -> Polygon | MultiPolygon:
    """o (adv 595): Faceted emerald-cut jewel lowercase o."""
    outer = emerald_octagon(
        46, 549, 0, XH,
        bx=112, by=110, bow_l=8, bow_r=8, peak_top=10, peak_bot=10,
    )
    inner = emerald_counter(212, 383, 110, XH - 110, bx_frac=0.36, by_frac=0.28, bow=4, peak=8)
    return D(outer, inner)


def glyph_p() -> Polygon | MultiPolygon:
    """p (adv 600): Descender stem and emerald lowercase bowl."""
    stem = tapered_stem(156, DESC, XH, w=LC_STEM, waist_total=6.0, top_l=26, top_r=0, bot_l=28, bot_r=28, spur_h=50)
    bowl = emerald_octagon(
        156, 550, 0, XH,
        bx=110, by=108, bow_l=0, bow_r=8, peak_top=10, peak_bot=10, flat_left=True,
    )
    hole = emerald_counter(242, 386, 110, XH - 110, bx_frac=0.34, by_frac=0.28, bow=4, peak=8, flat_left=True)
    return D(U(stem, bowl), hole)


def glyph_q() -> Polygon | MultiPolygon:
    """q (adv 600): Emerald lowercase bowl and descender stem."""
    stem = tapered_stem(444, DESC, XH, w=LC_STEM, waist_total=6.0, top_l=0, top_r=24, bot_l=28, bot_r=28, spur_h=50)
    bowl = emerald_octagon(
        50, 444, 0, XH,
        bx=110, by=108, bow_l=8, bow_r=0, peak_top=10, peak_bot=10, flat_right=True,
    )
    hole = emerald_counter(214, 358, 110, XH - 110, bx_frac=0.34, by_frac=0.28, bow=4, peak=8)
    return D(U(stem, bowl), hole)


def glyph_r() -> Polygon | MultiPolygon:
    """r (adv 450): Waisted stem and faceted crystal shoulder crest."""
    stem = tapered_stem(166, 0, XH, w=LC_STEM, waist_total=5.5, top_l=26, top_r=0, bot_l=28, bot_r=28, spur_h=48)
    crest = stroke_ribbon(
        spine=[(190, 352), (260, 436), (344, 454), (416, 430)],
        widths=[118, 116, 116, 112],
        start_skew=0.0, end_skew=-0.45,
    )
    return U(stem, crest)


def glyph_s() -> Polygon | MultiPolygon:
    """s (adv 525): Emerald lowercase s with crisp 36-deg terminals."""
    return stroke_ribbon(
        spine=[
            (428, 404),
            (382, 438),
            (318, 454),
            (256, 456),
            (184, 442),
            (136, 408),
            (126, 362),
            (158, 312),
            (234, 274),
            (318, 236),
            (390, 192),
            (414, 134),
            (392, 80),
            (322, 50),
            (248, 46),
            (166, 60),
            (98, 102),
        ],
        widths=[104, 106, 110, 112, 128, 146, 156, 146, 136, 138, 150, 162, 152, 124, 114, 110, 104],
        start_skew=-0.46,
        end_skew=0.46,
    )


def glyph_t() -> Polygon | MultiPolygon:
    """t (adv 440): Tapered crystal spire stem, beveled crossbar, curved crystal toe."""
    stem = tapered_stem(208, 120, 626, w=LC_STEM, waist_total=5.0, top_l=0, top_r=0, bot_l=0, bot_r=0)
    spire = P([(123, 612), (236, 676), (293, 612), (293, 540), (123, 540)])
    bar = beveled_bar(44, 390, XH - LC_BAR, XH, waist=1.5, chamfer_tl=10, chamfer_tr=10, chamfer_bl=10, chamfer_br=10)
    toe = stroke_ribbon(
        spine=[(208, 154), (222, 82), (292, 52), (384, 64)],
        widths=[170, 152, 118, 108],
        start_skew=0.0, end_skew=0.42,
    )
    return U(stem, spire, bar, toe)


def glyph_u() -> Polygon | MultiPolygon:
    """u (adv 615): Twin waisted stems and deep emerald bottom cradle."""
    left = tapered_stem(156, 160, XH, w=LC_STEM, waist_total=5.0, top_l=26, top_r=0, bot_l=0, bot_r=0, spur_h=46)
    right = tapered_stem(460, 0, XH, w=LC_STEM, waist_total=5.5, top_l=24, top_r=0, bot_l=0, bot_r=26, spur_h=48)
    cradle = stroke_ribbon(
        spine=[(156, 184), (178, 90), (268, 52), (372, 74), (436, 150)],
        widths=[170, 150, 116, 114, 114],
        start_skew=0.0, end_skew=0.0,
    )
    return U(left, right, cradle)


def glyph_v() -> Polygon | MultiPolygon:
    """v (adv 585): Crystal-spire lowercase v peaking at -12."""
    l = slant_leg(118, XH, 280, 36, 160, 120, top_spur_l=24, top_spur_r=16, spur_h=42)
    r = slant_leg(467, XH, 305, 36, 142, 118, top_spur_l=16, top_spur_r=24, spur_h=42)
    tip = P([(206, 134), (292.5, -12), (379, 134)])
    return U(l, r, tip)


def glyph_w() -> Polygon | MultiPolygon:
    """w (adv 845): Twin crystal-spire valleys and rising central peak."""
    l1 = slant_leg(114, XH, 234, 38, 154, 114, top_spur_l=22, top_spur_r=14, spur_h=40)
    l2 = slant_leg(414, 424, 264, 38, 114, 112)
    r1 = slant_leg(432, 424, 582, 38, 132, 112)
    r2 = slant_leg(731, XH, 611, 38, 142, 114, top_spur_l=14, top_spur_r=22, spur_h=40)
    v1 = P([(174, 126), (249, -12), (324, 126)])
    v2 = P([(521, 126), (596, -12), (671, 126)])
    mid = P([(354, 380), (423, 486), (492, 380)])
    return U(l1, l2, r1, r2, v1, v2, mid)


def glyph_x() -> Polygon | MultiPolygon:
    """x (adv 565): Crossing faceted lowercase diagonals."""
    d1 = slant_leg(118, XH, 447, 0, 158, 160, top_spur_l=22, top_spur_r=16, bot_spur_l=16, bot_spur_r=22, spur_h=42)
    d2 = slant_leg(447, XH, 118, 0, 130, 132, top_spur_l=16, top_spur_r=22, bot_spur_l=22, bot_spur_r=16, spur_h=42)
    return U(d1, d2)


def glyph_y() -> Polygon | MultiPolygon:
    """y (adv 585): Faceted v with tapered descender crystal tail."""
    l = slant_leg(118, XH, 278, 32, 160, 124, top_spur_l=24, top_spur_r=16, spur_h=42)
    r = slant_leg(467, XH, 258, -64, 144, 128, top_spur_l=16, top_spur_r=24, spur_h=42)
    tail = stroke_ribbon(
        spine=[(284, -16), (234, -106), (158, -140), (80, -134)],
        widths=[138, 126, 114, 108],
        start_skew=0.0, end_skew=0.42,
    )
    return U(l, r, tail)


def glyph_z() -> Polygon | MultiPolygon:
    """z (adv 520): Beveled bars, sculpted crystal ears, bold diagonal."""
    top_b = beveled_bar(58, 462, XH - LC_BAR, XH, waist=0.0, chamfer_tl=12, chamfer_tr=10)
    l_ear = pendant_ear(46, XH, XH - LC_BAR, side="left", direction="down", drop=60.0, ear_w=70.0)
    bot_b = beveled_bar(54, 458, 0, LC_BAR, waist=0.0, chamfer_bl=10, chamfer_br=12)
    r_ear = pendant_ear(470, LC_BAR, 0, side="right", direction="up", drop=62.0, ear_w=72.0)
    diag = P([
        (320, XH - LC_BAR + 10),
        (462, XH - 12),
        (462, XH - 96),
        (194, LC_BAR - 10),
        (54, 12),
        (54, 96),
    ])
    return U(top_b, l_ear, bot_b, r_ear, diag)


def glyph_period() -> Polygon:
    """'.' (adv 280): Tall 4-point faceted crystal lozenge."""
    return lozenge_dot(140.0, 96.0, w=174.0, h=206.0)


def glyph_comma() -> Polygon | MultiPolygon:
    """',' (adv 280): Crystal lozenge head and tapered crystal tail."""
    head = lozenge_dot(144.0, 98.0, w=172.0, h=204.0)
    tail = P([
        (150, 86),
        (224, 86),
        (198, -34),
        (106, -150),
        (60, -130),
        (132, -20),
    ])
    return U(head, tail)


def glyph_exclam() -> Polygon | MultiPolygon:
    """'!' (adv 310): Tapered crystal obelisk dagger and diamond lozenge dot."""
    cx = 155.0
    dagger = P([
        (cx, 712),
        (cx + 94, 646),
        (cx + 86, 534),
        (cx + 44, 266),
        (cx, 224),
        (cx - 44, 266),
        (cx - 86, 534),
        (cx - 94, 646),
    ])
    dot = lozenge_dot(cx, 96.0, w=174.0, h=206.0)
    return U(dagger, dot)


def glyph_question() -> Polygon | MultiPolygon:
    """'?' (adv 585): Emerald-arched crystal hook and diamond lozenge dot."""
    hook = stroke_ribbon(
        spine=[
            (96, 544),
            (162, 620),
            (288, 648),
            (416, 616),
            (464, 524),
            (418, 424),
            (298, 340),
            (280, 256),
        ],
        widths=[116, 124, 128, 160, 176, 162, 140, 124],
        start_skew=-0.45,
        end_skew=0.0,
    )
    dot = lozenge_dot(280.0, 96.0, w=174.0, h=206.0)
    return U(hook, dot)


def glyph_colon() -> Polygon | MultiPolygon:
    """':' (adv 280): Twin stacked crystal lozenges."""
    return U(lozenge_dot(140.0, 96.0, 172.0, 204.0), lozenge_dot(140.0, 424.0, 172.0, 204.0))


def glyph_semicolon() -> Polygon | MultiPolygon:
    """';' (adv 280): Crystal lozenge over comma."""
    return U(glyph_comma(), lozenge_dot(144.0, 424.0, 172.0, 204.0))


def glyph_periodcentered() -> Polygon:
    """'·' U+00B7 (adv 295): Centered crystal lozenge dot."""
    return lozenge_dot(147.5, 350.0, w=174.0, h=206.0)


def glyph_degree() -> Polygon | MultiPolygon:
    """'°' U+00B0 (adv 400): Hollow faceted diamond lozenge ring."""
    return hollow_lozenge(200.0, 582.0, w=244.0, h=288.0, wall=64.0)


def glyph_ellipsis() -> Polygon | MultiPolygon:
    """'…' U+2026 (adv 780): Three rhythmic crystal lozenge dots."""
    return U(
        lozenge_dot(138.0, 96.0, 166.0, 196.0),
        lozenge_dot(390.0, 96.0, 166.0, 196.0),
        lozenge_dot(642.0, 96.0, 166.0, 196.0),
    )


def glyph_hyphen() -> Polygon:
    """'-' (adv 400): Faceted crystal dash with 45-deg diamond ends."""
    return P([
        (42, 350),
        (102, 412),
        (298, 412),
        (358, 350),
        (298, 288),
        (102, 288),
    ])


def glyph_endash() -> Polygon:
    """'–' U+2013 (adv 580): Faceted crystal en-dash."""
    return P([
        (40, 350),
        (100, 412),
        (480, 412),
        (540, 350),
        (480, 288),
        (100, 288),
    ])


def glyph_emdash() -> Polygon:
    """'—' U+2014 (adv 940): Faceted crystal em-dash."""
    return P([
        (40, 350),
        (102, 412),
        (838, 412),
        (900, 350),
        (838, 288),
        (102, 288),
    ])


def glyph_plus() -> Polygon | MultiPolygon:
    """'+' (adv 600): Crystal cross with chiseled faceted tips."""
    cx, cy = 300.0, 350.0
    v_arm = P([
        (cx, cy + 250),
        (cx + 74, cy + 190),
        (cx + 70, cy - 190),
        (cx, cy - 250),
        (cx - 70, cy - 190),
        (cx - 74, cy + 190),
    ])
    h_arm = P([
        (cx - 250, cy),
        (cx - 190, cy + 72),
        (cx + 190, cy + 72),
        (cx + 250, cy),
        (cx + 190, cy - 72),
        (cx - 190, cy - 72),
    ])
    return U(v_arm, h_arm)


def glyph_multiply() -> Polygon | MultiPolygon:
    """'×' U+00D7 (adv 600): 45-deg rotated crystal cross."""
    return shp_rotate(glyph_plus(), 45.0, origin=(300.0, 350.0))


def glyph_equal() -> Polygon | MultiPolygon:
    """'=' (adv 600): Twin faceted crystal bars."""
    top = P([(54, 454), (110, 510), (490, 510), (546, 454), (490, 398), (110, 398)])
    bot = P([(54, 246), (110, 302), (490, 302), (546, 246), (490, 190), (110, 190)])
    return U(top, bot)


def glyph_slash() -> Polygon:
    """'/' (adv 440): Tapered crystal diagonal slash."""
    return P([
        (294, 742),
        (394, 700),
        (146, -82),
        (46, -40),
    ])


def glyph_backslash() -> Polygon:
    """'\\' (adv 440): Mirror of slash."""
    return P([
        (46, 700),
        (146, 742),
        (394, -40),
        (294, -82),
    ])


def glyph_underscore() -> Polygon:
    """'_' (adv 560): Faceted baseline crystal underline."""
    return P([
        (24, -104),
        (74, -50),
        (486, -50),
        (536, -104),
        (486, -158),
        (74, -158),
    ])


def glyph_bar() -> Polygon:
    """'|' (adv 320): Tall crystal spire bar."""
    cx = 160.0
    return P([
        (cx, 764),
        (cx + 68, 696),
        (cx + 64, -86),
        (cx, -154),
        (cx - 64, -86),
        (cx - 68, 696),
    ])


def glyph_parenleft() -> Polygon:
    """'(' (adv 370): Faceted crystal crescent parenthesis."""
    return stroke_ribbon(
        spine=[
            (292, 722),
            (196, 606),
            (140, 464),
            (122, 300),
            (140, 136),
            (196, -6),
            (292, -122),
        ],
        widths=[104, 122, 140, 150, 140, 122, 104],
        start_skew=0.35,
        end_skew=-0.35,
    )


def glyph_parenright() -> Polygon:
    """')' (adv 370): Mirror of '('."""
    return shp_scale(glyph_parenleft(), xfact=-1.0, yfact=1.0, origin=(185.0, 300.0))


def glyph_bracketleft() -> Polygon | MultiPolygon:
    """'[' (adv 370): Beveled crystal square bracket."""
    stem = tapered_stem(154, -120, 720, w=144.0, waist_total=5.0, top_l=0, top_r=0, bot_l=0, bot_r=0)
    top_b = beveled_bar(82, 326, 618, 720, waist=0, chamfer_tl=14, chamfer_tr=12, chamfer_br=12)
    bot_b = beveled_bar(82, 326, -120, -18, waist=0, chamfer_bl=14, chamfer_tr=12, chamfer_br=12)
    return U(stem, top_b, bot_b)


def glyph_bracketright() -> Polygon | MultiPolygon:
    """']' (adv 370): Mirror of '['."""
    return shp_scale(glyph_bracketleft(), xfact=-1.0, yfact=1.0, origin=(185.0, 300.0))


def glyph_braceleft() -> Polygon | MultiPolygon:
    """'{' (adv 420): Faceted crystal curly brace."""
    return stroke_ribbon(
        spine=[
            (348, 718),
            (248, 686),
            (202, 608),
            (200, 412),
            (160, 336),
            (94, 300),
            (160, 264),
            (200, 188),
            (202, -8),
            (248, -86),
            (348, -118),
        ],
        widths=[102, 112, 130, 136, 122, 108, 122, 136, 130, 112, 102],
        start_skew=0.0,
        end_skew=0.0,
    )


def glyph_braceright() -> Polygon | MultiPolygon:
    """'}' (adv 420): Mirror of '{'."""
    return shp_scale(glyph_braceleft(), xfact=-1.0, yfact=1.0, origin=(210.0, 300.0))


def glyph_less() -> Polygon | MultiPolygon:
    """'<' (adv 580): Faceted crystal chevron."""
    return stroke_ribbon(
        spine=[(488, 566), (132, 350), (488, 134)],
        widths=[120, 132, 120],
        start_skew=0.35,
        end_skew=-0.35,
    )


def glyph_greater() -> Polygon | MultiPolygon:
    """'>' (adv 580): Mirror of '<'."""
    return shp_scale(glyph_less(), xfact=-1.0, yfact=1.0, origin=(290.0, 350.0))


def glyph_asciicircum() -> Polygon | MultiPolygon:
    """'^' (adv 520): Crystal spire caret."""
    return stroke_ribbon(
        spine=[(80, 428), (260, 690), (440, 428)],
        widths=[116, 134, 116],
        start_skew=-0.35,
        end_skew=0.35,
    )


def glyph_asciitilde() -> Polygon | MultiPolygon:
    """'~' (adv 600): Faceted jewel wave tilde."""
    return stroke_ribbon(
        spine=[
            (66, 314),
            (174, 408),
            (300, 350),
            (426, 292),
            (534, 386),
        ],
        widths=[106, 122, 124, 122, 106],
        start_skew=-0.35,
        end_skew=-0.35,
    )


def glyph_asterisk() -> Polygon | MultiPolygon:
    """'*' (adv 500): 6-pointed crystal star."""
    cx, cy = 250.0, 520.0
    arms = []
    for k in range(3):
        bar = P([
            (cx, cy + 202),
            (cx + 56, cy + 134),
            (cx + 52, cy - 134),
            (cx, cy - 202),
            (cx - 52, cy - 134),
            (cx - 56, cy + 134),
        ])
        arms.append(shp_rotate(bar, k * 60.0, origin=(cx, cy)))
    return U(*arms)


def glyph_quotesingle() -> Polygon:
    """'\'' (adv 260): Faceted crystal dagger apostrophe."""
    cx = 130.0
    return P([
        (cx, 722),
        (cx + 80, 644),
        (cx + 48, 486),
        (cx, 440),
        (cx - 48, 486),
        (cx - 80, 644),
    ])


def glyph_quotedbl() -> Polygon | MultiPolygon:
    """'"' (adv 440): Twin crystal dagger quotes."""
    q = glyph_quotesingle()
    return U(shp_translate(q, xoff=-10.0), shp_translate(q, xoff=184.0))


def glyph_grave() -> Polygon:
    """'`' (adv 360): Faceted downward-right crystal accent."""
    return P([
        (94, 720),
        (194, 704),
        (266, 556),
        (206, 528),
        (82, 646),
    ])


def glyph_quoteleft() -> Polygon | MultiPolygon:
    """'‘' U+2018 (adv 290): Curved crystal diamond quote (left)."""
    head = lozenge_dot(146.0, 522.0, w=158.0, h=186.0)
    tail = P([(134, 534), (72, 534), (94, 642), (182, 736), (222, 718), (156, 616)])
    return U(head, tail)


def glyph_quoteright() -> Polygon | MultiPolygon:
    """'’' U+2019 (adv 290): Curved crystal diamond quote (right)."""
    head = lozenge_dot(144.0, 648.0, w=158.0, h=186.0)
    tail = P([(154, 636), (216, 636), (194, 528), (106, 434), (66, 452), (132, 554)])
    return U(head, tail)


def glyph_quotedblleft() -> Polygon | MultiPolygon:
    """'“' U+201C (adv 495): Twin left crystal quotes."""
    q = glyph_quoteleft()
    return U(shp_translate(q, xoff=-4.0), shp_translate(q, xoff=200.0))


def glyph_quotedblright() -> Polygon | MultiPolygon:
    """'”' U+201D (adv 495): Twin right crystal quotes."""
    q = glyph_quoteright()
    return U(shp_translate(q, xoff=-4.0), shp_translate(q, xoff=200.0))


def glyph_numbersign() -> Polygon | MultiPolygon:
    """'#' (adv 670): Slanted crystal hash."""
    v1 = slant_leg(258, 700, 186, 0, 122, 122)
    v2 = slant_leg(486, 700, 414, 0, 122, 122)
    h1 = P([(64, 502), (108, 552), (602, 552), (634, 502), (590, 452), (96, 452)])
    h2 = P([(36, 218), (80, 268), (574, 268), (606, 218), (562, 168), (68, 168)])
    return U(v1, v2, h1, h2)


def glyph_dollar() -> Polygon | MultiPolygon:
    """'$' (adv 620): Jewel S with vertical spire staff."""
    s = glyph_S()
    staff = P([
        (310, 778),
        (364, 720),
        (360, -20),
        (310, -78),
        (260, -20),
        (256, 720),
    ])
    return U(s, staff)


def glyph_percent() -> Polygon | MultiPolygon:
    """'%' (adv 790): Twin hollow diamond rings and crystal slash."""
    slash = P([(556, 722), (654, 684), (234, -22), (136, 16)])
    top_ring = hollow_lozenge(214.0, 544.0, w=288.0, h=330.0, wall=74.0)
    bot_ring = hollow_lozenge(576.0, 156.0, w=288.0, h=330.0, wall=74.0)
    return U(slash, top_ring, bot_ring)


def glyph_ampersand() -> Polygon | MultiPolygon:
    """'&' (adv 725): Emerald ampersand with bold crossing diagonal tail."""
    up = emerald_octagon(
        136, 476, 340, CAP,
        bx=96, by=94, bow_l=6, bow_r=6, peak_top=OVER, peak_bot=0,
    )
    up_h = emerald_counter(256, 356, 428, 594, bx_frac=0.38, by_frac=0.32, bow=4, peak=6)
    lo = emerald_octagon(
        48, 538, 0, 402,
        bx=118, by=110, bow_l=9, bow_r=8, peak_top=0, peak_bot=OVER,
    )
    lo_h = emerald_counter(198, 386, 114, 304, bx_frac=0.36, by_frac=0.30, bow=4, peak=6)
    cut_r = P([(384, 394), (650, 448), (650, 290), (384, 310)])
    notch_l = P([(162, 376), (16, 444), (16, 308)])
    body = D(U(up, lo), up_h, lo_h, cut_r, notch_l)
    tail = slant_leg(240, 416, 594, 0, 144, 158, bot_spur_l=14, bot_spur_r=28, spur_h=44)
    catch = slant_leg(590, 340, 450, 96, 126, 126, top_spur_l=14, top_spur_r=24, spur_h=38)
    return U(body, tail, catch)


def glyph_at() -> Polygon | MultiPolygon:
    """'@' (adv 790): Emerald crystal halo around inner jewel 'a'."""
    outer = emerald_octagon(
        46, 744, -64, CAP,
        bx=152, by=158, bow_l=9, bow_r=9, peak_top=OVER, peak_bot=OVER,
    )
    inner = emerald_counter(176, 614, 42, CAP - 104, bx_frac=0.32, by_frac=0.22, bow=5, peak=8)
    gap = P([(472, 152), (780, 184), (780, -104), (472, 40)])
    halo = D(outer, inner, gap)
    a_bowl = emerald_octagon(
        220, 560, 148, 504,
        bx=90, by=88, bow_l=6, bow_r=0, peak_top=8, peak_bot=8, flat_right=True,
    )
    a_hole = emerald_counter(334, 452, 236, 416, bx_frac=0.36, by_frac=0.30, bow=4, peak=6)
    a_stem = tapered_stem(506, 148, 504, w=122.0, waist_total=4.0, top_l=0, top_r=0, bot_l=0, bot_r=18, spur_h=34)
    return U(halo, D(U(a_bowl, a_stem), a_hole))


def glyph_notdef() -> Polygon | MultiPolygon:
    """'.notdef' (adv 640): Faceted emerald crystal frame with inner diamond lozenge."""
    frame = D(
        emerald_octagon(52, 588, 0, CAP, bx=102, by=102, bow_l=6, bow_r=6, peak_top=8, peak_bot=8),
        emerald_counter(178, 462, 114, CAP - 114, bx_frac=0.28, by_frac=0.20, bow=4, peak=6),
    )
    gem = lozenge_dot(320.0, 350.0, w=156.0, h=222.0)
    return U(frame, gem)


def build_all_glyph_specs() -> List[GlyphSpec]:
    """Return ordered list of all GlyphSpecs for M3teCrystal Display."""
    specs: List[GlyphSpec] = [
        GlyphSpec(".notdef", None, 640, glyph_notdef()),
        GlyphSpec("space", 0x0020, 270, None),
    ]

    table: List[Tuple[str, int, int, callable, float]] = [
        ("zero",  0x0030, 660, glyph_0, 42.0),
        ("one",   0x0031, 470, glyph_1, 42.0),
        ("two",   0x0032, 640, glyph_2, 42.0),
        ("three", 0x0033, 635, glyph_3, 42.0),
        ("four",  0x0034, 660, glyph_4, 42.0),
        ("five",  0x0035, 635, glyph_5, 42.0),
        ("six",   0x0036, 660, glyph_6, 42.0),
        ("seven", 0x0037, 620, glyph_7, 42.0),
        ("eight", 0x0038, 660, glyph_8, 42.0),
        ("nine",  0x0039, 660, glyph_9, 42.0),

        ("A", 0x0041, 720, glyph_A, 42.0),
        ("B", 0x0042, 675, glyph_B, 42.0),
        ("C", 0x0043, 670, glyph_C, 42.0),
        ("D", 0x0044, 700, glyph_D, 42.0),
        ("E", 0x0045, 630, glyph_E, 42.0),
        ("F", 0x0046, 580, glyph_F, 42.0),
        ("G", 0x0047, 700, glyph_G, 42.0),
        ("H", 0x0048, 720, glyph_H, 42.0),
        ("I", 0x0049, 390, glyph_I, 42.0),
        ("J", 0x004A, 540, glyph_J, 42.0),
        ("K", 0x004B, 705, glyph_K, 42.0),
        ("L", 0x004C, 580, glyph_L, 42.0),
        ("M", 0x004D, 910, glyph_M, 42.0),
        ("N", 0x004E, 725, glyph_N, 42.0),
        ("O", 0x004F, 740, glyph_O, 42.0),
        ("P", 0x0050, 640, glyph_P, 42.0),
        ("Q", 0x0051, 740, glyph_Q, 42.0),
        ("R", 0x0052, 700, glyph_R, 42.0),
        ("S", 0x0053, 620, glyph_S, 42.0),
        ("T", 0x0054, 660, glyph_T, 42.0),
        ("U", 0x0055, 710, glyph_U, 42.0),
        ("V", 0x0056, 700, glyph_V, 42.0),
        ("W", 0x0057, 1000, glyph_W, 42.0),
        ("X", 0x0058, 685, glyph_X, 42.0),
        ("Y", 0x0059, 685, glyph_Y, 42.0),
        ("Z", 0x005A, 630, glyph_Z, 42.0),

        ("a", 0x0061, 570, glyph_a, 36.0),
        ("b", 0x0062, 600, glyph_b, 36.0),
        ("c", 0x0063, 540, glyph_c, 36.0),
        ("d", 0x0064, 600, glyph_d, 36.0),
        ("e", 0x0065, 575, glyph_e, 36.0),
        ("f", 0x0066, 420, glyph_f, 36.0),
        ("g", 0x0067, 595, glyph_g, 36.0),
        ("h", 0x0068, 615, glyph_h, 36.0),
        ("i", 0x0069, 330, glyph_i, 36.0),
        ("j", 0x006A, 340, glyph_j, 36.0),
        ("k", 0x006B, 605, glyph_k, 36.0),
        ("l", 0x006C, 330, glyph_l, 36.0),
        ("m", 0x006D, 900, glyph_m, 36.0),
        ("n", 0x006E, 615, glyph_n, 36.0),
        ("o", 0x006F, 595, glyph_o, 36.0),
        ("p", 0x0070, 600, glyph_p, 36.0),
        ("q", 0x0071, 600, glyph_q, 36.0),
        ("r", 0x0072, 450, glyph_r, 36.0),
        ("s", 0x0073, 525, glyph_s, 36.0),
        ("t", 0x0074, 440, glyph_t, 36.0),
        ("u", 0x0075, 615, glyph_u, 36.0),
        ("v", 0x0076, 585, glyph_v, 36.0),
        ("w", 0x0077, 845, glyph_w, 36.0),
        ("x", 0x0078, 565, glyph_x, 36.0),
        ("y", 0x0079, 585, glyph_y, 36.0),
        ("z", 0x007A, 520, glyph_z, 36.0),

        ("exclam",       0x0021, 310, glyph_exclam,       36.0),
        ("quotedbl",     0x0022, 440, glyph_quotedbl,     28.0),
        ("numbersign",   0x0023, 670, glyph_numbersign,   34.0),
        ("dollar",       0x0024, 620, glyph_dollar,       36.0),
        ("percent",      0x0025, 790, glyph_percent,      32.0),
        ("ampersand",    0x0026, 725, glyph_ampersand,    36.0),
        ("quotesingle",  0x0027, 260, glyph_quotesingle,  28.0),
        ("parenleft",    0x0028, 370, glyph_parenleft,    36.0),
        ("parenright",   0x0029, 370, glyph_parenright,   36.0),
        ("asterisk",     0x002A, 500, glyph_asterisk,     28.0),
        ("plus",         0x002B, 600, glyph_plus,         36.0),
        ("comma",        0x002C, 280, glyph_comma,        32.0),
        ("hyphen",       0x002D, 400, glyph_hyphen,       34.0),
        ("period",       0x002E, 280, glyph_period,       32.0),
        ("slash",        0x002F, 440, glyph_slash,        36.0),
        ("colon",        0x003A, 280, glyph_colon,        32.0),
        ("semicolon",    0x003B, 280, glyph_semicolon,    32.0),
        ("less",         0x003C, 580, glyph_less,         34.0),
        ("equal",        0x003D, 600, glyph_equal,        34.0),
        ("greater",      0x003E, 580, glyph_greater,      34.0),
        ("question",     0x003F, 585, glyph_question,     36.0),
        ("at",           0x0040, 790, glyph_at,           32.0),
        ("bracketleft",  0x005B, 370, glyph_bracketleft,  34.0),
        ("backslash",    0x005C, 440, glyph_backslash,    36.0),
        ("bracketright", 0x005D, 370, glyph_bracketright, 34.0),
        ("asciicircum",  0x005E, 520, glyph_asciicircum,  34.0),
        ("underscore",   0x005F, 560, glyph_underscore,   32.0),
        ("grave",        0x0060, 360, glyph_grave,        28.0),
        ("braceleft",    0x007B, 420, glyph_braceleft,    32.0),
        ("bar",          0x007C, 320, glyph_bar,          34.0),
        ("braceright",   0x007D, 420, glyph_braceright,   32.0),
        ("asciitilde",   0x007E, 600, glyph_asciitilde,   32.0),

        ("degree",         0x00B0, 400, glyph_degree,         28.0),
        ("periodcentered", 0x00B7, 295, glyph_periodcentered, 32.0),
        ("multiply",       0x00D7, 600, glyph_multiply,       36.0),
        ("endash",         0x2013, 580, glyph_endash,         34.0),
        ("emdash",         0x2014, 940, glyph_emdash,         34.0),
        ("quoteleft",      0x2018, 290, glyph_quoteleft,      28.0),
        ("quoteright",     0x2019, 290, glyph_quoteright,     28.0),
        ("quotedblleft",   0x201C, 495, glyph_quotedblleft,   28.0),
        ("quotedblright",  0x201D, 495, glyph_quotedblright,  28.0),
        ("ellipsis",       0x2026, 780, glyph_ellipsis,       30.0),
    ]

    for name, cp, adv, fn, max_b in table:
        specs.append(GlyphSpec(name, cp, adv, fn(), max_bevel=max_b))
    return specs


def build_kern_pairs() -> Dict[Tuple[str, str], int]:
    """Optical kerning pairs shared identically across Display, FacetLight, and FacetDark."""
    return {
        ("M", "three"): -10,
        ("three", "T"): -16,
        ("T", "E"): -8,
        ("one", "one"): -14,
        ("one", "zero"): -10,
        ("one", "four"): -14,
        ("one", "five"): -12,
        ("one", "six"): -10,
        ("one", "seven"): -14,
        ("one", "eight"): -10,
        ("one", "nine"): -10,
        ("one", "comma"): -20,
        ("one", "period"): -20,
        ("comma", "zero"): -10,
        ("comma", "one"): -14,
        ("comma", "two"): -10,
        ("comma", "three"): -10,
        ("comma", "five"): -12,
        ("comma", "seven"): -24,
        ("comma", "eight"): -10,
        ("zero", "comma"): -12,
        ("two", "comma"): -10,
        ("three", "comma"): -12,
        ("four", "one"): -12,
        ("four", "five"): -10,
        ("four", "seven"): -16,
        ("four", "comma"): -12,
        ("five", "comma"): -16,
        ("six", "comma"): -10,
        ("seven", "zero"): -16,
        ("seven", "two"): -14,
        ("seven", "four"): -44,
        ("seven", "six"): -22,
        ("seven", "comma"): -62,
        ("seven", "period"): -62,
        ("eight", "comma"): -10,
        ("nine", "comma"): -14,
        ("plus", "one"): -20,
        ("slash", "zero"): -18,
        ("slash", "one"): -12,
        ("slash", "two"): -14,
        ("slash", "three"): -14,
        ("slash", "four"): -38,
        ("slash", "five"): -16,
        ("slash", "six"): -18,
        ("slash", "eight"): -16,
        ("slash", "nine"): -14,
        ("two", "slash"): -10,
        ("five", "slash"): -10,
        ("seven", "slash"): -18,
        ("multiply", "one"): -12,
        ("multiply", "four"): -16,
        ("multiply", "seven"): -14,
        ("A", "V"): -52, ("V", "A"): -52,
        ("A", "W"): -42, ("W", "A"): -42,
        ("A", "T"): -44, ("T", "A"): -44,
        ("A", "Y"): -48, ("Y", "A"): -48,
        ("D", "A"): -20, ("D", "V"): -22, ("D", "Y"): -26,
        ("O", "A"): -16, ("O", "V"): -18, ("O", "Y"): -22,
        ("L", "T"): -38, ("L", "Y"): -44, ("L", "V"): -40, ("L", "W"): -32,
        ("L", "A"): -10, ("L", "L"): -14, ("L", "I"): -12,
        ("T", "O"): -20, ("O", "T"): -20,
        ("F", "A"): -40, ("P", "A"): -40,
        ("R", "I"): -6, ("I", "L"): -4, ("N", "T"): -14, ("T", "exclam"): -24,
        ("P", "period"): -48, ("P", "comma"): -48,
        ("F", "period"): -40, ("F", "comma"): -40,
        ("T", "period"): -44, ("T", "comma"): -44,
        ("V", "period"): -48, ("V", "comma"): -48,
        ("W", "period"): -40, ("W", "comma"): -40,
        ("Y", "period"): -50, ("Y", "comma"): -50,
        ("A", "v"): -18, ("A", "w"): -14, ("A", "y"): -18,
        ("L", "e"): -10, ("L", "o"): -10, ("L", "a"): -10, ("L", "v"): -18, ("L", "y"): -20,
        ("T", "a"): -38, ("T", "e"): -38, ("T", "o"): -38, ("T", "c"): -34,
        ("T", "r"): -32, ("T", "s"): -28, ("T", "u"): -24, ("T", "y"): -24, ("T", "w"): -20,
        ("V", "a"): -34, ("V", "e"): -34, ("V", "o"): -34, ("V", "r"): -24, ("V", "u"): -20,
        ("W", "a"): -28, ("W", "e"): -28, ("W", "o"): -28, ("W", "r"): -20,
        ("Y", "a"): -40, ("Y", "e"): -40, ("Y", "o"): -40, ("Y", "u"): -28, ("Y", "p"): -28,
        ("F", "a"): -24, ("F", "e"): -22, ("F", "o"): -24, ("F", "r"): -16,
        ("P", "a"): -16, ("P", "e"): -14, ("P", "o"): -14,
        ("R", "a"): -10, ("R", "e"): -10, ("R", "o"): -10, ("R", "u"): -10, ("R", "y"): -12,
        ("K", "e"): -18, ("K", "o"): -18, ("K", "u"): -14, ("K", "y"): -16,
        ("D", "e"): -8, ("D", "o"): -8,
        ("C", "l"): -8, ("G", "l"): -8,
        ("S", "t"): -8, ("S", "h"): -6, ("S", "w"): -10, ("S", "u"): -8,
        ("r", "a"): -12, ("r", "e"): -12, ("r", "o"): -12, ("r", "c"): -10,
        ("r", "d"): -10, ("r", "g"): -10, ("r", "y"): -6,
        ("r", "period"): -34, ("r", "comma"): -34,
        ("f", "a"): -12, ("f", "e"): -10, ("f", "o"): -12, ("f", "f"): -14,
        ("f", "i"): -6, ("f", "l"): -6, ("f", "s"): -8, ("f", "t"): -6,
        ("v", "a"): -14, ("v", "e"): -14, ("v", "o"): -14,
        ("v", "period"): -36, ("v", "comma"): -36,
        ("w", "a"): -12, ("w", "e"): -12, ("w", "o"): -12, ("w", "d"): -8,
        ("w", "period"): -30, ("w", "comma"): -30,
        ("y", "a"): -12, ("y", "e"): -12, ("y", "o"): -14, ("y", "s"): -6,
        ("y", "period"): -36, ("y", "comma"): -36,
        ("k", "e"): -12, ("k", "o"): -14,
        ("a", "v"): -12, ("a", "w"): -10, ("a", "y"): -12,
        ("e", "v"): -10, ("e", "w"): -8, ("e", "y"): -10,
        ("o", "v"): -12, ("o", "w"): -10, ("o", "y"): -12,
        ("t", "a"): -8, ("t", "e"): -8, ("t", "o"): -8,
        ("h", "y"): -6, ("b", "y"): -8, ("j", "a"): -8, ("d", "j"): -6,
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
    digit_names = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
    assert max(adv_map[d] for d in digit_names) <= 665
    assert adv_map["eight"] * 4 > adv_map["one"] * 4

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
