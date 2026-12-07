#!/usr/bin/env python3
"""M3teCrystal-HUD typeface generator.

Generates assets/fonts/M3teCrystal-HUD.ttf, a warm fairytale-jewel lapidary
SemiBold companion HUD typeface for m3te.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, Sequence

from fontTools.fontBuilder import FontBuilder
from fontTools.otlLib.builder import PairPosBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont, newTable
from fontTools.ttLib.tables import otTables
from fontTools.ttLib.tables._k_e_r_n import KernTable_format_0
from shapely.affinity import rotate as shp_rotate
from shapely.affinity import scale as shp_scale
from shapely.affinity import translate as shp_translate
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

UPM = 1000
CAP = 700
CAP_OVER = 710
BASE_OVER = -10
XH = 515
XH_OVER = 525
ASC = 720
DESC = -175

HHEA_ASCENT = 800
HHEA_DESCENT = -200
HHEA_LINEGAP = 0
WIN_ASCENT = 860
WIN_DESCENT = 220

# Warm lapidary SemiBold contrast (~1.29:1)
VS = 115
HS = 89
DS = 97

LVS = 107
LHS = 83
LDS = 91

Pt = tuple[float, float]


def _quad_pts(p0: Pt, p1: Pt, p2: Pt, steps: int = 24) -> list[Pt]:
    """Sample a quadratic Bezier curve excluding p2 so consecutive segments chain."""
    out: list[Pt] = []
    for i in range(steps):
        t = i / steps
        mt = 1.0 - t
        x = mt * mt * p0[0] + 2.0 * mt * t * p1[0] + t * t * p2[0]
        y = mt * mt * p0[1] + 2.0 * mt * t * p1[1] + t * t * p2[1]
        out.append((x, y))
    return out


def _cubic_pts(p0: Pt, p1: Pt, p2: Pt, p3: Pt, steps: int = 28) -> list[Pt]:
    """Sample a cubic Bezier curve excluding p3."""
    out: list[Pt] = []
    for i in range(steps):
        t = i / steps
        mt = 1.0 - t
        mt2 = mt * mt
        t2 = t * t
        x = mt2 * mt * p0[0] + 3.0 * mt2 * t * p1[0] + 3.0 * mt * t2 * p2[0] + t2 * t * p3[0]
        y = mt2 * mt * p0[1] + 3.0 * mt2 * t * p1[1] + 3.0 * mt * t2 * p2[1] + t2 * t * p3[1]
        out.append((x, y))
    return out


def _poly(pts: Sequence[Pt]) -> Polygon:
    p = Polygon(pts)
    if not p.is_valid:
        p = p.buffer(0)
    return p


def _union(*geoms) -> Polygon | MultiPolygon:
    valid = [g for g in geoms if g is not None and not g.is_empty]
    if not valid:
        return Polygon()
    res = unary_union(valid)
    if not res.is_valid:
        res = res.buffer(0)
    return res


def _diff(a, *bs) -> Polygon | MultiPolygon:
    if a is None or a.is_empty:
        return Polygon()
    b = _union(*bs)
    if b.is_empty:
        return a
    res = a.difference(b)
    if not res.is_valid:
        res = res.buffer(0)
    return res


def _inter(a, b) -> Polygon | MultiPolygon:
    if a is None or a.is_empty or b is None or b.is_empty:
        return Polygon()
    res = a.intersection(b)
    if not res.is_valid:
        res = res.buffer(0)
    return res


def _path_poly(cmds: Sequence[tuple]) -> Polygon:
    """Build a Polygon from mixed ('M', p), ('L', p), ('Q', c, p), and ('C', c1, c2, p) commands."""
    pts: list[Pt] = []
    assert cmds[0][0] == "M"
    cur: Pt = cmds[0][1]
    start: Pt = cur
    for cmd in cmds[1:]:
        op = cmd[0]
        if op == "L":
            pts.append(cur)
            cur = cmd[1]
        elif op == "Q":
            pts.extend(_quad_pts(cur, cmd[1], cmd[2], steps=24))
            cur = cmd[2]
        elif op == "C":
            pts.extend(_cubic_pts(cur, cmd[1], cmd[2], cmd[3], steps=28))
            cur = cmd[3]
        else:
            raise ValueError(f"Unknown path op {op}")
    if math.hypot(cur[0] - start[0], cur[1] - start[1]) > 1e-4:
        pts.append(cur)
    return _poly(pts)


def emerald_bowl(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    bev_x: float = 132.0,
    bev_y: float = 138.0,
    bow_l: float = 20.0,
    bow_r: float = 20.0,
    crown: float = 11.0,
    chin: float = 11.0,
    shoulder_k: float = 0.31,
    bev_tl: tuple[float, float] | None = None,
    bev_tr: tuple[float, float] | None = None,
    bev_br: tuple[float, float] | None = None,
    bev_bl: tuple[float, float] | None = None,
) -> Polygon:
    """Cushion emerald-cut jewel polygon with convex arched flanks and curved shoulders."""
    tlx, tly = bev_tl if bev_tl is not None else (bev_x, bev_y)
    trx, try_ = bev_tr if bev_tr is not None else (bev_x, bev_y)
    brx, bry = bev_br if bev_br is not None else (bev_x, bev_y)
    blx, bly = bev_bl if bev_bl is not None else (bev_x, bev_y)

    w = x1 - x0
    h = y1 - y0
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)

    tlx, tly = min(tlx, 0.46 * w), min(tly, 0.46 * h)
    trx, try_ = min(trx, 0.46 * w), min(try_, 0.46 * h)
    brx, bry = min(brx, 0.46 * w), min(bry, 0.46 * h)
    blx, bly = min(blx, 0.46 * w), min(bly, 0.46 * h)

    cmds: list[tuple] = [("M", (x0 + bow_l, y0 + bly))]

    # Left convex flank (bows outward to x0 at cy)
    if bow_l > 0.1 and (y1 - tly) - (y0 + bly) > 2.0:
        cmds.append(("Q", (x0 - bow_l, cy), (x0 + bow_l, y1 - tly)))
    else:
        cmds.append(("L", (x0, y1 - tly)))

    # Top-left convex cushion-emerald shoulder
    if tlx > 1.0 and tly > 1.0:
        cmds.append(("Q", (x0 + shoulder_k * tlx, y1 - shoulder_k * tly), (x0 + tlx, y1 - crown)))
    else:
        cmds.append(("L", (x0 + tlx, y1 - crown)))

    # Peaked emerald crown arch (reaches y1 at cx)
    if crown > 0.1 and (x1 - trx) - (x0 + tlx) > 2.0:
        cmds.append(("Q", (cx, y1 + crown), (x1 - trx, y1 - crown)))
    else:
        cmds.append(("L", (x1 - trx, y1)))

    # Top-right convex cushion-emerald shoulder
    if trx > 1.0 and try_ > 1.0:
        cmds.append(("Q", (x1 - shoulder_k * trx, y1 - shoulder_k * try_), (x1 - bow_r, y1 - try_)))
    else:
        cmds.append(("L", (x1 - bow_r, y1 - try_)))

    # Right convex flank (bows outward to x1 at cy)
    if bow_r > 0.1 and (y1 - try_) - (y0 + bry) > 2.0:
        cmds.append(("Q", (x1 + bow_r, cy), (x1 - bow_r, y0 + bry)))
    else:
        cmds.append(("L", (x1, y0 + bry)))

    # Bottom-right convex cushion-emerald shoulder
    if brx > 1.0 and bry > 1.0:
        cmds.append(("Q", (x1 - shoulder_k * brx, y0 + shoulder_k * bry), (x1 - brx, y0 + chin)))
    else:
        cmds.append(("L", (x1 - brx, y0 + chin)))

    # Peaked emerald chin arch (reaches y0 at cx)
    if chin > 0.1 and (x1 - brx) - (x0 + blx) > 2.0:
        cmds.append(("Q", (cx, y0 - chin), (x0 + blx, y0 + chin)))
    else:
        cmds.append(("L", (x0 + blx, y0)))

    # Bottom-left convex cushion-emerald shoulder
    if blx > 1.0 and bly > 1.0:
        cmds.append(("Q", (x0 + shoulder_k * blx, y0 + shoulder_k * bly), (x0 + bow_l, y0 + bly)))
    else:
        cmds.append(("L", (x0 + bow_l, y0 + bly)))

    return _path_poly(cmds)


def _inner_bevel(
    bev_x: float,
    bev_y: float,
    vs: float,
    hs: float,
    diag_t: float,
    bow: float = 18.0,
    crown: float = 10.0,
    k: float = 0.31,
) -> tuple[float, float]:
    """Compute inner cushion-shoulder offsets maintaining uniform diagonal thickness diag_t."""
    if bev_x <= 1.0 or bev_y <= 1.0:
        return (0.0, 0.0)
    hyp = math.hypot(bev_x, bev_y)
    # Midpoint of outer quadratic shoulder relative to bounding corner
    mx_out = 0.25 * (bow + bev_x) + 0.5 * k * bev_x
    my_out = 0.25 * (crown + bev_y) + 0.5 * k * bev_y
    # Solve along shoulder normal so inner midpoint sits at perpendicular distance diag_t
    rhs = diag_t * hyp - (vs - mx_out) * bev_y - (hs - my_out) * bev_x
    coeff = 0.25 + 0.5 * k
    scale = max(0.18, rhs / (2.0 * coeff * bev_x * bev_y))
    return (max(18.0, scale * bev_x), max(18.0, scale * bev_y))


def emerald_ring(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    vs_l: float = VS,
    vs_r: float | None = None,
    hs_t: float = HS,
    hs_b: float | None = None,
    bev_x: float = 136.0,
    bev_y: float = 140.0,
    bow_l: float = 20.0,
    bow_r: float = 20.0,
    crown: float = 11.0,
    chin: float = 11.0,
    diag_t: float = DS,
    shoulder_k: float = 0.31,
    flat_left: bool = False,
    flat_right: bool = False,
) -> Polygon:
    """Hollow cushion emerald-cut jewel ring with uniform diagonal wall thickness."""
    vr = vs_l if vs_r is None else vs_r
    hb = hs_t if hs_b is None else hs_b

    if flat_left:
        outer = emerald_bowl(
            x0, y0, x1, y1, bev_x, bev_y, bow_l=0.0, bow_r=bow_r, crown=crown, chin=chin,
            shoulder_k=shoulder_k,
            bev_tl=(0.0, 0.0), bev_bl=(0.0, 0.0), bev_tr=(bev_x, bev_y), bev_br=(bev_x, bev_y),
        )
    elif flat_right:
        outer = emerald_bowl(
            x0, y0, x1, y1, bev_x, bev_y, bow_l=bow_l, bow_r=0.0, crown=crown, chin=chin,
            shoulder_k=shoulder_k,
            bev_tr=(0.0, 0.0), bev_br=(0.0, 0.0), bev_tl=(bev_x, bev_y), bev_bl=(bev_x, bev_y),
        )
    else:
        outer = emerald_bowl(
            x0, y0, x1, y1, bev_x, bev_y, bow_l=bow_l, bow_r=bow_r, crown=crown, chin=chin,
            shoulder_k=shoulder_k,
        )

    ib_tl = (14.0, 14.0) if flat_left else _inner_bevel(bev_x, bev_y, vs_l, hs_t, diag_t, bow_l, crown, shoulder_k)
    ib_bl = (14.0, 14.0) if flat_left else _inner_bevel(bev_x, bev_y, vs_l, hb, diag_t, bow_l, chin, shoulder_k)
    ib_tr = (14.0, 14.0) if flat_right else _inner_bevel(bev_x, bev_y, vr, hs_t, diag_t, bow_r, crown, shoulder_k)
    ib_br = (14.0, 14.0) if flat_right else _inner_bevel(bev_x, bev_y, vr, hb, diag_t, bow_r, chin, shoulder_k)

    iw = (x1 - vr) - (x0 + vs_l)
    ih = (y1 - hs_t) - (y0 + hb)
    max_bx = max(16.0, iw * 0.44)
    max_by = max(16.0, ih * 0.44)
    ib_tl = (min(ib_tl[0], max_bx), min(ib_tl[1], max_by))
    ib_tr = (min(ib_tr[0], max_bx), min(ib_tr[1], max_by))
    ib_bl = (min(ib_bl[0], max_bx), min(ib_bl[1], max_by))
    ib_br = (min(ib_br[0], max_bx), min(ib_br[1], max_by))

    inner = emerald_bowl(
        x0 + vs_l,
        y0 + hb,
        x1 - vr,
        y1 - hs_t,
        bow_l=0.0 if flat_left else min(13.0, bow_l * 0.65),
        bow_r=0.0 if flat_right else min(13.0, bow_r * 0.65),
        crown=min(8.0, crown * 0.78),
        chin=min(8.0, chin * 0.78),
        shoulder_k=shoulder_k,
        bev_tl=ib_tl,
        bev_tr=ib_tr,
        bev_br=ib_br,
        bev_bl=ib_bl,
    )
    return _diff(outer, inner)


def crystal_stem(
    cx: float,
    y0: float,
    y1: float,
    w: float = VS,
    waist: float = 3.5,
    fl_bl: float = 16.0,
    fl_br: float = 16.0,
    fl_tl: float = 16.0,
    fl_tr: float = 16.0,
    bev_b: float = 15.0,
    bev_t: float = 15.0,
    chisel_tl_deg: float = 0.0,
    chisel_tl_spur: float = 12.0,
) -> Polygon:
    """Sculptural crystal column with gentle waist, soft lapidary flares, and 45-deg wedge bevels."""
    h = y1 - y0
    cy = 0.5 * (y0 + y1)
    hw = 0.5 * w
    mw = hw - waist
    flare_len = min(130.0, h * 0.28)

    x_bl_tip = cx - hw - fl_bl
    x_br_tip = cx + hw + fl_br
    bb_l = min(bev_b, fl_bl + 4.0) if fl_bl > 0 else 0.0
    bb_r = min(bev_b, fl_br + 4.0) if fl_br > 0 else 0.0

    x_tl_tip = cx - hw - fl_tl
    x_tr_tip = cx + hw + fl_tr
    bt_l = min(bev_t, fl_tl + 4.0) if fl_tl > 0 else 0.0
    bt_r = min(bev_t, fl_tr + 4.0) if fl_tr > 0 else 0.0

    cmds: list[tuple] = [("M", (x_bl_tip + bb_l, y0))]
    if bb_l > 0.5:
        cmds.append(("L", (x_bl_tip, y0 + bb_l)))
    else:
        cmds.append(("L", (x_bl_tip, y0)))

    if chisel_tl_deg > 0.5:
        tan_a = math.tan(math.radians(chisel_tl_deg))
        x_ch_l = cx - hw - chisel_tl_spur
        y_ch_l = y1 - tan_a * (w + chisel_tl_spur)
        y_ch_l = max(y0 + flare_len + 16.0, y_ch_l)
        y_mid_l = 0.5 * (y0 + bb_l + y_ch_l)
        cmds.append(("Q", (cx - mw, y_mid_l), (x_ch_l, y_ch_l - 8.0)))
        cmds.append(("L", (x_ch_l, y_ch_l)))
        cmds.append(("L", (cx + hw - 4.0, y1)))
        cmds.append(("L", (cx + hw + 2.0, y1 - 6.0)))
        y_mid_r = 0.5 * (y1 - 6.0 + y0 + bb_r)
        cmds.append(("Q", (cx + mw, y_mid_r), (x_br_tip, y0 + bb_r)))
    else:
        y_lb = y0 + bb_l
        y_lt = y1 - bt_l
        cmds.append(("Q", (cx - hw + waist * 0.45, y_lb + flare_len * 0.48), (cx - mw, cy)))
        cmds.append(("Q", (cx - hw + waist * 0.45, y_lt - flare_len * 0.48), (x_tl_tip, y_lt)))
        if bt_l > 0.5:
            cmds.append(("L", (x_tl_tip + bt_l, y1)))
        cmds.append(("L", (x_tr_tip - bt_r, y1)))
        if bt_r > 0.5:
            cmds.append(("L", (x_tr_tip, y1 - bt_r)))
        y_rt = y1 - bt_r
        y_rb = y0 + bb_r
        cmds.append(("Q", (cx + hw - waist * 0.45, y_rt - flare_len * 0.48), (cx + mw, cy)))
        cmds.append(("Q", (cx + hw - waist * 0.45, y_rb + flare_len * 0.48), (x_br_tip, y_rb)))

    if bb_r > 0.5:
        cmds.append(("L", (x_br_tip - bb_r, y0)))
    cmds.append(("L", (x_bl_tip + bb_l, y0)))
    return _path_poly(cmds)


def crystal_bar(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    bev_tl: float = 0.0,
    bev_tr: float = 0.0,
    bev_br: float = 0.0,
    bev_bl: float = 0.0,
    drop_l: float = 0.0,
    drop_r: float = 0.0,
    lift_l: float = 0.0,
    lift_r: float = 0.0,
    beak_w: float = 72.0,
) -> Polygon:
    """Horizontal crystal bar with optional faceted bevels or crystal beaks."""
    pts: list[Pt] = []
    if drop_l > 0.5:
        pts.append((x0, y0 - drop_l))
        pts.append((x0, y1 - bev_tl))
        if bev_tl > 0.5:
            pts.append((x0 + bev_tl, y1))
    else:
        if bev_bl > 0.5:
            pts.append((x0 + bev_bl, y0))
            pts.append((x0, y0 + bev_bl))
        else:
            pts.append((x0, y0))
        if lift_l > 0.5:
            pts.append((x0, y1 + lift_l))
            pts.append((x0 + beak_w * 0.45, y1 + lift_l))
            pts.append((x0 + beak_w, y1))
        else:
            if bev_tl > 0.5:
                pts.append((x0, y1 - bev_tl))
                pts.append((x0 + bev_tl, y1))
            else:
                pts.append((x0, y1))

    if lift_r > 0.5:
        pts.append((x1 - beak_w, y1))
        pts.append((x1 - beak_w * 0.35, y1 + lift_r))
        pts.append((x1 + 6.0, y1 + lift_r - 10.0))
        pts.append((x1, y0 + bev_br))
    else:
        if bev_tr > 0.5:
            pts.append((x1 - bev_tr, y1))
            pts.append((x1, y1 - bev_tr))
        else:
            pts.append((x1, y1))
        if drop_r > 0.5:
            pts.append((x1, y0 - drop_r))
            pts.append((x1 - beak_w * 0.45, y0 - drop_r))
            pts.append((x1 - beak_w, y0))
        else:
            if bev_br > 0.5:
                pts.append((x1, y0 + bev_br))
                pts.append((x1 - bev_br, y0))
            else:
                pts.append((x1, y0))

    if drop_l > 0.5:
        pts.append((x0 + beak_w, y0))
        pts.append((x0 + beak_w * 0.45, y0 - drop_l))

    return _poly(pts)


def diag_bar(
    p0: Pt, p1: Pt, w0: float, w1: float | None = None, h_cap0: bool = False, h_cap1: bool = False
) -> Polygon:
    """Tapered diagonal stroke between p0 and p1 with horizontal or perpendicular end caps."""
    if w1 is None:
        w1 = w0
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return Polygon()
    nx = -dy / length
    ny = dx / length

    if h_cap0 and abs(dy) > 1e-3:
        hw0 = 0.5 * w0 * (length / abs(dy))
        a_l = (p0[0] - hw0, p0[1])
        a_r = (p0[0] + hw0, p0[1])
    else:
        a_l = (p0[0] + nx * 0.5 * w0, p0[1] + ny * 0.5 * w0)
        a_r = (p0[0] - nx * 0.5 * w0, p0[1] - ny * 0.5 * w0)

    if h_cap1 and abs(dy) > 1e-3:
        hw1 = 0.5 * w1 * (length / abs(dy))
        b_l = (p1[0] - hw1, p1[1])
        b_r = (p1[0] + hw1, p1[1])
    else:
        b_l = (p1[0] + nx * 0.5 * w1, p1[1] + ny * 0.5 * w1)
        b_r = (p1[0] - nx * 0.5 * w1, p1[1] - ny * 0.5 * w1)

    return _poly([a_l, b_l, b_r, a_r])


def stroked_quad(p0: Pt, p1: Pt, p2: Pt, w0: float, w_mid: float, w1: float, steps: int = 28) -> Polygon:
    """Smooth tapered ribbon along a quadratic Bezier curve."""
    left_pts: list[Pt] = []
    right_pts: list[Pt] = []
    for i in range(steps + 1):
        t = i / steps
        mt = 1.0 - t
        x = mt * mt * p0[0] + 2.0 * mt * t * p1[0] + t * t * p2[0]
        y = mt * mt * p0[1] + 2.0 * mt * t * p1[1] + t * t * p2[1]
        tx = 2.0 * mt * (p1[0] - p0[0]) + 2.0 * t * (p2[0] - p1[0])
        ty = 2.0 * mt * (p1[1] - p0[1]) + 2.0 * t * (p2[1] - p1[1])
        tl = math.hypot(tx, ty) or 1.0
        nx = -ty / tl
        ny = tx / tl
        w = mt * mt * w0 + 2.0 * mt * t * w_mid + t * t * w1
        left_pts.append((x + nx * 0.5 * w, y + ny * 0.5 * w))
        right_pts.append((x - nx * 0.5 * w, y - ny * 0.5 * w))
    return _poly(left_pts + list(reversed(right_pts)))


def stroked_cubic(
    p0: Pt, p1: Pt, p2: Pt, p3: Pt, w0: float, w1: float, w2: float, steps: int = 36
) -> Polygon:
    """Smooth tapered ribbon along a cubic Bezier curve."""
    left_pts: list[Pt] = []
    right_pts: list[Pt] = []
    for i in range(steps + 1):
        t = i / steps
        mt = 1.0 - t
        mt2 = mt * mt
        t2 = t * t
        x = mt2 * mt * p0[0] + 3.0 * mt2 * t * p1[0] + 3.0 * mt * t2 * p2[0] + t2 * t * p3[0]
        y = mt2 * mt * p0[1] + 3.0 * mt2 * t * p1[1] + 3.0 * mt * t2 * p2[1] + t2 * t * p3[1]
        tx = 3.0 * mt2 * (p1[0] - p0[0]) + 6.0 * mt * t * (p2[0] - p1[0]) + 3.0 * t2 * (p3[0] - p2[0])
        ty = 3.0 * mt2 * (p1[1] - p0[1]) + 6.0 * mt * t * (p2[1] - p1[1]) + 3.0 * t2 * (p3[1] - p2[1])
        tl = math.hypot(tx, ty) or 1.0
        nx = -ty / tl
        ny = tx / tl
        w = mt * mt * w0 + 2.0 * mt * t * w1 + t * t * w2
        left_pts.append((x + nx * 0.5 * w, y + ny * 0.5 * w))
        right_pts.append((x - nx * 0.5 * w, y - ny * 0.5 * w))
    return _poly(left_pts + list(reversed(right_pts)))


def _catmull_rom_eval(p0: float, p1: float, p2: float, p3: float, t: float) -> float:
    t2 = t * t
    t3 = t2 * t
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    )


def smooth_ribbon(
    spine: Sequence[Pt],
    widths: Sequence[float],
    start_skew: float = 0.0,
    end_skew: float = 0.0,
    subdiv: int = 6,
) -> Polygon:
    """Continuous Catmull-Rom modulated stroke ribbon with angled chisel terminals."""
    n = len(spine)
    assert n >= 2 and len(widths) == n

    if n == 2:
        pts_s = [
            (
                spine[0][0] + (spine[1][0] - spine[0][0]) * (i / subdiv),
                spine[0][1] + (spine[1][1] - spine[0][1]) * (i / subdiv),
            )
            for i in range(subdiv + 1)
        ]
        ws_s = [widths[0] + (widths[1] - widths[0]) * (i / subdiv) for i in range(subdiv + 1)]
    else:
        # Extrapolate phantom endpoints for natural tangent continuity
        ext_x = [2.0 * spine[0][0] - spine[1][0]] + [p[0] for p in spine] + [2.0 * spine[-1][0] - spine[-2][0]]
        ext_y = [2.0 * spine[0][1] - spine[1][1]] + [p[1] for p in spine] + [2.0 * spine[-1][1] - spine[-2][1]]
        ext_w = [widths[0]] + list(widths) + [widths[-1]]

        pts_s = []
        ws_s = []
        for seg in range(n - 1):
            count = subdiv if seg < n - 2 else subdiv + 1
            for k in range(count):
                t = k / subdiv
                x = _catmull_rom_eval(ext_x[seg], ext_x[seg + 1], ext_x[seg + 2], ext_x[seg + 3], t)
                y = _catmull_rom_eval(ext_y[seg], ext_y[seg + 1], ext_y[seg + 2], ext_y[seg + 3], t)
                w = _catmull_rom_eval(ext_w[seg], ext_w[seg + 1], ext_w[seg + 2], ext_w[seg + 3], t)
                pts_s.append((x, y))
                ws_s.append(max(20.0, w))

    m = len(pts_s)
    sk_s = max(-0.65, min(0.65, start_skew))
    sk_e = max(-0.65, min(0.65, end_skew))

    # End cap planes and exact chiseled corners
    p0, hw0 = pts_s[0], 0.5 * ws_s[0]
    t0x, t0y = pts_s[1][0] - p0[0], pts_s[1][1] - p0[1]
    l0 = math.hypot(t0x, t0y) or 1.0
    t0x, t0y = t0x / l0, t0y / l0
    n0x, n0y = -t0y, t0x
    l_start = (p0[0] + hw0 * n0x + sk_s * hw0 * t0x, p0[1] + hw0 * n0y + sk_s * hw0 * t0y)
    r_start = (p0[0] - hw0 * n0x - sk_s * hw0 * t0x, p0[1] - hw0 * n0y - sk_s * hw0 * t0y)
    # Inward normal of start cap (pointing along +t0)
    csx, csy = l_start[1] - r_start[1], -(l_start[0] - r_start[0])
    if csx * t0x + csy * t0y < 0:
        csx, csy = -csx, -csy
    csl = math.hypot(csx, csy) or 1.0
    csx, csy = csx / csl, csy / csl

    pe, hwe = pts_s[-1], 0.5 * ws_s[-1]
    tex, tey = pe[0] - pts_s[-2][0], pe[1] - pts_s[-2][1]
    le = math.hypot(tex, tey) or 1.0
    tex, tey = tex / le, tey / le
    nex, ney = -tey, tex
    l_end = (pe[0] + hwe * nex + sk_e * hwe * tex, pe[1] + hwe * ney + sk_e * hwe * tey)
    r_end = (pe[0] - hwe * nex - sk_e * hwe * tex, pe[1] - hwe * ney - sk_e * hwe * tey)
    # Outward normal of end cap (pointing along +te)
    cex, cey = l_end[1] - r_end[1], -(l_end[0] - r_end[0])
    if cex * tex + cey * tey < 0:
        cex, cey = -cex, -cey
    cel = math.hypot(cex, cey) or 1.0
    cex, cey = cex / cel, cey / cel

    left_pts: list[Pt] = [l_start]
    right_pts: list[Pt] = [r_start]
    for i in range(1, m - 1):
        p = pts_s[i]
        hw = 0.5 * ws_s[i]
        tx, ty = pts_s[i + 1][0] - pts_s[i - 1][0], pts_s[i + 1][1] - pts_s[i - 1][1]
        tl = math.hypot(tx, ty) or 1.0
        tx, ty = tx / tl, ty / tl
        nx, ny = -ty, tx
        lp = (p[0] + hw * nx, p[1] + hw * ny)
        rp = (p[0] - hw * nx, p[1] - hw * ny)
        # Filter only samples adjacent to each cap so S-curves never clip across distant loops
        ok_start = i > subdiv or ((lp[0] - p0[0]) * csx + (lp[1] - p0[1]) * csy > 2.0)
        ok_end = i < m - 1 - subdiv or ((lp[0] - pe[0]) * cex + (lp[1] - pe[1]) * cey < -2.0)
        if ok_start and ok_end:
            left_pts.append(lp)
        ok_start_r = i > subdiv or ((rp[0] - p0[0]) * csx + (rp[1] - p0[1]) * csy > 2.0)
        ok_end_r = i < m - 1 - subdiv or ((rp[0] - pe[0]) * cex + (rp[1] - pe[1]) * cey < -2.0)
        if ok_start_r and ok_end_r:
            right_pts.append(rp)

    left_pts.append(l_end)
    right_pts.append(r_end)
    return _poly(left_pts + list(reversed(right_pts)))


def lozenge(cx: float, cy: float, w: float = 132.0, h: float | None = None) -> Polygon:
    """Four-point faceted crystal diamond lozenge (w:h = 1:1.18)."""
    if h is None:
        h = round(w * 1.18)
    hw = 0.5 * w
    hh = 0.5 * h
    return _poly([(cx, cy + hh), (cx + hw, cy), (cx, cy - hh), (cx - hw, cy)])


def rect(x0: float, y0: float, x1: float, y1: float) -> Polygon:
    return _poly([(x0, y0), (x0, y1), (x1, y1), (x1, y0)])


def radial_wedge(cx: float, cy: float, deg_start: float, deg_end: float, radius: float = 950.0) -> Polygon:
    """Angular sector sweeping CCW from deg_start to deg_end around (cx, cy)."""
    a0 = math.radians(deg_start)
    a1 = math.radians(deg_end)
    if a1 < a0:
        a1 += 2.0 * math.pi
    steps = max(4, int(math.ceil(math.degrees(a1 - a0) / 12.0)))
    pts: list[Pt] = [(cx, cy)]
    for i in range(steps + 1):
        a = a0 + (a1 - a0) * (i / steps)
        pts.append((cx + radius * math.cos(a), cy + radius * math.sin(a)))
    return _poly(pts)


def glyph_0() -> tuple[int, Polygon]:
    g = emerald_ring(
        46, BASE_OVER, 539, CAP_OVER,
        vs_l=112, vs_r=112, hs_t=88, hs_b=88,
        bev_x=138, bev_y=144, bow_l=20, bow_r=20, crown=11, chin=11, diag_t=97,
    )
    return 585, g


def glyph_1() -> tuple[int, Polygon]:
    cx = 248.0
    stem_w = 116.0
    hw = stem_w * 0.5
    stem = _path_poly([
        ("M", (cx - hw - 12, 66)),
        ("Q", (cx - hw + 5, 340), (cx - hw, 610)),
        ("L", (cx - hw, 646)),
        ("L", (cx + 14, CAP_OVER)),
        ("L", (cx + hw, CAP - 14)),
        ("Q", (cx + hw - 5, 340), (cx + hw + 12, 66)),
        ("L", (cx - hw - 12, 66)),
    ])
    nose_tan = math.tan(math.radians(34.0))
    nx0 = 86.0
    ny_top = CAP_OVER - nose_tan * ((cx + 14) - nx0)
    nose = _poly([
        (cx + 14, CAP_OVER),
        (nx0, ny_top),
        (nx0 + 20, ny_top - 72),
        (cx - hw + 10, ny_top - 72 + nose_tan * ((cx - hw + 10) - (nx0 + 20))),
        (cx + 24, CAP - 36),
    ])
    foot_l = cx - hw - 64.0
    foot_r = cx + hw + 64.0
    foot = _poly([
        (foot_l + 16, 0),
        (foot_l, 17),
        (foot_l, 56),
        (foot_l + 32, 86),
        (foot_r - 32, 86),
        (foot_r, 56),
        (foot_r, 17),
        (foot_r - 16, 0),
    ])
    return 460, _union(stem, nose, foot)


def glyph_2() -> tuple[int, Polygon]:
    top_ring = emerald_ring(
        60, 276, 516, CAP_OVER,
        vs_l=108, vs_r=114, hs_t=88, hs_b=88,
        bev_x=132, bev_y=132, bow_l=18, bow_r=20, crown=11, chin=8, diag_t=97,
    )
    crest = _diff(top_ring, radial_wedge(288.0, 492.0, 172.0, 342.0))
    diag = stroked_quad((454, 464), (348, 290), (108, 52), w0=110, w_mid=102, w1=104)
    diag = _inter(diag, rect(58, 0, 524, 545))
    base = crystal_bar(58, 0, 520, 90, bev_bl=0, bev_br=16, lift_r=30, beak_w=76)
    toe = _poly([(58, 0), (58, 72), (180, 166), (232, 90), (174, 0)])
    return 575, _union(crest, diag, base, toe)


def glyph_3() -> tuple[int, Polygon]:
    upper = emerald_ring(
        80, 328, 496, CAP_OVER,
        vs_l=106, vs_r=112, hs_t=88, hs_b=78,
        bev_x=122, bev_y=118, bow_l=16, bow_r=18, crown=11, chin=6, diag_t=95,
    )
    lower = emerald_ring(
        50, BASE_OVER, 524, 412,
        vs_l=108, vs_r=116, hs_t=78, hs_b=88,
        bev_x=132, bev_y=128, bow_l=18, bow_r=20, crown=6, chin=11, diag_t=97,
    )
    upper = _diff(upper, radial_wedge(288.0, 520.0, 154.0, 250.0))
    lower = _diff(lower, radial_wedge(288.0, 198.0, 110.0, 198.0))
    waist = _poly([
        (206, 370),
        (246, 408),
        (414, 408),
        (450, 370),
        (416, 330),
        (246, 330),
    ])
    return 575, _union(upper, lower, waist)


def glyph_4() -> tuple[int, Polygon]:
    sx = 382.0
    stem = crystal_stem(sx, 0, CAP_OVER, w=114, waist=3.0, fl_bl=24, fl_br=24, fl_tl=0, fl_tr=0, bev_b=16, bev_t=0)
    spire_mask = _poly([
        (sx - 75, 0),
        (sx - 75, 650),
        (sx - 12, CAP_OVER),
        (sx + 58, CAP - 12),
        (sx + 88, 0),
    ])
    stem = _inter(stem, spire_mask)
    diag = _poly([
        (48, 232),
        (48, 298),
        (sx - 50, CAP_OVER),
        (sx + 14, CAP_OVER),
        (sx - 44, 548),
        (168, 290),
        (168, 222),
        (60, 222),
    ])
    bar = crystal_bar(48, 222, 534, 310, bev_bl=12, bev_tr=15, bev_br=15)
    return 585, _union(stem, diag, bar)


def glyph_5() -> tuple[int, Polygon]:
    roof = crystal_bar(98, 610, 498, CAP, bev_tl=12, lift_r=15, beak_w=90)
    l_stem = _poly([
        (98, CAP - 10),
        (202, CAP - 10),
        (184, 392),
        (84, 374),
    ])
    belly = emerald_ring(
        52, BASE_OVER, 526, 476,
        vs_l=108, vs_r=116, hs_t=84, hs_b=88,
        bev_x=130, bev_y=128, bow_l=18, bow_r=20, crown=8, chin=11, diag_t=96,
    )
    belly = _diff(belly, radial_wedge(288.0, 226.0, 128.0, 198.0))
    join = _poly([
        (84, 374),
        (134, 450),
        (214, 474),
        (254, 474),
        (254, 394),
        (184, 386),
    ])
    return 575, _union(roof, l_stem, belly, join)


def _glyph_6_geom() -> Polygon:
    # Unbroken cushion-emerald outer hull with seamlessly arched inner bowl roof
    outer_solid = emerald_bowl(
        48, BASE_OVER, 537, CAP_OVER,
        bev_x=138, bev_y=142, bow_l=20, bow_r=20, crown=11, chin=11,
    )
    outer_full = emerald_ring(
        48, BASE_OVER, 537, CAP_OVER,
        vs_l=112, vs_r=114, hs_t=88, hs_b=88,
        bev_x=138, bev_y=142, bow_l=20, bow_r=20, crown=11, chin=11, diag_t=97,
    )
    # Open right side down to y~285 so the arched bowl roof forms the entire upper-right shoulder
    outer_open = _diff(outer_full, radial_wedge(292.0, 470.0, -36.0, 52.0))

    arch = smooth_ribbon(
        spine=[
            (102, 276),
            (146, 366),
            (234, 418),
            (330, 428),
            (420, 396),
            (474, 320),
            (482, 224),
        ],
        widths=[108, 96, 84, 84, 96, 110, 114],
        start_skew=0.0,
        end_skew=0.0,
    )
    arch_clipped = _inter(arch, outer_solid)
    return _union(outer_open, arch_clipped)


def glyph_6() -> tuple[int, Polygon]:
    return 585, _glyph_6_geom()


def glyph_9() -> tuple[int, Polygon]:
    g6 = _glyph_6_geom()
    return 585, shp_rotate(g6, 180.0, origin=(292.5, 350.0))


def glyph_7() -> tuple[int, Polygon]:
    top = crystal_bar(52, 610, 504, CAP, bev_tl=13, bev_tr=12, drop_l=56, beak_w=82)
    diag = stroked_quad((460, 666), (312, 366), (218, 18), w0=116, w_mid=104, w1=108)
    diag = _inter(diag, rect(116, 0, 504, CAP))
    foot = _poly([
        (156, 0),
        (148, 16),
        (164, 52),
        (280, 52),
        (288, 16),
        (274, 0),
    ])
    return 555, _union(top, diag, foot)


def glyph_8() -> tuple[int, Polygon]:
    upper = emerald_ring(
        72, 334, 513, CAP_OVER,
        vs_l=108, vs_r=108, hs_t=86, hs_b=76,
        bev_x=122, bev_y=118, bow_l=18, bow_r=18, crown=11, chin=5, diag_t=94,
    )
    lower = emerald_ring(
        48, BASE_OVER, 537, 410,
        vs_l=114, vs_r=114, hs_t=76, hs_b=88,
        bev_x=132, bev_y=128, bow_l=20, bow_r=20, crown=5, chin=11, diag_t=97,
    )
    waist = _poly([
        (150, 372),
        (190, 408),
        (395, 408),
        (435, 372),
        (395, 334),
        (190, 334),
    ])
    return 585, _union(upper, lower, waist)


def glyph_A() -> tuple[int, Polygon]:
    adv = 640
    cx = 320.0
    leg_l = _poly([
        (42, 0), (34, 16), (62, 74), (cx - 52, CAP_OVER), (cx + 14, CAP_OVER),
        (cx - 8, 540), (188, 66), (202, 16), (188, 0),
    ])
    leg_r = _poly([
        (adv - 42, 0), (adv - 34, 16), (adv - 62, 74), (cx + 52, CAP_OVER), (cx - 14, CAP_OVER),
        (cx + 8, 540), (adv - 188, 66), (adv - 202, 16), (adv - 188, 0),
    ])
    bar = crystal_bar(140, 196, adv - 140, 284)
    return adv, _union(leg_l, leg_r, bar)


def glyph_B() -> tuple[int, Polygon]:
    adv = 620
    stem = crystal_stem(130, 0, CAP, w=114, waist=3.0, fl_bl=18, fl_br=0, fl_tl=18, fl_tr=0, bev_b=15, bev_t=15)
    upper = emerald_ring(
        78, 326, 544, CAP,
        vs_l=108, vs_r=110, hs_t=88, hs_b=80,
        bev_x=122, bev_y=118, bow_l=0, bow_r=18, crown=0, chin=0, diag_t=95, flat_left=True,
    )
    lower = emerald_ring(
        78, 0, 574, 404,
        vs_l=108, vs_r=114, hs_t=80, hs_b=88,
        bev_x=132, bev_y=128, bow_l=0, bow_r=20, crown=0, chin=0, diag_t=97, flat_left=True,
    )
    return adv, _union(stem, upper, lower)


def glyph_C() -> tuple[int, Polygon]:
    adv = 615
    ring = emerald_ring(
        48, BASE_OVER, 582, CAP_OVER,
        vs_l=116, vs_r=110, hs_t=88, hs_b=88,
        bev_x=140, bev_y=144, bow_l=21, bow_r=18, crown=11, chin=11, diag_t=97,
    )
    return adv, _diff(ring, radial_wedge(316.0, 350.0, -38.0, 38.0))


def glyph_D() -> tuple[int, Polygon]:
    adv = 660
    stem = crystal_stem(132, 0, CAP, w=114, waist=3.0, fl_bl=18, fl_br=0, fl_tl=18, fl_tr=0, bev_b=15, bev_t=15)
    bowl = emerald_ring(
        80, 0, 612, CAP,
        vs_l=110, vs_r=116, hs_t=88, hs_b=88,
        bev_x=152, bev_y=156, bow_l=0, bow_r=21, crown=0, chin=0, diag_t=98, flat_left=True,
    )
    return adv, _union(stem, bowl)


def glyph_E() -> tuple[int, Polygon]:
    adv = 570
    stem = crystal_stem(130, 0, CAP, w=114, waist=3.0, fl_bl=18, fl_br=0, fl_tl=18, fl_tr=0, bev_b=15, bev_t=15)
    top = crystal_bar(96, CAP - 88, 518, CAP, bev_tr=14, drop_r=30, beak_w=68)
    mid = crystal_bar(96, 316, 468, 402, bev_tr=15, bev_br=15)
    bot = crystal_bar(96, 0, 526, 88, bev_br=14, lift_r=30, beak_w=70)
    return adv, _union(stem, top, mid, bot)


def glyph_F() -> tuple[int, Polygon]:
    adv = 545
    stem = crystal_stem(130, 0, CAP, w=114, waist=3.0, fl_bl=18, fl_br=18, fl_tl=18, fl_tr=0, bev_b=15, bev_t=15)
    top = crystal_bar(96, CAP - 88, 506, CAP, bev_tr=14, drop_r=32, beak_w=70)
    mid = crystal_bar(96, 312, 456, 398, bev_tr=15, bev_br=15)
    return adv, _union(stem, top, mid)


def glyph_G() -> tuple[int, Polygon]:
    adv = 655
    ring = emerald_ring(
        48, BASE_OVER, 608, CAP_OVER,
        vs_l=116, vs_r=114, hs_t=88, hs_b=88,
        bev_x=140, bev_y=144, bow_l=21, bow_r=19, crown=11, chin=11, diag_t=98,
    )
    body = _diff(ring, radial_wedge(328.0, 368.0, 0.0, 38.0))
    spur = crystal_bar(336, 282, 600, 368, bev_tl=15, bev_bl=15, bev_tr=12)
    return adv, _union(body, spur)


def glyph_H() -> tuple[int, Polygon]:
    adv = 680
    s1 = crystal_stem(130, 0, CAP, w=114, waist=3.0, fl_bl=17, fl_br=17, fl_tl=17, fl_tr=17, bev_b=15, bev_t=15)
    s2 = crystal_stem(adv - 130, 0, CAP, w=114, waist=3.0, fl_bl=17, fl_br=17, fl_tl=17, fl_tr=17, bev_b=15, bev_t=15)
    bar = crystal_bar(130, 310, adv - 130, 398)
    return adv, _union(s1, s2, bar)


def glyph_I() -> tuple[int, Polygon]:
    adv = 305
    cx = adv * 0.5
    return adv, crystal_stem(cx, 0, CAP, w=116, waist=4.0, fl_bl=26, fl_br=26, fl_tl=26, fl_tr=26, bev_b=16, bev_t=16)


def glyph_J() -> tuple[int, Polygon]:
    adv = 490
    stem = crystal_stem(360, 210, CAP, w=114, waist=3.0, fl_bl=0, fl_br=0, fl_tl=18, fl_tr=18, bev_b=0, bev_t=15)
    bowl = emerald_ring(
        48, BASE_OVER, 417, 364,
        vs_l=108, vs_r=114, hs_t=88, hs_b=88,
        bev_x=128, bev_y=130, bow_l=16, bow_r=14, crown=0, chin=11, diag_t=97,
    )
    hook = _diff(bowl, radial_wedge(232.0, 180.0, 52.0, 174.0))
    hook = _inter(hook, rect(0, -20, 420, 250))
    return adv, _union(stem, hook)


def glyph_K() -> tuple[int, Polygon]:
    adv = 625
    stem = crystal_stem(130, 0, CAP, w=114, waist=3.0, fl_bl=18, fl_br=18, fl_tl=18, fl_tr=18, bev_b=15, bev_t=15)
    arm_u = _poly([
        (172, 306),
        (172, 418),
        (450, CAP),
        (566, CAP),
        (574, CAP - 16),
        (292, 360),
    ])
    leg_d = _poly([
        (264, 404),
        (354, 368),
        (580, 16),
        (566, 0),
        (450, 0),
        (228, 336),
    ])
    return adv, _union(stem, arm_u, leg_d)


def glyph_L() -> tuple[int, Polygon]:
    adv = 530
    stem = crystal_stem(130, 0, CAP, w=114, waist=3.0, fl_bl=18, fl_br=0, fl_tl=18, fl_tr=18, bev_b=15, bev_t=15)
    bot = crystal_bar(96, 0, 492, 90, bev_br=15, lift_r=34, beak_w=72)
    return adv, _union(stem, bot)


def glyph_M() -> tuple[int, Polygon]:
    adv = 820
    cx = adv * 0.5
    l_leg = _poly([
        (60, 0), (48, 16), (66, 68), (88, CAP_OVER), (182, CAP_OVER),
        (184, 550), (176, 68), (192, 16), (178, 0),
    ])
    r_leg = _poly([
        (adv - 60, 0), (adv - 48, 16), (adv - 66, 68), (adv - 88, CAP_OVER), (adv - 182, CAP_OVER),
        (adv - 184, 550), (adv - 176, 68), (adv - 192, 16), (adv - 178, 0),
    ])
    v_l = _poly([
        (110, CAP_OVER), (194, CAP_OVER), (cx + 12, 272), (cx, 158), (cx - 38, 180), (108, 558),
    ])
    v_r = _poly([
        (adv - 110, CAP_OVER), (adv - 194, CAP_OVER), (cx - 12, 272), (cx, 158), (cx + 38, 180), (adv - 108, 558),
    ])
    return adv, _union(l_leg, r_leg, v_l, v_r)


def glyph_N() -> tuple[int, Polygon]:
    adv = 685
    s1 = crystal_stem(126, 0, CAP, w=108, waist=2.5, fl_bl=17, fl_br=17, fl_tl=14, fl_tr=0, bev_b=15, bev_t=14)
    s2 = crystal_stem(adv - 126, 0, CAP, w=108, waist=2.5, fl_bl=0, fl_br=14, fl_tl=17, fl_tr=17, bev_b=14, bev_t=15)
    diag = diag_bar((146, 666), (adv - 146, 34), 102.0, 102.0, h_cap0=True, h_cap1=True)
    cap_tl = _poly([(98, CAP - 10), (160, CAP_OVER), (200, CAP - 20), (98, 600)])
    cap_br = _poly([(adv - 98, 10), (adv - 160, BASE_OVER), (adv - 200, 20), (adv - 98, 100)])
    diag = _inter(_union(diag, cap_tl, cap_br), rect(74, BASE_OVER, adv - 74, CAP_OVER))
    return adv, _union(s1, s2, diag)


def glyph_O() -> tuple[int, Polygon]:
    adv = 685
    g = emerald_ring(
        48, BASE_OVER, adv - 48, CAP_OVER,
        vs_l=116, vs_r=116, hs_t=88, hs_b=88,
        bev_x=144, bev_y=148, bow_l=22, bow_r=22, crown=11, chin=11, diag_t=98,
    )
    return adv, g


def glyph_P() -> tuple[int, Polygon]:
    adv = 595
    stem = crystal_stem(130, 0, CAP, w=114, waist=3.0, fl_bl=18, fl_br=18, fl_tl=18, fl_tr=0, bev_b=15, bev_t=15)
    bowl = emerald_ring(
        78, 266, 554, CAP,
        vs_l=108, vs_r=114, hs_t=88, hs_b=86,
        bev_x=130, bev_y=128, bow_l=0, bow_r=20, crown=0, chin=0, diag_t=97, flat_left=True,
    )
    return adv, _union(stem, bowl)


def glyph_Q() -> tuple[int, Polygon]:
    adv = 685
    _, o_geom = glyph_O()
    tail = _poly([
        (386, 174),
        (458, 218),
        (658, -76),
        (638, -106),
        (552, -104),
        (370, 134),
    ])
    return adv, _union(o_geom, tail)


def glyph_R() -> tuple[int, Polygon]:
    adv = 625
    stem = crystal_stem(130, 0, CAP, w=114, waist=3.0, fl_bl=18, fl_br=18, fl_tl=18, fl_tr=0, bev_b=15, bev_t=15)
    bowl = emerald_ring(
        78, 282, 552, CAP,
        vs_l=108, vs_r=114, hs_t=88, hs_b=84,
        bev_x=128, bev_y=124, bow_l=0, bow_r=19, crown=0, chin=0, diag_t=97, flat_left=True,
    )
    leg = _poly([
        (334, 336),
        (434, 326),
        (582, 16),
        (566, 0),
        (456, 0),
        (308, 308),
    ])
    return adv, _union(stem, bowl, leg)


def glyph_S() -> tuple[int, Polygon]:
    # Continuous modulated smooth crystal S-curve with ~36-deg chiseled terminals
    adv = 565
    body = smooth_ribbon(
        spine=[
            (464, 578),
            (416, 630),
            (346, 660),
            (276, 666),
            (196, 650),
            (138, 602),
            (122, 530),
            (152, 456),
            (226, 404),
            (322, 356),
            (412, 304),
            (458, 224),
            (448, 134),
            (384, 66),
            (282, 38),
            (184, 52),
            (116, 94),
            (84, 138),
        ],
        widths=[84, 86, 88, 90, 100, 112, 116, 110, 102, 102, 110, 118, 114, 100, 90, 88, 86, 84],
        start_skew=-0.46,
        end_skew=0.46,
    )
    return adv, body


def glyph_T() -> tuple[int, Polygon]:
    adv = 585
    cx = adv * 0.5
    top = crystal_bar(36, CAP - 88, adv - 36, CAP, bev_tl=14, bev_tr=14, drop_l=42, drop_r=42, beak_w=72)
    stem = crystal_stem(cx, 0, CAP - 42, w=116, waist=3.5, fl_bl=22, fl_br=22, fl_tl=0, fl_tr=0, bev_b=16, bev_t=0)
    return adv, _union(top, stem)


def glyph_U() -> tuple[int, Polygon]:
    adv = 665
    s1 = crystal_stem(122, 220, CAP, w=114, waist=2.5, fl_bl=0, fl_br=0, fl_tl=18, fl_tr=18, bev_b=0, bev_t=15)
    s2 = crystal_stem(adv - 122, 220, CAP, w=114, waist=2.5, fl_bl=0, fl_br=0, fl_tl=18, fl_tr=18, bev_b=0, bev_t=15)
    bowl = emerald_ring(
        65, BASE_OVER, adv - 65, 446,
        vs_l=114, vs_r=114, hs_t=88, hs_b=88,
        bev_x=138, bev_y=140, bow_l=14, bow_r=14, crown=0, chin=11, diag_t=97,
    )
    bowl = _inter(bowl, rect(0, -20, adv, 265))
    return adv, _union(s1, s2, bowl)


def glyph_V() -> tuple[int, Polygon]:
    adv = 620
    cx = adv * 0.5
    leg_l = _poly([
        (36, CAP), (28, CAP - 16), (56, CAP - 68), (cx - 48, BASE_OVER), (cx + 16, BASE_OVER),
        (cx - 6, 148), (184, CAP - 68), (196, CAP - 16), (182, CAP),
    ])
    leg_r = _poly([
        (adv - 36, CAP), (adv - 28, CAP - 16), (adv - 56, CAP - 68), (cx + 48, BASE_OVER), (cx - 16, BASE_OVER),
        (cx + 6, 148), (adv - 184, CAP - 68), (adv - 196, CAP - 16), (adv - 182, CAP),
    ])
    return adv, _union(leg_l, leg_r)


def glyph_W() -> tuple[int, Polygon]:
    adv = 890
    cx = adv * 0.5
    vx_l = 248.0
    vx_r = adv - 248.0
    d1 = _poly([
        (34, CAP), (26, CAP - 16), (50, CAP - 64), (vx_l - 44, BASE_OVER), (vx_l + 18, BASE_OVER),
        (vx_l - 2, 152), (168, CAP - 64), (180, CAP - 16), (166, CAP),
    ])
    d2 = _poly([
        (vx_l - 14, BASE_OVER), (vx_l + 50, BASE_OVER), (cx + 34, 642), (cx - 34, 642), (vx_l + 14, 166),
    ])
    d3 = _poly([
        (vx_r + 14, BASE_OVER), (vx_r - 50, BASE_OVER), (cx - 34, 642), (cx + 34, 642), (vx_r - 14, 166),
    ])
    d4 = _poly([
        (adv - 34, CAP), (adv - 26, CAP - 16), (adv - 50, CAP - 64), (vx_r + 44, BASE_OVER), (vx_r - 18, BASE_OVER),
        (vx_r + 2, 152), (adv - 168, CAP - 64), (adv - 180, CAP - 16), (adv - 166, CAP),
    ])
    return adv, _union(d1, d2, d3, d4)


def glyph_X() -> tuple[int, Polygon]:
    adv = 615
    d1 = _poly([
        (50, CAP), (40, CAP - 16), (66, CAP - 56), (adv - 176, 0), (adv - 50, 0),
        (adv - 40, 16), (adv - 66, 56), (176, CAP),
    ])
    d2 = _poly([
        (adv - 50, CAP), (adv - 40, CAP - 16), (adv - 66, CAP - 56), (176, 0), (50, 0),
        (40, 16), (66, 56), (adv - 176, CAP),
    ])
    return adv, _union(d1, d2)


def glyph_Y() -> tuple[int, Polygon]:
    adv = 595
    cx = adv * 0.5
    arm_l = _poly([
        (34, CAP), (26, CAP - 16), (52, CAP - 60), (cx - 56, 296), (cx + 20, 296),
        (178, CAP - 60), (188, CAP - 16), (174, CAP),
    ])
    arm_r = _poly([
        (adv - 34, CAP), (adv - 26, CAP - 16), (adv - 52, CAP - 60), (cx + 56, 296), (cx - 20, 296),
        (adv - 178, CAP - 60), (adv - 188, CAP - 16), (adv - 174, CAP),
    ])
    stem = crystal_stem(cx, 0, 356, w=116, waist=2.5, fl_bl=22, fl_br=22, fl_tl=0, fl_tr=0, bev_b=16, bev_t=0)
    return adv, _union(arm_l, arm_r, stem)


def glyph_Z() -> tuple[int, Polygon]:
    adv = 575
    top = crystal_bar(54, CAP - 88, adv - 54, CAP, bev_tl=13, bev_tr=12, drop_l=36, beak_w=68)
    bot = crystal_bar(50, 0, adv - 50, 88, bev_bl=12, bev_br=13, lift_r=36, beak_w=70)
    diag = _poly([
        (adv - 190, CAP - 82),
        (adv - 54, CAP - 16),
        (adv - 54, CAP - 86),
        (192, 84),
        (50, 18),
        (50, 86),
    ])
    return adv, _union(top, bot, diag)


def _emerald_shoulder_arch(
    x_stem_l: float,
    x_right: float,
    y_top: float = XH_OVER,
    stem_w: float = LVS,
    bev_l: float = 96.0,
    bev_r: float = 112.0,
    bow_r: float = 16.0,
) -> Polygon:
    """Warm cushion-emerald arch springing smoothly from a left vertical stem into a right leg."""
    outer = emerald_bowl(
        x_stem_l, 140, x_right, y_top,
        bow_l=0.0, bow_r=bow_r, crown=10.0, chin=0.0,
        bev_tl=(bev_l, 114.0), bev_tr=(bev_r, 116.0), bev_bl=(0.0, 0.0), bev_br=(0.0, 0.0),
    )
    inner = emerald_bowl(
        x_stem_l + stem_w - 8.0, 140, x_right - stem_w, y_top - 84.0,
        bow_l=0.0, bow_r=bow_r * 0.65, crown=7.0, chin=0.0,
        bev_tl=(60.0, 74.0), bev_tr=(66.0, 74.0), bev_bl=(0.0, 0.0), bev_br=(0.0, 0.0),
    )
    arch = _diff(outer, inner)
    return _inter(arch, rect(x_stem_l - 6, 305, x_right + 16, y_top + 12))


def glyph_a() -> tuple[int, Polygon]:
    # Double-story storybook 'a' with smooth sweeping upper arch and rounder cushion teardrop belly
    adv = 535
    crown = smooth_ribbon(
        spine=[
            (102, 424),
            (166, 468),
            (248, 484),
            (328, 482),
            (394, 444),
            (422, 376),
            (422, 310),
        ],
        widths=[80, 82, 83, 86, 98, 106, 106],
        start_skew=-0.42,
        end_skew=0.0,
    )
    stem = crystal_stem(422, 0, 340, w=106, waist=2.5, fl_bl=0, fl_br=20, fl_tl=0, fl_tr=0, bev_b=14, bev_t=0)
    # Rounder teardrop cushion lower bowl with softened top-left shoulder
    outer = emerald_bowl(
        46, BASE_OVER, 466, 326,
        bow_l=17.0, bow_r=0.0, crown=6.0, chin=10.0, shoulder_k=0.33,
        bev_tl=(112.0, 104.0), bev_tr=(0.0, 0.0), bev_br=(0.0, 0.0), bev_bl=(100.0, 96.0),
    )
    inner = emerald_bowl(
        150, BASE_OVER + 76, 370, 254,
        bow_l=11.0, bow_r=0.0, crown=4.0, chin=7.0, shoulder_k=0.33,
        bev_tl=(60.0, 54.0), bev_tr=(18.0, 18.0), bev_br=(18.0, 18.0), bev_bl=(54.0, 50.0),
    )
    bowl = _diff(outer, inner)
    return adv, _union(crown, stem, bowl)


def glyph_b() -> tuple[int, Polygon]:
    adv = 565
    stem = crystal_stem(116, 0, ASC, w=106, waist=2.5, fl_bl=16, fl_br=0, chisel_tl_deg=35.0, chisel_tl_spur=12.0)
    outer = emerald_bowl(
        64, BASE_OVER, 522, XH_OVER,
        bow_l=0.0, bow_r=18.0, crown=10.0, chin=10.0,
        bev_tl=(76.0, 92.0), bev_tr=(110.0, 112.0), bev_br=(110.0, 112.0), bev_bl=(72.0, 86.0),
    )
    inner = emerald_bowl(
        168, BASE_OVER + 84, 414, XH_OVER - 82,
        bow_l=0.0, bow_r=11.0, crown=7.0, chin=7.0,
        bev_tl=(46.0, 54.0), bev_tr=(62.0, 66.0), bev_br=(62.0, 66.0), bev_bl=(46.0, 54.0),
    )
    bowl = _diff(outer, inner)
    return adv, _union(stem, bowl)


def glyph_c() -> tuple[int, Polygon]:
    adv = 505
    ring = emerald_ring(
        42, BASE_OVER, 474, XH_OVER,
        vs_l=104, vs_r=96, hs_t=80, hs_b=82,
        bev_x=112, bev_y=114, bow_l=18, bow_r=15, crown=10, chin=10, diag_t=88,
    )
    return adv, _diff(ring, radial_wedge(262.0, 258.0, -45.0, 45.0))


def glyph_d() -> tuple[int, Polygon]:
    adv = 565
    stem = crystal_stem(adv - 116, 0, ASC, w=106, waist=2.5, fl_bl=0, fl_br=18, chisel_tl_deg=35.0, chisel_tl_spur=12.0)
    outer = emerald_bowl(
        43, BASE_OVER, adv - 64, XH_OVER,
        bow_l=18.0, bow_r=0.0, crown=10.0, chin=10.0,
        bev_tl=(110.0, 112.0), bev_tr=(76.0, 92.0), bev_br=(72.0, 86.0), bev_bl=(110.0, 112.0),
    )
    inner = emerald_bowl(
        151, BASE_OVER + 84, adv - 168, XH_OVER - 82,
        bow_l=11.0, bow_r=0.0, crown=7.0, chin=7.0,
        bev_tl=(62.0, 66.0), bev_tr=(46.0, 54.0), bev_br=(46.0, 54.0), bev_bl=(62.0, 66.0),
    )
    bowl = _diff(outer, inner)
    return adv, _union(stem, bowl)


def glyph_e() -> tuple[int, Polygon]:
    adv = 540
    ring = emerald_ring(
        42, BASE_OVER, 498, XH_OVER,
        vs_l=104, vs_r=100, hs_t=78, hs_b=80,
        bev_x=110, bev_y=112, bow_l=18, bow_r=16, crown=10, chin=10, diag_t=88,
    )
    body = _diff(ring, radial_wedge(270.0, 226.0, -48.0, 2.0))
    bar = crystal_bar(124, 226, 492, 296)
    return adv, _union(body, bar)


def glyph_f() -> tuple[int, Polygon]:
    adv = 365
    stem = crystal_stem(166, 0, 560, w=106, waist=2.5, fl_bl=20, fl_br=20, fl_tl=0, fl_tr=0, bev_b=15, bev_t=0)
    hook = smooth_ribbon(
        spine=[
            (166, 515),
            (176, 616),
            (232, 676),
            (300, 686),
            (352, 674),
        ],
        widths=[106, 102, 88, 84, 82],
        start_skew=0.0,
        end_skew=-0.42,
    )
    bar = crystal_bar(42, 434, 336, 515, bev_tl=11, bev_bl=11, bev_tr=13, bev_br=13)
    return adv, _union(stem, hook, bar)


def glyph_g() -> tuple[int, Polygon]:
    # Plush cushion-emerald upper bowl with sweeping tapered descender tail
    adv = 555
    outer = emerald_bowl(
        44, 24, 480, XH_OVER,
        bow_l=18.0, bow_r=0.0, crown=10.0, chin=8.0, shoulder_k=0.33,
        bev_tl=(110.0, 110.0), bev_tr=(72.0, 86.0), bev_br=(72.0, 86.0), bev_bl=(110.0, 108.0),
    )
    inner = emerald_bowl(
        150, 106, 376, XH_OVER - 82,
        bow_l=11.0, bow_r=0.0, crown=7.0, chin=5.0, shoulder_k=0.33,
        bev_tl=(60.0, 62.0), bev_tr=(42.0, 50.0), bev_br=(42.0, 50.0), bev_bl=(60.0, 62.0),
    )
    bowl = _diff(outer, inner)
    stem = crystal_stem(428, -28, XH, w=106, waist=2.0, fl_bl=0, fl_br=0, fl_tl=0, fl_tr=16, bev_b=0, bev_t=13)
    desc = smooth_ribbon(
        spine=[
            (428, 36),
            (416, -62),
            (346, -130),
            (234, -142),
            (108, -110),
        ],
        widths=[106, 98, 88, 84, 82],
        start_skew=0.0,
        end_skew=0.44,
    )
    return adv, _union(bowl, stem, desc)


def glyph_h() -> tuple[int, Polygon]:
    adv = 560
    s1 = crystal_stem(116, 0, ASC, w=106, waist=2.5, fl_bl=16, fl_br=16, chisel_tl_deg=35.0, chisel_tl_spur=12.0)
    s2 = crystal_stem(adv - 116, 0, 342, w=106, waist=2.5, fl_bl=16, fl_br=16, fl_tl=0, fl_tr=0, bev_b=15, bev_t=0)
    arch = _emerald_shoulder_arch(63, adv - 63, XH_OVER, stem_w=106.0, bev_l=96.0, bev_r=112.0, bow_r=16.0)
    return adv, _union(s1, s2, arch)


def glyph_i() -> tuple[int, Polygon]:
    adv = 265
    cx = adv * 0.5
    stem = crystal_stem(cx, 0, XH, w=106, waist=2.5, fl_bl=18, fl_br=18, chisel_tl_deg=35.0, chisel_tl_spur=12.0)
    dot = lozenge(cx, 668, w=126, h=148)
    return adv, _union(stem, dot)


def glyph_j() -> tuple[int, Polygon]:
    adv = 285
    cx = 178.0
    stem = crystal_stem(cx, 0, XH, w=106, waist=2.5, fl_bl=0, fl_br=0, chisel_tl_deg=35.0, chisel_tl_spur=12.0)
    hook = smooth_ribbon(
        spine=[
            (cx, 54),
            (cx, -14),
            (164, -88),
            (110, -138),
            (30, -134),
        ],
        widths=[106, 106, 98, 86, 82],
        start_skew=0.0,
        end_skew=0.45,
    )
    dot = lozenge(cx, 668, w=126, h=148)
    return adv, _union(stem, hook, dot)


def glyph_k() -> tuple[int, Polygon]:
    adv = 535
    stem = crystal_stem(116, 0, ASC, w=106, waist=2.5, fl_bl=16, fl_br=16, chisel_tl_deg=35.0, chisel_tl_spur=12.0)
    arm_u = _poly([
        (158, 208),
        (158, 312),
        (382, XH),
        (488, XH),
        (494, XH - 14),
        (268, 266),
    ])
    leg_d = _poly([
        (234, 298),
        (322, 264),
        (500, 16),
        (486, 0),
        (380, 0),
        (208, 236),
    ])
    return adv, _union(stem, arm_u, leg_d)


def glyph_l() -> tuple[int, Polygon]:
    adv = 265
    cx = adv * 0.5
    return adv, crystal_stem(cx, 0, ASC, w=106, waist=3.0, fl_bl=20, fl_br=20, chisel_tl_deg=35.0, chisel_tl_spur=12.0)


def glyph_m() -> tuple[int, Polygon]:
    adv = 845
    s1 = crystal_stem(108, 0, XH, w=98, waist=2.0, fl_bl=15, fl_br=13, chisel_tl_deg=35.0, chisel_tl_spur=11.0)
    s2 = crystal_stem(426, 0, 342, w=98, waist=2.0, fl_bl=13, fl_br=13, fl_tl=0, fl_tr=0, bev_b=14, bev_t=0)
    s3 = crystal_stem(adv - 108, 0, 342, w=98, waist=2.0, fl_bl=13, fl_br=16, fl_tl=0, fl_tr=0, bev_b=14, bev_t=0)
    a1 = _emerald_shoulder_arch(59, 475, XH_OVER, stem_w=98.0, bev_l=88.0, bev_r=102.0, bow_r=12.0)
    a2 = _emerald_shoulder_arch(377, adv - 59, XH_OVER, stem_w=98.0, bev_l=88.0, bev_r=102.0, bow_r=12.0)
    return adv, _union(s1, s2, s3, a1, a2)


def glyph_n() -> tuple[int, Polygon]:
    adv = 560
    s1 = crystal_stem(116, 0, XH, w=106, waist=2.5, fl_bl=16, fl_br=15, chisel_tl_deg=35.0, chisel_tl_spur=12.0)
    s2 = crystal_stem(adv - 116, 0, 342, w=106, waist=2.5, fl_bl=15, fl_br=16, fl_tl=0, fl_tr=0, bev_b=15, bev_t=0)
    arch = _emerald_shoulder_arch(63, adv - 63, XH_OVER, stem_w=106.0, bev_l=96.0, bev_r=112.0, bow_r=16.0)
    return adv, _union(s1, s2, arch)


def glyph_o() -> tuple[int, Polygon]:
    adv = 565
    g = emerald_ring(
        44, BASE_OVER, adv - 44, XH_OVER,
        vs_l=108, vs_r=108, hs_t=82, hs_b=84,
        bev_x=112, bev_y=114, bow_l=18, bow_r=18, crown=10, chin=10, diag_t=92,
    )
    return adv, g


def glyph_p() -> tuple[int, Polygon]:
    adv = 565
    stem = crystal_stem(116, DESC, XH, w=106, waist=2.5, fl_bl=17, fl_br=17, chisel_tl_deg=35.0, chisel_tl_spur=12.0)
    outer = emerald_bowl(
        64, BASE_OVER, 522, XH_OVER,
        bow_l=0.0, bow_r=18.0, crown=10.0, chin=10.0,
        bev_tl=(76.0, 92.0), bev_tr=(110.0, 112.0), bev_br=(110.0, 112.0), bev_bl=(72.0, 86.0),
    )
    inner = emerald_bowl(
        168, BASE_OVER + 84, 414, XH_OVER - 82,
        bow_l=0.0, bow_r=11.0, crown=7.0, chin=7.0,
        bev_tl=(46.0, 54.0), bev_tr=(62.0, 66.0), bev_br=(62.0, 66.0), bev_bl=(46.0, 54.0),
    )
    bowl = _diff(outer, inner)
    return adv, _union(stem, bowl)


def glyph_q() -> tuple[int, Polygon]:
    adv = 565
    stem = crystal_stem(adv - 116, DESC, XH, w=106, waist=2.5, fl_bl=17, fl_br=17, fl_tl=0, fl_tr=14, bev_b=15, bev_t=12)
    outer = emerald_bowl(
        43, BASE_OVER, adv - 64, XH_OVER,
        bow_l=18.0, bow_r=0.0, crown=10.0, chin=10.0,
        bev_tl=(110.0, 112.0), bev_tr=(76.0, 92.0), bev_br=(72.0, 86.0), bev_bl=(110.0, 112.0),
    )
    inner = emerald_bowl(
        151, BASE_OVER + 84, adv - 168, XH_OVER - 82,
        bow_l=11.0, bow_r=0.0, crown=7.0, chin=7.0,
        bev_tl=(62.0, 66.0), bev_tr=(46.0, 54.0), bev_br=(46.0, 54.0), bev_bl=(62.0, 66.0),
    )
    bowl = _diff(outer, inner)
    return adv, _union(stem, bowl)


def glyph_r() -> tuple[int, Polygon]:
    adv = 385
    stem = crystal_stem(118, 0, XH, w=106, waist=2.5, fl_bl=17, fl_br=19, chisel_tl_deg=35.0, chisel_tl_spur=12.0)
    crest = smooth_ribbon(
        spine=[
            (126, 344),
            (168, 434),
            (244, 480),
            (318, 482),
            (358, 464),
        ],
        widths=[102, 92, 84, 84, 82],
        start_skew=0.0,
        end_skew=-0.42,
    )
    return adv, _union(stem, crest)


def glyph_s() -> tuple[int, Polygon]:
    # Continuous modulated smooth crystal lowercase s with ~36-deg chiseled terminals
    adv = 480
    body = smooth_ribbon(
        spine=[
            (394, 424),
            (352, 464),
            (294, 482),
            (234, 484),
            (164, 468),
            (116, 428),
            (108, 376),
            (138, 322),
            (208, 280),
            (288, 240),
            (360, 194),
            (384, 134),
            (364, 74),
            (298, 38),
            (226, 32),
            (150, 48),
            (88, 92),
        ],
        widths=[80, 82, 84, 85, 94, 104, 108, 102, 96, 96, 104, 110, 104, 92, 85, 82, 80],
        start_skew=-0.45,
        end_skew=0.45,
    )
    return adv, body


def glyph_t() -> tuple[int, Polygon]:
    adv = 385
    stem = crystal_stem(168, 130, 648, w=104, waist=2.5, fl_bl=0, fl_br=0, chisel_tl_deg=35.0, chisel_tl_spur=10.0)
    toe = smooth_ribbon(
        spine=[
            (168, 166),
            (178, 78),
            (242, 34),
            (334, 44),
        ],
        widths=[104, 96, 86, 82],
        start_skew=0.0,
        end_skew=0.42,
    )
    bar = crystal_bar(38, 434, 348, 515, bev_tl=11, bev_bl=11, bev_tr=13, bev_br=13)
    return adv, _union(stem, toe, bar)


def glyph_u() -> tuple[int, Polygon]:
    adv = 560
    s1 = crystal_stem(116, 178, XH, w=106, waist=2.5, fl_bl=0, fl_br=0, chisel_tl_deg=35.0, chisel_tl_spur=12.0)
    s2 = crystal_stem(adv - 116, 0, XH, w=106, waist=2.5, fl_bl=0, fl_br=18, chisel_tl_deg=35.0, chisel_tl_spur=12.0)
    outer = emerald_bowl(
        63, BASE_OVER, adv - 63, 370,
        bow_l=16.0, bow_r=0.0, crown=0.0, chin=10.0,
        bev_tl=(0.0, 0.0), bev_tr=(0.0, 0.0), bev_bl=(112.0, 114.0), bev_br=(96.0, 110.0),
    )
    inner = emerald_bowl(
        169, BASE_OVER + 84, adv - 161, 370,
        bow_l=10.0, bow_r=0.0, crown=0.0, chin=7.0,
        bev_tl=(0.0, 0.0), bev_tr=(0.0, 0.0), bev_bl=(66.0, 72.0), bev_br=(58.0, 70.0),
    )
    bowl = _inter(_diff(outer, inner), rect(48, -20, adv - 56, 215))
    return adv, _union(s1, s2, bowl)


def glyph_v() -> tuple[int, Polygon]:
    adv = 520
    cx = adv * 0.5
    l1 = _poly([
        (28, XH), (22, XH - 14), (46, XH - 56), (cx - 44, BASE_OVER), (cx + 16, BASE_OVER),
        (cx - 6, 130), (164, XH - 56), (174, XH - 14), (160, XH),
    ])
    l2 = _poly([
        (adv - 28, XH), (adv - 22, XH - 14), (adv - 46, XH - 56), (cx + 44, BASE_OVER), (cx - 16, BASE_OVER),
        (cx + 6, 130), (adv - 164, XH - 56), (adv - 174, XH - 14), (adv - 160, XH),
    ])
    return adv, _union(l1, l2)


def glyph_w() -> tuple[int, Polygon]:
    adv = 760
    cx = adv * 0.5
    vx_l = 216.0
    vx_r = adv - 216.0
    d1 = _poly([
        (28, XH), (22, XH - 14), (44, XH - 54), (vx_l - 38, BASE_OVER), (vx_l + 18, BASE_OVER),
        (vx_l - 2, 130), (150, XH - 54), (160, XH - 14), (148, XH),
    ])
    d2 = _poly([
        (vx_l - 12, BASE_OVER), (vx_l + 44, BASE_OVER), (cx + 30, 472), (cx - 30, 472), (vx_l + 12, 140),
    ])
    d3 = _poly([
        (vx_r + 12, BASE_OVER), (vx_r - 44, BASE_OVER), (cx - 30, 472), (cx + 30, 472), (vx_r - 12, 140),
    ])
    d4 = _poly([
        (adv - 28, XH), (adv - 22, XH - 14), (adv - 44, XH - 54), (vx_r + 38, BASE_OVER), (vx_r - 18, BASE_OVER),
        (vx_r + 2, 130), (adv - 150, XH - 54), (adv - 160, XH - 14), (adv - 148, XH),
    ])
    return adv, _union(d1, d2, d3, d4)


def glyph_x() -> tuple[int, Polygon]:
    adv = 515
    d1 = _poly([
        (38, XH), (30, XH - 14), (54, XH - 48), (adv - 162, 0), (adv - 38, 0),
        (adv - 30, 14), (adv - 54, 48), (162, XH),
    ])
    d2 = _poly([
        (adv - 38, XH), (adv - 30, XH - 14), (adv - 54, XH - 48), (162, 0), (38, 0),
        (30, 14), (54, 48), (adv - 162, XH),
    ])
    return adv, _union(d1, d2)


def glyph_y() -> tuple[int, Polygon]:
    adv = 525
    cx = adv * 0.5
    arm_l = _poly([
        (30, XH), (24, XH - 14), (48, XH - 54), (cx - 48, 12), (cx + 22, 12),
        (164, XH - 54), (174, XH - 14), (160, XH),
    ])
    arm_r = _poly([
        (adv - 30, XH), (adv - 24, XH - 14), (adv - 48, XH - 54), (228, -162), (168, DESC),
        (106, DESC), (92, DESC + 18), (114, DESC + 68), (166, DESC + 68), (206, 2), (adv - 164, XH - 54),
        (adv - 174, XH - 14), (adv - 160, XH),
    ])
    return adv, _union(arm_l, arm_r)


def glyph_z() -> tuple[int, Polygon]:
    adv = 485
    top = crystal_bar(44, XH - 82, adv - 44, XH, bev_tl=11, bev_tr=11, drop_l=26, beak_w=58)
    bot = crystal_bar(42, 0, adv - 42, 84, bev_bl=11, bev_br=11, lift_r=26, beak_w=60)
    diag = _poly([
        (adv - 168, XH - 76),
        (adv - 44, XH - 14),
        (adv - 44, XH - 80),
        (170, 80),
        (42, 14),
        (42, 82),
    ])
    return adv, _union(top, bot, diag)


def glyph_space() -> tuple[int, Polygon]:
    return 250, Polygon()


def glyph_exclam() -> tuple[int, Polygon]:
    adv = 270
    cx = adv * 0.5
    blade = _poly([
        (cx - 56, CAP - 15),
        (cx - 38, CAP_OVER),
        (cx + 38, CAP_OVER),
        (cx + 56, CAP - 15),
        (cx + 25, 240),
        (cx, 212),
        (cx - 25, 240),
    ])
    dot = lozenge(cx, 68, w=132, h=156)
    return adv, _union(blade, dot)


def glyph_quotedbl() -> tuple[int, Polygon]:
    adv = 390
    q1 = _poly([(78, CAP), (176, CAP), (154, 472), (124, 450), (100, 472)])
    q2 = shp_translate(q1, xoff=136)
    return adv, _union(q1, q2)


def glyph_numbersign() -> tuple[int, Polygon]:
    adv = 600
    s1 = diag_bar((174, 20), (260, 680), 84, 84, h_cap0=True, h_cap1=True)
    s2 = diag_bar((346, 20), (432, 680), 84, 84, h_cap0=True, h_cap1=True)
    b1 = crystal_bar(60, 440, 552, 522, bev_tl=11, bev_br=11)
    b2 = crystal_bar(44, 178, 536, 260, bev_tl=11, bev_br=11)
    return adv, _union(s1, s2, b1, b2)


def glyph_dollar() -> tuple[int, Polygon]:
    adv = 575
    _, s_geom = glyph_S()
    s_geom = shp_translate(s_geom, xoff=5.0)
    bar = _poly([
        (248, -60), (288, -90), (328, -60), (328, CAP + 60), (288, CAP + 90), (248, CAP + 60),
    ])
    return adv, _union(s_geom, bar)


def glyph_percent() -> tuple[int, Polygon]:
    adv = 790
    slash = diag_bar((178, -18), (612, 718), 86, 86, h_cap0=True, h_cap1=True)
    r1 = _diff(lozenge(212, 540, w=264, h=312), lozenge(212, 540, w=110, h=134))
    r2 = _diff(lozenge(578, 160, w=264, h=312), lozenge(578, 160, w=110, h=134))
    return adv, _union(slash, r1, r2)


def glyph_ampersand() -> tuple[int, Polygon]:
    adv = 660
    upper = emerald_ring(
        106, 354, 460, CAP_OVER,
        vs_l=96, vs_r=94, hs_t=82, hs_b=78,
        bev_x=96, bev_y=96, bow_l=14, bow_r=14, crown=10, chin=5, diag_t=88,
    )
    lower = emerald_ring(
        46, BASE_OVER, 502, 396,
        vs_l=106, vs_r=98, hs_t=78, hs_b=86,
        bev_x=118, bev_y=114, bow_l=18, bow_r=14, crown=5, chin=11, diag_t=92,
    )
    lower = _diff(lower, rect(405, 115, 550, 380))
    cross = _poly([
        (158, 416), (244, 440), (610, 18), (594, 0), (496, 0), (140, 352),
    ])
    pick = _poly([
        (398, 72), (470, 72), (592, 330), (578, 350), (504, 350), (390, 112),
    ])
    return adv, _union(upper, lower, cross, pick)


def glyph_quotesingle() -> tuple[int, Polygon]:
    adv = 215
    cx = adv * 0.5
    return adv, _poly([(cx - 50, CAP), (cx + 50, CAP), (cx + 28, 472), (cx, 450), (cx - 28, 472)])


def glyph_parenleft() -> tuple[int, Polygon]:
    adv = 330
    outer = _path_poly([
        ("M", (284, -120)),
        ("L", (212, -120)),
        ("L", (96, 42)),
        ("Q", (34, 305), (96, 568)),
        ("L", (212, 730)),
        ("L", (284, 730)),
        ("L", (184, 546)),
        ("Q", (134, 305), (184, 64)),
        ("L", (284, -120)),
    ])
    return adv, outer


def glyph_parenright() -> tuple[int, Polygon]:
    adv, pl = glyph_parenleft()
    return adv, shp_scale(pl, xfact=-1.0, yfact=1.0, origin=(adv * 0.5, 0.0))


def glyph_asterisk() -> tuple[int, Polygon]:
    adv = 460
    cx, cy = adv * 0.5, 515.0
    arms = []
    for k in range(3):
        bar = _poly([
            (cx - 36, cy - 152), (cx, cy - 184), (cx + 36, cy - 152),
            (cx + 36, cy + 152), (cx, cy + 184), (cx - 36, cy + 152),
        ])
        arms.append(shp_rotate(bar, k * 60.0, origin=(cx, cy)))
    return adv, _union(*arms)


def glyph_plus() -> tuple[int, Polygon]:
    adv = 560
    cx, cy = adv * 0.5, 350.0
    h = crystal_bar(60, cy - 45, adv - 60, cy + 45, bev_tl=13, bev_bl=13, bev_tr=13, bev_br=13)
    v = crystal_stem(cx, cy - 220, cy + 220, w=92, waist=0.0, fl_bl=5, fl_br=5, fl_tl=5, fl_tr=5, bev_b=13, bev_t=13)
    return adv, _union(h, v)


def glyph_comma() -> tuple[int, Polygon]:
    adv = 250
    cx = adv * 0.5
    head = lozenge(cx + 6, 72, w=132, h=156)
    tail = _poly([
        (cx + 71, 72),
        (cx + 46, -54),
        (cx - 50, -142),
        (cx - 76, -110),
        (cx - 6, -34),
        (cx - 10, 48),
    ])
    return adv, _union(head, tail)


def glyph_hyphen() -> tuple[int, Polygon]:
    adv = 360
    return adv, crystal_bar(48, 288, adv - 48, 374, bev_tl=13, bev_bl=13, bev_tr=13, bev_br=13)


def glyph_period() -> tuple[int, Polygon]:
    adv = 250
    return adv, lozenge(adv * 0.5, 68, w=132, h=156)


def glyph_slash() -> tuple[int, Polygon]:
    adv = 400
    return adv, diag_bar((70, -85), (332, 735), 86, 86, h_cap0=True, h_cap1=True)


def glyph_colon() -> tuple[int, Polygon]:
    adv = 260
    cx = adv * 0.5
    return adv, _union(lozenge(cx, 68, w=132, h=156), lozenge(cx, 430, w=132, h=156))


def glyph_semicolon() -> tuple[int, Polygon]:
    adv = 260
    cx = adv * 0.5
    _, c = glyph_comma()
    c = shp_translate(c, xoff=5.0)
    return adv, _union(c, lozenge(cx, 430, w=132, h=156))


def glyph_less() -> tuple[int, Polygon]:
    adv = 520
    u = diag_bar((70, 350), (450, 572), 86, 86)
    d = diag_bar((70, 350), (450, 128), 86, 86)
    tip = _poly([(58, 350), (118, 402), (156, 350), (118, 298)])
    return adv, _union(u, d, tip)


def glyph_equal() -> tuple[int, Polygon]:
    adv = 560
    b1 = crystal_bar(60, 412, adv - 60, 496, bev_tl=11, bev_bl=11, bev_tr=11, bev_br=11)
    b2 = crystal_bar(60, 204, adv - 60, 288, bev_tl=11, bev_bl=11, bev_tr=11, bev_br=11)
    return adv, _union(b1, b2)


def glyph_greater() -> tuple[int, Polygon]:
    adv, lt = glyph_less()
    return adv, shp_scale(lt, xfact=-1.0, yfact=1.0, origin=(adv * 0.5, 0.0))


def glyph_question() -> tuple[int, Polygon]:
    adv = 515
    ring = emerald_ring(
        58, 322, 458, CAP_OVER,
        vs_l=104, vs_r=112, hs_t=88, hs_b=84,
        bev_x=122, bev_y=118, bow_l=16, bow_r=19, crown=11, chin=5, diag_t=96,
    )
    hook = _diff(ring, radial_wedge(258.0, 516.0, 165.0, 256.0))
    stem = _poly([
        (206, 232), (258, 210), (310, 232), (310, 408), (206, 408),
    ])
    dot = lozenge(258, 68, w=132, h=156)
    return adv, _union(hook, stem, dot)


def glyph_at() -> tuple[int, Polygon]:
    adv = 820
    outer = emerald_ring(
        42, -92, 778, 704,
        vs_l=80, vs_r=78, hs_t=74, hs_b=76,
        bev_x=156, bev_y=162, bow_l=20, bow_r=20, crown=10, chin=10, diag_t=78,
    )
    outer = _diff(outer, radial_wedge(410.0, 306.0, -58.0, -18.0))
    inner_a = emerald_ring(
        208, 104, 574, 506,
        vs_l=80, vs_r=80, hs_t=70, hs_b=72,
        bev_x=88, bev_y=88, bow_l=14, bow_r=0, crown=8, chin=8, diag_t=76, flat_right=True,
    )
    inner_stem = crystal_stem(548, 126, 506, w=80, waist=0, fl_bl=0, fl_br=0, fl_tl=0, fl_tr=0, bev_b=0, bev_t=0)
    join = crystal_bar(508, 126, 706, 202, bev_br=16)
    return adv, _union(outer, inner_a, inner_stem, join)


def glyph_bracketleft() -> tuple[int, Polygon]:
    adv = 330
    s = crystal_stem(134, -120, 730, w=92, waist=0, fl_bl=0, fl_br=0, fl_tl=0, fl_tr=0, bev_b=0, bev_t=0)
    t = crystal_bar(88, 646, 286, 730, bev_tr=13, bev_br=13)
    b = crystal_bar(88, -120, 286, -36, bev_tr=13, bev_br=13)
    return adv, _union(s, t, b)


def glyph_backslash() -> tuple[int, Polygon]:
    adv, sl = glyph_slash()
    return adv, shp_scale(sl, xfact=-1.0, yfact=1.0, origin=(adv * 0.5, 0.0))


def glyph_bracketright() -> tuple[int, Polygon]:
    adv, bl = glyph_bracketleft()
    return adv, shp_scale(bl, xfact=-1.0, yfact=1.0, origin=(adv * 0.5, 0.0))


def glyph_asciicaret() -> tuple[int, Polygon]:
    adv = 460
    cx = adv * 0.5
    l1 = diag_bar((60, 412), (cx, 708), 84, 84)
    l2 = diag_bar((adv - 60, 412), (cx, 708), 84, 84)
    return adv, _inter(_union(l1, l2), rect(0, 404, adv, 720))


def glyph_underscore() -> tuple[int, Polygon]:
    adv = 480
    return adv, crystal_bar(22, -130, adv - 22, -48, bev_tl=11, bev_bl=11, bev_tr=11, bev_br=11)


def glyph_grave() -> tuple[int, Polygon]:
    adv = 280
    return adv, _poly([(68, 726), (160, 726), (216, 590), (150, 572)])


def glyph_braceleft() -> tuple[int, Polygon]:
    adv = 365
    p = _poly([
        (308, 730), (222, 730), (138, 648), (138, 390), (54, 305),
        (138, 220), (138, -38), (222, -120), (308, -120), (308, -44),
        (248, -44), (224, -20), (224, 232), (152, 305), (224, 378),
        (224, 630), (248, 654), (308, 654),
    ])
    return adv, p


def glyph_bar() -> tuple[int, Polygon]:
    adv = 260
    cx = adv * 0.5
    return adv, crystal_stem(cx, -140, 750, w=88, waist=0, fl_bl=5, fl_br=5, fl_tl=5, fl_tr=5, bev_b=13, bev_t=13)


def glyph_braceright() -> tuple[int, Polygon]:
    adv, bl = glyph_braceleft()
    return adv, shp_scale(bl, xfact=-1.0, yfact=1.0, origin=(adv * 0.5, 0.0))


def glyph_asciitilde() -> tuple[int, Polygon]:
    adv = 540
    wave = stroked_cubic(
        (44, 294), (168, 520), (372, 176), (496, 402),
        w0=76, w1=92, w2=76, steps=44,
    )
    return adv, wave


def glyph_multiply() -> tuple[int, Polygon]:
    adv = 560
    cx, cy = adv * 0.5, 350.0
    bar = crystal_bar(cx - 270, cy - 46, cx + 270, cy + 46, bev_tl=13, bev_bl=13, bev_tr=13, bev_br=13)
    d1 = shp_rotate(bar, 45.0, origin=(cx, cy))
    d2 = shp_rotate(bar, -45.0, origin=(cx, cy))
    return adv, _union(d1, d2)


def glyph_emdash() -> tuple[int, Polygon]:
    adv = 880
    return adv, crystal_bar(46, 288, adv - 46, 374, bev_tl=13, bev_bl=13, bev_tr=13, bev_br=13)


def glyph_endash() -> tuple[int, Polygon]:
    adv = 560
    return adv, crystal_bar(46, 288, adv - 46, 374, bev_tl=13, bev_bl=13, bev_tr=13, bev_br=13)


def glyph_periodcentered() -> tuple[int, Polygon]:
    adv = 270
    return adv, lozenge(adv * 0.5, 350, w=132, h=156)


def glyph_degree() -> tuple[int, Polygon]:
    adv = 380
    cx, cy = adv * 0.5, 578.0
    return adv, _diff(lozenge(cx, cy, w=268, h=314), lozenge(cx, cy, w=116, h=136))


def glyph_ellipsis() -> tuple[int, Polygon]:
    adv = 720
    return adv, _union(
        lozenge(116, 68, w=132, h=156),
        lozenge(360, 68, w=132, h=156),
        lozenge(604, 68, w=132, h=156),
    )


def glyph_quoteleft() -> tuple[int, Polygon]:
    adv = 240
    cx = adv * 0.5
    head = lozenge(cx - 4, 534, w=126, h=148)
    tail = _poly([
        (cx - 66, 534), (cx - 42, 656), (cx + 48, 738), (cx + 76, 704), (cx + 12, 632), (cx + 12, 558),
    ])
    return adv, _union(head, tail)


def glyph_quoteright() -> tuple[int, Polygon]:
    adv, ql = glyph_quoteleft()
    return adv, shp_rotate(ql, 180.0, origin=(adv * 0.5, 600.0))


def glyph_quotedblleft() -> tuple[int, Polygon]:
    adv = 430
    _, ql = glyph_quoteleft()
    q1 = shp_translate(ql, xoff=-10.0)
    q2 = shp_translate(ql, xoff=176.0)
    return adv, _union(q1, q2)


def glyph_quotedblright() -> tuple[int, Polygon]:
    adv = 430
    _, qr = glyph_quoteright()
    q1 = shp_translate(qr, xoff=-10.0)
    q2 = shp_translate(qr, xoff=176.0)
    return adv, _union(q1, q2)


def glyph_notdef() -> tuple[int, Polygon]:
    adv = 585
    outer = emerald_ring(
        48, 0, 537, CAP,
        vs_l=84, vs_r=84, hs_t=84, hs_b=84,
        bev_x=122, bev_y=122, bow_l=14, bow_r=14, crown=0, chin=0, diag_t=84,
    )
    gem = lozenge(292.5, 350, w=190, h=232)
    return adv, _union(outer, gem)


GLYPH_SPECS: list[tuple[str, int | None, callable]] = [
    (".notdef", None, glyph_notdef),
    ("space", 0x0020, glyph_space),
    ("exclam", 0x0021, glyph_exclam),
    ("quotedbl", 0x0022, glyph_quotedbl),
    ("numbersign", 0x0023, glyph_numbersign),
    ("dollar", 0x0024, glyph_dollar),
    ("percent", 0x0025, glyph_percent),
    ("ampersand", 0x0026, glyph_ampersand),
    ("quotesingle", 0x0027, glyph_quotesingle),
    ("parenleft", 0x0028, glyph_parenleft),
    ("parenright", 0x0029, glyph_parenright),
    ("asterisk", 0x002A, glyph_asterisk),
    ("plus", 0x002B, glyph_plus),
    ("comma", 0x002C, glyph_comma),
    ("hyphen", 0x002D, glyph_hyphen),
    ("period", 0x002E, glyph_period),
    ("slash", 0x002F, glyph_slash),
    ("zero", 0x0030, glyph_0),
    ("one", 0x0031, glyph_1),
    ("two", 0x0032, glyph_2),
    ("three", 0x0033, glyph_3),
    ("four", 0x0034, glyph_4),
    ("five", 0x0035, glyph_5),
    ("six", 0x0036, glyph_6),
    ("seven", 0x0037, glyph_7),
    ("eight", 0x0038, glyph_8),
    ("nine", 0x0039, glyph_9),
    ("colon", 0x003A, glyph_colon),
    ("semicolon", 0x003B, glyph_semicolon),
    ("less", 0x003C, glyph_less),
    ("equal", 0x003D, glyph_equal),
    ("greater", 0x003E, glyph_greater),
    ("question", 0x003F, glyph_question),
    ("at", 0x0040, glyph_at),
    ("A", 0x0041, glyph_A),
    ("B", 0x0042, glyph_B),
    ("C", 0x0043, glyph_C),
    ("D", 0x0044, glyph_D),
    ("E", 0x0045, glyph_E),
    ("F", 0x0046, glyph_F),
    ("G", 0x0047, glyph_G),
    ("H", 0x0048, glyph_H),
    ("I", 0x0049, glyph_I),
    ("J", 0x004A, glyph_J),
    ("K", 0x004B, glyph_K),
    ("L", 0x004C, glyph_L),
    ("M", 0x004D, glyph_M),
    ("N", 0x004E, glyph_N),
    ("O", 0x004F, glyph_O),
    ("P", 0x0050, glyph_P),
    ("Q", 0x0051, glyph_Q),
    ("R", 0x0052, glyph_R),
    ("S", 0x0053, glyph_S),
    ("T", 0x0054, glyph_T),
    ("U", 0x0055, glyph_U),
    ("V", 0x0056, glyph_V),
    ("W", 0x0057, glyph_W),
    ("X", 0x0058, glyph_X),
    ("Y", 0x0059, glyph_Y),
    ("Z", 0x005A, glyph_Z),
    ("bracketleft", 0x005B, glyph_bracketleft),
    ("backslash", 0x005C, glyph_backslash),
    ("bracketright", 0x005D, glyph_bracketright),
    ("asciicaret", 0x005E, glyph_asciicaret),
    ("underscore", 0x005F, glyph_underscore),
    ("grave", 0x0060, glyph_grave),
    ("a", 0x0061, glyph_a),
    ("b", 0x0062, glyph_b),
    ("c", 0x0063, glyph_c),
    ("d", 0x0064, glyph_d),
    ("e", 0x0065, glyph_e),
    ("f", 0x0066, glyph_f),
    ("g", 0x0067, glyph_g),
    ("h", 0x0068, glyph_h),
    ("i", 0x0069, glyph_i),
    ("j", 0x006A, glyph_j),
    ("k", 0x006B, glyph_k),
    ("l", 0x006C, glyph_l),
    ("m", 0x006D, glyph_m),
    ("n", 0x006E, glyph_n),
    ("o", 0x006F, glyph_o),
    ("p", 0x0070, glyph_p),
    ("q", 0x0071, glyph_q),
    ("r", 0x0072, glyph_r),
    ("s", 0x0073, glyph_s),
    ("t", 0x0074, glyph_t),
    ("u", 0x0075, glyph_u),
    ("v", 0x0076, glyph_v),
    ("w", 0x0077, glyph_w),
    ("x", 0x0078, glyph_x),
    ("y", 0x0079, glyph_y),
    ("z", 0x007A, glyph_z),
    ("braceleft", 0x007B, glyph_braceleft),
    ("bar", 0x007C, glyph_bar),
    ("braceright", 0x007D, glyph_braceright),
    ("asciitilde", 0x007E, glyph_asciitilde),
    ("degree", 0x00B0, glyph_degree),
    ("periodcentered", 0x00B7, glyph_periodcentered),
    ("multiply", 0x00D7, glyph_multiply),
    ("endash", 0x2013, glyph_endash),
    ("emdash", 0x2014, glyph_emdash),
    ("quoteleft", 0x2018, glyph_quoteleft),
    ("quoteright", 0x2019, glyph_quoteright),
    ("quotedblleft", 0x201C, glyph_quotedblleft),
    ("quotedblright", 0x201D, glyph_quotedblright),
    ("ellipsis", 0x2026, glyph_ellipsis),
]


def _clean_ring(coords: Sequence[Pt]) -> list[Pt]:
    """Strip closing duplicate, micro-edges, and exact collinear points."""
    pts = list(coords[:-1])
    dedup: list[Pt] = []
    for p in pts:
        if not dedup or math.hypot(p[0] - dedup[-1][0], p[1] - dedup[-1][1]) > 0.35:
            dedup.append(p)
    while len(dedup) > 2 and math.hypot(dedup[0][0] - dedup[-1][0], dedup[0][1] - dedup[-1][1]) <= 0.35:
        dedup.pop()
    if len(dedup) < 3:
        return dedup

    cleaned: list[Pt] = []
    n = len(dedup)
    for i in range(n):
        p0 = dedup[(i - 1) % n]
        p1 = dedup[i]
        p2 = dedup[(i + 1) % n]
        vx, vy = p2[0] - p0[0], p2[1] - p0[1]
        vl = math.hypot(vx, vy)
        if vl < 1e-6:
            continue
        perp = abs((p1[0] - p0[0]) * vy - (p1[1] - p0[1]) * vx) / vl
        dot = (p1[0] - p0[0]) * (p2[0] - p1[0]) + (p1[1] - p0[1]) * (p2[1] - p1[1])
        if perp < 0.08 and dot > 0:
            continue
        cleaned.append(p1)
    return cleaned if len(cleaned) >= 3 else dedup


def _turn_angle_deg(p0: Pt, p1: Pt, p2: Pt) -> float:
    ax, ay = p1[0] - p0[0], p1[1] - p0[1]
    bx, by = p2[0] - p1[0], p2[1] - p1[1]
    la = math.hypot(ax, ay)
    lb = math.hypot(bx, by)
    if la < 1e-6 or lb < 1e-6:
        return 0.0
    cos_t = max(-1.0, min(1.0, (ax * bx + ay * by) / (la * lb)))
    return math.degrees(math.acos(cos_t))


def _detect_corners(pts: list[Pt]) -> list[int]:
    n = len(pts)
    corners: list[int] = []
    for i in range(n):
        p0 = pts[(i - 1) % n]
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        ang = _turn_angle_deg(p0, p1, p2)
        l_in = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        l_out = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        if ang >= 13.0 or ((l_in >= 26.0 or l_out >= 26.0) and ang >= 2.2):
            corners.append(i)
    if not corners:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        cand = {xs.index(min(xs)), xs.index(max(xs)), ys.index(min(ys)), ys.index(max(ys))}
        corners = sorted(cand)
    return corners


def _max_line_err(pts: Sequence[Pt]) -> tuple[float, int]:
    p0, p1 = pts[0], pts[-1]
    vx, vy = p1[0] - p0[0], p1[1] - p0[1]
    vl = math.hypot(vx, vy)
    best_e = 0.0
    best_i = 0
    for i in range(1, len(pts) - 1):
        if vl < 1e-6:
            d = math.hypot(pts[i][0] - p0[0], pts[i][1] - p0[1])
        else:
            d = abs((pts[i][0] - p0[0]) * vy - (pts[i][1] - p0[1]) * vx) / vl
        if d > best_e:
            best_e = d
            best_i = i
    return best_e, best_i


def _try_fit_single_quad(pts: Sequence[Pt]) -> tuple[Pt, float, int] | None:
    p0, p2 = pts[0], pts[-1]
    chord = math.hypot(p2[0] - p0[0], p2[1] - p0[1])
    if chord < 2.0 or len(pts) < 3:
        return None

    t0x, t0y = pts[1][0] - p0[0], pts[1][1] - p0[1]
    for q in pts[1:]:
        dx, dy = q[0] - p0[0], q[1] - p0[1]
        if math.hypot(dx, dy) >= 5.0:
            t0x, t0y = dx, dy
            break
    t1x, t1y = p2[0] - pts[-2][0], p2[1] - pts[-2][1]
    for q in reversed(pts[:-1]):
        dx, dy = p2[0] - q[0], p2[1] - q[1]
        if math.hypot(dx, dy) >= 5.0:
            t1x, t1y = dx, dy
            break

    l0 = math.hypot(t0x, t0y)
    l1 = math.hypot(t1x, t1y)
    if l0 < 1e-6 or l1 < 1e-6:
        return None
    t0x /= l0
    t0y /= l0
    t1x /= l1
    t1y /= l1

    det = t0x * t1y - t0y * t1x
    if abs(det) < 1e-3:
        return None
    dx, dy = p2[0] - p0[0], p2[1] - p0[1]
    s = (dx * t1y - dy * t1x) / det
    u = (t0x * dy - t0y * dx) / det
    if s <= 0.5 or u <= 0.5 or s > chord * 1.6 or u > chord * 1.6:
        return None
    ctrl = (p0[0] + s * t0x, p0[1] + s * t0y)

    cum = [0.0]
    for i in range(1, len(pts)):
        cum.append(cum[-1] + math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]))
    total = cum[-1] or 1.0
    max_err = 0.0
    worst_i = len(pts) // 2
    for i in range(1, len(pts) - 1):
        t = cum[i] / total
        px, py = pts[i]
        for _ in range(3):
            mt = 1.0 - t
            bx = mt * mt * p0[0] + 2.0 * mt * t * ctrl[0] + t * t * p2[0]
            by = mt * mt * p0[1] + 2.0 * mt * t * ctrl[1] + t * t * p2[1]
            dbx = 2.0 * mt * (ctrl[0] - p0[0]) + 2.0 * t * (p2[0] - ctrl[0])
            dby = 2.0 * mt * (ctrl[1] - p0[1]) + 2.0 * t * (p2[1] - ctrl[1])
            denom = dbx * dbx + dby * dby
            if denom < 1e-8:
                break
            dt = ((bx - px) * dbx + (by - py) * dby) / denom
            t = max(0.0, min(1.0, t - dt))
        mt = 1.0 - t
        bx = mt * mt * p0[0] + 2.0 * mt * t * ctrl[0] + t * t * p2[0]
        by = mt * mt * p0[1] + 2.0 * mt * t * ctrl[1] + t * t * p2[1]
        err = math.hypot(bx - px, by - py)
        if err > max_err:
            max_err = err
            worst_i = i
    return ctrl, max_err, worst_i


def _fit_qchain(pts: Sequence[Pt], tol: float = 0.85, depth: int = 0) -> list[tuple]:
    """Fit a chain of smooth points into minimal ('L', p2) / ('Q', ctrl, p2) commands."""
    if len(pts) <= 2:
        return [("L", pts[-1])]
    line_err, line_worst = _max_line_err(pts)
    if line_err <= 0.65:
        return [("L", pts[-1])]
    fit = _try_fit_single_quad(pts)
    if fit is not None:
        ctrl, err, worst_i = fit
        if err <= tol:
            return [("Q", ctrl, pts[-1])]
        split_i = worst_i
    else:
        split_i = line_worst
    if depth >= 6 or len(pts) <= 4:
        return [("L", p) for p in pts[1:]]
    split_i = max(1, min(len(pts) - 2, split_i))
    return _fit_qchain(pts[: split_i + 1], tol, depth + 1) + _fit_qchain(pts[split_i:], tol, depth + 1)


def _ring_to_tt_commands(coords: Sequence[Pt]) -> list[tuple]:
    pts = _clean_ring(coords)
    if len(pts) < 3:
        return []
    corners = _detect_corners(pts)
    n = len(pts)
    cmds: list[tuple] = [("M", pts[corners[0]])]
    for k in range(len(corners)):
        i0 = corners[k]
        i1 = corners[(k + 1) % len(corners)]
        chain: list[Pt] = []
        idx = i0
        while True:
            chain.append(pts[idx])
            if idx == i1:
                break
            idx = (idx + 1) % n
        cmds.extend(_fit_qchain(chain))
    return cmds


def _iter_oriented_polys(geom) -> Iterable[Polygon]:
    if geom is None or geom.is_empty:
        return
    if isinstance(geom, Polygon):
        if geom.area > 1.0:
            yield orient(geom, sign=-1.0)
    elif isinstance(geom, MultiPolygon):
        for g in geom.geoms:
            if g.area > 1.0:
                yield orient(g, sign=-1.0)
    else:
        for g in getattr(geom, "geoms", []):
            yield from _iter_oriented_polys(g)


def geom_to_ttglyph(geom, glyph_set=None):
    """Compile a Shapely geometry into a TrueType Glyph with CW outer / CCW inner contours."""
    pen = TTGlyphPen(glyph_set)
    for poly in _iter_oriented_polys(geom):
        for ring in [poly.exterior] + list(poly.interiors):
            cmds = _ring_to_tt_commands(ring.coords)
            if not cmds:
                continue
            p0 = (int(round(cmds[0][1][0])), int(round(cmds[0][1][1])))
            pen.moveTo(p0)
            last = p0
            for cmd in cmds[1:]:
                if cmd[0] == "L":
                    p = (int(round(cmd[1][0])), int(round(cmd[1][1])))
                    if p != last:
                        pen.lineTo(p)
                        last = p
                elif cmd[0] == "Q":
                    c = (int(round(cmd[1][0])), int(round(cmd[1][1])))
                    p = (int(round(cmd[2][0])), int(round(cmd[2][1])))
                    if p != last:
                        if c == last or c == p:
                            pen.lineTo(p)
                        else:
                            pen.qCurveTo(c, p)
                        last = p
            pen.closePath()
    return pen.glyph()


KERNING_PAIRS: dict[tuple[str, str], int] = {
    ("one", "five"): -12,
    ("one", "zero"): -14,
    ("one", "four"): -14,
    ("one", "six"): -10,
    ("one", "eight"): -10,
    ("one", "nine"): -12,
    ("one", "comma"): -22,
    ("one", "period"): -22,
    ("two", "comma"): -10,
    ("two", "period"): -10,
    ("three", "comma"): -12,
    ("three", "period"): -12,
    ("five", "comma"): -14,
    ("five", "period"): -14,
    ("zero", "comma"): -10,
    ("zero", "period"): -10,
    ("comma", "five"): -14,
    ("comma", "zero"): -10,
    ("comma", "one"): -18,
    ("comma", "two"): -8,
    ("comma", "three"): -8,
    ("comma", "seven"): -26,
    ("four", "five"): -12,
    ("four", "seven"): -16,
    ("four", "one"): -12,
    ("seven", "four"): -48,
    ("seven", "zero"): -20,
    ("seven", "six"): -24,
    ("seven", "two"): -18,
    ("seven", "comma"): -68,
    ("seven", "period"): -68,
    ("slash", "four"): -48,
    ("slash", "zero"): -24,
    ("slash", "six"): -24,
    ("slash", "one"): -16,
    ("slash", "two"): -18,
    ("slash", "three"): -18,
    ("slash", "five"): -20,
    ("slash", "eight"): -20,
    ("slash", "nine"): -18,
    ("two", "slash"): -14,
    ("five", "slash"): -14,
    ("seven", "slash"): -22,
    ("multiply", "four"): -22,
    ("multiply", "one"): -16,
    ("multiply", "seven"): -18,
    ("A", "V"): -56,
    ("V", "A"): -56,
    ("A", "W"): -44,
    ("W", "A"): -44,
    ("A", "Y"): -52,
    ("Y", "A"): -52,
    ("A", "T"): -46,
    ("T", "A"): -46,
    ("A", "v"): -24,
    ("A", "w"): -20,
    ("A", "y"): -24,
    ("L", "L"): -12,
    ("L", "I"): -10,
    ("L", "T"): -48,
    ("L", "V"): -50,
    ("L", "W"): -38,
    ("L", "Y"): -54,
    ("L", "y"): -26,
    ("L", "v"): -22,
    ("T", "exclam"): -20,
    ("T", "a"): -38,
    ("T", "o"): -40,
    ("T", "e"): -40,
    ("T", "c"): -38,
    ("T", "r"): -32,
    ("T", "s"): -30,
    ("T", "u"): -28,
    ("T", "y"): -28,
    ("T", "w"): -24,
    ("T", "period"): -55,
    ("T", "comma"): -55,
    ("V", "a"): -36,
    ("V", "e"): -36,
    ("V", "o"): -38,
    ("V", "r"): -28,
    ("V", "u"): -24,
    ("V", "period"): -60,
    ("V", "comma"): -60,
    ("W", "a"): -32,
    ("W", "e"): -32,
    ("W", "o"): -34,
    ("W", "r"): -24,
    ("W", "period"): -48,
    ("W", "comma"): -48,
    ("Y", "a"): -44,
    ("Y", "e"): -44,
    ("Y", "o"): -46,
    ("Y", "u"): -34,
    ("Y", "p"): -34,
    ("Y", "period"): -64,
    ("Y", "comma"): -64,
    ("F", "a"): -28,
    ("F", "e"): -26,
    ("F", "o"): -28,
    ("F", "r"): -20,
    ("F", "period"): -62,
    ("F", "comma"): -62,
    ("P", "a"): -20,
    ("P", "e"): -18,
    ("P", "o"): -18,
    ("P", "A"): -42,
    ("P", "period"): -74,
    ("P", "comma"): -74,
    ("R", "a"): -12,
    ("R", "o"): -14,
    ("R", "e"): -14,
    ("R", "u"): -12,
    ("R", "y"): -16,
    ("K", "o"): -22,
    ("K", "e"): -22,
    ("K", "u"): -18,
    ("K", "y"): -20,
    ("D", "e"): -12,
    ("D", "o"): -10,
    ("D", "A"): -24,
    ("D", "V"): -26,
    ("D", "Y"): -30,
    ("O", "A"): -20,
    ("O", "V"): -22,
    ("O", "Y"): -26,
    ("C", "l"): -8,
    ("G", "l"): -8,
    ("S", "t"): -10,
    ("S", "h"): -6,
    ("S", "w"): -14,
    ("S", "u"): -8,
    ("r", "a"): -16,
    ("r", "e"): -14,
    ("r", "o"): -16,
    ("r", "c"): -14,
    ("r", "d"): -14,
    ("r", "g"): -12,
    ("r", "y"): -12,
    ("r", "period"): -42,
    ("r", "comma"): -42,
    ("f", "a"): -16,
    ("f", "o"): -16,
    ("f", "e"): -14,
    ("f", "f"): -24,
    ("f", "i"): -10,
    ("f", "l"): -8,
    ("f", "s"): -12,
    ("f", "t"): -10,
    ("v", "a"): -18,
    ("v", "e"): -18,
    ("v", "o"): -18,
    ("v", "period"): -44,
    ("v", "comma"): -44,
    ("w", "a"): -16,
    ("w", "e"): -16,
    ("w", "o"): -16,
    ("w", "d"): -12,
    ("w", "period"): -38,
    ("w", "comma"): -38,
    ("y", "a"): -16,
    ("y", "e"): -16,
    ("y", "o"): -18,
    ("y", "s"): -10,
    ("y", "period"): -44,
    ("y", "comma"): -44,
    ("h", "y"): -8,
    ("b", "y"): -12,
    ("j", "a"): -12,
    ("k", "e"): -16,
    ("k", "o"): -18,
    ("a", "v"): -16,
    ("a", "w"): -14,
    ("a", "y"): -16,
    ("e", "v"): -14,
    ("e", "w"): -12,
    ("e", "y"): -14,
    ("o", "v"): -16,
    ("o", "w"): -14,
    ("o", "y"): -16,
    ("t", "o"): -12,
    ("t", "e"): -10,
    ("t", "a"): -10,
    ("d", "j"): -8,
}


def build_hud_font(out_path: Path) -> TTFont:
    glyph_order: list[str] = []
    cmap: dict[int, str] = {}
    glyf_map: dict[str, object] = {}
    raw_advances: dict[str, int] = {}

    for gname, cp, builder in GLYPH_SPECS:
        adv, geom = builder()
        glyph_order.append(gname)
        if cp is not None:
            cmap[cp] = gname
        raw_advances[gname] = int(round(adv))
        glyf_map[gname] = geom_to_ttglyph(geom)

    fb = FontBuilder(UPM, isTTF=True)
    fb.setupGlyphOrder(glyph_order)
    fb.setupCharacterMap(cmap)
    fb.setupGlyf(glyf_map)

    glyf_table = fb.font["glyf"]
    metrics: dict[str, tuple[int, int]] = {}
    for gname in glyph_order:
        g = glyf_table[gname]
        g.recalcBounds(glyf_table)
        lsb = int(g.xMin) if g.numberOfContours != 0 else 0
        metrics[gname] = (raw_advances[gname], lsb)
    fb.setupHorizontalMetrics(metrics)

    fb.setupHorizontalHeader(ascent=HHEA_ASCENT, descent=HHEA_DESCENT, lineGap=HHEA_LINEGAP)

    fb.setupNameTable({
        "familyName": "M3teCrystal HUD",
        "styleName": "SemiBold",
        "uniqueFontIdentifier": "1.000;M3TE;M3teCrystal-HUD-SemiBold",
        "fullName": "M3teCrystal HUD SemiBold",
        "version": "Version 1.000",
        "psName": "M3teCrystal-HUD",
        "manufacturer": "M3te Crystal Foundry",
        "designer": "M3te Crystal Foundry",
        "description": "Bespoke emerald-cut fairytale-jewel lapidary HUD typeface for m3te.",
    })

    fb.setupOS2(
        version=4,
        sTypoAscender=HHEA_ASCENT,
        sTypoDescender=HHEA_DESCENT,
        sTypoLineGap=HHEA_LINEGAP,
        usWinAscent=WIN_ASCENT,
        usWinDescent=WIN_DESCENT,
        sxHeight=XH,
        sCapHeight=CAP,
        usWeightClass=600,
        usWidthClass=5,
        fsType=0,
        fsSelection=0x00C0,  # REGULAR | USE_TYPO_METRICS
        achVendID="M3TE",
    )

    fb.setupPost(italicAngle=0.0, underlinePosition=-100, underlineThickness=58, isFixedPitch=0)
    fb.setupHead(unitsPerEm=UPM, flags=0x000B, macStyle=0, created=3880000000, modified=3880000000)
    fb.setupMaxp()

    gasp = newTable("gasp")
    gasp.version = 1
    gasp.gaspRange = {0xFFFF: 0x000A}  # GASP_DOGRAY | GASP_SYMMETRIC_SMOOTHING
    fb.font["gasp"] = gasp

    kern_table = newTable("kern")
    kern_table.version = 0
    subtable = KernTable_format_0(apple=False)
    subtable.version = 0
    subtable.format = 0
    subtable.coverage = 1
    valid_names = set(glyph_order)
    subtable.kernTable = {
        (a, b): v for (a, b), v in KERNING_PAIRS.items() if a in valid_names and b in valid_names
    }
    kern_table.kernTables = [subtable]
    fb.font["kern"] = kern_table

    _attach_gpos_kern(fb.font, subtable.kernTable)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fb.save(str(out_path))
    return TTFont(str(out_path))


def _attach_gpos_kern(font: TTFont, pairs: dict[tuple[str, str], int]) -> None:
    """Attach an OpenType GPOS PairPos 'kern' feature matching the kern format 0 table."""
    builder = PairPosBuilder(font, location=None)
    for (g1, g2), val in pairs.items():
        if val != 0:
            vr1 = otTables.ValueRecord()
            vr1.XAdvance = val
            builder.addGlyphPair(None, g1, vr1, g2, None)
    lookup = builder.build()

    gpos_table = newTable("GPOS")
    gpos = otTables.GPOS()
    gpos.Version = 0x00010000

    def _make_script(tag: str):
        sr = otTables.ScriptRecord()
        sr.ScriptTag = tag
        sr.Script = otTables.Script()
        sr.Script.DefaultLangSys = otTables.DefaultLangSys()
        sr.Script.DefaultLangSys.LookupOrder = None
        sr.Script.DefaultLangSys.ReqFeatureIndex = 0xFFFF
        sr.Script.DefaultLangSys.FeatureIndex = [0]
        sr.Script.LangSysRecord = []
        return sr

    gpos.ScriptList = otTables.ScriptList()
    gpos.ScriptList.ScriptRecord = [_make_script("DFLT"), _make_script("latn")]

    fr = otTables.FeatureRecord()
    fr.FeatureTag = "kern"
    fr.Feature = otTables.Feature()
    fr.Feature.FeatureParams = None
    fr.Feature.LookupListIndex = [0]
    gpos.FeatureList = otTables.FeatureList()
    gpos.FeatureList.FeatureRecord = [fr]

    gpos.LookupList = otTables.LookupList()
    gpos.LookupList.Lookup = [lookup]

    gpos_table.table = gpos
    font["GPOS"] = gpos_table


def _flatten_tt_contour(pts: list[tuple[int, int]], on_curve: list[bool], steps: int = 12) -> list[Pt]:
    """Flatten a TrueType contour (expanding implied midpoints) into a polygon ring."""
    n = len(pts)
    if n == 0:
        return []
    expanded: list[tuple[Pt, bool]] = []
    for i in range(n):
        p = (float(pts[i][0]), float(pts[i][1]))
        on = bool(on_curve[i])
        p_next = (float(pts[(i + 1) % n][0]), float(pts[(i + 1) % n][1]))
        on_next = bool(on_curve[(i + 1) % n])
        expanded.append((p, on))
        if not on and not on_next:
            expanded.append(((0.5 * (p[0] + p_next[0]), 0.5 * (p[1] + p_next[1])), True))

    first_on = next((i for i, (_, on) in enumerate(expanded) if on), 0)
    expanded = expanded[first_on:] + expanded[:first_on]

    out: list[Pt] = []
    m = len(expanded)
    i = 0
    while i < m:
        p0, _ = expanded[i]
        nxt_p, nxt_on = expanded[(i + 1) % m]
        if nxt_on:
            out.append(p0)
            i += 1
        else:
            p2, _ = expanded[(i + 2) % m]
            out.extend(_quad_pts(p0, nxt_p, p2, steps=steps))
            i += 2
    return out


def verify_font(font_path: Path) -> dict:
    font = TTFont(str(font_path))
    assert font.sfntVersion == "\x00\x01\x00\x00", f"Bad sfntVersion: {font.sfntVersion!r}"
    head = font["head"]
    hhea = font["hhea"]
    os2 = font["OS/2"]
    glyf = font["glyf"]
    hmtx = font["hmtx"]
    cmap = font.getBestCmap()

    assert head.unitsPerEm == 1000
    assert os2.version == 4
    assert os2.sCapHeight == 700
    assert os2.sxHeight == 515
    assert (hhea.ascent, hhea.descent, hhea.lineGap) == (800, -200, 0)
    assert (os2.sTypoAscender, os2.sTypoDescender, os2.sTypoLineGap) == (800, -200, 0)
    assert (os2.usWinAscent, os2.usWinDescent) == (860, 220)

    required_cps = list(range(0x0020, 0x007F)) + [
        0x00D7, 0x2014, 0x2013, 0x00B7, 0x00B0, 0x2026, 0x2018, 0x2019, 0x201C, 0x201D
    ]
    missing = [hex(cp) for cp in required_cps if cp not in cmap]
    assert not missing, f"Missing codepoints: {missing}"

    expected_adv = {
        "0": 585, "1": 460, "2": 575, "3": 575, "4": 585,
        "5": 575, "6": 585, "7": 555, "8": 585, "9": 585,
        ",": 250, ".": 250, "/": 400, "+": 560, "×": 560,
        "-": 360, "—": 880, "!": 270, " ": 250,
    }
    for ch, exp in expected_adv.items():
        gname = cmap[ord(ch)]
        actual = hmtx[gname][0]
        assert actual == exp, f"Advance mismatch for {ch!r}: got {actual}, expected {exp}"

    contour_issues: list[str] = []
    total_points = 0
    for gname in font.getGlyphOrder():
        g = glyf[gname]
        adv, lsb = hmtx[gname]
        if g.numberOfContours == 0:
            continue
        assert lsb == g.xMin, f"lsb != xMin for {gname}: {lsb} != {g.xMin}"
        coords, end_pts, flags = g.getCoordinates(glyf)
        total_points += len(coords)
        start = 0
        polys = []
        for ep in end_pts:
            c_pts = list(coords[start : ep + 1])
            c_on = [bool(f & 1) for f in flags[start : ep + 1]]
            flat = _flatten_tt_contour(c_pts, c_on)
            area = sum(
                flat[j][0] * flat[(j + 1) % len(flat)][1] - flat[(j + 1) % len(flat)][0] * flat[j][1]
                for j in range(len(flat))
            ) * 0.5
            p = Polygon(flat)
            if not p.is_valid:
                contour_issues.append(f"{gname}: invalid/self-intersecting contour (area={area:.1f})")
            polys.append((p, area))
            start = ep + 1

        for i, (pi, ai) in enumerate(polys):
            test_pt = Point(pi.exterior.coords[0])
            depth = sum(
                1 for j, (pj, aj) in enumerate(polys)
                if i != j and abs(aj) > abs(ai) and pj.contains(test_pt)
            )
            expected_cw = (depth % 2 == 0)
            if expected_cw and ai >= 0:
                contour_issues.append(f"{gname}: outer contour {i} is CCW (area={ai:.1f})")
            if not expected_cw and ai <= 0:
                contour_issues.append(f"{gname}: hole contour {i} is CW (area={ai:.1f})")

    assert not contour_issues, "Contour issues:\n" + "\n".join(contour_issues)

    w_8888 = hmtx[cmap[ord("8")]][0] * 4
    w_1111 = hmtx[cmap[ord("1")]][0] * 4
    assert w_8888 > w_1111

    kern_count = len(font["kern"].kernTables[0].kernTable)
    return {
        "glyph_count": len(font.getGlyphOrder()),
        "codepoint_count": len(cmap),
        "total_points": total_points,
        "cap_ratio": os2.sCapHeight / head.unitsPerEm,
        "max_digit_adv": max(hmtx[cmap[ord(d)]][0] for d in "0123456789"),
        "w_8888": w_8888,
        "w_1111": w_1111,
        "kern_pairs": kern_count,
        "file_bytes": font_path.stat().st_size,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    out_path = root / "assets" / "fonts" / "M3teCrystal-HUD.ttf"
    build_hud_font(out_path)
    stats = verify_font(out_path)
    print(f"Built {out_path} ({stats['file_bytes']} bytes)")
    for k, v in stats.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
