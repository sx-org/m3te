#!/usr/bin/env python3
"""M3teCrystal-HUD typeface generator.

Generates assets/fonts/M3teCrystal-HUD.ttf, a crisp fairytale-jewel lapidary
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

# Lapidary SemiBold contrast (~1.29:1).
VS = 132
HS = 102
DS = 112

LVS = 122
LHS = 94
LDS = 104

# Crisp emerald shoulder factor (0.45 yields taut faceted bevels with subtle optical warmth).
SHOULDER_K = 0.45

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
    bev_x: float = 128.0,
    bev_y: float = 134.0,
    bow_l: float = 13.0,
    bow_r: float = 13.0,
    crown: float = 10.0,
    chin: float = 10.0,
    shoulder_k: float = SHOULDER_K,
    bev_tl: tuple[float, float] | None = None,
    bev_tr: tuple[float, float] | None = None,
    bev_br: tuple[float, float] | None = None,
    bev_bl: tuple[float, float] | None = None,
) -> Polygon:
    """Faceted emerald-cut jewel polygon with taut arched flanks and crisp bevel shoulders."""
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

    if bow_l > 0.1 and (y1 - tly) - (y0 + bly) > 2.0:
        cmds.append(("Q", (x0 - bow_l, cy), (x0 + bow_l, y1 - tly)))
    else:
        cmds.append(("L", (x0, y1 - tly)))

    if tlx > 1.0 and tly > 1.0:
        cmds.append(("Q", (x0 + shoulder_k * tlx, y1 - shoulder_k * tly), (x0 + tlx, y1 - crown)))
    else:
        cmds.append(("L", (x0 + tlx, y1 - crown)))

    if crown > 0.1 and (x1 - trx) - (x0 + tlx) > 2.0:
        cmds.append(("Q", (cx, y1 + crown), (x1 - trx, y1 - crown)))
    else:
        cmds.append(("L", (x1 - trx, y1)))

    if trx > 1.0 and try_ > 1.0:
        cmds.append(("Q", (x1 - shoulder_k * trx, y1 - shoulder_k * try_), (x1 - bow_r, y1 - try_)))
    else:
        cmds.append(("L", (x1 - bow_r, y1 - try_)))

    if bow_r > 0.1 and (y1 - try_) - (y0 + bry) > 2.0:
        cmds.append(("Q", (x1 + bow_r, cy), (x1 - bow_r, y0 + bry)))
    else:
        cmds.append(("L", (x1, y0 + bry)))

    if brx > 1.0 and bry > 1.0:
        cmds.append(("Q", (x1 - shoulder_k * brx, y0 + shoulder_k * bry), (x1 - brx, y0 + chin)))
    else:
        cmds.append(("L", (x1 - brx, y0 + chin)))

    if chin > 0.1 and (x1 - brx) - (x0 + blx) > 2.0:
        cmds.append(("Q", (cx, y0 - chin), (x0 + blx, y0 + chin)))
    else:
        cmds.append(("L", (x0 + blx, y0)))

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
    bow: float = 13.0,
    crown: float = 10.0,
    k: float = SHOULDER_K,
) -> tuple[float, float]:
    """Compute inner shoulder offsets maintaining uniform diagonal wall thickness diag_t."""
    if bev_x <= 1.0 or bev_y <= 1.0:
        return (0.0, 0.0)
    hyp = math.hypot(bev_x, bev_y)
    mx_out = 0.25 * (bow + bev_x) + 0.5 * k * bev_x
    my_out = 0.25 * (crown + bev_y) + 0.5 * k * bev_y
    rhs = diag_t * hyp - (vs - mx_out) * bev_y - (hs - my_out) * bev_x
    coeff = 0.25 + 0.5 * k
    scale = max(0.18, rhs / (2.0 * coeff * bev_x * bev_y))
    return (max(16.0, scale * bev_x), max(16.0, scale * bev_y))


def emerald_ring(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    vs_l: float = VS,
    vs_r: float | None = None,
    hs_t: float = HS,
    hs_b: float | None = None,
    bev_x: float = 130.0,
    bev_y: float = 136.0,
    bow_l: float = 13.0,
    bow_r: float = 13.0,
    crown: float = 10.0,
    chin: float = 10.0,
    diag_t: float = DS,
    shoulder_k: float = SHOULDER_K,
    flat_left: bool = False,
    flat_right: bool = False,
) -> Polygon:
    """Hollow emerald-cut jewel ring with uniform diagonal wall thickness."""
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

    ib_tl = (12.0, 12.0) if flat_left else _inner_bevel(bev_x, bev_y, vs_l, hs_t, diag_t, bow_l, crown, shoulder_k)
    ib_bl = (12.0, 12.0) if flat_left else _inner_bevel(bev_x, bev_y, vs_l, hb, diag_t, bow_l, chin, shoulder_k)
    ib_tr = (12.0, 12.0) if flat_right else _inner_bevel(bev_x, bev_y, vr, hs_t, diag_t, bow_r, crown, shoulder_k)
    ib_br = (12.0, 12.0) if flat_right else _inner_bevel(bev_x, bev_y, vr, hb, diag_t, bow_r, chin, shoulder_k)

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
        bow_l=0.0 if flat_left else min(9.0, bow_l * 0.65),
        bow_r=0.0 if flat_right else min(9.0, bow_r * 0.65),
        crown=min(7.0, crown * 0.72),
        chin=min(7.0, chin * 0.72),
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
    waist: float = 4.5,
    fl_bl: float = 20.0,
    fl_br: float = 20.0,
    fl_tl: float = 20.0,
    fl_tr: float = 20.0,
    bev_b: float = 10.0,
    bev_t: float = 10.0,
    chisel_tl_deg: float = 0.0,
    chisel_tl_spur: float = 15.0,
) -> Polygon:
    """Crystal column with sculptural waist and firm chiseled wedge spurs."""
    h = y1 - y0
    cy = 0.5 * (y0 + y1)
    hw = 0.5 * w
    mw = hw - waist
    flare_len = min(104.0, h * 0.24)

    x_bl_tip = cx - hw - fl_bl
    x_br_tip = cx + hw + fl_br
    bb_l = min(bev_b, fl_bl + 3.0) if fl_bl > 0 else 0.0
    bb_r = min(bev_b, fl_br + 3.0) if fl_br > 0 else 0.0

    x_tl_tip = cx - hw - fl_tl
    x_tr_tip = cx + hw + fl_tr
    bt_l = min(bev_t, fl_tl + 3.0) if fl_tl > 0 else 0.0
    bt_r = min(bev_t, fl_tr + 3.0) if fl_tr > 0 else 0.0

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
        cmds.append(("L", (cx + hw - 3.0, y1)))
        cmds.append(("L", (cx + hw + 2.0, y1 - 5.0)))
        y_mid_r = 0.5 * (y1 - 5.0 + y0 + bb_r)
        cmds.append(("Q", (cx + mw, y_mid_r), (x_br_tip, y0 + bb_r)))
    else:
        y_lb = y0 + bb_l
        y_lt = y1 - bt_l
        cmds.append(("Q", (cx - hw + waist * 0.45, y_lb + flare_len * 0.42), (cx - mw, cy)))
        cmds.append(("Q", (cx - hw + waist * 0.45, y_lt - flare_len * 0.42), (x_tl_tip, y_lt)))
        if bt_l > 0.5:
            cmds.append(("L", (x_tl_tip + bt_l, y1)))
        cmds.append(("L", (x_tr_tip - bt_r, y1)))
        if bt_r > 0.5:
            cmds.append(("L", (x_tr_tip, y1 - bt_r)))
        y_rt = y1 - bt_r
        y_rb = y0 + bb_r
        cmds.append(("Q", (cx + hw - waist * 0.45, y_rt - flare_len * 0.42), (cx + mw, cy)))
        cmds.append(("Q", (cx + hw - waist * 0.45, y_rb + flare_len * 0.42), (x_br_tip, y_rb)))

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
    beak_w: float = 78.0,
) -> Polygon:
    """Horizontal crystal bar with sharp faceted bevels or crystal beaks."""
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
            pts.append((x0 + beak_w * 0.42, y1 + lift_l))
            pts.append((x0 + beak_w, y1))
        else:
            if bev_tl > 0.5:
                pts.append((x0, y1 - bev_tl))
                pts.append((x0 + bev_tl, y1))
            else:
                pts.append((x0, y1))

    if lift_r > 0.5:
        pts.append((x1 - beak_w, y1))
        pts.append((x1 - beak_w * 0.34, y1 + lift_r))
        pts.append((x1 + 5.0, y1 + lift_r - 8.0))
        pts.append((x1, y0 + bev_br))
    else:
        if bev_tr > 0.5:
            pts.append((x1 - bev_tr, y1))
            pts.append((x1, y1 - bev_tr))
        else:
            pts.append((x1, y1))
        if drop_r > 0.5:
            pts.append((x1, y0 - drop_r))
            pts.append((x1 - beak_w * 0.42, y0 - drop_r))
            pts.append((x1 - beak_w, y0))
        else:
            if bev_br > 0.5:
                pts.append((x1, y0 + bev_br))
                pts.append((x1 - bev_br, y0))
            else:
                pts.append((x1, y0))

    if drop_l > 0.5:
        pts.append((x0 + beak_w, y0))
        pts.append((x0 + beak_w * 0.42, y0 - drop_l))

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

    p0, hw0 = pts_s[0], 0.5 * ws_s[0]
    t0x, t0y = pts_s[1][0] - p0[0], pts_s[1][1] - p0[1]
    l0 = math.hypot(t0x, t0y) or 1.0
    t0x, t0y = t0x / l0, t0y / l0
    n0x, n0y = -t0y, t0x
    l_start = (p0[0] + hw0 * n0x + sk_s * hw0 * t0x, p0[1] + hw0 * n0y + sk_s * hw0 * t0y)
    r_start = (p0[0] - hw0 * n0x - sk_s * hw0 * t0x, p0[1] - hw0 * n0y - sk_s * hw0 * t0y)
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


def lozenge(cx: float, cy: float, w: float = 148.0, h: float | None = None) -> Polygon:
    """Four-point faceted crystal diamond lozenge."""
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
        42, BASE_OVER, 558, CAP_OVER,
        vs_l=130, vs_r=130, hs_t=102, hs_b=102,
        bev_x=136, bev_y=142, bow_l=13, bow_r=13, crown=10, chin=10, diag_t=112,
    )
    return 600, g


def glyph_1() -> tuple[int, Polygon]:
    cx = 256.0
    stem_w = 132.0
    hw = stem_w * 0.5
    stem = _path_poly([
        ("M", (cx - hw - 14, 68)),
        ("Q", (cx - hw + 6, 340), (cx - hw, 610)),
        ("L", (cx - hw, 646)),
        ("L", (cx + 16, CAP_OVER)),
        ("L", (cx + hw, CAP - 14)),
        ("Q", (cx + hw - 6, 340), (cx + hw + 14, 68)),
        ("L", (cx - hw - 14, 68)),
    ])
    nose_tan = math.tan(math.radians(34.0))
    nx0 = 76.0
    ny_top = CAP_OVER - nose_tan * ((cx + 16) - nx0)
    nose = _poly([
        (cx + 16, CAP_OVER),
        (nx0, ny_top),
        (nx0 + 22, ny_top - 84),
        (cx - hw + 10, ny_top - 84 + nose_tan * ((cx - hw + 10) - (nx0 + 22))),
        (cx + 26, CAP - 36),
    ])
    foot_l = cx - hw - 64.0
    foot_r = cx + hw + 64.0
    foot = _poly([
        (foot_l + 10, 0),
        (foot_l, 10),
        (foot_l, 56),
        (foot_l + 36, 92),
        (foot_r - 36, 92),
        (foot_r, 56),
        (foot_r, 10),
        (foot_r - 10, 0),
    ])
    return 475, _union(stem, nose, foot)


def glyph_2() -> tuple[int, Polygon]:
    top_ring = emerald_ring(
        52, 274, 538, CAP_OVER,
        vs_l=124, vs_r=132, hs_t=102, hs_b=102,
        bev_x=130, bev_y=130, bow_l=12, bow_r=13, crown=10, chin=7, diag_t=112,
    )
    crest = _diff(top_ring, radial_wedge(295.0, 492.0, 172.0, 342.0))
    diag = stroked_quad((466, 464), (354, 290), (108, 56), w0=126, w_mid=118, w1=120)
    diag = _inter(diag, rect(50, 0, 544, 548))
    base = crystal_bar(50, 0, 540, 104, bev_bl=0, bev_br=10, lift_r=36, beak_w=82)
    toe = _poly([(50, 0), (50, 82), (186, 180), (242, 104), (178, 0)])
    return 590, _union(crest, diag, base, toe)


def glyph_3() -> tuple[int, Polygon]:
    upper = emerald_ring(
        72, 324, 518, CAP_OVER,
        vs_l=122, vs_r=130, hs_t=100, hs_b=90,
        bev_x=120, bev_y=116, bow_l=11, bow_r=12, crown=10, chin=6, diag_t=110,
    )
    lower = emerald_ring(
        44, BASE_OVER, 546, 418,
        vs_l=124, vs_r=132, hs_t=90, hs_b=102,
        bev_x=130, bev_y=126, bow_l=12, bow_r=13, crown=6, chin=10, diag_t=112,
    )
    upper = _diff(upper, radial_wedge(295.0, 520.0, 154.0, 250.0))
    lower = _diff(lower, radial_wedge(295.0, 198.0, 110.0, 198.0))
    waist = _poly([
        (206, 370),
        (248, 416),
        (428, 416),
        (468, 370),
        (430, 324),
        (248, 324),
    ])
    return 590, _union(upper, lower, waist)


def glyph_4() -> tuple[int, Polygon]:
    sx = 392.0
    stem = crystal_stem(sx, 0, CAP_OVER, w=132, waist=4.0, fl_bl=26, fl_br=26, fl_tl=0, fl_tr=0, bev_b=10, bev_t=0)
    spire_mask = _poly([
        (sx - 86, 0),
        (sx - 86, 650),
        (sx - 12, CAP_OVER),
        (sx + 66, CAP - 12),
        (sx + 100, 0),
    ])
    stem = _inter(stem, spire_mask)
    diag = _poly([
        (42, 224),
        (42, 302),
        (sx - 56, CAP_OVER),
        (sx + 18, CAP_OVER),
        (sx - 48, 534),
        (178, 294),
        (178, 214),
        (56, 214),
    ])
    bar = crystal_bar(42, 214, 554, 316, bev_bl=9, bev_tr=10, bev_br=10)
    return 600, _union(stem, diag, bar)


def glyph_5() -> tuple[int, Polygon]:
    roof = crystal_bar(92, 598, 514, CAP, bev_tl=10, lift_r=18, beak_w=96)
    l_stem = _poly([
        (92, CAP - 10),
        (212, CAP - 10),
        (196, 392),
        (78, 372),
    ])
    belly = emerald_ring(
        46, BASE_OVER, 546, 482,
        vs_l=124, vs_r=132, hs_t=98, hs_b=102,
        bev_x=128, bev_y=126, bow_l=12, bow_r=13, crown=8, chin=10, diag_t=112,
    )
    belly = _diff(belly, radial_wedge(296.0, 226.0, 128.0, 198.0))
    join = _poly([
        (78, 372),
        (134, 456),
        (220, 482),
        (264, 482),
        (264, 390),
        (196, 384),
    ])
    return 590, _union(roof, l_stem, belly, join)


def _glyph_6_geom() -> Polygon:
    outer_solid = emerald_bowl(
        42, BASE_OVER, 558, CAP_OVER,
        bev_x=136, bev_y=140, bow_l=13, bow_r=13, crown=10, chin=10,
    )
    outer_full = emerald_ring(
        42, BASE_OVER, 558, CAP_OVER,
        vs_l=130, vs_r=132, hs_t=102, hs_b=102,
        bev_x=136, bev_y=140, bow_l=13, bow_r=13, crown=10, chin=10, diag_t=112,
    )
    outer_open = _diff(outer_full, radial_wedge(300.0, 470.0, -36.0, 52.0))

    arch = smooth_ribbon(
        spine=[
            (108, 276),
            (154, 368),
            (242, 422),
            (340, 432),
            (432, 398),
            (488, 320),
            (496, 224),
        ],
        widths=[124, 110, 98, 98, 112, 126, 132],
        start_skew=0.0,
        end_skew=0.0,
    )
    arch_clipped = _inter(arch, outer_solid)
    return _union(outer_open, arch_clipped)


def glyph_6() -> tuple[int, Polygon]:
    return 600, _glyph_6_geom()


def glyph_9() -> tuple[int, Polygon]:
    g6 = _glyph_6_geom()
    return 600, shp_rotate(g6, 180.0, origin=(300.0, 350.0))


def glyph_7() -> tuple[int, Polygon]:
    top = crystal_bar(48, 598, 524, CAP, bev_tl=10, bev_tr=10, drop_l=62, beak_w=88)
    diag = stroked_quad((472, 666), (320, 366), (222, 18), w0=132, w_mid=120, w1=124)
    diag = _inter(diag, rect(116, 0, 524, CAP))
    foot = _poly([
        (152, 0),
        (144, 12),
        (164, 54),
        (292, 54),
        (300, 12),
        (288, 0),
    ])
    return 570, _union(top, diag, foot)


def glyph_8() -> tuple[int, Polygon]:
    upper = emerald_ring(
        66, 330, 534, CAP_OVER,
        vs_l=124, vs_r=124, hs_t=98, hs_b=88,
        bev_x=120, bev_y=116, bow_l=12, bow_r=12, crown=10, chin=5, diag_t=108,
    )
    lower = emerald_ring(
        42, BASE_OVER, 558, 414,
        vs_l=130, vs_r=130, hs_t=88, hs_b=102,
        bev_x=130, bev_y=126, bow_l=13, bow_r=13, crown=5, chin=10, diag_t=112,
    )
    waist = _poly([
        (154, 372),
        (194, 414),
        (406, 414),
        (446, 372),
        (406, 328),
        (194, 328),
    ])
    return 600, _union(upper, lower, waist)


def glyph_A() -> tuple[int, Polygon]:
    adv = 665
    cx = adv * 0.5
    leg_l = _poly([
        (38, 0), (30, 12), (62, 74), (cx - 62, CAP_OVER), (cx + 18, CAP_OVER),
        (cx - 6, 526), (206, 66), (222, 12), (208, 0),
    ])
    leg_r = _poly([
        (adv - 38, 0), (adv - 30, 12), (adv - 62, 74), (cx + 62, CAP_OVER), (cx - 18, CAP_OVER),
        (cx + 6, 526), (adv - 206, 66), (adv - 222, 12), (adv - 208, 0),
    ])
    bar = crystal_bar(144, 190, adv - 144, 292)
    return adv, _union(leg_l, leg_r, bar)


def glyph_B() -> tuple[int, Polygon]:
    adv = 640
    stem = crystal_stem(136, 0, CAP, w=132, waist=4.0, fl_bl=22, fl_br=0, fl_tl=22, fl_tr=0, bev_b=10, bev_t=10)
    upper = emerald_ring(
        78, 322, 566, CAP,
        vs_l=124, vs_r=126, hs_t=100, hs_b=92,
        bev_x=120, bev_y=116, bow_l=0, bow_r=12, crown=0, chin=0, diag_t=110, flat_left=True,
    )
    lower = emerald_ring(
        78, 0, 596, 410,
        vs_l=124, vs_r=132, hs_t=92, hs_b=102,
        bev_x=130, bev_y=126, bow_l=0, bow_r=13, crown=0, chin=0, diag_t=112, flat_left=True,
    )
    return adv, _union(stem, upper, lower)


def glyph_C() -> tuple[int, Polygon]:
    adv = 635
    ring = emerald_ring(
        44, BASE_OVER, 602, CAP_OVER,
        vs_l=132, vs_r=126, hs_t=102, hs_b=102,
        bev_x=138, bev_y=142, bow_l=14, bow_r=12, crown=10, chin=10, diag_t=112,
    )
    return adv, _diff(ring, radial_wedge(324.0, 350.0, -38.0, 38.0))


def glyph_D() -> tuple[int, Polygon]:
    adv = 680
    stem = crystal_stem(138, 0, CAP, w=132, waist=4.0, fl_bl=22, fl_br=0, fl_tl=22, fl_tr=0, bev_b=10, bev_t=10)
    bowl = emerald_ring(
        78, 0, 636, CAP,
        vs_l=126, vs_r=132, hs_t=102, hs_b=102,
        bev_x=148, bev_y=152, bow_l=0, bow_r=14, crown=0, chin=0, diag_t=112, flat_left=True,
    )
    return adv, _union(stem, bowl)


def glyph_E() -> tuple[int, Polygon]:
    adv = 590
    stem = crystal_stem(136, 0, CAP, w=132, waist=4.0, fl_bl=22, fl_br=0, fl_tl=22, fl_tr=0, bev_b=10, bev_t=10)
    top = crystal_bar(96, CAP - 102, 540, CAP, bev_tr=10, drop_r=36, beak_w=74)
    mid = crystal_bar(96, 308, 488, 406, bev_tr=12, bev_br=12)
    bot = crystal_bar(96, 0, 548, 102, bev_br=10, lift_r=36, beak_w=76)
    return adv, _union(stem, top, mid, bot)


def glyph_F() -> tuple[int, Polygon]:
    adv = 565
    stem = crystal_stem(136, 0, CAP, w=132, waist=4.0, fl_bl=22, fl_br=22, fl_tl=22, fl_tr=0, bev_b=10, bev_t=10)
    top = crystal_bar(96, CAP - 102, 526, CAP, bev_tr=10, drop_r=38, beak_w=76)
    mid = crystal_bar(96, 304, 476, 402, bev_tr=12, bev_br=12)
    return adv, _union(stem, top, mid)


def glyph_G() -> tuple[int, Polygon]:
    adv = 675
    ring = emerald_ring(
        44, BASE_OVER, 632, CAP_OVER,
        vs_l=132, vs_r=130, hs_t=102, hs_b=102,
        bev_x=138, bev_y=142, bow_l=14, bow_r=13, crown=10, chin=10, diag_t=112,
    )
    body = _diff(ring, radial_wedge(338.0, 368.0, 0.0, 38.0))
    spur = crystal_bar(344, 274, 626, 374, bev_tl=12, bev_bl=12, bev_tr=10)
    return adv, _union(body, spur)


def glyph_H() -> tuple[int, Polygon]:
    adv = 705
    s1 = crystal_stem(138, 0, CAP, w=132, waist=4.0, fl_bl=20, fl_br=20, fl_tl=20, fl_tr=20, bev_b=10, bev_t=10)
    s2 = crystal_stem(adv - 138, 0, CAP, w=132, waist=4.0, fl_bl=20, fl_br=20, fl_tl=20, fl_tr=20, bev_b=10, bev_t=10)
    bar = crystal_bar(138, 304, adv - 138, 406)
    return adv, _union(s1, s2, bar)


def glyph_I() -> tuple[int, Polygon]:
    adv = 330
    cx = adv * 0.5
    return adv, crystal_stem(cx, 0, CAP, w=134, waist=5.0, fl_bl=28, fl_br=28, fl_tl=28, fl_tr=28, bev_b=10, bev_t=10)


def glyph_J() -> tuple[int, Polygon]:
    adv = 510
    stem = crystal_stem(374, 210, CAP, w=132, waist=4.0, fl_bl=0, fl_br=0, fl_tl=22, fl_tr=22, bev_b=0, bev_t=10)
    bowl = emerald_ring(
        44, BASE_OVER, 440, 368,
        vs_l=124, vs_r=132, hs_t=102, hs_b=102,
        bev_x=126, bev_y=128, bow_l=11, bow_r=10, crown=0, chin=10, diag_t=112,
    )
    hook = _diff(bowl, radial_wedge(242.0, 180.0, 52.0, 174.0))
    hook = _inter(hook, rect(0, -20, 444, 250))
    return adv, _union(stem, hook)


def glyph_K() -> tuple[int, Polygon]:
    adv = 655
    stem = crystal_stem(138, 0, CAP, w=132, waist=4.0, fl_bl=22, fl_br=22, fl_tl=22, fl_tr=22, bev_b=10, bev_t=10)
    arm_u = _poly([
        (182, 298),
        (182, 426),
        (462, CAP),
        (596, CAP),
        (606, CAP - 14),
        (316, 360),
    ])
    leg_d = _poly([
        (282, 412),
        (386, 372),
        (616, 14),
        (600, 0),
        (466, 0),
        (244, 336),
    ])
    return adv, _union(stem, arm_u, leg_d)


def glyph_L() -> tuple[int, Polygon]:
    adv = 550
    stem = crystal_stem(136, 0, CAP, w=132, waist=4.0, fl_bl=22, fl_br=0, fl_tl=22, fl_tr=22, bev_b=10, bev_t=10)
    bot = crystal_bar(96, 0, 514, 102, bev_br=10, lift_r=40, beak_w=78)
    return adv, _union(stem, bot)


def glyph_M() -> tuple[int, Polygon]:
    adv = 855
    cx = adv * 0.5
    l_leg = _poly([
        (56, 0), (44, 12), (66, 68), (88, CAP_OVER), (196, CAP_OVER),
        (198, 540), (192, 68), (210, 12), (196, 0),
    ])
    r_leg = _poly([
        (adv - 56, 0), (adv - 44, 12), (adv - 66, 68), (adv - 88, CAP_OVER), (adv - 196, CAP_OVER),
        (adv - 198, 540), (adv - 192, 68), (adv - 210, 12), (adv - 196, 0),
    ])
    v_l = _poly([
        (112, CAP_OVER), (208, CAP_OVER), (cx + 14, 286), (cx, 152), (cx - 46, 180), (108, 544),
    ])
    v_r = _poly([
        (adv - 112, CAP_OVER), (adv - 208, CAP_OVER), (cx - 14, 286), (cx, 152), (cx + 46, 180), (adv - 108, 544),
    ])
    return adv, _union(l_leg, r_leg, v_l, v_r)


def glyph_N() -> tuple[int, Polygon]:
    adv = 710
    s1 = crystal_stem(132, 0, CAP, w=124, waist=3.5, fl_bl=20, fl_br=20, fl_tl=16, fl_tr=0, bev_b=10, bev_t=10)
    s2 = crystal_stem(adv - 132, 0, CAP, w=124, waist=3.5, fl_bl=0, fl_br=16, fl_tl=20, fl_tr=20, bev_b=10, bev_t=10)
    diag = diag_bar((154, 666), (adv - 154, 34), 118.0, 118.0, h_cap0=True, h_cap1=True)
    cap_tl = _poly([(100, CAP - 10), (170, CAP_OVER), (216, CAP - 20), (100, 594)])
    cap_br = _poly([(adv - 100, 10), (adv - 170, BASE_OVER), (adv - 216, 20), (adv - 100, 106)])
    diag = _inter(_union(diag, cap_tl, cap_br), rect(72, BASE_OVER, adv - 72, CAP_OVER))
    return adv, _union(s1, s2, diag)


def glyph_O() -> tuple[int, Polygon]:
    adv = 705
    g = emerald_ring(
        44, BASE_OVER, adv - 44, CAP_OVER,
        vs_l=132, vs_r=132, hs_t=102, hs_b=102,
        bev_x=142, bev_y=146, bow_l=14, bow_r=14, crown=10, chin=10, diag_t=112,
    )
    return adv, g


def glyph_P() -> tuple[int, Polygon]:
    adv = 615
    stem = crystal_stem(136, 0, CAP, w=132, waist=4.0, fl_bl=22, fl_br=22, fl_tl=22, fl_tr=0, bev_b=10, bev_t=10)
    bowl = emerald_ring(
        78, 258, 574, CAP,
        vs_l=124, vs_r=132, hs_t=102, hs_b=98,
        bev_x=128, bev_y=126, bow_l=0, bow_r=13, crown=0, chin=0, diag_t=112, flat_left=True,
    )
    return adv, _union(stem, bowl)


def glyph_Q() -> tuple[int, Polygon]:
    adv = 705
    _, o_geom = glyph_O()
    tail = _poly([
        (392, 184),
        (476, 232),
        (680, -76),
        (658, -108),
        (560, -106),
        (376, 134),
    ])
    return adv, _union(o_geom, tail)


def glyph_R() -> tuple[int, Polygon]:
    adv = 655
    stem = crystal_stem(136, 0, CAP, w=132, waist=4.0, fl_bl=22, fl_br=22, fl_tl=22, fl_tr=0, bev_b=10, bev_t=10)
    bowl = emerald_ring(
        78, 276, 574, CAP,
        vs_l=124, vs_r=132, hs_t=102, hs_b=96,
        bev_x=126, bev_y=122, bow_l=0, bow_r=13, crown=0, chin=0, diag_t=112, flat_left=True,
    )
    leg = _poly([
        (344, 342),
        (458, 330),
        (614, 14),
        (596, 0),
        (470, 0),
        (316, 308),
    ])
    return adv, _union(stem, bowl, leg)


def glyph_S() -> tuple[int, Polygon]:
    adv = 590
    body = smooth_ribbon(
        spine=[
            (484, 576),
            (434, 626),
            (360, 654),
            (288, 660),
            (204, 644),
            (144, 598),
            (128, 528),
            (158, 456),
            (234, 404),
            (336, 356),
            (430, 304),
            (478, 224),
            (468, 136),
            (402, 70),
            (296, 44),
            (194, 58),
            (122, 98),
            (88, 142),
        ],
        widths=[96, 98, 100, 104, 116, 128, 134, 126, 118, 118, 126, 136, 132, 116, 104, 100, 98, 96],
        start_skew=-0.46,
        end_skew=0.46,
    )
    return adv, body


def glyph_T() -> tuple[int, Polygon]:
    adv = 605
    cx = adv * 0.5
    top = crystal_bar(34, CAP - 102, adv - 34, CAP, bev_tl=10, bev_tr=10, drop_l=48, drop_r=48, beak_w=78)
    stem = crystal_stem(cx, 0, CAP - 46, w=134, waist=4.5, fl_bl=26, fl_br=26, fl_tl=0, fl_tr=0, bev_b=10, bev_t=0)
    return adv, _union(top, stem)


def glyph_U() -> tuple[int, Polygon]:
    adv = 690
    s1 = crystal_stem(130, 220, CAP, w=132, waist=3.5, fl_bl=0, fl_br=0, fl_tl=20, fl_tr=20, bev_b=0, bev_t=10)
    s2 = crystal_stem(adv - 130, 220, CAP, w=132, waist=3.5, fl_bl=0, fl_br=0, fl_tl=20, fl_tr=20, bev_b=0, bev_t=10)
    bowl = emerald_ring(
        64, BASE_OVER, adv - 64, 446,
        vs_l=132, vs_r=132, hs_t=102, hs_b=102,
        bev_x=136, bev_y=138, bow_l=10, bow_r=10, crown=0, chin=10, diag_t=112,
    )
    bowl = _inter(bowl, rect(0, -20, adv, 265))
    return adv, _union(s1, s2, bowl)


def glyph_V() -> tuple[int, Polygon]:
    adv = 645
    cx = adv * 0.5
    leg_l = _poly([
        (36, CAP), (26, CAP - 12), (56, CAP - 68), (cx - 56, BASE_OVER), (cx + 18, BASE_OVER),
        (cx - 6, 162), (204, CAP - 68), (218, CAP - 12), (202, CAP),
    ])
    leg_r = _poly([
        (adv - 36, CAP), (adv - 26, CAP - 12), (adv - 56, CAP - 68), (cx + 56, BASE_OVER), (cx - 18, BASE_OVER),
        (cx + 6, 162), (adv - 204, CAP - 68), (adv - 218, CAP - 12), (adv - 202, CAP),
    ])
    return adv, _union(leg_l, leg_r)


def glyph_W() -> tuple[int, Polygon]:
    adv = 925
    cx = adv * 0.5
    vx_l = 258.0
    vx_r = adv - 258.0
    d1 = _poly([
        (34, CAP), (24, CAP - 12), (52, CAP - 64), (vx_l - 50, BASE_OVER), (vx_l + 20, BASE_OVER),
        (vx_l - 2, 166), (186, CAP - 64), (200, CAP - 12), (184, CAP),
    ])
    d2 = _poly([
        (vx_l - 16, BASE_OVER), (vx_l + 58, BASE_OVER), (cx + 40, 646), (cx - 40, 646), (vx_l + 16, 178),
    ])
    d3 = _poly([
        (vx_r + 16, BASE_OVER), (vx_r - 58, BASE_OVER), (cx - 40, 646), (cx + 40, 646), (vx_r - 16, 178),
    ])
    d4 = _poly([
        (adv - 34, CAP), (adv - 24, CAP - 12), (adv - 52, CAP - 64), (vx_r + 50, BASE_OVER), (vx_r - 20, BASE_OVER),
        (vx_r + 2, 166), (adv - 186, CAP - 64), (adv - 200, CAP - 12), (adv - 184, CAP),
    ])
    return adv, _union(d1, d2, d3, d4)


def glyph_X() -> tuple[int, Polygon]:
    adv = 640
    d1 = _poly([
        (46, CAP), (36, CAP - 12), (64, CAP - 56), (adv - 196, 0), (adv - 46, 0),
        (adv - 36, 12), (adv - 64, 56), (196, CAP),
    ])
    d2 = _poly([
        (adv - 46, CAP), (adv - 36, CAP - 12), (adv - 64, CAP - 56), (196, 0), (46, 0),
        (36, 12), (64, 56), (adv - 196, CAP),
    ])
    return adv, _union(d1, d2)


def glyph_Y() -> tuple[int, Polygon]:
    adv = 620
    cx = adv * 0.5
    arm_l = _poly([
        (34, CAP), (24, CAP - 12), (52, CAP - 60), (cx - 64, 294), (cx + 24, 294),
        (198, CAP - 60), (210, CAP - 12), (194, CAP),
    ])
    arm_r = _poly([
        (adv - 34, CAP), (adv - 24, CAP - 12), (adv - 52, CAP - 60), (cx + 64, 294), (cx - 24, 294),
        (adv - 198, CAP - 60), (adv - 210, CAP - 12), (adv - 194, CAP),
    ])
    stem = crystal_stem(cx, 0, 358, w=134, waist=3.5, fl_bl=26, fl_br=26, fl_tl=0, fl_tr=0, bev_b=10, bev_t=0)
    return adv, _union(arm_l, arm_r, stem)


def glyph_Z() -> tuple[int, Polygon]:
    adv = 595
    top = crystal_bar(48, CAP - 102, adv - 48, CAP, bev_tl=10, bev_tr=10, drop_l=42, beak_w=74)
    bot = crystal_bar(46, 0, adv - 46, 102, bev_bl=10, bev_br=10, lift_r=42, beak_w=76)
    diag = _poly([
        (adv - 208, CAP - 96),
        (adv - 48, CAP - 14),
        (adv - 48, CAP - 98),
        (210, 96),
        (46, 14),
        (46, 98),
    ])
    return adv, _union(top, bot, diag)


def _emerald_shoulder_arch(
    x_stem_l: float,
    x_right: float,
    y_top: float = XH_OVER,
    stem_w: float = LVS,
    bev_l: float = 96.0,
    bev_r: float = 112.0,
    bow_r: float = 11.0,
) -> Polygon:
    """Emerald arch springing smoothly from a left vertical stem into a right leg."""
    outer = emerald_bowl(
        x_stem_l, 140, x_right, y_top,
        bow_l=0.0, bow_r=bow_r, crown=9.0, chin=0.0,
        bev_tl=(bev_l, 114.0), bev_tr=(bev_r, 116.0), bev_bl=(0.0, 0.0), bev_br=(0.0, 0.0),
    )
    inner = emerald_bowl(
        x_stem_l + stem_w - 8.0, 140, x_right - stem_w, y_top - 94.0,
        bow_l=0.0, bow_r=bow_r * 0.65, crown=6.0, chin=0.0,
        bev_tl=(56.0, 70.0), bev_tr=(62.0, 70.0), bev_bl=(0.0, 0.0), bev_br=(0.0, 0.0),
    )
    arch = _diff(outer, inner)
    return _inter(arch, rect(x_stem_l - 6, 305, x_right + 16, y_top + 12))


def glyph_a() -> tuple[int, Polygon]:
    adv = 555
    crown = smooth_ribbon(
        spine=[
            (102, 420),
            (170, 464),
            (256, 478),
            (340, 476),
            (408, 438),
            (436, 372),
            (436, 304),
        ],
        widths=[90, 93, 94, 98, 112, 122, 122],
        start_skew=-0.42,
        end_skew=0.0,
    )
    stem = crystal_stem(436, 0, 336, w=122, waist=3.0, fl_bl=0, fl_br=22, fl_tl=0, fl_tr=0, bev_b=10, bev_t=0)
    outer = emerald_bowl(
        42, BASE_OVER, 484, 334,
        bow_l=12.0, bow_r=0.0, crown=6.0, chin=10.0, shoulder_k=SHOULDER_K,
        bev_tl=(110.0, 104.0), bev_tr=(0.0, 0.0), bev_br=(0.0, 0.0), bev_bl=(98.0, 94.0),
    )
    inner = emerald_bowl(
        162, BASE_OVER + 88, 376, 250,
        bow_l=8.0, bow_r=0.0, crown=4.0, chin=6.0, shoulder_k=SHOULDER_K,
        bev_tl=(54.0, 50.0), bev_tr=(16.0, 16.0), bev_br=(16.0, 16.0), bev_bl=(48.0, 46.0),
    )
    bowl = _diff(outer, inner)
    return adv, _union(crown, stem, bowl)


def glyph_b() -> tuple[int, Polygon]:
    adv = 585
    stem = crystal_stem(122, 0, ASC, w=122, waist=3.5, fl_bl=20, fl_br=0, chisel_tl_deg=35.0, chisel_tl_spur=15.0)
    outer = emerald_bowl(
        62, BASE_OVER, 542, XH_OVER,
        bow_l=0.0, bow_r=12.0, crown=9.0, chin=9.0,
        bev_tl=(76.0, 92.0), bev_tr=(110.0, 112.0), bev_br=(110.0, 112.0), bev_bl=(72.0, 86.0),
    )
    inner = emerald_bowl(
        182, BASE_OVER + 96, 420, XH_OVER - 94,
        bow_l=0.0, bow_r=8.0, crown=6.0, chin=6.0,
        bev_tl=(44.0, 52.0), bev_tr=(58.0, 62.0), bev_br=(58.0, 62.0), bev_bl=(44.0, 52.0),
    )
    bowl = _diff(outer, inner)
    return adv, _union(stem, bowl)


def glyph_c() -> tuple[int, Polygon]:
    adv = 525
    ring = emerald_ring(
        40, BASE_OVER, 494, XH_OVER,
        vs_l=120, vs_r=110, hs_t=92, hs_b=94,
        bev_x=110, bev_y=112, bow_l=12, bow_r=11, crown=9, chin=9, diag_t=102,
    )
    return adv, _diff(ring, radial_wedge(272.0, 258.0, -45.0, 45.0))


def glyph_d() -> tuple[int, Polygon]:
    adv = 585
    stem = crystal_stem(adv - 122, 0, ASC, w=122, waist=3.5, fl_bl=0, fl_br=20, chisel_tl_deg=35.0, chisel_tl_spur=15.0)
    outer = emerald_bowl(
        43, BASE_OVER, adv - 62, XH_OVER,
        bow_l=12.0, bow_r=0.0, crown=9.0, chin=9.0,
        bev_tl=(110.0, 112.0), bev_tr=(76.0, 92.0), bev_br=(72.0, 86.0), bev_bl=(110.0, 112.0),
    )
    inner = emerald_bowl(
        165, BASE_OVER + 96, adv - 182, XH_OVER - 94,
        bow_l=8.0, bow_r=0.0, crown=6.0, chin=6.0,
        bev_tl=(58.0, 62.0), bev_tr=(44.0, 52.0), bev_br=(44.0, 52.0), bev_bl=(58.0, 62.0),
    )
    bowl = _diff(outer, inner)
    return adv, _union(stem, bowl)


def glyph_e() -> tuple[int, Polygon]:
    adv = 560
    ring = emerald_ring(
        40, BASE_OVER, 520, XH_OVER,
        vs_l=120, vs_r=114, hs_t=90, hs_b=92,
        bev_x=108, bev_y=110, bow_l=12, bow_r=11, crown=9, chin=9, diag_t=102,
    )
    body = _diff(ring, radial_wedge(280.0, 224.0, -48.0, 2.0))
    bar = crystal_bar(134, 220, 514, 302)
    return adv, _union(body, bar)


def glyph_f() -> tuple[int, Polygon]:
    adv = 385
    stem = crystal_stem(174, 0, 560, w=122, waist=3.5, fl_bl=22, fl_br=22, fl_tl=0, fl_tr=0, bev_b=10, bev_t=0)
    hook = smooth_ribbon(
        spine=[
            (174, 515),
            (184, 616),
            (242, 672),
            (314, 682),
            (370, 670),
        ],
        widths=[122, 116, 100, 96, 94],
        start_skew=0.0,
        end_skew=-0.42,
    )
    bar = crystal_bar(40, 422, 354, 515, bev_tl=9, bev_bl=9, bev_tr=10, bev_br=10)
    return adv, _union(stem, hook, bar)


def glyph_g() -> tuple[int, Polygon]:
    adv = 575
    outer = emerald_bowl(
        42, 24, 498, XH_OVER,
        bow_l=12.0, bow_r=0.0, crown=9.0, chin=8.0, shoulder_k=SHOULDER_K,
        bev_tl=(108.0, 108.0), bev_tr=(72.0, 86.0), bev_br=(72.0, 86.0), bev_bl=(108.0, 106.0),
    )
    inner = emerald_bowl(
        164, 116, 380, XH_OVER - 94,
        bow_l=8.0, bow_r=0.0, crown=6.0, chin=5.0, shoulder_k=SHOULDER_K,
        bev_tl=(56.0, 58.0), bev_tr=(40.0, 48.0), bev_br=(40.0, 48.0), bev_bl=(56.0, 58.0),
    )
    bowl = _diff(outer, inner)
    stem = crystal_stem(442, -28, XH, w=122, waist=2.5, fl_bl=0, fl_br=0, fl_tl=0, fl_tr=18, bev_b=0, bev_t=10)
    desc = smooth_ribbon(
        spine=[
            (442, 36),
            (428, -62),
            (356, -126),
            (240, -138),
            (110, -106),
        ],
        widths=[122, 112, 100, 96, 94],
        start_skew=0.0,
        end_skew=0.44,
    )
    return adv, _union(bowl, stem, desc)


def glyph_h() -> tuple[int, Polygon]:
    adv = 580
    s1 = crystal_stem(122, 0, ASC, w=122, waist=3.5, fl_bl=20, fl_br=18, chisel_tl_deg=35.0, chisel_tl_spur=15.0)
    s2 = crystal_stem(adv - 122, 0, 342, w=122, waist=3.5, fl_bl=18, fl_br=20, fl_tl=0, fl_tr=0, bev_b=10, bev_t=0)
    arch = _emerald_shoulder_arch(61, adv - 61, XH_OVER, stem_w=122.0, bev_l=96.0, bev_r=112.0, bow_r=11.0)
    return adv, _union(s1, s2, arch)


def glyph_i() -> tuple[int, Polygon]:
    adv = 290
    cx = adv * 0.5
    stem = crystal_stem(cx, 0, XH, w=122, waist=3.5, fl_bl=22, fl_br=22, chisel_tl_deg=35.0, chisel_tl_spur=15.0)
    dot = lozenge(cx, 668, w=142, h=168)
    return adv, _union(stem, dot)


def glyph_j() -> tuple[int, Polygon]:
    adv = 310
    cx = 192.0
    stem = crystal_stem(cx, 0, XH, w=122, waist=3.5, fl_bl=0, fl_br=0, chisel_tl_deg=35.0, chisel_tl_spur=15.0)
    hook = smooth_ribbon(
        spine=[
            (cx, 54),
            (cx, -14),
            (176, -86),
            (118, -134),
            (34, -130),
        ],
        widths=[122, 122, 112, 98, 94],
        start_skew=0.0,
        end_skew=0.45,
    )
    dot = lozenge(cx, 668, w=142, h=168)
    return adv, _union(stem, hook, dot)


def glyph_k() -> tuple[int, Polygon]:
    adv = 565
    stem = crystal_stem(122, 0, ASC, w=122, waist=3.5, fl_bl=20, fl_br=18, chisel_tl_deg=35.0, chisel_tl_spur=15.0)
    arm_u = _poly([
        (168, 204),
        (168, 320),
        (396, XH),
        (516, XH),
        (524, XH - 12),
        (292, 266),
    ])
    leg_d = _poly([
        (252, 304),
        (352, 268),
        (532, 12),
        (516, 0),
        (396, 0),
        (222, 236),
    ])
    return adv, _union(stem, arm_u, leg_d)


def glyph_l() -> tuple[int, Polygon]:
    adv = 290
    cx = adv * 0.5
    return adv, crystal_stem(cx, 0, ASC, w=122, waist=4.0, fl_bl=24, fl_br=24, chisel_tl_deg=35.0, chisel_tl_spur=15.0)


def glyph_m() -> tuple[int, Polygon]:
    adv = 885
    s1 = crystal_stem(114, 0, XH, w=112, waist=3.0, fl_bl=18, fl_br=14, chisel_tl_deg=35.0, chisel_tl_spur=13.0)
    s2 = crystal_stem(446, 0, 342, w=112, waist=3.0, fl_bl=14, fl_br=14, fl_tl=0, fl_tr=0, bev_b=10, bev_t=0)
    s3 = crystal_stem(adv - 114, 0, 342, w=112, waist=3.0, fl_bl=14, fl_br=18, fl_tl=0, fl_tr=0, bev_b=10, bev_t=0)
    a1 = _emerald_shoulder_arch(58, 502, XH_OVER, stem_w=112.0, bev_l=88.0, bev_r=102.0, bow_r=9.0)
    a2 = _emerald_shoulder_arch(390, adv - 58, XH_OVER, stem_w=112.0, bev_l=88.0, bev_r=102.0, bow_r=9.0)
    return adv, _union(s1, s2, s3, a1, a2)


def glyph_n() -> tuple[int, Polygon]:
    adv = 580
    s1 = crystal_stem(122, 0, XH, w=122, waist=3.5, fl_bl=20, fl_br=16, chisel_tl_deg=35.0, chisel_tl_spur=15.0)
    s2 = crystal_stem(adv - 122, 0, 342, w=122, waist=3.5, fl_bl=16, fl_br=20, fl_tl=0, fl_tr=0, bev_b=10, bev_t=0)
    arch = _emerald_shoulder_arch(61, adv - 61, XH_OVER, stem_w=122.0, bev_l=96.0, bev_r=112.0, bow_r=11.0)
    return adv, _union(s1, s2, arch)


def glyph_o() -> tuple[int, Polygon]:
    adv = 585
    g = emerald_ring(
        42, BASE_OVER, adv - 42, XH_OVER,
        vs_l=122, vs_r=122, hs_t=94, hs_b=96,
        bev_x=110, bev_y=112, bow_l=12, bow_r=12, crown=9, chin=9, diag_t=104,
    )
    return adv, g


def glyph_p() -> tuple[int, Polygon]:
    adv = 585
    stem = crystal_stem(122, DESC, XH, w=122, waist=3.5, fl_bl=20, fl_br=20, chisel_tl_deg=35.0, chisel_tl_spur=15.0)
    outer = emerald_bowl(
        62, BASE_OVER, 542, XH_OVER,
        bow_l=0.0, bow_r=12.0, crown=9.0, chin=9.0,
        bev_tl=(76.0, 92.0), bev_tr=(110.0, 112.0), bev_br=(110.0, 112.0), bev_bl=(72.0, 86.0),
    )
    inner = emerald_bowl(
        182, BASE_OVER + 96, 420, XH_OVER - 94,
        bow_l=0.0, bow_r=8.0, crown=6.0, chin=6.0,
        bev_tl=(44.0, 52.0), bev_tr=(58.0, 62.0), bev_br=(58.0, 62.0), bev_bl=(44.0, 52.0),
    )
    bowl = _diff(outer, inner)
    return adv, _union(stem, bowl)


def glyph_q() -> tuple[int, Polygon]:
    adv = 585
    stem = crystal_stem(adv - 122, DESC, XH, w=122, waist=3.5, fl_bl=20, fl_br=20, fl_tl=0, fl_tr=16, bev_b=10, bev_t=9)
    outer = emerald_bowl(
        43, BASE_OVER, adv - 62, XH_OVER,
        bow_l=12.0, bow_r=0.0, crown=9.0, chin=9.0,
        bev_tl=(110.0, 112.0), bev_tr=(76.0, 92.0), bev_br=(72.0, 86.0), bev_bl=(110.0, 112.0),
    )
    inner = emerald_bowl(
        165, BASE_OVER + 96, adv - 182, XH_OVER - 94,
        bow_l=8.0, bow_r=0.0, crown=6.0, chin=6.0,
        bev_tl=(58.0, 62.0), bev_tr=(44.0, 52.0), bev_br=(44.0, 52.0), bev_bl=(58.0, 62.0),
    )
    bowl = _diff(outer, inner)
    return adv, _union(stem, bowl)


def glyph_r() -> tuple[int, Polygon]:
    adv = 405
    stem = crystal_stem(126, 0, XH, w=122, waist=3.5, fl_bl=20, fl_br=22, chisel_tl_deg=35.0, chisel_tl_spur=15.0)
    crest = smooth_ribbon(
        spine=[
            (136, 344),
            (180, 434),
            (258, 476),
            (334, 478),
            (378, 460),
        ],
        widths=[116, 106, 96, 96, 94],
        start_skew=0.0,
        end_skew=-0.42,
    )
    return adv, _union(stem, crest)


def glyph_s() -> tuple[int, Polygon]:
    adv = 505
    body = smooth_ribbon(
        spine=[
            (414, 422),
            (370, 460),
            (310, 476),
            (246, 478),
            (172, 462),
            (122, 424),
            (114, 374),
            (144, 322),
            (218, 280),
            (302, 240),
            (378, 194),
            (402, 134),
            (382, 76),
            (312, 42),
            (238, 36),
            (158, 52),
            (92, 96),
        ],
        widths=[92, 94, 96, 98, 108, 118, 124, 116, 110, 110, 118, 126, 118, 106, 98, 94, 92],
        start_skew=-0.45,
        end_skew=0.45,
    )
    return adv, body


def glyph_t() -> tuple[int, Polygon]:
    adv = 405
    stem = crystal_stem(178, 130, 648, w=120, waist=3.0, fl_bl=0, fl_br=0, chisel_tl_deg=35.0, chisel_tl_spur=13.0)
    toe = smooth_ribbon(
        spine=[
            (178, 166),
            (188, 80),
            (256, 38),
            (352, 48),
        ],
        widths=[120, 110, 98, 94],
        start_skew=0.0,
        end_skew=0.42,
    )
    bar = crystal_bar(36, 422, 368, 515, bev_tl=9, bev_bl=9, bev_tr=10, bev_br=10)
    return adv, _union(stem, toe, bar)


def glyph_u() -> tuple[int, Polygon]:
    adv = 580
    s1 = crystal_stem(122, 178, XH, w=122, waist=3.5, fl_bl=0, fl_br=0, chisel_tl_deg=35.0, chisel_tl_spur=15.0)
    s2 = crystal_stem(adv - 122, 0, XH, w=122, waist=3.5, fl_bl=0, fl_br=20, chisel_tl_deg=35.0, chisel_tl_spur=15.0)
    outer = emerald_bowl(
        61, BASE_OVER, adv - 61, 370,
        bow_l=11.0, bow_r=0.0, crown=0.0, chin=9.0,
        bev_tl=(0.0, 0.0), bev_tr=(0.0, 0.0), bev_bl=(110.0, 112.0), bev_br=(96.0, 108.0),
    )
    inner = emerald_bowl(
        183, BASE_OVER + 96, adv - 175, 370,
        bow_l=7.0, bow_r=0.0, crown=0.0, chin=6.0,
        bev_tl=(0.0, 0.0), bev_tr=(0.0, 0.0), bev_bl=(60.0, 68.0), bev_br=(54.0, 66.0),
    )
    bowl = _inter(_diff(outer, inner), rect(46, -20, adv - 54, 215))
    return adv, _union(s1, s2, bowl)


def glyph_v() -> tuple[int, Polygon]:
    adv = 545
    cx = adv * 0.5
    l1 = _poly([
        (28, XH), (20, XH - 12), (46, XH - 56), (cx - 50, BASE_OVER), (cx + 18, BASE_OVER),
        (cx - 6, 142), (182, XH - 56), (194, XH - 12), (178, XH),
    ])
    l2 = _poly([
        (adv - 28, XH), (adv - 20, XH - 12), (adv - 46, XH - 56), (cx + 50, BASE_OVER), (cx - 18, BASE_OVER),
        (cx + 6, 142), (adv - 182, XH - 56), (adv - 194, XH - 12), (adv - 178, XH),
    ])
    return adv, _union(l1, l2)


def glyph_w() -> tuple[int, Polygon]:
    adv = 795
    cx = adv * 0.5
    vx_l = 226.0
    vx_r = adv - 226.0
    d1 = _poly([
        (28, XH), (20, XH - 12), (44, XH - 54), (vx_l - 44, BASE_OVER), (vx_l + 20, BASE_OVER),
        (vx_l - 2, 142), (166, XH - 54), (178, XH - 12), (164, XH),
    ])
    d2 = _poly([
        (vx_l - 14, BASE_OVER), (vx_l + 50, BASE_OVER), (cx + 34, 476), (cx - 34, 476), (vx_l + 14, 152),
    ])
    d3 = _poly([
        (vx_r + 14, BASE_OVER), (vx_r - 50, BASE_OVER), (cx - 34, 476), (cx + 34, 476), (vx_r - 14, 152),
    ])
    d4 = _poly([
        (adv - 28, XH), (adv - 20, XH - 12), (adv - 44, XH - 54), (vx_r + 44, BASE_OVER), (vx_r - 20, BASE_OVER),
        (vx_r + 2, 142), (adv - 166, XH - 54), (adv - 178, XH - 12), (adv - 164, XH),
    ])
    return adv, _union(d1, d2, d3, d4)


def glyph_x() -> tuple[int, Polygon]:
    adv = 540
    d1 = _poly([
        (36, XH), (28, XH - 12), (54, XH - 48), (adv - 180, 0), (adv - 36, 0),
        (adv - 28, 12), (adv - 54, 48), (180, XH),
    ])
    d2 = _poly([
        (adv - 36, XH), (adv - 28, XH - 12), (adv - 54, XH - 48), (180, 0), (36, 0),
        (28, 12), (54, 48), (adv - 180, XH),
    ])
    return adv, _union(d1, d2)


def glyph_y() -> tuple[int, Polygon]:
    adv = 550
    cx = adv * 0.5
    arm_l = _poly([
        (30, XH), (22, XH - 12), (48, XH - 54), (cx - 56, 12), (cx + 24, 12),
        (182, XH - 54), (194, XH - 12), (178, XH),
    ])
    arm_r = _poly([
        (adv - 30, XH), (adv - 22, XH - 12), (adv - 48, XH - 54), (242, -162), (174, DESC),
        (106, DESC), (90, DESC + 16), (114, DESC + 76), (172, DESC + 76), (214, 2), (adv - 182, XH - 54),
        (adv - 194, XH - 12), (adv - 178, XH),
    ])
    return adv, _union(arm_l, arm_r)


def glyph_z() -> tuple[int, Polygon]:
    adv = 505
    top = crystal_bar(42, XH - 94, adv - 42, XH, bev_tl=9, bev_tr=9, drop_l=30, beak_w=64)
    bot = crystal_bar(40, 0, adv - 40, 96, bev_bl=9, bev_br=9, lift_r=30, beak_w=66)
    diag = _poly([
        (adv - 186, XH - 88),
        (adv - 42, XH - 12),
        (adv - 42, XH - 92),
        (188, 92),
        (40, 12),
        (40, 94),
    ])
    return adv, _union(top, bot, diag)


def glyph_space() -> tuple[int, Polygon]:
    return 260, Polygon()


def glyph_exclam() -> tuple[int, Polygon]:
    adv = 285
    cx = adv * 0.5
    blade = _poly([
        (cx - 64, CAP - 12),
        (cx - 42, CAP_OVER),
        (cx + 42, CAP_OVER),
        (cx + 64, CAP - 12),
        (cx + 29, 248),
        (cx, 218),
        (cx - 29, 248),
    ])
    dot = lozenge(cx, 74, w=148, h=176)
    return adv, _union(blade, dot)


def glyph_quotedbl() -> tuple[int, Polygon]:
    adv = 410
    q1 = _poly([(74, CAP), (186, CAP), (160, 472), (128, 446), (100, 472)])
    q2 = shp_translate(q1, xoff=148)
    return adv, _union(q1, q2)


def glyph_numbersign() -> tuple[int, Polygon]:
    adv = 625
    s1 = diag_bar((182, 20), (268, 680), 96, 96, h_cap0=True, h_cap1=True)
    s2 = diag_bar((364, 20), (450, 680), 96, 96, h_cap0=True, h_cap1=True)
    b1 = crystal_bar(58, 434, 578, 528, bev_tl=9, bev_br=9)
    b2 = crystal_bar(42, 172, 562, 266, bev_tl=9, bev_br=9)
    return adv, _union(s1, s2, b1, b2)


def glyph_dollar() -> tuple[int, Polygon]:
    adv = 600
    _, s_geom = glyph_S()
    s_geom = shp_translate(s_geom, xoff=5.0)
    bar = _poly([
        (254, -60), (300, -94), (346, -60), (346, CAP + 60), (300, CAP + 94), (254, CAP + 60),
    ])
    return adv, _union(s_geom, bar)


def glyph_percent() -> tuple[int, Polygon]:
    adv = 820
    slash = diag_bar((182, -18), (638, 718), 98, 98, h_cap0=True, h_cap1=True)
    r1 = _diff(lozenge(218, 540, w=284, h=334), lozenge(218, 540, w=116, h=140))
    r2 = _diff(lozenge(602, 160, w=284, h=334), lozenge(602, 160, w=116, h=140))
    return adv, _union(slash, r1, r2)


def glyph_ampersand() -> tuple[int, Polygon]:
    adv = 685
    upper = emerald_ring(
        106, 350, 478, CAP_OVER,
        vs_l=110, vs_r=108, hs_t=94, hs_b=88,
        bev_x=96, bev_y=96, bow_l=10, bow_r=10, crown=10, chin=5, diag_t=100,
    )
    lower = emerald_ring(
        42, BASE_OVER, 522, 400,
        vs_l=122, vs_r=112, hs_t=88, hs_b=98,
        bev_x=118, bev_y=114, bow_l=12, bow_r=10, crown=5, chin=10, diag_t=106,
    )
    lower = _diff(lower, rect(416, 115, 570, 386))
    cross = _poly([
        (160, 420), (258, 446), (640, 16), (622, 0), (510, 0), (140, 350),
    ])
    pick = _poly([
        (408, 70), (490, 70), (620, 336), (604, 358), (520, 358), (400, 114),
    ])
    return adv, _union(upper, lower, cross, pick)


def glyph_quotesingle() -> tuple[int, Polygon]:
    adv = 230
    cx = adv * 0.5
    return adv, _poly([(cx - 56, CAP), (cx + 56, CAP), (cx + 32, 472), (cx, 446), (cx - 32, 472)])


def glyph_parenleft() -> tuple[int, Polygon]:
    adv = 345
    outer = _path_poly([
        ("M", (298, -120)),
        ("L", (216, -120)),
        ("L", (96, 42)),
        ("Q", (30, 305), (96, 568)),
        ("L", (216, 730)),
        ("L", (298, 730)),
        ("L", (196, 546)),
        ("Q", (144, 305), (196, 64)),
        ("L", (298, -120)),
    ])
    return adv, outer


def glyph_parenright() -> tuple[int, Polygon]:
    adv, pl = glyph_parenleft()
    return adv, shp_scale(pl, xfact=-1.0, yfact=1.0, origin=(adv * 0.5, 0.0))


def glyph_asterisk() -> tuple[int, Polygon]:
    adv = 480
    cx, cy = adv * 0.5, 515.0
    arms = []
    for k in range(3):
        bar = _poly([
            (cx - 42, cy - 154), (cx, cy - 190), (cx + 42, cy - 154),
            (cx + 42, cy + 154), (cx, cy + 190), (cx - 42, cy + 154),
        ])
        arms.append(shp_rotate(bar, k * 60.0, origin=(cx, cy)))
    return adv, _union(*arms)


def glyph_plus() -> tuple[int, Polygon]:
    adv = 580
    cx, cy = adv * 0.5, 350.0
    h = crystal_bar(56, cy - 52, adv - 56, cy + 52, bev_tl=10, bev_bl=10, bev_tr=10, bev_br=10)
    v = crystal_stem(cx, cy - 230, cy + 230, w=106, waist=0.0, fl_bl=5, fl_br=5, fl_tl=5, fl_tr=5, bev_b=10, bev_t=10)
    return adv, _union(h, v)


def glyph_comma() -> tuple[int, Polygon]:
    adv = 265
    cx = adv * 0.5
    head = lozenge(cx + 6, 78, w=148, h=176)
    tail = _poly([
        (cx + 79, 78),
        (cx + 52, -56),
        (cx - 52, -148),
        (cx - 82, -114),
        (cx - 6, -34),
        (cx - 10, 52),
    ])
    return adv, _union(head, tail)


def glyph_hyphen() -> tuple[int, Polygon]:
    adv = 375
    return adv, crystal_bar(44, 282, adv - 44, 380, bev_tl=10, bev_bl=10, bev_tr=10, bev_br=10)


def glyph_period() -> tuple[int, Polygon]:
    adv = 265
    return adv, lozenge(adv * 0.5, 74, w=148, h=176)


def glyph_slash() -> tuple[int, Polygon]:
    adv = 415
    return adv, diag_bar((74, -85), (342, 735), 98, 98, h_cap0=True, h_cap1=True)


def glyph_colon() -> tuple[int, Polygon]:
    adv = 275
    cx = adv * 0.5
    return adv, _union(lozenge(cx, 74, w=148, h=176), lozenge(cx, 434, w=148, h=176))


def glyph_semicolon() -> tuple[int, Polygon]:
    adv = 275
    cx = adv * 0.5
    _, c = glyph_comma()
    c = shp_translate(c, xoff=5.0)
    return adv, _union(c, lozenge(cx, 434, w=148, h=176))


def glyph_less() -> tuple[int, Polygon]:
    adv = 540
    u = diag_bar((74, 350), (466, 578), 98, 98)
    d = diag_bar((74, 350), (466, 122), 98, 98)
    tip = _poly([(60, 350), (126, 408), (168, 350), (126, 292)])
    return adv, _union(u, d, tip)


def glyph_equal() -> tuple[int, Polygon]:
    adv = 580
    b1 = crystal_bar(56, 408, adv - 56, 504, bev_tl=9, bev_bl=9, bev_tr=9, bev_br=9)
    b2 = crystal_bar(56, 196, adv - 56, 292, bev_tl=9, bev_bl=9, bev_tr=9, bev_br=9)
    return adv, _union(b1, b2)


def glyph_greater() -> tuple[int, Polygon]:
    adv, lt = glyph_less()
    return adv, shp_scale(lt, xfact=-1.0, yfact=1.0, origin=(adv * 0.5, 0.0))


def glyph_question() -> tuple[int, Polygon]:
    adv = 535
    ring = emerald_ring(
        54, 318, 482, CAP_OVER,
        vs_l=120, vs_r=128, hs_t=100, hs_b=96,
        bev_x=120, bev_y=116, bow_l=11, bow_r=13, crown=10, chin=5, diag_t=110,
    )
    hook = _diff(ring, radial_wedge(268.0, 514.0, 165.0, 256.0))
    stem = _poly([
        (208, 238), (268, 214), (328, 238), (328, 412), (208, 412),
    ])
    dot = lozenge(268, 74, w=148, h=176)
    return adv, _union(hook, stem, dot)


def glyph_at() -> tuple[int, Polygon]:
    adv = 845
    outer = emerald_ring(
        40, -94, 805, 706,
        vs_l=92, vs_r=90, hs_t=84, hs_b=86,
        bev_x=156, bev_y=162, bow_l=14, bow_r=14, crown=10, chin=10, diag_t=90,
    )
    outer = _diff(outer, radial_wedge(422.5, 306.0, -58.0, -18.0))
    inner_a = emerald_ring(
        214, 104, 594, 508,
        vs_l=92, vs_r=92, hs_t=80, hs_b=82,
        bev_x=88, bev_y=88, bow_l=10, bow_r=0, crown=8, chin=8, diag_t=88, flat_right=True,
    )
    inner_stem = crystal_stem(566, 126, 508, w=92, waist=0, fl_bl=0, fl_br=0, fl_tl=0, fl_tr=0, bev_b=0, bev_t=0)
    join = crystal_bar(520, 126, 730, 214, bev_br=14)
    return adv, _union(outer, inner_a, inner_stem, join)


def glyph_bracketleft() -> tuple[int, Polygon]:
    adv = 345
    s = crystal_stem(142, -120, 730, w=106, waist=0, fl_bl=0, fl_br=0, fl_tl=0, fl_tr=0, bev_b=0, bev_t=0)
    t = crystal_bar(89, 634, 300, 730, bev_tr=10, bev_br=10)
    b = crystal_bar(89, -120, 300, -24, bev_tr=10, bev_br=10)
    return adv, _union(s, t, b)


def glyph_backslash() -> tuple[int, Polygon]:
    adv, sl = glyph_slash()
    return adv, shp_scale(sl, xfact=-1.0, yfact=1.0, origin=(adv * 0.5, 0.0))


def glyph_bracketright() -> tuple[int, Polygon]:
    adv, bl = glyph_bracketleft()
    return adv, shp_scale(bl, xfact=-1.0, yfact=1.0, origin=(adv * 0.5, 0.0))


def glyph_asciicaret() -> tuple[int, Polygon]:
    adv = 480
    cx = adv * 0.5
    l1 = diag_bar((60, 408), (cx, 710), 96, 96)
    l2 = diag_bar((adv - 60, 408), (cx, 710), 96, 96)
    return adv, _inter(_union(l1, l2), rect(0, 400, adv, 722))


def glyph_underscore() -> tuple[int, Polygon]:
    adv = 500
    return adv, crystal_bar(22, -134, adv - 22, -40, bev_tl=9, bev_bl=9, bev_tr=9, bev_br=9)


def glyph_grave() -> tuple[int, Polygon]:
    adv = 295
    return adv, _poly([(68, 728), (170, 728), (230, 586), (156, 566)])


def glyph_braceleft() -> tuple[int, Polygon]:
    adv = 385
    p = _poly([
        (324, 730), (228, 730), (138, 644), (138, 394), (50, 305),
        (138, 216), (138, -34), (228, -120), (324, -120), (324, -34),
        (262, -34), (238, -10), (238, 228), (162, 305), (238, 382),
        (238, 620), (262, 644), (324, 644),
    ])
    return adv, p


def glyph_bar() -> tuple[int, Polygon]:
    adv = 275
    cx = adv * 0.5
    return adv, crystal_stem(cx, -140, 750, w=102, waist=0, fl_bl=5, fl_br=5, fl_tl=5, fl_tr=5, bev_b=10, bev_t=10)


def glyph_braceright() -> tuple[int, Polygon]:
    adv, bl = glyph_braceleft()
    return adv, shp_scale(bl, xfact=-1.0, yfact=1.0, origin=(adv * 0.5, 0.0))


def glyph_asciitilde() -> tuple[int, Polygon]:
    adv = 560
    wave = stroked_cubic(
        (44, 294), (174, 526), (386, 170), (516, 402),
        w0=88, w1=106, w2=88, steps=44,
    )
    return adv, wave


def glyph_multiply() -> tuple[int, Polygon]:
    adv = 580
    cx, cy = adv * 0.5, 350.0
    bar = crystal_bar(cx - 278, cy - 53, cx + 278, cy + 53, bev_tl=10, bev_bl=10, bev_tr=10, bev_br=10)
    d1 = shp_rotate(bar, 45.0, origin=(cx, cy))
    d2 = shp_rotate(bar, -45.0, origin=(cx, cy))
    return adv, _union(d1, d2)


def glyph_emdash() -> tuple[int, Polygon]:
    adv = 900
    return adv, crystal_bar(44, 282, adv - 44, 380, bev_tl=10, bev_bl=10, bev_tr=10, bev_br=10)


def glyph_endash() -> tuple[int, Polygon]:
    adv = 580
    return adv, crystal_bar(44, 282, adv - 44, 380, bev_tl=10, bev_bl=10, bev_tr=10, bev_br=10)


def glyph_periodcentered() -> tuple[int, Polygon]:
    adv = 285
    return adv, lozenge(adv * 0.5, 350, w=148, h=176)


def glyph_degree() -> tuple[int, Polygon]:
    adv = 400
    cx, cy = adv * 0.5, 578.0
    return adv, _diff(lozenge(cx, cy, w=288, h=336), lozenge(cx, cy, w=120, h=142))


def glyph_ellipsis() -> tuple[int, Polygon]:
    adv = 760
    return adv, _union(
        lozenge(126, 74, w=148, h=176),
        lozenge(380, 74, w=148, h=176),
        lozenge(634, 74, w=148, h=176),
    )


def glyph_quoteleft() -> tuple[int, Polygon]:
    adv = 255
    cx = adv * 0.5
    head = lozenge(cx - 4, 534, w=142, h=168)
    tail = _poly([
        (cx - 74, 534), (cx - 46, 662), (cx + 52, 742), (cx + 82, 706), (cx + 14, 632), (cx + 14, 558),
    ])
    return adv, _union(head, tail)


def glyph_quoteright() -> tuple[int, Polygon]:
    adv, ql = glyph_quoteleft()
    return adv, shp_rotate(ql, 180.0, origin=(adv * 0.5, 600.0))


def glyph_quotedblleft() -> tuple[int, Polygon]:
    adv = 455
    _, ql = glyph_quoteleft()
    q1 = shp_translate(ql, xoff=-10.0)
    q2 = shp_translate(ql, xoff=188.0)
    return adv, _union(q1, q2)


def glyph_quotedblright() -> tuple[int, Polygon]:
    adv = 455
    _, qr = glyph_quoteright()
    q1 = shp_translate(qr, xoff=-10.0)
    q2 = shp_translate(qr, xoff=188.0)
    return adv, _union(q1, q2)


def glyph_notdef() -> tuple[int, Polygon]:
    adv = 600
    outer = emerald_ring(
        44, 0, 556, CAP,
        vs_l=96, vs_r=96, hs_t=96, hs_b=96,
        bev_x=122, bev_y=122, bow_l=10, bow_r=10, crown=0, chin=0, diag_t=96,
    )
    gem = lozenge(300.0, 350, w=206, h=250)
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
    ("one", "five"): -10,
    ("one", "zero"): -12,
    ("one", "four"): -12,
    ("one", "six"): -10,
    ("one", "eight"): -10,
    ("one", "nine"): -10,
    ("one", "comma"): -20,
    ("one", "period"): -20,
    ("two", "comma"): -10,
    ("two", "period"): -10,
    ("three", "comma"): -10,
    ("three", "period"): -10,
    ("five", "comma"): -12,
    ("five", "period"): -12,
    ("zero", "comma"): -10,
    ("zero", "period"): -10,
    ("comma", "five"): -12,
    ("comma", "zero"): -10,
    ("comma", "one"): -16,
    ("comma", "two"): -8,
    ("comma", "three"): -8,
    ("comma", "seven"): -24,
    ("four", "five"): -10,
    ("four", "seven"): -14,
    ("four", "one"): -10,
    ("seven", "four"): -44,
    ("seven", "zero"): -18,
    ("seven", "six"): -22,
    ("seven", "two"): -16,
    ("seven", "comma"): -62,
    ("seven", "period"): -62,
    ("slash", "four"): -44,
    ("slash", "zero"): -20,
    ("slash", "six"): -20,
    ("slash", "one"): -14,
    ("slash", "two"): -16,
    ("slash", "three"): -16,
    ("slash", "five"): -18,
    ("slash", "eight"): -18,
    ("slash", "nine"): -16,
    ("two", "slash"): -12,
    ("five", "slash"): -12,
    ("seven", "slash"): -20,
    ("multiply", "four"): -20,
    ("multiply", "one"): -14,
    ("multiply", "seven"): -16,
    ("A", "V"): -50,
    ("V", "A"): -50,
    ("A", "W"): -40,
    ("W", "A"): -40,
    ("A", "Y"): -46,
    ("Y", "A"): -46,
    ("A", "T"): -42,
    ("T", "A"): -42,
    ("A", "v"): -20,
    ("A", "w"): -16,
    ("A", "y"): -20,
    ("L", "L"): -10,
    ("L", "I"): -8,
    ("L", "T"): -44,
    ("L", "V"): -44,
    ("L", "W"): -34,
    ("L", "Y"): -48,
    ("L", "y"): -22,
    ("L", "v"): -18,
    ("T", "exclam"): -18,
    ("T", "a"): -34,
    ("T", "o"): -36,
    ("T", "e"): -36,
    ("T", "c"): -34,
    ("T", "r"): -28,
    ("T", "s"): -26,
    ("T", "u"): -24,
    ("T", "y"): -24,
    ("T", "w"): -20,
    ("T", "period"): -48,
    ("T", "comma"): -48,
    ("V", "a"): -32,
    ("V", "e"): -32,
    ("V", "o"): -34,
    ("V", "r"): -24,
    ("V", "u"): -20,
    ("V", "period"): -52,
    ("V", "comma"): -52,
    ("W", "a"): -28,
    ("W", "e"): -28,
    ("W", "o"): -30,
    ("W", "r"): -22,
    ("W", "period"): -42,
    ("W", "comma"): -42,
    ("Y", "a"): -40,
    ("Y", "e"): -40,
    ("Y", "o"): -42,
    ("Y", "u"): -30,
    ("Y", "p"): -30,
    ("Y", "period"): -56,
    ("Y", "comma"): -56,
    ("F", "a"): -24,
    ("F", "e"): -22,
    ("F", "o"): -24,
    ("F", "r"): -18,
    ("F", "period"): -56,
    ("F", "comma"): -56,
    ("P", "a"): -18,
    ("P", "e"): -16,
    ("P", "o"): -16,
    ("P", "A"): -38,
    ("P", "period"): -66,
    ("P", "comma"): -66,
    ("R", "a"): -10,
    ("R", "o"): -12,
    ("R", "e"): -12,
    ("R", "u"): -10,
    ("R", "y"): -14,
    ("K", "o"): -18,
    ("K", "e"): -18,
    ("K", "u"): -14,
    ("K", "y"): -16,
    ("D", "e"): -10,
    ("D", "o"): -8,
    ("D", "A"): -20,
    ("D", "V"): -22,
    ("D", "Y"): -26,
    ("O", "A"): -18,
    ("O", "V"): -20,
    ("O", "Y"): -22,
    ("C", "l"): -8,
    ("G", "l"): -8,
    ("S", "t"): -8,
    ("S", "h"): -6,
    ("S", "w"): -12,
    ("S", "u"): -8,
    ("r", "a"): -14,
    ("r", "e"): -12,
    ("r", "o"): -14,
    ("r", "c"): -12,
    ("r", "d"): -12,
    ("r", "g"): -10,
    ("r", "y"): -10,
    ("r", "period"): -38,
    ("r", "comma"): -38,
    ("f", "a"): -14,
    ("f", "o"): -14,
    ("f", "e"): -12,
    ("f", "f"): -20,
    ("f", "i"): -8,
    ("f", "l"): -6,
    ("f", "s"): -10,
    ("f", "t"): -8,
    ("v", "a"): -16,
    ("v", "e"): -16,
    ("v", "o"): -16,
    ("v", "period"): -38,
    ("v", "comma"): -38,
    ("w", "a"): -14,
    ("w", "e"): -14,
    ("w", "o"): -14,
    ("w", "d"): -10,
    ("w", "period"): -34,
    ("w", "comma"): -34,
    ("y", "a"): -14,
    ("y", "e"): -14,
    ("y", "o"): -16,
    ("y", "s"): -8,
    ("y", "period"): -38,
    ("y", "comma"): -38,
    ("h", "y"): -6,
    ("b", "y"): -10,
    ("j", "a"): -10,
    ("k", "e"): -14,
    ("k", "o"): -16,
    ("a", "v"): -14,
    ("a", "w"): -12,
    ("a", "y"): -14,
    ("e", "v"): -12,
    ("e", "w"): -10,
    ("e", "y"): -12,
    ("o", "v"): -14,
    ("o", "w"): -12,
    ("o", "y"): -14,
    ("t", "o"): -10,
    ("t", "e"): -8,
    ("t", "a"): -8,
    ("d", "j"): -6,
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
        fsSelection=0x00C0,
        achVendID="M3TE",
    )

    fb.setupPost(italicAngle=0.0, underlinePosition=-100, underlineThickness=62, isFixedPitch=0)
    fb.setupHead(unitsPerEm=UPM, flags=0x000B, macStyle=0, created=3880000000, modified=3880000000)
    fb.setupMaxp()

    gasp = newTable("gasp")
    gasp.version = 1
    gasp.gaspRange = {0xFFFF: 0x000A}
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
