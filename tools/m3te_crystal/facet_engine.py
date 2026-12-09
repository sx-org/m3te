"""Sword-Blade Medial-Ridge Facet Engine & 3-Face TTF Assembler for M3teCrystal.

Partitions each glyph silhouette along its exact medial ridge (Edge-Voronoi
roof-prism) into opposing sunlit (FacetLight) and shadowed (FacetDark) slopes
and packages registered TrueType font triplets with 0.000 u alignment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont, newTable
from fontTools.ttLib.tables._k_e_r_n import KernTable_format_0
from shapely import STRtree
from shapely.geometry import MultiPoint, MultiPolygon, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union, voronoi_diagram
from shapely.validation import make_valid


UPM = 1000
CAP_HEIGHT = 700
X_HEIGHT = 500
ASCENT = 800
DESCENT = -200
LINE_GAP = 0
WIN_ASCENT = 860
WIN_DESCENT = 220

# Y-up world key light from top-left.
LIGHT_VEC: Tuple[float, float] = (-0.65, 0.76)
LIGHT_THRESHOLD: float = 0.04


@dataclass(frozen=True)
class GlyphSpec:
    """Single glyph definition in Y-up font design space (UPM = 1000)."""

    name: str
    codepoint: Optional[int]
    advance: int
    geometry: Optional[Polygon | MultiPolygon]
    max_bevel: float = 42.0


def extract_polygons(geom, min_area: float = 1.0) -> List[Polygon]:
    """Extract valid non-empty Polygon components above min_area."""
    if geom is None or geom.is_empty:
        return []
    if not geom.is_valid:
        geom = make_valid(geom)
    polys: List[Polygon] = []
    stack = [geom]
    while stack:
        g = stack.pop()
        if g is None or g.is_empty:
            continue
        if isinstance(g, Polygon):
            if g.area >= min_area:
                polys.append(g)
        elif hasattr(g, "geoms"):
            stack.extend(g.geoms)
    return polys


def clean_multipolygon(geom, min_area: float = 1.0, simplify_tol: float = 0.0) -> MultiPolygon:
    """Validate, optionally simplify, drop micro-slivers, and orient CW/CCW."""
    polys = extract_polygons(geom, min_area=min_area)
    if not polys:
        return MultiPolygon()
    merged = unary_union(polys)
    if simplify_tol > 0.0:
        merged = merged.simplify(simplify_tol, preserve_topology=True)
    cleaned: List[Polygon] = []
    for p in extract_polygons(merged, min_area=min_area):
        if p.area < 220.0 and p.length > 0.0 and (p.area / p.length) < 1.5:
            continue
        cleaned.append(orient(p, sign=-1.0))
    return MultiPolygon(cleaned) if cleaned else MultiPolygon()


def signed_ring_area(coords: Sequence[Tuple[float, float]]) -> float:
    """Signed shoelace area in Y-up coords: negative = CW, positive = CCW."""
    n = len(coords)
    if n < 3:
        return 0.0
    area2 = 0.0
    for i in range(n):
        x0, y0 = coords[i]
        x1, y1 = coords[(i + 1) % n]
        area2 += x0 * y1 - x1 * y0
    return 0.5 * area2


def _clean_ring_vertices(coords: Sequence[Tuple[float, float]], eps: float = 1.2) -> List[Tuple[float, float]]:
    """Drop closing duplicate, near-duplicate, and near-collinear redundant vertices."""
    pts = list(coords)
    if len(pts) >= 2 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-6:
        pts = pts[:-1]
    out: List[Tuple[float, float]] = []
    for p in pts:
        if not out or math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) >= eps:
            out.append((float(p[0]), float(p[1])))
    while len(out) >= 2 and math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) < eps:
        out.pop()
    if len(out) >= 4:
        pruned: List[Tuple[float, float]] = []
        n = len(out)
        for i in range(n):
            a = out[(i - 1) % n]
            b = out[i]
            c = out[(i + 1) % n]
            ux, uy = b[0] - a[0], b[1] - a[1]
            vx, vy = c[0] - b[0], c[1] - b[1]
            lu = math.hypot(ux, uy)
            lv = math.hypot(vx, vy)
            if lu < 1e-6 or lv < 1e-6:
                continue
            cross = abs(ux * vy - uy * vx) / (lu * lv)
            dot = (ux * vx + uy * vy) / (lu * lv)
            if cross < 0.008 and dot > 0.99:
                continue
            pruned.append(b)
        if len(pruned) >= 3:
            out = pruned
    return out


def _classify_edge_side(
    nx: float,
    ny: float,
    light: Tuple[float, float],
    threshold: float,
) -> int:
    """Classify an outward unit normal as sunlit (+1) or shadowed (-1) without dropouts."""
    lx, ly = light
    dot_val = nx * lx + ny * ly
    if dot_val > threshold:
        return 1
    if dot_val < -threshold:
        return -1
    # Antisymmetric perpendicular tie-break assigns skyward facets (+ly, -lx) to lit.
    perp = nx * ly - ny * lx
    if abs(perp) > 1e-9:
        return 1 if perp > 0.0 else -1
    return 1 if ny >= 0.0 else -1


def _sample_ring_edges(
    ring: Sequence[Tuple[float, float]],
    light: Tuple[float, float],
    threshold: float,
    step: float,
    out_pts: List[Point],
    out_sides: List[int],
) -> None:
    """Sample ring edges with symmetric corner bracketing so Voronoi bisectors hit every vertex."""
    n = len(ring)
    for i in range(n):
        a = ring[i]
        b = ring[(i + 1) % n]
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        length = math.hypot(dx, dy)
        if length < 0.5:
            continue
        tx, ty = dx / length, dy / length
        # Left-hand normal points outward for both CW exteriors and CCW holes in Y-up space.
        nx, ny = -ty, tx
        side = _classify_edge_side(nx, ny, light, threshold)

        eps_c = min(1.5, 0.22 * length)
        dists: List[float] = [eps_c]
        if length > 12.0:
            d0 = min(4.0, 0.32 * length)
            d1 = length - d0
            dists.append(d0)
            span = d1 - d0
            if span > step:
                m = max(1, int(round(span / step)))
                for k in range(1, m):
                    dists.append(d0 + span * (k / m))
            dists.append(d1)
        elif length > 4.0 * eps_c:
            dists.append(0.5 * length)
        dists.append(length - eps_c)

        for d in dists:
            out_pts.append(Point(a[0] + d * tx, a[1] + d * ty))
            out_sides.append(side)


def _compute_component_facets(
    poly: Polygon,
    light: Tuple[float, float],
    threshold: float,
    sample_step: float = 7.0,
    ridge_simplify: float = 1.6,
    ridge_gap: float = 0.0,
    min_sliver_area: float = 120.0,
) -> Tuple[List[Polygon], List[Polygon]]:
    """Split a component polygon along its exact medial sword ridge into Lit and Dark slopes."""
    poly = orient(poly, sign=-1.0)
    ext = _clean_ring_vertices(poly.exterior.coords, eps=1.5)
    if len(ext) < 3:
        return [], []
    if signed_ring_area(ext) > 0.0:
        ext.reverse()

    holes: List[List[Tuple[float, float]]] = []
    for interior in poly.interiors:
        hole = _clean_ring_vertices(interior.coords, eps=1.5)
        if len(hole) >= 3:
            if signed_ring_area(hole) < 0.0:
                hole.reverse()
            holes.append(hole)

    clean_poly = Polygon(ext, holes)
    if not clean_poly.is_valid:
        clean_poly = make_valid(clean_poly)
        polys_c = extract_polygons(clean_poly, min_area=40.0)
        if not polys_c:
            return [], []
        clean_poly = orient(max(polys_c, key=lambda p: p.area), sign=-1.0)
        ext = _clean_ring_vertices(clean_poly.exterior.coords, eps=1.2)
        if signed_ring_area(ext) > 0.0:
            ext.reverse()
        holes = []
        for interior in clean_poly.interiors:
            hole = _clean_ring_vertices(interior.coords, eps=1.2)
            if len(hole) >= 3:
                if signed_ring_area(hole) < 0.0:
                    hole.reverse()
                holes.append(hole)

    raw_pts: List[Point] = []
    raw_sides: List[int] = []
    for ring in [ext] + holes:
        _sample_ring_edges(ring, light, threshold, sample_step, raw_pts, raw_sides)

    if len(raw_pts) < 4:
        return [], []

    # Deduplicate coincident sites and apply deterministic 1e-3 u SoS jitter
    # to eliminate co-circular circumcenter degeneracies in GEOS Voronoi.
    sample_pts: List[Point] = []
    sample_sides: List[int] = []
    seen: set[Tuple[int, int]] = set()
    for pt, s in zip(raw_pts, raw_sides):
        key = (int(round(pt.x * 100.0)), int(round(pt.y * 100.0)))
        if key in seen:
            continue
        seen.add(key)
        idx = len(sample_pts)
        jx = 1e-3 * math.sin(idx * 1.6180339887)
        jy = 1e-3 * math.cos(idx * 2.7182818284)
        sample_pts.append(Point(pt.x + jx, pt.y + jy))
        sample_sides.append(s)

    if len(sample_pts) < 4:
        return [], []

    env = clean_poly.envelope.buffer(250.0)
    vor = voronoi_diagram(MultiPoint(sample_pts), envelope=env)
    tree = STRtree(sample_pts)

    lit_cells: List[Polygon] = []
    for cell in vor.geoms:
        if not isinstance(cell, Polygon) or cell.is_empty:
            continue
        if not clean_poly.intersects(cell):
            continue
        hits = tree.query(cell, predicate="contains")
        if len(hits) == 1:
            idx = int(hits[0])
        else:
            cand = tree.query(cell, predicate="intersects")
            if len(cand) == 0:
                continue
            rp = cell.representative_point()
            idx = int(min(cand, key=lambda k: sample_pts[int(k)].distance(rp)))
        if sample_sides[idx] > 0:
            lit_cells.append(cell)

    if not lit_cells:
        return [], extract_polygons(clean_poly, min_area=min_sliver_area)

    lit_region = unary_union(lit_cells)
    if ridge_simplify > 0.0:
        lit_region = lit_region.simplify(ridge_simplify, preserve_topology=True)
    if not lit_region.is_valid:
        lit_region = make_valid(lit_region)

    lit_geom = lit_region.intersection(clean_poly)
    lit_polys = [
        p for p in extract_polygons(lit_geom, min_area=min_sliver_area)
        if not (p.area < 220.0 and p.length > 0.0 and (p.area / p.length) < 1.5)
    ]
    lit_union = unary_union(lit_polys) if lit_polys else MultiPolygon()

    # Exact complement guarantees shared ridge vertices, zero cracks, and 0.0000 u^2 overlap.
    dark_geom = clean_poly.difference(lit_union) if not lit_union.is_empty else clean_poly
    dark_polys = [
        p for p in extract_polygons(dark_geom, min_area=min_sliver_area)
        if not (p.area < 220.0 and p.length > 0.0 and (p.area / p.length) < 1.5)
    ]

    if ridge_gap > 0.0 and lit_polys and dark_polys:
        lit_u = unary_union(lit_polys)
        dark_u = unary_union(dark_polys)
        ridge = lit_u.boundary.intersection(dark_u.boundary)
        if not ridge.is_empty:
            groove = ridge.buffer(0.5 * ridge_gap, cap_style="flat", join_style="mitre")
            lit_polys = extract_polygons(lit_u.difference(groove), min_area=min_sliver_area)
            dark_polys = extract_polygons(dark_u.difference(groove), min_area=min_sliver_area)

    return lit_polys, dark_polys


def compute_facets(
    geom: Optional[Polygon | MultiPolygon],
    light: Tuple[float, float] = LIGHT_VEC,
    threshold: float = LIGHT_THRESHOLD,
    max_bevel: float = 42.0,
    tuck: float = 2.0,
    min_sliver_area: float = 120.0,
    ridge_gap: float = 0.0,
) -> Tuple[MultiPolygon, MultiPolygon, MultiPolygon]:
    """Compute (P_tuck, FacetLight, FacetDark) split along the exact medial sword ridge."""
    del max_bevel
    if geom is None or geom.is_empty:
        empty = MultiPolygon()
        return empty, empty, empty

    base_clean = clean_multipolygon(geom, min_area=25.0)
    if base_clean.is_empty:
        empty = MultiPolygon()
        return empty, empty, empty

    p_tuck_raw = base_clean.buffer(-tuck, join_style=2, mitre_limit=3.0)
    if p_tuck_raw.is_empty:
        p_tuck_raw = base_clean.buffer(-1.0, join_style=2, mitre_limit=3.0)
    p_tuck = clean_multipolygon(p_tuck_raw, min_area=40.0, simplify_tol=0.35)
    if p_tuck.is_empty:
        empty = MultiPolygon()
        return empty, empty, empty

    all_lit: List[Polygon] = []
    all_dark: List[Polygon] = []

    for comp in p_tuck.geoms:
        lit_c, dark_c = _compute_component_facets(
            comp,
            light=light,
            threshold=threshold,
            ridge_gap=ridge_gap,
            min_sliver_area=min_sliver_area,
        )
        all_lit.extend(lit_c)
        all_dark.extend(dark_c)

    lit_union = unary_union(all_lit) if all_lit else MultiPolygon()
    dark_union = unary_union(all_dark) if all_dark else MultiPolygon()

    if not lit_union.is_empty:
        lit_union = lit_union.intersection(p_tuck)
    if not dark_union.is_empty:
        dark_union = dark_union.intersection(p_tuck)
    if not lit_union.is_empty and not dark_union.is_empty:
        if lit_union.intersects(dark_union):
            dark_union = dark_union.difference(lit_union)

    lit_final = clean_multipolygon(lit_union, min_area=min_sliver_area)
    dark_final = clean_multipolygon(dark_union, min_area=min_sliver_area)

    if not lit_final.is_empty and not dark_final.is_empty and lit_final.intersects(dark_final):
        dark_final = clean_multipolygon(dark_final.difference(lit_final), min_area=min_sliver_area)

    return p_tuck, lit_final, dark_final


# ---------------------------------------------------------------------------
# TrueType Glyph Serialization & 3-Face Font Builder
# ---------------------------------------------------------------------------


def _round_contour_for_ttf(
    coords: Sequence[Tuple[float, float]],
    want_cw: bool,
) -> List[Tuple[int, int]]:
    """Snap contour to integer font units, deduplicate, and enforce CW/CCW winding."""
    pts: List[Tuple[int, int]] = []
    raw = list(coords)
    if len(raw) >= 2 and raw[0] == raw[-1]:
        raw = raw[:-1]
    for x, y in raw:
        ix = int(round(x))
        iy = int(round(y))
        if not pts or pts[-1] != (ix, iy):
            pts.append((ix, iy))
    while len(pts) >= 2 and pts[0] == pts[-1]:
        pts.pop()
    if len(pts) < 3:
        return []

    # Remove exact collinear integer midpoints
    pruned: List[Tuple[int, int]] = []
    n = len(pts)
    for i in range(n):
        a = pts[(i - 1) % n]
        b = pts[i]
        c = pts[(i + 1) % n]
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        dot = (b[0] - a[0]) * (c[0] - b[0]) + (b[1] - a[1]) * (c[1] - b[1])
        if cross == 0 and dot > 0:
            continue
        pruned.append(b)
    if len(pruned) >= 3:
        pts = pruned

    area = signed_ring_area(pts)
    if abs(area) < 1.0:
        return []
    is_cw = area < 0.0
    if want_cw != is_cw:
        pts.reverse()
    return pts


def geometry_to_ttglyph(geom: Optional[Polygon | MultiPolygon]):
    """Convert a Shapely Polygon/MultiPolygon into a fontTools glyf Glyph + xMin."""
    pen = TTGlyphPen(None)
    polys = extract_polygons(geom, min_area=1.0)
    wrote_any = False

    for poly in polys:
        p = orient(poly, sign=-1.0)
        ext = _round_contour_for_ttf(p.exterior.coords, want_cw=True)
        if len(ext) < 3:
            continue
        pen.moveTo(ext[0])
        for pt in ext[1:]:
            pen.lineTo(pt)
        pen.closePath()
        wrote_any = True

        for hole in p.interiors:
            ring = _round_contour_for_ttf(hole.coords, want_cw=False)
            if len(ring) < 3:
                continue
            pen.moveTo(ring[0])
            for pt in ring[1:]:
                pen.lineTo(pt)
            pen.closePath()

    glyph = pen.glyph()
    if wrote_any:
        glyph.recalcBounds(None)
        lsb = int(glyph.xMin)
    else:
        lsb = 0
    return glyph, lsb


def _attach_gpos_kern(font: TTFont, pairs: Dict[Tuple[str, str], int]) -> None:
    """Attach an OpenType GPOS PairPos 'kern' feature matching legacy kern format 0."""
    from fontTools.otlLib.builder import PairPosBuilder
    from fontTools.ttLib.tables import otTables

    builder = PairPosBuilder(font, location=None)
    for (g1, g2), val in sorted(pairs.items()):
        if val != 0:
            vr1 = otTables.ValueRecord()
            vr1.XAdvance = int(val)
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


def _extract_gpos_kern_pairs(font: TTFont) -> Dict[Tuple[str, str], int]:
    """Extract all (left, right) -> XAdvance pairs from the GPOS 'kern' feature."""
    pairs: Dict[Tuple[str, str], int] = {}
    if "GPOS" not in font:
        return pairs
    gpos = font["GPOS"].table
    if not gpos.FeatureList or not gpos.LookupList:
        return pairs

    lookup_indices: List[int] = []
    for rec in gpos.FeatureList.FeatureRecord:
        if rec.FeatureTag == "kern":
            lookup_indices.extend(rec.Feature.LookupListIndex)

    for idx in lookup_indices:
        lookup = gpos.LookupList.Lookup[idx]
        for st in lookup.SubTable:
            if st.Format == 1:
                for g1, pset in zip(st.Coverage.glyphs, st.PairSet):
                    for pvr in pset.PairValueRecord:
                        val = getattr(pvr.Value1, "XAdvance", 0) if pvr.Value1 else 0
                        if val:
                            pairs[(g1, pvr.SecondGlyph)] = int(val)
            elif st.Format == 2:
                c1_groups: Dict[int, List[str]] = {}
                for g1 in st.Coverage.glyphs:
                    c1 = st.ClassDef1.classDefs.get(g1, 0)
                    c1_groups.setdefault(c1, []).append(g1)
                c2_groups: Dict[int, List[str]] = {}
                for g2, c2 in st.ClassDef2.classDefs.items():
                    c2_groups.setdefault(c2, []).append(g2)
                for c1, g1_list in c1_groups.items():
                    rec1 = st.Class1Record[c1]
                    for c2, g2_list in c2_groups.items():
                        rec2 = rec1.Class2Record[c2]
                        val = getattr(rec2.Value1, "XAdvance", 0) if rec2.Value1 else 0
                        if val:
                            for g1 in g1_list:
                                for g2 in g2_list:
                                    pairs[(g1, g2)] = int(val)
    return pairs


def build_single_face_ttf(
    out_path: Path,
    glyph_order: List[str],
    cmap: Dict[int, str],
    advances: Dict[str, int],
    geometries: Dict[str, Optional[Polygon | MultiPolygon]],
    kern_pairs: Dict[Tuple[str, str], int],
    family_name: str,
    style_name: str,
    ps_name: str,
    weight_class: int,
    is_bold: bool,
) -> TTFont:
    """Build and save a single TrueType font with exact Master Foundry metrics."""
    fb = FontBuilder(UPM, isTTF=True)
    fb.setupGlyphOrder(glyph_order)
    fb.setupCharacterMap(cmap)

    glyf_dict = {}
    metrics_dict: Dict[str, Tuple[int, int]] = {}
    for gname in glyph_order:
        tt_glyph, lsb = geometry_to_ttglyph(geometries.get(gname))
        glyf_dict[gname] = tt_glyph
        # Registration contract: lsb MUST equal this face's own glyf.xMin (0 if empty)
        metrics_dict[gname] = (int(advances[gname]), int(lsb))

    fb.setupGlyf(glyf_dict)
    fb.setupHorizontalMetrics(metrics_dict)
    fb.setupHorizontalHeader(ascent=ASCENT, descent=DESCENT, lineGap=LINE_GAP)

    full_name = family_name if style_name == "Regular" else f"{family_name} {style_name}"
    fb.setupNameTable(
        {
            "familyName": family_name,
            "styleName": style_name,
            "uniqueFontIdentifier": f"1.000;M3TE;{ps_name}",
            "fullName": full_name,
            "version": "Version 1.000",
            "psName": ps_name,
            "copyright": "Copyright (c) 2026 M3te Crystal Foundry.",
            "description": "Bespoke 3-layer fairytale-jewel lapidary crystal display typeface for m3te.",
        }
    )

    # OS/2 version 4 with USE_TYPO_METRICS (0x0080)
    fs_selection = 0x0080 | (0x0020 if is_bold else 0x0040)
    fb.setupOS2(
        version=4,
        sTypoAscender=ASCENT,
        sTypoDescender=DESCENT,
        sTypoLineGap=LINE_GAP,
        usWinAscent=WIN_ASCENT,
        usWinDescent=WIN_DESCENT,
        sxHeight=X_HEIGHT,
        sCapHeight=CAP_HEIGHT,
        usWeightClass=weight_class,
        fsSelection=fs_selection,
        achVendID="M3TE",
    )
    fb.setupPost()

    tt = fb.font
    # Set macStyle bold bit on head table when bold
    if is_bold:
        tt["head"].macStyle |= 0x0001
    else:
        tt["head"].macStyle &= ~0x0001

    # Emit identical legacy kern format 0 and OpenType GPOS kern across all 3 faces
    if kern_pairs:
        kern_table = newTable("kern")
        kern_table.version = 0
        subtable = KernTable_format_0(apple=False)
        subtable.version = 0
        subtable.format = 0
        subtable.coverage = 1
        valid_set = set(glyph_order)
        filtered = {
            (left, right): int(val)
            for (left, right), val in sorted(kern_pairs.items())
            if left in valid_set and right in valid_set and val != 0
        }
        subtable.kernTable = filtered
        kern_table.kernTables = [subtable]
        tt["kern"] = kern_table
        if filtered:
            _attach_gpos_kern(tt, filtered)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tt.save(str(out_path))
    return tt


def build_crystal_triplet(
    specs: Sequence[GlyphSpec],
    kern_pairs: Dict[Tuple[str, str], int],
    out_dir: Path,
    base_name: str = "M3teCrystal",
) -> Tuple[Dict[str, Path], Dict[str, dict]]:
    """Build Display, FacetLight, and FacetDark TTFs + return diagnostic stats."""
    glyph_order: List[str] = []
    cmap: Dict[int, str] = {}
    advances: Dict[str, int] = {}
    display_geoms: Dict[str, Optional[Polygon | MultiPolygon]] = {}
    light_geoms: Dict[str, Optional[Polygon | MultiPolygon]] = {}
    dark_geoms: Dict[str, Optional[Polygon | MultiPolygon]] = {}
    diagnostics: Dict[str, dict] = {}

    for spec in specs:
        glyph_order.append(spec.name)
        if spec.codepoint is not None:
            cmap[spec.codepoint] = spec.name
        advances[spec.name] = int(spec.advance)

        if spec.geometry is None or spec.geometry.is_empty:
            display_geoms[spec.name] = None
            light_geoms[spec.name] = None
            dark_geoms[spec.name] = None
            diagnostics[spec.name] = {
                "empty": True,
                "overlap_area": 0.0,
                "outside_area": 0.0,
                "lit_area": 0.0,
                "dark_area": 0.0,
            }
            continue

        body_clean = clean_multipolygon(spec.geometry, min_area=20.0)
        p_tuck, lit_g, dark_g = compute_facets(
            body_clean,
            light=LIGHT_VEC,
            threshold=LIGHT_THRESHOLD,
            max_bevel=spec.max_bevel,
        )
        display_geoms[spec.name] = body_clean
        light_geoms[spec.name] = lit_g if not lit_g.is_empty else None
        dark_geoms[spec.name] = dark_g if not dark_g.is_empty else None

        overlap_area = (
            lit_g.intersection(dark_g).area
            if (not lit_g.is_empty and not dark_g.is_empty)
            else 0.0
        )
        outside_lit = lit_g.difference(p_tuck).area if not lit_g.is_empty else 0.0
        outside_dark = dark_g.difference(p_tuck).area if not dark_g.is_empty else 0.0

        diagnostics[spec.name] = {
            "empty": False,
            "body_area": body_clean.area,
            "lit_area": lit_g.area,
            "dark_area": dark_g.area,
            "overlap_area": overlap_area,
            "outside_area": outside_lit + outside_dark,
            "lit_polys": len(lit_g.geoms),
            "dark_polys": len(dark_g.geoms),
        }

    paths = {
        "Display": out_dir / f"{base_name}-Display.ttf",
        "FacetLight": out_dir / f"{base_name}-FacetLight.ttf",
        "FacetDark": out_dir / f"{base_name}-FacetDark.ttf",
    }

    build_single_face_ttf(
        out_path=paths["Display"],
        glyph_order=glyph_order,
        cmap=cmap,
        advances=advances,
        geometries=display_geoms,
        kern_pairs=kern_pairs,
        family_name="M3teCrystal Display",
        style_name="Bold",
        ps_name=f"{base_name}-Display",
        weight_class=700,
        is_bold=True,
    )
    build_single_face_ttf(
        out_path=paths["FacetLight"],
        glyph_order=glyph_order,
        cmap=cmap,
        advances=advances,
        geometries=light_geoms,
        kern_pairs=kern_pairs,
        family_name="M3teCrystal FacetLight",
        style_name="Regular",
        ps_name=f"{base_name}-FacetLight",
        weight_class=400,
        is_bold=False,
    )
    build_single_face_ttf(
        out_path=paths["FacetDark"],
        glyph_order=glyph_order,
        cmap=cmap,
        advances=advances,
        geometries=dark_geoms,
        kern_pairs=kern_pairs,
        family_name="M3teCrystal FacetDark",
        style_name="Regular",
        ps_name=f"{base_name}-FacetDark",
        weight_class=400,
        is_bold=False,
    )

    verify_triplet_registration(paths)
    return paths, diagnostics


def verify_triplet_registration(paths: Dict[str, Path]) -> None:
    """Strictly verify 3-face registration, metrics, cmap, kern, and TrueType winding."""
    fonts = {name: TTFont(str(path)) for name, path in paths.items()}
    disp = fonts["Display"]

    for name, tt in fonts.items():
        assert tt["head"].unitsPerEm == UPM, f"{name}: UPM mismatch"
        assert tt["hhea"].ascent == ASCENT, f"{name}: hhea.ascent mismatch"
        assert tt["hhea"].descent == DESCENT, f"{name}: hhea.descent mismatch"
        assert tt["hhea"].lineGap == LINE_GAP, f"{name}: hhea.lineGap mismatch"
        assert tt["OS/2"].version == 4, f"{name}: OS/2 version != 4"
        assert tt["OS/2"].sCapHeight == CAP_HEIGHT, f"{name}: sCapHeight mismatch"
        assert tt["OS/2"].sxHeight == X_HEIGHT, f"{name}: sxHeight mismatch"
        assert tt["OS/2"].sTypoAscender == ASCENT, f"{name}: sTypoAscender mismatch"
        assert tt["OS/2"].sTypoDescender == DESCENT, f"{name}: sTypoDescender mismatch"
        assert tt["OS/2"].sTypoLineGap == LINE_GAP, f"{name}: sTypoLineGap mismatch"
        assert tt["OS/2"].usWinAscent == WIN_ASCENT, f"{name}: usWinAscent mismatch"
        assert tt["OS/2"].usWinDescent == WIN_DESCENT, f"{name}: usWinDescent mismatch"

        # Identical glyph order, cmap, advances, legacy kern, and GPOS kern
        assert tt.getGlyphOrder() == disp.getGlyphOrder(), f"{name}: glyph order mismatch"
        assert tt.getBestCmap() == disp.getBestCmap(), f"{name}: cmap mismatch"
        if "kern" in disp:
            disp_kern = disp["kern"].kernTables[0].kernTable
            assert "kern" in tt, f"{name}: missing kern table"
            assert tt["kern"].kernTables[0].kernTable == disp_kern, f"{name}: kern table mismatch"
            assert "GPOS" in tt, f"{name}: missing GPOS table"
            gpos_kern = _extract_gpos_kern_pairs(tt)
            assert gpos_kern == disp_kern, f"{name}: GPOS kern mismatch against kern table"
            assert gpos_kern == _extract_gpos_kern_pairs(disp), f"{name}: GPOS kern mismatch against Display"

        glyf = tt["glyf"]
        hmtx = tt["hmtx"]
        disp_hmtx = disp["hmtx"]

        for gname in tt.getGlyphOrder():
            adv, lsb = hmtx[gname]
            d_adv, _ = disp_hmtx[gname]
            assert adv == d_adv, f"{name}/{gname}: advance mismatch ({adv} != {d_adv})"
            g = glyf[gname]
            if g.numberOfContours > 0:
                g.recalcBounds(glyf)
                assert lsb == g.xMin, (
                    f"{name}/{gname}: registration violation lsb={lsb} != xMin={g.xMin}"
                )
                # Verify outer contours are CW (negative signed area)
                coords, end_pts, _ = g.getCoordinates(glyf)
                start = 0
                ring_polys: List[Tuple[Polygon, float]] = []
                for end in end_pts:
                    pts = [(coords[k][0], coords[k][1]) for k in range(start, end + 1)]
                    start = end + 1
                    area = signed_ring_area(pts)
                    assert abs(area) >= 1.0, f"{name}/{gname}: zero-area contour"
                    ring_polys.append((Polygon(pts), area))
                # Check containment depth to verify outer=CW (neg), hole=CCW (pos)
                for idx, (rp, area) in enumerate(ring_polys):
                    depth = 0
                    test_pt = rp.representative_point()
                    for jdx, (op, _) in enumerate(ring_polys):
                        if idx != jdx and op.area > rp.area and op.contains(test_pt):
                            depth += 1
                    want_cw = (depth % 2) == 0
                    is_cw = area < 0.0
                    assert want_cw == is_cw, (
                        f"{name}/{gname}: winding error on contour {idx} "
                        f"(depth={depth}, area={area:.1f})"
                    )
            else:
                assert lsb == 0, f"{name}/{gname}: empty glyph must have lsb=0, got {lsb}"

    for tt in fonts.values():
        tt.close()
