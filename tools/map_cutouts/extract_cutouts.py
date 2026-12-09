#!/usr/bin/env python3
"""Extract panoramic watercolor pop-up paper cutouts and clean ground from world_map_pano_source.jpg (2688x3098)."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[2]
SRC_MAP = ROOT / "tools" / "map_cutouts" / "world_map_pano_source.jpg"
OUT_GROUND = ROOT / "assets" / "map" / "world_map.jpg"
OUT_BLUR = ROOT / "assets" / "map" / "world_map_blur.jpg"
OUT_ATLAS = ROOT / "assets" / "map" / "world_map_cutouts.png"
OUT_SX_DATA = ROOT / "src" / "game" / "map_cutouts_data.sx"

WING_W = 960
PANO_W = 2688
PANO_H = 3098


def _sx(x: int) -> int:
    return x + WING_W


def _sbox(x0: int, y0: int, x1: int, y1: int) -> tuple[int, int, int, int]:
    return (x0 + WING_W, y0, x1 + WING_W, y1)


def _spoly(pts: list[tuple[int, int]]) -> list[tuple[int, int]]:
    return [(x + WING_W, y) for x, y in pts]


@dataclass
class LandmarkDef:
    name: str
    zone: str
    box: tuple[int, int, int, int]          # (x0, y0, x1, y1) in 2688x3098 panoramic source
    base_y: int                             # ground hinge baseline in source pixels
    wind_amp: float                         # gentle breeze sway amplitude
    side: str                               # 'L', 'R', or 'C'
    method: str                             # segmentation recipe
    extract_order: int                      # higher = extracted first (front-to-back)
    edge_soft: float = 0.70                 # anti-aliased edge sigma
    pop_lift: float = 1.0                   # relative pop-up height factor
    poly: list[tuple[int, int]] | None = None
    holes: list[list[tuple[int, int]]] | None = None
    fill_holes: bool = True
    feather_right_px: int = 0               # optional soft fade into continuous right slope
    feather_left_px: int = 0                # optional soft fade into continuous left slope
    feather_bottom_px: int = 0              # optional soft fade into ground base crease


# All coordinates in 2688x3098 panoramic space (original 768px portrait strip occupies x in [960..1728]).
# Edge-straddling landmarks are extended cleanly across x=960/1728 so zero cutout shows a straight razor cut in landscape.
LANDMARKS: list[LandmarkDef] = [
    # --- Zone 5: Star Summit ---
    # Erased from clean ground and omitted from the cutout atlas; replaced at runtime by the 3D Star Summit Shrine.
    LandmarkDef(
        "summit_temple", "star_summit", (1216, 2, 1474, 256), 232, 0.000, "C", "summit_temple",
        50, 1.20, 1.08, fill_holes=True,
    ),
    # Full unchopped left crystal bouquet spanning x=896..1102
    LandmarkDef(
        "summit_crystal_l", "star_summit", (892, 578, 1106, 862), 846, 0.000, "L", "poly",
        45, 0.65, 1.15,
        poly=[
            (1040, 584), (1060, 645), (1044, 742), (1066, 724), (1098, 708), (1098, 754),
            (1060, 828), (1074, 832), (1060, 852), (1040, 838), (1018, 832), (998, 818),
            (960, 804), (924, 820), (898, 782), (900, 754), (928, 766), (944, 788),
            (932, 718), (944, 680), (968, 708), (978, 762), (998, 630),
        ],
    ),
    # Full unchopped right crystal cluster spanning x=1580..1765 (bottom smoothly feathered into ruby cliff rock!)
    LandmarkDef(
        "summit_crystal_r", "star_summit", (1576, 598, 1772, 902), 886, 0.000, "R", "poly",
        45, 0.65, 1.15,
        poly=[
            (1646, 604), (1688, 650), (1708, 744), (1718, 722), (1736, 710), (1746, 748),
            (1764, 822), (1758, 898), (1634, 898), (1602, 882), (1584, 840), (1604, 838),
            (1620, 848), (1592, 794), (1592, 756), (1624, 772), (1642, 812), (1624, 664),
        ],
        feather_bottom_px=28,
    ),
    # Soft feathered inner golden cloud crests framing the starry lavender sky.
    LandmarkDef(
        "summit_cloud_l", "star_summit", _sbox(0, 260, 232, 576), 548, 0.014, "L", "summit_cloud",
        15, 1.80, 0.85,
    ),
    LandmarkDef(
        "summit_cloud_r", "star_summit", _sbox(544, 270, 768, 594), 564, 0.014, "R", "summit_cloud",
        15, 1.80, 0.85,
    ),
    # Wing Star Summit crystals
    LandmarkDef(
        "wing_summit_crystal_fl", "star_summit", (42, 606, 224, 822), 808, 0.000, "L", "summit_wing_crystal",
        45, 0.65, 1.15, fill_holes=True,
    ),
    LandmarkDef(
        "wing_summit_crystal_ml", "star_summit", (264, 646, 348, 754), 744, 0.000, "L", "summit_wing_crystal",
        40, 0.60, 1.08, fill_holes=True,
    ),
    LandmarkDef(
        "wing_summit_crystal_mr", "star_summit", (1724, 486, 1894, 704), 686, 0.000, "R", "poly",
        42, 0.65, 1.15,
        poly=[
            (1766, 490), (1792, 526), (1790, 646), (1822, 578), (1856, 558), (1860, 594),
            (1836, 650), (1872, 622), (1880, 646), (1842, 684), (1750, 686), (1734, 652),
            (1748, 636), (1744, 530),
        ],
    ),
    LandmarkDef(
        "wing_summit_crystal_fr", "star_summit", (2460, 456, 2624, 668), 656, 0.000, "R", "summit_wing_crystal",
        45, 0.65, 1.15, fill_holes=True,
    ),

    # --- Zone 4: Ruby Cliffs ---
    LandmarkDef(
        "ruby_crystal_top_l", "ruby_cliffs", _sbox(192, 896, 246, 954), 948, 0.000, "L", "poly",
        40, 0.60, 1.08,
        poly=_spoly([
            (204, 900), (218, 916), (222, 932), (232, 924), (242, 936),
            (234, 950), (212, 952), (198, 944), (196, 920),
        ]),
    ),
    LandmarkDef(
        "ruby_crystal_amber_l", "ruby_cliffs", _sbox(142, 1006, 224, 1142), 1134, 0.000, "L", "poly",
        45, 0.65, 1.14,
        poly=_spoly([
            (164, 1012), (186, 1040), (188, 1084), (206, 1068), (210, 1096),
            (204, 1104), (216, 1108), (218, 1122), (200, 1134), (176, 1136),
            (154, 1124), (149, 1040),
        ]),
    ),
    LandmarkDef(
        "ruby_crystal_r1", "ruby_cliffs", _sbox(534, 1292, 588, 1348), 1342, 0.000, "R", "poly",
        40, 0.60, 1.08,
        poly=_spoly([
            (572, 1296), (582, 1316), (570, 1342), (550, 1344),
            (538, 1332), (538, 1322), (550, 1324), (554, 1314),
        ]),
    ),
    LandmarkDef(
        "ruby_crystal_r2", "ruby_cliffs", _sbox(476, 1380, 526, 1432), 1426, 0.000, "R", "poly",
        40, 0.60, 1.08,
        poly=_spoly([
            (512, 1384), (522, 1404), (512, 1426), (492, 1426),
            (480, 1410), (486, 1406), (498, 1414), (498, 1394),
        ]),
    ),
    LandmarkDef(
        "ruby_arch_l", "ruby_cliffs", _sbox(32, 1262, 224, 1458), 1446, 0.000, "L", "poly",
        55, 0.65, 1.22,
        poly=_spoly([
            (126, 1268), (160, 1300), (184, 1328), (184, 1376), (204, 1358),
            (210, 1382), (204, 1398), (216, 1398), (218, 1414), (206, 1424),
            (176, 1424), (154, 1416), (146, 1404), (148, 1394), (154, 1398),
            (154, 1346), (129, 1314), (105, 1352), (104, 1426), (110, 1422),
            (114, 1438), (94, 1452), (72, 1450), (40, 1438), (38, 1426),
            (56, 1426), (42, 1396), (48, 1378), (68, 1388), (66, 1342), (96, 1296),
        ]),
    ),
    # Wing Ruby Cliffs crystals
    LandmarkDef(
        "wing_ruby_amber_ml", "ruby_cliffs", (568, 1160, 680, 1280), 1270, 0.000, "L", "ruby_wing_amber",
        45, 0.65, 1.14, fill_holes=True,
    ),
    LandmarkDef(
        "wing_ruby_magenta_ml", "ruby_cliffs", (690, 1054, 766, 1126), 1120, 0.000, "L", "ruby_wing_magenta",
        45, 0.60, 1.10, fill_holes=True,
    ),
    LandmarkDef(
        "wing_ruby_creek_r", "ruby_cliffs", (1758, 1276, 1848, 1352), 1344, 0.000, "R", "ruby_wing_magenta",
        45, 0.60, 1.12, fill_holes=True,
    ),
    LandmarkDef(
        "wing_ruby_cliff_fr", "ruby_cliffs", (2476, 1178, 2600, 1278), 1268, 0.000, "R", "ruby_wing_magenta",
        45, 0.65, 1.16, fill_holes=True,
    ),

    # --- Zone 3: Amethyst Grove ---
    # Split left/right fern bouquets so each individual fern sways organically without empty box gaps!
    LandmarkDef(
        "amethyst_fern_l", "amethyst_grove", (956, 1668, 1140, 1802), 1792, 0.026, "L", "amethyst_fern_wide",
        70, 0.70, 1.08, fill_holes=False,
    ),
    LandmarkDef(
        "wing_amethyst_fern_l2", "amethyst_grove", (740, 1668, 956, 1802), 1792, 0.026, "L", "amethyst_fern_wide",
        70, 0.70, 1.08, fill_holes=False,
    ),
    LandmarkDef(
        "amethyst_fern_r", "amethyst_grove", (1568, 1678, 1732, 1806), 1796, 0.026, "R", "amethyst_fern_wide",
        70, 0.70, 1.08, fill_holes=False,
    ),
    LandmarkDef(
        "wing_amethyst_fern_r2", "amethyst_grove", (1742, 1692, 1922, 1808), 1798, 0.026, "R", "amethyst_fern_wide",
        70, 0.70, 1.08, fill_holes=False,
    ),
    # Full unchopped fg amethyst tree L (canopy wraps cleanly to x=924)
    LandmarkDef(
        "amethyst_tree_fg_l", "amethyst_grove", (920, 1452, 1118, 1742), 1726, 0.020, "L", "poly",
        50, 0.65, 1.20,
        poly=[
            (922, 1528), (944, 1524), (962, 1528), (966, 1492), (982, 1466), (1014, 1490),
            (1040, 1458), (1074, 1504), (1104, 1494), (1098, 1536), (1112, 1546),
            (1108, 1586), (1112, 1596), (1090, 1614), (1066, 1624), (1052, 1648),
            (1028, 1672), (1022, 1738), (998, 1738), (1004, 1676), (1004, 1648),
            (992, 1626), (958, 1624), (924, 1612), (920, 1564),
        ],
        holes=[
            [(996, 1618), (1008, 1618), (1006, 1642)],
            [(1032, 1624), (1056, 1624), (1030, 1654)],
        ],
    ),
    # Full unchopped fg amethyst tree R (canopy wraps cleanly to x=1760)
    LandmarkDef(
        "amethyst_tree_fg_r", "amethyst_grove", (1576, 1456, 1764, 1748), 1734, 0.020, "R", "poly",
        50, 0.65, 1.20,
        poly=[
            (1654, 1462), (1694, 1502), (1714, 1490), (1730, 1516), (1750, 1542),
            (1756, 1588), (1746, 1624), (1724, 1642), (1704, 1646), (1696, 1676),
            (1714, 1736), (1682, 1744), (1670, 1690), (1654, 1666), (1638, 1648),
            (1616, 1652), (1590, 1638), (1602, 1618), (1582, 1574), (1582, 1546),
            (1594, 1546), (1594, 1486), (1624, 1506),
        ],
        holes=[
            [(1642, 1642), (1666, 1642), (1672, 1666)],
        ],
    ),
    LandmarkDef(
        "amethyst_tree_bg_l", "amethyst_grove", _sbox(134, 1462, 252, 1676), 1666, 0.015, "L", "poly",
        30, 0.75, 1.08,
        poly=_spoly([
            (186, 1466), (218, 1504), (240, 1490), (246, 1516), (236, 1536),
            (242, 1584), (224, 1592), (210, 1586), (190, 1614), (186, 1668),
            (170, 1668), (176, 1606), (176, 1584), (156, 1580), (140, 1546),
            (148, 1518), (168, 1508), (164, 1492),
        ]),
        holes=[_spoly([(188, 1588), (202, 1586), (188, 1604)])],
    ),
    LandmarkDef(
        "amethyst_tree_bg_r", "amethyst_grove", _sbox(530, 1484, 638, 1694), 1684, 0.015, "R", "poly",
        30, 0.75, 1.08,
        poly=_spoly([
            (606, 1488), (632, 1510), (632, 1604), (612, 1616), (608, 1688),
            (586, 1688), (596, 1628), (584, 1608), (544, 1604), (534, 1584),
            (534, 1546), (552, 1514), (582, 1524), (586, 1506),
        ]),
        holes=[_spoly([(594, 1606), (608, 1606), (602, 1622)])],
    ),
    LandmarkDef(
        "amethyst_crystal_r", "amethyst_grove", _sbox(542, 1762, 648, 1882), 1872, 0.000, "R", "poly",
        70, 0.65, 1.16,
        poly=_spoly([
            (602, 1766), (618, 1794), (614, 1822), (636, 1804), (642, 1824),
            (628, 1854), (590, 1862), (566, 1874), (548, 1850), (548, 1842),
            (562, 1842), (546, 1822), (552, 1804), (576, 1818), (578, 1790),
        ]),
    ),
    LandmarkDef(
        "amethyst_crystal_l", "amethyst_grove", _sbox(38, 1862, 160, 1986), 1974, 0.000, "L", "amethyst_crystal",
        70, 0.65, 1.16, fill_holes=True,
    ),
    # Wing Amethyst Grove trees & crystals
    LandmarkDef(
        "wing_amethyst_tree_l2", "amethyst_grove", (748, 1452, 922, 1742), 1726, 0.020, "L", "poly",
        48, 0.65, 1.20,
        poly=[
            (840, 1458), (874, 1508), (912, 1496), (918, 1542), (918, 1612), (880, 1624),
            (866, 1646), (870, 1736), (842, 1736), (846, 1662), (812, 1622), (766, 1606),
            (754, 1572), (754, 1510), (776, 1484), (804, 1496),
        ],
        holes=[[(846, 1614), (866, 1614), (854, 1638)]],
    ),
    LandmarkDef(
        "wing_amethyst_tree_ml", "amethyst_grove", (616, 1462, 756, 1756), 1744, 0.018, "L", "amethyst_wing_tree",
        38, 0.70, 1.15, fill_holes=True,
    ),
    LandmarkDef(
        "wing_amethyst_cryst_fl", "amethyst_grove", (480, 1858, 608, 1998), 1984, 0.000, "L", "amethyst_crystal",
        70, 0.65, 1.16, fill_holes=True,
    ),
    LandmarkDef(
        "wing_amethyst_cryst_l2", "amethyst_grove", (760, 1862, 882, 1986), 1974, 0.000, "L", "amethyst_crystal",
        70, 0.65, 1.16, fill_holes=True,
    ),
    LandmarkDef(
        "wing_amethyst_tree_fr", "amethyst_grove", (2260, 1460, 2462, 1826), 1812, 0.020, "R", "amethyst_wing_tree",
        48, 0.70, 1.20, fill_holes=True,
    ),

    # --- Zone 2: Clover Glade ---
    LandmarkDef(
        "clover_crystal_top_l", "clover_glade", _sbox(94, 2118, 160, 2206), 2196, 0.000, "L", "emerald_crystal",
        65, 0.60, 1.12, fill_holes=True,
    ),
    LandmarkDef(
        "clover_crystal_r", "clover_glade", _sbox(544, 2138, 652, 2254), 2244, 0.000, "R", "emerald_crystal",
        70, 0.65, 1.18, fill_holes=True,
    ),
    LandmarkDef(
        "clover_crystal_fg_l", "clover_glade", _sbox(40, 2230, 160, 2358), 2348, 0.000, "L", "poly",
        70, 0.65, 1.20,
        poly=_spoly([
            (84, 2234), (112, 2262), (120, 2296), (146, 2272), (154, 2294),
            (142, 2318), (156, 2320), (150, 2338), (124, 2352), (104, 2352),
            (68, 2330), (44, 2298), (47, 2278), (72, 2286), (70, 2262),
        ]),
    ),
    # Full complete rounded mossy clover hill spanning both sides of x=960 (soft bottom crease into meadow!)
    LandmarkDef(
        "clover_hill_l", "clover_glade", (704, 2136, 1216, 2290), 2274, 0.000, "L", "poly",
        40, 0.90, 0.96,
        poly=[
            (960, 2146), (1012, 2144), (1064, 2166), (1100, 2194), (1120, 2220),
            (1156, 2224), (1202, 2254), (1208, 2274), (1178, 2284), (1130, 2280),
            (1090, 2266), (1032, 2276), (960, 2272), (888, 2276), (830, 2266),
            (790, 2280), (742, 2284), (712, 2274), (718, 2254), (764, 2224),
            (800, 2220), (820, 2194), (856, 2166), (908, 2144),
        ],
        feather_bottom_px=24,
    ),
    # Right mossy clover hills softly feathered into the broad right clover meadow (ZERO sharp vertical/bottom edge!)
    LandmarkDef(
        "clover_hill_r", "clover_glade", (1516, 2142, 1800, 2298), 2286, 0.000, "R", "poly",
        40, 0.90, 0.96,
        poly=[
            (1796, 2152), (1730, 2148), (1670, 2150), (1624, 2178), (1602, 2224),
            (1548, 2246), (1524, 2274), (1546, 2290), (1602, 2284), (1656, 2294),
            (1796, 2288),
        ],
        feather_right_px=72,
        feather_bottom_px=24,
    ),
    LandmarkDef(
        "clover_hill_low_r", "clover_glade", (1534, 2278, 1876, 2418), 2406, 0.000, "R", "poly",
        40, 0.90, 0.96,
        poly=[
            (1872, 2348), (1830, 2306), (1760, 2284), (1678, 2284), (1620, 2306),
            (1580, 2342), (1540, 2376), (1542, 2394), (1606, 2406), (1670, 2414),
            (1868, 2394),
        ],
        feather_right_px=56,
        feather_bottom_px=24,
    ),
    # Wing Clover Glade emerald crystals
    LandmarkDef(
        "wing_clover_cryst_fl", "clover_glade", (88, 2116, 166, 2212), 2202, 0.000, "L", "emerald_crystal",
        65, 0.60, 1.12, fill_holes=True,
    ),
    LandmarkDef(
        "wing_clover_cryst_ml1", "clover_glade", (234, 2178, 328, 2288), 2278, 0.000, "L", "emerald_crystal",
        70, 0.65, 1.16, fill_holes=True,
    ),
    LandmarkDef(
        "wing_clover_cryst_ml2", "clover_glade", (594, 2166, 696, 2270), 2260, 0.000, "L", "emerald_crystal",
        70, 0.65, 1.16, fill_holes=True,
    ),
    LandmarkDef(
        "wing_clover_cryst_l_top", "clover_glade", (758, 2118, 826, 2206), 2196, 0.000, "L", "emerald_crystal",
        65, 0.60, 1.12, fill_holes=True,
    ),
    LandmarkDef(
        "wing_clover_cryst_fr", "clover_glade", (2484, 2132, 2598, 2266), 2256, 0.000, "R", "emerald_crystal",
        70, 0.65, 1.18, fill_holes=True,
    ),

    # --- Zone 1: Dewdrop Shore ---
    # Complete unchopped rock islands, full coral clusters, and full crystal spires across x=960 and x=1728!
    LandmarkDef(
        "dewdrop_rock_u_l", "dewdrop_shore", (748, 2594, 1154, 2750), 2722, 0.000, "L", "dewdrop_rock",
        70, 0.80, 1.04, fill_holes=True,
    ),
    LandmarkDef(
        "dewdrop_rock_u_r", "dewdrop_shore", (1576, 2586, 1796, 2766), 2742, 0.000, "R", "poly",
        70, 0.75, 1.04,
        poly=[
            (1646, 2592), (1672, 2608), (1686, 2650), (1704, 2624), (1716, 2616),
            (1724, 2658), (1744, 2678), (1764, 2704), (1788, 2722), (1788, 2744),
            (1756, 2758), (1696, 2762), (1628, 2758), (1586, 2736), (1588, 2706),
            (1612, 2682), (1614, 2652), (1638, 2652), (1636, 2616),
        ],
    ),
    LandmarkDef(
        "dewdrop_coral_u_l", "dewdrop_shore", (788, 2480, 1128, 2660), 2642, 0.028, "L", "coral_peach",
        50, 0.65, 1.16, fill_holes=False,
    ),
    LandmarkDef(
        "dewdrop_coral_u_r", "dewdrop_shore", (1570, 2498, 1762, 2662), 2648, 0.028, "R", "coral_lavender",
        50, 0.65, 1.16, fill_holes=False,
    ),
    # Full upper-left blue crystal (ends naturally at x=948, zero vertical clip!)
    LandmarkDef(
        "dewdrop_crystal_u_l", "dewdrop_shore", (946, 2386, 1076, 2528), 2514, 0.000, "L", "poly",
        30, 0.65, 1.16,
        poly=[
            (988, 2390), (1018, 2416), (1022, 2464), (1032, 2438), (1054, 2428),
            (1060, 2454), (1046, 2488), (1070, 2484), (1062, 2502), (1032, 2518),
            (994, 2514), (958, 2486), (950, 2442), (968, 2438), (972, 2420),
        ],
    ),
    # Companion left crystal on the upper-left island (x=830..960)
    LandmarkDef(
        "wing_dewdrop_cryst_ul", "dewdrop_shore", (830, 2466, 962, 2616), 2604, 0.000, "L", "poly",
        30, 0.65, 1.14,
        poly=[
            (880, 2472), (912, 2504), (914, 2544), (946, 2512), (958, 2536), (944, 2594),
            (912, 2610), (874, 2610), (854, 2592), (836, 2524), (866, 2532), (864, 2506),
        ],
    ),
    # Full upper-right blue crystal (ends naturally at x=1746, zero vertical clip!)
    LandmarkDef(
        "dewdrop_crystal_u_r", "dewdrop_shore", (1634, 2414, 1748, 2540), 2530, 0.000, "R", "poly",
        30, 0.65, 1.16,
        poly=[
            (1708, 2418), (1726, 2450), (1742, 2462), (1744, 2488), (1724, 2520),
            (1680, 2534), (1648, 2516), (1640, 2500), (1656, 2494), (1648, 2476),
            (1652, 2454), (1674, 2468), (1680, 2486), (1684, 2442),
        ],
    ),
    # Companion turquoise crystal on upper-right island (x=1750..1846)
    LandmarkDef(
        "wing_dewdrop_cryst_ur", "dewdrop_shore", (1748, 2562, 1848, 2692), 2680, 0.000, "R", "poly",
        35, 0.65, 1.14,
        poly=[
            (1796, 2566), (1818, 2598), (1818, 2634), (1842, 2608), (1844, 2648),
            (1826, 2684), (1776, 2684), (1754, 2648), (1756, 2602), (1778, 2616),
        ],
    ),
    # Lower-left coral & twin crystals (complete across x=960!)
    LandmarkDef(
        "dewdrop_coral_d_l", "dewdrop_shore", (754, 2824, 1128, 3046), 3032, 0.028, "L", "coral_peach",
        50, 0.65, 1.16, fill_holes=False,
    ),
    LandmarkDef(
        "dewdrop_crystal_d_l", "dewdrop_shore", (946, 2774, 1076, 2916), 2902, 0.000, "L", "poly",
        30, 0.65, 1.16,
        poly=[
            (988, 2776), (1018, 2802), (1022, 2850), (1032, 2826), (1054, 2814),
            (1060, 2842), (1046, 2876), (1070, 2868), (1062, 2888), (1030, 2906),
            (992, 2900), (958, 2870), (950, 2826), (968, 2834), (972, 2808),
        ],
    ),
    # Lower-right corals (split into pink-lavender center coral + tall cool-violet wing coral branch!)
    LandmarkDef(
        "dewdrop_coral_d_r", "dewdrop_shore", (1572, 2890, 1738, 3048), 3036, 0.028, "R", "coral_lavender",
        50, 0.65, 1.16, fill_holes=False,
    ),
    LandmarkDef(
        "wing_dewdrop_coral_dr", "dewdrop_shore", (1730, 2748, 1924, 2978), 2966, 0.028, "R", "coral_violet",
        50, 0.65, 1.18, fill_holes=False,
    ),
    LandmarkDef(
        "dewdrop_crystal_d_r", "dewdrop_shore", (1634, 2800, 1738, 2924), 2912, 0.000, "R", "poly",
        30, 0.65, 1.16,
        poly=[
            (1706, 2802), (1724, 2834), (1732, 2898), (1678, 2916), (1646, 2898),
            (1640, 2884), (1654, 2878), (1646, 2860), (1652, 2836), (1674, 2852),
            (1682, 2870), (1684, 2826),
        ],
    ),
    # Wing Dewdrop Shore outer lagoon islets
    LandmarkDef(
        "wing_dewdrop_islet_fl", "dewdrop_shore", (560, 2896, 704, 3052), 3038, 0.012, "L", "dewdrop_islet",
        55, 0.70, 1.12, fill_holes=False,
    ),
    LandmarkDef(
        "wing_dewdrop_islet_fr", "dewdrop_shore", (2352, 2850, 2682, 3080), 3066, 0.016, "R", "dewdrop_islet",
        55, 0.70, 1.15, fill_holes=False,
    ),
]


def _largest_components(mask: np.ndarray, min_area: int = 80, keep_top_k: int = 2) -> np.ndarray:
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if num <= 1:
        return mask
    areas = [(stats[i, cv2.CC_STAT_AREA], i) for i in range(1, num) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    areas.sort(reverse=True)
    out = np.zeros_like(mask, dtype=np.uint8)
    for _, idx in areas[:keep_top_k]:
        out[labels == idx] = 255
    return out


def _fill_internal_holes(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def _grabcut_refine(rgb: np.ndarray, gc_mask: np.ndarray, iters: int = 5) -> np.ndarray:
    if not np.any((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)):
        return np.zeros(rgb.shape[:2], dtype=np.uint8)
    if not np.any((gc_mask == cv2.GC_BGD) | (gc_mask == cv2.GC_PR_BGD)):
        return np.full(rgb.shape[:2], 255, dtype=np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    m = gc_mask.copy()
    cv2.grabCut(bgr, m, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
    return np.where((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)


def _apply_edge_feathers(alpha: np.ndarray, lm: LandmarkDef) -> np.ndarray:
    if lm.feather_right_px <= 0 and lm.feather_left_px <= 0 and lm.feather_bottom_px <= 0:
        return alpha
    out = alpha.astype(np.float32)
    h, w = out.shape[:2]
    if lm.feather_right_px > 0:
        fw = min(w, lm.feather_right_px)
        t = np.linspace(1.0, 0.0, fw, dtype=np.float32)
        t = t * t * (3.0 - 2.0 * t)
        out[:, w - fw :] *= t[None, :]
    if lm.feather_left_px > 0:
        fw = min(w, lm.feather_left_px)
        t = np.linspace(0.0, 1.0, fw, dtype=np.float32)
        t = t * t * (3.0 - 2.0 * t)
        out[:, :fw] *= t[None, :]
    if lm.feather_bottom_px > 0:
        fh = min(h, lm.feather_bottom_px)
        t = np.linspace(1.0, 0.0, fh, dtype=np.float32)
        t = t * t * (3.0 - 2.0 * t)
        out[h - fh :, :] *= t[:, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def segment_landmark(rgb_full: np.ndarray, lm: LandmarkDef) -> np.ndarray:
    """Return clean anti-aliased uint8 alpha mask (0..255) within lm.box."""
    x0, y0, x1, y1 = lm.box
    crop = rgb_full[y0:y1, x0:x1]
    h, w = crop.shape[:2]

    if lm.method == "poly":
        assert lm.poly is not None
        mask = np.zeros((h, w), dtype=np.uint8)
        pts = np.array([[px - x0, py - y0] for px, py in lm.poly], dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)
        if lm.holes:
            for hole in lm.holes:
                hpts = np.array([[px - x0, py - y0] for px, py in hole], dtype=np.int32)
                cv2.fillPoly(mask, [hpts], 0)
        alpha = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), lm.edge_soft)
        return _apply_edge_feathers(np.clip(alpha, 0, 255).astype(np.uint8), lm)

    r = crop[:, :, 0].astype(np.float32)
    g = crop[:, :, 1].astype(np.float32)
    b = crop[:, :, 2].astype(np.float32)
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV).astype(np.float32)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    if lm.method == "summit_cloud":
        # Smooth organic cloud puff mask fading gently on ALL outer edges so it blends seamlessly into panoramic clouds!
        warm = np.clip((r - b - 10.0) / 18.0, 0.0, 1.0)
        yy = np.linspace(0.0, 1.0, h)[:, None]
        xx = np.linspace(0.0, 1.0, w)[None, :]
        vy = np.clip(yy / 0.20, 0.0, 1.0) * np.clip((1.0 - yy) / 0.20, 0.0, 1.0)
        # Smooth bell envelope on BOTH left and right edges (never a hard step at x=960/1728!).
        vx = np.clip(xx / 0.26, 0.0, 1.0) * np.clip((1.0 - xx) / 0.26, 0.0, 1.0)
        m = warm * vy * np.clip(vx * 1.6, 0.0, 1.0)
        m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), lm.edge_soft)
        return np.clip(m * 255.0, 0, 255).astype(np.uint8)

    gc = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    if x0 > 0:
        gc[:, :3] = cv2.GC_BGD
    if x1 < rgb_full.shape[1]:
        gc[:, -3:] = cv2.GC_BGD
    gc[:3, :] = cv2.GC_BGD
    gc[-3:, :] = cv2.GC_BGD

    if lm.method == "summit_temple":
        # Generous silhouette polygon spanning finial flare, 5 crown spikes, colonnade, flanking side crystals, and dais steps.
        temple_poly = np.array([
            [1344 - x0,   4 - y0],
            [1362 - x0,  18 - y0],
            [1368 - x0,  46 - y0],
            [1394 - x0,  36 - y0],
            [1414 - x0,  64 - y0],
            [1444 - x0,  46 - y0],
            [1448 - x0,  86 - y0],
            [1438 - x0, 128 - y0],
            [1442 - x0, 150 - y0],
            [1456 - x0, 146 - y0],
            [1468 - x0, 186 - y0],
            [1468 - x0, 218 - y0],
            [1440 - x0, 238 - y0],
            [1386 - x0, 250 - y0],
            [1344 - x0, 252 - y0],
            [1302 - x0, 250 - y0],
            [1248 - x0, 238 - y0],
            [1220 - x0, 218 - y0],
            [1220 - x0, 186 - y0],
            [1232 - x0, 146 - y0],
            [1246 - x0, 150 - y0],
            [1250 - x0, 128 - y0],
            [1240 - x0,  86 - y0],
            [1244 - x0,  46 - y0],
            [1274 - x0,  64 - y0],
            [1294 - x0,  36 - y0],
            [1320 - x0,  46 - y0],
            [1326 - x0,  18 - y0],
        ], dtype=np.int32)
        bin_m = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(bin_m, [temple_poly], 255)
        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        bin_m = cv2.dilate(bin_m, k5, iterations=1)

    elif lm.method == "summit_wing_crystal":
        # Golden-peach crystal spires rising out of lavender starry sky and soft cream clouds.
        sky = (b > r - 4.0) & (val < 240.0)
        cream_cloud = (val > 234.0) & (sat < 48.0) & ((r - b) < 38.0)
        cryst_fg = ((r - b) > 52.0) & (sat > 55.0) & (val < 246.0)
        cryst_pr = ((r - b) > 32.0) & (sat > 38.0) & (val < 248.0)
        gc[sky | cream_cloud] = cv2.GC_BGD
        gc[cryst_pr] = cv2.GC_PR_FGD
        gc[cryst_fg] = cv2.GC_FGD
        bin_m = _grabcut_refine(crop, gc, iters=6)
        bin_m = _largest_components(bin_m, min_area=200, keep_top_k=1)

    elif lm.method == "ruby_wing_magenta":
        # Direct HSV/chroma segmentation cleanly separates saturated crimson-pink crystals from peach terracotta rock.
        # Crimson-magenta crystals have high R-G (> 58) AND high saturation (> 105) AND cool pink B >= G - 18.
        bin_m = (((r - g) > 58.0) & (sat > 102.0) & (b >= g - 18.0) & (r > 150.0)).astype(np.uint8) * 255
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        bin_m = cv2.morphologyEx(bin_m, cv2.MORPH_CLOSE, k3, iterations=1)
        bin_m = _largest_components(bin_m, min_area=120, keep_top_k=1)

    elif lm.method == "ruby_wing_amber":
        # Luminous golden-amber crystal cluster against muted coral-peach mesa.
        cryst_fg = ((g - b) > 44.0) & (r > 218.0) & (g > 175.0)
        cryst_pr = ((g - b) > 28.0) & (r > 205.0) & (g > 162.0)
        rock_bg = ((g - b) < 22.0) | ((r - g) > 52.0) | (val < 175.0)
        gc[rock_bg] = cv2.GC_BGD
        gc[cryst_pr] = cv2.GC_PR_FGD
        gc[cryst_fg] = cv2.GC_FGD
        bin_m = _grabcut_refine(crop, gc, iters=6)
        bin_m = _largest_components(bin_m, min_area=200, keep_top_k=1)

    elif lm.method == "amethyst_fern_wide":
        # Direct luminous lavender frond mask keeps pale misty meadow 100% excluded (zero box edge!).
        bin_m = ((b > 212.0) & (r > 190.0) & ((b - g) > 28.0) & (sat > 44.0)).astype(np.uint8) * 255
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        bin_m = cv2.morphologyEx(bin_m, cv2.MORPH_CLOSE, k3, iterations=1)
        bin_m = _largest_components(bin_m, min_area=260, keep_top_k=2)

    elif lm.method == "amethyst_wing_tree":
        # Vibrant purple crystal canopy + dark brown trunk against misty lilac woodland.
        yy, xx = np.mgrid[0:h, 0:w]
        canopy_fg = ((b - g) > 38.0) & (sat > 72.0) & (yy < int(h * 0.68))
        canopy_pr = ((b - g) > 22.0) & (sat > 48.0) & (yy < int(h * 0.72))
        trunk_fg = (val < 155.0) & (r >= b - 8.0) & (yy > int(h * 0.50)) & (xx > int(w * 0.25)) & (xx < int(w * 0.78))
        mist_bg = ((sat < 42.0) & (val > 195.0)) | ((r > 205.0) & (g > 155.0) & (b < 160.0))
        gc[mist_bg] = cv2.GC_BGD
        gc[canopy_pr] = cv2.GC_PR_FGD
        gc[canopy_fg | trunk_fg] = cv2.GC_FGD
        bin_m = _grabcut_refine(crop, gc, iters=6)
        bin_m = _largest_components(bin_m, min_area=500, keep_top_k=1)

    elif lm.method == "amethyst_crystal":
        violet_fg = ((b - g) > 35) & (sat > 62)
        bright_spire = (b > 222) & (r > 205) & (b > g + 12)
        moss_bg = (g > b + 4) | (g > r + 4)
        mist_bg = (val > 215) & (sat < 36) & (b - g < 12)
        gc[moss_bg | mist_bg] = cv2.GC_BGD
        gc[bright_spire] = cv2.GC_PR_FGD
        gc[violet_fg] = cv2.GC_FGD
        bin_m = _grabcut_refine(crop, gc, iters=6)
        bin_m = _largest_components(bin_m, min_area=350, keep_top_k=1)

    elif lm.method == "emerald_crystal":
        em_fg = ((g - r) > 52) & (sat > 105)
        em_pr = ((g - r) > 32) & (sat > 72)
        grass_bg = (sat < 68) & (val > 180)
        brown_bg = (r > g - 6) & (val < 175)
        gc[grass_bg | brown_bg] = cv2.GC_BGD
        gc[em_pr] = cv2.GC_PR_FGD
        gc[em_fg] = cv2.GC_FGD
        bin_m = _grabcut_refine(crop, gc, iters=6)
        bin_m = _largest_components(bin_m, min_area=250, keep_top_k=1)

    elif lm.method == "coral_peach":
        water_bg = (b > r + 25) & (g > r + 15)
        coral_fg = (r - b > 30) & (r > 165)
        coral_pr = (r - b > 12) & (r > 145)
        gc[water_bg] = cv2.GC_BGD
        gc[coral_pr] = cv2.GC_PR_FGD
        gc[coral_fg] = cv2.GC_FGD
        bin_m = _grabcut_refine(crop, gc, iters=6)
        bin_m = _largest_components(bin_m, min_area=250, keep_top_k=3)

    elif lm.method == "coral_lavender":
        water_bg = (g > r + 18) & (b > r + 20)
        coral_fg = (r > g + 12) & (b > g + 22)
        coral_pr = (r > g + 2) & (b > g + 12)
        gc[water_bg] = cv2.GC_BGD
        gc[coral_pr] = cv2.GC_PR_FGD
        gc[coral_fg] = cv2.GC_FGD
        bin_m = _grabcut_refine(crop, gc, iters=6)
        bin_m = _largest_components(bin_m, min_area=250, keep_top_k=3)

    elif lm.method == "coral_violet":
        # Direct chroma mask for cool periwinkle-violet coral branches (keeps turquoise water gaps 100% transparent!).
        bin_m = (((b - g) > 26.0) & (r > 125.0) & (b > 170.0) & (r >= g - 18.0)).astype(np.uint8) * 255
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        bin_m = cv2.morphologyEx(bin_m, cv2.MORPH_CLOSE, k3, iterations=1)
        bin_m = _largest_components(bin_m, min_area=200, keep_top_k=1)

    elif lm.method == "dewdrop_rock":
        water_bg = (hue >= 88) & (hue <= 108) & (sat > 95) & (g > r + 28)
        coral_avoid = ((r - b) > 35) | ((r > g + 18) & (b > g + 24))
        rock_fg = ((val > 205) & (sat < 72)) | ((g > r + 8) & (g > b - 10) & (val > 185) & (sat < 90))
        rock_pr = (sat < 85) & (val > 135) & (val < 215) & (b > r - 12)
        gc[water_bg | coral_avoid] = cv2.GC_BGD
        gc[rock_pr] = cv2.GC_PR_FGD
        gc[rock_fg] = cv2.GC_FGD
        bin_m = _grabcut_refine(crop, gc, iters=6)
        bin_m = _largest_components(bin_m, min_area=500, keep_top_k=1)

    elif lm.method == "dewdrop_islet":
        # Complete freestanding coral + crystal + pearl islet surrounded by turquoise lagoon water.
        water_bg = (hue >= 88) & (hue <= 106) & (sat > 105) & (g > r + 35) & (b > r + 40)
        coral_fg = ((r - b) > 25) | ((r > g + 12) & (b > g + 18)) | ((b > g + 30) & (r > 120))
        pearl_cryst_fg = (val > 214) & (sat < 85)
        mint_cryst_fg = (g > 205) & (r > 160) & (sat < 115)
        gc[water_bg] = cv2.GC_BGD
        gc[coral_fg | pearl_cryst_fg | mint_cryst_fg] = cv2.GC_FGD
        bin_m = _grabcut_refine(crop, gc, iters=6)
        bin_m = _largest_components(bin_m, min_area=280, keep_top_k=4)

    else:
        raise ValueError(f"Unknown method: {lm.method}")

    if lm.fill_holes:
        bin_m = _fill_internal_holes(bin_m)
    alpha = cv2.GaussianBlur(bin_m.astype(np.float32), (0, 0), lm.edge_soft)
    return _apply_edge_feathers(np.clip(alpha, 0, 255).astype(np.uint8), lm)


def inpaint_patch(img: np.ndarray, mask: np.ndarray, radius: int = 9) -> np.ndarray:
    """Clean local watercolor inpainting for removing a front layer before cutting the layer behind it."""
    if not np.any(mask):
        return img
    ys, xs = np.where(mask > 0)
    h_img, w_img = img.shape[:2]
    pad = 24
    rx0, ry0 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
    rx1, ry1 = min(w_img, int(xs.max()) + pad + 1), min(h_img, int(ys.max()) + pad + 1)
    roi = img[ry0:ry1, rx0:rx1]
    rmask = mask[ry0:ry1, rx0:rx1]
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    rmask_d = cv2.dilate(rmask, k5, iterations=1)
    bgr = cv2.cvtColor(roi, cv2.COLOR_RGB2BGR)
    ns = cv2.inpaint(bgr, rmask_d, radius, cv2.INPAINT_NS)
    tel = cv2.inpaint(bgr, rmask_d, radius + 3, cv2.INPAINT_TELEA)
    blended = cv2.addWeighted(ns, 0.50, tel, 0.50, 0.0)
    out = img.copy()
    out[ry0:ry1, rx0:rx1] = cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)
    return out


def _reconstruct_summit_sky_cloud(orig: np.ndarray, temple_mask: np.ndarray) -> np.ndarray:
    """Replace the erased 2D temple region with clean lavender sky above and golden clouds below."""
    H, W = orig.shape[:2]
    out = orig.astype(np.float32)

    x0, y0, x1, y1 = 1208, 0, 1482, 268
    rw, rh = x1 - x0, y1 - y0
    yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)
    gx = xx + x0
    gy = yy + y0

    # Sample pure starry lavender sky rows (y=0..72 is 100% sky on both flanks) and extrapolate smoothly down behind the cloud horizon.
    left_sky = np.median(orig[0:76, 1166:1204].astype(np.float32), axis=1)
    right_sky = np.median(orig[0:76, 1484:1522].astype(np.float32), axis=1)
    left_sky = cv2.GaussianBlur(left_sky[:, None, :], (1, 15), 0)[:, 0, :]
    right_sky = cv2.GaussianBlur(right_sky[:, None, :], (1, 15), 0)[:, 0, :]
    sky_top = 0.5 * (left_sky[4] + right_sky[4])
    sky_bot = 0.5 * (left_sky[68] + right_sky[68])
    ty = np.clip(gy / 180.0, 0.0, 1.0)[:, :, None]
    sky_grad = sky_top[None, None, :] * (1.0 - ty) + sky_bot[None, None, :] * ty

    # Gentle starry bokeh detail copied strictly from pure upper-sky patches (y=0..70).
    patch_l = orig[0:70, 1148:1212].astype(np.float32)
    patch_r = orig[0:70, 1476:1540].astype(np.float32)
    sky_tile = np.concatenate([patch_l[:, ::-1, :], patch_r[:, ::-1, :], patch_l, patch_r], axis=1)
    sky_tile = cv2.resize(sky_tile, (rw, 190), interpolation=cv2.INTER_CUBIC)
    sky_detail = sky_tile - cv2.GaussianBlur(sky_tile, (0, 0), 14.0)
    sky_full = sky_grad.copy()
    sky_full[:190, :, :] = np.clip(sky_grad[:190, :, :] + sky_detail * 0.45, 0.0, 255.0)

    # Pure golden cloud fill sampled strictly inside solid cloud shoulders (no sky bleed).
    cloud_src_l = orig[205:335, 1020:1195].astype(np.float32)
    cloud_src_r = orig[205:335, 1495:1670].astype(np.float32)
    cloud_l_res = cv2.resize(cloud_src_l[:, ::-1, :], (rw, rh), interpolation=cv2.INTER_CUBIC)
    cloud_r_res = cv2.resize(cloud_src_r[:, ::-1, :], (rw, rh), interpolation=cv2.INTER_CUBIC)
    u_blend = np.clip(xx / max(1.0, float(rw - 1)), 0.0, 1.0)
    u_smooth = u_blend * u_blend * (3.0 - 2.0 * u_blend)
    cloud_full = cloud_l_res * (1.0 - u_smooth[:, :, None]) + cloud_r_res * u_smooth[:, :, None]

    # Gentle natural cloud arch horizon connecting left and right cloud banks cleanly.
    u_c = (gx - 1344.0) / 136.0
    horizon_y = 182.0 - 20.0 * np.clip(u_c * u_c, 0.0, 1.0) + 4.0 * np.cos(u_c * math.pi * 2.0)
    cloud_w = np.clip((gy - (horizon_y - 18.0)) / 36.0, 0.0, 1.0)
    cloud_w = cloud_w * cloud_w * (3.0 - 2.0 * cloud_w)
    rebuilt = sky_full * (1.0 - cloud_w[:, :, None]) + cloud_full * cloud_w[:, :, None]

    m_roi = (temple_mask[y0:y1, x0:x1] > 16).astype(np.uint8) * 255
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    m_dil = cv2.dilate(m_roi, k9, iterations=1)
    m_f = cv2.GaussianBlur((m_dil > 0).astype(np.float32), (0, 0), 4.5)[:, :, None]
    out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1.0 - m_f) + rebuilt * m_f
    return np.clip(out, 0, 255).astype(np.uint8)


def build_clean_ground(
    orig: np.ndarray,
    union_mask: np.ndarray,
    temple_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Reconstruct seamless watercolor ground in one union-mask pass so neighboring cutouts never smear."""
    H, W = orig.shape[:2]
    src = orig
    m_all = union_mask.copy()
    if temple_mask is not None and np.any(temple_mask > 16):
        src = _reconstruct_summit_sky_cloud(orig, temple_mask)
        # Temple region is reconstructed cleanly above; keep remaining landmarks in union inpaint.
        m_all = np.where(temple_mask > 16, 0, m_all).astype(np.uint8)

    m = (m_all > 24).astype(np.uint8) * 255
    m[:12, :] = 0
    m[H - 16 :, :] = 0

    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    m_dil = cv2.dilate(m, k7, iterations=1)
    m_dil[:12, :] = 0
    m_dil[H - 16 :, :] = 0

    bgr = cv2.cvtColor(src, cv2.COLOR_RGB2BGR)
    tel = cv2.inpaint(bgr, m_dil, 13, cv2.INPAINT_TELEA)
    ns = cv2.inpaint(bgr, m_dil, 11, cv2.INPAINT_NS)
    base = cv2.addWeighted(tel, 0.55, ns, 0.45, 0.0).astype(np.float32)

    soft = cv2.GaussianBlur(base, (0, 0), 3.0)
    dist = cv2.distanceTransform((m_dil > 0).astype(np.uint8), cv2.DIST_L2, 5)
    smooth_w = np.clip(dist / 14.0, 0.0, 0.80)[:, :, None]
    out_f = base * (1.0 - smooth_w) + soft * smooth_w

    m_feather = cv2.GaussianBlur((m_dil > 0).astype(np.float32), (0, 0), 2.0)[:, :, None]
    final_bgr = np.clip(bgr.astype(np.float32) * (1.0 - m_feather) + out_f * m_feather, 0, 255).astype(np.uint8)
    return cv2.cvtColor(final_bgr, cv2.COLOR_BGR2RGB)


def build_summit_shrine_cloud(
    cloud_l_rgb: np.ndarray,
    cloud_r_rgb: np.ndarray,
) -> tuple[LandmarkDef, np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """Compose a golden cloud cushion under the elevated 3D Star Summit Shrine from the summit cloud crests."""
    gx0 = int(round(0.428 * PANO_W))
    gx1 = int(round(0.572 * PANO_W))
    gy0 = 104
    gy1 = 212
    base_y = int(round(0.058 * PANO_H))
    w = gx1 - gx0
    h = gy1 - gy0

    # Sample luminous interior cloud puffs from summit_cloud_l and summit_cloud_r (strictly inside golden cloud fill).
    hl, wl = cloud_l_rgb.shape[:2]
    hr, wr = cloud_r_rgb.shape[:2]
    crest_l = cloud_l_rgb[int(hl * 0.16):int(hl * 0.68), int(wl * 0.08):int(wl * 0.72)].astype(np.float32)
    crest_r = cloud_r_rgb[int(hr * 0.16):int(hr * 0.68), int(wr * 0.28):int(wr * 0.92)].astype(np.float32)

    left_patch = cv2.resize(crest_l, (w, h), interpolation=cv2.INTER_CUBIC)
    right_patch = cv2.resize(crest_r, (w, h), interpolation=cv2.INTER_CUBIC)
    mid_patch = cv2.resize(crest_l[:, ::-1, :], (w, h), interpolation=cv2.INTER_CUBIC)

    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]

    # Smooth crossfade across left crest, center pillow, and right crest.
    t_lr = xx * xx * (3.0 - 2.0 * xx)
    base_rgb = left_patch * (1.0 - t_lr[:, :, None]) + right_patch * t_lr[:, :, None]
    mid_w = np.exp(-((xx - 0.5) / 0.24) ** 2) * 0.35
    rgb_f = base_rgb * (1.0 - mid_w[:, :, None]) + mid_patch * mid_w[:, :, None]

    # Subtle sunlit top highlight and warm peach underside shading matching the Star Summit clouds.
    top_lit = np.clip((0.55 - yy) / 0.55, 0.0, 1.0)[:, :, None]
    bot_warm = np.clip((yy - 0.50) / 0.50, 0.0, 1.0)[:, :, None]
    rgb_f = rgb_f + top_lit * np.array([[[10.0, 9.0, 4.0]]], dtype=np.float32)
    rgb_f = rgb_f - bot_warm * np.array([[[2.0, 7.0, 10.0]]], dtype=np.float32)
    rgb = np.clip(rgb_f, 0, 255).astype(np.uint8)

    # Billowy multi-lobe cumulus pillow mask: zero hard box edges, fuller under the shrine base.
    lobes = [
        (0.50, 0.56, 0.30, 0.42),
        (0.32, 0.60, 0.23, 0.36),
        (0.68, 0.60, 0.23, 0.36),
        (0.18, 0.66, 0.16, 0.28),
        (0.82, 0.66, 0.16, 0.28),
        (0.41, 0.46, 0.17, 0.30),
        (0.59, 0.46, 0.17, 0.30),
    ]
    field = np.zeros((h, w), dtype=np.float32)
    for cx, cy, rx, ry in lobes:
        d2 = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
        lobe = np.clip(1.0 - d2, 0.0, 1.0)
        lobe = lobe * lobe * (3.0 - 2.0 * lobe)
        field = np.maximum(field, lobe)

    # Edge safety fade so alpha reaches 0 cleanly before every sprite border.
    edge_x = np.clip(xx / 0.08, 0.0, 1.0) * np.clip((1.0 - xx) / 0.08, 0.0, 1.0)
    edge_y = np.clip(yy / 0.10, 0.0, 1.0) * np.clip((1.0 - yy) / 0.14, 0.0, 1.0)
    alpha_f = np.clip(field * 1.35, 0.0, 1.0) * edge_x * edge_y
    alpha_f = cv2.GaussianBlur(alpha_f, (0, 0), 2.4)
    alpha = np.clip(alpha_f * 238.0, 0, 255).astype(np.uint8)

    lm = LandmarkDef(
        "summit_shrine_cloud", "star_summit", (gx0, gy0, gx1, gy1), base_y, 0.008, "C", "summit_cloud",
        15, 2.20, 0.72,
    )
    return (lm, rgb, alpha, (gx0, gy0, gx1, gy1))


def make_shadow_sprite(alpha: np.ndarray, scale: float = 0.5) -> Image.Image:
    """Create vertically pre-flipped, softly blurred cast shadow with smooth far-edge fade."""
    pad = 8
    padded = cv2.copyMakeBorder(alpha, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    sw = max(10, int(round(padded.shape[1] * scale)))
    sh = max(10, int(round(padded.shape[0] * scale)))
    small = cv2.resize(padded, (sw, sh), interpolation=cv2.INTER_AREA)
    flipped = small[::-1, :]
    blurred = cv2.GaussianBlur(flipped.astype(np.float32), (0, 0), 3.6)
    fade = np.linspace(1.0, 0.20, sh, dtype=np.float32)[:, None]
    rgba = np.zeros((sh, sw, 4), dtype=np.uint8)
    rgba[:, :, 0] = 42
    rgba[:, :, 1] = 26
    rgba[:, :, 2] = 74
    rgba[:, :, 3] = np.clip(blurred * fade, 0, 255).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def make_paper_edge_sprite(alpha: np.ndarray, scale: float = 0.75, suppress_bottom: bool = False) -> Image.Image:
    """Create a crisp 1.5px dilated warm archival ivory cardstock edge, fading cleanly at ground creases."""
    pad = 3
    padded = cv2.copyMakeBorder(alpha, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4, 4))
    dilated = cv2.dilate(padded, k, iterations=1)
    soft = cv2.GaussianBlur(dilated.astype(np.float32), (0, 0), 0.45)
    # Fade the cardstock rim smoothly near the ground fold crease so grounded bases never draw a white bar.
    fade_h = min(soft.shape[0], 26 if suppress_bottom else 10)
    if fade_h > 2:
        t = np.linspace(1.0, 0.0, fade_h, dtype=np.float32)
        t = t * t * (3.0 - 2.0 * t)
        soft[-fade_h:, :] *= t[:, None]
    sw = max(8, int(round(dilated.shape[1] * scale)))
    sh = max(8, int(round(dilated.shape[0] * scale)))
    small = cv2.resize(soft, (sw, sh), interpolation=cv2.INTER_AREA)
    rgba = np.zeros((sh, sw, 4), dtype=np.uint8)
    rgba[:, :, 0] = 252
    rgba[:, :, 1] = 247
    rgba[:, :, 2] = 238
    rgba[:, :, 3] = np.clip(small, 0, 255).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def pack_shelf(items: list[tuple[str, Image.Image]], atlas_w: int = 2048, pad: int = 4):
    order = sorted(items, key=lambda kv: (-kv[1].height, -kv[1].width))
    x, y, row_h = pad, pad, 0
    placed: dict[str, tuple[int, int, int, int]] = {}
    for key, im in order:
        w, h = im.size
        if x + w + pad > atlas_w:
            x = pad
            y += row_h + pad
            row_h = 0
        placed[key] = (x, y, w, h)
        x += w + pad
        row_h = max(row_h, h)
    atlas_h = ((y + row_h + pad + 63) // 64) * 64
    atlas = Image.new("RGBA", (atlas_w, atlas_h), (0, 0, 0, 0))
    for key, im in order:
        px, py, _, _ = placed[key]
        atlas.paste(im, (px, py))
    return atlas, placed


def write_sx_table(
    back_to_front: list[tuple[LandmarkDef, np.ndarray, np.ndarray, tuple[int, int, int, int]]],
    placed: dict[str, tuple[int, int, int, int]],
    atlas_w: int,
    atlas_h: int,
    map_w: int,
    map_h: int,
) -> None:
    lines: list[str] = [
        "// Generated by tools/map_cutouts/extract_cutouts.py from world_map_pano_source.jpg (2688x3098).",
        "",
        "@import \"levels.sx\";",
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
        "}",
        "",
        f"MAP_CUTOUT_COUNT :: {len(back_to_front)};",
        "",
        "// Strictly ascending by (v_base, front-order) for automatic back-to-front painter's order.",
        "MAP_CUTOUTS : [MAP_CUTOUT_COUNT]MapCutoutSprite : .[",
    ]

    def uv_box(key: str) -> tuple[float, float, float, float]:
        px, py, pw, ph = placed[key]
        return (
            (px + 0.5) / atlas_w,
            (py + 0.5) / atlas_h,
            (px + pw - 0.5) / atlas_w,
            (py + ph - 0.5) / atlas_h,
        )

    for idx, (lm, _, _, (gx0, gy0, gx1, gy1)) in enumerate(back_to_front):
        u0, v0 = gx0 / map_w, gy0 / map_h
        u1, v1 = gx1 / map_w, gy1 / map_h
        vb = min(v1, max(v0 + 0.002, lm.base_y / map_h))
        au0, av0, au1, av1 = uv_box(f"{lm.name}:main")
        su0, sv0, su1, sv1 = uv_box(f"{lm.name}:sh")
        eu0, ev0, eu1, ev1 = uv_box(f"{lm.name}:edge")
        phase = (idx * 1.17) % (2.0 * math.pi)
        cast_shadow = "false" if lm.method == "summit_cloud" else "true"
        lines.append(
            f"    .{{ // {lm.name}\n"
            f"        zone = .{lm.zone},\n"
            f"        u0 = {u0:.6f}, v0 = {v0:.6f}, u1 = {u1:.6f}, v1 = {v1:.6f}, v_base = {vb:.6f},\n"
            f"        au0 = {au0:.6f}, av0 = {av0:.6f}, au1 = {au1:.6f}, av1 = {av1:.6f},\n"
            f"        sh_u0 = {su0:.6f}, sh_v0 = {sv0:.6f}, sh_u1 = {su1:.6f}, sh_v1 = {sv1:.6f},\n"
            f"        ed_u0 = {eu0:.6f}, ed_v0 = {ev0:.6f}, ed_u1 = {eu1:.6f}, ed_v1 = {ev1:.6f},\n"
            f"        wind_amp = {lm.wind_amp:.4f}, pop_lift = {lm.pop_lift:.3f}, phase = {phase:.3f}, cast_shadow = {cast_shadow},\n"
            f"    }},"
        )
    lines.append("];")
    lines.append("")
    OUT_SX_DATA.write_text("\n".join(lines), encoding="utf-8")


def main(write_assets: bool = False, qa_dir: Path | None = None):
    if qa_dir is not None:
        qa_dir.mkdir(parents=True, exist_ok=True)
    orig = np.array(Image.open(SRC_MAP).convert("RGB"))
    H, W = orig.shape[:2]
    assert (W, H) == (PANO_W, PANO_H), f"Expected {PANO_W}x{PANO_H}, got {W}x{H}"

    working = orig.copy()
    union_mask = np.zeros((H, W), dtype=np.uint8)
    temple_mask = np.zeros((H, W), dtype=np.uint8)
    extracted: dict[str, tuple[LandmarkDef, np.ndarray, np.ndarray, tuple[int, int, int, int]]] = {}

    front_to_back = sorted(LANDMARKS, key=lambda lm: (-lm.extract_order, -lm.base_y))
    for lm in front_to_back:
        mask = segment_landmark(working, lm)
        area = int(np.count_nonzero(mask > 20))
        if area < 80:
            print(f"  WARN: {lm.name} empty ({area} px), skipping")
            continue
        ys, xs = np.where(mask > 8)
        lx0, ly0, lx1, ly1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        bx0, by0, _, _ = lm.box
        gx0, gy0, gx1, gy1 = bx0 + lx0, by0 + ly0, bx0 + lx1, by0 + ly1
        tight_rgb = working[gy0:gy1, gx0:gx1].copy()
        tight_a = mask[ly0:ly1, lx0:lx1].copy()

        full_m = np.zeros((H, W), dtype=np.uint8)
        full_m[gy0:gy1, gx0:gx1] = tight_a
        if lm.name == "summit_temple":
            # Erase the 2D painted temple from the ground, omitting it from the cutout atlas and data table.
            temple_mask = np.maximum(temple_mask, full_m)
            union_mask = np.maximum(union_mask, full_m)
            working = inpaint_patch(working, (full_m > 28).astype(np.uint8) * 255, radius=7)
            print(f"  Erased {lm.name:21s}: ({gx0:4d},{gy0:4d},{gx1:4d},{gy1:4d}) {gx1-gx0:3d}x{gy1-gy0:3d} area={area:6d}")
            continue

        extracted[lm.name] = (lm, tight_rgb, tight_a, (gx0, gy0, gx1, gy1))
        if lm.method != "summit_cloud":
            union_mask = np.maximum(union_mask, full_m)
            working = inpaint_patch(working, (full_m > 28).astype(np.uint8) * 255, radius=7)
        print(f"  Cut {lm.name:24s}: ({gx0:4d},{gy0:4d},{gx1:4d},{gy1:4d}) {gx1-gx0:3d}x{gy1-gy0:3d} area={area:6d}")

    cloud_l_rgb = extracted["summit_cloud_l"][1]
    cloud_r_rgb = extracted["summit_cloud_r"][1]
    shrine_cloud = build_summit_shrine_cloud(cloud_l_rgb, cloud_r_rgb)
    extracted["summit_shrine_cloud"] = shrine_cloud
    sc_box = shrine_cloud[3]
    print(f"  Synthesized summit_shrine_cloud: ({sc_box[0]:4d},{sc_box[1]:4d},{sc_box[2]:4d},{sc_box[3]:4d}) {sc_box[2]-sc_box[0]:3d}x{sc_box[3]-sc_box[1]:3d}")

    ground = build_clean_ground(orig, union_mask, temple_mask)

    back_to_front = sorted(
        extracted.values(),
        key=lambda t: (min(t[3][3], max(t[3][1] + 2, t[0].base_y)), t[0].extract_order),
    )

    comp = ground.astype(np.float32)
    for lm, rgb, alpha, (gx0, gy0, gx1, gy1) in back_to_front:
        af = (alpha.astype(np.float32) / 255.0)[:, :, None]
        comp[gy0:gy1, gx0:gx1] = comp[gy0:gy1, gx0:gx1] * (1.0 - af) + rgb.astype(np.float32) * af
    diff_mae = float(np.mean(np.abs(comp - orig.astype(np.float32))))
    print(f"0-degree temple-free panoramic composite MAE vs world_map_pano_source.jpg: {diff_mae:.3f} LSB")

    atlas_items: list[tuple[str, Image.Image]] = []
    for lm, rgb, alpha, _ in back_to_front:
        rgba = np.dstack([rgb, alpha])
        atlas_items.append((f"{lm.name}:main", Image.fromarray(rgba, mode="RGBA")))
        atlas_items.append((f"{lm.name}:sh", make_shadow_sprite(alpha, 0.5)))
        atlas_items.append((f"{lm.name}:edge", make_paper_edge_sprite(alpha, 0.75, suppress_bottom=(lm.feather_bottom_px > 0))))
    atlas, placed = pack_shelf(atlas_items, atlas_w=2048, pad=4)
    print(f"Packed {len(back_to_front)} cutouts (x3 layers) into {atlas.size[0]}x{atlas.size[1]} atlas")

    comp_u8 = np.clip(comp, 0, 255).astype(np.uint8)
    if qa_dir is not None:
        cols = 7
        cell_w, cell_h = 200, 200
        rows = math.ceil(len(back_to_front) / cols)
        sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (28, 24, 42))
        draw = ImageDraw.Draw(sheet)
        for idx, (lm, rgb, alpha, _) in enumerate(back_to_front):
            r_i, c_i = divmod(idx, cols)
            cx, cy = c_i * cell_w, r_i * cell_h
            for by in range(0, cell_h - 24, 16):
                for bx in range(0, cell_w, 16):
                    col = (44, 40, 62) if ((bx // 16 + by // 16) % 2 == 0) else (66, 60, 88)
                    draw.rectangle([cx + bx, cy + by, cx + min(cell_w, bx + 16), cy + min(cell_h - 24, by + 16)], fill=col)
            im = Image.fromarray(np.dstack([rgb, alpha]), mode="RGBA")
            scale = min((cell_w - 16) / max(1, im.width), (cell_h - 36) / max(1, im.height))
            nw, nh = max(1, int(im.width * scale)), max(1, int(im.height * scale))
            im_r = im.resize((nw, nh), Image.Resampling.LANCZOS)
            sheet.paste(im_r, (cx + (cell_w - nw) // 2, cy + (cell_h - 24 - nh) // 2), im_r)
            draw.text((cx + 4, cy + cell_h - 20), f"{idx+1:02d} {lm.name[:22]}", fill=(245, 240, 255))
        sheet.save(qa_dir / "qa3_pano_cutouts_sheet.png")

        for fname, sy0, sy1 in [
            ("qa3_pano_z5_summit.jpg",   0,    900),
            ("qa3_pano_z4_ruby.jpg",     860,  1480),
            ("qa3_pano_z3_amethyst.jpg", 1440, 2020),
            ("qa3_pano_z2_clover.jpg",   2000, 2430),
            ("qa3_pano_z1_dewdrop.jpg",  2380, H),
        ]:
            pair = np.concatenate([ground[sy0:sy1], comp_u8[sy0:sy1]], axis=0)
            Image.fromarray(pair).resize((1344, pair.shape[0] // 2), Image.Resampling.LANCZOS).save(
                qa_dir / fname, quality=92
            )

    if write_assets:
        Image.fromarray(ground).save(OUT_GROUND, quality=90, optimize=True)
        # Panoramic soft bokeh backdrop (1/3 resolution = 896x1033) from the temple-free composite.
        blur_small = cv2.resize(comp_u8, (896, 1033), interpolation=cv2.INTER_AREA)
        blur_small = cv2.GaussianBlur(blur_small, (0, 0), 11.0)
        Image.fromarray(blur_small).save(OUT_BLUR, quality=86, optimize=True)
        atlas.save(OUT_ATLAS, optimize=True)
        write_sx_table(back_to_front, placed, atlas.size[0], atlas.size[1], W, H)
        print(f"Wrote {OUT_GROUND}, {OUT_BLUR}, {OUT_ATLAS}, and {OUT_SX_DATA}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract panoramic watercolor map cutouts and clean ground.")
    parser.add_argument("--write", action="store_true", help="Write regenerated map assets and map_cutouts_data.sx.")
    parser.add_argument("--qa-dir", type=Path, default=None, help="Optional directory for QA contact sheet and zone plates.")
    args = parser.parse_args()
    main(write_assets=args.write, qa_dir=args.qa_dir)
