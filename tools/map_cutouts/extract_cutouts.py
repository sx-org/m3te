#!/usr/bin/env python3
"""Extract portrait-matched watercolor pop-up paper cutouts and clean ground from world_map.jpg."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[2]
SRC_MAP = ROOT / "tools" / "map_cutouts" / "world_map_source.jpg"
OUT_GROUND = ROOT / "assets" / "map" / "world_map.jpg"
OUT_ATLAS = ROOT / "assets" / "map" / "world_map_cutouts.png"
OUT_SX_DATA = ROOT / "src" / "game" / "map_cutouts_data.sx"
SCRATCH = Path("/Users/agra/.gemini/antigravity-cli/brain/a9348be5-39d3-4b9e-99fb-e7c06038cbba/scratch")


@dataclass
class LandmarkDef:
    name: str
    zone: str
    box: tuple[int, int, int, int]          # (x0, y0, x1, y1) in 768x3098 source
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


# Hand-traced from 2x 20px-grid zoom plates of world_map_source.jpg (768x3098).
# Strictly avoids y < 12 and y > 3076 so top/bottom overscroll seams stay invisible.
LANDMARKS: list[LandmarkDef] = [
    # --- Zone 5: Star Summit ---
    LandmarkDef(
        "summit_temple", "star_summit", (256, 14, 512, 242), 232, 0.000, "C", "summit_temple",
        50, 0.70, 1.08, fill_holes=True,
    ),
    LandmarkDef(
        "summit_crystal_l", "star_summit", (0, 578, 146, 862), 846, 0.000, "L", "poly",
        45, 0.65, 1.15,
        poly=[
            (0, 694), (10, 702), (20, 765), (38, 630), (80, 584), (100, 645),
            (84, 742), (106, 724), (138, 708), (138, 754), (100, 828),
            (114, 832), (100, 852), (80, 838), (58, 832), (38, 818), (0, 806),
        ],
    ),
    LandmarkDef(
        "summit_crystal_r", "star_summit", (616, 598, 768, 902), 886, 0.000, "R", "poly",
        45, 0.65, 1.15,
        poly=[
            (686, 604), (728, 650), (748, 744), (758, 722), (768, 712),
            (768, 898), (674, 898), (642, 882), (624, 840), (644, 838),
            (660, 848), (632, 794), (632, 756), (664, 772), (682, 812), (664, 664),
        ],
    ),
    # Sculpted inner golden cloud crests framing the starry lavender sky.
    LandmarkDef(
        "summit_cloud_l", "star_summit", (0, 260, 232, 576), 548, 0.014, "L", "summit_cloud",
        15, 1.80, 0.85,
    ),
    LandmarkDef(
        "summit_cloud_r", "star_summit", (544, 270, 768, 594), 564, 0.014, "R", "summit_cloud",
        15, 1.80, 0.85,
    ),

    # --- Zone 4: Ruby Cliffs ---
    LandmarkDef(
        "ruby_crystal_top_l", "ruby_cliffs", (192, 896, 246, 954), 948, 0.000, "L", "poly",
        40, 0.60, 1.08,
        poly=[
            (204, 900), (218, 916), (222, 932), (232, 924), (242, 936),
            (234, 950), (212, 952), (198, 944), (196, 920),
        ],
    ),
    LandmarkDef(
        "ruby_crystal_amber_l", "ruby_cliffs", (142, 1006, 224, 1142), 1134, 0.000, "L", "poly",
        45, 0.65, 1.14,
        poly=[
            (164, 1012), (186, 1040), (188, 1084), (206, 1068), (210, 1096),
            (204, 1104), (216, 1108), (218, 1122), (200, 1134), (176, 1136),
            (154, 1124), (149, 1040),
        ],
    ),
    LandmarkDef(
        "ruby_crystal_r1", "ruby_cliffs", (534, 1292, 588, 1348), 1342, 0.000, "R", "poly",
        40, 0.60, 1.08,
        poly=[
            (572, 1296), (582, 1316), (570, 1342), (550, 1344),
            (538, 1332), (538, 1322), (550, 1324), (554, 1314),
        ],
    ),
    LandmarkDef(
        "ruby_crystal_r2", "ruby_cliffs", (476, 1380, 526, 1432), 1426, 0.000, "R", "poly",
        40, 0.60, 1.08,
        poly=[
            (512, 1384), (522, 1404), (512, 1426), (492, 1426),
            (480, 1410), (486, 1406), (498, 1414), (498, 1394),
        ],
    ),
    LandmarkDef(
        "ruby_arch_l", "ruby_cliffs", (32, 1262, 224, 1458), 1446, 0.000, "L", "poly",
        55, 0.65, 1.22,
        poly=[
            (126, 1268), (160, 1300), (184, 1328), (184, 1376), (204, 1358),
            (210, 1382), (204, 1398), (216, 1398), (218, 1414), (206, 1424),
            (176, 1424), (154, 1416), (146, 1404), (148, 1394), (154, 1398),
            (154, 1346), (129, 1314), (105, 1352), (104, 1426), (110, 1422),
            (114, 1438), (94, 1452), (72, 1450), (40, 1438), (38, 1426),
            (56, 1426), (42, 1396), (48, 1378), (68, 1388), (66, 1342), (96, 1296),
        ],
    ),

    # --- Zone 3: Amethyst Grove ---
    # 3-plane front-to-back extraction: ferns (70) -> fg trees (50) -> bg trees (30).
    LandmarkDef(
        "amethyst_fern_l", "amethyst_grove", (0, 1668, 180, 1802), 1792, 0.026, "L", "amethyst_fern",
        70, 0.70, 1.08, fill_holes=False,
    ),
    LandmarkDef(
        "amethyst_fern_r", "amethyst_grove", (608, 1678, 768, 1806), 1796, 0.026, "R", "amethyst_fern",
        70, 0.70, 1.08, fill_holes=False,
    ),
    LandmarkDef(
        "amethyst_tree_fg_l", "amethyst_grove", (0, 1452, 158, 1742), 1726, 0.020, "L", "poly",
        50, 0.65, 1.20,
        poly=[
            (0, 1486), (22, 1466), (54, 1490), (80, 1458), (114, 1504), (144, 1494),
            (138, 1536), (152, 1546), (148, 1586), (152, 1596), (130, 1614), (106, 1624),
            (92, 1648), (68, 1672), (62, 1738), (38, 1738), (44, 1676), (44, 1648),
            (32, 1626), (0, 1618),
        ],
        holes=[
            [(36, 1618), (48, 1618), (46, 1642)],
            [(72, 1624), (96, 1624), (70, 1654)],
        ],
    ),
    LandmarkDef(
        "amethyst_tree_fg_r", "amethyst_grove", (616, 1456, 768, 1748), 1734, 0.020, "R", "poly",
        50, 0.65, 1.20,
        poly=[
            (694, 1462), (734, 1502), (754, 1490), (768, 1516), (768, 1638),
            (746, 1644), (736, 1676), (754, 1736), (722, 1744), (710, 1690),
            (694, 1666), (678, 1648), (656, 1652), (630, 1638), (642, 1618),
            (622, 1574), (622, 1546), (634, 1546), (634, 1486), (664, 1506),
        ],
        holes=[
            [(682, 1642), (706, 1642), (712, 1666)],
        ],
    ),
    LandmarkDef(
        "amethyst_tree_bg_l", "amethyst_grove", (134, 1462, 252, 1676), 1666, 0.015, "L", "poly",
        30, 0.75, 1.08,
        poly=[
            (186, 1466), (218, 1504), (240, 1490), (246, 1516), (236, 1536),
            (242, 1584), (224, 1592), (210, 1586), (190, 1614), (186, 1668),
            (170, 1668), (176, 1606), (176, 1584), (156, 1580), (140, 1546),
            (148, 1518), (168, 1508), (164, 1492),
        ],
        holes=[
            [(188, 1588), (202, 1586), (188, 1604)],
        ],
    ),
    LandmarkDef(
        "amethyst_tree_bg_r", "amethyst_grove", (530, 1484, 638, 1694), 1684, 0.015, "R", "poly",
        30, 0.75, 1.08,
        poly=[
            (606, 1488), (632, 1510), (632, 1604), (612, 1616), (608, 1688),
            (586, 1688), (596, 1628), (584, 1608), (544, 1604), (534, 1584),
            (534, 1546), (552, 1514), (582, 1524), (586, 1506),
        ],
        holes=[
            [(594, 1606), (608, 1606), (602, 1622)],
        ],
    ),
    LandmarkDef(
        "amethyst_crystal_r", "amethyst_grove", (542, 1762, 648, 1882), 1872, 0.000, "R", "poly",
        70, 0.65, 1.16,
        poly=[
            (602, 1766), (618, 1794), (614, 1822), (636, 1804), (642, 1824),
            (628, 1854), (590, 1862), (566, 1874), (548, 1850), (548, 1842),
            (562, 1842), (546, 1822), (552, 1804), (576, 1818), (578, 1790),
        ],
    ),
    LandmarkDef(
        "amethyst_crystal_l", "amethyst_grove", (38, 1862, 160, 1986), 1974, 0.000, "L", "amethyst_crystal",
        70, 0.65, 1.16, fill_holes=True,
    ),

    # --- Zone 2: Clover Glade ---
    LandmarkDef(
        "clover_crystal_top_l", "clover_glade", (94, 2118, 160, 2206), 2196, 0.000, "L", "emerald_crystal",
        65, 0.60, 1.12, fill_holes=True,
    ),
    LandmarkDef(
        "clover_crystal_r", "clover_glade", (544, 2138, 652, 2254), 2244, 0.000, "R", "emerald_crystal",
        70, 0.65, 1.18, fill_holes=True,
    ),
    LandmarkDef(
        "clover_crystal_fg_l", "clover_glade", (40, 2230, 160, 2358), 2348, 0.000, "L", "poly",
        70, 0.65, 1.20,
        poly=[
            (84, 2234), (112, 2262), (120, 2296), (146, 2272), (154, 2294),
            (142, 2318), (156, 2320), (150, 2338), (124, 2352), (104, 2352),
            (68, 2330), (44, 2298), (47, 2278), (72, 2286), (70, 2262),
        ],
    ),
    LandmarkDef(
        "clover_hill_l", "clover_glade", (0, 2136, 256, 2290), 2274, 0.000, "L", "poly",
        40, 0.90, 0.96,
        poly=[
            (0, 2146), (52, 2144), (104, 2166), (140, 2194), (160, 2220),
            (196, 2224), (242, 2254), (248, 2274), (218, 2284), (170, 2280),
            (130, 2266), (72, 2276), (0, 2272),
        ],
    ),
    LandmarkDef(
        "clover_hill_r", "clover_glade", (556, 2142, 768, 2298), 2286, 0.000, "R", "poly",
        40, 0.90, 0.96,
        poly=[
            (768, 2148), (710, 2150), (664, 2178), (642, 2224), (588, 2246),
            (564, 2274), (586, 2290), (642, 2284), (696, 2294), (768, 2288),
        ],
    ),
    LandmarkDef(
        "clover_hill_low_r", "clover_glade", (574, 2278, 768, 2418), 2406, 0.000, "R", "poly",
        40, 0.90, 0.96,
        poly=[
            (768, 2282), (718, 2284), (660, 2306), (620, 2342), (580, 2376),
            (582, 2394), (646, 2406), (710, 2414), (768, 2404),
        ],
    ),

    # --- Zone 1: Dewdrop Shore ---
    # Front-to-back: pearl rocks (70) -> corals (50) -> aqua crystals (30).
    LandmarkDef(
        "dewdrop_rock_u_l", "dewdrop_shore", (0, 2618, 194, 2744), 2722, 0.000, "L", "dewdrop_rock",
        70, 0.80, 1.04, fill_holes=True,
    ),
    LandmarkDef(
        "dewdrop_rock_u_r", "dewdrop_shore", (618, 2606, 768, 2766), 2742, 0.000, "R", "dewdrop_rock",
        70, 0.80, 1.04, fill_holes=True,
    ),
    LandmarkDef(
        "dewdrop_coral_u_l", "dewdrop_shore", (0, 2482, 168, 2660), 2642, 0.028, "L", "coral_peach",
        50, 0.65, 1.16, fill_holes=False,
    ),
    LandmarkDef(
        "dewdrop_coral_u_r", "dewdrop_shore", (612, 2500, 768, 2662), 2648, 0.028, "R", "coral_lavender",
        50, 0.65, 1.16, fill_holes=False,
    ),
    LandmarkDef(
        "dewdrop_crystal_u_l", "dewdrop_shore", (0, 2386, 116, 2524), 2514, 0.000, "L", "poly",
        30, 0.65, 1.16,
        poly=[
            (28, 2390), (58, 2416), (62, 2464), (72, 2438), (94, 2428),
            (100, 2454), (86, 2488), (110, 2484), (102, 2502), (72, 2518),
            (34, 2514), (0, 2486), (0, 2438), (16, 2448), (12, 2420),
        ],
    ),
    LandmarkDef(
        "dewdrop_crystal_u_r", "dewdrop_shore", (676, 2414, 768, 2540), 2530, 0.000, "R", "poly",
        30, 0.65, 1.16,
        poly=[
            (748, 2418), (766, 2450), (768, 2518), (720, 2534), (688, 2516),
            (680, 2500), (696, 2494), (688, 2476), (692, 2454), (714, 2468),
            (720, 2486), (724, 2442),
        ],
    ),
    LandmarkDef(
        "dewdrop_coral_d_l", "dewdrop_shore", (0, 2878, 168, 3046), 3032, 0.028, "L", "coral_peach",
        50, 0.65, 1.16, fill_holes=False,
    ),
    LandmarkDef(
        "dewdrop_coral_d_r", "dewdrop_shore", (612, 2894, 768, 3048), 3036, 0.028, "R", "coral_lavender",
        50, 0.65, 1.16, fill_holes=False,
    ),
    LandmarkDef(
        "dewdrop_crystal_d_l", "dewdrop_shore", (0, 2774, 116, 2912), 2902, 0.000, "L", "poly",
        30, 0.65, 1.16,
        poly=[
            (28, 2776), (58, 2802), (62, 2850), (72, 2826), (94, 2814),
            (100, 2842), (86, 2876), (110, 2868), (102, 2888), (70, 2906),
            (32, 2900), (0, 2870), (0, 2826), (16, 2836), (12, 2808),
        ],
    ),
    LandmarkDef(
        "dewdrop_crystal_d_r", "dewdrop_shore", (676, 2800, 768, 2922), 2912, 0.000, "R", "poly",
        30, 0.65, 1.16,
        poly=[
            (746, 2802), (764, 2834), (768, 2898), (718, 2916), (686, 2898),
            (680, 2884), (694, 2878), (686, 2860), (692, 2836), (714, 2852),
            (722, 2870), (724, 2826),
        ],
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
        return np.clip(alpha, 0, 255).astype(np.uint8)

    r = crop[:, :, 0].astype(np.float32)
    g = crop[:, :, 1].astype(np.float32)
    b = crop[:, :, 2].astype(np.float32)
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV).astype(np.float32)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    if lm.method == "summit_cloud":
        # Smooth organic cloud puff mask fading gently into surrounding clouds so ground stays spotless!
        warm = np.clip((r - b - 10.0) / 18.0, 0.0, 1.0)
        yy = np.linspace(0.0, 1.0, h)[:, None]
        xx = np.linspace(0.0, 1.0, w)[None, :]
        # Smooth bell envelope fading to 0 at top, bottom, and outer map edge.
        vy = np.clip(yy / 0.18, 0.0, 1.0) * np.clip((1.0 - yy) / 0.18, 0.0, 1.0)
        vx = np.clip(xx / 0.22, 0.0, 1.0) if lm.side == "R" else np.clip((1.0 - xx) / 0.22, 0.0, 1.0)
        # Keep full opacity on the crisp billow facing the lavender sky, feather smoothly into outer clouds.
        m = warm * vy * np.clip(vx * 1.4, 0.0, 1.0)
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
        warm = (r - b) > 22.0
        sky = (b > r - 8.0) & (val < 245.0)
        yy, xx = np.mgrid[0:h, 0:w]
        cx, cy = w * 0.5, h * 0.52
        in_core = ((xx - cx) / (w * 0.44)) ** 2 + ((yy - cy) / (h * 0.48)) ** 2 < 1.0
        gold_str = ((r - b) > 42.0) & in_core
        gold_mid = (warm & (val < 238.0) & in_core) | ((r > 235) & (g > 215) & (b < 200) & in_core)
        gc[sky] = cv2.GC_BGD
        gc[~in_core & (yy > int(h * 0.55))] = cv2.GC_BGD
        gc[gold_mid] = cv2.GC_PR_FGD
        gc[gold_str] = cv2.GC_FGD
        bin_m = _grabcut_refine(crop, gc, iters=6)
        bin_m = _largest_components(bin_m, min_area=400, keep_top_k=1)

    elif lm.method == "amethyst_fern":
        yy, xx = np.mgrid[0:h, 0:w]
        fern_lum = (b > 205) & (r > 185) & (b > g + 16)
        dark_bg = (val < 165) | ((r > g + 10) & (g > b + 5))
        pale_meadow = (val > 218) & (sat < 38)
        gc[pale_meadow | dark_bg] = cv2.GC_BGD
        gc[fern_lum] = cv2.GC_PR_FGD
        if lm.side == "L":
            gc[(b > 225) & (r > 205) & (xx < int(w * 0.85)) & (yy > int(h * 0.15))] = cv2.GC_FGD
            gc[:, int(w * 0.92):] = cv2.GC_BGD
        else:
            gc[(b > 225) & (r > 205) & (xx > int(w * 0.15)) & (yy > int(h * 0.15))] = cv2.GC_FGD
            gc[:, :int(w * 0.08)] = cv2.GC_BGD
        bin_m = _grabcut_refine(crop, gc, iters=6)
        bin_m = _largest_components(bin_m, min_area=350, keep_top_k=2)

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
        bin_m = _largest_components(bin_m, min_area=250, keep_top_k=2)

    elif lm.method == "coral_lavender":
        water_bg = (g > r + 18) & (b > r + 20)
        coral_fg = (r > g + 12) & (b > g + 22)
        coral_pr = (r > g + 2) & (b > g + 12)
        gc[water_bg] = cv2.GC_BGD
        gc[coral_pr] = cv2.GC_PR_FGD
        gc[coral_fg] = cv2.GC_FGD
        bin_m = _grabcut_refine(crop, gc, iters=6)
        bin_m = _largest_components(bin_m, min_area=250, keep_top_k=2)

    elif lm.method == "aqua_crystal":
        mint_bg = (g > b + 6) & (r > 155) & (val > 180)
        water_bg = (hue >= 88) & (hue <= 104) & (sat > 110) & (val < 225)
        pink_sand = (r > 220) & (b > 210) & (g > 205) & (np.abs(r - b) < 20)
        cryst_fg = (b > 215) & (val > 218) & ((b - r) > 12)
        cryst_hi = (r > 235) & (g > 240) & (b > 242)
        gc[mint_bg | pink_sand | water_bg] = cv2.GC_BGD
        gc[cryst_hi] = cv2.GC_PR_FGD
        gc[cryst_fg] = cv2.GC_FGD
        bin_m = _grabcut_refine(crop, gc, iters=6)
        bin_m = _largest_components(bin_m, min_area=350, keep_top_k=1)

    elif lm.method == "dewdrop_rock":
        water_bg = (hue >= 88) & (hue <= 108) & (sat > 95) & (g > r + 28)
        coral_avoid = ((r - b) > 35) | ((r > g + 18) & (b > g + 24))
        rock_fg = ((val > 205) & (sat < 72)) | ((g > r + 8) & (g > b - 10) & (val > 185) & (sat < 90))
        gc[water_bg | coral_avoid] = cv2.GC_BGD
        gc[rock_fg] = cv2.GC_FGD
        bin_m = _grabcut_refine(crop, gc, iters=6)
        bin_m = _largest_components(bin_m, min_area=500, keep_top_k=1)
    else:
        raise ValueError(f"Unknown method: {lm.method}")

    if lm.fill_holes:
        bin_m = _fill_internal_holes(bin_m)
    alpha = cv2.GaussianBlur(bin_m.astype(np.float32), (0, 0), lm.edge_soft)
    return np.clip(alpha, 0, 255).astype(np.uint8)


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


def build_clean_ground(orig: np.ndarray, union_mask: np.ndarray) -> np.ndarray:
    """Reconstruct seamless watercolor ground in one union-mask pass so neighboring cutouts never smear."""
    H, W = orig.shape[:2]
    # Protect top/bottom overscroll seams strictly!
    m = (union_mask > 24).astype(np.uint8) * 255
    m[:12, :] = 0
    m[H - 16 :, :] = 0

    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    m_dil = cv2.dilate(m, k7, iterations=1)
    m_dil[:12, :] = 0
    m_dil[H - 16 :, :] = 0

    # Clean multi-scale inpaint (TELEA + NS) using ONLY pure non-cutout background pixels!
    bgr = cv2.cvtColor(orig, cv2.COLOR_RGB2BGR)
    tel = cv2.inpaint(bgr, m_dil, 13, cv2.INPAINT_TELEA)
    ns = cv2.inpaint(bgr, m_dil, 11, cv2.INPAINT_NS)
    base = cv2.addWeighted(tel, 0.55, ns, 0.45, 0.0).astype(np.float32)

    # Smooth interior of large filled regions gently like watercolor wash (zero crisp smear seams!).
    soft = cv2.GaussianBlur(base, (0, 0), 3.0)
    # Distance-from-edge blend: exact match at mask boundary, softly smoothed deep inside.
    dist = cv2.distanceTransform((m_dil > 0).astype(np.uint8), cv2.DIST_L2, 5)
    smooth_w = np.clip(dist / 14.0, 0.0, 0.80)[:, :, None]
    out_f = base * (1.0 - smooth_w) + soft * smooth_w

    # Blend boundary seamlessly back into original untouched pixels.
    m_feather = cv2.GaussianBlur((m_dil > 0).astype(np.float32), (0, 0), 2.0)[:, :, None]
    final_bgr = np.clip(bgr.astype(np.float32) * (1.0 - m_feather) + out_f * m_feather, 0, 255).astype(np.uint8)
    return cv2.cvtColor(final_bgr, cv2.COLOR_BGR2RGB)


def make_shadow_sprite(alpha: np.ndarray, scale: float = 0.5) -> Image.Image:
    """Create vertically pre-flipped, softly blurred cast shadow with smooth far-edge fade."""
    h, w = alpha.shape
    pad = 8
    padded = cv2.copyMakeBorder(alpha, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    sw = max(10, int(round(padded.shape[1] * scale)))
    sh = max(10, int(round(padded.shape[0] * scale)))
    small = cv2.resize(padded, (sw, sh), interpolation=cv2.INTER_AREA)
    flipped = small[::-1, :]
    blurred = cv2.GaussianBlur(flipped.astype(np.float32), (0, 0), 3.6)
    # Soft vertical attenuation so cast shadows melt gracefully onto the watercolor floor.
    fade = np.linspace(1.0, 0.20, sh, dtype=np.float32)[:, None]
    rgba = np.zeros((sh, sw, 4), dtype=np.uint8)
    rgba[:, :, 0] = 42
    rgba[:, :, 1] = 26
    rgba[:, :, 2] = 74
    rgba[:, :, 3] = np.clip(blurred * fade, 0, 255).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def make_paper_edge_sprite(alpha: np.ndarray, scale: float = 0.75) -> Image.Image:
    """Create a crisp 1.5px dilated warm archival ivory cardstock edge (not a blurry glow)."""
    pad = 3
    padded = cv2.copyMakeBorder(alpha, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4, 4))
    dilated = cv2.dilate(padded, k, iterations=1)
    soft = cv2.GaussianBlur(dilated.astype(np.float32), (0, 0), 0.45)
    sw = max(8, int(round(dilated.shape[1] * scale)))
    sh = max(8, int(round(dilated.shape[0] * scale)))
    small = cv2.resize(soft, (sw, sh), interpolation=cv2.INTER_AREA)
    rgba = np.zeros((sh, sw, 4), dtype=np.uint8)
    rgba[:, :, 0] = 252
    rgba[:, :, 1] = 247
    rgba[:, :, 2] = 238
    rgba[:, :, 3] = np.clip(small, 0, 255).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def pack_shelf(items: list[tuple[str, Image.Image]], atlas_w: int = 1024, pad: int = 4):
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
        "// Generated by tools/map_cutouts/extract_cutouts.py from world_map_source.jpg.",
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
        # Inset by 0.5 atlas texel so bilinear sampling never bleeds from neighbor padding.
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


def main(write_assets: bool = False):
    SCRATCH.mkdir(parents=True, exist_ok=True)
    orig = np.array(Image.open(SRC_MAP).convert("RGB"))
    H, W = orig.shape[:2]

    # Extract strictly front-to-back on temporary canvas so back layers behind ferns/rocks are clean!
    working = orig.copy()
    union_mask = np.zeros((H, W), dtype=np.uint8)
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
        extracted[lm.name] = (lm, tight_rgb, tight_a, (gx0, gy0, gx1, gy1))

        # Accumulate into union mask (skip soft clouds from erasing background clouds!).
        full_m = np.zeros((H, W), dtype=np.uint8)
        full_m[gy0:gy1, gx0:gx1] = tight_a
        if lm.method != "summit_cloud":
            union_mask = np.maximum(union_mask, full_m)
            working = inpaint_patch(working, (full_m > 28).astype(np.uint8) * 255, radius=7)
        print(f"  Cut {lm.name:22s}: ({gx0:3d},{gy0:4d},{gx1:3d},{gy1:4d}) {gx1-gx0:3d}x{gy1-gy0:3d} area={area:5d}")

    # Build final pristine ground map in ONE union-mask pass!
    ground = build_clean_ground(orig, union_mask)

    # Sort strictly back-to-front by effective clamped v_base for runtime painter's order!
    back_to_front = sorted(
        extracted.values(),
        key=lambda t: (min(t[3][3], max(t[3][1] + 2, t[0].base_y)), t[0].extract_order),
    )

    # Verify 0-degree flat composite vs original world_map.jpg!
    comp = ground.astype(np.float32)
    for lm, rgb, alpha, (gx0, gy0, gx1, gy1) in back_to_front:
        af = (alpha.astype(np.float32) / 255.0)[:, :, None]
        comp[gy0:gy1, gx0:gx1] = comp[gy0:gy1, gx0:gx1] * (1.0 - af) + rgb.astype(np.float32) * af
    diff_mae = float(np.mean(np.abs(comp - orig.astype(np.float32))))
    print(f"0-degree flat composite MAE vs original world_map.jpg: {diff_mae:.3f} LSB")

    # Pack all 3 layers (main + shadow + cream cardstock edge) into ONE atlas!
    atlas_items: list[tuple[str, Image.Image]] = []
    for lm, rgb, alpha, _ in back_to_front:
        rgba = np.dstack([rgb, alpha])
        atlas_items.append((f"{lm.name}:main", Image.fromarray(rgba, mode="RGBA")))
        atlas_items.append((f"{lm.name}:sh", make_shadow_sprite(alpha, 0.5)))
        atlas_items.append((f"{lm.name}:edge", make_paper_edge_sprite(alpha, 0.75)))
    atlas, placed = pack_shelf(atlas_items, atlas_w=1024, pad=4)
    print(f"Packed {len(back_to_front)} cutouts (x3 layers) into {atlas.size[0]}x{atlas.size[1]} atlas")

    # Save QA contact sheet & 5 zone side-by-side proofs!
    cols = 6
    cell_w, cell_h = 220, 220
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
        draw.text((cx + 6, cy + cell_h - 20), f"{idx+1:02d} {lm.name}", fill=(245, 240, 255))
    sheet.save(SCRATCH / "qa2_cutouts_sheet.png")

    comp_u8 = np.clip(comp, 0, 255).astype(np.uint8)
    for fname, sy0, sy1 in [
        ("qa2_z5_summit.png", 0, 910),
        ("qa2_z4_ruby.png", 860, 1480),
        ("qa2_z3_amethyst.png", 1440, 2020),
        ("qa2_z2_clover.png", 2000, 2430),
        ("qa2_z1_dewdrop.png", 2380, H),
    ]:
        trip = np.concatenate([orig[sy0:sy1], ground[sy0:sy1], comp_u8[sy0:sy1]], axis=1)
        Image.fromarray(trip).save(SCRATCH / fname)

    if write_assets:
        Image.fromarray(ground).save(OUT_GROUND, quality=92, subsampling=0)
        atlas.save(OUT_ATLAS, optimize=True)
        write_sx_table(back_to_front, placed, atlas.size[0], atlas.size[1], W, H)
        print(f"Wrote {OUT_GROUND}, {OUT_ATLAS}, and {OUT_SX_DATA}")


if __name__ == "__main__":
    import sys
    main(write_assets=("--write" in sys.argv))
