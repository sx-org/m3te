#!/usr/bin/env python3
"""Stitch a seamless 2688x3098 widescreen panoramic World Map (plus 2688px top/bottom overscroll extensions)
around the 768x3098 portrait center strip using seam-free wing cropping and 6-level Burt-Adelson pyramids."""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
BRAIN = Path("/Users/agra/.gemini/antigravity-cli/brain/a9348be5-39d3-4b9e-99fb-e7c06038cbba")
SCRATCH = BRAIN / "scratch"
SRC_CENTER = ROOT / "tools" / "map_cutouts" / "world_map_source.jpg"
OUT_PANO_SRC = ROOT / "tools" / "map_cutouts" / "world_map_pano_source.jpg"
OUT_TOP_EXT = ROOT / "assets" / "map" / "world_map_top_ext.jpg"
OUT_BOT_EXT = ROOT / "assets" / "map" / "world_map_bot_ext.jpg"

CENTER_W = 768
WING_W = 960
REF_W = 240
PANO_W = WING_W + CENTER_W + WING_W  # 2688
PANO_H = 3098


def _laplacian_blend(img_a: np.ndarray, img_b: np.ndarray, mask_01: np.ndarray, levels: int = 6) -> np.ndarray:
    """Burt-Adelson multi-band Laplacian pyramid blend (output = img_a where mask==0, img_b where mask==1)."""
    h, w = img_a.shape[:2]
    mult = 1 << levels
    ph = ((h + mult - 1) // mult) * mult
    pw = ((w + mult - 1) // mult) * mult
    pad_b, pad_r = ph - h, pw - w

    a = cv2.copyMakeBorder(img_a.astype(np.float32), 0, pad_b, 0, pad_r, cv2.BORDER_REFLECT_101)
    b = cv2.copyMakeBorder(img_b.astype(np.float32), 0, pad_b, 0, pad_r, cv2.BORDER_REFLECT_101)
    m = cv2.copyMakeBorder(mask_01.astype(np.float32), 0, pad_b, 0, pad_r, cv2.BORDER_REFLECT_101)
    if m.ndim == 2:
        m = m[:, :, None]

    gp_a, gp_b, gp_m = [a], [b], [m]
    for _ in range(levels):
        gp_a.append(cv2.pyrDown(gp_a[-1]))
        gp_b.append(cv2.pyrDown(gp_b[-1]))
        gp_m.append(cv2.pyrDown(gp_m[-1]))

    lp_a = [gp_a[-1]]
    lp_b = [gp_b[-1]]
    for lvl in range(levels, 0, -1):
        up_a = cv2.pyrUp(gp_a[lvl], dstsize=(gp_a[lvl - 1].shape[1], gp_a[lvl - 1].shape[0]))
        up_b = cv2.pyrUp(gp_b[lvl], dstsize=(gp_b[lvl - 1].shape[1], gp_b[lvl - 1].shape[0]))
        lp_a.append(gp_a[lvl - 1] - up_a)
        lp_b.append(gp_b[lvl - 1] - up_b)

    ls = []
    for idx, (la, lb) in enumerate(zip(lp_a, lp_b)):
        gm = gp_m[levels - idx]
        if gm.ndim == 2:
            gm = gm[:, :, None]
        ls.append(la * (1.0 - gm) + lb * gm)

    cur = ls[0]
    for lvl in range(1, len(ls)):
        cur = cv2.pyrUp(cur, dstsize=(ls[lvl].shape[1], ls[lvl].shape[0])) + ls[lvl]

    return np.clip(cur[:h, :w], 0, 255).astype(np.uint8)


def _extract_pure_wing(path: Path, target_w: int, target_h: int, side: str, seam_frac: float) -> np.ndarray:
    """Slice strictly outside the outpainting guide discontinuity so zero artificial vertical edge enters the wing."""
    im = Image.open(path).convert("RGB")
    arr = np.array(im)
    h, w = arr.shape[:2]

    # Detect sharp guide seam near expected fraction if present, and crop strictly outside it.
    grad = np.abs(arr[:, 1:, :].astype(np.float32) - arr[:, :-1, :].astype(np.float32)).mean(axis=(0, 2))
    lo = max(4, int(w * (seam_frac - 0.04)))
    hi = min(w - 5, int(w * (seam_frac + 0.04)))
    pk = lo + int(np.argmax(grad[lo:hi]))
    med = float(np.median(grad[lo:hi]))
    seam_x = pk if grad[pk] > med * 1.65 else int(round(w * seam_frac))

    margin = 5
    if side == "L":
        crop = arr[:, : max(32, seam_x - margin)]
    else:
        crop = arr[:, min(w - 32, seam_x + margin + 1) :]

    return np.array(Image.fromarray(crop).resize((target_w, target_h), Image.Resampling.LANCZOS))


def _match_edge_tone(wing: np.ndarray, center: np.ndarray, side: str, decay_px: int = 320) -> np.ndarray:
    """Smoothly match low-frequency vertical tone/color along the full wing width to the untouched center border."""
    h, w = wing.shape[:2]
    out = wing.astype(np.float32)
    if side == "L":
        w_edge = np.median(wing[:, w - 24 : w - 2], axis=1)
        r_edge = np.median(center[:, 2:24], axis=1)
        dist = np.arange(w - 1, -1, -1, dtype=np.float32)
    else:
        w_edge = np.median(wing[:, 2:24], axis=1)
        r_edge = np.median(center[:, center.shape[1] - 24 : center.shape[1] - 2], axis=1)
        dist = np.arange(0, w, dtype=np.float32)

    diff = (r_edge - w_edge).astype(np.float32)
    # Strong vertical smoothing prevents local bright objects from casting horizontal streaks.
    diff = cv2.GaussianBlur(diff[:, None, :], (1, 121), 36.0)[:, 0, :]
    diff = np.clip(diff, -42.0, 42.0)
    falloff = np.exp(-dist / float(decay_px))[None, :, None]
    out += diff[:, None, :] * falloff
    return np.clip(out, 0, 255).astype(np.uint8)


def _build_seamless_join(left_w: np.ndarray, center: np.ndarray, right_w: np.ndarray) -> np.ndarray:
    """Blend left wing + untouched center + right wing with a 6-level Burt-Adelson pyramid and zero hard seam steps."""
    H, cw = center.shape[:2]
    assert cw == CENTER_W
    assert left_w.shape == (H, WING_W, 3)
    assert right_w.shape == (H, WING_W, 3)

    # Smooth full-width tone alignment BEFORE pyramid blending (no unadjusted overlap strip!).
    lw = _match_edge_tone(left_w, center, "L", decay_px=340)
    rw = _match_edge_tone(right_w, center, "R", decay_px=340)

    # Build two full-width canvases with smooth reflection across each join so neither pyramid input has a sharp step.
    pad = 96
    wings_canvas = np.zeros((H, PANO_W, 3), dtype=np.uint8)
    wings_canvas[:, :WING_W] = lw
    wings_canvas[:, WING_W : WING_W + pad] = lw[:, WING_W - 1 : WING_W - pad - 1 : -1]
    wings_canvas[:, WING_W + CENTER_W - pad : WING_W + CENTER_W] = rw[:, pad - 1 :: -1]
    wings_canvas[:, WING_W + CENTER_W :] = rw
    wings_canvas[:, WING_W + pad : WING_W + CENTER_W - pad] = center[:, pad : CENTER_W - pad]

    center_canvas = np.zeros((H, PANO_W, 3), dtype=np.uint8)
    center_canvas[:, WING_W : WING_W + CENTER_W] = center
    center_canvas[:, WING_W - pad : WING_W] = center[:, pad - 1 :: -1]
    center_canvas[:, WING_W + CENTER_W : WING_W + CENTER_W + pad] = center[:, CENTER_W - 1 : CENTER_W - pad - 1 : -1]
    center_canvas[:, : WING_W - pad] = lw[:, : WING_W - pad]
    center_canvas[:, WING_W + CENTER_W + pad :] = rw[:, pad:]

    # Smooth 28px high-frequency core ramp centered right on the join; 6-level pyramid automatically widens
    # low-frequency luminance transitions to ~128px while keeping high-frequency brushwork crisp!
    xs = np.arange(PANO_W, dtype=np.float32)
    t_l = np.clip((xs - (WING_W - 14.0)) / 28.0, 0.0, 1.0)
    t_l = t_l * t_l * (3.0 - 2.0 * t_l)
    t_r = np.clip(((WING_W + CENTER_W + 14.0) - xs) / 28.0, 0.0, 1.0)
    t_r = t_r * t_r * (3.0 - 2.0 * t_r)
    mask_x = np.minimum(t_l, t_r)[None, :]
    mask_2d = np.broadcast_to(mask_x, (H, PANO_W))

    pano = _laplacian_blend(wings_canvas, center_canvas, mask_2d, levels=6)

    # Gently restore original center strictly inside the upright portrait corridor (x_orig in [46..722])
    # via a smooth 24px feather so portrait stays bit-faithful with ZERO vertical ridge.
    inner_m = np.zeros((1, PANO_W, 1), dtype=np.float32)
    il = np.clip((xs - (WING_W + 34.0)) / 24.0, 0.0, 1.0)
    il = il * il * (3.0 - 2.0 * il)
    ir = np.clip(((WING_W + CENTER_W - 34.0) - xs) / 24.0, 0.0, 1.0)
    ir = ir * ir * (3.0 - 2.0 * ir)
    inner_m[0, :, 0] = np.minimum(il, ir)

    center_full = pano.copy()
    center_full[:, WING_W : WING_W + CENTER_W] = center
    out = np.clip(pano.astype(np.float32) * (1.0 - inner_m) + center_full.astype(np.float32) * inner_m, 0, 255).astype(np.uint8)
    return out


def stitch_strip_wings(
    center: np.ndarray,
    bands_l: list[tuple[int, int, Path, float]],
    bands_r: list[tuple[int, int, Path, float]],
) -> np.ndarray:
    """Assemble full-height pure left and right wings and pyramid-blend seamlessly onto center."""
    H, cw = center.shape[:2]
    assert cw == CENTER_W

    def assemble_side(bands: list[tuple[int, int, Path, float]], side: str) -> np.ndarray:
        canvas = np.zeros((H, WING_W, 3), dtype=np.uint8)
        for idx, (y0, y1, path, seam_frac) in enumerate(bands):
            bh = y1 - y0
            piece = _extract_pure_wing(path, WING_W, bh, side, seam_frac)
            if idx == 0:
                canvas[y0:y1] = piece
            else:
                prev_y1 = bands[idx - 1][1]
                ov_h = max(0, prev_y1 - y0)
                if ov_h > 8:
                    a_ov = canvas[y0:prev_y1]
                    b_ov = piece[:ov_h]
                    ramp = np.linspace(0.0, 1.0, ov_h, dtype=np.float32)[:, None]
                    ramp = ramp * ramp * (3.0 - 2.0 * ramp)
                    mask = np.broadcast_to(ramp, (ov_h, WING_W))
                    canvas[y0:prev_y1] = _laplacian_blend(a_ov, b_ov, mask, levels=5)
                canvas[prev_y1:y1] = piece[ov_h:]
        return canvas

    left_w = assemble_side(bands_l, "L")
    right_w = assemble_side(bands_r, "R")
    return _build_seamless_join(left_w, center, right_w)


def stitch_extension(
    ext_center_path: Path,
    left_wing_path: Path,
    left_seam_frac: float,
    right_wing_path: Path,
    right_seam_frac: float,
    seam_ref_pano: np.ndarray,
    is_top: bool,
) -> np.ndarray:
    """Stitch a 2688px wide top or bottom overscroll extension and match its seam to seam_ref_pano."""
    center = np.array(Image.open(ext_center_path).convert("RGB"))
    eh, ew = center.shape[:2]
    assert ew == CENTER_W
    wide = stitch_strip_wings(
        center,
        [(0, eh, left_wing_path, left_seam_frac)],
        [(0, eh, right_wing_path, right_seam_frac)],
    )
    out = wide.astype(np.float32)
    if is_top:
        my_edge = np.median(wide[-10:, :], axis=0)
        ref_edge = np.median(seam_ref_pano[:10, :], axis=0)
        dist = np.arange(eh - 1, -1, -1, dtype=np.float32)
    else:
        my_edge = np.median(wide[:10, :], axis=0)
        ref_edge = np.median(seam_ref_pano[-10:, :], axis=0)
        dist = np.arange(0, eh, dtype=np.float32)

    diff = (ref_edge - my_edge).astype(np.float32)
    diff = cv2.GaussianBlur(diff[None, :, :], (121, 1), 36.0)[0, :, :]
    diff = np.clip(diff, -40.0, 40.0)
    falloff = np.exp(-dist / 160.0)[:, None, None]
    out += diff[None, :, :] * falloff
    wide_matched = np.clip(out, 0, 255).astype(np.uint8)

    # Seamlessly pyramid-blend the outer wings' join edge (x outside center 768px) into the adjacent rows of
    # seam_ref_pano so landscape overscroll has ZERO horizontal cut line across the full 2688px width!
    blend_h = min(132, eh // 2)
    xs = np.arange(PANO_W, dtype=np.float32)
    wl = np.clip(((WING_W + 16.0) - xs) / 64.0, 0.0, 1.0)
    wr = np.clip((xs - (WING_W + CENTER_W - 16.0)) / 64.0, 0.0, 1.0)
    wing_x = np.maximum(wl, wr)
    wing_x = wing_x * wing_x * (3.0 - 2.0 * wing_x)

    if is_top:
        # Mirror-continue the top rows of pano upward into the bottom of top_ext, softened slightly as it rises.
        ref_band = seam_ref_pano[:blend_h, :][::-1, :].copy()
        ref_band = cv2.GaussianBlur(ref_band, (0, 0), 1.2)
        ty = np.linspace(0.0, 1.0, blend_h, dtype=np.float32)[:, None]
        ty = ty * ty * (3.0 - 2.0 * ty)
        mask = ty * wing_x[None, :]
        # Enforce exact continuity at the final row on the wings.
        mask[-1, :] = np.maximum(mask[-1, :], wing_x)
        blended = _laplacian_blend(wide_matched[eh - blend_h :], ref_band, mask, levels=5)
        # Lock exact boundary pixels over the bottom 8 rows so no residual step survives pyramid reconstruction.
        lock = np.linspace(0.0, 1.0, 10, dtype=np.float32)[:, None, None] * wing_x[None, :, None]
        blended[-10:] = np.clip(
            blended[-10:].astype(np.float32) * (1.0 - lock) + ref_band[-10:].astype(np.float32) * lock,
            0, 255,
        ).astype(np.uint8)
        wide_matched[eh - blend_h :] = blended
    else:
        ref_band = seam_ref_pano[-blend_h:, :][::-1, :].copy()
        ref_band = cv2.GaussianBlur(ref_band, (0, 0), 1.2)
        ty = np.linspace(1.0, 0.0, blend_h, dtype=np.float32)[:, None]
        ty = ty * ty * (3.0 - 2.0 * ty)
        mask = ty * wing_x[None, :]
        mask[0, :] = np.maximum(mask[0, :], wing_x)
        blended = _laplacian_blend(wide_matched[:blend_h], ref_band, mask, levels=5)
        lock = np.linspace(1.0, 0.0, 10, dtype=np.float32)[:, None, None] * wing_x[None, :, None]
        blended[:10] = np.clip(
            blended[:10].astype(np.float32) * (1.0 - lock) + ref_band[:10].astype(np.float32) * lock,
            0, 255,
        ).astype(np.uint8)
        wide_matched[:blend_h] = blended

    return wide_matched


def main():
    center = np.array(Image.open(SRC_CENTER).convert("RGB"))
    bands_l = [
        (0,    896,  BRAIN / "banda_summit_l_outpaint_1796641766352.jpg", 0.80),
        (736,  1632, BRAIN / "bandb_ruby_l_outpaint_1796641766807.jpg",   0.80),
        (1472, 2368, BRAIN / "bandc_amethyst_l_outpaint_1796641771662.jpg", 0.80),
        (2202, 3098, BRAIN / "bandd_dewdrop_l_outpaint_v3_1796641824616.jpg", 0.80),
    ]
    bands_r = [
        (0,    896,  BRAIN / "banda_summit_r_outpaint_1796641767301.jpg", 0.20),
        (736,  1632, BRAIN / "bandb_ruby_r_outpaint_1796641765610.jpg",   0.20),
        (1472, 2368, BRAIN / "bandc_amethyst_r_final_1796641824058.jpg",  0.20),
        (2202, 3098, BRAIN / "bandd_dewdrop_r_1796641770135.jpg",         0.20),
    ]

    pano = stitch_strip_wings(center, bands_l, bands_r)
    Image.fromarray(pano).save(OUT_PANO_SRC, quality=95, subsampling=0)
    print(f"Saved {OUT_PANO_SRC}: {pano.shape[1]}x{pano.shape[0]}")

    for fname, y0, y1 in [
        ("pano_qa_z5_summit.jpg",   0,    880),
        ("pano_qa_z4_ruby.jpg",     780,  1560),
        ("pano_qa_z3_amethyst.jpg", 1460, 2100),
        ("pano_qa_z2_clover.jpg",   1980, 2500),
        ("pano_qa_z1_dewdrop.jpg",  2380, 3098),
    ]:
        sl = Image.fromarray(pano[y0:y1])
        sl.resize((1344, sl.height // 2), Image.Resampling.LANCZOS).save(SCRATCH / fname, quality=92)
    print("Saved 5 panoramic QA zone plates to", SCRATCH)

    top_l = sorted(BRAIN.glob("top_ext_l*.jpg"))
    top_r = sorted(BRAIN.glob("top_ext_r*.jpg"))
    bot_l = sorted(BRAIN.glob("bot_ext_l*.jpg"))
    bot_r = sorted(BRAIN.glob("bot_ext_r*.jpg"))
    if top_l and top_r:
        orig_top = ROOT / "tools" / "map_cutouts" / "world_map_top_ext_source.jpg"
        if not orig_top.exists():
            Image.open(OUT_TOP_EXT).save(orig_top, quality=95)
        top_wide = stitch_extension(orig_top, top_l[-1], 0.80, top_r[-1], 0.20, pano, is_top=True)
        Image.fromarray(top_wide).save(OUT_TOP_EXT, quality=90)
        Image.fromarray(top_wide).resize((1344, top_wide.shape[0] // 2), Image.Resampling.LANCZOS).save(SCRATCH / "pano_qa_top_ext.jpg", quality=92)
        print(f"Saved panoramic {OUT_TOP_EXT}: {top_wide.shape[1]}x{top_wide.shape[0]}")
    if bot_l and bot_r:
        orig_bot = ROOT / "tools" / "map_cutouts" / "world_map_bot_ext_source.jpg"
        if not orig_bot.exists():
            Image.open(OUT_BOT_EXT).save(orig_bot, quality=95)
        bot_wide = stitch_extension(orig_bot, bot_l[-1], 0.79, bot_r[-1], 0.215, pano, is_top=False)
        Image.fromarray(bot_wide).save(OUT_BOT_EXT, quality=90)
        Image.fromarray(bot_wide).resize((1344, bot_wide.shape[0] // 2), Image.Resampling.LANCZOS).save(SCRATCH / "pano_qa_bot_ext.jpg", quality=92)
        print(f"Saved panoramic {OUT_BOT_EXT}: {bot_wide.shape[1]}x{bot_wide.shape[0]}")

    # Also save a vertical top-seam & bottom-seam QA join plate across the full 2688px width!
    if top_l and top_r:
        top_join = np.concatenate([top_wide[-240:, :], pano[:240, :]], axis=0)
        Image.fromarray(top_join).resize((1344, 240), Image.Resampling.LANCZOS).save(SCRATCH / "pano_qa_top_join.jpg", quality=92)
    if bot_l and bot_r:
        bot_join = np.concatenate([pano[-240:, :], bot_wide[:240, :]], axis=0)
        Image.fromarray(bot_join).resize((1344, 240), Image.Resampling.LANCZOS).save(SCRATCH / "pano_qa_bot_join.jpg", quality=92)


if __name__ == "__main__":
    main()
