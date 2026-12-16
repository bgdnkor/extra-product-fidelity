"""Sub-score metrics: dominant colour, pattern/texture, shape/proportion."""
from __future__ import annotations

import math

import numpy as np
from PIL import Image
from scipy import ndimage

from .imageops import resize_mask, resize_rgb, srgb_to_lab


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-9 and nb < 1e-9:
        return 1.0
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), 0.0, 1.0))


def _hist2d(a: np.ndarray, b: np.ndarray, bins: int = 16, rng: float = 64.0) -> np.ndarray:
    h, _, _ = np.histogram2d(a, b, bins=bins, range=[[-rng, rng], [-rng, rng]])
    s = h.sum()
    h = h / s if s > 0 else h
    # Light Gaussian smoothing makes the intersection tolerant to small
    # lighting/tint shifts while still separating genuinely different colours.
    h = ndimage.gaussian_filter(h, sigma=1.0, mode="constant")
    total = h.sum()
    return h / total if total > 0 else h


def color_score(ref_rgb: np.ndarray, ref_mask: np.ndarray, ren_rgb: np.ndarray, ren_mask: np.ndarray) -> tuple[float, dict]:
    """Dominant-colour match in CIE Lab (a*, b* chromaticity + relative lightness)."""
    ref_lab = srgb_to_lab(ref_rgb)[ref_mask]
    ren_lab = srgb_to_lab(ren_rgb)[ren_mask]
    if ref_lab.size == 0 or ren_lab.size == 0:
        return 0.0, {"mean_shift": 0.0}
    # Subsample deterministically for speed.
    if len(ref_lab) > 20000:
        ref_lab = ref_lab[:: len(ref_lab) // 20000]
    if len(ren_lab) > 20000:
        ren_lab = ren_lab[:: len(ren_lab) // 20000]

    h_ref = _hist2d(ref_lab[:, 1], ref_lab[:, 2])
    h_ren = _hist2d(ren_lab[:, 1], ren_lab[:, 2])
    inter = float(np.minimum(h_ref, h_ren).sum())

    med_ref = np.median(ref_lab[:, 1:3], axis=0)
    med_ren = np.median(ren_lab[:, 1:3], axis=0)
    shift = float(np.linalg.norm(med_ref - med_ren))
    mean_sim = math.exp(-shift / 28.0)

    # Relative lightness: compare median L ratio (tolerates global lighting).
    l_ref = float(np.median(ref_lab[:, 0]))
    l_ren = float(np.median(ren_lab[:, 0]))
    l_sim = math.exp(-abs(math.log(max(l_ren, 1.0) / max(l_ref, 1.0))) / 0.9)

    score = 100.0 * (0.45 * inter + 0.45 * mean_sim + 0.10 * l_sim)
    return float(np.clip(score, 0.0, 100.0)), {
        "histogram_intersection": round(inter, 4),
        "mean_ab_shift": round(shift, 2),
        "lightness_ratio": round(l_ren / max(l_ref, 1.0), 3),
    }


def _gray_normalized(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    vals = gray[mask]
    if vals.size == 0:
        return np.zeros_like(gray)
    mu = float(vals.mean())
    sd = float(vals.std())
    if sd < 1e-3:
        # Solid-colour product: no internal texture to normalise.
        return np.zeros_like(gray)
    return (gray - mu) / sd


def _gradient_hist(gray: np.ndarray, mask: np.ndarray, bins: int = 8) -> np.ndarray:
    gx = ndimage.sobel(gray, axis=1)
    gy = ndimage.sobel(gray, axis=0)
    mag = np.hypot(gx, gy)
    ang = (np.arctan2(gy, gx) + math.pi) % math.pi  # unsigned 0..pi
    idx = np.minimum((ang / math.pi * bins).astype(int), bins - 1)
    w = mag * mask
    hist = np.bincount(idx.ravel(), weights=w.ravel(), minlength=bins).astype(np.float64)
    # Circular smoothing tolerates small pose rotations.
    hist = ndimage.gaussian_filter1d(hist, sigma=0.5, mode="wrap")
    s = hist.sum()
    return hist / s if s > 0 else hist


def _lbp_hist(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Standard 8-neighbour LBP histogram (compared after pose alignment)."""
    c = gray[1:-1, 1:-1]
    code = np.zeros_like(c, dtype=np.int32)
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    for bit, (dy, dx) in enumerate(offsets):
        nb = gray[1 + dy : gray.shape[0] - 1 + dy, 1 + dx : gray.shape[1] - 1 + dx]
        code |= ((nb >= c).astype(np.int32) << bit)
    m = mask[1:-1, 1:-1]
    hist = np.bincount(code[m].ravel(), minlength=256).astype(np.float64)
    s = hist.sum()
    return hist / s if s > 0 else hist


def _layout_vec(rgb: np.ndarray, mask: np.ndarray, grid: int = 12) -> np.ndarray:
    """Spatial colour layout on a coarse grid, mean-centred per channel."""
    lab = srgb_to_lab(rgb)
    small = resize_rgb(rgb, grid * 4)
    lab_s = srgb_to_lab(small)
    m_s = resize_mask(mask, grid * 4) > 0.5
    cell = 4
    vec = []
    for gy in range(grid):
        for gx in range(grid):
            block = lab_s[gy * cell : (gy + 1) * cell, gx * cell : (gx + 1) * cell]
            bm = m_s[gy * cell : (gy + 1) * cell, gx * cell : (gx + 1) * cell]
            if bm.any():
                vec.extend(block[bm].mean(axis=0).tolist())
            else:
                vec.extend([0.0, 0.0, 0.0])
    v = np.asarray(vec, dtype=np.float64).reshape(grid, grid, 3)
    # Normalise each channel to zero mean / unit std so lighting does not dominate.
    out = []
    for ch in range(3):
        c = v[..., ch]
        out.append(((c - c.mean()) / (c.std() or 1.0)).ravel())
    return np.concatenate(out)


def _erode_mask(mask: np.ndarray, iterations: int = 4) -> np.ndarray:
    out = ndimage.binary_erosion(mask, iterations=iterations)
    return out if out.any() else mask


def _rotate_rgb(rgb: np.ndarray, angle: float) -> np.ndarray:
    im = Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8), mode="RGB")
    im = im.rotate(angle, resample=Image.BICUBIC, expand=False)
    return np.asarray(im, dtype=np.float64) / 255.0


def _pattern_features(rgb: np.ndarray, mask: np.ndarray):
    r_rgb = resize_rgb(rgb, 128)
    m = _erode_mask(resize_mask(mask, 128) > 0.5, 5)
    g = _gray_normalized(r_rgb, m)
    g = ndimage.gaussian_filter(g, sigma=0.8)
    grad = _gradient_hist(g, m)
    lbp = _lbp_hist(g, m)
    mu = ndimage.uniform_filter(g, size=5)
    var = ndimage.uniform_filter(g * g, size=5) - mu * mu
    energy = float((np.sqrt(np.maximum(var, 0.0)) * m).sum() / max(1.0, float(m.sum())))
    layout = _layout_vec(rgb, mask)
    hp = g - ndimage.gaussian_filter(g, sigma=3.0)
    return grad, lbp, energy, layout, hp, m


def _texture_corr(hp_r: np.ndarray, m_r: np.ndarray, hp_n: np.ndarray, m_n: np.ndarray) -> float:
    m = m_r & m_n
    if m.sum() < 16:
        return 0.0
    a = hp_r[m]
    b = hp_n[m]
    sa, sb = float(a.std()), float(b.std())
    if sa < 1e-3 and sb < 1e-3:
        return 1.0
    if sa < 1e-3 or sb < 1e-3:
        return 0.0
    signed = abs(float(np.corrcoef(a, b)[0, 1]))
    # Magnitude correlation is phase invariant: a rotated/rescaled checker or
    # stripe pattern keeps its local edge energy even when the phase shifts.
    aa, bb = np.abs(a), np.abs(b)
    if aa.std() < 1e-6 or bb.std() < 1e-6:
        mag = 0.0
    else:
        mag = float(np.corrcoef(aa, bb)[0, 1])
    return float(np.clip(max(signed, mag), 0.0, 1.0))


def pattern_score(ref_rgb: np.ndarray, ref_mask: np.ndarray, ren_rgb: np.ndarray, ren_mask: np.ndarray) -> tuple[float, dict]:
    """Pattern / texture similarity with small pose-rotation search."""
    r_grad, r_lbp, e_r, lr, hp_r, m_r = _pattern_features(ref_rgb, ref_mask)
    best = (-1.0, None)
    for ang in range(-12, 13, 2):
        if ang:
            rr = _rotate_rgb(ren_rgb, ang)
            rm = _rotate_mask(ren_mask.astype(np.float64), ang) > 0.5
        else:
            rr, rm = ren_rgb, ren_mask
        n_grad, n_lbp, e_n, ln, hp_n, m_n = _pattern_features(rr, rm)
        grad_sim = _cosine(r_grad, n_grad)
        lbp_sim = _cosine(r_lbp, n_lbp)
        energy_sim = math.exp(-abs(math.log((e_n + 0.03) / (e_r + 0.03))) / 0.45)
        layout_corr = float(np.clip(np.corrcoef(lr, ln)[0, 1], 0.0, 1.0)) if lr.std() > 0 and ln.std() > 0 else 0.0
        tex_corr = _texture_corr(hp_r, m_r, hp_n, m_n)
        score = 100.0 * (
            0.35 * grad_sim + 0.25 * lbp_sim + 0.10 * energy_sim + 0.05 * layout_corr + 0.25 * tex_corr
        )
        if score > best[0]:
            best = (
                score,
                {
                    "gradient_cosine": round(grad_sim, 4),
                    "lbp_cosine": round(lbp_sim, 4),
                    "energy_similarity": round(energy_sim, 4),
                    "layout_correlation": round(layout_corr, 4),
                    "texture_correlation": round(tex_corr, 4),
                    "aligned_angle": ang,
                },
            )
    return float(np.clip(best[0], 0.0, 100.0)), best[1]


def _rotate_mask(mask: np.ndarray, angle: float) -> np.ndarray:
    if abs(angle) < 1e-6:
        return mask
    im = Image.fromarray((mask > 0.5).astype(np.uint8) * 255, mode="L")
    im = im.rotate(angle, resample=Image.BILINEAR, expand=False, fillcolor=0)
    return np.asarray(im, dtype=np.float64) / 255.0


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    ab = (a > 0.5) & (b > 0.5)
    au = (a > 0.5) | (b > 0.5)
    u = float(au.sum())
    return float(ab.sum()) / u if u > 0 else 0.0


def _hu_similarity(a: np.ndarray, b: np.ndarray) -> float:
    def hu(m: np.ndarray) -> np.ndarray:
        m = (m > 0.5).astype(np.float64)
        ys, xs = np.where(m > 0)
        if ys.size == 0:
            return np.zeros(7)
        y = ys - ys.mean()
        x = xs - xs.mean()
        mu = {}
        for p in range(4):
            for q in range(4 - p):
                mu[(p, q)] = float((x**p * y**q).sum())
        n = []
        for p, q in [(2, 0), (0, 2), (1, 1), (3, 0), (0, 3), (2, 1), (1, 2)]:
            n.append(mu[(p, q)])
        h = np.zeros(7)
        h[0] = n[0] + n[1]
        h[1] = (n[0] - n[1]) ** 2 + 4 * n[2] ** 2
        h[2] = (n[3] - 3 * n[5]) ** 2 + (3 * n[4] - n[6]) ** 2
        h[3] = (n[3] + n[5]) ** 2 + (n[4] + n[6]) ** 2
        h[4] = (n[3] - 3 * n[5]) * (n[3] + n[5]) * ((n[3] + n[5]) ** 2 - 3 * (n[4] + n[6]) ** 2) + (
            3 * n[4] - n[6]
        ) * (n[4] + n[6]) * (3 * (n[3] + n[5]) ** 2 - (n[4] + n[6]) ** 2)
        h[5] = (n[0] - n[1]) * ((n[3] + n[5]) ** 2 - (n[4] + n[6]) ** 2) + 4 * n[2] * (n[3] + n[5]) * (n[4] + n[6])
        h[6] = (3 * n[5] - n[3]) * (n[3] + n[5]) * ((n[3] + n[5]) ** 2 - 3 * (n[4] + n[6]) ** 2) + (
            n[4] - 3 * n[6]
        ) * (n[4] + n[6]) * (3 * (n[3] + n[5]) ** 2 - (n[4] + n[6]) ** 2)
        # Log-scale for scale invariance.
        return np.sign(h) * np.log1p(np.abs(h))

    ha, hb = hu(a), hu(b)
    denom = float(np.linalg.norm(ha) + np.linalg.norm(hb))
    if denom == 0:
        return 0.0
    return float(np.clip(1.0 - np.linalg.norm(ha - hb) / denom, 0.0, 1.0))


def _radial_profile(mask: np.ndarray, bins: int = 120) -> np.ndarray:
    """Rotation-normalised silhouette radius profile (scale invariant)."""
    m = mask > 0.5
    ys, xs = np.where(m)
    if ys.size == 0:
        return np.zeros(bins)
    cy, cx = float(ys.mean()), float(xs.mean())
    yy, xx = np.indices(m.shape)
    r = np.hypot(yy - cy, xx - cx)
    ang = (np.arctan2(yy - cy, xx - cx) + 2 * math.pi) % (2 * math.pi)
    idx = np.minimum((ang / (2 * math.pi) * bins).astype(int), bins - 1)
    prof = np.zeros(bins)
    for b in range(bins):
        rb = r[(idx == b) & m]
        if rb.size:
            prof[b] = float(np.percentile(rb, 99))
    # Interpolate empty bins (rare).
    if (prof == 0).any():
        good = prof > 0
        if good.any():
            x = np.arange(bins)
            prof = np.interp(x, x[good], prof[good], period=bins)
    mean = float(prof.mean()) or 1.0
    prof = prof / mean
    # Smooth across angle bins so sub-bin rotation differences do not create
    # spurious spikes; real protrusions are wider than a couple of bins.
    return ndimage.gaussian_filter1d(prof, sigma=1.0, mode="wrap")


def _radial_compare(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Return (similarity, max deviation) over flips and circular shifts."""
    best_sim = 0.0
    best_dev = float("inf")
    for flip in (False, True):
        bb = np.flip(b) if flip else b
        for shift in range(len(a)):
            cand = np.roll(bb, shift)
            d = np.abs(a - cand)
            best_sim = max(best_sim, math.exp(-float(np.mean(d)) / 0.22))
            best_dev = min(best_dev, float(np.max(d)))
    return best_sim, best_dev


def _pad_square_resize(mask: np.ndarray, size: int = 64) -> np.ndarray:
    """Pad a cropped mask to a square (preserving aspect) and resize."""
    h, w = mask.shape
    side = max(h, w)
    canvas = np.zeros((side, side), dtype=np.float64)
    y0 = (side - h) // 2
    x0 = (side - w) // 2
    canvas[y0 : y0 + h, x0 : x0 + w] = mask.astype(np.float64)
    im = Image.fromarray((canvas * 255).astype(np.uint8), mode="L").resize((size, size), Image.BILINEAR)
    return np.asarray(im, dtype=np.float64) / 255.0


def shape_score(ref_mask: np.ndarray, ren_mask: np.ndarray, ref_bbox: np.ndarray, ren_bbox: np.ndarray) -> tuple[float, dict]:
    """Shape / proportion similarity with small rotation, flip and shift tolerance."""
    r = _pad_square_resize(ref_mask, 64)
    n = _pad_square_resize(ren_mask, 64)
    best_iou = 0.0
    best_aligned = n
    for flip in (False, True):
        rr = np.fliplr(r) if flip else r
        for ang in range(-12, 13, 2):
            cand = _rotate_mask(n, ang)
            if flip:
                cand = np.fliplr(cand)
            for dy in (-3, 0, 3):
                for dx in (-3, 0, 3):
                    shifted = np.roll(np.roll(cand, dy, axis=0), dx, axis=1)
                    iou = _iou(rr, shifted)
                    if iou > best_iou:
                        best_iou = iou
                        best_aligned = shifted

    rw, rh = max(1, int(ref_bbox[3] - ref_bbox[1])), max(1, int(ref_bbox[2] - ref_bbox[0]))
    nw, nh = max(1, int(ren_bbox[3] - ren_bbox[1])), max(1, int(ren_bbox[2] - ren_bbox[0]))
    ar_sim = math.exp(-abs(math.log((nw / nh) / (rw / rh))) / 0.50)

    # Fill ratio inside the bounding box is scale invariant.
    r_fill = float(ref_mask.mean())
    n_fill = float(ren_mask.mean())
    fill_sim = math.exp(-abs(math.log(max(n_fill, 1e-4) / max(r_fill, 1e-4))) / 0.35)

    hu_sim = _hu_similarity(r, n)
    radial_sim, radial_maxdev = _radial_compare(_radial_profile(r), _radial_profile(best_aligned))
    iou_mapped = float(np.clip((best_iou - 0.35) / 0.60, 0.0, 1.0))
    score = 100.0 * (
        0.40 * iou_mapped + 0.25 * radial_sim + 0.15 * ar_sim + 0.10 * fill_sim + 0.10 * hu_sim
    )
    return float(np.clip(score, 0.0, 100.0)), {
        "best_silhouette_iou": round(best_iou, 4),
        "radial_profile_similarity": round(radial_sim, 4),
        "radial_max_deviation": round(radial_maxdev, 4),
        "aspect_ratio_similarity": round(ar_sim, 4),
        "fill_similarity": round(fill_sim, 4),
        "hu_similarity": round(hu_sim, 4),
        "fill_ratio": round(n_fill / max(r_fill, 1e-4), 3),
    }
