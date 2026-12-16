"""Image loading, foreground segmentation and normalisation helpers."""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage

# sRGB -> CIE Lab (D65) using numpy only.
_RGB2XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)
_WHITE = np.array([0.95047, 1.0, 1.08883], dtype=np.float64)


def load_rgb(path) -> np.ndarray:
    """Load an image as float RGB in [0, 1]."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        return np.asarray(im, dtype=np.float64) / 255.0


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert float RGB [0,1] (H,W,3) to CIE Lab (H,W,3)."""
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = lin @ _RGB2XYZ.T / _WHITE
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f = np.where(xyz > eps, np.cbrt(xyz), (kappa * xyz + 16.0) / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def _border_pixels(rgb: np.ndarray, width: int = 4) -> np.ndarray:
    h, w, _ = rgb.shape
    bw = max(1, min(width, h // 4, w // 4))
    top = rgb[:bw, :, :].reshape(-1, 3)
    bot = rgb[-bw:, :, :].reshape(-1, 3)
    left = rgb[:, :bw, :].reshape(-1, 3)
    right = rgb[:, -bw:, :].reshape(-1, 3)
    return np.concatenate([top, bot, left, right], axis=0)


def segment_foreground(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estimate the product mask and its bounding box.

    Strategy: model the background from the image border (median Lab colour),
    threshold the per-pixel Lab distance with Otsu, keep the largest connected
    component (plus components close to it), fill holes. Falls back to a
    centre-weighted saliency mask if the border is not uniform.

    Returns (mask bool HxW, bbox (y0, x0, y1, x1)).
    """
    h, w, _ = rgb.shape
    lab = srgb_to_lab(rgb)
    # Background model: per-row median from left/right border strips and
    # per-column median from top/bottom strips. Taking the minimum distance
    # handles solid, vertical-gradient and horizontal-gradient backdrops.
    bw = max(1, min(4, h // 8, w // 8))
    left = np.median(lab[:, :bw, :], axis=1)          # (h, 3)
    right = np.median(lab[:, -bw:, :], axis=1)        # (h, 3)
    bg_row = (left + right) / 2.0
    top = np.median(lab[:bw, :, :], axis=0)           # (w, 3)
    bot = np.median(lab[-bw:, :, :], axis=0)          # (w, 3)
    bg_col = (top + bot) / 2.0
    d_row = np.linalg.norm(lab - bg_row[:, None, :], axis=-1)
    d_col = np.linalg.norm(lab - bg_col[None, :, :], axis=-1)
    dist = np.minimum(d_row, d_col)

    # Threshold from the residual distribution on the border ring: the border
    # is background by definition, so its 99th-percentile distance captures
    # sensor noise / gradient error. This avoids Otsu splitting a product whose
    # light pattern happens to be close to the backdrop colour.
    border_d = np.concatenate(
        [dist[:bw, :].ravel(), dist[-bw:, :].ravel(), dist[:, :bw].ravel(), dist[:, -bw:].ravel()]
    )
    p99 = float(np.percentile(border_d, 99)) if border_d.size else 0.0
    thr = max(8.0, p99 * 2.5)
    mask = dist > thr

    # Clean up: close small gaps, keep main component, fill holes.
    mask = ndimage.binary_closing(mask, iterations=2)
    mask = ndimage.binary_opening(mask, iterations=1)
    labels, n = ndimage.label(mask)
    if n == 0:
        mask = np.zeros((h, w), dtype=bool)
    else:
        sizes = ndimage.sum(mask, labels, range(1, n + 1))
        main = int(np.argmax(sizes)) + 1
        keep = labels == main
        # Keep secondary components that are at least 15% of the main one
        # (e.g. detached accessories that are part of the product).
        main_size = sizes[main - 1]
        for i, s in enumerate(sizes, start=1):
            if i != main and s >= 0.15 * main_size:
                keep |= labels == i
        mask = ndimage.binary_fill_holes(keep)

    ys, xs = np.where(mask)
    if ys.size == 0:
        # Fallback: central 60% box.
        y0, y1 = int(h * 0.2), int(h * 0.8)
        x0, x1 = int(w * 0.2), int(w * 0.8)
        mask = np.zeros((h, w), dtype=bool)
        mask[y0:y1, x0:x1] = True
    else:
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
    return mask, np.array([y0, x0, y1, x1], dtype=int)


def crop_to_mask(rgb: np.ndarray, mask: np.ndarray, bbox: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Crop RGB and mask to the product bounding box."""
    y0, x0, y1, x1 = [int(v) for v in bbox]
    return rgb[y0:y1, x0:x1], mask[y0:y1, x0:x1]


def resize_mask(mask: np.ndarray, size: int = 64) -> np.ndarray:
    im = Image.fromarray((mask.astype(np.uint8) * 255), mode="L").resize((size, size), Image.BILINEAR)
    return np.asarray(im, dtype=np.float64) / 255.0


def resize_rgb(rgb: np.ndarray, size: int = 64) -> np.ndarray:
    im = Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8), mode="RGB")
    im = im.resize((size, size), Image.BILINEAR)
    return np.asarray(im, dtype=np.float64) / 255.0
