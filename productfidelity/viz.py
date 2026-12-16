"""Annotated difference visualisation (side-by-side PNG)."""
from __future__ import annotations

import pathlib

from PIL import Image, ImageDraw, ImageFont

from .imageops import load_rgb, segment_foreground


def _to_pil(rgb) -> Image.Image:
    import numpy as np

    return Image.fromarray((np.clip(rgb, 0, 1) * 255).astype("uint8"), mode="RGB")


def save_visualisation(result, out_path: str | pathlib.Path, max_side: int = 420) -> pathlib.Path:
    """Save reference | render | silhouette-diff panels with a caption."""
    ref = _to_pil(load_rgb(result.reference))
    ren = _to_pil(load_rgb(result.render))
    ref_m, ref_b = segment_foreground(load_rgb(result.reference))
    ren_m, ren_b = segment_foreground(load_rgb(result.render))

    def fit(im: Image.Image) -> Image.Image:
        im = im.copy()
        im.thumbnail((max_side, max_side))
        return im

    ref, ren = fit(ref), fit(ren)
    # Silhouette diff panel: red = reference only, green = render only, grey = overlap.
    import numpy as np

    a = np.asarray(Image.fromarray(ref_m.astype("uint8") * 255).resize((max_side, max_side))) > 127
    b = np.asarray(Image.fromarray(ren_m.astype("uint8") * 255).resize((max_side, max_side))) > 127
    diff = np.full((max_side, max_side, 3), 245, dtype=np.uint8)
    diff[a & b] = (150, 150, 150)
    diff[a & ~b] = (220, 60, 60)
    diff[~a & b] = (60, 180, 90)
    diff_im = Image.fromarray(diff, mode="RGB")

    pad = 12
    caption_h = 64
    width = ref.width + ren.width + diff_im.width + pad * 4
    height = max(ref.height, ren.height, diff_im.height) + caption_h + pad * 2
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default()
    except Exception:  # pragma: no cover
        font = None
    x = pad
    for label, im in (("reference", ref), ("render", ren), ("silhouette diff", diff_im)):
        canvas.paste(im, (x, pad + 18))
        draw.text((x, pad), label, fill=(20, 20, 20), font=font)
        x += im.width + pad
    caption = (
        f"{result.pair_id}: score {result.score:.1f} -> {result.verdict.upper()} | "
        f"color {result.sub_scores['color']:.0f} pattern {result.sub_scores['pattern']:.0f} "
        f"shape {result.sub_scores['shape']:.0f}"
    )
    draw.text((pad, height - caption_h + 8), caption, fill=(20, 20, 20), font=font)
    draw.text((pad, height - caption_h + 26), "; ".join(result.diff_summary)[:180], fill=(90, 30, 30), font=font)
    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    return out
