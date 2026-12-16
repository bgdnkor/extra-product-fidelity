#!/usr/bin/env python3
"""Generate deterministic synthetic product/render pairs for offline tests.

All artwork is drawn procedurally (no third-party assets), so it is MIT-licensed
with the project. Each product has a reference photo and four render variants:
pass (pose/scale/background/lighting change), wrong colour, wrong pattern and
an added part.
"""
from __future__ import annotations

import json
import math
import pathlib

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

ROOT = pathlib.Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"
SIZE = 512
SS = 2  # supersampling factor

PALETTE = {
    "blue": (46, 108, 196),
    "red": (198, 58, 62),
    "green": (52, 148, 92),
    "orange": (226, 132, 44),
    "purple": (122, 74, 176),
    "teal": (36, 156, 150),
}


def _shape_layer(kind: str, color: tuple[int, int, int], pattern: str, extra: bool) -> Image.Image:
    """Draw a product on a transparent RGBA layer at 2x resolution."""
    s = SIZE * SS
    layer = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    mask = Image.new("L", (s, s), 0)
    d = ImageDraw.Draw(mask)
    cx, cy = s // 2, s // 2

    if kind == "earbuds":
        # Two earbuds: head + stem.
        for sign in (-1, 1):
            hx = cx + sign * int(s * 0.13)
            hy = cy - int(s * 0.08)
            r = int(s * 0.105)
            d.ellipse([hx - r, hy - r, hx + r, hy + r], fill=255)
            sw = int(s * 0.045)
            d.rounded_rectangle([hx - sw, hy, hx + sw, hy + int(s * 0.20)], radius=sw, fill=255)
        if extra:
            # Added ear tips on top.
            for sign in (-1, 1):
                hx = cx + sign * int(s * 0.13)
                hy = cy - int(s * 0.08) - int(s * 0.10)
                r = int(s * 0.055)
                d.ellipse([hx - r, hy - r, hx + r, hy + r], fill=255)
    elif kind == "mug":
        bw, bh = int(s * 0.30), int(s * 0.34)
        d.rounded_rectangle([cx - bw // 2, cy - bh // 2, cx + bw // 2, cy + bh // 2], radius=int(s * 0.04), fill=255)
        # Handle ring (outer minus inner).
        hx = cx + bw // 2
        d.ellipse([hx - int(s * 0.02), cy - int(s * 0.13), hx + int(s * 0.16), cy + int(s * 0.13)], fill=255)
        d.ellipse([hx + int(s * 0.02), cy - int(s * 0.08), hx + int(s * 0.12), cy + int(s * 0.08)], fill=0)
        if extra:
            # Added lid.
            d.rounded_rectangle(
                [cx - bw // 2 - int(s * 0.02), cy - bh // 2 - int(s * 0.06), cx + bw // 2 + int(s * 0.02), cy - bh // 2 + int(s * 0.02)],
                radius=int(s * 0.02),
                fill=255,
            )
    elif kind == "bottle":
        bw, bh = int(s * 0.20), int(s * 0.42)
        d.rounded_rectangle([cx - bw // 2, cy - bh // 2, cx + bw // 2, cy + bh // 2], radius=int(s * 0.06), fill=255)
        nw = int(s * 0.11)
        d.rectangle([cx - nw // 2, cy - bh // 2 - int(s * 0.10), cx + nw // 2, cy - bh // 2 + int(s * 0.02)], fill=255)
        d.rounded_rectangle(
            [cx - nw // 2 - int(s * 0.015), cy - bh // 2 - int(s * 0.16), cx + nw // 2 + int(s * 0.015), cy - bh // 2 - int(s * 0.09)],
            radius=int(s * 0.015),
            fill=255,
        )
        if extra:
            # Added side handle.
            d.ellipse([cx + bw // 2 - int(s * 0.02), cy - int(s * 0.10), cx + bw // 2 + int(s * 0.10), cy + int(s * 0.10)], fill=255)
            d.ellipse([cx + bw // 2 + int(s * 0.01), cy - int(s * 0.06), cx + bw // 2 + int(s * 0.07), cy + int(s * 0.06)], fill=0)
    elif kind == "tote":
        # Trapezoid bag body.
        top_w, bot_w, bh = int(s * 0.34), int(s * 0.28), int(s * 0.32)
        d.polygon(
            [
                (cx - top_w // 2, cy - bh // 2),
                (cx + top_w // 2, cy - bh // 2),
                (cx + bot_w // 2, cy + bh // 2),
                (cx - bot_w // 2, cy + bh // 2),
            ],
            fill=255,
        )
        # Handles.
        for sign in (-1, 1):
            hx = cx + sign * int(s * 0.09)
            d.arc([hx - int(s * 0.09), cy - bh // 2 - int(s * 0.16), hx + int(s * 0.09), cy - bh // 2 + int(s * 0.08)], 180, 360, fill=255, width=int(s * 0.022))
        if extra:
            # Added side pocket protruding from the bag.
            d.rounded_rectangle(
                [cx + bot_w // 2 - int(s * 0.02), cy - int(s * 0.06), cx + bot_w // 2 + int(s * 0.10), cy + int(s * 0.10)],
                radius=int(s * 0.02),
                fill=255,
            )
    else:
        raise ValueError(kind)

    # Fill product with base colour, then apply pattern clipped by mask.
    base = Image.new("RGBA", (s, s), color + (255,))
    pat = Image.new("RGBA", (s, s), color + (255,))
    pd = ImageDraw.Draw(pat)
    if pattern == "stripes":
        alt = tuple(max(0, min(255, int(c * 0.45 + 255 * 0.55))) for c in color)
        step = int(s * 0.055)
        for x in range(-s, s * 2, step * 2):
            pd.polygon([(x, 0), (x + step, 0), (x + step + s, s), (x + s, s)], fill=alt + (255,))
    elif pattern == "dots":
        alt = tuple(max(0, min(255, int(c * 0.35 + 255 * 0.65))) for c in color)
        step = int(s * 0.075)
        r = int(s * 0.022)
        for y in range(0, s, step):
            for x in range(0, s, step):
                ox = (step // 2) if (y // step) % 2 else 0
                pd.ellipse([x + ox - r, y - r, x + ox + r, y + r], fill=alt + (255,))
    elif pattern == "checker":
        alt = tuple(max(0, min(255, int(c * 0.45 + 255 * 0.55))) for c in color)
        step = int(s * 0.06)
        for y in range(0, s, step):
            for x in range(0, s, step):
                if ((x // step) + (y // step)) % 2 == 0:
                    pd.rectangle([x, y, x + step, y + step], fill=alt + (255,))
    elif pattern == "solid":
        pass
    else:
        raise ValueError(pattern)

    layer.paste(pat, (0, 0), mask)
    # Downsample to final size.
    layer = layer.resize((SIZE, SIZE), Image.LANCZOS)
    return layer


def _background(kind: str, variant: int) -> Image.Image:
    """Subtle studio background (solid or gentle vertical gradient)."""
    top = [(236, 238, 242), (222, 230, 240), (240, 232, 224), (228, 238, 230), (238, 228, 238)][variant % 5]
    bot = [(214, 218, 224), (198, 210, 226), (224, 212, 200), (206, 222, 210), (220, 206, 222)][variant % 5]
    im = Image.new("RGB", (SIZE, SIZE))
    px = im.load()
    for y in range(SIZE):
        t = y / (SIZE - 1)
        c = tuple(int(top[i] * (1 - t) + bot[i] * t) for i in range(3))
        for x in range(SIZE):
            px[x, y] = c
    return im


def _compose(
    kind: str,
    color: tuple[int, int, int],
    pattern: str,
    extra: bool,
    *,
    bg_variant: int = 0,
    scale: float = 1.0,
    angle: float = 0.0,
    dx: int = 0,
    dy: int = 0,
    brightness: float = 1.0,
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Image.Image:
    bg = _background(kind, bg_variant)
    layer = _shape_layer(kind, color, pattern, extra)
    if scale != 1.0:
        nw = int(SIZE * scale)
        layer = layer.resize((nw, nw), Image.LANCZOS)
        canvas = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
        canvas.paste(layer, ((SIZE - nw) // 2 + dx, (SIZE - nw) // 2 + dy), layer)
        layer = canvas
    elif dx or dy:
        canvas = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
        canvas.paste(layer, (dx, dy), layer)
        layer = canvas
    if angle:
        layer = layer.rotate(angle, resample=Image.BICUBIC, center=(SIZE // 2, SIZE // 2))
    bg.paste(layer, (0, 0), layer)
    # Lighting: brightness + channel tint (simulates warm/cool studio light).
    r, g, b = bg.split()
    r = r.point(lambda v: min(255, int(v * brightness * tint[0])))
    g = g.point(lambda v: min(255, int(v * brightness * tint[1])))
    b = b.point(lambda v: min(255, int(v * brightness * tint[2])))
    out = Image.merge("RGB", (r, g, b))
    if brightness != 1.0:
        out = ImageEnhance.Contrast(out).enhance(1.0)
    return out


def main() -> None:
    SAMPLES.mkdir(parents=True, exist_ok=True)
    pairs = []
    specs = [
        ("earbuds", "blue", "solid", "red", "dots", "teal"),
        ("mug", "orange", "stripes", "purple", "dots", "green"),
        ("bottle", "green", "dots", "red", "stripes", "blue"),
        ("tote", "purple", "checker", "orange", "stripes", "teal"),
    ]
    for idx, (kind, color, pattern, wrong_color, wrong_pattern, extra_color) in enumerate(specs):
        ref_name = f"{kind}_ref.png"
        _compose(kind, PALETTE[color], pattern, False, bg_variant=0).save(SAMPLES / ref_name)
        # Pass: different pose/scale/background/lighting.
        _compose(
            kind,
            PALETTE[color],
            pattern,
            False,
            bg_variant=idx + 1,
            scale=0.86 + 0.04 * idx,
            angle=(-6 + 4 * idx),
            dx=12 - 6 * idx,
            dy=-8 + 5 * idx,
            brightness=0.92 + 0.03 * idx,
            tint=(1.03, 1.0, 0.96) if idx % 2 == 0 else (0.97, 1.0, 1.04),
        ).save(SAMPLES / f"{kind}_pass.png")
        _compose(kind, PALETTE[wrong_color], pattern, False, bg_variant=idx + 1, scale=0.95, angle=3).save(
            SAMPLES / f"{kind}_wrong_color.png"
        )
        _compose(kind, PALETTE[color], wrong_pattern, False, bg_variant=idx + 1, scale=0.95, angle=-3).save(
            SAMPLES / f"{kind}_wrong_pattern.png"
        )
        _compose(kind, PALETTE[color], pattern, True, bg_variant=idx + 1, scale=0.95, angle=2).save(
            SAMPLES / f"{kind}_extra_part.png"
        )
        for variant, expected in [
            ("pass", "pass"),
            ("wrong_color", "flag"),
            ("wrong_pattern", "flag"),
            ("extra_part", "flag"),
        ]:
            pairs.append(
                {
                    "id": f"{kind}_{variant}",
                    "reference": ref_name,
                    "render": f"{kind}_{variant}.png",
                    "expected": expected,
                }
            )
    manifest = {"pairs": pairs}
    (SAMPLES / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(pairs)} pairs to {SAMPLES}")


if __name__ == "__main__":
    main()
