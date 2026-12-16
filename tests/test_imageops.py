import numpy as np
import pytest

from productfidelity.imageops import crop_to_mask, load_rgb, resize_mask, resize_rgb, segment_foreground, srgb_to_lab


def test_srgb_to_lab_reference_points():
    white = srgb_to_lab(np.ones((1, 1, 3)))
    black = srgb_to_lab(np.zeros((1, 1, 3)))
    assert white[0, 0, 0] == pytest.approx(100.0, abs=0.1)
    assert np.allclose(white[0, 0, 1:], 0.0, atol=0.1)
    assert black[0, 0, 0] == pytest.approx(0.0, abs=0.1)
    red = srgb_to_lab(np.array([[[1.0, 0.0, 0.0]]]))
    assert red[0, 0, 1] > 60  # strongly positive a*


def test_load_rgb_range(samples_dir):
    rgb = load_rgb(samples_dir / "mug_ref.png")
    assert rgb.shape == (512, 512, 3)
    assert rgb.min() >= 0.0 and rgb.max() <= 1.0


def test_segment_solid_background():
    rgb = np.full((120, 160, 3), 0.9)
    rgb[30:90, 50:110] = (0.2, 0.3, 0.7)
    mask, bbox = segment_foreground(rgb)
    assert mask[60, 80]
    assert not mask[5, 5]
    assert bbox.tolist() == [30, 50, 90, 110]
    assert 3590 <= mask.sum() <= 60 * 60


def test_segment_vertical_gradient_background():
    h, w = 140, 180
    top = np.array([0.92, 0.94, 0.96])
    bot = np.array([0.80, 0.84, 0.90])
    t = np.linspace(0, 1, h)[:, None, None]
    rgb = top * (1 - t) + bot * t
    rgb = np.broadcast_to(rgb, (h, w, 3)).copy()
    rgb[40:100, 60:120] = (0.1, 0.5, 0.2)
    mask, bbox = segment_foreground(rgb)
    assert mask[70, 90]
    assert not mask[5, 5]
    assert not mask[135, 175]
    assert bbox.tolist() == [40, 60, 100, 120]


def test_segment_light_pattern_not_split():
    # A light stripe inside a dark product must stay in the mask.
    rgb = np.full((120, 120, 3), 0.95)
    rgb[30:90, 30:90] = (0.1, 0.4, 0.2)
    rgb[30:90, 55:65] = (0.75, 0.85, 0.78)
    mask, _ = segment_foreground(rgb)
    assert mask[60, 60]
    assert mask[60, 35]


def test_segment_blank_image_falls_back_to_centre():
    rgb = np.full((100, 100, 3), 0.5)
    mask, bbox = segment_foreground(rgb)
    assert mask.any()
    assert bbox.tolist() == [20, 20, 80, 80]


def test_crop_and_resize(samples_dir):
    rgb = load_rgb(samples_dir / "mug_ref.png")
    mask, bbox = segment_foreground(rgb)
    crop, cmask = crop_to_mask(rgb, mask, bbox)
    assert crop.shape[:2] == cmask.shape
    assert cmask.any()
    small = resize_rgb(crop, 32)
    smask = resize_mask(cmask, 32)
    assert small.shape == (32, 32, 3)
    assert smask.shape == (32, 32)
    assert 0.0 <= smask.min() <= smask.max() <= 1.0
