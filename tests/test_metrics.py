import numpy as np
import pytest

from productfidelity.imageops import crop_to_mask, load_rgb, segment_foreground
from productfidelity.metrics import color_score, pattern_score, shape_score


def _prep(path):
    rgb = load_rgb(path)
    mask, bbox = segment_foreground(rgb)
    crop, cmask = crop_to_mask(rgb, mask, bbox)
    return crop, cmask, bbox


def test_color_identical_is_100(samples_dir):
    c, m, _ = _prep(samples_dir / "mug_ref.png")
    score, det = color_score(c, m, c, m)
    assert score == pytest.approx(100.0, abs=0.01)
    assert det["mean_ab_shift"] == pytest.approx(0.0, abs=0.01)


def test_color_wrong_color_scores_low(samples_dir):
    rc, rm, _ = _prep(samples_dir / "mug_ref.png")
    nc, nm, _ = _prep(samples_dir / "mug_wrong_color.png")
    score, _ = color_score(rc, rm, nc, nm)
    assert score < 40


def test_color_pass_tolerates_lighting(samples_dir):
    rc, rm, _ = _prep(samples_dir / "mug_ref.png")
    nc, nm, _ = _prep(samples_dir / "mug_pass.png")
    score, _ = color_score(rc, rm, nc, nm)
    assert score > 60


def test_pattern_identical_is_100(samples_dir):
    c, m, _ = _prep(samples_dir / "bottle_ref.png")
    score, _ = pattern_score(c, m, c, m)
    assert score == pytest.approx(100.0, abs=0.01)


def test_pattern_wrong_pattern_scores_low(samples_dir):
    rc, rm, _ = _prep(samples_dir / "bottle_ref.png")
    nc, nm, _ = _prep(samples_dir / "bottle_wrong_pattern.png")
    score, _ = pattern_score(rc, rm, nc, nm)
    assert score < 70


def test_pattern_solid_vs_dots(samples_dir):
    rc, rm, _ = _prep(samples_dir / "earbuds_ref.png")
    nc, nm, _ = _prep(samples_dir / "earbuds_wrong_pattern.png")
    score, _ = pattern_score(rc, rm, nc, nm)
    assert score < 30


def test_shape_identical_is_100(samples_dir):
    _, m, b = _prep(samples_dir / "tote_ref.png")
    score, det = shape_score(m, m, b, b)
    assert score == pytest.approx(100.0, abs=0.01)
    assert det["best_silhouette_iou"] == pytest.approx(1.0, abs=0.001)


def test_shape_pass_pose_is_high(samples_dir):
    _, rm, rb = _prep(samples_dir / "tote_ref.png")
    _, nm, nb = _prep(samples_dir / "tote_pass.png")
    score, _ = shape_score(rm, nm, rb, nb)
    assert score > 80


def test_shape_extra_part_has_protrusion(samples_dir):
    _, rm, rb = _prep(samples_dir / "bottle_ref.png")
    _, nm, nb = _prep(samples_dir / "bottle_extra_part.png")
    score, det = shape_score(rm, nm, rb, nb)
    assert det["radial_max_deviation"] > 0.18
    assert score < 70


def test_shape_wrong_color_same_shape(samples_dir):
    _, rm, rb = _prep(samples_dir / "mug_ref.png")
    _, nm, nb = _prep(samples_dir / "mug_wrong_color.png")
    score, _ = shape_score(rm, nm, rb, nb)
    assert score > 85
