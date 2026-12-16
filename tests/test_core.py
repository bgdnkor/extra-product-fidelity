import pytest

from productfidelity.core import DEFAULT_WEIGHTS, compare_pair
from productfidelity.manifest import load_manifest


def test_default_weights_sum_to_one():
    assert sum(DEFAULT_WEIGHTS.values()) == pytest.approx(1.0)


def test_all_sample_pairs_correct(samples_dir):
    pairs = load_manifest(samples_dir / "manifest.json")
    results = [compare_pair(p.pair_id, p.reference, p.render, 70.0, None, p.expected) for p in pairs]
    wrong = [(r.pair_id, r.score, r.verdict, r.expected) for r in results if not r.correct]
    assert wrong == []
    assert sum(r.verdict == "pass" for r in results) == 4
    assert sum(r.verdict == "flag" for r in results) == 12


def test_pass_scores_above_threshold(samples_dir):
    pairs = [p for p in load_manifest(samples_dir / "manifest.json") if p.expected == "pass"]
    for p in pairs:
        r = compare_pair(p.pair_id, p.reference, p.render, 70.0, None, p.expected)
        assert r.verdict == "pass", (p.pair_id, r.score)
        assert r.score > 74


def test_flag_scores_below_threshold(samples_dir):
    pairs = [p for p in load_manifest(samples_dir / "manifest.json") if p.expected == "flag"]
    for p in pairs:
        r = compare_pair(p.pair_id, p.reference, p.render, 70.0, None, p.expected)
        assert r.verdict == "flag", (p.pair_id, r.score)
        assert r.score < 70


def test_threshold_changes_verdict(samples_dir):
    ref = samples_dir / "tote_ref.png"
    ren = samples_dir / "tote_pass.png"
    low = compare_pair("t", ref, ren, threshold=10.0)
    high = compare_pair("t", ref, ren, threshold=99.0)
    assert low.verdict == "pass"
    assert high.verdict == "flag"


def test_weights_override(samples_dir):
    ref = samples_dir / "mug_ref.png"
    ren = samples_dir / "mug_wrong_color.png"
    base = compare_pair("m", ref, ren, threshold=70.0)
    heavy = compare_pair("m", ref, ren, threshold=70.0, weights={"color": 0.9, "pattern": 0.05, "shape": 0.05})
    assert heavy.score < base.score
    assert heavy.verdict == "flag"


def test_diff_summary_explains_failures(samples_dir):
    r = compare_pair(
        "x", samples_dir / "mug_ref.png", samples_dir / "mug_wrong_color.png", threshold=70.0
    )
    text = " ".join(r.diff_summary).lower()
    assert "colour" in text or "color" in text
    assert r.verdict == "flag"


def test_extra_part_summary_mentions_protrusion(samples_dir):
    r = compare_pair(
        "x", samples_dir / "bottle_ref.png", samples_dir / "bottle_extra_part.png", threshold=70.0
    )
    assert any("protrusion" in s for s in r.diff_summary)


def test_missing_file_raises(tmp_path, samples_dir):
    with pytest.raises(Exception):
        compare_pair("x", tmp_path / "nope.png", samples_dir / "mug_ref.png")
