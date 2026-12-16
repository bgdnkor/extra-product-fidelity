"""Scoring pipeline: compare a reference product photo with a rendered frame."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .imageops import crop_to_mask, load_rgb, segment_foreground
from .metrics import color_score, pattern_score, shape_score

DEFAULT_WEIGHTS = {"color": 0.34, "pattern": 0.38, "shape": 0.28}


@dataclass
class PairResult:
    pair_id: str
    reference: str
    render: str
    score: float
    verdict: str
    sub_scores: dict[str, float]
    details: dict[str, dict]
    diff_summary: list[str] = field(default_factory=list)
    expected: str | None = None
    correct: bool | None = None


def _diff_summary(color: float, pattern: float, shape: float, details: dict) -> list[str]:
    notes: list[str] = []
    if color < 80:
        shift = details["color"].get("mean_ab_shift", 0.0)
        notes.append(f"dominant colour shifted (Lab a/b delta {shift:.1f})")
    if pattern < 80:
        notes.append("pattern/texture differs from reference")
    if shape < 80:
        maxdev = details["shape"].get("radial_max_deviation", 0.0)
        fill_ratio = details["shape"].get("fill_ratio", 1.0)
        if maxdev > 0.18:
            notes.append(f"silhouette protrusion: added or missing part (radial deviation {maxdev:.2f})")
        elif fill_ratio > 1.12:
            notes.append(f"shape/proportion differs: extra part or larger silhouette (fill x{fill_ratio:.2f})")
        elif fill_ratio < 0.88:
            notes.append(f"shape/proportion differs: missing part or smaller silhouette (fill x{fill_ratio:.2f})")
        else:
            notes.append("shape/proportion differs from reference")
    if not notes:
        notes.append("no significant divergence detected")
    return notes


def compare_pair(
    pair_id: str,
    reference_path,
    render_path,
    threshold: float = 70.0,
    weights: dict[str, float] | None = None,
    expected: str | None = None,
) -> PairResult:
    """Score one reference/render pair."""
    w = dict(DEFAULT_WEIGHTS if weights is None else weights)
    ref_rgb = load_rgb(reference_path)
    ren_rgb = load_rgb(render_path)
    ref_mask, ref_bbox = segment_foreground(ref_rgb)
    ren_mask, ren_bbox = segment_foreground(ren_rgb)
    ref_crop, ref_cm = crop_to_mask(ref_rgb, ref_mask, ref_bbox)
    ren_crop, ren_cm = crop_to_mask(ren_rgb, ren_mask, ren_bbox)

    c_score, c_det = color_score(ref_crop, ref_cm, ren_crop, ren_cm)
    p_score, p_det = pattern_score(ref_crop, ref_cm, ren_crop, ren_cm)
    s_score, s_det = shape_score(ref_cm, ren_cm, ref_bbox, ren_bbox)

    total = w["color"] * c_score + w["pattern"] * p_score + w["shape"] * s_score
    # Protrusion penalty: a silhouette spike (added/missing part) is a strong
    # fidelity failure even when colour and pattern still match.
    maxdev = s_det.get("radial_max_deviation", 0.0)
    if maxdev > 0.18:
        total *= math.exp(-(maxdev - 0.18) / 0.10)
    total = float(np.clip(total, 0.0, 100.0))
    verdict = "pass" if total >= threshold else "flag"
    details = {"color": c_det, "pattern": p_det, "shape": s_det}
    correct = None if expected is None else (verdict == expected)
    return PairResult(
        pair_id=pair_id,
        reference=str(reference_path),
        render=str(render_path),
        score=round(total, 2),
        verdict=verdict,
        sub_scores={"color": round(c_score, 2), "pattern": round(p_score, 2), "shape": round(s_score, 2)},
        details=details,
        diff_summary=_diff_summary(c_score, p_score, s_score, details),
        expected=expected,
        correct=correct,
    )
