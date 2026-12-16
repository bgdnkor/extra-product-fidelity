"""Report serialisation and calibration helpers."""
from __future__ import annotations

import json
import pathlib


def results_to_dict(results, threshold: float, weights: dict) -> dict:
    items = []
    for r in results:
        items.append(
            {
                "id": r.pair_id,
                "reference": r.reference,
                "render": r.render,
                "score": r.score,
                "verdict": r.verdict,
                "sub_scores": r.sub_scores,
                "details": r.details,
                "diff_summary": r.diff_summary,
                "expected": r.expected,
                "correct": r.correct,
            }
        )
    flagged = sum(1 for r in results if r.verdict == "flag")
    labeled = [r for r in results if r.expected is not None]
    summary = {
        "total_pairs": len(results),
        "passed": len(results) - flagged,
        "flagged": flagged,
        "threshold": threshold,
        "weights": weights,
    }
    if labeled:
        tp = sum(1 for r in labeled if r.expected == "flag" and r.verdict == "flag")
        fn = sum(1 for r in labeled if r.expected == "flag" and r.verdict == "pass")
        tn = sum(1 for r in labeled if r.expected == "pass" and r.verdict == "pass")
        fp = sum(1 for r in labeled if r.expected == "pass" and r.verdict == "flag")
        summary["labeled"] = {
            "count": len(labeled),
            "accuracy": round((tp + tn) / len(labeled), 4),
            "false_pass_rate": round(fn / max(1, tp + fn), 4),
            "false_flag_rate": round(fp / max(1, tn + fp), 4),
            "confusion": {"tp": tp, "fn": fn, "tn": tn, "fp": fp},
        }
    return {"summary": summary, "pairs": items}


def write_report(payload: dict, out_path: str | pathlib.Path) -> pathlib.Path:
    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def calibrate(results, thresholds) -> dict:
    """Evaluate accuracy / false-pass / false-flag at several thresholds."""
    labeled = [r for r in results if r.expected is not None]
    table = []
    for thr in thresholds:
        tp = fn = tn = fp = 0
        for r in labeled:
            verdict = "pass" if r.score >= thr else "flag"
            if r.expected == "flag":
                tp += verdict == "flag"
                fn += verdict == "pass"
            else:
                tn += verdict == "pass"
                fp += verdict == "flag"
        acc = (tp + tn) / len(labeled) if labeled else 0.0
        table.append(
            {
                "threshold": thr,
                "accuracy": round(acc, 4),
                "false_pass_rate": round(fn / max(1, tp + fn), 4),
                "false_flag_rate": round(fp / max(1, tn + fp), 4),
                "confusion": {"tp": tp, "fn": fn, "tn": tn, "fp": fp},
            }
        )
    # Recommend the threshold with the lowest false-pass rate, then highest accuracy.
    best = sorted(table, key=lambda t: (t["false_pass_rate"], -t["accuracy"], -t["threshold"]))[0]
    return {"recommended_threshold": best["threshold"], "table": table}
