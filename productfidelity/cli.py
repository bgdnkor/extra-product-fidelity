"""Command-line interface for the Product Fidelity Checker."""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys

from . import __version__
from .core import DEFAULT_WEIGHTS, compare_pair
from .manifest import ManifestError, load_manifest
from .report import calibrate, results_to_dict, write_report
from .viz import save_visualisation


def _cmd_run(args: argparse.Namespace) -> int:
    try:
        pairs = load_manifest(args.manifest)
    except ManifestError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    weights = dict(DEFAULT_WEIGHTS)
    if args.weights:
        try:
            custom = json.loads(args.weights)
            weights.update({k: float(v) for k, v in custom.items() if k in weights})
        except Exception as exc:
            print(f"error: invalid --weights JSON: {exc}", file=sys.stderr)
            return 2
    results = []
    for p in pairs:
        try:
            res = compare_pair(p.pair_id, p.reference, p.render, args.threshold, weights, p.expected)
        except Exception as exc:
            print(f"error: failed on pair {p.pair_id}: {exc}", file=sys.stderr)
            return 2
        results.append(res)
        print(
            f"{res.pair_id:24s} score={res.score:6.2f} {res.verdict:4s} "
            f"[color={res.sub_scores['color']:.1f} pattern={res.sub_scores['pattern']:.1f} "
            f"shape={res.sub_scores['shape']:.1f}]"
        )
        if args.viz_dir:
            save_visualisation(res, pathlib.Path(args.viz_dir) / f"{res.pair_id}.png")

    payload = results_to_dict(results, args.threshold, weights)
    if args.out:
        write_report(payload, args.out)
    if args.csv:
        out = pathlib.Path(args.csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "score", "verdict", "color", "pattern", "shape", "diff_summary"])
            for r in results:
                w.writerow(
                    [
                        r.pair_id,
                        r.score,
                        r.verdict,
                        r.sub_scores["color"],
                        r.sub_scores["pattern"],
                        r.sub_scores["shape"],
                        "; ".join(r.diff_summary),
                    ]
                )
    s = payload["summary"]
    print(f"\n{ s['passed'] }/{s['total_pairs']} passed, {s['flagged']} flagged at threshold {s['threshold']}")
    if "labeled" in s:
        lab = s["labeled"]
        print(
            f"labeled: accuracy={lab['accuracy']:.2f} false_pass={lab['false_pass_rate']:.2f} "
            f"false_flag={lab['false_flag_rate']:.2f}"
        )
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    try:
        pairs = load_manifest(args.manifest)
    except ManifestError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not any(p.expected for p in pairs):
        print("error: manifest has no 'expected' labels to calibrate against", file=sys.stderr)
        return 2
    results = [compare_pair(p.pair_id, p.reference, p.render, 0.0, None, p.expected) for p in pairs]
    thresholds = [float(t) for t in args.thresholds.split(",")]
    cal = calibrate(results, thresholds)
    print(json.dumps(cal, indent=2))
    if args.out:
        write_report(cal, args.out)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="productfidelity", description="Offline product fidelity checker")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="score all pairs in a manifest")
    run.add_argument("--manifest", required=True)
    run.add_argument("--threshold", type=float, default=70.0)
    run.add_argument("--weights", help='JSON overrides, e.g. \'{"color":0.4,"pattern":0.3,"shape":0.3}\'')
    run.add_argument("--out", help="JSON report path")
    run.add_argument("--csv", help="CSV report path")
    run.add_argument("--viz-dir", help="directory for annotated difference PNGs")
    run.set_defaults(func=_cmd_run)

    cal = sub.add_parser("calibrate", help="evaluate thresholds on a labeled manifest")
    cal.add_argument("--manifest", required=True)
    cal.add_argument("--thresholds", default="40,50,55,60,65,70,75,80,85")
    cal.add_argument("--out", help="JSON calibration output")
    cal.set_defaults(func=_cmd_calibrate)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
