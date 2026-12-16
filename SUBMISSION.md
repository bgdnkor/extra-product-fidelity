# Product Fidelity Checker — Submission

**Task:** `TSK-8EN8B3BC` — Build a Product Fidelity Checker: Rendered Frame vs Product Photo
**Repository (MIT):** https://github.com/bgdnkor/extra-product-fidelity
**Deliverable:** `product-fidelity.zip` (full source, tests, samples, reports, README, LICENSE, LICENSES.md)
**Offline test output:** `test_output.txt` — **46 passed** (no network, no downloads)

## What is included

```
product-fidelity/
├── productfidelity/
│   ├── cli.py          # run / calibrate CLI, clear errors, exit code 2
│   ├── manifest.py     # JSON/CSV manifest loading + validation
│   ├── imageops.py     # sRGB→Lab, border-model segmentation, crop/resize
│   ├── metrics.py      # colour, pattern, shape + radial protrusion metrics
│   ├── core.py         # weighted score, protrusion penalty, diff summary
│   ├── report.py       # JSON/CSV reports, accuracy/false-pass/false-flag, calibrate
│   ├── viz.py          # annotated reference | render | silhouette-diff PNG
│   └── __main__.py     # python3 -m productfidelity
├── scripts/make_samples.py  # regenerates the 16-pair synthetic sample set
├── samples/            # 16 labeled pairs, manifest.json, report.json/csv,
│                       # calibration.json, viz/*.png
├── tests/              # 46 offline pytest tests
├── README.md           # approach, dependency justification, limits, runtime
├── LICENSES.md         # third-party licenses (numpy/scipy/Pillow/pytest)
├── LICENSE             # MIT
├── requirements.txt    # numpy, scipy, Pillow
└── pyproject.toml
```

## How to run (offline)

```bash
cd product-fidelity
python3 -m pip install -r requirements-dev.txt
python3 -m pytest -q
python3 -m productfidelity run --manifest samples/manifest.json --threshold 70 \
  --out samples/report.json --csv samples/report.csv --viz-dir samples/viz
python3 -m productfidelity calibrate --manifest samples/manifest.json \
  --thresholds 50,55,60,62,64,66,68,70,72,74,76,78,80 --out samples/calibration.json
```

## Results on the bundled sample set

- 16 pairs: 4 products × (`pass`, `wrong_color`, `wrong_pattern`, `extra_part`).
- Default threshold 70: **16/16 correct**, accuracy 1.00, false-pass 0.00,
  false-flag 0.00. Pass scores 75.4–92.6; flag scores 2.0–69.4.
- Calibration: thresholds 70–74 all give 100% accuracy; recommended 74.
- Runtime: ~0.3 s per pair, CPU-only, no network, no pretrained weights.

## Approach summary

Border-model foreground segmentation → CIE Lab colour histogram + median shift
→ pose-aligned pattern descriptors (gradient orientation, LBP, texture energy,
layout, high-pass correlation) → silhouette IoU + radial profile + aspect/fill/Hu
with a radial protrusion penalty for added/missing parts. Weighted score
`0.34 colour + 0.38 pattern + 0.28 shape`, pass if `score >= threshold`.
See `README.md` for plain-language details and honest limitations.
