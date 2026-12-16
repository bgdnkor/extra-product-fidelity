# Product Fidelity Checker — Rendered Frame vs Product Photo

Offline, CPU-only Python tool that compares a rendered product frame against a
reference product photo and returns a 0–100 fidelity score, a `pass`/`flag`
verdict, per-dimension sub-scores, a plain-language difference summary, and an
optional annotated side-by-side PNG.

No neural networks, no pretrained weights, no paid APIs, no credentials, no
network access at runtime. Python 3.11+.

## Quick start

```bash
python3 -m pip install -r requirements-dev.txt   # numpy, scipy, Pillow, pytest
python3 -m pytest -q                             # 46 offline tests
python3 -m productfidelity run \
  --manifest samples/manifest.json \
  --threshold 70 \
  --out samples/report.json \
  --csv samples/report.csv \
  --viz-dir samples/viz
python3 -m productfidelity calibrate \
  --manifest samples/manifest.json \
  --thresholds 50,55,60,62,64,66,68,70,72,74,76,78,80 \
  --out samples/calibration.json
```

`python3 -m productfidelity --version` prints `1.0.0`. The package can also be
installed with `pip install -e .` to expose the `productfidelity` command.

### Manifest format

JSON (object with `pairs` list, or a bare list):

```json
{
  "pairs": [
    {"id": "mug_pass", "reference": "mug_ref.png", "render": "mug_pass.png", "expected": "pass"},
    {"id": "mug_wrong_color", "reference": "mug_ref.png", "render": "mug_wrong_color.png", "expected": "flag"}
  ]
}
```

CSV columns: `id,reference,render[,expected]`. Relative paths resolve against the
manifest directory. `expected` is optional (`pass`/`flag`, plus common aliases);
when present, reports include accuracy, false-pass rate, false-flag rate and a
confusion matrix. Malformed manifests or missing files produce a clear `error:`
message and exit code `2`.

## How it works (plain language)

1. **Foreground segmentation** (`imageops.py`). The backdrop is modelled from
   the image border: per-row medians from the left/right strips and per-column
   medians from the top/bottom strips, taking the smaller Lab distance. This
   handles solid, vertical-gradient and horizontal-gradient studio backdrops.
   The threshold comes from the 99th-percentile residual on the border ring, so
   a light pattern inside a product is not split off as background. The mask is
   cleaned with closing/opening, the main connected component (plus secondary
   components ≥15% of it) is kept, and holes are filled. Both images are cropped
   to the product bounding box.

2. **Colour score** (`metrics.py`). Converts the masked product pixels to CIE
   Lab. Compares the a*/b* chromaticity distribution (smoothed 2-D histogram
   intersection, 45%), median a*/b* shift (45%, tolerant to small lighting/tint
   changes), and median lightness ratio (10%, tolerant to global exposure).
   Catches wrong product colour while ignoring moderate studio lighting changes.

3. **Pattern score** (`metrics.py`). Searches small pose rotations (±12° in 2°
   steps) and compares: gradient-orientation histogram (35%), 8-neighbour LBP
   histogram (25%), local texture energy (10%), coarse spatial colour layout
   (5%), and high-pass texture correlation with a phase-invariant magnitude term
   (25%). Catches wrong pattern (solid vs dots/stripes/checker) and added parts
   that introduce new internal edges.

4. **Shape score** (`metrics.py`). Pads each cropped mask to a square (preserving
   aspect), resizes to 64×64, and searches flips, ±12° rotations and ±3 px
   shifts for the best silhouette IoU. Also compares a 120-bin radial silhouette
   profile (rotation/scale invariant, smoothed to tolerate sub-bin rotation),
   bounding-box aspect ratio, fill ratio, and Hu moments. Returns the maximum
   radial deviation, which detects added/missing parts that protrude from the
   silhouette.

5. **Combined score** (`core.py`). Default weights:
   `0.34 * colour + 0.38 * pattern + 0.28 * shape`. If the radial silhouette
   deviation exceeds `0.18`, the total is multiplied by
   `exp(-(deviation - 0.18) / 0.10)` — a silhouette spike (added or missing
   part) is a strong fidelity failure even when colour and pattern still match.
   `score >= threshold` → `pass`, otherwise `flag`. Default threshold: `70`.

6. **Outputs** (`report.py`, `viz.py`, `cli.py`). JSON report with summary,
   per-pair scores, sub-scores, raw details and diff summary; CSV report;
   annotated PNG with reference / render / silhouette-diff panels (red =
   reference-only, green = render-only, grey = overlap).

## Sample set and measured results

`samples/` contains 16 procedurally generated pairs (4 products × 4 variants):
`pass` (different pose, scale, background gradient and lighting tint),
`wrong_color`, `wrong_pattern`, and `extra_part`. All artwork is drawn by
`scripts/make_samples.py`; no third-party assets are used.

At threshold `70` the default configuration scores **16/16 correct**
(accuracy 1.00, false-pass 0.00, false-flag 0.00):

| Variant | Scores (4 products) | Verdict |
|---|---|---|
| `pass` | 86.8, 89.7, 92.6, 75.4 | pass |
| `wrong_color` | 67.5, 67.4, 44.0, 58.2 | flag |
| `wrong_pattern` | 59.1, 62.7, 69.4, 66.5 | flag |
| `extra_part` | 10.8, 39.9, 2.0, 40.5 | flag |

`calibrate` sweeps thresholds and reports accuracy / false-pass / false-flag.
On this synthetic set every threshold from 70 to 74 gives 100% accuracy; the
tool recommends the highest zero-false-pass threshold (74). The default `70`
leaves a wider margin on the pass side; use `calibrate` on your own labeled
pairs before production use.

Runtime: about 0.3 s per pair on one CPU core (16 pairs in ~5 s including
process startup). Peak memory is small (images are resized to ≤128 px for
feature extraction).

## Dependencies and why

- **numpy** — array math, sRGB→Lab conversion, histograms, correlations.
- **scipy** — morphology, Gaussian/uniform filters, connected components,
  Sobel gradients. Hand-rolling these would be slower and more error-prone.
- **Pillow** — image decode/encode, resize, rotation, PNG visualisation.
- **pytest** (dev only) — offline test runner.

No OpenCV, scikit-image, PyTorch, TensorFlow, or model downloads are required.
See `LICENSES.md` for licenses.

## Honest limitations

- **Synthetic sample set.** The 16 bundled pairs are clean, procedurally drawn
  images with plain/gradient studio backdrops. They demonstrate the pipeline and
  give a reproducible regression suite, not a benchmark on real product photos.
- **Segmentation assumes a contrasting, fairly clean backdrop.** Busy scenes,
  strong shadows, transparent/reflective products, or a product colour close to
  the background can leak into or out of the mask. There is no learned
  saliency/segmentation model.
- **2-D appearance only.** No 3-D geometry, material/BRDF reasoning, or
  occlusion handling. A different object with the same silhouette, colour and
  pattern can pass.
- **Visible logo/text is treated as high-frequency pattern.** LBP, gradient
  orientation and high-pass correlation catch added/removed/changed marks, but
  there is no OCR or logo detector. Small text edits, font swaps, or a logo
  moved within the same texture may be missed; verify branding manually.
- **Tiny products in frame.** The image is resized to ≤128 px for features, so
  a product occupying only a small fraction of the frame loses fine detail
  (thin stripes, small text, tiny protrusions). Crop to the product first when
  it is small.
- **Heavy occlusion.** If a hand, prop, or overlay covers a large part of the
  product, the visible mask shrinks and both shape and pattern scores drop;
  the tool will usually flag (safe) but cannot tell occlusion from a missing
  part. A human should confirm.
- **Reflective/transparent materials.** Specular highlights and see-through
  glass/plastic change the apparent colour and texture and can create
  background bleed in the mask. Treat flags on such products as “needs review”.
- **When a human must still decide.** Use the score as a triage signal: a
  borderline score (within ~5 points of the threshold), a flag on a reflective,
  transparent, heavily occluded or tiny product, or any branding/legal claim
  should be checked by a person before publishing.
- **Pose tolerance is bounded.** Rotation search is ±12° in 2° steps; larger
  rotations, strong perspective changes, or heavy cropping are not aligned and
  will lower the shape score. Flips are allowed in shape matching, so a mirrored
  product may pass shape (pattern/colour still apply).
- **Pattern phase.** High-frequency patterns (checker/stripes) are compared
  with a phase-invariant magnitude term; a phase shift alone is tolerated, but
  a pattern with the same orientation/energy yet different fine structure may
  score higher than expected.
- **Added parts inside the silhouette.** A same-colour part added entirely
  inside the outline (no protrusion, no new edges) is nearly invisible to this
  method; the bundled `extra_part` variants protrude or add edges.
- **Threshold is data-dependent.** `70` is calibrated on the bundled synthetic
  set. Re-run `calibrate` on representative labeled pairs before relying on the
  verdict in a new domain.
- **Colour management.** Images are treated as sRGB; embedded ICC profiles,
  wide-gamut inputs and alpha channels are ignored (converted to RGB).

## Repository layout

```
productfidelity/        # package: manifest, imageops, metrics, core, report, viz, cli
scripts/make_samples.py # regenerates samples/ deterministically
samples/                # 16 pairs, manifest.json, report.json/csv, calibration.json, viz/
tests/                  # 46 offline pytest tests
README.md, SUBMISSION.md, LICENSE, LICENSES.md
pyproject.toml, requirements.txt, requirements-dev.txt, pytest.ini
```
