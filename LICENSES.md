# Third-party licenses

The checker itself is MIT-licensed (see `LICENSE`). It depends on:

| Package | Version tested | License | Role |
|---|---|---|---|
| numpy | 2.5.5 | BSD-3-Clause | array math, Lab conversion, histograms |
| scipy | 1.18.1 | BSD-3-Clause | image morphology, filters, connected components |
| Pillow | 13.0.0 | MIT-CMU | image decode/encode, resize, rotation, visualisation |
| pytest (dev only) | 9.2.0 | MIT | offline test runner |

No pretrained weights, models, fonts, or third-party image assets are bundled.
All sample images are generated procedurally by `scripts/make_samples.py` and are
released under the same MIT license as the project.
