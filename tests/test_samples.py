import json

from productfidelity.imageops import load_rgb


def test_sample_manifest_complete(samples_dir):
    data = json.loads((samples_dir / "manifest.json").read_text(encoding="utf-8"))
    pairs = data["pairs"]
    assert len(pairs) == 16
    ids = [p["id"] for p in pairs]
    assert len(set(ids)) == len(ids)
    for p in pairs:
        assert (samples_dir / p["reference"]).exists()
        assert (samples_dir / p["render"]).exists()
        assert p["expected"] in {"pass", "flag"}


def test_sample_labels_cover_all_variants(samples_dir):
    data = json.loads((samples_dir / "manifest.json").read_text(encoding="utf-8"))
    labels = {p["id"]: p["expected"] for p in data["pairs"]}
    for kind in ("earbuds", "mug", "bottle", "tote"):
        assert labels[f"{kind}_pass"] == "pass"
        assert labels[f"{kind}_wrong_color"] == "flag"
        assert labels[f"{kind}_wrong_pattern"] == "flag"
        assert labels[f"{kind}_extra_part"] == "flag"


def test_sample_images_are_valid_png(samples_dir):
    for name in ("mug_ref.png", "mug_pass.png", "bottle_extra_part.png"):
        rgb = load_rgb(samples_dir / name)
        assert rgb.shape == (512, 512, 3)
        assert rgb.std() > 0.01
