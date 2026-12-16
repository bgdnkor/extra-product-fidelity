import json

import pytest

from productfidelity.manifest import ManifestError, load_manifest


def test_load_json_manifest(samples_dir):
    pairs = load_manifest(samples_dir / "manifest.json")
    assert len(pairs) == 16
    assert {p.expected for p in pairs} == {"pass", "flag"}
    assert all(p.reference.exists() and p.render.exists() for p in pairs)


def test_load_csv_manifest(tmp_path, samples_dir):
    csv_path = tmp_path / "pairs.csv"
    csv_path.write_text(
        "id,reference,render,expected\n"
        f"a,{samples_dir / 'mug_ref.png'},{samples_dir / 'mug_pass.png'},pass\n"
        f"b,{samples_dir / 'mug_ref.png'},{samples_dir / 'mug_wrong_color.png'},flag\n",
        encoding="utf-8",
    )
    pairs = load_manifest(csv_path)
    assert [p.pair_id for p in pairs] == ["a", "b"]
    assert [p.expected for p in pairs] == ["pass", "flag"]


def test_json_list_form_and_relative_paths(tmp_path, samples_dir):
    (tmp_path / "ref.png").write_bytes((samples_dir / "mug_ref.png").read_bytes())
    (tmp_path / "ren.png").write_bytes((samples_dir / "mug_pass.png").read_bytes())
    mp = tmp_path / "m.json"
    mp.write_text(json.dumps([{"id": "x", "reference": "ref.png", "render": "ren.png"}]), encoding="utf-8")
    pairs = load_manifest(mp)
    assert pairs[0].pair_id == "x"
    assert pairs[0].reference == tmp_path / "ref.png"
    assert pairs[0].expected is None


def test_missing_manifest(tmp_path):
    with pytest.raises(ManifestError, match="not found"):
        load_manifest(tmp_path / "nope.json")


def test_missing_image_file(tmp_path):
    mp = tmp_path / "m.json"
    mp.write_text(json.dumps([{"id": "x", "reference": "a.png", "render": "b.png"}]), encoding="utf-8")
    with pytest.raises(ManifestError, match="file not found"):
        load_manifest(mp)


def test_duplicate_id(tmp_path, samples_dir):
    ref = str(samples_dir / "mug_ref.png")
    ren = str(samples_dir / "mug_pass.png")
    mp = tmp_path / "m.json"
    mp.write_text(
        json.dumps([{"id": "dup", "reference": ref, "render": ren}, {"id": "dup", "reference": ref, "render": ren}]),
        encoding="utf-8",
    )
    with pytest.raises(ManifestError, match="duplicate"):
        load_manifest(mp)


def test_bad_expected_value(tmp_path, samples_dir):
    mp = tmp_path / "m.json"
    mp.write_text(
        json.dumps(
            [
                {
                    "id": "x",
                    "reference": str(samples_dir / "mug_ref.png"),
                    "render": str(samples_dir / "mug_pass.png"),
                    "expected": "maybe",
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ManifestError, match="expected"):
        load_manifest(mp)


def test_unsupported_extension(tmp_path):
    mp = tmp_path / "m.txt"
    mp.write_text("x", encoding="utf-8")
    with pytest.raises(ManifestError, match="unsupported"):
        load_manifest(mp)
