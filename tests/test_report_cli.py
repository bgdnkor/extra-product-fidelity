import csv
import json

from productfidelity import __version__
from productfidelity.cli import main
from productfidelity.core import compare_pair
from productfidelity.manifest import load_manifest
from productfidelity.report import calibrate, results_to_dict, write_report
from productfidelity.viz import save_visualisation


def _results(samples_dir):
    pairs = load_manifest(samples_dir / "manifest.json")
    return [compare_pair(p.pair_id, p.reference, p.render, 70.0, None, p.expected) for p in pairs]


def test_results_to_dict_summary(samples_dir):
    payload = results_to_dict(_results(samples_dir), 70.0, {"color": 0.34, "pattern": 0.38, "shape": 0.28})
    s = payload["summary"]
    assert s["total_pairs"] == 16
    assert s["passed"] == 4
    assert s["flagged"] == 12
    assert s["labeled"]["accuracy"] == 1.0
    assert s["labeled"]["false_pass_rate"] == 0.0
    assert s["labeled"]["false_flag_rate"] == 0.0


def test_calibrate_recommends_threshold(samples_dir):
    results = _results(samples_dir)
    cal = calibrate(results, [40, 50, 60, 70, 80, 90])
    assert cal["recommended_threshold"] in [40, 50, 60, 70, 80, 90]
    table = {row["threshold"]: row for row in cal["table"]}
    assert table[70.0]["accuracy"] == 1.0
    assert table[70.0]["false_pass_rate"] == 0.0


def test_write_report(tmp_path, samples_dir):
    payload = results_to_dict(_results(samples_dir), 70.0, {"color": 0.34, "pattern": 0.38, "shape": 0.28})
    out = write_report(payload, tmp_path / "sub" / "report.json")
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["summary"]["total_pairs"] == 16


def test_cli_run_writes_outputs(tmp_path, samples_dir, capsys):
    out = tmp_path / "report.json"
    csv_out = tmp_path / "report.csv"
    viz = tmp_path / "viz"
    rc = main(
        [
            "run",
            "--manifest",
            str(samples_dir / "manifest.json"),
            "--threshold",
            "70",
            "--out",
            str(out),
            "--csv",
            str(csv_out),
            "--viz-dir",
            str(viz),
        ]
    )
    assert rc == 0
    assert out.exists() and csv_out.exists()
    assert len(list(viz.glob("*.png"))) == 16
    rows = list(csv.DictReader(csv_out.open(encoding="utf-8")))
    assert len(rows) == 16
    assert {r["verdict"] for r in rows} == {"pass", "flag"}
    captured = capsys.readouterr().out
    assert "accuracy=1.00" in captured


def test_cli_calibrate(tmp_path, samples_dir, capsys):
    out = tmp_path / "cal.json"
    rc = main(
        [
            "calibrate",
            "--manifest",
            str(samples_dir / "manifest.json"),
            "--thresholds",
            "60,70,80",
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["recommended_threshold"] in (60.0, 70.0, 80.0)
    assert len(data["table"]) == 3


def test_cli_bad_manifest_returns_2(tmp_path, capsys):
    rc = main(["run", "--manifest", str(tmp_path / "missing.json")])
    assert rc == 2
    assert "error:" in capsys.readouterr().err


def test_cli_bad_weights_returns_2(samples_dir, capsys):
    rc = main(["run", "--manifest", str(samples_dir / "manifest.json"), "--weights", "{bad"])
    assert rc == 2
    assert "invalid --weights" in capsys.readouterr().err


def test_visualisation_written(tmp_path, samples_dir):
    r = compare_pair("mug", samples_dir / "mug_ref.png", samples_dir / "mug_wrong_color.png", 70.0)
    out = save_visualisation(r, tmp_path / "viz" / "mug.png")
    assert out.exists()
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_version_string():
    assert __version__ == "1.0.0"
