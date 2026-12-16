"""Manifest loading and validation (JSON or CSV)."""
from __future__ import annotations

import csv
import json
import pathlib
from dataclasses import dataclass


class ManifestError(ValueError):
    """Raised when a manifest is malformed or references missing files."""


@dataclass(frozen=True)
class Pair:
    pair_id: str
    reference: pathlib.Path
    render: pathlib.Path
    expected: str | None = None  # optional "pass" / "flag" label for calibration


def _resolve(base: pathlib.Path, value: object, field: str, idx: int) -> pathlib.Path:
    if not isinstance(value, str) or not value.strip():
        raise ManifestError(f"pair #{idx}: field '{field}' must be a non-empty path string")
    p = pathlib.Path(value)
    if not p.is_absolute():
        p = base / p
    if not p.exists():
        raise ManifestError(f"pair #{idx}: {field} file not found: {p}")
    return p


def _parse_expected(value: object, idx: int) -> str | None:
    if value is None or value == "":
        return None
    v = str(value).strip().lower()
    if v in {"pass", "ok", "match", "true", "1"}:
        return "pass"
    if v in {"flag", "fail", "mismatch", "false", "0"}:
        return "flag"
    raise ManifestError(f"pair #{idx}: expected must be 'pass' or 'flag', got {value!r}")


def load_manifest(path: str | pathlib.Path) -> list[Pair]:
    """Load pairs from a JSON or CSV manifest.

    JSON forms accepted:
      - a list of objects: [{"id": "...", "reference": "...", "render": "..."}]
      - an object with a "pairs" list
    CSV columns: id,reference,render[,expected]
    Relative paths resolve against the manifest's directory.
    """
    mp = pathlib.Path(path)
    if not mp.exists():
        raise ManifestError(f"manifest not found: {mp}")
    base = mp.parent
    suffix = mp.suffix.lower()
    rows: list[dict]
    if suffix == ".json":
        try:
            raw = json.loads(mp.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ManifestError(f"invalid JSON manifest: {exc}") from exc
        if isinstance(raw, dict):
            if "pairs" not in raw or not isinstance(raw["pairs"], list):
                raise ManifestError("JSON manifest object must contain a 'pairs' list")
            raw = raw["pairs"]
        if not isinstance(raw, list):
            raise ManifestError("JSON manifest must be a list of pairs or an object with 'pairs'")
        rows = raw
    elif suffix == ".csv":
        with mp.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames or not {"id", "reference", "render"}.issubset(reader.fieldnames):
                raise ManifestError("CSV manifest needs columns: id,reference,render[,expected]")
            rows = list(reader)
    else:
        raise ManifestError(f"unsupported manifest extension: {suffix} (use .json or .csv)")

    if not rows:
        raise ManifestError("manifest contains no pairs")

    pairs: list[Pair] = []
    seen: set[str] = set()
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ManifestError(f"pair #{idx}: expected an object")
        pid = str(row.get("id") or f"pair_{idx:03d}").strip()
        if not pid:
            raise ManifestError(f"pair #{idx}: empty id")
        if pid in seen:
            raise ManifestError(f"duplicate pair id: {pid}")
        seen.add(pid)
        ref = _resolve(base, row.get("reference"), "reference", idx)
        ren = _resolve(base, row.get("render"), "render", idx)
        expected = _parse_expected(row.get("expected"), idx)
        pairs.append(Pair(pid, ref, ren, expected))
    return pairs
