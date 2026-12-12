"""Atomic JSON and flat CSV output for a pipeline run."""

from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path

from card_ocr.outputs import check_prediction_files

PREDICTIONS_JSON = "predictions.json"
PREDICTIONS_CSV = "predictions.csv"


def ensure_writable(output_dir: Path, *, replace: bool) -> None:
    """Fail before any work if predictions exist and replacement was not requested."""
    check_prediction_files(Path(output_dir) / PREDICTIONS_JSON, replace=replace)


def _cell(scan: dict, name: str):
    """Return a typed value, filtered text, or a checkbox result for the CSV."""
    values = scan.get("values") or {}
    if name in values:
        return values[name]
    for field in scan.get("fields", []):
        if field["name"] == name and field.get("status") == "ok":
            if field.get("crop_type") == "checkbox":
                checked = field.get("checked")
                return "uncertain" if checked is None else str(checked).lower()
            return field.get("text")
    return None


def _rows(payload: dict) -> tuple[list[str], list[dict]]:
    columns = ["scan_id", "status", *payload["fields"], *payload.get("extra_columns", [])]
    if len(columns) != len(set(columns)):
        raise ValueError("Prediction field names must not duplicate output columns")
    rows = []
    for scan in payload["scans"]:
        row = {"scan_id": scan["scan_id"], "status": scan["status"]}
        for name in [*payload["fields"], *payload.get("extra_columns", [])]:
            value = _cell(scan, name)
            row[name] = "" if value is None else value
        rows.append(row)
    return columns, rows


def save_predictions(payload: dict, output_dir: Path, *, replace: bool = False) -> None:
    """Write predictions.json and predictions.csv together, or neither.

    Both files are staged beside the destination and swapped in; if the swap
    fails midway the previous files are restored.
    """
    output_dir = Path(output_dir)
    ensure_writable(output_dir, replace=replace)
    columns, rows = _rows(payload)
    output_dir.mkdir(parents=True, exist_ok=True)
    targets = [(output_dir / PREDICTIONS_JSON), (output_dir / PREDICTIONS_CSV)]
    with tempfile.TemporaryDirectory(prefix=".predictions-", dir=output_dir) as temporary:
        staging = Path(temporary)
        (staging / "new.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        with (staging / "new.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        sources = [staging / "new.json", staging / "new.csv"]
        backups, published = [], []
        try:
            for target, source in zip(targets, sources):
                if target.exists():
                    backup = staging / ("old" + target.suffix)
                    target.rename(backup)
                    backups.append((target, backup))
                source.rename(target)
                published.append(target)
        except OSError:
            for target in published:
                target.unlink(missing_ok=True)
            for target, backup in backups:
                backup.rename(target)
            raise
