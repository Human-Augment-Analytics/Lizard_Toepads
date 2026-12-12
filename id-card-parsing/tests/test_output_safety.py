"""Rerunning OCR must preserve input files and record identity."""

import json

import pytest

from card_ocr import prepare
from card_ocr.extraction import extract_records
from card_ocr.runner import save_predictions
from card_pipeline import output
from template_builder.template_record import FieldSpec


@pytest.mark.parametrize("target", ["data", "annotations", "template", "unrelated", "link"])
def test_prepare_refuses_to_replace_inputs_or_other_directories(tmp_path, monkeypatch, target):
    data, annotations, template = (tmp_path / name for name in ("data", "annotations", "template"))
    for directory in (data, annotations, template, tmp_path / "unrelated"):
        directory.mkdir()
        (directory / "keep").write_text("original")
    (tmp_path / "link").symlink_to(data, target_is_directory=True)
    (tmp_path / "unrelated" / "manifest.json").write_text("{}")
    monkeypatch.setattr(prepare, "_prepare_run", lambda *a, **k: pytest.fail("Started processing"))
    with pytest.raises((FileExistsError, ValueError)):
        prepare.prepare_run(data, annotations, template / "keep", [], [], tmp_path / target, replace=True)
    assert (tmp_path / target / "keep").read_text() == "original"


def test_prepare_allows_rebuilding_its_own_run(tmp_path, monkeypatch):
    def make_crops(data, annotations, template, fields, ids, staging, **kwargs):
        staging.mkdir()
        manifest = dict(version=2, recipe="recipe", samples=[], images=[], errors=[])
        (staging / "manifest.json").write_text(json.dumps(manifest))
        return manifest

    monkeypatch.setattr(prepare, "_prepare_run", make_crops)
    run = tmp_path / "run"
    args = (tmp_path / "data", tmp_path / "annotations", tmp_path / "form", [], [], run)
    prepare.prepare_run(*args)
    (run / "stale.png").write_bytes(b"old")
    prepare.prepare_run(*args, replace=True)
    assert (run / "manifest.json").is_file()
    assert not (run / "stale.png").exists()


@pytest.mark.parametrize("filename", ["predictions.json", "predictions.csv"])
@pytest.mark.parametrize("pipeline", [True, False])
def test_prediction_writers_never_replace_a_directory(tmp_path, filename, pipeline):
    folder = tmp_path / filename
    folder.mkdir()
    (folder / "keep").write_text("original")
    with pytest.raises(ValueError, match="regular file"):
        if pipeline:
            output.save_predictions({"fields": [], "scans": []}, tmp_path, replace=True)
        else:
            save_predictions({"data": [{"image_id": "0038"}]}, tmp_path / "predictions.json", replace=True)
    assert (folder / "keep").read_text() == "original"


@pytest.mark.parametrize("filename", ["results.csv", "results.CSV", "manifest.json"])
def test_json_cannot_replace_csv_or_input_manifest(tmp_path, filename):
    manifest = tmp_path / "manifest.json"
    manifest.write_text("original")
    with pytest.raises(ValueError):
        save_predictions({"manifest": str(manifest), "data": [{"image_id": "0038"}]},
                         tmp_path / filename, replace=True)
    assert list(tmp_path.iterdir()) == [manifest]
    assert manifest.read_text() == "original"


@pytest.mark.parametrize("name", ["scan_id", "status", "image_id"])
def test_template_cannot_redefine_identity_or_status(name):
    with pytest.raises(ValueError, match="Reserved"):
        FieldSpec(name, (0, 0, 1, 1))


@pytest.mark.parametrize("name", ["scan_id", "status", "date"])
def test_pipeline_csv_cannot_overwrite_metadata_or_derived_date(tmp_path, name):
    payload = dict(fields=[name], extra_columns=["date"], scans=[
        dict(scan_id="0038", status="ok", fields=[dict(name=name, status="ok", text="0238")])])
    with pytest.raises(ValueError, match="duplicate output columns"):
        output.save_predictions(payload, tmp_path)
    assert not list(tmp_path.iterdir())


def test_extraction_preserves_identity_and_allows_unambiguous_date():
    rows = [dict(image_id="0038", field="image_id", status="ok", text="0238")]
    with pytest.raises(ValueError, match="image_id"):
        extract_records(rows, {"fields": {}})
    rows[0]["field"] = "date"
    with pytest.raises(ValueError, match="date"):
        extract_records(rows, {"fields": {}, "date": {"year": "year"}})
    assert extract_records(rows, {"fields": {}}) == [{"image_id": "0038", "date": "0238"}]


def test_pipeline_cannot_replace_scan_folder_even_with_a_prior_run(tmp_path, monkeypatch):
    from card_pipeline.__main__ import main

    data = tmp_path / "data"
    data.mkdir()
    (data / "0038.jpg").write_bytes(b"original")
    previous = dict(version=1, fields=[], scans=[])
    (data / "predictions.json").write_text(json.dumps(previous))
    monkeypatch.setattr("card_pipeline.__main__.run_pipeline", lambda *a, **k: pytest.fail("Started processing"))
    assert main(["run", "--weights", "w.pt", "--data-dir", str(data), "--output", str(data)]) == 1
    assert (data / "0038.jpg").read_bytes() == b"original"


def test_cli_rejects_rule_overwrite_before_loading_model(tmp_path, monkeypatch):
    from card_ocr.__main__ import main

    rules = tmp_path / "rules.json"
    rules.write_text("original")
    monkeypatch.setattr("card_ocr.runner.run_model", lambda *a, **k: pytest.fail("Started processing"))
    assert main(["run", "--manifest", "manifest.json", "--rules", str(rules),
                 "--output", str(rules), "--replace"]) == 1
    assert rules.read_text() == "original"
