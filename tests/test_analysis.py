"""Saved A4a fixture analysis: no models, inference, matching, or datasets."""

from __future__ import annotations

import copy
import hashlib
import io
import json
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
from PIL import Image

from breadboard.analysis import AnalysisError, analyze_evaluation
from breadboard.cli import main


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def obj(identifier, points, confidence=None):
    value = {"id": identifier, "component_class": "resistor", "keypoints_xy": points}
    if confidence is not None:
        value.update(confidence=confidence, class_id=0, bbox_xyxy=None)
    return value


def counts(tp, fp, fn, close):
    p, r = tp / (tp + fp) if tp + fp else 0, tp / (tp + fn) if tp + fn else 0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": p,
        "recall": r,
        "f1": 2 * p * r / (p + r) if p + r else 0,
        "matched_resistors_with_both_endpoints_within_tolerance": close,
        "both_endpoints_within_tolerance_percent": 100 * close / tp if tp else None,
    }


@pytest.fixture
def case(tmp_path, monkeypatch):
    calls = []
    helper = tmp_path / "hartley"
    helper.mkdir()
    (helper / "helpers.py").write_text("# Unit test renderer placeholder\n")

    def draw(image, keypoints):
        calls.append(len(keypoints.xy))
        return image.copy()

    monkeypatch.setattr(
        "breadboard._analysis_report._load_helpers",
        lambda path: SimpleNamespace(draw_keypoints=draw),
    )

    def no_rescoring(*args, **kwargs):
        pytest.fail("Analysis must not invoke inference or scoring")

    monkeypatch.setattr("breadboard.inference.run_inference", no_rescoring)
    monkeypatch.setattr("breadboard.evaluation.evaluate_run", no_rescoring)
    monkeypatch.setattr("breadboard._evaluation_scoring.score_image", no_rescoring)
    monkeypatch.setattr("breadboard._evaluation_scoring.assign_matches", no_rescoring)

    def create(mode="mixed"):
        source = tmp_path / "evaluation"
        source.mkdir()
        archive = tmp_path / "images.zip"
        rows, matches = [], []
        indexes = [] if mode == "empty" else [2] if mode == "perfect" else range(4)
        with ZipFile(archive, "w") as z:
            for i in indexes:
                name, member = f"image{i}.png", f"images/image{i}.png"
                data = io.BytesIO()
                Image.new("RGB", (320, 160), (50 + i, 80, 100)).save(data, "PNG")
                payload = data.getvalue()
                z.writestr(member, payload)
                inference = {
                    "id": str(i),
                    "input_path": "/missing/original/" + name,
                    "input_image_size_wh": [320, 160],
                    "status": "success" if i != 3 else "normalization_rejected",
                    "error": None if i != 3 else "Rejected fixture",
                }
                row = {
                    "image": name,
                    "member": member,
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "scope": "dataset",
                    "status": "evaluated" if i != 3 else "failed_inference",
                    "inference": inference,
                    "error": None if i != 3 else "Rejected fixture",
                    "metrics": None,
                    "ground_truth_count": 1,
                }
                if i != 3:
                    points = [[30, 30], [100, 30]] if i != 1 else [[30, 30], [30, 110]]
                    error = [2, 10, 0][i]
                    predicted = [
                        [x + (error if i == 1 else 0), y + (error if i == 0 else 0)]
                        for x, y in points
                    ]
                    match = {
                        "image": name,
                        "member": member,
                        "inference_image_id": str(i),
                        "prediction": obj("p0", predicted, 0.8),
                        "ground_truth": obj("g0", points),
                        "endpoint_errors_px": [error, error],
                        "max_endpoint_error_px": error,
                        "both_within_tolerance": error <= 8,
                        "endpoint_error_order": "prediction_xy_lexicographic",
                    }
                    matches.append(match)
                    row.update(
                        unmatched_predictions=[],
                        unmatched_ground_truth=[],
                        metrics=counts(1, 0, 0, int(error <= 8)),
                    )
                    if i == 0:
                        row["unmatched_predictions"] = [
                            obj("fp", [[200, 10], [240, 10]], 0.95)
                        ]
                        row["unmatched_ground_truth"] = [
                            obj("fn", [[140, 60], [140, 130]])
                        ]
                        row["metrics"] = counts(1, 1, 1, 1)
                        row["ground_truth_count"] = 2
                rows.append(row)
        totals = {
            k: sum(r["metrics"][k] for r in rows if r["metrics"])
            for k in ("tp", "fp", "fn")
        }
        evaluated = sum(r["status"] == "evaluated" for r in rows)
        report = {
            "schema_version": 1,
            "status": "complete" if mode == "perfect" else "partial",
            "model_id": "fixture-model",
            "dataset_id": "fixture-data",
            "split": "val",
            "checkpoint_sha256": "0" * 64,
            "annotation_sha256": "1" * 64,
            "metrics": counts(
                **totals, close=sum(m["both_within_tolerance"] for m in matches)
            )
            if evaluated
            else None,
            "coverage": {
                "dataset_images": len(rows),
                "evaluated_images": evaluated,
                "unevaluated_images": len(rows) - evaluated,
                "unmatched_run_inputs": 0,
                "source_image_statuses": {
                    "success": evaluated,
                    "normalization_rejected": len(rows) - evaluated,
                },
            },
            "settings": {
                "matching_policy": "gated-max-cardinality-v1",
                "match_px": 32,
                "endpoint_px": 8,
                "confidence": 0.5,
                "dedup_px": 8,
            },
            "dataset_metadata": {
                "input_space": "canonical",
                "image_size_wh": [320, 160],
                "annotation_asset": "annotations",
            },
            "dataset_assets": {
                "images": {"path": str(archive), "sha256": sha(archive)},
                "annotations": {
                    "path": str(tmp_path / "absent-annotations.json"),
                    "sha256": "1" * 64,
                },
            },
            "source_inference": {
                "path": str(tmp_path / "missing-run.json"),
                "sha256": "2" * 64,
                "metadata": {
                    "settings": {"input_space": "canonical", "model_space": "canonical"},
                    "model_metadata": {
                        "input_space": "canonical",
                        "image_size_wh": [320, 160],
                    },
                },
            },
            "outputs": {"per_image": "per_image.json", "matches": "matches.json"},
        }
        c = SimpleNamespace(
            source=source,
            output=tmp_path / "analysis",
            archive=archive,
            report=report,
            rows=rows,
            matches=matches,
            helper=helper,
            calls=calls,
        )
        save(c)
        return c

    return create


def save(c):
    write(c.source / "evaluation.json", c.report)
    write(c.source / "per_image.json", {"schema_version": 1, "images": c.rows})
    write(c.source / "matches.json", {"schema_version": 1, "matches": c.matches})


def analyze(c, **kwargs):
    return analyze_evaluation(c.source, c.output, hartley_dir=c.helper, **kwargs)


def test_failure_classification_ranking_and_reuse(case):
    c = case()
    original = {p.name: p.read_bytes() for p in c.source.iterdir()}
    report = analyze(c)
    assert report["failure_counts"] == {
        "false_positive_detections": 1,
        "missed_resistors": 1,
        "matched_localization_failures": 1,
        "unevaluated_dataset_images": 1,
        "unmatched_run_inputs": 0,
    }
    assert [r["image"] for r in report["ranked_images"]] == [
        "image0.png",
        "image1.png",
        "image2.png",
    ]
    assert [r["kind"] for r in report["ranked_predictions"]] == [
        "false_positive",
        "localization_failure",
        "within_tolerance",
        "within_tolerance",
    ]
    assert report["ranked_predictions"][0]["max_endpoint_error_px"] is None
    assert (
        report["unevaluated_images"][0]["inference"]["status"] == "normalization_rejected"
    )
    assert report["metrics"] == c.report["metrics"]
    assert report["visualization_counts"] == {"generated": 3}
    assert c.calls == [2, 1, 1]
    assert {p.name: p.read_bytes() for p in c.source.iterdir()} == original
    assert len(report["sources"]) == 3


def test_subgroup_denominators(case):
    report = analyze(case(), max_overlays=0)
    groups = report["breakdowns"]
    assert groups["orientation"]["horizontal"]["ground_truth"] == 2
    assert groups["orientation"]["horizontal"]["recall"] == 1
    assert groups["orientation"]["vertical"]["ground_truth"] == 2
    assert groups["orientation"]["vertical"]["recall"] == 0.5
    assert (
        groups["orientation"]["vertical"]["within_tolerance_fraction_of_ground_truth"]
        == 0
    )
    assert "precision" not in groups["orientation"]["vertical"]
    assert groups["unassigned_false_positive_orientation"] == 1
    assert groups["confidence"]["[0.9,1]"]["precision"] == 0
    assert groups["confidence"]["[0.75,0.9)"]["precision"] == 1
    assert groups["confidence"]["[0.75,0.9)"][
        "within_tolerance_fraction_of_matches"
    ] == pytest.approx(2 / 3)
    assert groups["matched_error_magnitude"] == {
        "zero": 1,
        "positive_within_tolerance": 1,
        "exceeds_tolerance": 1,
    }
    assert groups["physical_configuration"]["status"] == "unknown"
    assert groups["physical_configuration"]["groups"]["unknown"]["images"] == 3


@pytest.mark.parametrize("mode", ["empty", "perfect"])
def test_empty_and_perfect_results(case, mode):
    c = case(mode)
    report = analyze(c)
    assert report["failure_counts"]["matched_localization_failures"] == 0
    assert report["failure_counts"]["false_positive_detections"] == 0
    text = (c.output / "report.html").read_text()
    if mode == "empty":
        assert report["metrics"] is None
        assert not report["ranked_predictions"]
        assert "No evaluable images" in text
    else:
        assert report["ranked_predictions"][0]["kind"] == "within_tolerance"
        assert report["ranked_predictions"][0]["max_endpoint_error_px"] == 0
        assert "data:image/png;base64," in text


def test_missing_original_annotations_and_inference_not_required(case):
    c = case()
    report = analyze(c)
    assert report["annotation_asset"]["status"] == "unavailable_saved_endpoints_used"
    assert report["metrics"] == c.report["metrics"]


@pytest.mark.parametrize(
    "failure",
    [
        "missing_archive",
        "changed_archive",
        "wrong_member",
        "wrong_image_hash",
        "input_dimensions",
        "coordinate_space",
    ],
)
def test_unverifiable_images_do_not_get_overlays(case, failure):
    c = case()
    if failure == "missing_archive":
        c.archive.unlink()
    elif failure == "changed_archive":
        c.archive.write_bytes(b"changed")
    elif failure == "wrong_member":
        c.rows[0]["member"] = "missing.png"
        c.matches[0]["member"] = "missing.png"
    elif failure == "wrong_image_hash":
        c.rows[0]["sha256"] = "f" * 64
    elif failure == "input_dimensions":
        c.rows[0]["inference"]["input_image_size_wh"] = [1, 1]
    else:
        c.report["source_inference"]["metadata"]["settings"]["input_space"] = "raw"
    save(c)
    report = analyze(c)
    assert report["metrics"] == c.report["metrics"]
    assert report["ranked_images"][0]["overlay"]["status"] == "unavailable"
    if failure == "coordinate_space":
        assert report["breakdowns"]["orientation"]["unknown"]["ground_truth"] == 4


def test_relocated_archive(case):
    c = case()
    relocated = c.archive.with_name("relocated.zip")
    c.archive.rename(relocated)
    report = analyze(c, images_archive=relocated)
    assert report["visualization_counts"] == {"generated": 3}


@pytest.mark.parametrize(
    "failure", ["missing_truth", "counts", "error", "outcome", "identity"]
)
def test_malformed_or_inconsistent_saved_records_rejected(case, failure):
    c = case()
    if failure == "missing_truth":
        del c.matches[0]["ground_truth"]
    elif failure == "counts":
        c.rows[0]["metrics"]["fp"] = 99
    elif failure == "error":
        c.matches[0]["max_endpoint_error_px"] = 99
    elif failure == "outcome":
        c.matches[0]["both_within_tolerance"] = False
    else:
        c.matches[0]["inference_image_id"] = "wrong"
    save(c)
    with pytest.raises(AnalysisError):
        analyze(c)
    assert not c.output.exists()


def test_missing_matches_file(case):
    c = case()
    (c.source / "matches.json").unlink()
    with pytest.raises(ValueError, match="Cannot read JSON"):
        analyze(c)
    assert not c.output.exists()


def test_max_overlays_and_output_protection(case):
    c = case()
    report = analyze(c, max_overlays=1)
    assert report["visualization_counts"] == {"generated": 1, "not_selected": 2}
    assert report["ranked_images"][0]["image"] == "image0.png"
    original = (c.output / "report.html").read_bytes()
    with pytest.raises(AnalysisError, match="already exists"):
        analyze(c)
    assert (c.output / "report.html").read_bytes() == original


def test_empty_output_directory_protected(case):
    c = case()
    c.output.mkdir()
    with pytest.raises(AnalysisError, match="already exists"):
        analyze(c)


@pytest.mark.parametrize("limit", [-1, 1.5, True])
def test_invalid_overlay_limit(case, limit):
    with pytest.raises(AnalysisError, match="max_overlays"):
        analyze(case(), max_overlays=limit)


def test_report_html_escapes_untrusted_names_and_embeds_images(case):
    c = case()
    c.rows[0]["image"] = c.matches[0]["image"] = "<script>alert(1)</script>"
    save(c)
    analyze(c)
    text = (c.output / "report.html").read_text()
    assert "<script>alert(1)</script>" not in text
    assert "&lt;script&gt;" in text
    assert text.count("src='data:image/png;base64,") == 3
    assert "overlays/image-000001.png" in text
    assert "No inference, matching or evaluation was rerun." in text
    assert "not independent builds" in text
    with Image.open(c.output / "overlays/image-000001.png") as image:
        assert image.size == (320, 232)


def make_audit(c):
    folder = c.source.parent / "audit"
    folder.mkdir()
    write(
        folder / "data-audit.json",
        {
            "hashes": {
                "dataset": c.report["dataset_assets"]["images"]["sha256"],
                "annotations": c.report["annotation_sha256"],
                "checkpoint": c.report["checkpoint_sha256"],
            }
        },
    )
    original, scored = [], []
    for i, row in enumerate(c.rows):
        original.append(
            {"image": row["image"], "sha256": row["sha256"], "brightness": 100.0}
        )
        scored.append(
            {
                "image": row["image"],
                "brightness": 100.0,
                "cluster": i // 2,
                "brightness_group": "darker",
                "region": "middle",
            }
        )
    write(folder / "records.json", original)
    write(folder / "scored-records.json", scored)
    return folder


def test_existing_audit_metadata_is_hash_bound_and_labeled_inferred(case):
    c = case()
    report = analyze(c, audit_dir=make_audit(c), max_overlays=0)
    assert report["capture_metadata"]["status"] == "available"
    physical = report["breakdowns"]["physical_configuration"]
    assert physical["status"] == "inferred"
    assert physical["groups"]["0"]["images"] == 2
    assert physical["groups"]["0"]["tp"] == 2
    assert physical["groups"]["0"]["fn"] == 1
    assert physical["groups"]["1"]["images"] == 1
    assert (
        report["breakdowns"]["capture_conditions"]["brightness_group"]["darker"]["images"]
        == 3
    )


def test_mismatched_or_missing_audit_does_not_invent_groups(case):
    c = case()
    audit = make_audit(c)
    write(audit / "data-audit.json", {"hashes": {"dataset": "bad"}})
    report = analyze(c, audit_dir=audit, max_overlays=0)
    assert report["capture_metadata"]["status"] == "unavailable"
    assert report["capture_metadata"]["images"] == {}
    assert report["breakdowns"]["physical_configuration"]["status"] == "unknown"
    assert list(report["breakdowns"]["physical_configuration"]["groups"]) == ["unknown"]


def test_cli_and_output_protection(case):
    c = case()
    args = [
        "analyze",
        "--evaluation",
        str(c.source),
        "--output",
        str(c.output),
        "--hartley-dir",
        str(c.helper),
        "--max-overlays",
        "1",
    ]
    assert main(args) == 0
    assert (c.output / "analysis.json").exists()
    assert main(args) == 2


def test_unevaluated_run_only_and_postprocess_failures_preserved(case):
    c = case()
    row = copy.deepcopy(c.rows[3])
    row.update(scope="run_only", status="unmatched_run_input", image="absent.png")
    c.rows.append(row)
    c.report["coverage"]["unmatched_run_inputs"] = 1
    c.rows[0]["inference"]["status"] = "postprocessing_error"
    save(c)
    report = analyze(c, max_overlays=0)
    assert report["failure_counts"]["unmatched_run_inputs"] == 1
    assert len(report["unevaluated_images"]) == 2
    assert report["ranked_images"][0]["inference"]["status"] == "postprocessing_error"


def test_threshold_equality_and_recorded_legacy_policy_preserved(case):
    c = case()
    c.report["settings"]["matching_policy"] = "legacy-hungarian-postgate-v1"
    c.matches[0]["endpoint_errors_px"] = [8, 8]
    c.matches[0]["max_endpoint_error_px"] = 8
    c.matches[0]["prediction"]["keypoints_xy"] = [[30, 38], [100, 38]]
    for match in c.matches:
        match["endpoint_error_order"] = "prediction_raw_order"
    save(c)
    report = analyze(c, max_overlays=0)
    assert report["evaluation_settings"] == c.report["settings"]
    prediction = next(
        p
        for p in report["ranked_predictions"]
        if p["image"] == "image0.png" and p["prediction_id"] == "p0"
    )
    assert prediction["kind"] == "within_tolerance"
    assert prediction["max_endpoint_error_px"] == 8


def test_missing_existing_renderer_keeps_analysis(case, monkeypatch):
    c = case()

    def missing(path):
        raise FileNotFoundError("Fixture helper unavailable")

    monkeypatch.setattr("breadboard._analysis_report._load_helpers", missing)
    report = analyze(c)
    assert report["visualization_counts"] == {"unavailable": 3}
    assert report["metrics"] == c.report["metrics"]
    assert "helper unavailable" in report["ranked_images"][0]["overlay"]["reason"]


def test_aggregate_localization_inconsistency_rejected(case):
    c = case()
    c.report["metrics"]["matched_resistors_with_both_endpoints_within_tolerance"] = 99
    save(c)
    with pytest.raises(AnalysisError, match="Aggregate localization"):
        analyze(c)
