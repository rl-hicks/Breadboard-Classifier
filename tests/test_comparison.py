"""Synthetic saved-run metadata tests; never run inference/evaluation/analysis."""

from __future__ import annotations

import copy
import hashlib
import json

import numpy as np
import pytest

from breadboard.cli import main
from breadboard.comparison import ComparisonError, compare_evaluations
from breadboard.registry import DEFAULT_MANIFEST
from breadboard.runs import discover_runs


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(tp, fp, fn, errors, close):
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    stats = (
        {
            "mean_px": round(float(np.mean(errors)), 3),
            "median_px": round(float(np.median(errors)), 3),
            "p90_px": round(float(np.percentile(errors, 90)), 3),
            "max_px": round(float(max(errors)), 3),
        }
        if errors
        else dict.fromkeys(("mean_px", "median_px", "p90_px", "max_px"))
    )
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0,
        "endpoint_error": stats,
        "matched_resistors_with_both_endpoints_within_tolerance": close,
        "both_endpoints_within_tolerance_percent": 100 * close / tp if tp else None,
    }


@pytest.fixture
def factory(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("A5 must only consume saved results")

    monkeypatch.setattr("breadboard.inference.run_inference", forbidden)
    monkeypatch.setattr("breadboard.evaluation.evaluate_run", forbidden)
    monkeypatch.setattr("breadboard.analysis.analyze_evaluation", forbidden)
    monkeypatch.setattr("breadboard._evaluation_scoring.score_image", forbidden)
    monkeypatch.setattr("breadboard.registry.Registry.get_model", forbidden)

    def create(name, improved=False, partial=False):
        root = tmp_path / name
        manifest = json.loads(DEFAULT_MANIFEST.read_text())
        model, dataset = manifest["models"][0], manifest["datasets"][0]
        dataset.update(image_count=2, splits={"val": 2}, annotation_counts={"val": 2})
        dataset["grouping"]["count"] = None
        rows, matches = [], []
        source = {
            "schema_version": 1,
            "status": "complete",
            "model_id": model["id"],
            "architecture": model["architecture"],
            "model_metadata": model,
            "checkpoint": {
                "path": "/unavailable/checkpoint.pth",
                "sha256": model["assets"]["checkpoint"]["sha256"],
            },
            "settings": {
                "input_space": "canonical",
                "model_space": "canonical",
                "confidence": 0.5,
                "resolution_hw": [696, 696],
                "device": "cpu",
            },
            "images": [],
        }
        for i in range(2):
            image, member = f"image{i}.png", f"dataset/images/val/image{i}.png"
            digest = hashlib.sha256(image.encode()).hexdigest()
            record = {
                "id": str(i),
                "input_path": f"/gone/{image}",
                "input_sha256": digest,
                "input_image_size_wh": [1024, 340],
                "status": "success",
                "outputs": {"raw": f"images/{i}/raw.json"},
                "error": None,
            }
            source["images"].append(record)
            truth = {
                "id": "g0",
                "component_class": "resistor",
                "keypoints_xy": [[30, 30], [100, 30]],
            }
            prediction = {
                "id": "p0",
                "component_class": "resistor",
                "class_id": 0,
                "confidence": 0.9,
                "bbox_xyxy": None,
                "keypoints_xy": [[30, 32], [100, 32]],
            }
            is_match = i == 0 or improved
            error = 1 if improved and i == 0 else 10 if improved else 2
            close = int(error <= 8)
            row = {
                "scope": "dataset",
                "image": image,
                "member": member,
                "sha256": digest,
                "status": "evaluated",
                "error": None,
                "inference": record,
                "ground_truth_count": 1,
                "unmatched_predictions": [],
                "unmatched_ground_truth": [],
                "metrics": None,
                "raw_predictions": {"path": "/gone/raw.json", "sha256": str(i) * 64},
            }
            if partial and i == 1:
                row.update(status="failed_inference", error="Fixture inference failure")
                record.update(status="inference_error", error="Fixture inference failure")
            elif is_match:
                prediction["keypoints_xy"] = [[30, 30 + error], [100, 30 + error]]
                matches.append(
                    {
                        "image": image,
                        "member": member,
                        "inference_image_id": str(i),
                        "endpoint_error_order": "prediction_xy_lexicographic",
                        "prediction": prediction,
                        "ground_truth": truth,
                        "endpoint_errors_px": [error, error],
                        "max_endpoint_error_px": error,
                        "both_within_tolerance": bool(close),
                    }
                )
                row["metrics"] = metrics(1, 0, 0, [error, error], close)
            else:
                prediction["keypoints_xy"] = [[300, 100], [400, 100]]
                row.update(
                    unmatched_predictions=[prediction],
                    unmatched_ground_truth=[truth],
                    metrics=metrics(0, 1, 1, [], 0),
                )
            rows.append(row)
        total = {
            key: sum(r["metrics"][key] for r in rows if r["metrics"])
            for key in ("tp", "fp", "fn")
        }
        source["status"] = "partial_failure" if partial else "complete"
        all_errors = [e for m in matches for e in m["endpoint_errors_px"]]
        report = {
            "schema_version": 1,
            "status": "partial" if partial else "complete",
            "model_id": model["id"],
            "dataset_id": dataset["id"],
            "split": "val",
            "checkpoint_sha256": source["checkpoint"]["sha256"],
            "annotation_sha256": dataset["assets"][dataset["annotation_asset"]]["sha256"],
            "dataset_metadata": dataset,
            "dataset_assets": {
                key: {
                    "path": "/unavailable/" + asset["filename"],
                    "sha256": asset["sha256"],
                }
                for key, asset in dataset["assets"].items()
            },
            "source_inference": {
                "path": str(root / "original/run.json"),
                "sha256": hashlib.sha256((name + "-source").encode()).hexdigest(),
                "metadata": {k: v for k, v in source.items() if k != "images"},
            },
            "settings": {
                "confidence": 0.5,
                "match_px": 32,
                "endpoint_px": 8,
                "dedup_px": 8,
                "matching_policy": "gated-max-cardinality-v1",
                "endpoint_order_policy": "lexicographic-then-minimum-sum-unordered-v1",
                "deduplication_policy": "lexicographic-legacy-confidence-first-both-strictly-below-v1",
            },
            "scoring_source": {
                "path": "/unavailable/evaluate_resistors.py",
                "sha256": "b" * 64,
            },
            "implementation_sources": {
                "evaluation.py": "c" * 64,
                "_evaluation_scoring.py": "d" * 64,
            },
            "metrics": metrics(
                **total,
                errors=all_errors,
                close=sum(m["both_within_tolerance"] for m in matches),
            ),
            "coverage": {
                "dataset_images": 2,
                "evaluated_images": 1 if partial else 2,
                "unevaluated_images": 1 if partial else 0,
                "run_inputs": 2,
                "unmatched_run_inputs": 0,
                "source_image_statuses": {
                    "success": 1 if partial else 2,
                    **({"inference_error": 1} if partial else {}),
                },
            },
            "outputs": {"per_image": "per_image.json", "matches": "matches.json"},
        }
        case = {
            "path": root,
            "report": report,
            "images": rows,
            "matches": matches,
            "run": source,
        }
        save(case)
        return case

    return create


def save(case):
    root = case["path"]
    write(root / "evaluation.json", case["report"])
    write(root / "per_image.json", {"schema_version": 1, "images": case["images"]})
    write(root / "matches.json", {"schema_version": 1, "matches": case["matches"]})


def compare(a, b, output, **kwargs):
    return compare_evaluations([a["path"], b["path"]], output, **kwargs)


def analysis_artifact(case, folder):
    report = case["report"]
    write(
        folder / "analysis.json",
        {
            "schema_version": 1,
            "model_id": report["model_id"],
            "dataset_id": report["dataset_id"],
            "split": report["split"],
            "checkpoint_sha256": report["checkpoint_sha256"],
            "evaluation_status": report["status"],
            "evaluation_settings": report["settings"],
            "coverage": report["coverage"],
            "metrics": report["metrics"],
            "source_inference": report["source_inference"],
            "sources": {
                kind: {
                    "path": str(case["path"] / name),
                    "sha256": sha(case["path"] / name),
                }
                for kind, name in (
                    ("evaluation", "evaluation.json"),
                    ("per_image", "per_image.json"),
                    ("matches", "matches.json"),
                )
            },
            "outputs": {"report": "report.html"},
            "visualization_counts": {"generated": 0},
        },
    )
    (folder / "report.html").write_text("<!doctype html><title>Fixture analysis</title>")
    return folder


def test_compatible_metrics_differences_and_readonly_sources(factory, tmp_path):
    a, b = factory("a"), factory("b", improved=True)
    before = {str(p): p.read_bytes() for c in (a, b) for p in c["path"].iterdir()}
    result = compare(a, b, tmp_path / "comparison")
    assert result["compatibility"]["compatible"]
    assert result["runs"][0]["metrics"] == a["report"]["metrics"]
    delta = result["differences_from_baseline"]["run-001"]
    assert {k: delta[k] for k in ("tp", "fp", "fn", "precision", "recall", "f1")} == {
        "tp": 1,
        "fp": -1,
        "fn": -1,
        "precision": 0.5,
        "recall": 0.5,
        "f1": 0.5,
    }
    assert delta["endpoint_error.mean_px"] == 3.5
    assert delta["both_endpoints_within_tolerance_percent"] == -50
    assert (
        result["per_image"][1]["differences_from_baseline"]["run-001"][
            "endpoint_error.mean_px"
        ]
        is None
    )
    assert {str(p): p.read_bytes() for c in (a, b) for p in c["path"].iterdir()} == before


def test_intentional_model_checkpoint_confidence_resolution_differences(
    factory, tmp_path
):
    a, b = factory("a"), factory("b", improved=True)
    report = b["report"]
    source = report["source_inference"]["metadata"]
    model = source["model_metadata"]
    model["id"] = source["model_id"] = report["model_id"] = "rf-detr-fixture-variant"
    model["architecture"] = source["architecture"] = "rf-detr-variant"
    model["assets"]["checkpoint"]["sha256"] = source["checkpoint"]["sha256"] = report[
        "checkpoint_sha256"
    ] = "f" * 64
    source["settings"].update(confidence=0.7, resolution_hw=[720, 720])
    report["settings"]["confidence"] = 0.8
    save(b)
    result = compare(a, b, tmp_path / "comparison")
    assert result["runs"][1]["architecture"] == "rf-detr-variant"
    assert result["runs"][1]["evaluation_settings"]["confidence"] == 0.8


@pytest.mark.parametrize(
    "change",
    [
        "dataset",
        "split",
        "annotations",
        "policy",
        "endpoint",
        "match",
        "dedup",
        "coordinates",
        "keypoints",
        "classes",
        "scorer",
    ],
)
def test_incompatible_comparisons_rejected(factory, tmp_path, change):
    a, b = factory("a"), factory("b")
    r = b["report"]
    if change == "dataset":
        r["dataset_id"] = r["dataset_metadata"]["id"] = "other-dataset"
    elif change == "split":
        r["split"] = "train"
        r["dataset_metadata"]["splits"] = {"train": 2}
    elif change == "annotations":
        r["annotation_sha256"] = r["dataset_metadata"]["assets"]["images"]["sha256"] = (
            "e" * 64
        )
        r["dataset_assets"]["images"]["sha256"] = "e" * 64
    elif change == "policy":
        r["settings"]["matching_policy"] = "legacy-hungarian-postgate-v1"
    elif change in ("endpoint", "match", "dedup"):
        r["settings"][change + "_px"] = 16
    elif change == "coordinates":
        r["dataset_metadata"]["input_space"] = "raw"
    elif change == "keypoints":
        r["dataset_metadata"]["keypoints"]["schema"] = "other-schema"
    elif change == "classes":
        r["dataset_metadata"]["classes"] = ["led"]
    else:
        r["implementation_sources"]["_evaluation_scoring.py"] = "e" * 64
    save(b)
    with pytest.raises(ValueError):
        compare(a, b, tmp_path / "comparison")
    assert not (tmp_path / "comparison").exists()


def test_different_coverage_reports_exact_population_difference(factory, tmp_path):
    a, b = factory("a"), factory("b", partial=True)
    with pytest.raises(ComparisonError, match="populations differ") as error:
        compare(a, b, tmp_path / "comparison")
    assert error.value.decisions[0]["only_baseline"] == ["image1.png"]
    assert error.value.decisions[0]["only_run"] == []


def test_identical_partial_population_is_explicit(factory, tmp_path):
    a, b = factory("a", partial=True), factory("b", partial=True)
    result = compare(a, b, tmp_path / "comparison")
    assert result["compatibility"]["evaluated_image_count"] == 1
    assert result["compatibility"]["dataset_images"] == 2
    assert result["per_image"][1]["runs"]["run-000"]["metrics"] is None
    assert result["per_image"][1]["differences_from_baseline"] == {}


def test_same_count_different_images_rejected(factory, tmp_path):
    a, b = factory("a", partial=True), factory("b", partial=True)
    row = b["images"][0]
    row["image"] = "different.png"
    b["matches"][0]["image"] = "different.png"
    save(b)
    with pytest.raises(ComparisonError) as error:
        compare(a, b, tmp_path / "comparison")
    assert error.value.decisions[0]["only_baseline"] == ["image0.png"]
    assert error.value.decisions[0]["only_run"] == ["different.png"]


def test_image_hash_and_ground_truth_changes_rejected(factory, tmp_path):
    a, b = factory("a"), factory("b")
    b["images"][0]["sha256"] = b["images"][0]["inference"]["input_sha256"] = "f" * 64
    save(b)
    with pytest.raises(ComparisonError, match="checksum identities"):
        compare(a, b, tmp_path / "first")
    b["images"][0]["sha256"] = b["images"][0]["inference"]["input_sha256"] = a["images"][
        0
    ]["sha256"]
    b["matches"][0]["ground_truth"]["keypoints_xy"][0][0] += 1
    save(b)
    with pytest.raises(ComparisonError, match="ground-truth"):
        compare(a, b, tmp_path / "second")


def test_null_metrics_and_missing_files_rejected(factory, tmp_path):
    a, b = factory("a"), factory("b")
    b["report"]["metrics"]["endpoint_error"]["mean_px"] = None
    save(b)
    with pytest.raises(ValueError, match="denominator"):
        compare(a, b, tmp_path / "first")
    (b["path"] / "matches.json").unlink()
    with pytest.raises(ValueError, match="Cannot read JSON"):
        compare(a, b, tmp_path / "second")


def test_output_protection_duplicate_inputs_and_minimum_run_count(factory, tmp_path):
    a, b = factory("a"), factory("b")
    output = tmp_path / "comparison"
    output.mkdir()
    with pytest.raises(ComparisonError, match="already exists"):
        compare(a, b, output)
    with pytest.raises(ComparisonError, match="Duplicate"):
        compare(a, a, tmp_path / "duplicate")
    with pytest.raises(ComparisonError, match="At least two"):
        compare_evaluations([a["path"]], tmp_path / "single")


def test_three_runs_and_repeated_source_warning(factory, tmp_path):
    a, b, c = factory("a"), factory("b"), factory("c", improved=True)
    b["report"]["source_inference"]["sha256"] = a["report"]["source_inference"]["sha256"]
    save(b)
    result = compare_evaluations(
        [a["path"], b["path"], c["path"]], tmp_path / "comparison"
    )
    assert result["repeated_source_inference"]
    assert set(result["differences_from_baseline"]) == {"run-001", "run-002"}
    assert result["differences_from_baseline"]["run-001"]["f1"] == 0


def test_html_and_checksum_bound_analysis_links(factory, tmp_path):
    a, b = factory("a"), factory("b", improved=True)
    analysis_artifact(a, tmp_path / "analysis")
    unrelated = analysis_artifact(b, tmp_path / "unrelated")
    data = json.loads((unrelated / "analysis.json").read_text())
    data["sources"]["matches"]["sha256"] = "f" * 64
    write(unrelated / "analysis.json", data)
    result = compare(a, b, tmp_path / "comparison", analysis_root=tmp_path)
    assert len(result["runs"][0]["analysis_reports"]) == 1
    assert result["runs"][1]["analysis_reports"] == []
    html = (tmp_path / "comparison/comparison.html").read_text()
    assert "../analysis/report.html" in html
    assert "Differences from first run" in html
    assert "<script" not in html
    assert "No inference or scoring was rerun." in html


def test_discovery_all_standard_types_and_missing_outputs(factory, tmp_path):
    a = factory("evaluation")
    inference = tmp_path / "inference"
    write(inference / "run.json", a["run"])
    for i in range(2):
        write(inference / f"images/{i}/raw.json", {})
    analysis_artifact(a, tmp_path / "analysis")
    records = discover_runs(tmp_path)
    assert {r["type"] for r in records} == {"inference", "evaluation", "analysis"}
    assert all(r["record_status"] == "valid" for r in records)
    inferred = next(r for r in records if r["type"] == "inference")
    assert inferred["images_processed"] == 2
    assert inferred["checkpoint_sha256"] == a["report"]["checkpoint_sha256"]
    (inference / "images/0/raw.json").unlink()
    record = next(r for r in discover_runs(tmp_path) if r["type"] == "inference")
    assert record["record_status"] == "incomplete"
    assert "Missing raw" in record["issues"][0]


def test_discovery_malformed_orphan_missing_and_legacy(tmp_path):
    write(tmp_path / "broken/run.json", {})
    write(tmp_path / "orphan/per_image.json", {"schema_version": 1, "images": []})
    write(tmp_path / "legacy/summary.json", {"overall": {"f1": 0.9}})
    (tmp_path / "broken/run.json").write_text("{malformed")
    records = discover_runs(tmp_path)
    assert {r["record_status"] for r in records} == {
        "invalid",
        "missing_manifest",
        "unsupported_legacy",
    }
    assert discover_runs(tmp_path / "absent")[0]["record_status"] == "missing"
    empty = tmp_path / "empty"
    empty.mkdir()
    assert discover_runs(empty) == []


def test_discovery_pending_and_no_symlink_duplicates(factory, tmp_path):
    a = factory("evaluation")
    inference = tmp_path / "inference"
    data = copy.deepcopy(a["run"])
    data["status"] = "running"
    for row in data["images"]:
        row.update(status="pending", outputs={})
    write(inference / "run.json", data)
    (tmp_path / "alias").symlink_to(inference, target_is_directory=True)
    records = [r for r in discover_runs(tmp_path) if r["type"] == "inference"]
    assert len(records) == 1
    assert records[0]["record_status"] == "incomplete"
    assert records[0]["images_processed"] == 0
    assert records[0]["pending_images"] == 2


def test_cli_discovery_comparison_and_rejection(factory, tmp_path, capsys):
    a, b = factory("a"), factory("b")
    assert main(["runs", "list", "--root", str(tmp_path), "--json"]) == 0
    records = json.loads(capsys.readouterr().out)
    assert len(records) == 2
    args = [
        "compare",
        "--evaluations",
        str(a["path"]),
        str(b["path"]),
        "--output",
        str(tmp_path / "comparison"),
    ]
    assert main(args) == 0
    assert (tmp_path / "comparison/comparison.json").exists()
    assert main(args) == 2
    assert "already exists" in capsys.readouterr().err


def test_run_only_failures_and_coverage_differences_are_preserved(factory, tmp_path):
    a, b = factory("a"), factory("b")
    b["images"].append(
        {
            "scope": "run_only",
            "image": "missing.png",
            "status": "unmatched_run_input",
            "error": "Outside dataset",
            "metrics": None,
            "inference": {
                "id": "bad",
                "status": "invalid_input",
                "error": "File not found",
            },
        }
    )
    b["report"]["coverage"].update(run_inputs=3, unmatched_run_inputs=1)
    b["report"]["coverage"]["source_image_statuses"]["invalid_input"] = 1
    save(b)
    result = compare(a, b, tmp_path / "comparison")
    assert len(result["runs"][1]["run_only_inputs"]) == 1
    assert (
        result["coverage_differences_from_baseline"]["run-001"]["unmatched_run_inputs"]
        == 1
    )
    assert "missing.png" in (tmp_path / "comparison/comparison.html").read_text()


def test_missing_localization_is_not_zero_and_no_evaluated_population_is_rejected(
    factory, tmp_path
):
    a, b = factory("a"), factory("b")
    for case in (a, b):
        for row in case["images"]:
            name = row["image"]
            matched = [m for m in case["matches"] if m["image"] == name]
            if matched:
                row["unmatched_predictions"] = [matched[0]["prediction"]]
                row["unmatched_ground_truth"] = [matched[0]["ground_truth"]]
            row["metrics"] = metrics(0, 1, 1, [], 0)
        case["matches"] = []
        case["report"]["metrics"] = metrics(0, 2, 2, [], 0)
        save(case)
    result = compare(a, b, tmp_path / "zero")
    assert (
        result["differences_from_baseline"]["run-001"]["endpoint_error.mean_px"] is None
    )
    for case in (a, b):
        for row in case["images"]:
            row.update(status="failed_inference", metrics=None)
        case["report"]["metrics"] = None
        case["report"]["coverage"].update(evaluated_images=0, unevaluated_images=2)
        save(case)
    with pytest.raises(ValueError, match="No evaluated images"):
        compare(a, b, tmp_path / "none")


@pytest.mark.parametrize(
    "settings",
    [
        {"confidence": None},
        {"resolution_hw": [704, 704]},
        {"input_space": "unknown"},
    ],
)
def test_discovery_reports_invalid_inference_settings(factory, tmp_path, settings):
    case = factory("evaluation")
    data = case["run"]
    data["settings"].update(settings)
    path = tmp_path / "inference/run.json"
    write(path, data)
    row = discover_runs(path)[0]
    assert row["record_status"] == "invalid"
    assert row["issues"]


def test_rejection_names_different_endpoint_setting(factory, tmp_path):
    a, b = factory("a"), factory("b")
    b["report"]["settings"]["endpoint_px"] = 16
    save(b)
    with pytest.raises(ComparisonError, match="endpoint_px differs: 8 vs 16"):
        compare(a, b, tmp_path / "comparison")
