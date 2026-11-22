"""A4a tests use tiny images/annotations and cached predictions, never models."""

from __future__ import annotations

import copy
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from breadboard._evaluation_scoring import (
    POLICIES,
    assign_matches,
    load_legacy,
    score_image,
)
from breadboard.cli import main
from breadboard.evaluation import EvaluationError, evaluate_run
from breadboard.registry import DEFAULT_MANIFEST, Registry

MODEL = "rf-detr-resistor-synth10kv0-rp170"
PAIR = [[10.0, 10.0], [20.0, 10.0]]


def dump(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def detection(points=PAIR, identifier="p0", confidence=0.9):
    return {
        "id": identifier,
        "class_id": 0,
        "component_class": "resistor",
        "confidence": confidence,
        "keypoints_xy": points,
        "bbox_xyxy": None,
    }


@pytest.fixture(scope="module")
def legacy():
    try:
        return load_legacy()[0]
    except ValueError as exc:
        pytest.skip(str(exc))


@pytest.fixture
def case(tmp_path, legacy):
    def create(format="yolo", truths=None, predictions=None):
        truths = [[PAIR]] if truths is None else truths
        predictions = (
            [[detection()] for _ in truths] if predictions is None else predictions
        )
        manifest = json.loads(DEFAULT_MANIFEST.read_text())
        model = manifest["models"][0]
        model["image_size_wh"] = [64, 32]
        dataset = copy.deepcopy(manifest["datasets"][0 if format == "yolo" else 1])
        dataset["image_size_wh"] = [64, 32]
        split = "val" if format == "yolo" else "unsplit"
        dataset["splits"] = {split: len(truths)}
        dataset["image_count"] = len(truths)
        dataset["grouping"]["count"] = None
        dataset.pop("annotation_counts", None)
        archive = tmp_path / "tiny.zip"
        records = []
        annotations = {"images": []}
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        with ZipFile(archive, "w") as z:
            for i, (objects, predicted) in enumerate(
                zip(truths, predictions, strict=True)
            ):
                name = f"image{i}.png"
                stream = io.BytesIO()
                Image.new("RGB", (64, 32), (i, 80, 30)).save(stream, format="PNG")
                payload = stream.getvalue()
                member = (
                    f"tiny/images/val/{name}" if format == "yolo" else f"photos/{name}"
                )
                z.writestr(member, payload)
                if format == "yolo":
                    labels = [
                        f"0 .2 .3 .2 .2 {p[0][0] / 64} {p[0][1] / 32} 2 "
                        f"{p[1][0] / 64} {p[1][1] / 32} 2"
                        for p in objects
                    ]
                    z.writestr(f"tiny/labels/val/image{i}.txt", "\n".join(labels))
                else:
                    annotations["images"].append(
                        {
                            "image": name,
                            "width_px": 64,
                            "height_px": 32,
                            "resistors": [
                                {
                                    "id": f"r{j}",
                                    "endpoints": [
                                        {"x_px": x, "y_px": y} for x, y in pair
                                    ],
                                }
                                for j, pair in enumerate(objects)
                            ],
                        }
                    )
                record = {
                    "id": str(i),
                    "input_path": f"/no-longer-present/{name}",
                    "input_sha256": hashlib.sha256(payload).hexdigest(),
                    "status": "success",
                    "error": None,
                    "input_image_size_wh": [64, 32],
                    "outputs": {"raw": f"{i}.json"},
                }
                raw = {
                    "schema_version": 1,
                    "image_id": str(i),
                    "model_id": MODEL,
                    "input_path": record["input_path"],
                    "input_sha256": record["input_sha256"],
                    "coordinate_space": "canonical",
                    "image_size_wh": [64, 32],
                    "keypoint_schema": model["keypoints"],
                    "confidence_threshold": 0.5,
                    "detections": predicted,
                }
                dump(run_dir / f"{i}.json", raw)
                records.append(record)
        asset = {
            "root": "fixtures",
            "path": archive.name,
            "filename": archive.name,
            "sha256": digest(archive),
        }
        dataset["assets"] = {"images": asset}
        annotation_path = tmp_path / "annotations.json"
        dump(annotation_path, annotations)
        if format != "yolo":
            dataset["assets"]["annotations"] = {
                "root": "fixtures",
                "path": annotation_path.name,
                "filename": annotation_path.name,
                "sha256": digest(annotation_path),
            }
        manifest["datasets"] = [dataset]
        manifest_path = tmp_path / "manifest.json"
        dump(manifest_path, manifest)
        config = tmp_path / "assets.json"
        dump(config, {"roots": {"fixtures": str(tmp_path)}})
        registry = Registry(manifest_path, config=config)
        run = {
            "schema_version": 1,
            "status": "complete",
            "model_id": MODEL,
            "architecture": "rf-detr",
            "model_metadata": model,
            "checkpoint": {"sha256": model["assets"]["checkpoint"]["sha256"]},
            "settings": {
                "confidence": 0.5,
                "input_space": "canonical",
                "model_space": "canonical",
                "resolution_hw": [696, 696],
            },
            "images": records,
        }
        dump(run_dir / "run.json", run)
        return SimpleNamespace(
            registry=registry,
            run=run,
            path=run_dir / "run.json",
            output=tmp_path / "out",
            dataset=dataset,
            split=split,
            manifest=manifest,
            manifest_path=manifest_path,
            annotations=annotation_path,
            archive=archive,
            config=config,
        )

    return create


def evaluate(c, **kwargs):
    return evaluate_run(
        c.path,
        c.dataset["id"],
        c.output,
        split=c.split,
        match_px=10,
        endpoint_px=8,
        registry=c.registry,
        **kwargs,
    )


def per_image(c):
    return json.loads((c.output / "per_image.json").read_text())["images"]


def refresh(c):
    dump(c.path, c.run)


def refresh_annotations(c, annotations):
    dump(c.annotations, annotations)
    c.dataset["assets"]["annotations"]["sha256"] = digest(c.annotations)
    dump(c.manifest_path, c.manifest)
    c.registry = Registry(c.manifest_path, config=c.config)


def mutate_raw(c, update):
    path = c.path.parent / "0.json"
    raw = json.loads(path.read_text())
    update(raw)
    dump(path, raw)


def test_gate_regression_loses_one_valid_match(legacy):
    truth = np.array([[[50.0, 50.0], [50.0, 150.0]], [[60.0, 50.0], [60.0, 150.0]]])
    pred = np.array([truth[0], [[42.0, 53.0], [42.0, 153.0]]])
    assert len(legacy.deduplicate(pred, np.array([0.9, 0.8]), 8)) == 2
    old, old_extra, old_missed = assign_matches(pred, truth, 10, POLICIES[1], legacy)
    new, extra, missed = assign_matches(pred, truth, 10, POLICIES[0], legacy)
    assert (len(old), len(old_extra), len(old_missed)) == (1, 1, 1)
    assert {(i, j) for i, j, _ in new} == {(0, 1), (1, 0)}
    assert not extra and not missed


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("offset,gate,count", [(10, 10, 1), (10.01, 10, 0), (0, 0, 1)])
def test_gate_boundary_and_endpoint_permutation(legacy, policy, offset, gate, count):
    true = np.array([PAIR])
    pred = true[:, ::-1] + np.array([0, offset])
    matches, extra, missed = assign_matches(pred, true, gate, policy, legacy)
    assert len(matches) == count
    assert len(extra) == len(missed) == 1 - count


@pytest.mark.parametrize("format", ["yolo", "external"])
def test_multiple_objects_duplicates_misses_and_empty_images(case, format):
    other = [[40, 20], [55, 20]]
    c = case(
        format,
        truths=[[PAIR, other], []],
        predictions=[
            [detection(), detection(identifier="duplicate", confidence=0.8)],
            [detection(identifier="false-positive")],
        ],
    )
    report = evaluate(c)
    assert report["status"] == "complete"
    assert {k: report["metrics"][k] for k in ("tp", "fp", "fn")} == {
        "tp": 1,
        "fp": 1,
        "fn": 1,
    }
    assert report["metrics"]["precision"] == report["metrics"]["recall"] == 0.5
    assert report["metrics"]["f1"] == 0.5
    assert report["metrics"]["endpoint_error"]["mean_px"] == 0
    assert report["metrics"]["both_endpoints_within_tolerance_percent"] == 100
    assert per_image(c)[0]["deduplicated_prediction_ids"] == ["duplicate"]
    matches = json.loads((c.output / "matches.json").read_text())["matches"]
    assert matches[0]["prediction"]["id"] == "p0"
    assert matches[0]["ground_truth"]["keypoints_xy"] == PAIR
    assert (
        report["annotation_sha256"]
        == c.dataset["assets"][c.dataset["annotation_asset"]]["sha256"]
    )
    # No checkpoint or original loose image is needed.
    assert not Path(c.run["images"][0]["input_path"]).exists()


def test_endpoint_metrics_denominator(case):
    c = case(predictions=[[detection([[19, 10], [29, 10]])]])
    report = evaluate(c)
    assert report["metrics"]["tp"] == 1
    assert report["metrics"]["endpoint_error"]["mean_px"] == 9
    assert report["metrics"]["both_endpoints_within_tolerance_percent"] == 0


def test_empty_detections_are_misses(case):
    c = case(predictions=[[]])
    report = evaluate(c)
    assert report["metrics"]["fn"] == 1
    assert report["metrics"]["tp"] == report["metrics"]["fp"] == 0
    assert report["metrics"]["endpoint_error"]["mean_px"] is None
    assert report["metrics"]["both_endpoints_within_tolerance_percent"] is None


def test_empty_annotations_are_negatives(case):
    c = case("external", truths=[[]], predictions=[[]])
    report = evaluate(c)
    assert report["metrics"]["f1"] == 0
    assert report["metrics"]["fn"] == 0


def test_dedup_strict_boundary_and_confidence_filter(legacy):
    detections = [
        detection(),
        detection([[18, 10], [28, 10]], "p1", 0.8),
        detection(identifier="low", confidence=0.6),
    ]
    settings = dict(
        confidence=0.7,
        dedup_px=8,
        match_px=10,
        endpoint_px=8,
        matching_policy=POLICIES[0],
    )
    result, _ = score_image(detections, [], settings, legacy)
    assert result["scored_detection_count"] == 2
    assert result["below_confidence_ids"] == ["low"]
    assert result["metrics"]["fp"] == 2


@pytest.mark.parametrize(
    "status",
    [
        "pending",
        "normalization_failed",
        "normalization_rejected",
        "inference_error",
        "initialization_error",
        "invalid_input",
    ],
)
def test_incomplete_run_preserves_coverage(case, status):
    c = case(truths=[[PAIR], [PAIR], [PAIR]])
    c.run["status"] = "running"
    c.run["images"][1].update(status=status, error="fixture failure", outputs={})
    c.run["images"].pop()
    refresh(c)
    report = evaluate(c)
    assert report["status"] == "partial"
    assert report["coverage"]["evaluated_images"] == 1
    assert report["coverage"]["unevaluated_images"] == 2
    assert report["coverage"]["known_ground_truth_in_unevaluated_images"] == 2
    assert report["metrics"]["fn"] == 0
    assert [row["status"] for row in per_image(c)] == [
        "evaluated",
        "failed_inference",
        "missing_inference",
    ]


@pytest.mark.parametrize("status", ["postprocessing_error", "visualization_error"])
def test_valid_raw_survives_postprocessing_failure(case, status):
    c = case()
    c.run["images"][0]["status"] = status
    refresh(c)
    report = evaluate(c)
    assert report["coverage"]["source_image_statuses"] == {status: 1}
    assert per_image(c)[0]["status"] == "evaluated"


@pytest.mark.parametrize(
    "change",
    [
        {"input_space": "raw"},
        {"model_space": "raw"},
        {"resolution_hw": [704, 704]},
        {"confidence": float("nan")},
        {"confidence": -1},
    ],
)
def test_incompatible_run_settings(case, change):
    c = case()
    c.run["settings"].update(change)
    refresh(c)
    with pytest.raises(EvaluationError):
        evaluate(c)
    assert not c.output.exists()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"confidence": 0.1},
        {"confidence": 1.1},
        {"dedup_px": -1},
        {"dedup_px": float("nan")},
        {"matching_policy": "unknown"},
    ],
)
def test_invalid_evaluation_settings(case, kwargs):
    with pytest.raises(EvaluationError):
        evaluate(case(), **kwargs)


def test_invalid_tolerances(case):
    c = case()
    with pytest.raises(EvaluationError, match="Endpoint tolerance"):
        evaluate_run(
            c.path,
            c.dataset["id"],
            c.output,
            split=c.split,
            match_px=4,
            endpoint_px=8,
            registry=c.registry,
        )


@pytest.mark.parametrize(
    "key,value",
    [
        ("coordinate_space", "raw"),
        ("image_id", "wrong"),
        ("input_sha256", "0" * 64),
        ("image_size_wh", [1, 1]),
        ("keypoint_schema", {}),
        ("detections", None),
    ],
)
def test_bad_raw_metadata_reported(case, key, value):
    c = case()
    mutate_raw(c, lambda raw: raw.update({key: value}))
    report = evaluate(c)
    assert report["metrics"] is None
    assert report["coverage"]["evaluated_images"] == 0
    assert per_image(c)[0]["status"] == "invalid_predictions"


@pytest.mark.parametrize("points", [[], [[1, 2]], [[1, 2], [float("nan"), 3]]])
def test_malformed_prediction_endpoints(case, points):
    c = case(predictions=[[detection(points)]])
    evaluate(c)
    assert per_image(c)[0]["status"] == "invalid_predictions"


def test_missing_raw_and_no_overwrite(case):
    c = case()
    (c.path.parent / "0.json").unlink()
    report = evaluate(c)
    assert report["metrics"] is None
    assert per_image(c)[0]["status"] == "invalid_predictions"
    contents = (c.output / "evaluation.json").read_bytes()
    with pytest.raises(EvaluationError, match="already exists"):
        evaluate(c)
    assert (c.output / "evaluation.json").read_bytes() == contents


@pytest.mark.parametrize("raw_path", ["../outside.json", "/absolute/raw.json"])
def test_raw_path_cannot_escape_run(case, raw_path):
    c = case()
    c.run["images"][0]["outputs"]["raw"] = raw_path
    refresh(c)
    evaluate(c)
    assert per_image(c)[0]["status"] == "invalid_predictions"


def test_identity_mismatch_not_scored(case):
    c = case()
    c.run["images"][0]["input_sha256"] = "0" * 64
    refresh(c)
    evaluate(c)
    assert per_image(c)[0]["status"] == "identity_error"


def test_duplicate_inputs_not_double_counted(case):
    c = case()
    duplicate = copy.deepcopy(c.run["images"][0])
    duplicate["id"] = "another"
    c.run["images"].append(duplicate)
    refresh(c)
    report = evaluate(c)
    assert report["metrics"] is None
    assert per_image(c)[0]["status"] == "ambiguous_inference"


def test_renamed_input_matches_by_hash(case):
    c = case()
    c.run["images"][0]["input_path"] = "/renamed.png"
    mutate_raw(c, lambda raw: raw.update(input_path="/renamed.png"))
    refresh(c)
    assert evaluate(c)["metrics"]["tp"] == 1


def test_foreign_input_retained(case):
    c = case()
    c.run["images"].append(
        {
            "id": "missing",
            "input_path": "/missing.png",
            "status": "invalid_input",
            "error": "File not found",
            "outputs": {},
        }
    )
    refresh(c)
    report = evaluate(c)
    assert report["coverage"]["unmatched_run_inputs"] == 1
    assert per_image(c)[0]["scope"] == "run_only"
    assert per_image(c)[0]["inference"]["error"] == "File not found"


@pytest.mark.parametrize(
    "annotation",
    [
        {"images": []},
        {"images": [{"image": "image0.png", "width_px": 64, "height_px": 32}]},
        {
            "images": [
                {
                    "image": "image0.png",
                    "width_px": 64,
                    "height_px": 32,
                    "endpoints": [{"x_px": -1, "y_px": 2}, {"x_px": 3, "y_px": 4}],
                }
            ]
        },
    ],
)
def test_missing_or_malformed_external_annotations(case, annotation):
    c = case("external")
    refresh_annotations(c, annotation)
    report = evaluate(c)
    assert report["metrics"] is None
    assert per_image(c)[0]["status"] == "annotation_error"
    assert report["coverage"]["unknown_ground_truth_images"] == 1


def test_legacy_external_single_resistor_schema(case):
    c = case("external")
    data = json.loads(c.annotations.read_text())
    record = data["images"][0]
    record["endpoints"] = record.pop("resistors")[0]["endpoints"]
    record["resistor"] = {"label": "resistor"}
    refresh_annotations(c, data)
    assert evaluate(c)["metrics"]["tp"] == 1


@pytest.mark.parametrize("label", [None, "not a label", "0 .2 .2 .2 .2 .1 .1 0 .2 .2 2"])
def test_missing_malformed_yolo_labels(case, label):
    c = case()
    with ZipFile(c.archive) as z:
        payload = z.read("tiny/images/val/image0.png")
    with ZipFile(c.archive, "w") as z:
        z.writestr("tiny/images/val/image0.png", payload)
        if label is not None:
            z.writestr("tiny/labels/val/image0.txt", label)
    c.dataset["assets"]["images"]["sha256"] = digest(c.archive)
    dump(c.manifest_path, c.manifest)
    c.registry = Registry(c.manifest_path, config=c.config)
    evaluate(c)
    assert per_image(c)[0]["status"] == "annotation_error"


def test_missing_or_changed_dataset_asset(case):
    c = case()
    c.archive.write_bytes(b"changed")
    with pytest.raises(EvaluationError, match="checksum_mismatch"):
        evaluate(c)
    c.archive.unlink()
    with pytest.raises(EvaluationError, match="missing"):
        evaluate(c)


def test_annotation_override_requires_registered_checksum(case):
    c = case("external")
    alternate = c.annotations.with_name("alternate.json")
    alternate.write_bytes(c.annotations.read_bytes())
    assert evaluate(c, annotations=alternate)["metrics"]["tp"] == 1
    c.output = c.output.with_name("other-out")
    alternate.write_text("{}")
    with pytest.raises(EvaluationError, match="checksum"):
        evaluate(c, annotations=alternate)


def test_unknown_dataset_split_model_and_checkpoint(case):
    c = case()
    with pytest.raises(KeyError):
        evaluate_run(
            c.path, "absent", c.output, split=c.split, match_px=8, registry=c.registry
        )
    with pytest.raises(EvaluationError, match="split"):
        evaluate_run(
            c.path,
            c.dataset["id"],
            c.output,
            split="test",
            match_px=8,
            registry=c.registry,
        )
    c.run["checkpoint"]["sha256"] = "0" * 64
    refresh(c)
    with pytest.raises(EvaluationError, match="Checkpoint"):
        evaluate(c)
    c.run["model_id"] = "absent"
    refresh(c)
    with pytest.raises(KeyError):
        evaluate(c)


def test_cli_execution_and_output_protection(case, monkeypatch, capsys):
    c = case()
    # CLI uses the real evaluator, parser, and filesystem, with a tiny registered fixture.
    monkeypatch.setattr("breadboard.registry.Registry", lambda **kwargs: c.registry)
    args = [
        "evaluate",
        "--run",
        str(c.path),
        "--dataset",
        c.dataset["id"],
        "--split",
        c.split,
        "--match-px",
        "10",
        "-o",
        str(c.output),
    ]
    assert main(args) == 0
    assert "Evaluated 1/1" in capsys.readouterr().out
    assert main(args) == 2
    assert "already exists" in capsys.readouterr().err


def test_cli_partial_coverage_exit_code(case, monkeypatch):
    c = case()
    c.run["images"] = []
    refresh(c)
    monkeypatch.setattr("breadboard.registry.Registry", lambda **kwargs: c.registry)
    assert (
        main(
            [
                "evaluate",
                "--run",
                str(c.path),
                "--dataset",
                c.dataset["id"],
                "--split",
                c.split,
                "--match-px",
                "8",
                "-o",
                str(c.output),
            ]
        )
        == 1
    )


@pytest.mark.parametrize("reverse_pred", [False, True])
@pytest.mark.parametrize("reverse_truth", [False, True])
def test_corrected_policy_equal_sum_alignment_ties(legacy, reverse_pred, reverse_truth):
    truth = np.array([PAIR])
    pred = truth + np.array([10, 0])
    if reverse_pred:
        pred = pred[:, ::-1]
    if reverse_truth:
        truth = truth[:, ::-1]
    matches, _, _ = assign_matches(pred, truth, 10, POLICIES[0], legacy)
    assert len(matches) == 1
    assert list(matches[0][2]) == [10, 10]
    # Historical endpoint-distance ties retain their historical interpretation.
    old, _, _ = assign_matches(
        np.array([PAIR])[:, ::-1] + np.array([10, 0]),
        np.array([PAIR]),
        10,
        POLICIES[1],
        legacy,
    )
    assert len(old) == 0


@pytest.mark.parametrize(
    "field,value",
    [
        ("classes", ["led"]),
        ("input_space", "raw"),
    ],
)
def test_registry_incompatibility_rejected_before_scoring(case, field, value):
    c = case()
    c.dataset[field] = value
    dump(c.manifest_path, c.manifest)
    c.registry = Registry(c.manifest_path, config=c.config)
    with pytest.raises(EvaluationError):
        evaluate(c)
    assert not c.output.exists()


def test_incompatible_keypoint_schema(case):
    c = case()
    c.dataset["keypoints"]["schema"] = "different-schema"
    dump(c.manifest_path, c.manifest)
    c.registry = Registry(c.manifest_path, config=c.config)
    with pytest.raises(EvaluationError, match="Keypoint"):
        evaluate(c)


@pytest.mark.parametrize("field", ["checkpoint", "model_metadata", "settings"])
def test_malformed_run_objects(case, field):
    c = case()
    c.run[field] = None
    refresh(c)
    with pytest.raises(EvaluationError):
        evaluate(c)


def test_missing_original_helpers_is_explicit(case):
    c = case()
    with pytest.raises(ValueError, match="Missing existing evaluation helpers"):
        evaluate(c, experiments_dir=c.output / "absent")


def test_empty_output_directory_is_also_protected(case):
    c = case()
    c.output.mkdir()
    with pytest.raises(EvaluationError, match="already exists"):
        evaluate(c)


def test_source_run_changed_during_evaluation(case, monkeypatch):
    c = case()
    from breadboard import evaluation

    original = evaluation.score_image

    def changed(*args, **kwargs):
        c.run["status"] = "running"
        refresh(c)
        return original(*args, **kwargs)

    monkeypatch.setattr(evaluation, "score_image", changed)
    with pytest.raises(EvaluationError, match="changed during evaluation"):
        evaluate(c)
    assert not c.output.exists()


@pytest.mark.parametrize("reverse", [False, True])
def test_corrected_dedup_order_invariant(legacy, reverse):
    # At equal summed distance, arbitrary endpoint order previously changed
    # the maximum distance and could keep/drop the second detection.
    first = [[0.0, 0.0], [5.0, 0.0]]
    second = [[5.0, 0.0], [10.0, 0.0]]
    if reverse:
        second = second[::-1]
    result, _ = score_image(
        [detection(first), detection(second, "p1", 0.8)],
        [],
        dict(
            confidence=0.5,
            dedup_px=8,
            match_px=10,
            endpoint_px=8,
            matching_policy=POLICIES[0],
        ),
        legacy,
    )
    assert result["scored_detection_count"] == 1
