"""Opt-in checks of existing local A3 outputs and historical cached predictions.

Run with BREADBOARD_EVALUATION_LOCAL_ASSETS=1 and A2's BREADBOARD_ASSET_CONFIG.
No inference, model loading, downloads, or source/dataset modification occurs.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from breadboard._evaluation_scoring import POLICIES, load_legacy
from breadboard.evaluation import evaluate_run
from breadboard.inference import _sha256
from breadboard.registry import Registry

pytestmark = pytest.mark.skipif(
    os.environ.get("BREADBOARD_EVALUATION_LOCAL_ASSETS") != "1",
    reason="Opt in to local saved-run/historical-cache verification",
)


def _read(path):
    return json.loads(path.read_text())


def _write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def test_actual_a3_saved_run(tmp_path):
    run = Path(os.environ.get("BREADBOARD_A3_RUN", "out/a3-canonical-smoke"))
    report = evaluate_run(
        run,
        "rp170-canonical",
        tmp_path / "evaluation",
        split="val",
        match_px=32,
        endpoint_px=8,
        registry=Registry(),
    )
    assert report["coverage"]["evaluated_images"] == 2
    assert report["coverage"]["unevaluated_images"] == 153
    assert report["coverage"]["unmatched_run_inputs"] == 1
    assert report["metrics"]["tp"] > 0


def test_external_cache_equivalent_to_historical_detection_metrics(tmp_path):
    registry = Registry()
    model = registry.get_model("rf-detr-resistor-synth10kv0-rp170")
    _, source = load_legacy()
    cache = source.parents[1] / "outputs/bias-audit-2026-11-21"
    metadata = _read(cache / "inference-metadata.json")
    predictions = _read(cache / "predictions.json")
    records = {r["image"]: r for r in _read(cache / "records.json")}
    historical = _read(cache / "summary.json")
    audit_hashes = _read(cache / "data-audit.json")["hashes"]
    dataset = registry.get_dataset("external-resistors-67")
    assert audit_hashes["checkpoint"] == model["assets"]["checkpoint"]["sha256"]
    assert audit_hashes["dataset"] == dataset["assets"]["images"]["sha256"]
    assert audit_hashes["annotations"] == dataset["assets"]["annotations"]["sha256"]

    # Test-only format adaptation of the *existing* cache. This is not a new A3
    # inference run. Its provenance explicitly identifies every source checksum.
    run = {
        "schema_version": 1,
        "status": "complete",
        "model_id": model["id"],
        "architecture": model["architecture"],
        "model_metadata": model,
        "checkpoint": {"sha256": model["assets"]["checkpoint"]["sha256"]},
        "settings": {
            "input_space": "canonical",
            "model_space": "canonical",
            "confidence": metadata["threshold_for_cache"],
            "resolution_hw": metadata["shape"],
        },
        "provenance": {
            "kind": "test-only adaptation of pre-A3 historical cache; no inference",
            "files": {
                name: _sha256(cache / name)
                for name in (
                    "predictions.json",
                    "records.json",
                    "summary.json",
                    "inference-metadata.json",
                    "data-audit.json",
                )
            },
        },
        "images": [],
    }
    run_dir = tmp_path / "adapted-historical-cache"
    run_dir.mkdir()
    for index, prediction in enumerate(predictions):
        record = records[prediction["image"]]
        raw = {
            "schema_version": 1,
            "image_id": str(index),
            "model_id": model["id"],
            "input_path": record["member"],
            "input_sha256": record["sha256"],
            "coordinate_space": "canonical",
            "image_size_wh": model["image_size_wh"],
            "keypoint_schema": model["keypoints"],
            "confidence_threshold": metadata["threshold_for_cache"],
            "detections": [
                {
                    "id": f"prediction-{i}",
                    "class_id": 0,
                    "component_class": "resistor",
                    "confidence": confidence,
                    "keypoints_xy": xy,
                    "bbox_xyxy": None,
                }
                for i, (xy, confidence) in enumerate(
                    zip(prediction["xy"], prediction["confidence"], strict=True)
                )
            ],
        }
        _write(run_dir / f"{index}.json", raw)
        run["images"].append(
            {
                "id": str(index),
                "input_path": raw["input_path"],
                "input_sha256": raw["input_sha256"],
                "input_image_size_wh": model["image_size_wh"],
                "status": "success",
                "error": None,
                "outputs": {"raw": f"{index}.json"},
            }
        )
    _write(run_dir / "run.json", run)
    comparisons = []
    for policy in POLICIES:
        for tolerance in (4, 8, 16, 32):
            report = evaluate_run(
                run_dir,
                "external-resistors-67",
                tmp_path / f"{policy}-{tolerance}",
                split="unsplit",
                match_px=tolerance,
                endpoint_px=tolerance,
                confidence=historical["primary_confidence_threshold"],
                dedup_px=historical["deduplication_px"],
                matching_policy=policy,
                registry=registry,
            )
            assert report["status"] == "complete"
            assert report["coverage"]["evaluated_images"] == 67
            expected = historical["overall"][f"at_{tolerance}px"]
            for key in ("tp", "fp", "fn", "precision", "recall", "f1"):
                assert report["metrics"][key] == pytest.approx(expected[key])
            comparisons.append(
                {"policy": policy, "tolerance": tolerance, "metrics": report["metrics"]}
            )
    _write(tmp_path / "historical-comparison.json", comparisons)
