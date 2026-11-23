"""Opt-in checks of existing saved runs; no inference, evaluation, or analysis."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from breadboard.comparison import ComparisonError, compare_evaluations
from breadboard.inference import _sha256
from breadboard.runs import discover_runs

pytestmark = pytest.mark.skipif(
    os.environ.get("BREADBOARD_COMPARISON_LOCAL_ASSETS") != "1",
    reason="Opt in to verifying existing local evaluation/discovery artifacts",
)


def test_existing_compatible_repeated_evaluations(tmp_path):
    root = Path(os.environ.get("BREADBOARD_RUNS_ROOT", "out"))
    paths = [
        root / "a4a-rp170-verified",
        root / "a4a-final-verification/test_actual_a3_saved_run0/evaluation",
    ]
    hashes = {
        str(path / name): _sha256(path / name)
        for path in paths
        for name in ("evaluation.json", "per_image.json", "matches.json")
    }
    report = compare_evaluations(paths, tmp_path / "comparison", analysis_root=root)
    assert report["compatibility"]["evaluated_image_count"] == 2
    assert report["compatibility"]["dataset_images"] == 155
    assert report["repeated_source_inference"] is True
    assert all(
        value == 0 for value in report["differences_from_baseline"]["run-001"].values()
    )
    assert report["runs"][0]["metrics"]["tp"] == 6
    assert report["runs"][0]["analysis_reports"]
    assert len(report["runs"][0]["run_only_inputs"]) == 1
    assert len(report["per_image"]) == 155
    assert {path: _sha256(Path(path)) for path in hashes} == hashes
    records = discover_runs(root)
    for path in paths:
        matches = [
            r
            for r in records
            if r["manifest"] == str((path / "evaluation.json").resolve())
        ]
        assert len(matches) == 1 and matches[0]["record_status"] == "valid"
    assert {"inference", "evaluation", "analysis"} <= {r["type"] for r in records}


def test_existing_different_tolerances_rejected(tmp_path):
    root = Path(os.environ.get("BREADBOARD_RUNS_ROOT", "out"))
    base = root / "a4a-final-verification/test_external_cache_equivalent0"
    with pytest.raises(ComparisonError, match="endpoint_px differs") as failure:
        compare_evaluations(
            [base / "gated-max-cardinality-v1-8", base / "gated-max-cardinality-v1-16"],
            tmp_path / "must-not-exist",
            analysis_root=root,
        )
    assert not failure.value.decisions[0]["compatible"]
    assert not (tmp_path / "must-not-exist").exists()
