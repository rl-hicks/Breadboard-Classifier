"""Opt-in analysis of existing A4a outputs; never regenerate evaluation."""

from __future__ import annotations

import base64
import io
import json
import os
from html.parser import HTMLParser
from pathlib import Path

import pytest
from PIL import Image

from breadboard.analysis import analyze_evaluation
from breadboard.inference import _sha256

pytestmark = pytest.mark.skipif(
    os.environ.get("BREADBOARD_ANALYSIS_LOCAL_ASSETS") != "1",
    reason="Opt in to analyzing existing local A4a results and image archives",
)


class EmbeddedImages(HTMLParser):
    def __init__(self):
        super().__init__()
        self.sources = []

    def handle_starttag(self, tag, attrs):
        if tag == "img":
            self.sources.append(dict(attrs)["src"])


@pytest.mark.parametrize("dataset", ["rp170", "external"])
def test_real_saved_evaluation_analysis(tmp_path, dataset):
    defaults = {
        "rp170": "out/a4a-rp170-verified",
        "external": (
            "out/a4a-final-verification/test_external_cache_equivalent0/"
            "gated-max-cardinality-v1-8"
        ),
    }
    source = Path(os.environ.get(f"BREADBOARD_A4A_{dataset.upper()}", defaults[dataset]))
    source_hashes = {
        name: _sha256(source / name)
        for name in ("evaluation.json", "per_image.json", "matches.json")
    }
    original = json.loads((source / "evaluation.json").read_text())
    kwargs = {}
    if dataset == "external":
        kwargs["audit_dir"] = Path(
            os.environ.get(
                "BREADBOARD_AUDIT_DIR",
                "../vision-experiments/outputs/bias-audit-2026-11-21",
            )
        )
    report = analyze_evaluation(source, tmp_path / "analysis", max_overlays=5, **kwargs)
    assert report["metrics"] == original["metrics"]
    assert report["coverage"] == original["coverage"]
    assert report["evaluation_settings"] == original["settings"]
    if dataset == "rp170":
        assert report["failure_counts"] == {
            "false_positive_detections": 0,
            "missed_resistors": 0,
            "matched_localization_failures": 0,
            "unevaluated_dataset_images": 153,
            "unmatched_run_inputs": 1,
        }
        assert report["visualization_counts"] == {"generated": 2}
    else:
        assert report["failure_counts"]["false_positive_detections"] == 4
        assert report["failure_counts"]["missed_resistors"] == 3
        assert report["failure_counts"]["matched_localization_failures"] == 0
        assert report["breakdowns"]["orientation"]["horizontal"]["tp"] == 22
        assert report["breakdowns"]["orientation"]["vertical"]["tp"] == 42
        assert report["breakdowns"]["orientation"]["vertical"]["fn"] == 3
        assert report["capture_metadata"]["status"] == "available"
        groups = report["breakdowns"]["physical_configuration"]
        assert groups["status"] == "inferred" and len(groups["groups"]) == 13
        assert report["visualization_counts"] == {"generated": 5, "not_selected": 62}
    parser = EmbeddedImages()
    parser.feed((tmp_path / "analysis/report.html").read_text())
    assert len(parser.sources) == report["visualization_counts"]["generated"]
    for src in parser.sources:
        assert src.startswith("data:image/png;base64,")
        with Image.open(io.BytesIO(base64.b64decode(src.split(",", 1)[1]))) as image:
            assert image.size == (1024, 412)
    assert {name: _sha256(source / name) for name in source_hashes} == source_hashes
