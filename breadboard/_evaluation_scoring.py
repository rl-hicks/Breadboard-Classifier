"""Adapters around the existing vision-experiments resistor scoring functions.

The original script is imported without executing its inference/main entry point.
Gated assignment and endpoint-order ties are corrected in the named new policy.
The historical policy calls the original functions with unmodified inputs.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from types import ModuleType

import numpy as np
from scipy.optimize import linear_sum_assignment

POLICIES = ("gated-max-cardinality-v1", "legacy-hungarian-postgate-v1")


def load_legacy(experiments_dir: str | Path | None = None) -> tuple[ModuleType, Path]:
    root = Path(
        experiments_dir
        or os.environ.get("BREADBOARD_EXPERIMENTS_DIR")
        or Path(__file__).resolve().parents[2] / "vision-experiments"
    )
    source = (root / "scripts" / "evaluate_resistors.py").resolve()
    if not source.is_file():
        raise ValueError(
            f"Missing existing evaluation helpers: {source}; supply experiments_dir "
            "or BREADBOARD_EXPERIMENTS_DIR"
        )
    spec = importlib.util.spec_from_file_location("_breadboard_legacy_evaluation", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, source


def _canonical_points(points: np.ndarray) -> np.ndarray:
    """Stable endpoint ordering makes legacy equal-sum ties order-independent."""
    return np.array([sorted(pair.tolist()) for pair in points], dtype=float).reshape(
        -1, 2, 2
    )


def assign_matches(
    pred: np.ndarray,
    truth: np.ndarray,
    gate: float,
    policy: str,
    legacy: ModuleType,
) -> tuple[list[tuple[int, int, np.ndarray]], set[int], set[int]]:
    if policy not in POLICIES:
        raise ValueError(f"Unknown matching policy: {policy}")
    if policy == POLICIES[1] or not len(pred) or not len(truth):
        return legacy.assign_matches(pred, truth, gate)

    pred, truth = _canonical_points(pred), _canonical_points(truth)
    costs = np.array(
        [[max(legacy.endpoint_distances(p, t)) for t in truth] for p in pred]
    )
    # A forbidden edge costs more than *all* valid edges combined. Hungarian
    # assignment therefore maximizes valid cardinality first, then minimizes
    # distance. The rectangular assignment also handles unequal object counts.
    penalty = min(len(pred), len(truth)) + 1
    constrained = np.where(costs <= gate, costs / max(gate, 1.0), penalty)
    rows, cols = linear_sum_assignment(constrained)
    matches = [
        (i, j, legacy.endpoint_distances(pred[i], truth[j]))
        for i, j in zip(rows.tolist(), cols.tolist(), strict=True)
        if costs[i, j] <= gate
    ]
    return (
        matches,
        set(range(len(pred))) - {m[0] for m in matches},
        set(range(len(truth))) - {m[1] for m in matches},
    )


def metrics(
    tp: int, fp: int, fn: int, errors: list[float], close: int, legacy: ModuleType
) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0,
        "endpoint_error": legacy.finite_stats(errors),
        "matched_resistors_with_both_endpoints_within_tolerance": close,
        "both_endpoints_within_tolerance_percent": 100 * close / tp if tp else None,
    }


def score_image(
    detections: list[dict], truth: list[dict], settings: dict, legacy: ModuleType
) -> tuple[dict, list[dict]]:
    eligible = [d for d in detections if d["confidence"] >= settings["confidence"]]
    points = np.array([d["keypoints_xy"] for d in eligible], dtype=float).reshape(
        -1, 2, 2
    )
    if settings["matching_policy"] == POLICIES[0]:
        points = _canonical_points(points)
    scores = np.array([d["confidence"] for d in eligible], dtype=float)
    keep = legacy.deduplicate(points, scores, settings["dedup_px"]).tolist()
    predictions = [eligible[i] for i in keep]
    true = np.array([t["keypoints_xy"] for t in truth], dtype=float).reshape(-1, 2, 2)
    matched, extra, missed = assign_matches(
        points[keep], true, settings["match_px"], settings["matching_policy"], legacy
    )
    matches = [
        {
            "endpoint_error_order": (
                "prediction_xy_lexicographic"
                if settings["matching_policy"] == POLICIES[0]
                else "prediction_raw_order"
            ),
            "prediction": predictions[i],
            "ground_truth": truth[j],
            "endpoint_errors_px": errors.tolist(),
            "max_endpoint_error_px": float(max(errors)),
            "both_within_tolerance": bool(max(errors) <= settings["endpoint_px"]),
        }
        for i, j, errors in matched
    ]
    errors = [error for match in matches for error in match["endpoint_errors_px"]]
    result = {
        "metrics": metrics(
            len(matched),
            len(extra),
            len(missed),
            errors,
            sum(m["both_within_tolerance"] for m in matches),
            legacy,
        ),
        "raw_detection_count": len(detections),
        "scored_detection_count": len(predictions),
        "below_confidence_ids": [
            d["id"] for d in detections if d["confidence"] < settings["confidence"]
        ],
        "deduplicated_prediction_ids": [
            d["id"] for i, d in enumerate(eligible) if i not in keep
        ],
        "unmatched_predictions": [predictions[i] for i in sorted(extra)],
        "unmatched_ground_truth": [truth[i] for i in sorted(missed)],
    }
    return result, matches
