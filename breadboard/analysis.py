"""Inspect saved A4a decisions without inference, assignment, or rescoring."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from breadboard.inference import _sha256, _write_json
from breadboard.registry import _read_json


class AnalysisError(ValueError):
    """Saved evaluation records are inconsistent or output cannot be created."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AnalysisError(message)


def _finite(value: object) -> bool:
    return (
        isinstance(value, (float, int))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _objects(objects: object, prediction: bool) -> set[str]:
    _require(isinstance(objects, list), "Expected a list of resistor records")
    ids = set()
    for obj in objects:
        _require(isinstance(obj, dict), "Resistor record must be an object")
        identifier = obj.get("id")
        _require(
            isinstance(identifier, str) and bool(identifier) and identifier not in ids,
            "Missing or duplicate resistor ID",
        )
        ids.add(identifier)
        _require(
            obj.get("component_class") == "resistor", "Only resistor records supported"
        )
        points = obj.get("keypoints_xy")
        _require(
            isinstance(points, list)
            and len(points) == 2
            and all(
                isinstance(p, list) and len(p) == 2 and all(_finite(v) for v in p)
                for p in points
            ),
            f"Missing/malformed endpoints for {identifier}",
        )
        if prediction:
            _require(
                _finite(obj.get("confidence")) and 0 <= obj["confidence"] <= 1,
                f"Invalid confidence for {identifier}",
            )
    return ids


def _load(evaluation: Path) -> tuple[dict, list[dict], dict[str, list], dict]:
    report_path = evaluation / "evaluation.json" if evaluation.is_dir() else evaluation
    report = _read_json(report_path)
    _require(
        all(
            isinstance(report.get(k), str) and report[k]
            for k in ("model_id", "dataset_id", "split", "status")
        ),
        "Missing evaluation identifiers/status",
    )
    files = {"evaluation": report_path}
    for kind in ("per_image", "matches"):
        relative = report.get("outputs", {}).get(kind)
        _require(isinstance(relative, str), f"Missing evaluation output: {kind}")
        path = (report_path.parent / relative).resolve()
        _require(
            not Path(relative).is_absolute() and path.is_relative_to(report_path.parent),
            "Evaluation outputs must be inside the source directory",
        )
        files[kind] = path
    per_image, matching = _read_json(files["per_image"]), _read_json(files["matches"])
    _require(
        all(r.get("schema_version") == 1 for r in (report, per_image, matching)),
        "Expected A4a schema_version 1",
    )
    images, matches = per_image.get("images"), matching.get("matches")
    _require(
        isinstance(images, list) and isinstance(matches, list),
        "Missing image or match records",
    )
    settings = report.get("settings", {})
    _require(
        isinstance(settings, dict)
        and _finite(settings.get("endpoint_px"))
        and _finite(settings.get("match_px"))
        and 0 <= settings["endpoint_px"] <= settings["match_px"],
        "Invalid recorded evaluation tolerances",
    )
    _require(
        isinstance(settings.get("matching_policy"), str),
        "Missing recorded matching policy",
    )
    by_name = {}
    for image in images:
        _require(
            isinstance(image, dict) and isinstance(image.get("image"), str),
            "Invalid image record",
        )
        _require(
            image.get("scope") in ("dataset", "run_only")
            and isinstance(image.get("status"), str),
            "Missing image status/scope",
        )
        if image["scope"] == "dataset":
            _require(image["image"] not in by_name, "Duplicate dataset image identity")
            by_name[image["image"]] = image
        else:
            _require(image["status"] != "evaluated", "Run-only input cannot be evaluated")
    grouped = defaultdict(list)
    for match in matches:
        _require(isinstance(match, dict), "Invalid match record")
        image = by_name.get(match.get("image"))
        _require(
            image is not None and image["status"] == "evaluated",
            "Match refers to an unknown or unevaluated image",
        )
        _require(
            match.get("member") == image.get("member")
            and match.get("inference_image_id") == image.get("inference", {}).get("id"),
            "Match/image identity mismatch",
        )
        errors = match.get("endpoint_errors_px")
        _require(
            isinstance(errors, list)
            and len(errors) == 2
            and all(_finite(e) and e >= 0 for e in errors),
            "Missing/invalid saved endpoint errors",
        )
        maximum = max(errors)
        _require(
            match.get("max_endpoint_error_px") == maximum
            and maximum <= settings["match_px"],
            "Saved match error disagrees with recorded distance gate",
        )
        _require(
            match.get("both_within_tolerance") is (maximum <= settings["endpoint_px"]),
            "Saved localization outcome disagrees with endpoint tolerance",
        )
        _require(
            match.get("endpoint_error_order")
            in ("prediction_xy_lexicographic", "prediction_raw_order"),
            "Unknown saved endpoint error order",
        )
        grouped[image["image"]].append(match)
    totals = Counter(tp=0, fp=0, fn=0)
    evaluated = 0
    for image in images:
        if image["status"] != "evaluated":
            _require(
                image.get("metrics") is None, "Unevaluated image has detection metrics"
            )
            continue
        evaluated += 1
        found = grouped[image["image"]]
        pred_ids = _objects([m.get("prediction") for m in found], True)
        truth_ids = _objects([m.get("ground_truth") for m in found], False)
        extra = _objects(image.get("unmatched_predictions"), True)
        missed = _objects(image.get("unmatched_ground_truth"), False)
        _require(
            not (pred_ids & extra or truth_ids & missed),
            "Object appears in both matched and unmatched records",
        )
        counts = dict(tp=len(found), fp=len(extra), fn=len(missed))
        _require(isinstance(image.get("metrics"), dict), "Missing per-image metrics")
        _require(
            all(image["metrics"].get(k) == v for k, v in counts.items()),
            "Per-image counts disagree with saved matches",
        )
        _require(
            image.get("ground_truth_count") == counts["tp"] + counts["fn"],
            "Ground-truth count disagrees with saved annotations",
        )
        _require(
            image["metrics"].get("matched_resistors_with_both_endpoints_within_tolerance")
            == sum(m["both_within_tolerance"] for m in found),
            "Per-image localization count disagrees with matches",
        )
        totals.update(counts)
    if evaluated:
        _require(
            isinstance(report.get("metrics"), dict)
            and all(report["metrics"].get(k) == v for k, v in totals.items()),
            "Aggregate counts disagree with per-image results",
        )
    else:
        _require(
            report.get("metrics") is None,
            "No evaluated images but aggregate metrics exist",
        )
    if evaluated:
        _require(
            report["metrics"].get(
                "matched_resistors_with_both_endpoints_within_tolerance"
            )
            == sum(m["both_within_tolerance"] for m in matches),
            "Aggregate localization count disagrees with saved matches",
        )
    coverage = report.get("coverage", {})
    _require(
        coverage.get("evaluated_images") == evaluated
        and coverage.get("dataset_images") == len(by_name)
        and coverage.get("unevaluated_images") == len(by_name) - evaluated
        and coverage.get("unmatched_run_inputs")
        == sum(i["scope"] == "run_only" for i in images),
        "Coverage disagrees with per-image records",
    )
    sources = {
        kind: {"path": str(path), "sha256": _sha256(path)} for kind, path in files.items()
    }
    return report, images, grouped, sources


def _coordinate_problem(report: dict) -> str | None:
    dataset = report.get("dataset_metadata", {})
    inference = report.get("source_inference", {}).get("metadata", {})
    settings, model = inference.get("settings", {}), inference.get("model_metadata", {})
    size = dataset.get("image_size_wh")
    if not (
        dataset.get("input_space")
        == settings.get("input_space")
        == settings.get("model_space")
        == model.get("input_space")
        == "canonical"
        and size == model.get("image_size_wh")
        and isinstance(size, list)
        and len(size) == 2
        and all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in size)
    ):
        return (
            "Canonical coordinate space/dimensions cannot be verified "
            "from A4a/A3 metadata"
        )
    return None


def _orientation(points: list) -> str:
    # Same geometry and 22.5/67.5 boundaries as evaluate_exact_holes.orientation
    # and audit_user_resistors.inspect_data; no one-resistor-per-image assumption.
    dx, dy = np.abs(np.asarray(points[1]) - points[0])
    if dx == dy == 0:
        return "unknown"
    angle = float(np.degrees(np.arctan2(dy, dx)))
    return "horizontal" if angle <= 22.5 else "vertical" if angle >= 67.5 else "diagonal"


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _audit_metadata(directory: Path | None, report: dict, images: list[dict]) -> dict:
    """Read existing audit records; never infer new physical configurations."""
    result = {
        "status": "unavailable",
        "reason": "No audit metadata supplied",
        "images": {},
        "configuration_status": "unknown",
        "sources": {},
    }
    if directory is None:
        return result
    try:
        import json

        paths = [
            directory / name
            for name in ("data-audit.json", "records.json", "scored-records.json")
        ]
        audit = _read_json(paths[0])
        records, scored = [json.loads(path.read_text()) for path in paths[1:]]
        _require(
            audit["hashes"]["dataset"] == report["dataset_assets"]["images"]["sha256"]
            and audit["hashes"]["annotations"] == report["annotation_sha256"]
            and audit["hashes"]["checkpoint"] == report["checkpoint_sha256"],
            "Audit metadata asset hashes do not match this evaluation",
        )
        _require(
            isinstance(records, list) and isinstance(scored, list),
            "Audit records must be lists",
        )
        originals = {r["image"]: r for r in records}
        scores = {r["image"]: r for r in scored}
        _require(
            len(originals) == len(records) and len(scores) == len(scored),
            "Duplicate audit image names",
        )
        for image in images:
            name = image["image"]
            if image["scope"] != "dataset" or name not in scores or name not in originals:
                continue
            _require(
                originals[name]["sha256"] == image["sha256"],
                f"Audit image checksum mismatch: {name}",
            )
            row = scores[name]
            _require(
                _finite(row.get("brightness"))
                and row["brightness"] == originals[name]["brightness"]
                and 0 <= row["brightness"] <= 255,
                "Invalid audit brightness",
            )
            _require(
                row.get("brightness_group", "unknown") in ("darker", "lighter", "unknown")
                and row.get("region", "unknown")
                in ("left", "middle", "right", "unknown"),
                "Invalid audit capture-condition labels",
            )
            cluster = row.get("cluster")
            _require(
                isinstance(cluster, int)
                and not isinstance(cluster, bool)
                and cluster >= 0,
                "Missing/invalid inferred audit cluster",
            )
            result["images"][name] = {
                "configuration": str(cluster),
                "configuration_status": "inferred",
                "brightness": row["brightness"],
                "brightness_group": row.get("brightness_group", "unknown"),
                "region": row.get("region", "unknown"),
            }
        result.update(
            status="available",
            reason=None,
            configuration_status="inferred",
            sources={p.name: {"path": str(p), "sha256": _sha256(p)} for p in paths},
        )
    except (OSError, ValueError, TypeError, KeyError) as exc:
        result.update(
            status="unavailable", reason=f"{type(exc).__name__}: {exc}", images={}
        )
    return result


def _breakdowns(
    ranked: list[dict], matches: dict, metadata: dict, coordinates_ok: bool
) -> dict:
    orientation = {
        key: dict(ground_truth=0, tp=0, fn=0, within_tolerance=0)
        for key in ("horizontal", "vertical", "diagonal", "unknown")
    }
    confidence = {
        key: dict(predictions=0, tp=0, fp=0, within_tolerance=0)
        for key in ("[0,0.5)", "[0.5,0.75)", "[0.75,0.9)", "[0.9,1]")
    }
    errors = dict(zero=0, positive_within_tolerance=0, exceeds_tolerance=0)
    configurations, brightness, regions = (
        defaultdict(list),
        defaultdict(list),
        defaultdict(list),
    )
    for image in ranked:
        found = matches[image["image"]]
        for match in found:
            key = (
                _orientation(match["ground_truth"]["keypoints_xy"])
                if coordinates_ok
                else "unknown"
            )
            group = orientation[key]
            group["ground_truth"] += 1
            group["tp"] += 1
            group["within_tolerance"] += int(match["both_within_tolerance"])
            error = match["max_endpoint_error_px"]
            errors[
                "zero"
                if error == 0
                else "positive_within_tolerance"
                if match["both_within_tolerance"]
                else "exceeds_tolerance"
            ] += 1
        for truth in image["unmatched_ground_truth"]:
            key = _orientation(truth["keypoints_xy"]) if coordinates_ok else "unknown"
            orientation[key]["ground_truth"] += 1
            orientation[key]["fn"] += 1
        scored = [(m["prediction"], True, m["both_within_tolerance"]) for m in found]
        scored += [(p, False, False) for p in image["unmatched_predictions"]]
        for prediction, matched, within in scored:
            c = prediction["confidence"]
            key = (
                "[0,0.5)"
                if c < 0.5
                else "[0.5,0.75)"
                if c < 0.75
                else "[0.75,0.9)"
                if c < 0.9
                else "[0.9,1]"
            )
            group = confidence[key]
            group["predictions"] += 1
            group["tp" if matched else "fp"] += 1
            group["within_tolerance"] += int(within)
        capture = metadata["images"].get(image["image"], {})
        configurations[capture.get("configuration", "unknown")].append(image)
        brightness[capture.get("brightness_group", "unknown")].append(image)
        regions[capture.get("region", "unknown")].append(image)
    for group in orientation.values():
        group["recall"] = _ratio(group["tp"], group["ground_truth"])
        group["within_tolerance_fraction_of_ground_truth"] = _ratio(
            group["within_tolerance"], group["ground_truth"]
        )
    for group in confidence.values():
        group["precision"] = _ratio(group["tp"], group["predictions"])
        group["within_tolerance_fraction_of_matches"] = _ratio(
            group["within_tolerance"], group["tp"]
        )

    def aggregate(groups):
        output = {}
        for name, rows in sorted(groups.items()):
            counts = {
                key: sum(r["metrics"][key] for r in rows) for key in ("tp", "fp", "fn")
            }
            output[name] = {
                "images": len(rows),
                **counts,
                "precision": _ratio(counts["tp"], counts["tp"] + counts["fp"]),
                "recall": _ratio(counts["tp"], counts["tp"] + counts["fn"]),
                "localization_failures": sum(r["localization_failures"] for r in rows),
            }
        return output

    return {
        "orientation": orientation,
        "confidence": confidence,
        "matched_error_magnitude": errors,
        "unassigned_false_positive_orientation": sum(r["metrics"]["fp"] for r in ranked),
        "unmatched_predictions_without_endpoint_error": sum(
            r["metrics"]["fp"] for r in ranked
        ),
        "physical_configuration": {
            "status": metadata["configuration_status"],
            "groups": aggregate(configurations),
        },
        "capture_conditions": {
            "status": metadata["status"],
            "brightness_group": aggregate(brightness),
            "board_region": aggregate(regions),
        },
        "notes": [
            "Orientation comes from ground-truth geometry; no s"
            "ubgroup FP, precision or F1 is assigned.",
            "Confidence bins describe retained predictions, not"
            " a new threshold sweep; FN has no confidence.",
            "Error bins include matched predictions only and us"
            "e the recorded endpoint tolerance.",
            "Configuration/capture summaries are descriptive im"
            "age-pooled counts, not independent trials.",
            "Unknown groups are not a shared physical configura"
            "tion. No statistical or causal claims.",
        ],
    }


def analyze_evaluation(
    evaluation: str | Path,
    output_dir: str | Path,
    *,
    images_archive: str | Path | None = None,
    hartley_dir: str | Path | None = None,
    audit_dir: str | Path | None = None,
    max_overlays: int = 20,
) -> dict:
    """Write analysis.json, standalone report.html, and verified overlay PNGs.

    Missing image assets or optional capture metadata limit visualization/subgroups
    but do not erase saved evaluation outcomes. No inference/evaluation is run.
    """
    output = Path(output_dir).expanduser().resolve()
    _require(not output.exists(), f"Output already exists: {output}")
    _require(
        isinstance(max_overlays, int)
        and not isinstance(max_overlays, bool)
        and max_overlays >= 0,
        "max_overlays must be a nonnegative integer",
    )
    try:
        report, images, matches, sources = _load(Path(evaluation).expanduser().resolve())
        coordinate_problem = _coordinate_problem(report)
    except (TypeError, KeyError, AttributeError) as exc:
        raise AnalysisError(f"Malformed evaluation metadata: {exc}") from exc
    metadata = _audit_metadata(
        Path(audit_dir).expanduser().resolve() if audit_dir is not None else None,
        report,
        images,
    )
    ranked, predictions, missed, unevaluated = [], [], [], []
    for image in images:
        if image["status"] != "evaluated":
            unevaluated.append(image)
            continue
        found = matches[image["image"]]
        localization = sum(not match["both_within_tolerance"] for match in found)
        maximum = max((match["max_endpoint_error_px"] for match in found), default=None)
        row = dict(
            image,
            localization_failures=localization,
            max_matched_endpoint_error_px=maximum,
        )
        ranked.append(row)
        for match in found:
            predictions.append(
                {
                    "image": image["image"],
                    "prediction_id": match["prediction"]["id"],
                    "ground_truth_id": match["ground_truth"]["id"],
                    "kind": "localization_failure"
                    if not match["both_within_tolerance"]
                    else "within_tolerance",
                    "confidence": match["prediction"]["confidence"],
                    "max_endpoint_error_px": match["max_endpoint_error_px"],
                }
            )
        predictions.extend(
            {
                "image": image["image"],
                "prediction_id": p["id"],
                "ground_truth_id": None,
                "kind": "false_positive",
                "confidence": p["confidence"],
                "max_endpoint_error_px": None,
            }
            for p in image["unmatched_predictions"]
        )
        missed.extend(
            {"image": image["image"], **truth}
            for truth in image["unmatched_ground_truth"]
        )
    ranked.sort(
        key=lambda r: (
            -(r["metrics"]["fp"] + r["metrics"]["fn"]),
            -r["localization_failures"],
            -(r["max_matched_endpoint_error_px"] or 0),
            r["image"],
        )
    )
    predictions.sort(
        key=lambda p: (
            {"false_positive": 0, "localization_failure": 1, "within_tolerance": 2}[
                p["kind"]
            ],
            -(p["max_endpoint_error_px"] or 0),
            -p["confidence"],
            p["image"],
            p["prediction_id"],
        )
    )
    for index, row in enumerate(ranked, 1):
        row["rank"] = index
        row["analysis_id"] = f"image-{index:06d}"
        row["overlay"] = {
            "status": "not_selected",
            "reason": "Outside max_overlays limit",
        }
    summary = {
        "schema_version": 1,
        "model_id": report["model_id"],
        "dataset_id": report["dataset_id"],
        "split": report["split"],
        "evaluation_status": report["status"],
        "metrics": report["metrics"],
        "coverage": report["coverage"],
        "evaluation_settings": report["settings"],
        "source_inference": report["source_inference"],
        "checkpoint_sha256": report["checkpoint_sha256"],
        "annotation_sha256": report["annotation_sha256"],
        "sources": sources,
        "failure_counts": {
            "false_positive_detections": sum(r["metrics"]["fp"] for r in ranked),
            "missed_resistors": len(missed),
            "matched_localization_failures": sum(
                r["localization_failures"] for r in ranked
            ),
            "unevaluated_dataset_images": sum(
                i["scope"] == "dataset" for i in unevaluated
            ),
            "unmatched_run_inputs": sum(i["scope"] == "run_only" for i in unevaluated),
        },
        "ranking_policy": (
            "Images: FP+FN descending, then localization failur"
            "es, then largest matched endpoint error. "
            "Predictions: FP first (confidence descending), the"
            "n localization failures by error, "
            "then within-tolerance matches by error. Unevaluated images are separate."
        ),
        "ranked_images": ranked,
        "ranked_predictions": predictions,
        "missed_resistors": missed,
        "unevaluated_images": unevaluated,
        "breakdowns": _breakdowns(ranked, matches, metadata, coordinate_problem is None),
        "capture_metadata": metadata,
        "coordinate_limitation": coordinate_problem,
        "max_overlays": max_overlays,
        "limitations": [
            "Saved A4a assignments, thresholds and metrics are "
            "preserved; no new matching is performed.",
            "FP and FN can describe an out-of-gate pose; no loc"
            "alization cause or error is invented for unmatched"
            " predictions.",
            "Largest matched errors need not exceed tolerance; "
            "below-threshold/deduplicated predictions are not s"
            "cored errors.",
            "Physical configurations are unknown unless supplie"
            "d; imported audit clusters are inferred, not verif"
            "ied builds.",
            "Repeated captures are not independent physical bui"
            "lds. Differences do not establish overfitting or s"
            "ystematic bias.",
            "No exact-hole accuracy is claimed. Original annota"
            "tion files are unnecessary when A4a contains the s"
            "aved endpoints.",
        ],
        "output_dir": str(output),
        "outputs": {"analysis": "analysis.json", "report": "report.html"},
        "implementation_sha256": _sha256(Path(__file__)),
    }
    if coordinate_problem:
        summary["limitations"].append(coordinate_problem)
    from breadboard._analysis_report import render_analysis

    # Exclusive directory creation protects previous runs, including empty dirs.
    output.mkdir(parents=True, exist_ok=False)
    render_analysis(
        summary,
        report,
        matches,
        output,
        Path(images_archive).expanduser().resolve()
        if images_archive is not None
        else None,
        Path(hartley_dir).expanduser().resolve() if hartley_dir is not None else None,
    )
    _require(
        all(
            _sha256(Path(source["path"])) == source["sha256"]
            for source in sources.values()
        ),
        "Evaluation changed during analysis; output is incomplete, use a stable snapshot",
    )
    _write_json(output / "analysis.json", summary)
    return summary
