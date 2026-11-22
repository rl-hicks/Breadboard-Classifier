"""Evaluate saved A3 predictions against A2 datasets without running inference.

Metrics cover evaluable images only. Every image in the selected split remains
in coverage; unavailable predictions are never interpreted as zero detections.
"""

from __future__ import annotations

import hashlib
import io
import math
import platform
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from types import ModuleType

import numpy as np
from PIL import Image

from breadboard._evaluation_scoring import POLICIES, load_legacy, metrics, score_image
from breadboard.inference import _sha256, _write_json
from breadboard.registry import Registry, _read_json


class EvaluationError(ValueError):
    """An incompatible run, dataset, configuration, or output location."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise EvaluationError(message)


def _number(value: object, name: str, lower: float = 0, upper: float = math.inf) -> float:
    _require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and lower <= value <= upper,
        f"{name} must be finite and between {lower} and {upper}",
    )
    return float(value)


def _points(value: object, size: list[int] | None = None) -> list:
    points = np.asarray(value)
    _require(points.dtype.kind in "fiu", "Endpoint coordinates must be numbers")
    points = points.astype(float)
    _require(
        points.shape == (2, 2) and bool(np.isfinite(points).all()),
        "Expected two finite xy endpoints",
    )
    if size is not None:
        _require(
            bool(((points >= 0) & (points < np.array(size))).all()),
            "Annotation endpoints are outside the image",
        )
    return points.tolist()


def _external_truth(record: dict, size: list[int]) -> list[dict]:
    _require(
        [record.get("width_px"), record.get("height_px")] == size,
        "Annotation image dimensions disagree with the registry",
    )
    _require(
        not ("resistors" in record and "endpoints" in record),
        "Ambiguous annotation: both resistors and endpoints",
    )
    objects = record.get("resistors")
    if objects is None:
        _require("endpoints" in record, "Missing resistor endpoint annotations")
        objects = [record]
    _require(isinstance(objects, list), "resistors must be a list (empty for negatives)")
    result = []
    for index, obj in enumerate(objects):
        _require(isinstance(obj, dict), "Each resistor annotation must be an object")
        label = obj.get("resistor", {}).get("label", obj.get("label", "resistor"))
        _require(label == "resistor", f"Unsupported annotation class: {label}")
        endpoints = obj["endpoints"]
        points = _points([[p["x_px"], p["y_px"]] for p in endpoints], size)
        identifier = obj.get("id", f"resistor-{index}")
        _require(
            isinstance(identifier, str) and bool(identifier),
            "Ground-truth IDs must be nonempty strings",
        )
        result.append(
            {"id": identifier, "component_class": "resistor", "keypoints_xy": points}
        )
    _require(len({r["id"] for r in result}) == len(result), "Duplicate ground-truth IDs")
    return result


def _dataset_images(
    dataset: dict, split: str, archive: Path, annotations: Path, legacy: ModuleType
) -> list[dict]:
    external = dataset["annotation_format"] == "resistor-endpoint-json"
    _require(
        external or dataset["annotation_format"] == "yolo-pose-2x3",
        "Unsupported annotation format",
    )
    annotation_records = {}
    if external:
        _require(split == "unsplit", "Endpoint JSON supports the registered unsplit set")
        data = _read_json(annotations)
        _require(
            isinstance(data.get("images"), list), "annotations.images must be a list"
        )
        for record in data["images"]:
            _require(
                isinstance(record, dict) and isinstance(record.get("image"), str),
                "Each annotation requires an image name",
            )
            name = record["image"]
            _require(
                name not in annotation_records, f"Duplicate annotation image: {name}"
            )
            annotation_records[name] = record

    size = dataset["image_size_wh"]
    result = []
    with zipfile.ZipFile(archive) as z:
        # Unlike candidate_images(), include images with missing labels in coverage.
        members = sorted(
            name
            for name in z.namelist()
            if Path(name).suffix.lower() in legacy.IMAGE_EXTS
            and not Path(name).name.startswith("._")
            and "__MACOSX" not in Path(name).parts
            and (external or Path(name).parts[-3:-1] == ("images", split))
        )
        _require(
            len(members) == dataset["splits"][split],
            "Archive image count disagrees with the registered split",
        )
        names = [Path(name).name for name in members]
        _require(len(set(names)) == len(names), "Ambiguous/duplicate dataset image names")
        _require(
            not external or not (set(annotation_records) - set(names)),
            "Annotations refer to images outside the selected dataset",
        )
        for member in members:
            row = {
                "image": Path(member).name,
                "member": member,
                "sha256": None,
                "ground_truth": None,
                "annotation_error": None,
            }
            try:
                payload = z.read(member)
                row["sha256"] = hashlib.sha256(payload).hexdigest()
                with Image.open(io.BytesIO(payload)) as image:
                    _require(
                        list(image.size) == size,
                        "Dataset image dimensions disagree with registry",
                    )
                    # A3 transposes EXIF before predicting. These annotations describe
                    # the archive pixel frame; do not silently rotate the labels.
                    _require(
                        image.getexif().get(274, 1) == 1,
                        "Oriented EXIF image needs an explicit annotation transform",
                    )
                    image.load()
                if external:
                    _require(
                        row["image"] in annotation_records,
                        "Missing image annotation record",
                    )
                    row["ground_truth"] = _external_truth(
                        annotation_records[row["image"]], size
                    )
                else:
                    label = str(
                        Path(member.replace("/images/", "/labels/")).with_suffix(".txt")
                    )
                    for line in z.read(label).decode("utf-8").splitlines():
                        if not line.strip():
                            continue
                        fields = np.array([float(x) for x in line.split()])
                        _require(
                            len(fields) == 11 and bool(np.isfinite(fields).all()),
                            "Expected 11 finite YOLO-pose fields",
                        )
                        _require(
                            fields[0] == 0
                            and fields[7] in (1, 2)
                            and fields[10] in (1, 2),
                            "Expected class 0 and two annotated endpoints",
                        )
                        _require(
                            bool(((fields[1:5] >= 0) & (fields[1:5] <= 1)).all()),
                            "Invalid normalized YOLO bounding box",
                        )
                    truth = legacy.read_labels(z, member, tuple(size))
                    row["ground_truth"] = [
                        {
                            "id": f"resistor-{i}",
                            "component_class": "resistor",
                            "keypoints_xy": _points(points, size),
                        }
                        for i, points in enumerate(truth)
                    ]
            except (
                ValueError,
                TypeError,
                KeyError,
                AttributeError,
                OSError,
                zipfile.BadZipFile,
            ) as exc:
                row["annotation_error"] = f"{type(exc).__name__}: {exc}"
            result.append(row)
    expected = dataset.get("annotation_counts", {}).get(split)
    if expected is not None and all(row["annotation_error"] is None for row in result):
        _require(
            sum(len(row["ground_truth"]) for row in result) == expected,
            "Annotation count disagrees with the registry",
        )
    return result


def _validate_run(run: dict, model: dict, dataset: dict) -> None:
    _require(run.get("schema_version") == 1, "Expected A3 run schema_version 1")
    _require(
        run.get("status") in ("complete", "partial_failure", "failed", "running"),
        "Unknown inference run status",
    )
    _require(
        run.get("architecture") == model["architecture"] == "rf-detr",
        "A4a supports the registered RF-DETR resistor model",
    )
    _require(
        model["classes"] == ["resistor"]
        and model["keypoints"]["interchangeable"]
        and len(model["keypoints"]["names"]) == 2,
        "A4a requires two interchangeable resistor endpoints",
    )
    _require(isinstance(run.get("checkpoint"), dict), "checkpoint must be an object")
    _require(
        run.get("checkpoint", {}).get("sha256")
        == model["assets"]["checkpoint"]["sha256"],
        "Checkpoint checksum mismatch",
    )
    snapshot = run.get("model_metadata", {})
    _require(isinstance(snapshot, dict), "model_metadata must be an object")
    for key in (
        "id",
        "architecture",
        "classes",
        "keypoints",
        "input_space",
        "image_size_wh",
    ):
        _require(snapshot.get(key) == model[key], f"Run model metadata differs: {key}")
    settings = run.get("settings", {})
    _require(isinstance(settings, dict), "run.settings must be an object")
    _require(
        settings.get("input_space")
        == settings.get("model_space")
        == dataset["input_space"]
        == "canonical",
        "Coordinate systems incompatible: canonical dataset inputs required; "
        "raw-photo correspondence/transforms are not independently established",
    )
    _number(settings.get("confidence"), "Saved confidence", 0, 1)
    resolution = settings.get("resolution_hw")
    _require(
        isinstance(resolution, list)
        and len(resolution) == 2
        and all(
            isinstance(v, int)
            and not isinstance(v, bool)
            and v > 0
            and v % model["inference"]["resolution_multiple"] == 0
            for v in resolution
        ),
        "Invalid recorded inference resolution",
    )
    records = run.get("images")
    _require(isinstance(records, list), "run.images must be a list")
    ids = set()
    for record in records:
        _require(isinstance(record, dict), "Run image record must be an object")
        identifier = record.get("id")
        _require(
            isinstance(identifier, str) and bool(identifier) and identifier not in ids,
            "Missing/duplicate inference image ID",
        )
        ids.add(identifier)
        _require(
            isinstance(record.get("input_path"), str)
            and isinstance(record.get("status"), str)
            and isinstance(record.get("outputs"), dict),
            f"Malformed run image record: {identifier}",
        )


def _raw_predictions(
    root: Path, record: dict, row: dict, model: dict, run: dict
) -> tuple[dict, Path]:
    relative = record["outputs"].get("raw")
    _require(isinstance(relative, str) and bool(relative), "No saved raw predictions")
    path = (root / relative).resolve()
    _require(
        path.is_relative_to(root) and not Path(relative).is_absolute(),
        "Raw prediction path must be relative and inside the inference run",
    )
    raw = _read_json(path)
    expected = {
        "schema_version": 1,
        "image_id": record["id"],
        "model_id": run["model_id"],
        "input_path": record["input_path"],
        "input_sha256": row["sha256"],
        "coordinate_space": "canonical",
        "image_size_wh": model["image_size_wh"],
        "keypoint_schema": model["keypoints"],
        "confidence_threshold": run["settings"]["confidence"],
    }
    for key, value in expected.items():
        _require(raw.get(key) == value, f"Raw prediction metadata mismatch: {key}")
    _require(
        record.get("input_image_size_wh") == model["image_size_wh"],
        "Inference input dimensions disagree with dataset",
    )
    _require(isinstance(raw.get("detections"), list), "detections must be a list")
    ids = set()
    for detection in raw["detections"]:
        _require(isinstance(detection, dict), "Detection must be an object")
        identifier = detection.get("id")
        _require(
            isinstance(identifier, str) and bool(identifier) and identifier not in ids,
            "Missing/duplicate detection ID",
        )
        ids.add(identifier)
        _require(
            detection.get("class_id") == 0
            and detection.get("component_class") == "resistor",
            "Unsupported prediction class",
        )
        _number(
            detection.get("confidence"),
            "Detection confidence",
            run["settings"]["confidence"],
            1,
        )
        _points(detection.get("keypoints_xy"))
        box = detection.get("bbox_xyxy")
        if box is not None:
            _require(isinstance(box, list) and len(box) == 4, "Expected xyxy box or null")
            for coordinate in box:
                _number(coordinate, "Bounding-box coordinate", -math.inf)
            _require(box[0] <= box[2] and box[1] <= box[3], "Inverted bounding box")
        # Predictions may legitimately fall outside the image. Do not clip or
        # reject them as ground truth; their actual errors must be measured.
    return raw, path


def evaluate_run(
    inference_run: str | Path,
    dataset_id: str,
    output_dir: str | Path,
    *,
    split: str,
    match_px: float,
    endpoint_px: float = 8.0,
    dedup_px: float = 8.0,
    confidence: float | None = None,
    matching_policy: str = POLICIES[0],
    annotations: str | Path | None = None,
    registry: Registry | None = None,
    experiments_dir: str | Path | None = None,
) -> dict:
    """Save schema-v1 evaluation.json, per_image.json, and matches.json.

    annotations optionally locates the registered annotation asset (the ZIP for
    RP170). Its checksum must match A2; register revised labels as a new dataset.
    Confidence may increase the saved run's threshold, never decrease it.
    No checkpoint file or original loose input photographs need to be available.
    Raises EvaluationError/RegistryError/OSError for setup failures; image failures
    are retained in the returned report's coverage and in per_image.json.
    """
    output = Path(output_dir).expanduser().resolve()
    _require(not output.exists(), f"Output already exists: {output}")
    run_path = Path(inference_run).expanduser().resolve()
    if run_path.is_dir():
        run_path /= "run.json"
    source_run_sha = _sha256(run_path)
    run = _read_json(run_path)
    registry = registry or Registry()
    _require(isinstance(run.get("model_id"), str), "Run is missing model_id")
    model = registry.get_model(run["model_id"])
    dataset = registry.get_dataset(dataset_id)
    problems = registry.compatibility(model["id"], dataset_id)
    _require(not problems, "; ".join(problems))
    _require(split in dataset["splits"], f"Unknown dataset split: {split!r}")
    _validate_run(run, model, dataset)
    settings = {
        "confidence": _number(
            run["settings"]["confidence"] if confidence is None else confidence,
            "Evaluation confidence",
            run["settings"]["confidence"],
            1,
        ),
        "match_px": _number(match_px, "Match gate"),
        "endpoint_px": _number(endpoint_px, "Endpoint tolerance", 0, match_px),
        "dedup_px": _number(dedup_px, "Deduplication tolerance"),
        "matching_policy": matching_policy,
        "endpoint_order_policy": (
            "lexicographic-then-minimum-sum-unordered-v1"
            if matching_policy == POLICIES[0]
            else "legacy-minimum-sum-unordered-v1"
        ),
        "deduplication_policy": (
            "lexicographic-legacy-confidence-first-both-strictly-below-v1"
            if matching_policy == POLICIES[0]
            else "legacy-confidence-first-both-strictly-below-v1"
        ),
    }
    _require(matching_policy in POLICIES, f"Unknown matching policy: {matching_policy}")
    legacy, helper_path = load_legacy(experiments_dir)
    asset_paths = {}
    annotation_key = dataset["annotation_asset"]
    for check in registry.check_assets("dataset", dataset_id):
        if annotations is not None and check.asset == annotation_key:
            path = Path(annotations).expanduser().resolve()
            _require(
                _sha256(path) == dataset["assets"][annotation_key]["sha256"],
                "Annotation override checksum differs from registered asset",
            )
            asset_paths[check.asset] = path
        else:
            _require(
                check.ok, f"Dataset asset {check.asset}: {check.status}: {check.detail}"
            )
            asset_paths[check.asset] = check.path
    rows = _dataset_images(
        dataset, split, asset_paths["images"], asset_paths[annotation_key], legacy
    )

    by_name = {row["image"]: row for row in rows}
    by_hash = defaultdict(list)
    for row in rows:
        if row["sha256"] is not None:
            by_hash[row["sha256"]].append(row["image"])
    inputs = defaultdict(list)
    per_image = []
    for record in run["images"]:
        name = Path(record["input_path"]).name
        candidates = by_hash.get(record.get("input_sha256"), [])
        if name in by_name:
            inputs[name].append(record)
        elif len(candidates) == 1:
            inputs[candidates[0]].append(record)
        else:
            per_image.append(
                {
                    "scope": "run_only",
                    "image": name,
                    "status": "unmatched_run_input",
                    "error": "No unique identity in selected dataset split",
                    "inference": record,
                    "metrics": None,
                }
            )

    all_matches = []
    for row in rows:
        records = inputs[row["image"]]
        item = {k: row[k] for k in ("image", "member", "sha256")}
        item.update(
            {
                "scope": "dataset",
                "status": "not_evaluated",
                "error": None,
                "ground_truth_count": (
                    len(row["ground_truth"]) if row["ground_truth"] is not None else None
                ),
                "inference": records[0] if len(records) == 1 else None,
                "inference_ids": [r["id"] for r in records],
                "ambiguous_inference_records": records if len(records) > 1 else [],
                "metrics": None,
            }
        )
        per_image.append(item)
        if row["annotation_error"]:
            item.update(status="annotation_error", error=row["annotation_error"])
            continue
        if not records:
            item.update(status="missing_inference", error="No input in source run")
            continue
        if len(records) != 1:
            item.update(
                status="ambiguous_inference",
                error="Multiple run inputs refer to the same dataset image",
            )
            continue
        record = records[0]
        if record["status"] not in (
            "success",
            "postprocessing_error",
            "visualization_error",
            "output_error",
        ):
            item.update(
                status="failed_inference",
                error=f"{record['status']}: {record.get('error')}",
            )
            continue
        if record.get("input_sha256") != row["sha256"]:
            item.update(
                status="identity_error",
                error="Input byte checksum differs from the dataset image",
            )
            continue
        try:
            raw, raw_path = _raw_predictions(run_path.parent, record, row, model, run)
            result, matches = score_image(
                raw["detections"], row["ground_truth"], settings, legacy
            )
            item.update(result)
            item.update(
                status="evaluated",
                raw_predictions={"path": str(raw_path), "sha256": _sha256(raw_path)},
            )
            all_matches.extend(
                {
                    "image": row["image"],
                    "member": row["member"],
                    "inference_image_id": record["id"],
                    **match,
                }
                for match in matches
            )
        except (ValueError, TypeError, KeyError, AttributeError, OSError) as exc:
            item.update(
                status="invalid_predictions", error=f"{type(exc).__name__}: {exc}"
            )

    evaluated = [item for item in per_image if item["status"] == "evaluated"]
    counts = {
        key: sum(item["metrics"][key] for item in evaluated) for key in ("tp", "fp", "fn")
    }
    errors = [value for match in all_matches for value in match["endpoint_errors_px"]]
    aggregate = (
        metrics(
            **counts,
            errors=errors,
            close=sum(match["both_within_tolerance"] for match in all_matches),
            legacy=legacy,
        )
        if evaluated
        else None
    )
    coverage = {
        "dataset_images": len(rows),
        "evaluated_images": len(evaluated),
        "unevaluated_images": len(rows) - len(evaluated),
        "evaluated_fraction": len(evaluated) / len(rows) if rows else 0.0,
        "known_ground_truth_in_unevaluated_images": sum(
            item["ground_truth_count"] or 0
            for item in per_image
            if item["scope"] == "dataset" and item["status"] != "evaluated"
        ),
        "unknown_ground_truth_images": sum(
            item["scope"] == "dataset" and item["ground_truth_count"] is None
            for item in per_image
        ),
        "run_inputs": len(run["images"]),
        "unmatched_run_inputs": sum(item["scope"] == "run_only" for item in per_image),
        "source_image_statuses": dict(Counter(r["status"] for r in run["images"])),
        "evaluation_statuses": dict(Counter(item["status"] for item in per_image)),
    }
    report = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": (
            "complete"
            if len(evaluated) == len(rows) and not coverage["unmatched_run_inputs"]
            else "partial"
            if evaluated
            else "no_evaluable_images"
        ),
        "model_id": model["id"],
        "dataset_id": dataset_id,
        "split": split,
        "checkpoint_sha256": run["checkpoint"]["sha256"],
        "annotation_sha256": dataset["assets"][annotation_key]["sha256"],
        "dataset_assets": {
            key: {"path": str(path), "sha256": dataset["assets"][key]["sha256"]}
            for key, path in asset_paths.items()
        },
        "source_inference": {
            "path": str(run_path),
            "sha256": source_run_sha,
            "metadata": {k: v for k, v in run.items() if k != "images"},
        },
        "dataset_metadata": dataset,
        "settings": settings,
        "scoring_source": {"path": str(helper_path), "sha256": _sha256(helper_path)},
        "implementation_sources": {
            name: _sha256(Path(__file__).with_name(name))
            for name in ("evaluation.py", "_evaluation_scoring.py")
        },
        "versions": {
            "python": platform.python_version(),
            **{name: version(name) for name in ("numpy", "scipy", "pillow")},
        },
        "metrics_scope": "evaluated_images_only",
        "coverage": coverage,
        "metrics": aggregate,
        "exact_hole_accuracy": None,
        "limitations": [
            "Pixel endpoint metrics are not physical-hole or electrical-node accuracy.",
            "Physical-build split independence is not established.",
            "Missing/failed images affect coverage; no detection scores are invented.",
        ],
        "output_dir": str(output),
        "outputs": {
            "evaluation": "evaluation.json",
            "per_image": "per_image.json",
            "matches": "matches.json",
        },
    }
    _require(
        _sha256(run_path) == source_run_sha,
        "Source inference run changed during evaluation; retry a stable snapshot",
    )
    # Exclusive creation also protects against races after the initial check.
    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / "per_image.json", {"schema_version": 1, "images": per_image})
    _write_json(output / "matches.json", {"schema_version": 1, "matches": all_matches})
    _write_json(output / "evaluation.json", report)
    return report
