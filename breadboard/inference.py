"""A3: registered RF-DETR inference with explicit per-input outcomes.

Hartley's unchanged helpers perform hole mapping/deduplication and drawing.
This module owns orchestration and serialization, not evaluation algorithms.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
from PIL import Image

from breadboard.netlist import Netlist
from breadboard.registry import Registry


class InferenceError(ValueError):
    """Invalid setup/configuration; no run has been started."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise InferenceError(message)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    # Only used inside a newly reserved run directory. Replace our own progress
    # manifest atomically so a reader never observes half-written JSON.
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _settings(entry: dict, confidence: float | None, resolution: int | None) -> dict:
    _require(entry["architecture"] == "rf-detr", "Only RF-DETR is implemented in A3")
    _require(
        entry["input_space"] == "canonical",
        "A3 supports canonical-space RF-DETR checkpoints only",
    )
    _require(entry["classes"] == ["resistor"], "A3 supports the resistor class only")
    kp = entry["keypoints"]
    _require(
        kp["schema"] == "resistor-lead-endpoints-v1"
        and kp["names"] == ["endpoint_0", "endpoint_1"]
        and kp["ordering"] == "x_ascending"
        and kp["interchangeable"],
        "Unsupported resistor keypoint schema",
    )
    from breadboard.rectify import CANONICAL_SIZE

    _require(
        entry["image_size_wh"] == list(CANONICAL_SIZE),
        f"Checkpoint must use the Classifier's canonical {CANONICAL_SIZE} frame",
    )
    defaults = entry["inference"]
    _require(defaults["device"] == "cpu", "A1/A3 support CPU execution only")
    _require(
        defaults["loader"] == "RFDETRKeypointPreview.from_checkpoint",
        "Unsupported checkpoint loading method",
    )
    threshold = defaults["confidence_threshold"] if confidence is None else confidence
    _require(
        type(threshold) in (int, float)
        and math.isfinite(threshold)
        and 0 <= threshold <= 1,
        "Confidence must be a finite number in [0, 1]",
    )
    shape = defaults["resolution_hw"] if resolution is None else [resolution, resolution]
    _require(
        len(shape) == 2
        and all(type(n) is int and n > 0 for n in shape)
        and shape[0] == shape[1]
        and all(n % defaults["resolution_multiple"] == 0 for n in shape),
        f"Resolution must be a positive multiple of {defaults['resolution_multiple']}",
    )
    extras = defaults.get("settings", {})
    threads, seed = extras.get("threads", 2), extras.get("seed", 470)
    _require(type(threads) is int and threads > 0, "threads must be a positive integer")
    _require(
        type(seed) is int and 0 <= seed < 2**31,
        "seed must be a nonnegative int32 integer",
    )
    return dict(
        confidence=float(threshold),
        resolution_hw=shape,
        device="cpu",
        threads=threads,
        seed=seed,
        matches_validated_resolution=shape == defaults["resolution_hw"],
    )


def _load_model(entry: dict, checkpoint: Path, settings: dict) -> Callable:
    # One architecture boundary; a future backend can return the same KeyPoints
    # contract here without changing batch/status handling.
    import torch
    from rfdetr import RFDETRKeypointPreview

    torch.set_num_threads(settings["threads"])
    torch.manual_seed(settings["seed"])
    model = RFDETRKeypointPreview.from_checkpoint(str(checkpoint), device="cpu")
    config = model.model_config
    _require(
        config.num_classes == len(entry["classes"])
        and config.num_keypoints_per_class == [len(entry["keypoints"]["names"])],
        "Loaded checkpoint classes/keypoints disagree with the registry",
    )
    _require(
        config.patch_size * config.num_windows
        == entry["inference"]["resolution_multiple"],
        "Loaded checkpoint resolution constraint disagrees with the registry",
    )

    def predict(image: np.ndarray):
        with torch.inference_mode():
            return model.predict(
                image,
                threshold=settings["confidence"],
                shape=tuple(settings["resolution_hw"]),
                include_source_image=False,
            )

    return predict


def _load_helpers(directory: Path) -> ModuleType:
    path = directory / "helpers.py"
    _require(path.is_file(), f"Missing Hartley helpers: {path}; use --hartley-dir")
    spec = importlib.util.spec_from_file_location("_breadboard_hartley_helpers", path)
    if spec is None or spec.loader is None:
        raise InferenceError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_photo(path: Path) -> np.ndarray:
    from breadboard.rectify import load_photo

    return load_photo(path)


def _normalize(image: np.ndarray):
    from breadboard.rectify import MODEL_DIR, MODEL_NAME, rectify

    # rectify.ensure_model() normally downloads when missing. A3 requires local
    # assets and must never turn a missing normalizer weight into a download.
    path = MODEL_DIR / MODEL_NAME
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing local normalizer checkpoint: {path}; configure BREADBOARD_MODEL_DIR"
        )
    return rectify(image)


def _inputs(inputs: str | Path | Sequence[str | Path]) -> list[dict]:
    values = [inputs] if isinstance(inputs, (str, Path)) else list(inputs)
    _require(bool(values), "Provide at least one image or directory")
    records = []
    for value in values:
        path = Path(value).expanduser().absolute()
        try:
            children = sorted(path.iterdir()) if path.is_dir() else [path]
            if not children:
                records.append({"path": path, "error": "Empty input directory"})
            else:
                records.extend({"path": child} for child in children)
        except OSError as exc:
            records.append({"path": path, "error": str(exc)})
    return records


def _raw_predictions(keypoints: Any, entry: dict) -> list[dict]:
    xy = np.asarray(keypoints.xy)
    if len(xy) == 0:
        return []
    _require(
        xy.shape == (len(xy), len(entry["keypoints"]["names"]), 2)
        and bool(np.isfinite(xy).all()),
        "Invalid predicted keypoint coordinates",
    )
    scores = np.asarray(keypoints.detection_confidence)
    classes = np.asarray(keypoints.class_id)
    _require(
        scores.shape == (len(xy),)
        and bool(np.isfinite(scores).all())
        and bool(((scores >= 0) & (scores <= 1)).all()),
        "Invalid detection confidence",
    )
    _require(
        classes.shape == (len(xy),)
        and np.issubdtype(classes.dtype, np.integer)
        and bool(((classes >= 0) & (classes < len(entry["classes"]))).all()),
        "Predicted class IDs disagree with the registry",
    )
    boxes = keypoints.data.get("xyxy")
    if boxes is not None:
        boxes = np.asarray(boxes)
        _require(
            boxes.shape == (len(xy), 4) and bool(np.isfinite(boxes).all()),
            "Invalid predicted bounding boxes",
        )
    return [
        dict(
            id=f"detection-{i:04d}",
            class_id=int(cid),
            component_class=entry["classes"][cid],
            confidence=float(scores[i]),
            bbox_xyxy=None if boxes is None else boxes[i].tolist(),
            keypoints_xy=points.tolist(),
        )
        for i, (cid, points) in enumerate(zip(classes, xy, strict=True))
    ]


def _process_image(
    record: dict,
    source: dict,
    entry: dict,
    settings: dict,
    predict: Callable,
    helpers: ModuleType | None,
    output: Path,
) -> None:
    stage = "invalid_input"
    try:
        if source.get("error"):
            raise ValueError(source["error"])
        path = source["path"]
        if not path.is_file():
            raise FileNotFoundError(f"Not a regular input file: {path}")
        record["input_sha256"] = _sha256(path)
        image = _load_photo(path)
        record["input_image_size_wh"] = [image.shape[1], image.shape[0]]
        record["normalization"] = {"status": "not_required"}
        if settings["input_space"] == "raw":
            stage = "normalization_error"
            import cv2

            cv2.setRNGSeed(settings["seed"])
            rect = _normalize(image)
            if rect is None:
                record.update(
                    status="normalization_failed",
                    error="No breadboard found",
                    normalization={"status": "failed"},
                )
                return
            record["normalization"] = dict(
                status="accepted" if rect.ok else "rejected",
                confidence=float(rect.confidence),
                oriented=bool(rect.oriented),
                column_margin=float(rect.column_margin),
                photo_to_canonical=np.asarray(rect.photo_to_canonical).tolist(),
            )
            if not rect.ok:
                record.update(
                    status="normalization_rejected",
                    error="Rectifier did not accept orientation/column registration",
                )
                return
            image = rect.canonical
        _require(
            [image.shape[1], image.shape[0]] == entry["image_size_wh"],
            "Image must match the canonical dimensions; no implicit resizing",
        )
        stage = "inference_error"
        keypoints = predict(image)
        detections = _raw_predictions(keypoints, entry)
        stage = "output_error"
        folder = output / "images" / record["id"]
        folder.mkdir(parents=True, exist_ok=False)
        raw = dict(
            schema_version=1,
            image_id=record["id"],
            model_id=entry["id"],
            input_path=record["input_path"],
            input_sha256=record["input_sha256"],
            coordinate_space=entry["input_space"],
            image_size_wh=entry["image_size_wh"],
            keypoint_schema=entry["keypoints"],
            confidence_threshold=settings["confidence"],
            detections=detections,
        )
        _write_json(folder / "raw.json", raw)
        record["outputs"]["raw"] = str((folder / "raw.json").relative_to(output))
        components = None
        if helpers is not None:
            stage = "postprocessing_error"
            components = helpers.keypoints_to_components(entry["classes"], keypoints)
            processed = dict(
                schema_version=1,
                image_id=record["id"],
                is_ground_truth=False,
                partial=True,
                coordinate_space="canonical",
                board="WB-102",
                method=(
                    "Hartley nearest-hole snapping; "
                    "highest-confidence unordered-pair deduplication"
                ),
                components=[component.to_json() for component in components],
            )
            stage = "output_error"
            _write_json(folder / "processed.json", processed)
            record["outputs"]["processed"] = str(
                (folder / "processed.json").relative_to(output)
            )
            if settings["circuit_json"]:
                netlist = Netlist(
                    components=components,
                    name=f"Predicted partial resistor netlist: {path.name}",
                )
                _write_json(folder / "netlist.json", json.loads(netlist.to_json()))
                record["outputs"]["netlist"] = str(
                    (folder / "netlist.json").relative_to(output)
                )
        if settings["visualize"] and helpers is not None:
            stage = "visualization_error"
            # Existing annotators may not handle an empty pose collection.
            annotated = (
                helpers.draw_keypoints(image, keypoints) if detections else image.copy()
            )
            Image.fromarray(annotated).save(folder / "annotated.png")
            record["outputs"]["annotated"] = str(
                (folder / "annotated.png").relative_to(output)
            )
            holes = helpers.draw_components(
                components, res=np.array(entry["image_size_wh"])
            )
            Image.fromarray(holes).save(folder / "holes.png")
            record["outputs"]["holes"] = str((folder / "holes.png").relative_to(output))
        record.update(
            status="success",
            detection_count=len(detections),
            component_count=None if components is None else len(components),
        )
    except Exception as exc:  # noqa: BLE001 -- report one image failure; continue the batch
        record.update(status=stage, error=f"{type(exc).__name__}: {exc}")


def _finish(report: dict) -> None:
    counts = Counter(record["status"] for record in report["images"])
    succeeded = counts["success"]
    report["summary"] = dict(
        total=len(report["images"]),
        succeeded=succeeded,
        failed=len(report["images"]) - succeeded,
        statuses=dict(counts),
    )
    report["status"] = (
        "complete"
        if succeeded == len(report["images"])
        else "partial_failure"
        if succeeded
        else "failed"
    )


def run_inference(
    model_id: str,
    inputs: str | Path | Sequence[str | Path],
    output_dir: str | Path,
    *,
    input_space: str = "raw",
    confidence: float | None = None,
    resolution: int | None = None,
    visualize: bool = False,
    circuit_json: bool = False,
    registry: Registry | None = None,
    hartley_dir: str | Path | None = None,
) -> dict:
    """Load once, process a deterministic input list, return/write the run manifest.

    Setup errors raise before creating output. Runtime initialization/image errors
    are recorded in run.json. Existing output directories (even empty) are refused.
    Directories are expanded one level; all children, including invalid files and
    subdirectories, receive a status. Raw files contain unsnapped predictions above
    the requested model confidence threshold, in the model's canonical pixel frame.
    """
    registry = registry if registry is not None else Registry()
    entry = registry.get_model(model_id)
    settings = _settings(entry, confidence, resolution)
    _require(input_space in ("raw", "canonical"), "input_space must be raw or canonical")
    settings.update(
        input_space=input_space,
        model_space=entry["input_space"],
        visualize=visualize,
        circuit_json=circuit_json,
    )
    output = Path(output_dir).expanduser().absolute()
    _require(
        not output.exists(), f"Output already exists: {output}; choose a new directory"
    )
    sources = _inputs(inputs)
    checks = registry.check_assets("model", model_id)
    failures = [f"{c.asset}: {c.status}: {c.detail}" for c in checks if not c.ok]
    _require(not failures, "; ".join(failures))
    checkpoint = next(c.path for c in checks if c.asset == "checkpoint")
    if checkpoint is None:
        raise InferenceError("Checkpoint root is not configured")
    hartley = (
        Path(
            hartley_dir
            or os.environ.get("BREADBOARD_HARTLEY_DIR")
            or Path(__file__).resolve().parents[2] / "resistor-pose-inference"
        )
        .expanduser()
        .absolute()
    )
    report = dict(
        schema_version=1,
        status="running",
        started_at=datetime.now(timezone.utc).isoformat(),
        model_id=model_id,
        architecture=entry["architecture"],
        checkpoint=dict(
            path=str(checkpoint), sha256=entry["assets"]["checkpoint"]["sha256"]
        ),
        model_metadata=entry,
        settings=settings,
        output_dir=str(output),
        image_pixel_frame="EXIF-transposed RGB; matrix starts in this pixel frame",
        images=[
            dict(
                id=f"{i:06d}",
                input_path=str(source["path"]),
                status="pending",
                outputs={},
                error=None,
            )
            for i, source in enumerate(sources)
        ],
    )
    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / "run.json", report)
    try:
        helpers = _load_helpers(hartley) if visualize or circuit_json else None
        if helpers is not None:
            report["hartley_helpers"] = dict(
                path=str(hartley / "helpers.py"), sha256=_sha256(hartley / "helpers.py")
            )
        predict = _load_model(entry, checkpoint, settings)
        report["versions"] = {
            name: importlib.metadata.version(name)
            for name in ("rfdetr", "torch", "supervision", "numpy", "pillow")
        }
    except Exception as exc:  # noqa: BLE001 -- persist runtime initialization failures
        report["error"] = f"{type(exc).__name__}: {exc}"
        for record in report["images"]:
            record.update(status="initialization_error", error=report["error"])
        _finish(report)
        _write_json(output / "run.json", report)
        return report
    for record, source in zip(report["images"], sources, strict=True):
        _process_image(record, source, entry, settings, predict, helpers, output)
        _write_json(output / "run.json", report)
    _finish(report)
    _write_json(output / "run.json", report)
    return report
