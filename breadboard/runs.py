"""Read-only discovery of A3/A4 artifacts; no index, assets, or model loading."""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from pathlib import Path

from breadboard.analysis import _load as _load_analysis_inputs
from breadboard.inference import _sha256
from breadboard.registry import _read_json, validate_manifest

MANIFESTS = {
    "run.json": "inference",
    "evaluation.json": "evaluation",
    "analysis.json": "analysis",
}
_EXCLUDED = {".git", ".venv", "venv", "__pycache__", "node_modules"}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _digest(value: object) -> bool:
    return isinstance(value, str) and bool(re.fullmatch("[0-9a-fA-F]{64}", value))


def _relative_file(folder: Path, relative: object) -> Path:
    _require(isinstance(relative, str) and bool(relative), "Missing output path")
    path = (folder / relative).resolve()
    _require(
        not Path(relative).is_absolute() and path.is_relative_to(folder.resolve()),
        f"Output escapes run directory: {relative}",
    )
    return path


def load_evaluation(path: str | Path) -> tuple[dict, list[dict], dict, dict]:
    """Reuse A4b's saved-record validation, returning its report/images/matches/hashes."""
    path = Path(path).expanduser().resolve()
    try:
        result = _load_analysis_inputs(path)
        # Reject JSON NaN/Infinity even in metadata not needed by A4b.
        json.dumps(result, allow_nan=False)
        return result
    except (ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"Invalid evaluation {path}: {exc}") from exc


def _base(path: Path, kind: str) -> dict:
    return {
        "location": str(path.parent),
        "manifest": str(path),
        "type": kind,
        "record_status": "valid",
        "status": None,
        "issues": [],
        "model_id": None,
        "architecture": None,
        "checkpoint_sha256": None,
        "dataset_id": None,
        "split": None,
        "inference_settings": None,
        "evaluation_settings": None,
        "images_processed": None,
        "images_evaluated": None,
        "coverage": None,
        "metrics": None,
    }


def _inference(record: dict, data: dict, path: Path) -> None:
    _require(
        isinstance(data.get("model_id"), str) and bool(data["model_id"]),
        "Missing model_id",
    )
    _require(isinstance(data.get("architecture"), str), "Missing architecture")
    _require(
        _digest(data.get("checkpoint", {}).get("sha256")),
        "Missing/invalid checkpoint checksum",
    )
    _require(isinstance(data.get("settings"), dict), "Missing inference settings")

    model = data.get("model_metadata")
    validate_manifest({"schema_version": 1, "models": [model], "datasets": []})
    _require(
        model["id"] == data["model_id"]
        and model["architecture"] == data["architecture"]
        and model["assets"]["checkpoint"]["sha256"] == data["checkpoint"]["sha256"],
        "Inference identity differs from registry snapshot",
    )
    config = data["settings"]
    confidence = config.get("confidence")
    _require(
        isinstance(confidence, (int, float))
        and not isinstance(confidence, bool)
        and math.isfinite(confidence)
        and 0 <= confidence <= 1,
        "Invalid inference confidence",
    )
    resolution = config.get("resolution_hw")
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
        "Invalid inference resolution",
    )
    _require(
        config.get("input_space") in ("raw", "canonical")
        and config.get("model_space") == model["input_space"],
        "Missing/incompatible inference coordinate spaces",
    )

    _require(
        data.get("status") in ("running", "complete", "partial_failure", "failed"),
        "Missing/unknown inference status",
    )
    images = data.get("images")
    _require(isinstance(images, list), "Missing inference image records")
    ids = set()
    for image in images:
        _require(
            isinstance(image, dict)
            and isinstance(image.get("id"), str)
            and image["id"] not in ids,
            "Missing/duplicate inference image ID",
        )
        ids.add(image["id"])
        _require(
            isinstance(image.get("input_path"), str)
            and isinstance(image.get("status"), str)
            and isinstance(image.get("outputs"), dict),
            "Malformed inference image record",
        )
        for name, relative in image["outputs"].items():
            artifact = _relative_file(path.parent, relative)
            if not artifact.is_file():
                record["issues"].append(
                    f"Missing {name} for image {image['id']}: {artifact}"
                )
        if image["status"] == "success" and "raw" not in image["outputs"]:
            record["issues"].append(f"Successful image {image['id']} has no raw output")
    statuses = Counter(image["status"] for image in images)
    record.update(
        model_id=data["model_id"],
        architecture=data["architecture"],
        checkpoint_sha256=data["checkpoint"]["sha256"],
        inference_settings=data["settings"],
        status=data["status"],
        images_processed=sum(image["status"] != "pending" for image in images),
        input_images=len(images),
        image_statuses=dict(statuses),
        successful_images=statuses["success"],
        failed_images=sum(
            n for state, n in statuses.items() if state not in ("success", "pending")
        ),
        pending_images=statuses["pending"],
    )
    if data["status"] == "running" or statuses["pending"]:
        record["issues"].append("Inference run is incomplete")
    if record["issues"]:
        record["record_status"] = "incomplete"


def _evaluation(record: dict, data: dict, path: Path) -> None:
    report, images, _, sources = load_evaluation(path)
    source = report["source_inference"]["metadata"]
    _require(
        _digest(report.get("checkpoint_sha256")),
        "Missing/invalid evaluation checkpoint checksum",
    )
    _require(
        isinstance(source.get("architecture"), str)
        and isinstance(source.get("settings"), dict),
        "Missing source inference architecture/settings",
    )
    record.update(
        status=report["status"],
        model_id=report["model_id"],
        architecture=source.get("architecture"),
        checkpoint_sha256=report["checkpoint_sha256"],
        dataset_id=report["dataset_id"],
        split=report["split"],
        inference_settings=source.get("settings"),
        evaluation_settings=report["settings"],
        images_evaluated=report["coverage"]["evaluated_images"],
        images_processed=sum(
            n
            for status, n in report["coverage"].get("source_image_statuses", {}).items()
            if status != "pending"
        ),
        image_statuses=report["coverage"].get("source_image_statuses"),
        coverage=report["coverage"],
        metrics=report["metrics"],
        sources=sources,
        source_inference=report["source_inference"],
    )
    if any(image["status"] != "evaluated" for image in images):
        record["issues"].append("Partial evaluation coverage; inspect per-image statuses")
    # A well-formed partial evaluation is valid, not a corrupt artifact.


def _analysis(record: dict, data: dict, path: Path) -> None:
    for key in ("model_id", "dataset_id", "split"):
        _require(isinstance(data.get(key), str), f"Missing analysis {key}")
    _require(
        _digest(data.get("checkpoint_sha256")), "Missing analysis checkpoint checksum"
    )
    _require(
        isinstance(data.get("coverage"), dict)
        and isinstance(data.get("evaluation_settings"), dict),
        "Missing analysis coverage/settings",
    )
    _require(isinstance(data.get("sources"), dict), "Missing analysis sources")

    _require(
        data.get("evaluation_status") in ("complete", "partial", "no_evaluable_images"),
        "Missing/unknown analysis evaluation status",
    )
    coverage = data["coverage"]
    _require(
        all(
            isinstance(coverage.get(k), int)
            and not isinstance(coverage[k], bool)
            and coverage[k] >= 0
            for k in ("dataset_images", "evaluated_images", "unevaluated_images")
        ),
        "Missing/invalid analysis coverage counts",
    )
    _require(
        coverage["dataset_images"]
        == coverage["evaluated_images"] + coverage["unevaluated_images"],
        "Inconsistent analysis coverage",
    )
    _require(
        isinstance(data.get("metrics"), dict)
        if coverage["evaluated_images"]
        else data.get("metrics") is None,
        "Missing/inconsistent analysis metrics",
    )

    for kind in ("evaluation", "per_image", "matches"):
        source = data["sources"].get(kind, {})
        _require(
            _digest(source.get("sha256")) and isinstance(source.get("path"), str),
            f"Missing analysis {kind} identity",
        )
        original = Path(source["path"])
        if not original.is_file():
            record["issues"].append(f"Source {kind} unavailable at recorded path")
        elif _sha256(original) != source["sha256"]:
            record["issues"].append(f"Source {kind} changed since analysis")
    report_file = _relative_file(path.parent, data.get("outputs", {}).get("report"))
    if not report_file.is_file():
        record["issues"].append(f"Missing analysis report: {report_file}")
    inference = data.get("source_inference", {}).get("metadata", {})
    record.update(
        status=data.get("evaluation_status"),
        model_id=data["model_id"],
        architecture=inference.get("architecture"),
        checkpoint_sha256=data["checkpoint_sha256"],
        dataset_id=data["dataset_id"],
        split=data["split"],
        inference_settings=inference.get("settings"),
        evaluation_settings=data["evaluation_settings"],
        metrics=data.get("metrics"),
        coverage=data["coverage"],
        images_evaluated=data["coverage"].get("evaluated_images"),
        images_processed=sum(
            n
            for status, n in data["coverage"].get("source_image_statuses", {}).items()
            if status != "pending"
        ),
        image_statuses=data["coverage"].get("source_image_statuses"),
        evaluation_sources=data["sources"],
        report=str(report_file) if report_file.is_file() else None,
        visualization_counts=data.get("visualization_counts"),
    )
    if record["issues"]:
        record["record_status"] = "incomplete"


def _inspect(path: Path, kind: str) -> dict:
    record = _base(path, kind)
    try:
        data = _read_json(path)
        json.dumps(data, allow_nan=False)
        record["manifest_sha256"] = _sha256(path)
        if kind == "legacy":
            record.update(
                record_status="unsupported_legacy",
                status="unstandardized",
                metrics=data.get("metrics", data.get("overall")),
                inference_settings=data
                if path.name == "inference-metadata.json"
                else None,
                issues=[
                    "Legacy metadata lacks A3/A4 identity/coverage "
                    "contracts; not comparable"
                ],
            )
        else:
            _require(
                data.get("schema_version") == 1, "Unsupported/missing schema_version"
            )
            {"inference": _inference, "evaluation": _evaluation, "analysis": _analysis}[
                kind
            ](record, data, path)
    except (ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
        record.update(record_status="invalid", issues=[f"{type(exc).__name__}: {exc}"])
    return record


def discover_runs(root: str | Path) -> list[dict]:
    """List manifests recursively without following directory symlinks.

    Missing roots, orphan artifacts, malformed manifests, and legacy metadata are
    explicit records. No dataset/checkpoint contents are read. Empty roots return [].
    """
    root = Path(root).expanduser().resolve()
    if not root.exists():
        return [
            {
                **_base(root, "unknown"),
                "record_status": "missing",
                "issues": [f"Discovery root does not exist: {root}"],
            }
        ]
    if root.is_file():
        return [_inspect(root, MANIFESTS.get(root.name, "legacy"))]
    records, seen, orphan_roots = [], set(), set()

    def unreadable(exc):
        records.append(
            {
                **_base(Path(exc.filename or root), "unknown"),
                "record_status": "unreadable",
                "issues": [str(exc)],
            }
        )

    for current, dirs, names in os.walk(root, onerror=unreadable, followlinks=False):
        dirs[:] = sorted(
            d for d in dirs if d not in _EXCLUDED and not Path(current, d).is_symlink()
        )
        folder, names = Path(current), set(names)
        for name, kind in MANIFESTS.items():
            if name in names:
                path = (folder / name).resolve()
                if path not in seen:
                    records.append(_inspect(path, kind))
                    seen.add(path)
        if (
            names.intersection({"per_image.json", "matches.json"})
            and "evaluation.json" not in names
        ):
            orphan_roots.add((folder, "evaluation", "evaluation.json"))
        if "raw.json" in names and folder.parent.name == "images":
            run_root = folder.parent.parent
            if not (run_root / "run.json").is_file():
                orphan_roots.add((run_root, "inference", "run.json"))
        if not names.intersection(MANIFESTS):
            if "inference-metadata.json" in names:
                records.append(_inspect(folder / "inference-metadata.json", "legacy"))
            elif "summary.json" in names:
                records.append(_inspect(folder / "summary.json", "legacy"))
            elif "report.html" in names and not names.intersection(
                {"per_image.json", "matches.json"}
            ):
                orphan_roots.add((folder, "unknown", "analysis.json"))
    for folder, kind, name in sorted(orphan_roots):
        records.append(
            {
                **_base(folder / name, kind),
                "record_status": "missing_manifest",
                "issues": [f"Artifacts exist but {name} is missing"],
            }
        )
    return sorted(records, key=lambda record: (record["location"], record["type"]))
