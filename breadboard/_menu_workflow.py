"""Menu orchestration of existing APIs; stages keep their standard output schemas."""

from __future__ import annotations

from pathlib import Path
from zipfile import BadZipFile

from breadboard._menu_sources import stage_images
from breadboard.registry import Registry

_ERRORS = (ValueError, KeyError, OSError, RuntimeError, ImportError, BadZipFile)


def infer_selected(
    model_id: str, source: dict, output: Path, settings: dict, registry: Registry
) -> dict:
    """Share selected-image preparation between option 3 and the guided workflow."""
    from breadboard.inference import run_inference

    inputs = source["inputs"]
    if source["catalog"]:
        inputs = stage_images(
            source["catalog"], source["rows"], output.with_name(output.name + "-inputs")
        )
    return run_inference(
        model_id,
        inputs,
        output,
        input_space=source["space"],
        registry=registry,
        **settings,
    )


def run_guided(
    model_id: str,
    source: dict,
    output: Path,
    inference_settings: dict,
    evaluation_settings: dict,
    registry: Registry,
    *,
    max_overlays: int = 20,
) -> dict:
    """Run inference -> saved-prediction evaluation -> analysis after UI confirmation.

    A new bundle owns workflow.json and three standard stage directories.
    Exceptions and interruption retain completed outputs and explicit skipped stages.
    """
    from breadboard.analysis import analyze_evaluation
    from breadboard.evaluation import evaluate_run
    from breadboard.inference import _write_json

    catalog = source["catalog"]
    output.mkdir(parents=True, exist_ok=False)
    stages = [
        dict(name=name, status="pending", output=str(output / name))
        for name in ("inference", "evaluation", "analysis")
    ]
    report = dict(
        schema_version=1,
        kind="guided-evaluation",
        status="running",
        model_id=model_id,
        dataset_id=catalog["dataset"]["id"],
        split=catalog["split"],
        inference_settings=inference_settings,
        evaluation_settings=evaluation_settings,
        max_overlays=max_overlays,
        stages=stages,
        output_dir=str(output),
    )
    _write_json(output / "workflow.json", report)
    for stage in stages:
        name = stage["name"]
        stage["status"] = "running"
        _write_json(output / "workflow.json", report)
        print(f"Running {name}...")
        try:
            if name == "inference":
                result = infer_selected(
                    model_id, source, output / name, inference_settings, registry
                )
                stage["summary"] = result["summary"]
                stage["status"] = result["status"]
                # Raw predictions can remain usable after visualization/mapping errors.
                if not any(image["outputs"].get("raw") for image in result["images"]):
                    raise ValueError(
                        "No saved raw predictions; evaluation cannot continue."
                    )
            elif name == "evaluation":
                result = evaluate_run(
                    output / "inference",
                    report["dataset_id"],
                    output / name,
                    split=report["split"],
                    registry=registry,
                    **evaluation_settings,
                )
                stage.update(
                    status=result["status"],
                    metrics=result["metrics"],
                    coverage=result["coverage"],
                    limitations=result["limitations"],
                )
            else:
                result = analyze_evaluation(
                    output / "evaluation", output / name, max_overlays=max_overlays
                )
                stage.update(
                    status="complete",
                    report=str(output / name / "report.html"),
                    visualization_counts=result["visualization_counts"],
                )
        except (*_ERRORS, KeyboardInterrupt) as exc:
            stage.update(
                status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                error=str(exc) or "Interrupted by user",
            )
            for remaining in stages:
                if remaining["status"] == "pending":
                    remaining.update(status="skipped", error=f"{name} did not finish")
            report["status"] = stage["status"]
            _write_json(output / "workflow.json", report)
            return report
        _write_json(output / "workflow.json", report)
    report["status"] = (
        "complete" if all(s["status"] == "complete" for s in stages) else "partial"
    )
    _write_json(output / "workflow.json", report)
    return report
