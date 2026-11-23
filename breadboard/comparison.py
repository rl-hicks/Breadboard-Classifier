"""Strict comparisons of saved A4a results; no inference, matching, or rescoring."""

from __future__ import annotations

import html
import json
import math
import os
from pathlib import Path
from urllib.parse import quote

from breadboard._analysis_report import _table
from breadboard.inference import _sha256, _write_json
from breadboard.registry import validate_manifest
from breadboard.runs import _digest, discover_runs, load_evaluation

_SCORING_KEYS = (
    "matching_policy",
    "match_px",
    "endpoint_px",
    "dedup_px",
    "endpoint_order_policy",
    "deduplication_policy",
)
_METRIC_KEYS = (
    "tp",
    "fp",
    "fn",
    "precision",
    "recall",
    "f1",
    "matched_resistors_with_both_endpoints_within_tolerance",
    "both_endpoints_within_tolerance_percent",
)
_ERROR_KEYS = ("mean_px", "median_px", "p90_px", "max_px")


class ComparisonError(ValueError):
    """Incompatible saved runs, with machine-readable compatibility decisions."""

    def __init__(self, message: str, decisions: list[dict] | None = None) -> None:
        super().__init__(message)
        self.decisions = decisions or []


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ComparisonError(message)


def _number(value, lower=0, upper=math.inf):
    return (
        isinstance(value, (float, int))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and lower <= value <= upper
    )


def _schema(entry: dict) -> dict:
    keypoints = entry["keypoints"]
    _require(keypoints["ordering"] != "unknown", "Unknown endpoint ordering")
    return {
        "classes": sorted(entry["classes"]),
        "keypoint_schema": keypoints["schema"],
        "keypoint_names": sorted(keypoints["names"])
        if keypoints["interchangeable"]
        else keypoints["names"],
        "interchangeable": keypoints["interchangeable"],
        "ordering": "interchangeable"
        if keypoints["interchangeable"]
        else keypoints["ordering"],
    }


def _metrics(value: object, where: str) -> dict:
    _require(isinstance(value, dict), f"{where}: no evaluable metrics")
    for key in _METRIC_KEYS:
        _require(key in value, f"{where}: missing metric {key}")
        number = value[key]
        if key == "both_endpoints_within_tolerance_percent":
            _require(number is None or _number(number, 0, 100), f"{where}: invalid {key}")
        elif key in (
            "tp",
            "fp",
            "fn",
            "matched_resistors_with_both_endpoints_within_tolerance",
        ):
            _require(
                isinstance(number, int) and not isinstance(number, bool) and number >= 0,
                f"{where}: invalid count {key}",
            )
        else:
            _require(_number(number, 0, 1), f"{where}: invalid rate {key}")
    errors = value.get("endpoint_error")
    _require(
        isinstance(errors, dict) and all(k in errors for k in _ERROR_KEYS),
        f"{where}: missing endpoint localization summary",
    )
    _require(
        all(errors[k] is None or _number(errors[k]) for k in _ERROR_KEYS),
        f"{where}: invalid endpoint error",
    )
    _require(
        (value["tp"] == 0) == (value["both_endpoints_within_tolerance_percent"] is None),
        f"{where}: invalid matched-pair tolerance denominator",
    )
    _require(
        all((errors[k] is None) == (value["tp"] == 0) for k in _ERROR_KEYS),
        f"{where}: invalid endpoint error denominator",
    )
    return {
        **{k: value[k] for k in _METRIC_KEYS},
        **{f"endpoint_error.{k}": errors[k] for k in _ERROR_KEYS},
    }


def _snapshot(path: Path) -> dict:
    report, images, matches, sources = load_evaluation(path)
    try:
        dataset = report["dataset_metadata"]
        inference = report["source_inference"]["metadata"]
        model = inference["model_metadata"]
        # Validate the recorded registry snapshot, never today's mutable registry/assets.
        validate_manifest({"schema_version": 1, "models": [model], "datasets": [dataset]})
        _require(
            report["dataset_id"] == dataset["id"]
            and report["model_id"] == model["id"] == inference["model_id"],
            "Run IDs disagree with their recorded registry snapshots",
        )
        _require(
            report["checkpoint_sha256"]
            == model["assets"]["checkpoint"]["sha256"]
            == inference["checkpoint"]["sha256"],
            "Checkpoint identity mismatch",
        )
        _require(
            inference["architecture"] == model["architecture"],
            "Recorded architecture mismatch",
        )
        _require(report["split"] in dataset["splits"], "Unknown recorded dataset split")
        _require(
            report["annotation_sha256"]
            == dataset["assets"][dataset["annotation_asset"]]["sha256"],
            "Annotation identity differs from registry snapshot",
        )
        _require(
            {k: a["sha256"] for k, a in dataset["assets"].items()}
            == {k: a["sha256"] for k, a in report["dataset_assets"].items()},
            "Dataset asset identity differs from registry snapshot",
        )
        schema = _schema(dataset)
        _require(schema == _schema(model), "Model/dataset component or keypoint mismatch")
        config = inference["settings"]
        _require(
            config["input_space"]
            == config["model_space"]
            == model["input_space"]
            == dataset["input_space"]
            == "canonical",
            "Unknown/incompatible recorded coordinate spaces",
        )
        _require(
            model["image_size_wh"] == dataset["image_size_wh"]
            and dataset["image_size_wh"] is not None,
            "Image dimensions mismatch",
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
            "Invalid recorded inference resolution",
        )
        settings = report["settings"]
        _require(
            all(k in settings for k in _SCORING_KEYS), "Missing scoring policy/settings"
        )
        _require(
            _number(config.get("confidence"), 0, 1)
            and _number(settings.get("confidence"), config["confidence"], 1),
            "Invalid saved/evaluation confidence thresholds",
        )
        _require(
            _number(settings["match_px"])
            and _number(settings["endpoint_px"], 0, settings["match_px"])
            and _number(settings["dedup_px"]),
            "Invalid scoring tolerances",
        )
        _require(
            all(
                isinstance(settings[k], str) and settings[k]
                for k in (
                    "matching_policy",
                    "endpoint_order_policy",
                    "deduplication_policy",
                )
            ),
            "Missing policy versions",
        )
        _require(
            _digest(report["scoring_source"]["sha256"])
            and all(
                _digest(report["implementation_sources"].get(k))
                for k in ("evaluation.py", "_evaluation_scoring.py")
            ),
            "Missing scoring implementation checksums",
        )
        _require(
            _digest(report["source_inference"]["sha256"]), "Missing source inference hash"
        )
        dataset_rows = {r["image"]: r for r in images if r["scope"] == "dataset"}
        _require(
            len(dataset_rows) == dataset["splits"][report["split"]],
            "Dataset coverage denominator differs from registry split",
        )
        _require(
            all(
                isinstance(r.get("member"), str) and r["member"]
                for r in dataset_rows.values()
            ),
            "Missing dataset member identity",
        )
        evaluated = {
            name: row
            for name, row in dataset_rows.items()
            if row["status"] == "evaluated"
        }
        _require(bool(evaluated), "No evaluated images; cannot compare accuracy")
        population, truths = {}, {}
        for name, row in evaluated.items():
            _require(_digest(row.get("sha256")), f"Missing image checksum: {name}")
            _require(
                row["inference"].get("input_sha256") == row["sha256"],
                f"Input/image checksum mismatch: {name}",
            )
            _metrics(row["metrics"], name)
            population[name] = {"member": row["member"], "sha256": row["sha256"]}
            objects = [m["ground_truth"] for m in matches[name]] + row[
                "unmatched_ground_truth"
            ]
            truths[name] = sorted(
                [
                    {
                        "id": obj["id"],
                        "component_class": obj["component_class"],
                        "keypoints_xy": sorted(obj["keypoints_xy"])
                        if schema["interchangeable"]
                        else obj["keypoints_xy"],
                    }
                    for obj in objects
                ],
                key=lambda obj: obj["id"],
            )
        signature = {
            "dataset_id": report["dataset_id"],
            "split": report["split"],
            "annotation_sha256": report["annotation_sha256"],
            "dataset_asset_checksums": {
                k: v["sha256"] for k, v in dataset["assets"].items()
            },
            "annotation_format": dataset["annotation_format"],
            "component_keypoint_schema": schema,
            "coordinate_space": dataset["input_space"],
            "image_size_wh": dataset["image_size_wh"],
            "scoring_configuration": {
                k: v for k, v in settings.items() if k != "confidence"
            },
            "scoring_helper_sha256": report["scoring_source"]["sha256"],
            "scoring_implementation_checksums": report["implementation_sources"],
            "dataset_image_members": {
                name: row["member"] for name, row in dataset_rows.items()
            },
        }
        return {
            "report": report,
            "images": dataset_rows,
            "run_only_inputs": [row for row in images if row["scope"] == "run_only"],
            "population": population,
            "truths": truths,
            "signature": signature,
            "sources": sources,
            "flat_metrics": _metrics(report["metrics"], str(path)),
        }
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ComparisonError(f"Invalid comparison metadata in {path}: {exc}") from exc


def _decisions(snapshots: list[dict]) -> list[dict]:
    first = snapshots[0]
    decisions = []
    for index, other in enumerate(snapshots[1:], 1):
        reasons = []
        for key, value in first["signature"].items():
            candidate = other["signature"][key]
            if candidate == value:
                continue
            if key == "scoring_configuration":
                reasons.extend(
                    f"{key}.{field} differs: "
                    f"{value.get(field)!r} vs {candidate.get(field)!r}"
                    for field in sorted(value.keys() | candidate.keys())
                    if value.get(field) != candidate.get(field)
                )
            else:
                reasons.append(f"{key} differs")
        a, b = first["population"], other["population"]
        only_first, only_other = sorted(a.keys() - b.keys()), sorted(b.keys() - a.keys())
        mismatched = sorted(name for name in a.keys() & b.keys() if a[name] != b[name])
        if only_first or only_other:
            reasons.append(
                "Evaluated image populations differ; shared-subset "
                "rescoring is not supported"
            )
        if mismatched:
            reasons.append("Evaluated image member/checksum identities differ")
        changed_truth = sorted(
            name
            for name in first["truths"].keys() & other["truths"].keys()
            if first["truths"][name] != other["truths"][name]
        )
        if changed_truth:
            reasons.append("Saved ground-truth objects differ on common evaluated images")
        decisions.append(
            {
                "baseline": "run-000",
                "run": f"run-{index:03d}",
                "compatible": not reasons,
                "reasons": reasons,
                "baseline_evaluated_images": len(a),
                "run_evaluated_images": len(b),
                "only_baseline": only_first,
                "only_run": only_other,
                "identity_mismatches": mismatched,
                "ground_truth_mismatches": changed_truth,
            }
        )
    return decisions


def _delta(before: dict, after: dict) -> dict:
    return {
        key: after[key] - value if value is not None and after[key] is not None else None
        for key, value in before.items()
    }


def _analysis_links(snapshots: list[dict], root: Path | None) -> tuple[dict, list[str]]:
    paths = [Path(s["sources"]["evaluation"]["path"]).parent for s in snapshots]
    if root is None:
        common = Path(os.path.commonpath([str(p.parent) for p in paths]))
        if common == Path(common.anchor):
            return {}, [
                "No bounded common report directory; use --analysis-root for report links"
            ]
        root = common
    records = discover_runs(root)
    links = {}
    for index, snapshot in enumerate(snapshots):
        expected = {k: v["sha256"] for k, v in snapshot["sources"].items()}
        links[f"run-{index:03d}"] = [
            {
                "report": record["report"],
                "manifest": record["manifest"],
                "manifest_sha256": record["manifest_sha256"],
            }
            for record in records
            if record["type"] == "analysis"
            and record.get("report")
            and {
                k: v.get("sha256")
                for k, v in record.get("evaluation_sources", {}).items()
            }
            == expected
        ]
    issues = [
        f"{record['manifest']}: {'; '.join(record['issues'])}"
        for record in records
        if record["type"] == "analysis" and record["record_status"] != "valid"
    ]
    return links, issues


def _href(path: str, output: Path) -> str:
    try:
        return quote(Path(os.path.relpath(path, output)).as_posix(), safe="/")
    except ValueError:
        return Path(path).as_uri()


def _html(report: dict, output: Path) -> str:
    runs = report["runs"]
    escape = html.escape
    rows = [
        {"metric": key, **{r["id"]: r["flat_metrics"][key] for r in runs}}
        for key in runs[0]["flat_metrics"]
    ]
    differences = [
        {
            "metric": key,
            **{
                r["id"]: report["differences_from_baseline"][r["id"]][key]
                for r in runs[1:]
            },
        }
        for key in runs[0]["flat_metrics"]
    ]
    chunks = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width,initial-scale=1'>",
        "<title>Saved evaluation comparison</title><style>",
        "body{font:16px "
        "system-ui;line-height:1.5;max-width:1300px;margin:32px "
        "auto;padding:0 20px}"
        "table{border-collapse:collapse;width:100%;font-size:14p"
        "x}td,th{padding:8px;border:1px solid #ccd}"
        "th{background:#eef}.scroll{overflow:auto}pre{white-spac"
        "e:pre-wrap;overflow-wrap:anywhere}"
        "td{vertical-align:top;overflow-wrap:anywhere}.note{back"
        "ground:#fff3cd;padding:16px}"
        "</style></head><body><h1>Saved evaluation comparison</h1>",
        "<p class='note'>Strict compatibility passed. Metrics "
        "describe the same evaluated images, "
        "not necessarily the entire split. This report does not "
        "establish independent datasets "
        "or statistical significance. No inference or scoring was rerun.</p>",
        "<h2>Run identities and intentional differences</h2>",
        _table(
            [
                {
                    "run": r["id"],
                    "evaluation": r["location"],
                    "model": r["model_id"],
                    "architecture": r["architecture"],
                    "checkpoint_sha256": r["checkpoint_sha256"],
                    "inference_confidence": r["inference_settings"]["confidence"],
                    "evaluation_confidence": r["evaluation_settings"]["confidence"],
                    "resolution_hw": r["inference_settings"]["resolution_hw"],
                    "source_status": r["status"],
                }
                for r in runs
            ]
        ),
        "<h2>Summary metrics</h2>",
        _table(rows),
        "<h2>Differences from first run</h2>",
        "<p>Each value is run minus baseline (run-000). Precision/recall/F1 differences "
        "are fractions; tolerance-success differences are "
        "percentage points; localization "
        "differences are pixels. Undefined values remain null, not zero. Signs alone do "
        "not mean improvement: smaller localization errors are preferable.</p>",
        _table(differences),
        "<h2>Coverage and source failures</h2>",
        _table([{"run": r["id"], **r["coverage"]} for r in runs]),
        "<h3>Inputs outside the registered dataset split</h3>",
        _table(
            [
                {
                    "run": run["id"],
                    "image": image["image"],
                    "status": image["status"],
                    "error": image.get("error"),
                    "inference": image.get("inference"),
                }
                for run in runs
                for image in run["run_only_inputs"]
            ]
        ),
        "<h2>Compatibility decisions</h2>",
        _table(report["compatibility"]["decisions"]),
        "<details><summary>Shared evaluation configuration and "
        "dataset identity</summary><pre>",
        escape(json.dumps(report["evaluation_configuration"], indent=2)),
        "</pre></details><h2>Available per-image results</h2>",
        "<p>All dataset images are retained. Unevaluated images "
        "have no fabricated metrics. "
        "Shared-subset comparisons are not performed.</p>",
        _table(
            [
                {
                    "image": image["image"],
                    "member": image["member"],
                    **{
                        run_id: {
                            "status": value["status"],
                            "metrics": value["metrics"],
                            "error": value.get("error"),
                        }
                        for run_id, value in image["runs"].items()
                    },
                }
                for image in report["per_image"]
            ]
        ),
        "<h2>Existing A4b reports</h2>",
    ]
    for run in runs:
        chunks.append("<h3>" + escape(run["id"]) + "</h3>")
        if not run["analysis_reports"]:
            chunks.append("<p>No checksum-matched analysis report found.</p>")
        for link in run["analysis_reports"]:
            chunks.append(
                "<p><a href='"
                + escape(_href(link["report"], output), quote=True)
                + "'>"
                + escape(link["report"])
                + "</a></p>"
            )
    chunks += [
        "<h2>Limitations</h2><ul>",
        "".join("<li>" + escape(note) + "</li>" for note in report["limitations"]),
        "</ul><p><a href='comparison.json'>Machine-readable "
        "comparison and provenance</a></p>",
        "<details><summary>Source checksums</summary><pre>",
        escape(json.dumps({r["id"]: r["sources"] for r in runs}, indent=2)),
        "</pre></details></body></html>",
    ]
    return "\n".join(chunks)


def compare_evaluations(
    evaluations: list[str | Path],
    output_dir: str | Path,
    *,
    analysis_root: str | Path | None = None,
) -> dict:
    """Compare at least two distinct saved A4a artifacts on identical populations.

    Differences are relative to the first run. Partial coverage is accepted only
    when the evaluated image identities are identical. No intersection rescoring.
    Incompatibilities raise ComparisonError with .decisions before output creation.
    """
    _require(len(evaluations) >= 2, "At least two evaluation directories are required")
    output = Path(output_dir).expanduser().resolve()
    _require(not output.exists(), f"Output already exists: {output}")
    paths = [Path(p).expanduser().resolve() for p in evaluations]
    paths = [(p / "evaluation.json").resolve() if p.is_dir() else p for p in paths]
    _require(
        len(set(paths)) == len(paths), "Duplicate evaluation paths are not a comparison"
    )
    snapshots = [_snapshot(path) for path in paths]
    decisions = _decisions(snapshots)
    if any(not decision["compatible"] for decision in decisions):
        message = "; ".join(
            f"{d['run']}: {', '.join(d['reasons'])}; "
            f"evaluated {d['baseline_evaluated_images']} vs {d['run_evaluated_images']}; "
            f"only baseline={d['only_baseline'][:10]}, only run={d['only_run'][:10]}"
            for d in decisions
            if not d["compatible"]
        )
        raise ComparisonError(message, decisions)
    links, link_issues = _analysis_links(
        snapshots,
        Path(analysis_root).expanduser().resolve() if analysis_root is not None else None,
    )
    runs = []
    for index, snapshot in enumerate(snapshots):
        data = snapshot["report"]
        inference = data["source_inference"]["metadata"]
        identifier = f"run-{index:03d}"
        runs.append(
            {
                "id": identifier,
                "location": str(paths[index].parent),
                "model_id": data["model_id"],
                "architecture": inference["architecture"],
                "checkpoint_sha256": data["checkpoint_sha256"],
                "status": data["status"],
                "dataset_id": data["dataset_id"],
                "split": data["split"],
                "inference_settings": inference["settings"],
                "evaluation_settings": data["settings"],
                "source_inference": data["source_inference"],
                "sources": snapshot["sources"],
                "metrics": data["metrics"],
                "flat_metrics": snapshot["flat_metrics"],
                "coverage": data["coverage"],
                "run_only_inputs": snapshot["run_only_inputs"],
                "analysis_reports": links.get(identifier, []),
            }
        )
    per_image = []
    for name, row in sorted(snapshots[0]["images"].items()):
        entries = {
            run["id"]: {
                "status": snapshot["images"][name]["status"],
                "error": snapshot["images"][name].get("error"),
                "inference": snapshot["images"][name].get("inference"),
                "sha256": snapshot["images"][name].get("sha256"),
                "metrics": snapshot["images"][name]["metrics"],
            }
            for run, snapshot in zip(runs, snapshots, strict=True)
        }
        deltas = {}
        if row["status"] == "evaluated":
            before = _metrics(entries["run-000"]["metrics"], name)
            deltas = {
                run["id"]: _delta(before, _metrics(entries[run["id"]]["metrics"], name))
                for run in runs[1:]
            }
        per_image.append(
            {
                "image": name,
                "member": row["member"],
                "runs": entries,
                "differences_from_baseline": deltas,
            }
        )
    inference_hashes = [run["source_inference"]["sha256"] for run in runs]
    repeated = len(set(inference_hashes)) < len(inference_hashes)
    report = {
        "schema_version": 1,
        "baseline": "run-000",
        "runs": runs,
        "compatibility": {
            "mode": "strict-identical-evaluated-population",
            "compatible": True,
            "decisions": decisions,
            "evaluated_images": snapshots[0]["population"],
            "dataset_images": len(snapshots[0]["images"]),
            "evaluated_image_count": len(snapshots[0]["population"]),
            "shared_subset_rescoring": False,
        },
        "evaluation_configuration": snapshots[0]["signature"],
        "differences_from_baseline": {
            run["id"]: _delta(runs[0]["flat_metrics"], run["flat_metrics"])
            for run in runs[1:]
        },
        "coverage": {run["id"]: run["coverage"] for run in runs},
        "coverage_differences_from_baseline": {
            run["id"]: {
                key: value - runs[0]["coverage"][key]
                for key, value in run["coverage"].items()
                if _number(value) and _number(runs[0]["coverage"].get(key))
            }
            for run in runs[1:]
        },
        "per_image": per_image,
        "repeated_source_inference": repeated,
        "analysis_link_issues": link_issues,
        "limitations": [
            "Metadata compatibility does not establish independent "
            "physical builds or held-out splits.",
            "Partial-coverage metrics describe only the identical "
            "evaluated population; unavailable images are not "
            "scored as misses.",
            "Matched-only endpoint errors can change their object "
            "population as TP changes; consider detection counts "
            "alongside localization.",
            "Differences are descriptive, not confidence intervals "
            "or evidence of statistical significance.",
            "Inference confidence, evaluation confidence, "
            "resolution, architecture and checkpoint may "
            "intentionally differ and are recorded.",
            "Exact-hole accuracy is not compared. No models, "
            "datasets or annotation files were loaded.",
            "Existing A4b report links are local; move linked "
            "artifacts with the report or regenerate links.",
        ],
        "output_dir": str(output),
        "outputs": {"comparison": "comparison.json", "report": "comparison.html"},
        "implementation_sha256": _sha256(Path(__file__)),
    }
    if repeated:
        report["limitations"].append(
            "Some inputs reuse the same source inference manifest: "
            "these are not independent model runs."
        )
    content = _html(report, output)
    _require(
        all(
            _sha256(Path(s["path"])) == s["sha256"]
            for snapshot in snapshots
            for s in snapshot["sources"].values()
        ),
        "Evaluation artifacts changed during comparison; retry a stable snapshot",
    )
    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / "comparison.json", report)
    (output / "comparison.html").write_text(content, encoding="utf-8")
    return report
