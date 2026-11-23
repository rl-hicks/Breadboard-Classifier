"""Guided terminal input for existing A1-A5 operations; no scoring/model logic."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from zipfile import BadZipFile

from breadboard._menu_context import artifact_hint, comparison_choices, evaluation_choices
from breadboard._menu_picker import _ask, _Back, _Cancel, _number, _select, _yes, pick
from breadboard._menu_sources import dataset_catalog, image_files
from breadboard._menu_workflow import infer_selected, run_guided
from breadboard.registry import Registry

REPO = Path(__file__).resolve().parents[1]

LOCAL_ASSET_CONFIG = (
    Path(__file__).resolve().parents[1] / "environments/cv/assets.local.json"
)

TITLE = """
========================================
       BREADBOARD VISION TOOLKIT
========================================

 1. List Available Models
 2. List Available Datasets
 3. Run Model Inference
 4. Evaluate Model Accuracy
 5. Inspect Model Errors
 6. Compare Model Results
 7. View Previous Runs
 8. Verify Environment
 9. Guided Model Evaluation

 0. Exit
"""


def _display(path: str | Path) -> str:
    path = Path(path)
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


def _json(value: object) -> None:
    print(json.dumps(value, indent=2, default=str, ensure_ascii=True))


class _Menu:
    def __init__(self, assets_config: str | Path | None, runs_root: str | Path | None):
        self.assets_config = assets_config or os.environ.get("BREADBOARD_ASSET_CONFIG")
        if not self.assets_config and LOCAL_ASSET_CONFIG.is_file():
            self.assets_config = LOCAL_ASSET_CONFIG
        self.runs_root = (
            Path(runs_root).expanduser().absolute()
            if runs_root is not None
            else REPO / "out"
        )
        parent = self.runs_root
        while not parent.exists():
            parent = parent.parent
        if not parent.is_dir() or self.runs_root.suffix.lower() == ".zip":
            raise ValueError(
                "--runs-root must name a directory, not a ZIP or another file."
            )
        self.search_root = self.runs_root
        self.last_image_dir: Path | None = None
        self.recent: dict[str, str] = {}

    def registry(self) -> Registry:
        if not self.assets_config:
            print(
                "Asset paths use A2's JSON roots config (see "
                "environments/cv/assets.example.json)."
            )
            self.assets_config = (
                _ask("Asset config path (Enter for metadata only)") or None
            )
        try:
            return Registry(config=self.assets_config)
        except (ValueError, OSError):
            self.assets_config = None
            raise

    def assets(
        self, registry: Registry, kind: str, identifier: str, *, require=False
    ) -> None:
        checks = registry.check_assets(kind, identifier, checksum=False)
        for check in checks:
            detail = "" if check.ok else f" — {check.path or check.detail}"
            print(f"  {check.asset}: {check.status}{detail}")
        print("  Presence only; checksums are verified by the execution API.")
        if require and any(not check.ok for check in checks):
            raise ValueError(
                "Required assets are unavailable. Configure A2 asset roots or "
                "restore local files."
            )

    def entries(self, registry: Registry, kind: str) -> list[dict]:
        ids = registry.list_models() if kind == "model" else registry.list_datasets()
        getter = registry.get_model if kind == "model" else registry.get_dataset
        return [getter(identifier) for identifier in ids]

    def entry_label(self, registry: Registry, kind: str, entry: dict) -> str:
        checks = registry.check_assets(kind, entry["id"], checksum=False)
        availability = ", ".join(f"{c.asset}: {c.status}" for c in checks)
        if kind == "model":
            detail = f"{entry['architecture']}; classes={','.join(entry['classes'])}"
        else:
            detail = (
                f"{entry['image_count']} images; splits={','.join(entry['splits'])}; "
                f"{entry['annotation_format']}"
            )
        limitation = next(iter(entry.get("limitations", [])), "")
        return (
            f"{entry['id']} — {detail}; {availability}; "
            f"recorded {entry['verification']['status']}\n    {limitation}"
        )

    def browse(self, kind: str) -> None:
        print("Registered metadata and current presence (not a new checksum check).")
        registry = self.registry()
        entries = self.entries(registry, kind)
        if entries:
            index = _select(
                [self.entry_label(registry, kind, entry) for entry in entries],
                "Inspect full JSON metadata (q returns)",
            )[0]
            _json(entries[index])

    def directory(self, label: str, candidates: list[Path]) -> Path:
        available = list(
            dict.fromkeys(
                p for p in (c.expanduser().absolute() for c in candidates) if p.is_dir()
            )
        )
        while True:
            choice = pick(
                [str(p) for p in available], label, custom="Enter another directory"
            )
            if choice is not None:
                return available[choice[0]]
            try:
                while True:
                    value = _ask("Existing directory (b returns to choices)")
                    path = Path(value).expanduser()
                    if value and path.is_dir():
                        return path.absolute()
                    print(
                        "Choose an existing directory. ZIP files and JSON files are "
                        "not directories."
                    )
            except _Back:
                continue

    def output(self, operation: str) -> Path:
        while True:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            suggested = self.runs_root / f"{operation}-{stamp}"
            choice = pick(
                [f"Create {_display(suggested)}"],
                "Output destination",
                custom="Enter a custom NEW output directory",
            )
            try:
                value = (
                    str(suggested) if choice is not None else _ask("New output directory")
                )
                if not value:
                    print("Enter a new directory path.")
                    continue
                path = Path(value).expanduser().absolute()
                if path.exists() or path.is_symlink():
                    print(f"Output already exists: {path}; choose a new directory.")
                    continue
                parent = path.parent
                while not parent.exists():
                    parent = parent.parent
                if not parent.is_dir() or path.suffix.lower() == ".zip":
                    print(
                        "Output must be a directory path, not a ZIP or a path inside "
                        "a file."
                    )
                    continue
                return path
            except _Back:
                continue

    def local_images(self) -> list[Path]:
        folders = [REPO / "examples", REPO.parent / "resistor-pose-inference/examples"]
        if self.last_image_dir and self.last_image_dir.is_dir():
            folders.insert(0, self.last_image_dir)
        choices, labels = [], []
        for folder in dict.fromkeys(folders):
            try:
                images = image_files(folder)
            except (ValueError, OSError):
                continue
            choices.append(folder)
            labels.append(f"All {len(images)} images in {folder} (no subfolders)")
            choices.extend(images)
            labels.extend(str(path) for path in images)
        while True:
            selection = pick(
                labels, "Select local images", custom="Enter an image or image directory"
            )
            try:
                if selection is None:
                    value = _ask(
                        "Image or directory path (ZIPs use Registered dataset images)"
                    )
                    if not value:
                        print("Enter a path, or b to return to the picker.")
                        continue
                    path = Path(value).expanduser()
                else:
                    path = choices[selection[0]]
                images = image_files(path)
                self.last_image_dir = (
                    path.absolute() if path.is_dir() else path.absolute().parent
                )
                if path.is_dir():
                    print(
                        f"Selected {len(images)} supported image files; "
                        "other files/subfolders are excluded."
                    )
                return images
            except _Back:
                continue
            except (ValueError, OSError) as exc:
                print(f"Cannot select input: {exc}")

    def dataset_images(self, registry: Registry, model_id: str) -> dict:
        entries = []
        for entry in self.entries(registry, "dataset"):
            issues = registry.compatibility(model_id, entry["id"])
            if issues:
                print(f"Unavailable for this model: {entry['id']}: {'; '.join(issues)}")
            else:
                entries.append(entry)
        dataset = entries[
            _select(
                [self.entry_label(registry, "dataset", e) for e in entries],
                "Select a registered dataset",
            )[0]
        ]
        splits = list(dataset["splits"])
        split = splits[
            _select(
                [f"{name} ({dataset['splits'][name]} images)" for name in splits],
                "Choose a split",
                default=splits.index("val") if "val" in splits else 0,
            )[0]
        ]
        print(
            "Verifying registered ZIP/annotations and reading the "
            "existing dataset catalog; no inference."
        )
        catalog = dataset_catalog(registry, dataset["id"], split)
        rows = catalog["rows"]
        if not rows:
            raise ValueError("The selected split has no images; choose another split.")
        while True:
            mode = _select(
                [
                    "Choose one image",
                    "Small sample (first N sorted images)",
                    "Choose specific images",
                    f"Entire split ({len(rows)} images)",
                ],
                default=1,
            )[0]
            try:
                labels = [
                    row["image"]
                    + (" [annotation/image issue]" if row["annotation_error"] else "")
                    for row in rows
                ]
                if mode in (0, 2):
                    indices = pick(
                        labels,
                        "Image numbers (ranges allowed for specific images)",
                        multiple=mode == 2,
                    )
                    assert indices is not None
                    selected = [rows[i] for i in indices]
                elif mode == 1:
                    count = _number(
                        "Sample size (deterministic filename order)",
                        min(3, len(rows)),
                        lower=1,
                        upper=len(rows),
                        integer=True,
                    )
                    selected = rows[:count]
                else:
                    selected = rows
                issues = [
                    f"{r['image']}: {r['annotation_error']}"
                    for r in selected
                    if r["annotation_error"]
                ]
                if issues:
                    print("Cannot select these entries: " + "; ".join(issues[:3]))
                    continue
                print(
                    f"Selected {len(selected)} image(s) from {dataset['id']}/{split}; "
                    f"space={dataset['input_space']}."
                )
                return dict(
                    catalog=catalog,
                    rows=selected,
                    space=dataset["input_space"],
                    inputs=None,
                )
            except _Back:
                continue

    def inference_source(self, registry: Registry, model_id: str) -> dict:
        while True:
            choice = _select(
                [
                    "Registered dataset images (ZIP; no manual extraction)",
                    "Discovered local images or a custom image/directory",
                ],
                default=0,
            )[0]
            try:
                if choice == 0:
                    return self.dataset_images(registry, model_id)
                images = self.local_images()
                space = ["raw", "canonical"][
                    _select(
                        ["raw — normalize photographs", "canonical — already 1024x340"]
                    )[0]
                ]
                return dict(inputs=images, space=space, catalog=None, rows=None)
            except _Back:
                continue

    def confirm(self, config: dict, description: str) -> None:
        print("Review:")
        for key, value in config.items():
            print(f"  {key}: {value}")
        if not _yes(description + " — proceed"):
            raise _Cancel

    def choose_model(self, registry: Registry) -> dict:
        from breadboard.inference import _settings

        entries = self.entries(registry, "model")
        entry = entries[
            _select([self.entry_label(registry, "model", e) for e in entries])[0]
        ]
        _settings(entry, None, None)
        self.assets(registry, "model", entry["id"], require=True)
        return entry

    def inference_settings(self, entry: dict, *, customize: bool | None = None) -> dict:
        from breadboard.inference import _settings

        defaults = entry["inference"]
        confidence = defaults["confidence_threshold"]
        resolution = defaults["resolution_hw"][0]
        print(
            f"Recommended inference: confidence {confidence}, "
            f"{resolution} x {resolution}, "
            "annotated images on, circuit JSON off."
        )
        if customize is None:
            customize = (
                _select(["Use recommended settings", "Customize settings"], default=0)[0]
                == 1
            )
        visualize, circuit = True, False
        if customize:
            confidence = _number("Detection confidence", confidence, upper=1)
            while True:
                resolution = _number(
                    "Square inference resolution (pixels)",
                    resolution,
                    lower=1,
                    integer=True,
                )
                try:
                    validated = _settings(entry, confidence, resolution)
                    if not validated["matches_validated_resolution"]:
                        print(
                            "This supported resolution differs from the validated size."
                        )
                    break
                except ValueError as exc:
                    print(f"Unsupported configuration: {exc}")
            visualize = _yes("Save annotated images")
            circuit = _yes("Save predicted partial Netlist JSON")
        return dict(
            confidence=confidence,
            resolution=resolution,
            visualize=visualize,
            circuit_json=circuit,
        )

    def evaluation_settings(self, floor: float, *, customize: bool | None = None) -> dict:
        print(
            f"Recommended evaluation: confidence {floor}, match distance 8 px, "
            "endpoint tolerance 8 px, duplicate tolerance 8 px; maximize valid matches."
        )
        if customize is None:
            customize = (
                _select(["Use recommended settings", "Customize settings"], default=0)[0]
                == 1
            )
        settings = dict(
            match_px=8.0,
            endpoint_px=8.0,
            dedup_px=8.0,
            confidence=floor,
            matching_policy="gated-max-cardinality-v1",
        )
        if customize:
            settings["match_px"] = _number("Maximum matching distance (pixels)", 8.0)
            settings["endpoint_px"] = _number(
                "Both-endpoints tolerance (pixels)",
                min(8.0, settings["match_px"]),
                upper=settings["match_px"],
            )
            settings["dedup_px"] = _number("Duplicate endpoint tolerance (pixels)", 8.0)
            settings["confidence"] = _number(
                "Confidence (at least saved threshold)", floor, lower=floor, upper=1
            )
            policies = ["gated-max-cardinality-v1", "legacy-hungarian-postgate-v1"]
            settings["matching_policy"] = policies[
                _select(
                    [
                        "Maximize valid matches (recommended)",
                        "Historical matching (legacy)",
                    ],
                    default=0,
                )[0]
            ]
        return settings

    def evaluation_summary(self, report: dict) -> None:
        metrics, coverage = report["metrics"], report["coverage"]
        print(
            "Metrics (evaluated images only): "
            + ", ".join(
                f"{name}={metrics[name]}"
                for name in ("tp", "fp", "fn", "precision", "recall", "f1")
                if name in metrics
            )
        )
        error = metrics.get("endpoint_error", {}).get("mean_px")
        tolerance = metrics.get("both_endpoints_within_tolerance_percent")
        print(
            f"Mean matched endpoint error: "
            f"{error if error is not None else 'unavailable'} px; "
            f"within tolerance: {tolerance if tolerance is not None else 'unavailable'}%."
        )
        print(
            f"Coverage: "
            f"{coverage['evaluated_images']}/{coverage['dataset_images']} images; "
            f"unmatched run inputs: {coverage.get('unmatched_run_inputs', 0)}."
        )
        for limitation in report.get("limitations", []):
            print(f"Note: {limitation}")

    def infer(self) -> None:
        print(
            "Run resistor inference. Hole assignments and circuit JSON are predictions, "
            "not verified ground truth."
        )
        registry = self.registry()
        entry = self.choose_model(registry)
        source = self.inference_source(registry, entry["id"])
        settings = self.inference_settings(entry)
        output = self.output("inference")
        count = len(source["rows"] if source["catalog"] else source["inputs"])
        self.confirm(
            dict(
                model=entry["id"],
                images=count,
                coordinate_space=source["space"],
                settings=settings,
                output=_display(output),
            ),
            "Load model and run inference (potentially expensive)",
        )
        report = infer_selected(entry["id"], source, output, settings, registry)
        print(
            f"Run: {_display(Path(report['output_dir']) / 'run.json')}; "
            f"status={report['status']}"
        )
        self.recent["inference"] = report["output_dir"]
        print(f"Images: {report['summary']}")
        for image in report["images"]:
            if image["status"] != "success":
                print(
                    f"  {Path(image['input_path']).name}: {image['status']} — "
                    f"{image.get('error')}"
                )

    def records(self, kind: str | None = None) -> list[dict]:
        from breadboard.runs import discover_runs

        if not self.search_root.is_dir():
            print(f"No run directory at {self.search_root}.")
            return []
        records = discover_runs(self.search_root)
        if kind:
            records = [r for r in records if r["type"] == kind]
        return sorted(
            records,
            key=lambda r: (
                r["location"] != self.recent.get(r["type"]),
                bool(artifact_hint(r)),
                r["location"],
                r["type"],
            ),
        )

    def run_label(self, record: dict) -> str:
        coverage = record["coverage"] or {}
        metrics = record["metrics"] or {}
        try:
            location = str(Path(record["location"]).relative_to(self.search_root))
            if location == ".":
                location = Path(record["location"]).name
        except ValueError:
            location = record["location"]
        dataset = (
            f"; {record['dataset_id']}/{record['split']}" if record["dataset_id"] else ""
        )
        count = (
            f"; evaluated {coverage['evaluated_images']}/"
            f"{coverage.get('dataset_images', '?')}"
            if "evaluated_images" in coverage
            else f"; images processed={record.get('images_processed', 'unknown')}"
        )
        suffix = f"; F1={metrics['f1']}" if "f1" in metrics else ""
        issue = f"; {record['issues'][0]}" if record["issues"] else ""
        inference = record.get("inference_settings") or {}
        evaluation = record.get("evaluation_settings") or {}
        shape = inference.get("resolution_hw")
        details = []
        if "confidence" in inference:
            details.append(f"inference confidence={inference['confidence']}")
        if shape:
            details.append("resolution=" + "x".join(map(str, shape)))
        if evaluation:
            details.append(f"evaluation confidence={evaluation.get('confidence', '?')}")
            details.append(f"policy={evaluation.get('matching_policy', '?')}")
            details.append(
                f"match/endpoint={evaluation.get('match_px', '?')}/"
                f"{evaluation.get('endpoint_px', '?')} px"
            )
        hint = artifact_hint(record)
        if hint:
            details.append(hint)
        extra = "\n    " + "; ".join(details) if details else ""
        return (
            f"{location} — {record['type']}: "
            f"{record['status'] or 'unknown'} ({record['record_status']} record)\n"
            f"    "
            f"{record['model_id'] or 'model unknown'}"
            f"{dataset}{count}{suffix}{issue}{extra}"
        )

    def select_runs(
        self, kind: str | None, *, multiple=False, inspect=False
    ) -> list[dict]:
        while True:
            print(f"Runs under {_display(self.search_root)}")
            records = self.records(kind)
            if not records:
                print(
                    "No matching runs. Use option 3 to create inference, then option 4 "
                    "to evaluate it; or choose another directory below."
                )
            if multiple and sum(r["record_status"] == "valid" for r in records) < 2:
                print(
                    "Comparison needs two valid evaluations. Use option 4 to evaluate "
                    "another inference run; the same model/checkpoint is allowed."
                )
            indices = pick(
                [self.run_label(r) for r in records],
                "Select runs (comma-separated; first is baseline)"
                if multiple
                else "Select a run",
                multiple=multiple,
                minimum=2 if multiple else 1,
                custom="Choose another run/search directory",
                default=next(
                    (i for i, r in enumerate(records) if r["record_status"] == "valid"),
                    None,
                )
                if not multiple
                else None,
            )
            if indices is None:
                try:
                    selected_root = self.directory(
                        "Run/search directory", [self.runs_root]
                    )
                    self.search_root = selected_root
                except _Back:
                    pass
                continue
            selected = [records[i] for i in indices]
            if not inspect:
                problems = [
                    r
                    for r in selected
                    if r["record_status"] != "valid" or r["status"] == "running"
                ]
                if problems:
                    print(
                        "Cannot use incomplete or malformed records. Inspect them "
                        "with option 7."
                    )
                    continue
            return selected

    def previous(self) -> None:
        record = self.select_runs(None, inspect=True)[0]
        _json(record)

    def evaluate(self) -> None:
        from breadboard.evaluation import evaluate_run

        print("Evaluate saved predictions; inference is not rerun.")
        run = self.select_runs("inference")[0]
        registry = self.registry()
        print("Checking annotated image correspondence and saved prediction validity...")
        choices, notes = evaluation_choices(run["location"], registry)
        for note in notes:
            print(f"Not available: {note}")
        if not choices:
            print(
                "No matching annotated dataset has usable predictions for this run. "
                "Use option 9 with registered images; raw photos need independently "
                "verified annotation correspondence."
            )
            return
        labels = [
            f"{c['dataset_id']} / {c['split']} — "
            f"{c['covered']}/{c['total']} annotated images "
            f"can be evaluated "
            f"({'partial coverage' if c['covered'] < c['total'] else 'full split'}); "
            f"{c['run_inputs']} run inputs"
            + (" [recorded source]" if c["preferred"] else "")
            for c in choices
        ]
        selected = choices[_select(labels, "Annotated dataset/split", default=0)[0]]
        settings = self.evaluation_settings(run["inference_settings"]["confidence"])
        output = self.output("evaluation")
        self.confirm(
            dict(
                run=Path(run["location"]).name,
                dataset=f"{selected['dataset_id']}/{selected['split']}",
                coverage=f"{selected['covered']}/{selected['total']}",
                settings=settings,
                output=_display(output),
            ),
            "Evaluate saved predictions",
        )
        report = evaluate_run(
            run["location"],
            selected["dataset_id"],
            output,
            split=selected["split"],
            registry=registry,
            **settings,
        )
        self.recent["evaluation"] = report["output_dir"]
        print(
            f"Evaluation: {_display(Path(report['output_dir']) / 'evaluation.json')}; "
            f"status={report['status']}"
        )
        self.evaluation_summary(report)

    def analyze(self) -> None:
        from breadboard.analysis import analyze_evaluation

        print(
            "Inspect saved errors and draw verified-coordinate overlays; "
            "no inference or rescoring."
        )
        run = self.select_runs("evaluation")[0]
        maximum = _number("Maximum overlays (0 for tables only)", 20, integer=True)
        output = self.output("analysis")
        self.confirm(
            dict(evaluation=run["location"], max_overlays=maximum, output=str(output)),
            "Generate report and requested overlays (may read large image archives)",
        )
        report = analyze_evaluation(run["location"], output, max_overlays=maximum)
        print(f"Report: {Path(report['output_dir']) / 'report.html'}")
        self.recent["analysis"] = report["output_dir"]
        print(f"Failure counts: {report['failure_counts']}")
        print(f"Visualization statuses: {report['visualization_counts']}")

    def compare(self) -> None:
        from breadboard.comparison import compare_evaluations

        print(
            "Choose a baseline evaluation. A5 checks compatibility "
            "before offering alternatives."
        )
        baseline = self.select_runs("evaluation")[0]
        while True:
            compatible, reasons = comparison_choices(baseline, self.records("evaluation"))
            for reason in reasons:
                print(f"Not comparable: {reason}")
            if not compatible:
                print(
                    "No compatible alternatives here. Evaluate another run on the same "
                    "images, annotations and scoring settings, or choose another "
                    "directory."
                )
            indices = pick(
                [self.run_label(r) for r in compatible],
                "Compare with (numbers or ranges)",
                multiple=True,
                minimum=1,
                custom="Search another evaluation directory",
            )
            if indices is None:
                with suppress(_Back):
                    self.search_root = self.directory(
                        "Evaluation directory", [self.runs_root]
                    )
                continue
            runs = [baseline, *(compatible[i] for i in indices)]
            break
        output = self.output("comparison")
        locations = [r["location"] for r in runs]
        self.confirm(
            dict(
                baseline=Path(locations[0]).name,
                alternatives=[Path(p).name for p in locations[1:]],
                output=_display(output),
            ),
            "Generate compatible comparison",
        )
        report = compare_evaluations(locations, output, analysis_root=self.runs_root)
        print(f"Report: {_display(Path(report['output_dir']) / 'comparison.html')}")
        if report["repeated_source_inference"]:
            print(
                "These evaluations reuse source inference; they are not independent runs."
            )
        for limitation in report["limitations"]:
            print(f"Note: {limitation}")

    def guided_evaluation(self) -> None:
        print(
            "Guided evaluation: select registered images, then infer, "
            "evaluate and inspect errors."
        )
        registry = self.registry()
        entry = self.choose_model(registry)
        source = self.dataset_images(registry, entry["id"])
        inference = self.inference_settings(entry, customize=False)
        evaluation = self.evaluation_settings(inference["confidence"], customize=False)
        maximum = 20
        print("Recommended error report: up to 20 overlays.")
        if (
            _select(["Use all recommended settings", "Customize settings"], default=0)[0]
            == 1
        ):
            inference = self.inference_settings(entry, customize=True)
            evaluation = self.evaluation_settings(inference["confidence"], customize=True)
            maximum = _number(
                "Maximum error overlays (0 for tables only)", 20, integer=True
            )
        output = self.output("guided-evaluation")
        catalog = source["catalog"]
        self.confirm(
            dict(
                model=entry["id"],
                dataset=f"{catalog['dataset']['id']}/{catalog['split']}",
                selected_images=f"{len(source['rows'])}/{len(catalog['rows'])}",
                inference=inference,
                evaluation=evaluation,
                maximum_overlays=maximum,
                output=_display(output),
            ),
            "Run inference, evaluation and error analysis (potentially expensive)",
        )
        report = run_guided(
            entry["id"],
            source,
            output,
            inference,
            evaluation,
            registry,
            max_overlays=maximum,
        )
        print(f"Workflow {report['status']}: {_display(output / 'workflow.json')}")
        for stage in report["stages"]:
            print(
                f"  {stage['name']}: {stage['status']}"
                + (f" — {stage['error']}" if stage.get("error") else "")
            )
            manifest = {
                "inference": "run.json",
                "evaluation": "evaluation.json",
                "analysis": "analysis.json",
            }[stage["name"]]
            if (Path(stage["output"]) / manifest).is_file():
                self.recent[stage["name"]] = stage["output"]
            if stage.get("metrics") is not None:
                self.evaluation_summary(stage)
            if stage.get("report"):
                print(f"Error report: {_display(stage['report'])}")
                print(f"Visualizations: {stage['visualization_counts']}")
        print(
            "Completed and partial outputs are retained; use a new "
            "directory to retry a failed stage."
        )

    def verify(self) -> None:
        repo = Path(__file__).resolve().parents[1]
        script = repo / "environments/cv/verify.py"
        if not script.is_file():
            raise ValueError(
                "A1 verifier is missing; launch from the full team checkout."
            )
        print(f"Interpreter: {sys.executable}")
        print(
            "Lightweight: locked versions, imports, repository access and "
            "local asset presence."
        )
        print(
            "Full: additionally hash/load the RF-DETR checkpoint and run "
            "one canonical sample."
        )
        print("Neither mode installs packages or downloads assets.")
        full = _yes("Request full verification (potentially expensive)")
        command = [sys.executable, str(script)]
        hartley = self.directory(
            "Hartley repository",
            [
                Path(
                    os.environ.get(
                        "BREADBOARD_HARTLEY_DIR", repo.parent / "resistor-pose-inference"
                    )
                )
            ],
        )
        experiments = self.directory(
            "Evaluation scripts repository",
            [
                Path(
                    os.environ.get(
                        "BREADBOARD_EXPERIMENTS_DIR", repo.parent / "vision-experiments"
                    )
                )
            ],
        )
        command += [
            "--hartley",
            str(Path(hartley).expanduser()),
            "--experiments",
            str(Path(experiments).expanduser()),
        ]
        registry = (
            Registry(config=self.assets_config)
            if self.assets_config
            else Registry(roots={"experiments": Path(experiments).expanduser()})
        )
        # A1 verifies this particular checkpoint and RP170 sample.
        for kind, identifier, asset, flag in (
            ("model", "rf-detr-resistor-synth10kv0-rp170", "checkpoint", "--checkpoint"),
            ("dataset", "rp170-canonical", "images", "--dataset"),
        ):
            check = next(
                c
                for c in registry.check_assets(kind, identifier, checksum=False)
                if c.asset == asset
            )
            if check.path is None:
                raise ValueError(f"A1 asset root not configured: {check.detail}")
            command += [flag, str(check.path)]
        if not full:
            command.append("--lightweight")
        else:
            if (
                _select(
                    ["Use registered RP170 ZIP sample", "Choose a local canonical image"]
                )[0]
                == 1
            ):
                images = self.local_images()
                sample = images[
                    _select([str(p) for p in images], "Select one canonical image")[0]
                ]
                command += ["--image", str(sample)]
            self.confirm(
                dict(command=command), "Load checkpoint and run sample inference"
            )
        print("Running A1 verifier; dependency imports may take a few seconds.")
        result = subprocess.run(  # noqa: S603 - fixed verifier/interpreter, no shell
            command, cwd=repo, text=True, capture_output=True, check=False
        )
        if result.stdout:
            print(result.stdout.rstrip())
        if result.returncode:
            detail = result.stderr.strip().splitlines()
            print(
                f"Verification failed (exit {result.returncode}): "
                f"{detail[-1] if detail else 'See verifier output above.'}"
            )
            print("Use environments/cv/verify.py directly for full diagnostics.")
        else:
            print("Environment verification passed.")


def run_menu(
    *, assets_config: str | Path | None = None, runs_root: str | Path | None = None
) -> int:
    """Run the guided menu on a terminal; direct CLI commands serve automation."""
    if not sys.stdin.isatty():
        print(
            "The menu requires an interactive terminal. Use "
            "infer/evaluate/analyze/compare "
            "or runs list for noninteractive usage.",
            file=sys.stderr,
        )
        return 2
    try:
        menu = _Menu(assets_config, runs_root)
    except (ValueError, OSError) as exc:
        print(f"Invalid menu configuration: {exc}", file=sys.stderr)
        return 2
    actions = {
        "1": lambda: menu.browse("model"),
        "2": lambda: menu.browse("dataset"),
        "3": menu.infer,
        "4": menu.evaluate,
        "5": menu.analyze,
        "6": menu.compare,
        "7": menu.previous,
        "8": menu.verify,
        "9": menu.guided_evaluation,
    }
    print(
        "Choose numbered options; b goes back, q cancels to main. "
        "Ctrl-C cancels; Ctrl-D exits."
    )
    while True:
        try:
            print(TITLE)
            choice = _ask("Select an option")
            if choice == "0":
                print("Goodbye.")
                return 0
            if choice not in actions:
                print("Select an option from 0 to 9.")
                continue
            actions[choice]()
        except (_Cancel, _Back, KeyboardInterrupt):
            print("\nCanceled; returning to main menu. Any partial output is retained.")
        except EOFError:
            print("\nInput closed. Goodbye.")
            return 0
        except (
            ValueError,
            KeyError,
            OSError,
            RuntimeError,
            ImportError,
            BadZipFile,
        ) as exc:
            print(f"Cannot complete operation: {exc}")
            print(
                "Check paths, assets, and settings, then retry. Existing "
                "outputs are retained."
            )
