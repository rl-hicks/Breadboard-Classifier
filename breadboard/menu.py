"""Guided terminal input for existing A1-A5 operations; no scoring/model logic."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from zipfile import BadZipFile

from breadboard.registry import Registry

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

 0. Exit
"""


class _Cancel(Exception):
    pass


def _ask(label: str, default: str | None = None) -> str:
    suffix = f" [{default}]" if default is not None else ""
    value = input(f"{label}{suffix}: ").strip()
    if value.lower() in ("q", "cancel"):
        raise _Cancel
    return value or (default if default is not None else "")


def _yes(label: str) -> bool:
    while True:
        value = _ask(label + " (y/n)", "n").lower()
        if value in ("y", "yes", "n", "no"):
            return value in ("y", "yes")
        print("Enter y or n, or q to cancel.")


def _number(label: str, default: float, *, lower=0, upper=math.inf, integer=False):
    while True:
        value = _ask(label, str(default))
        try:
            number = int(value) if integer else float(value)
            if math.isfinite(number) and lower <= number <= upper:
                return number
        except ValueError:
            pass
        print(
            f"Enter a {'whole' if integer else 'finite'} number from {lower} to {upper}."
        )


def _select(labels: list[str], label="Select a number", *, multiple=False) -> list[int]:
    if not labels:
        raise ValueError("No available entries were found.")
    for index, text in enumerate(labels, 1):
        print(f" {index}. {text}")
    while True:
        value = _ask(label)
        try:
            indices = [int(part.strip()) - 1 for part in value.split(",")]
            if (
                len(set(indices)) == len(indices)
                and all(0 <= i < len(labels) for i in indices)
                and (len(indices) >= 2 if multiple else len(indices) == 1)
            ):
                return indices
        except ValueError:
            pass
        print(
            "Enter "
            + (
                "two or more distinct numbers separated by commas."
                if multiple
                else "one listed number."
            )
            + " Use q to cancel."
        )


def _json(value: object) -> None:
    print(json.dumps(value, indent=2, default=str, ensure_ascii=True))


class _Menu:
    def __init__(self, assets_config: str | Path | None, runs_root: str | Path):
        self.assets_config = assets_config or os.environ.get("BREADBOARD_ASSET_CONFIG")
        self.runs_root = Path(runs_root).expanduser()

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
            print(f"  {check.asset}: {check.status} — {check.path or check.detail}")
        print("  Presence only; checksums are verified by the execution API.")
        if require and any(not check.ok for check in checks):
            raise ValueError(
                "Required assets are unavailable. Configure A2 asset roots or "
                "restore local files."
            )

    def entries(self, registry: Registry, kind: str) -> list[dict]:
        identifiers = (
            registry.list_models() if kind == "model" else registry.list_datasets()
        )
        getter = registry.get_model if kind == "model" else registry.get_dataset
        entries = [getter(identifier) for identifier in identifiers]
        for index, entry in enumerate(entries, 1):
            print(f"{index}. {entry['id']}")
            if kind == "model":
                print(
                    f"  architecture={entry['architecture']}; classes={entry['classes']}"
                )
            else:
                print(
                    f"  images={entry['image_count']}; splits={entry['splits']}; "
                    f"annotations={entry['annotation_format']}"
                )
            print(
                f"  Recorded verification: {entry['verification']['status']}; "
                f"metadata schema valid"
            )
            self.assets(registry, kind, entry["id"])
        return entries

    def browse(self, kind: str) -> None:
        print("Inspect registered metadata and local asset presence; no model loading.")
        registry = self.registry()
        entries = self.entries(registry, kind)
        if entries:
            index = _select(
                [entry["id"] for entry in entries], "Inspect metadata (q returns)"
            )[0]
            _json(entries[index])

    def output(self, operation: str) -> Path:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        default = str(self.runs_root / f"{operation}-{stamp}")
        while True:
            path = Path(_ask("New output directory", default)).expanduser().absolute()
            if not path.exists() and not path.is_symlink():
                return path
            print(
                f"Output already exists: {path}. Choose a new directory; "
                f"nothing will be overwritten."
            )

    def confirm(self, config: dict, description: str) -> None:
        print("Configuration:")
        _json(config)
        if not _yes(description + " — proceed"):
            raise _Cancel

    def infer(self) -> None:
        from breadboard.inference import _settings, run_inference

        print(
            "Run the resistor model on photos. Hole assignments and "
            "circuit JSON are predictions, not verified ground truth."
        )
        registry = self.registry()
        entries = self.entries(registry, "model")
        entry = entries[_select([e["id"] for e in entries])[0]]
        _settings(entry, None, None)  # Reject unsupported models before prompting.
        self.assets(registry, "model", entry["id"], require=True)
        while True:
            value = _ask("Image or image directory")
            if not value:
                print("Enter an image or directory path, or q to cancel.")
                continue
            source = Path(value).expanduser()
            if source.is_file() or source.is_dir():
                break
            print("Input does not exist; enter an existing image or directory.")
        spaces = ["raw", "canonical"]
        space = spaces[
            _select(["raw — normalize a photograph", "canonical — already 1024x340"])[0]
        ]
        defaults = entry["inference"]
        confidence = _number(
            "Detection confidence", defaults["confidence_threshold"], upper=1
        )
        while True:
            resolution = _number(
                "Square inference resolution (pixels)",
                defaults["resolution_hw"][0],
                lower=1,
                integer=True,
            )
            try:
                settings = _settings(entry, confidence, resolution)
                break
            except ValueError as exc:
                # A3 is the authority for supported settings.
                print(f"Unsupported configuration: {exc}")
                if entry["architecture"] != "rf-detr":
                    raise
        if not settings["matches_validated_resolution"]:
            print(
                "Supported multiple, but this resolution differs from the "
                "validated A1 size."
            )
        output = self.output("inference")
        visualize = _yes("Save annotated images")
        circuit = _yes("Save predicted partial Netlist JSON")
        config = dict(
            model=entry["id"],
            input=str(source),
            input_space=space,
            settings=settings,
            output=str(output),
            visualize=visualize,
            circuit_json=circuit,
        )
        self.confirm(
            config,
            "Checksum checkpoint, load model, and run inference (potentially expensive)",
        )
        report = run_inference(
            entry["id"],
            source,
            output,
            input_space=space,
            confidence=confidence,
            resolution=resolution,
            visualize=visualize,
            circuit_json=circuit,
            registry=registry,
        )
        print(
            f"Run: {Path(report['output_dir']) / 'run.json'}; status={report['status']}"
        )
        _json(report["summary"])
        for image in report["images"]:
            if image["status"] != "success":
                print(
                    f"  {image['input_path']}: {image['status']} — {image.get('error')}"
                )

    def records(self, kind: str | None = None) -> list[dict]:
        from breadboard.runs import discover_runs

        self.runs_root = Path(
            _ask("Search runs under directory", str(self.runs_root))
        ).expanduser()
        records = discover_runs(self.runs_root)
        if kind:
            records = [r for r in records if r["type"] == kind]
        for index, record in enumerate(records, 1):
            print(
                f"{index}. {record['location']} [{record['type']}: "
                f"{record['record_status']}/{record['status']}]"
            )
            print(
                f"  model={record['model_id']}; dataset={record['dataset_id']}; "
                f"split={record['split']}"
            )
            print(
                f"  processed={record['images_processed']}; "
                f"evaluated={record['images_evaluated']}"
            )
            coverage = record["coverage"] or {}
            print(
                f"  coverage={coverage.get('evaluated_images', '?')}/"
                f"{coverage.get('dataset_images', '?')} dataset images"
            )
            metrics = record["metrics"] or {}
            if metrics:
                print(
                    "  "
                    + "; ".join(
                        f"{key}={metrics[key]}"
                        for key in ("tp", "fp", "fn", "precision", "recall", "f1")
                        if key in metrics
                    )
                )
            for issue in record["issues"]:
                print(f"  Note: {issue}")
        if not records:
            print("No matching runs found. Check the search directory.")
        return records

    def select_runs(self, kind: str, *, multiple=False) -> list[dict]:
        records = self.records(kind)
        indices = _select(
            [r["location"] for r in records],
            "Select run numbers, comma-separated" if multiple else "Select a run number",
            multiple=multiple,
        )
        selected = [records[i] for i in indices]
        for record in selected:
            if record["record_status"] != "valid" or record["status"] == "running":
                raise ValueError(
                    f"Cannot use {record['location']}: {record['record_status']}; "
                    f"{record['issues']}. Inspect it with option 7."
                )
        return selected

    def previous(self) -> None:
        print(
            "Read saved run metadata; incomplete or malformed records are "
            "shown explicitly."
        )
        records = self.records()
        if records:
            index = _select(
                [r["location"] for r in records], "Inspect a run (q returns)"
            )[0]
            _json(records[index])

    def evaluate(self) -> None:
        from breadboard.evaluation import evaluate_run

        print(
            "Score saved raw predictions against registered annotations; "
            "inference is not rerun."
        )
        run = self.select_runs("inference")[0]
        registry = self.registry()
        entries = self.entries(registry, "dataset")
        compatible = []
        for entry in entries:
            issues = registry.compatibility(run["model_id"], entry["id"])
            if issues:
                print(f"Not compatible: {entry['id']}: {'; '.join(issues)}")
            else:
                compatible.append(entry)
        dataset = compatible[
            _select([e["id"] for e in compatible], "Select a compatible dataset")[0]
        ]
        self.assets(registry, "dataset", dataset["id"], require=True)
        splits = list(dataset["splits"])
        split = splits[_select(splits, "Select dataset split")[0]]
        print(
            "These are pixel endpoint metrics; exact physical-hole "
            "accuracy is not established."
        )
        for limitation in dataset.get("limitations", []):
            print(f"  Note: {limitation}")
        match = _number("Maximum matching distance (pixels)", 8.0)
        endpoint = _number(
            "Both-endpoints success tolerance (pixels)", min(8.0, match), upper=match
        )
        dedup = _number("Duplicate endpoint tolerance (pixels)", 8.0)
        floor = run["inference_settings"]["confidence"]
        confidence = _number(
            "Confidence (cannot recover predictions below saved threshold)",
            floor,
            lower=floor,
            upper=1,
        )
        policies = ["gated-max-cardinality-v1", "legacy-hungarian-postgate-v1"]
        print("Default policy corrects the historical distance-gate matching issue.")
        policy = _ask("Matching policy (gated or legacy)", "gated")
        while policy not in ("gated", "legacy"):
            print("Enter gated or legacy.")
            policy = _ask("Matching policy", "gated")
        policy = policies[policy == "legacy"]
        output = self.output("evaluation")
        config = dict(
            run=run["location"],
            dataset=dataset["id"],
            split=split,
            match_px=match,
            endpoint_px=endpoint,
            dedup_px=dedup,
            confidence=confidence,
            matching_policy=policy,
            output=str(output),
        )
        self.confirm(
            config,
            "Verify dataset checksums and evaluate saved predictions (may take time)",
        )
        report = evaluate_run(
            run["location"],
            dataset["id"],
            output,
            split=split,
            match_px=match,
            endpoint_px=endpoint,
            dedup_px=dedup,
            confidence=confidence,
            matching_policy=policy,
            registry=registry,
        )
        print(
            f"Evaluation: {Path(report['output_dir']) / 'evaluation.json'}; "
            f"status={report['status']}"
        )
        print("Metrics (evaluated images only):")
        _json(report["metrics"])
        print("Coverage:")
        _json(report["coverage"])
        for limitation in report["limitations"]:
            print(f"Note: {limitation}")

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
        print(f"Failure counts: {report['failure_counts']}")
        print(f"Visualization statuses: {report['visualization_counts']}")

    def compare(self) -> None:
        from breadboard.comparison import compare_evaluations

        print(
            "Compare saved evaluations with A5's strict compatibility "
            "checks; no rescoring."
        )
        print("Same-model runs are allowed. The first selected run is the baseline.")
        runs = self.select_runs("evaluation", multiple=True)
        output = self.output("comparison")
        locations = [r["location"] for r in runs]
        self.confirm(
            dict(
                evaluations=locations,
                output=str(output),
                analysis_root=str(self.runs_root),
            ),
            "Check compatibility and generate comparison",
        )
        report = compare_evaluations(locations, output, analysis_root=self.runs_root)
        print(f"Report: {Path(report['output_dir']) / 'comparison.html'}")
        if report["repeated_source_inference"]:
            print(
                "These evaluations reuse source inference; they are not independent runs."
            )
        for limitation in report["limitations"]:
            print(f"Note: {limitation}")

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
        hartley = _ask(
            "Hartley repository",
            os.environ.get(
                "BREADBOARD_HARTLEY_DIR", str(repo.parent / "resistor-pose-inference")
            ),
        )
        experiments = _ask(
            "vision-experiments repository",
            os.environ.get(
                "BREADBOARD_EXPERIMENTS_DIR", str(repo.parent / "vision-experiments")
            ),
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
            sample = _ask("Canonical sample image (Enter uses A1's RP170 ZIP)")
            if sample:
                command += ["--image", str(Path(sample).expanduser())]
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
    *, assets_config: str | Path | None = None, runs_root: str | Path = "out"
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
    menu = _Menu(assets_config, runs_root)
    actions = {
        "1": lambda: menu.browse("model"),
        "2": lambda: menu.browse("dataset"),
        "3": menu.infer,
        "4": menu.evaluate,
        "5": menu.analyze,
        "6": menu.compare,
        "7": menu.previous,
        "8": menu.verify,
    }
    print("Enter q or cancel at any prompt to return. Ctrl-C cancels; Ctrl-D exits.")
    while True:
        try:
            print(TITLE)
            choice = _ask("Select an option")
            if choice == "0":
                print("Goodbye.")
                return 0
            if choice not in actions:
                print("Select an option from 0 to 8.")
                continue
            actions[choice]()
        except (_Cancel, KeyboardInterrupt):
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
