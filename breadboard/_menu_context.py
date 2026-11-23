"""Read-only menu previews using existing A4a validation and A5 compatibility.

No inference, resistor matching, metric calculation, or result files are produced.
The execution APIs remain authoritative and revalidate before writing results.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import suppress
from pathlib import Path
from zipfile import BadZipFile

from breadboard._menu_sources import dataset_catalog
from breadboard.registry import Registry, _read_json


def evaluation_choices(
    location: str | Path, registry: Registry
) -> tuple[list[dict], list[str]]:
    """Find annotated splits with actual, valid saved-prediction correspondence.

    Candidate identity follows A4a's name-first/unique-byte-hash fallback. Its own
    run/raw validators decide whether coordinates, identity and predictions can
    be used. This is a coverage preview only, never an accuracy calculation.
    """
    from breadboard.evaluation import _raw_predictions, _validate_run

    root = Path(location).expanduser().resolve()
    run = _read_json(root / "run.json")
    model = registry.get_model(run["model_id"])
    hint = {}
    provenance = root.with_name(root.name + "-inputs") / "selection.json"
    if provenance.is_file():
        # A broken optional hint must never establish correspondence.
        with suppress(ValueError, OSError):
            hint = _read_json(provenance)
    choices, notes = [], []
    for identifier in registry.list_datasets():
        dataset = registry.get_dataset(identifier)
        try:
            problems = registry.compatibility(model["id"], identifier)
            if problems:
                raise ValueError("; ".join(problems))
            _validate_run(run, model, dataset)
        except (ValueError, KeyError, TypeError, OSError, BadZipFile) as exc:
            notes.append(f"{identifier}: {exc}")
            continue
        for split in dataset["splits"]:
            try:
                catalog = dataset_catalog(registry, identifier, split)
                rows = catalog["rows"]
                by_name = {row["image"]: row for row in rows}
                by_hash = defaultdict(list)
                for row in rows:
                    if row["sha256"] is not None:
                        by_hash[row["sha256"]].append(row["image"])
                inputs = defaultdict(list)
                for record in run["images"]:
                    name = Path(record["input_path"]).name
                    candidates = by_hash.get(record.get("input_sha256"), [])
                    if name in by_name:
                        inputs[name].append(record)
                    elif len(candidates) == 1:
                        inputs[candidates[0]].append(record)
                covered, failures = [], []
                for row in rows:
                    found = inputs[row["image"]]
                    if row["annotation_error"] or len(found) != 1:
                        continue
                    record = found[0]
                    if (
                        record["status"]
                        not in (
                            "success",
                            "postprocessing_error",
                            "visualization_error",
                            "output_error",
                        )
                        or record.get("input_sha256") != row["sha256"]
                    ):
                        continue
                    try:
                        _raw_predictions(root, record, row, model, run)
                        covered.append(row["image"])
                    except (
                        ValueError,
                        KeyError,
                        TypeError,
                        AttributeError,
                        OSError,
                    ) as exc:
                        failures.append(f"{row['image']}: {exc}")
                if not covered:
                    detail = (
                        failures[0]
                        if failures
                        else (
                            "no unique, checksum-matched annotated images "
                            "with usable saved predictions"
                        )
                    )
                    notes.append(f"{identifier}/{split}: {detail}")
                    continue
                preferred = (
                    hint.get("dataset_id") == identifier
                    and hint.get("split") == split
                    and hint.get("archive_sha256")
                    == dataset["assets"]["images"]["sha256"]
                )
                choices.append(
                    dict(
                        dataset_id=identifier,
                        split=split,
                        covered=len(covered),
                        total=len(rows),
                        run_inputs=len(run["images"]),
                        preferred=preferred,
                        failures=failures,
                    )
                )
            except (ValueError, KeyError, TypeError, OSError, BadZipFile) as exc:
                notes.append(f"{identifier}/{split}: {exc}")
    return sorted(
        choices,
        key=lambda c: (not c["preferred"], -c["covered"], c["dataset_id"], c["split"]),
    ), notes


def comparison_choices(
    baseline: dict, candidates: list[dict]
) -> tuple[list[dict], list[str]]:
    """Use exactly A5's snapshot validation and pairwise decisions, without reports."""
    from breadboard.comparison import _decisions, _snapshot

    base = Path(baseline["location"]).resolve()
    snapshot = _snapshot(base / "evaluation.json")
    compatible, reasons = [], []
    for candidate in candidates:
        path = Path(candidate["location"]).resolve()
        if path == base:
            continue
        try:
            if candidate["record_status"] != "valid" or candidate["status"] == "running":
                raise ValueError(
                    f"{candidate['record_status']} record; inspect with option 7"
                )
            other = _snapshot(path / "evaluation.json")
            decision = _decisions([snapshot, other])[0]
            if decision["compatible"]:
                compatible.append(candidate)
            else:
                reasons.append(f"{path.name}: {'; '.join(decision['reasons'])}")
        except (ValueError, OSError) as exc:
            reasons.append(f"{path.name}: {exc}")
    return compatible, reasons


def artifact_hint(record: dict) -> str:
    """Explicitly heuristic: keep all records, never call a naming hint provenance."""
    names = Path(record["location"]).parts
    if any(
        any(word in part.lower() for word in ("smoke", "verification", "pytest", "test_"))
        for part in names
    ):
        return "likely test/verification (name-based)"
    return ""
