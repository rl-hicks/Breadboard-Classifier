"""A6.2 context previews and orchestration; scoring stays in the existing APIs."""

from __future__ import annotations

import copy
import json

import pytest
from test_comparison import factory as comparison_factory  # noqa: F401
from test_comparison import save
from test_menu_guided import MODEL, answers, app, zipped  # noqa: F401

from breadboard import menu
from breadboard._menu_context import artifact_hint, comparison_choices, evaluation_choices
from breadboard._menu_picker import _Cancel, _yes, pick
from breadboard._menu_sources import dataset_catalog
from breadboard._menu_workflow import run_guided
from breadboard.registry import Registry
from breadboard.runs import discover_runs


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


@pytest.mark.parametrize(
    "labels,default,expected",
    [
        (["only"], None, [0]),
        (["one", "two"], 1, [1]),
    ],
)
def test_enter_default_is_displayed(monkeypatch, labels, default, expected):
    prompts = []
    monkeypatch.setattr("builtins.input", lambda prompt: prompts.append(prompt) or "")
    assert pick(labels, default=default) == expected
    assert f"[{expected[0] + 1}]" in prompts[0]


def test_filter_never_accepts_hidden_default(monkeypatch):
    answers(monkeypatch, ["/two", ""])
    assert pick(["one", "two"], default=0) == [1]


def test_enter_does_not_confirm_expense(monkeypatch):
    answers(monkeypatch, [""])
    assert not _yes("Run inference")


@pytest.fixture
def saved(zipped, tmp_path):  # noqa: F811
    registry, identifier, split, _ = zipped
    catalog = dataset_catalog(registry, identifier, split)
    model = registry.get_model(MODEL)
    row = catalog["rows"][0]
    root = tmp_path / "saved"
    record = dict(
        id="first",
        input_path=row["image"],
        input_sha256=row["sha256"],
        input_image_size_wh=[1024, 340],
        status="success",
        outputs={"raw": "raw.json"},
        error=None,
    )
    run = dict(
        schema_version=1,
        status="complete",
        model_id=MODEL,
        architecture="rf-detr",
        model_metadata=model,
        checkpoint={"sha256": model["assets"]["checkpoint"]["sha256"]},
        settings=dict(
            input_space="canonical",
            model_space="canonical",
            confidence=0.5,
            resolution_hw=[696, 696],
        ),
        images=[record],
    )
    raw = dict(
        schema_version=1,
        image_id="first",
        model_id=MODEL,
        input_path=record["input_path"],
        input_sha256=row["sha256"],
        coordinate_space="canonical",
        image_size_wh=[1024, 340],
        keypoint_schema=model["keypoints"],
        confidence_threshold=0.5,
        detections=[],
    )
    write(root / "run.json", run)
    write(root / "raw.json", raw)
    return registry, identifier, split, root, run, raw


def test_actual_correspondence_and_partial_coverage(saved):
    registry, identifier, split, root, run, _raw = saved
    choices, notes = evaluation_choices(root, registry)
    assert notes == []
    assert choices == [
        dict(
            dataset_id=identifier,
            split=split,
            covered=1,
            total=3,
            run_inputs=1,
            preferred=False,
            failures=[],
        )
    ]
    catalog = registry.get_dataset(identifier)
    write(
        root.with_name("saved-inputs") / "selection.json",
        dict(
            dataset_id=identifier,
            split=split,
            archive_sha256=catalog["assets"]["images"]["sha256"],
        ),
    )
    assert evaluation_choices(root, registry)[0][0]["preferred"]
    # Provenance is only a hint; it cannot override the actual image bytes.
    run["images"][0]["input_sha256"] = "f" * 64
    write(root / "run.json", run)
    choices, notes = evaluation_choices(root, registry)
    assert not choices and "no unique" in notes[0]


@pytest.mark.parametrize(
    "problem",
    [
        "different_image",
        "raw_coordinates",
        "malformed_raw",
        "missing_raw",
        "duplicate_input",
        "failed_input",
    ],
)
def test_schema_compatibility_is_not_image_correspondence(saved, problem):
    registry, _, _, root, run, raw = saved
    if problem == "different_image":
        run["images"][0].update(input_path="elsewhere.png", input_sha256="f" * 64)
    elif problem == "raw_coordinates":
        run["settings"]["input_space"] = "raw"
    elif problem == "malformed_raw":
        raw["coordinate_space"] = "raw"
        write(root / "raw.json", raw)
    elif problem == "missing_raw":
        (root / "raw.json").unlink()
    elif problem == "duplicate_input":
        duplicate = copy.deepcopy(run["images"][0])
        duplicate["id"] = "second"
        run["images"].append(duplicate)
    else:
        run["images"][0]["status"] = "inference_error"
    write(root / "run.json", run)
    choices, notes = evaluation_choices(root, registry)
    assert not choices and notes


def test_unique_hash_fallback_and_annotation_failure(saved, monkeypatch):
    registry, _, _, root, run, raw = saved
    from breadboard._menu_context import dataset_catalog as catalog_reader

    catalog = catalog_reader(registry, saved[1], saved[2])
    # The normal fixture uses identical image bytes; use one row for unique fallback.
    catalog["rows"] = catalog["rows"][:1]
    monkeypatch.setattr("breadboard._menu_context.dataset_catalog", lambda *a: catalog)
    run["images"][0]["input_path"] = raw["input_path"] = "renamed.png"
    write(root / "run.json", run)
    write(root / "raw.json", raw)
    assert evaluation_choices(root, registry)[0][0]["covered"] == 1
    catalog["rows"][0]["annotation_error"] = "missing annotation"
    assert not evaluation_choices(root, registry)[0]


def test_comparison_uses_a5_compatibility(comparison_factory, tmp_path):  # noqa: F811
    baseline = comparison_factory("baseline")
    comparison_factory("different-predictions", improved=True)
    different = comparison_factory("different-tolerance")
    different["report"]["settings"]["endpoint_px"] = 4
    save(different)
    records = discover_runs(tmp_path)
    base = next(r for r in records if r["location"] == str(baseline["path"]))
    compatible, reasons = comparison_choices(base, records)
    assert [r["location"].split("/")[-1] for r in compatible] == ["different-predictions"]
    assert any("endpoint_px" in reason for reason in reasons)


def test_artifact_labels_are_only_naming_hints():
    assert (
        artifact_hint({"location": "/out/smoke/example"})
        == "likely test/verification (name-based)"
    )
    assert not artifact_hint({"location": "/out/my-experiment"})


@pytest.fixture
def stages(tmp_path, monkeypatch):
    calls = []
    source = dict(catalog={"dataset": {"id": "dataset"}, "split": "val"}, rows=[{}])

    def infer(model, source, output, settings, registry):
        calls.append("inference")
        write(output / "run.json", {})
        return dict(
            status="complete",
            summary={"succeeded": 1},
            images=[{"outputs": {"raw": "raw.json"}}],
        )

    def evaluate(run, dataset, output, **kwargs):
        calls.append("evaluation")
        write(output / "evaluation.json", {})
        return dict(
            status="partial",
            metrics={"tp": 1},
            limitations=["Partial coverage"],
            coverage={"evaluated_images": 1, "dataset_images": 3},
        )

    def analyze(evaluation, output, **kwargs):
        calls.append("analysis")
        write(output / "analysis.json", {})
        (output / "report.html").write_text("report")
        return {"visualization_counts": {"generated": 1}}

    monkeypatch.setattr("breadboard._menu_workflow.infer_selected", infer)
    monkeypatch.setattr("breadboard.evaluation.evaluate_run", evaluate)
    monkeypatch.setattr("breadboard.analysis.analyze_evaluation", analyze)
    return source, tmp_path / "workflow", calls


def test_workflow_keeps_standard_outputs_and_coverage(stages):
    source, output, calls = stages
    report = run_guided(MODEL, source, output, {}, {"match_px": 8}, Registry())
    assert calls == ["inference", "evaluation", "analysis"]
    assert report["status"] == "partial"
    assert report["stages"][1]["coverage"]["evaluated_images"] == 1
    assert (output / "analysis/report.html").exists()
    assert json.loads((output / "workflow.json").read_text()) == report
    with pytest.raises(FileExistsError):
        run_guided(MODEL, source, output, {}, {}, Registry())


@pytest.mark.parametrize("stage", ["inference", "evaluation", "analysis"])
@pytest.mark.parametrize("error", [ValueError("unavailable"), KeyboardInterrupt()])
def test_workflow_failure_preserves_completed_stages(stages, monkeypatch, stage, error):
    source, output, calls = stages
    paths = {
        "inference": "breadboard._menu_workflow.infer_selected",
        "evaluation": "breadboard.evaluation.evaluate_run",
        "analysis": "breadboard.analysis.analyze_evaluation",
    }

    def fail(*a, **kw):
        raise error

    monkeypatch.setattr(paths[stage], fail)
    report = run_guided(MODEL, source, output, {}, {}, Registry())
    index = list(paths).index(stage)
    assert calls == list(paths)[:index]
    assert report["status"] == (
        "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
    )
    assert all(s["status"] == "skipped" for s in report["stages"][index + 1 :])
    assert (output / "workflow.json").exists()
    if index:
        assert (output / "inference/run.json").exists()


def test_no_raw_predictions_stops_workflow(stages, monkeypatch):
    source, output, calls = stages
    monkeypatch.setattr(
        "breadboard._menu_workflow.infer_selected",
        lambda *a: dict(
            status="failed", summary={"succeeded": 0}, images=[{"outputs": {}}]
        ),
    )
    report = run_guided(MODEL, source, output, {}, {}, Registry())
    assert not calls
    assert report["status"] == "failed"
    assert "No saved raw" in report["stages"][0]["error"]


@pytest.mark.parametrize("confirm", ["y", ""])
def test_guided_menu_recommended_settings(app, monkeypatch, confirm):  # noqa: F811
    model = Registry().get_model(MODEL)
    source = dict(
        catalog={"dataset": {"id": "dataset"}, "split": "val", "rows": [{}]}, rows=[{}]
    )
    monkeypatch.setattr(app, "registry", Registry)
    monkeypatch.setattr(app, "choose_model", lambda reg: model)
    monkeypatch.setattr(app, "dataset_images", lambda *a: source)
    calls = []

    def guided(model_id, source, output, inference, evaluation, registry, **kwargs):
        calls.append((inference, evaluation, kwargs))
        return dict(status="complete", stages=[])

    monkeypatch.setattr(menu, "run_guided", guided)
    answers(monkeypatch, ["", "", confirm])
    if confirm:
        app.guided_evaluation()
        inference, evaluation, kwargs = calls[0]
        assert inference == dict(
            confidence=0.5, resolution=696, visualize=True, circuit_json=False
        )
        assert evaluation["matching_policy"] == "gated-max-cardinality-v1"
        assert kwargs == {"max_overlays": 20}
    else:
        with pytest.raises(_Cancel):
            app.guided_evaluation()
        assert not calls
