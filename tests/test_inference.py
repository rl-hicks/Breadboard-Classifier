"""A3 batch/output tests: tiny images and fake model, no checkpoint loading."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from breadboard import inference
from breadboard.cli import main
from breadboard.netlist import Component, Netlist, Pin
from breadboard.registry import Registry

MODEL = "rf-detr-resistor-synth10kv0-rp170"


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.delenv("BREADBOARD_ASSET_CONFIG", raising=False)
    entry = Registry().get_model(MODEL)
    checkpoint = tmp_path / "model.bin"
    checkpoint.write_bytes(b"tiny fixture checkpoint")
    entry["assets"] = {
        "checkpoint": {
            "root": "fixtures",
            "path": "model.bin",
            "filename": "model.bin",
            "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        }
    }
    manifest = tmp_path / "registry.json"

    def registry():
        manifest.write_text(
            json.dumps({"schema_version": 1, "models": [entry], "datasets": []})
        )
        return Registry(manifest, roots={"fixtures": tmp_path})

    canonical = tmp_path / "canonical.png"
    Image.new("RGB", (1024, 340)).save(canonical)
    raw = tmp_path / "raw.png"
    Image.new("RGB", (128, 64)).save(raw)
    helpers_dir = tmp_path / "hartley"
    helpers_dir.mkdir()
    (helpers_dir / "helpers.py").write_text("# fake helpers source")
    calls = SimpleNamespace(load=[], predict=[], normalize=[], map=[], helpers=[])
    points = np.array([[[80.0, 80.0], [112.0, 80.0]], [[80.1, 80.0], [112.0, 80.0]]])

    def prediction(image):
        calls.predict.append(image.shape)
        return SimpleNamespace(
            xy=points.copy(),
            detection_confidence=np.array([0.9, 0.7]),
            class_id=np.array([0, 0]),
            data={"xyxy": np.array([[70.0, 70.0, 120.0, 90.0]] * 2)},
        )

    def load_model(entry, checkpoint, settings):
        calls.load.append((copy.deepcopy(entry), checkpoint, copy.deepcopy(settings)))
        return prediction

    def normalize(image):
        calls.normalize.append(image.shape)
        return SimpleNamespace(
            ok=True,
            confidence=1.0,
            oriented=True,
            column_margin=0.05,
            photo_to_canonical=np.eye(3),
            canonical=np.zeros((340, 1024, 3), dtype=np.uint8),
        )

    def components(classes, keypoints):
        calls.map.append((classes, keypoints))
        if not len(keypoints.xy):
            return []
        return [
            Component(
                "resistor-a1-a3", "resistor", {"1": Pin("a1", 0.9), "2": Pin("a3", 0.9)}
            )
        ]

    helpers = SimpleNamespace(
        keypoints_to_components=components,
        draw_keypoints=lambda image, kp: image.copy(),
        draw_components=lambda components, res: np.zeros(
            (res[1], res[0], 3), dtype=np.uint8
        ),
    )

    def load_helpers(directory):
        calls.helpers.append(directory)
        return helpers

    monkeypatch.setattr(inference, "_load_model", load_model)
    monkeypatch.setattr(inference, "_normalize", normalize)
    monkeypatch.setattr(inference, "_load_helpers", load_helpers)
    monkeypatch.setattr(inference.importlib.metadata, "version", lambda name: "fixture")
    return SimpleNamespace(
        root=tmp_path,
        entry=entry,
        registry=registry,
        checkpoint=checkpoint,
        canonical=canonical,
        raw=raw,
        helpers_dir=helpers_dir,
        helpers=helpers,
        calls=calls,
        prediction=prediction,
    )


def run(world, inputs=None, **kwargs):
    return inference.run_inference(
        MODEL,
        world.canonical if inputs is None else inputs,
        world.root / "output",
        registry=world.registry(),
        hartley_dir=world.helpers_dir,
        input_space=kwargs.pop("input_space", "canonical"),
        **kwargs,
    )


def read_output(world, record, key):
    return json.loads((world.root / "output" / record["outputs"][key]).read_text())


def test_single_image_preserves_raw_predictions(world):
    report = run(world)
    assert report["status"] == "complete"
    assert report["summary"]["succeeded"] == 1
    record = report["images"][0]
    raw = read_output(world, record, "raw")
    assert raw["coordinate_space"] == "canonical"
    assert raw["image_size_wh"] == [1024, 340]
    assert raw["detections"][0] == {
        "id": "detection-0000",
        "class_id": 0,
        "component_class": "resistor",
        "confidence": 0.9,
        "bbox_xyxy": [70.0, 70.0, 120.0, 90.0],
        "keypoints_xy": [[80.0, 80.0], [112.0, 80.0]],
    }
    assert len(raw["detections"]) == 2
    assert (
        record["input_sha256"] == hashlib.sha256(world.canonical.read_bytes()).hexdigest()
    )
    assert set(record["outputs"]) == {"raw"}
    assert not world.calls.map and not world.calls.normalize
    saved = json.loads((world.root / "output/run.json").read_text())
    assert saved == report


def test_batch_is_sorted_loads_once_and_has_collision_free_ids(world):
    directory = world.root / "batch"
    directory.mkdir()
    for name in ("z.png", "a.png"):
        Image.new("RGB", (1024, 340)).save(directory / name)
    report = run(world, [directory, world.canonical])
    assert [Path(i["input_path"]).name for i in report["images"]] == [
        "a.png",
        "z.png",
        "canonical.png",
    ]
    assert len(world.calls.load) == 1 and len(world.calls.predict) == 3
    assert [i["id"] for i in report["images"]] == ["000000", "000001", "000002"]
    assert len({i["outputs"]["raw"] for i in report["images"]}) == 3


def test_same_input_twice_has_distinct_outputs(world):
    report = run(world, [world.canonical, world.canonical])
    assert report["summary"]["succeeded"] == 2
    assert report["images"][0]["outputs"]["raw"] != report["images"][1]["outputs"]["raw"]


def test_raw_input_uses_rectifier_and_records_homography(world):
    report = run(world, world.raw, input_space="raw")
    assert world.calls.normalize == [(64, 128, 3)]
    assert world.calls.predict == [(340, 1024, 3)]
    record = report["images"][0]
    assert record["input_image_size_wh"] == [128, 64]
    assert record["normalization"]["photo_to_canonical"] == np.eye(3).tolist()
    assert record["normalization"]["status"] == "accepted"
    assert read_output(world, record, "raw")["coordinate_space"] == "canonical"


@pytest.mark.parametrize(
    "result,status",
    [
        (None, "normalization_failed"),
        (
            SimpleNamespace(
                ok=False,
                confidence=0.75,
                oriented=False,
                column_margin=0.01,
                photo_to_canonical=np.eye(3),
            ),
            "normalization_rejected",
        ),
    ],
)
def test_normalization_failures_are_not_dropped(world, monkeypatch, result, status):
    monkeypatch.setattr(inference, "_normalize", lambda image: result)
    report = run(world, [world.raw, world.raw], input_space="raw")
    assert [i["status"] for i in report["images"]] == [status, status]
    assert report["summary"]["failed"] == 2
    assert not world.calls.predict


def test_normalizer_exception_is_reported(world, monkeypatch):
    def fail(image):
        raise FileNotFoundError("normalizer checkpoint missing")

    monkeypatch.setattr(inference, "_normalize", fail)
    report = run(world, world.raw, input_space="raw")
    assert report["images"][0]["status"] == "normalization_error"
    assert "checkpoint missing" in report["images"][0]["error"]


def test_missing_and_invalid_images_keep_batch_running(world):
    invalid = world.root / "broken.jpg"
    invalid.write_bytes(b"not an image")
    report = run(world, [world.root / "missing.jpg", invalid, world.canonical])
    assert [i["status"] for i in report["images"]] == [
        "invalid_input",
        "invalid_input",
        "success",
    ]
    assert report["status"] == "partial_failure"
    assert len(world.calls.predict) == 1


def test_wrong_canonical_size_is_rejected(world):
    report = run(world, world.raw)
    assert report["images"][0]["status"] == "invalid_input"
    assert "canonical dimensions" in report["images"][0]["error"]
    assert not world.calls.predict


def test_empty_directory_and_subdirectory_have_statuses(world):
    empty = world.root / "empty"
    empty.mkdir()
    report = run(world, empty)
    assert report["images"][0]["status"] == "invalid_input"
    assert "Empty input directory" in report["images"][0]["error"]


def test_directory_does_not_silently_skip_invalid_children(world):
    directory = world.root / "batch"
    directory.mkdir()
    (directory / "subdirectory").mkdir()
    (directory / "notes.txt").write_text("not an image")
    Image.new("RGB", (1024, 340)).save(directory / "ok.png")
    report = run(world, directory)
    assert report["summary"]["total"] == 3
    assert report["summary"]["succeeded"] == 1


def test_netlist_and_visualizations_are_predictions_separate_from_raw(world):
    report = run(world, circuit_json=True, visualize=True)
    record = report["images"][0]
    raw = read_output(world, record, "raw")
    processed = read_output(world, record, "processed")
    netlist = Netlist.from_json(read_output(world, record, "netlist"))
    assert len(raw["detections"]) == 2 and len(processed["components"]) == 1
    assert processed["is_ground_truth"] is False and processed["partial"] is True
    assert netlist.components[0].pins["1"].hole == "a1"
    assert netlist.name.startswith("Predicted partial")
    assert world.calls.map[0][0] == ["resistor"]
    for key in ("annotated", "holes"):
        with Image.open(world.root / "output" / record["outputs"][key]) as image:
            assert image.size == (1024, 340)


def test_postprocessing_failure_retains_raw(world, monkeypatch):
    def fail(classes, keypoints):
        raise RuntimeError("mapping failed")

    monkeypatch.setattr(world.helpers, "keypoints_to_components", fail)
    report = run(world, circuit_json=True)
    record = report["images"][0]
    assert record["status"] == "postprocessing_error"
    assert len(read_output(world, record, "raw")["detections"]) == 2


def test_visualization_failure_retains_json(world, monkeypatch):
    def fail(image, keypoints):
        raise RuntimeError("drawing failed")

    monkeypatch.setattr(world.helpers, "draw_keypoints", fail)
    report = run(world, circuit_json=True, visualize=True)
    record = report["images"][0]
    assert record["status"] == "visualization_error"
    assert set(record["outputs"]) == {"raw", "processed", "netlist"}


def test_inference_exception_reports_failure_and_continues(world, monkeypatch):
    count = 0

    def predict(image):
        nonlocal count
        count += 1
        if count == 1:
            raise RuntimeError("inference failed")
        return world.prediction(image)

    monkeypatch.setattr(inference, "_load_model", lambda *args: predict)
    report = run(world, [world.canonical, world.canonical])
    assert [i["status"] for i in report["images"]] == ["inference_error", "success"]


def test_model_initialization_failure_has_manifest(world, monkeypatch):
    def fail(*args):
        raise RuntimeError("bad checkpoint configuration")

    monkeypatch.setattr(inference, "_load_model", fail)
    report = run(world)
    assert report["images"][0]["status"] == "initialization_error"
    assert report["status"] == "failed"
    assert (world.root / "output/run.json").is_file()


def test_empty_predictions_are_valid(world, monkeypatch):
    monkeypatch.setattr(
        inference,
        "_load_model",
        lambda *args: (
            lambda image: SimpleNamespace(
                xy=np.empty((0, 0, 2)),
                detection_confidence=None,
                class_id=None,
                data={},
            )
        ),
    )
    report = run(world, circuit_json=True, visualize=True)
    record = report["images"][0]
    assert record["status"] == "success"
    assert read_output(world, record, "raw")["detections"] == []
    assert Netlist.from_json(read_output(world, record, "netlist")).components == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("class_id", np.array([99, 0])),
        ("detection_confidence", np.array([float("nan"), 0.7])),
        ("xy", np.zeros((2, 3, 2))),
    ],
)
def test_invalid_model_output_is_reported(world, monkeypatch, field, value):
    prediction = world.prediction(np.zeros((1, 1, 3)))
    setattr(prediction, field, value)
    monkeypatch.setattr(inference, "_load_model", lambda *args: lambda image: prediction)
    report = run(world)
    assert report["images"][0]["status"] == "inference_error"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"confidence": -1},
        {"confidence": 1.1},
        {"confidence": float("nan")},
        {"confidence": True},
        {"resolution": 704},
        {"resolution": 0},
        {"resolution": True},
        {"input_space": "unknown"},
    ],
)
def test_invalid_configuration_does_not_create_outputs(world, kwargs):
    with pytest.raises(inference.InferenceError):
        run(world, **kwargs)
    assert not (world.root / "output").exists() and not world.calls.load


def test_valid_overrides_are_recorded_without_substitution(world):
    report = run(world, confidence=0.35, resolution=720)
    assert report["settings"]["confidence"] == 0.35
    assert report["settings"]["resolution_hw"] == [720, 720]
    assert report["settings"]["matches_validated_resolution"] is False


def test_unknown_registry_model(world):
    with pytest.raises(KeyError, match="Unknown model"):
        inference.run_inference(
            "unknown", world.canonical, world.root / "output", registry=world.registry()
        )
    assert not (world.root / "output").exists()


@pytest.mark.parametrize("condition", ["missing", "changed"])
def test_checkpoint_validation_before_loading(world, condition):
    if condition == "missing":
        world.checkpoint.unlink()
    else:
        world.checkpoint.write_bytes(b"wrong bytes")
    with pytest.raises(inference.InferenceError, match=r"missing|checksum_mismatch"):
        run(world)
    assert not world.calls.load and not (world.root / "output").exists()


@pytest.mark.parametrize(
    "field,value",
    [
        ("architecture", "unsupported"),
        ("input_space", "raw"),
        ("classes", ["wire"]),
    ],
)
def test_unsupported_registered_metadata_is_rejected(world, field, value):
    world.entry[field] = value
    with pytest.raises(inference.InferenceError):
        run(world)


@pytest.mark.parametrize("as_file", [False, True])
def test_existing_output_is_never_overwritten(world, as_file):
    output = world.root / "output"
    if as_file:
        output.write_text("keep")
    else:
        output.mkdir()
        (output / "keep.txt").write_text("keep")
    with pytest.raises(inference.InferenceError, match="Output already exists"):
        run(world)
    assert (output if as_file else output / "keep.txt").read_text() == "keep"
    assert not world.calls.load


def test_empty_input_list_is_configuration_error(world):
    with pytest.raises(inference.InferenceError, match="at least one"):
        run(world, [])


def test_cli_success_and_partial_failure_exit_codes(world, monkeypatch, capsys):
    registry = world.registry()
    monkeypatch.setattr("breadboard.registry.Registry", lambda **kwargs: registry)
    code = main(
        [
            "infer",
            str(world.canonical),
            "--model",
            MODEL,
            "-o",
            str(world.root / "cli-output"),
            "--input-space",
            "canonical",
            "--hartley-dir",
            str(world.helpers_dir),
            "--circuit-json",
            "--visualize",
        ]
    )
    assert code == 0 and "success" in capsys.readouterr().out
    code = main(
        [
            "infer",
            str(world.root / "missing.png"),
            "--model",
            MODEL,
            "-o",
            str(world.root / "cli-failure"),
            "--input-space",
            "canonical",
        ]
    )
    assert code == 1 and "invalid_input" in capsys.readouterr().out


def test_cli_setup_error_exit_code(world, monkeypatch, capsys):
    registry = world.registry()
    monkeypatch.setattr("breadboard.registry.Registry", lambda **kwargs: registry)
    code = main(
        [
            "infer",
            str(world.canonical),
            "--model",
            MODEL,
            "-o",
            str(world.root / "cli-output"),
            "--resolution",
            "704",
        ]
    )
    assert code == 2 and "setup failed" in capsys.readouterr().err


def test_missing_bbox_is_not_invented(world, monkeypatch):
    prediction = world.prediction(np.zeros((1, 1, 3)))
    prediction.data = {}
    monkeypatch.setattr(inference, "_load_model", lambda *args: lambda image: prediction)
    report = run(world)
    raw = read_output(world, report["images"][0], "raw")
    assert all(detection["bbox_xyxy"] is None for detection in raw["detections"])


def test_missing_normalizer_checkpoint_never_calls_rectify(tmp_path, monkeypatch):
    import breadboard.rectify as rectifier

    monkeypatch.setattr(rectifier, "MODEL_DIR", tmp_path)

    def unexpected(image):
        pytest.fail("rectify could download an absent checkpoint")

    monkeypatch.setattr(rectifier, "rectify", unexpected)
    with pytest.raises(FileNotFoundError, match="Missing local normalizer checkpoint"):
        inference._normalize(np.zeros((10, 10, 3), dtype=np.uint8))
