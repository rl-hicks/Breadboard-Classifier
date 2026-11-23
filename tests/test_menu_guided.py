"""Guided menu and ZIP adapter fixtures; no model loading or real assets."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from breadboard import menu
from breadboard._menu_picker import _Back, _Cancel, pick
from breadboard._menu_sources import dataset_catalog, image_files, stage_images
from breadboard.cli import main
from breadboard.registry import DEFAULT_MANIFEST, Registry

MODEL = "rf-detr-resistor-synth10kv0-rp170"


def answers(monkeypatch, values):
    iterator = iter(values)
    monkeypatch.setattr("builtins.input", lambda prompt: next(iterator))


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.delenv("BREADBOARD_ASSET_CONFIG", raising=False)
    monkeypatch.setattr(menu, "LOCAL_ASSET_CONFIG", tmp_path / "no-config.json")
    monkeypatch.setattr(menu, "REPO", tmp_path)
    return menu._Menu(None, tmp_path / "runs")


@pytest.fixture(params=["rp170", "external"])
def zipped(tmp_path, monkeypatch, request):
    manifest = json.loads(DEFAULT_MANIFEST.read_text())
    dataset = manifest["datasets"][0 if request.param == "rp170" else 1]
    dataset["grouping"]["count"] = None
    split = "val" if request.param == "rp170" else "unsplit"
    dataset.update(image_count=3, splits={split: 3}, annotation_counts={split: 0})
    payload = io.BytesIO()
    Image.new("RGB", (1024, 340), "white").save(payload, format="PNG")
    archive = tmp_path / "images.zip"
    names = ["a.png", "b.png", "c.png"]
    with zipfile.ZipFile(archive, "w") as source:
        for name in names:
            member = f"dataset/images/val/{name}" if request.param == "rp170" else name
            source.writestr(member, payload.getvalue())
            if request.param == "rp170":
                source.writestr(f"dataset/labels/val/{Path(name).stem}.txt", "")
    dataset["assets"]["images"].update(
        root="fixture",
        path="images.zip",
        filename="images.zip",
        sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
    )
    if request.param == "external":
        annotations = tmp_path / "annotations.json"
        annotations.write_text(
            json.dumps(
                {
                    "images": [
                        dict(image=name, width_px=1024, height_px=340, resistors=[])
                        for name in names
                    ]
                }
            )
        )
        dataset["assets"]["annotations"].update(
            root="fixture",
            path=annotations.name,
            filename=annotations.name,
            sha256=hashlib.sha256(annotations.read_bytes()).hexdigest(),
        )
    manifest["datasets"] = [dataset]
    path = tmp_path / "registry.json"
    path.write_text(json.dumps(manifest))
    registry = Registry(path, roots={"fixture": tmp_path})
    legacy = SimpleNamespace(IMAGE_EXTS={".png"}, read_labels=lambda *a: [])
    monkeypatch.setattr(
        "breadboard._evaluation_scoring.load_legacy",
        lambda: (legacy, tmp_path / "helper.py"),
    )
    return registry, dataset["id"], split, archive


def test_picker_pagination_filter_and_ranges(monkeypatch, capsys):
    labels = [f"image-{i:03d}" for i in range(30)]
    answers(monkeypatch, ["n", "/image-02", "21-23"])
    assert pick(labels, multiple=True) == [20, 21, 22]
    text = capsys.readouterr().out
    assert "Page 1/3" in text and "Page 2/3" in text
    assert "image-029" in text  # filtered final page, original indices retained
    assert text.count("image-000") == 1


@pytest.mark.parametrize("value,exception", [("b", _Back), ("q", _Cancel)])
def test_picker_cancel_and_back(monkeypatch, value, exception):
    answers(monkeypatch, [value])
    with pytest.raises(exception):
        pick(["one"])


def test_directory_rejects_zip_and_missing(app, tmp_path, monkeypatch, capsys):
    archive = tmp_path / "not-a-directory.zip"
    archive.touch()
    answers(monkeypatch, ["0", str(archive), str(tmp_path / "missing"), str(tmp_path)])
    assert app.directory("Directory", []) == tmp_path
    assert app.runs_root == tmp_path / "runs"
    assert "not directories" in capsys.readouterr().out


def test_local_input_types_and_nonrecursive_directory(tmp_path):
    (tmp_path / "good.JPG").touch()
    (tmp_path / "other.json").touch()
    (tmp_path / "child").mkdir()
    (tmp_path / "child/hidden.jpg").touch()
    assert image_files(tmp_path) == [tmp_path / "good.JPG"]
    with pytest.raises(ValueError, match="Registered dataset"):
        image_files(tmp_path / "archive.zip")
    with pytest.raises(ValueError, match="existing image"):
        image_files(tmp_path / "other.json")


def test_discovered_files_first_and_invalid_not_remembered(app, tmp_path, monkeypatch):
    examples = tmp_path / "examples"
    examples.mkdir()
    photo = examples / "sample.jpg"
    photo.touch()
    answers(monkeypatch, ["0", str(tmp_path / "bad.zip"), "2"])
    assert app.local_images() == [photo]
    assert app.last_image_dir == examples


def test_custom_path_back_returns_to_file_picker(app, tmp_path, monkeypatch):
    folder = tmp_path / "examples"
    folder.mkdir()
    (folder / "a.jpg").touch()
    answers(monkeypatch, ["0", "b", "2"])
    assert app.local_images() == [folder / "a.jpg"]


def test_default_runs_root_is_checkout_not_cwd(app, tmp_path, monkeypatch):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert menu._Menu(None, None).runs_root == tmp_path / "out"
    assert menu._Menu(None, "custom").runs_root == elsewhere / "custom"


def test_output_picker_unique_and_protected(app, tmp_path, monkeypatch, capsys):
    app.runs_root.mkdir()
    file = tmp_path / "data.zip"
    file.touch()
    answers(monkeypatch, ["0", str(file), "0", str(file / "child"), "1"])
    first = app.output("analysis")
    first.mkdir()
    answers(monkeypatch, ["1"])
    second = app.output("analysis")
    assert second != first and second.parent == app.runs_root
    assert not second.exists()
    assert "Output already exists" in capsys.readouterr().out


def test_saved_run_types_and_bad_path_never_parsed(app, tmp_path, monkeypatch):
    app.runs_root.mkdir()
    root = app.runs_root
    queried = []

    def discovery(path):
        queried.append(path)
        return [
            dict(
                location=str(root / "infer"),
                type="inference",
                record_status="valid",
                status="complete",
                model_id=MODEL,
                dataset_id=None,
                split=None,
                coverage=None,
                metrics=None,
                issues=[],
            ),
            dict(
                location=str(root / "eval"),
                type="evaluation",
                record_status="valid",
                status="partial",
                model_id=MODEL,
                dataset_id="rp170-canonical",
                split="val",
                coverage={"evaluated_images": 1, "dataset_images": 155},
                metrics={"f1": 1},
                issues=[],
            ),
        ]

    monkeypatch.setattr("breadboard.runs.discover_runs", discovery)
    archive = tmp_path / "random.zip"
    archive.touch()
    answers(monkeypatch, ["0", "0", str(archive), "b", "b", "1"])
    assert app.select_runs("evaluation")[0]["type"] == "evaluation"
    assert all(p.is_dir() for p in queried)
    assert app.search_root == root and app.runs_root == root


def test_valid_search_location_does_not_change_output_root(app, tmp_path, monkeypatch):
    alternative = tmp_path / "other-runs"
    alternative.mkdir()
    monkeypatch.setattr("breadboard.runs.discover_runs", lambda path: [])
    answers(monkeypatch, ["0", "0", str(alternative), "q"])
    with pytest.raises(_Cancel):
        app.select_runs("evaluation")
    assert app.search_root == alternative
    assert app.runs_root == tmp_path / "runs"


def test_empty_runs_offer_actionable_next_step(app, monkeypatch, capsys):
    answers(monkeypatch, ["q"])
    with pytest.raises(_Cancel):
        app.select_runs("evaluation", multiple=True)
    text = capsys.readouterr().out
    assert "option 3" in text and "option 4" in text
    assert "two valid evaluations" in text


def test_catalog_reuses_reader_and_copies_only_selected(zipped, tmp_path):
    registry, identifier, split, archive = zipped
    before = archive.read_bytes()
    catalog = dataset_catalog(registry, identifier, split)
    destination = tmp_path / "selected"
    paths = stage_images(catalog, catalog["rows"][1:2], destination)
    assert [p.name for p in paths] == ["b.png"]
    assert not (destination / "a.png").exists()
    provenance = json.loads((destination / "selection.json").read_text())
    assert provenance["dataset_id"] == identifier and provenance["split"] == split
    assert (
        provenance["images"][0]["sha256"]
        == hashlib.sha256(paths[0].read_bytes()).hexdigest()
    )
    assert archive.read_bytes() == before
    with pytest.raises(FileExistsError):
        stage_images(catalog, catalog["rows"][1:2], destination)


def test_checksum_change_prevents_staging(zipped, tmp_path):
    registry, identifier, split, archive = zipped
    catalog = dataset_catalog(registry, identifier, split)
    archive.write_bytes(archive.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="changed"):
        stage_images(catalog, catalog["rows"], tmp_path / "never-created")
    assert not (tmp_path / "never-created").exists()


@pytest.mark.parametrize(
    "mode,tail,count", [("1", ["2"], 1), ("2", ["2"], 2), ("3", ["1,3"], 2), ("4", [], 3)]
)
def test_dataset_image_modes(app, zipped, monkeypatch, mode, tail, count):
    registry, identifier, split, _ = zipped
    answers(monkeypatch, ["1", "1", mode, *tail])
    selected = app.dataset_images(registry, MODEL)
    assert len(selected["rows"]) == count
    assert selected["space"] == "canonical"
    assert selected["catalog"]["dataset"]["id"] == identifier
    assert selected["catalog"]["split"] == split


def test_zip_inference_confirm_before_copy_or_model(app, zipped, tmp_path, monkeypatch):
    registry, identifier, split, _ = zipped
    catalog = dataset_catalog(registry, identifier, split)
    monkeypatch.setattr(app, "registry", lambda: registry)
    monkeypatch.setattr(app, "assets", lambda *a, **k: None)
    monkeypatch.setattr(
        app,
        "inference_source",
        lambda *a: dict(
            catalog=catalog, rows=catalog["rows"], space="canonical", inputs=None
        ),
    )
    output = tmp_path / "run"
    monkeypatch.setattr(app, "output", lambda op: output)
    monkeypatch.setattr(
        "breadboard._menu_workflow.stage_images", lambda *a: pytest.fail("must not copy")
    )
    monkeypatch.setattr(
        "breadboard.inference.run_inference",
        lambda *a, **k: pytest.fail("must not infer"),
    )
    answers(monkeypatch, ["1", "", "n"])
    with pytest.raises(_Cancel):
        app.infer()
    assert not output.exists() and not output.with_name("run-inputs").exists()


def test_zip_inference_uses_copied_paths_and_existing_api(
    app, zipped, tmp_path, monkeypatch
):
    registry, identifier, split, _ = zipped
    catalog = dataset_catalog(registry, identifier, split)
    monkeypatch.setattr(app, "registry", lambda: registry)
    monkeypatch.setattr(app, "assets", lambda *a, **k: None)
    monkeypatch.setattr(
        app,
        "inference_source",
        lambda *a: dict(
            catalog=catalog, rows=catalog["rows"][:1], space="canonical", inputs=None
        ),
    )
    output = tmp_path / "run"
    monkeypatch.setattr(app, "output", lambda op: output)
    calls = []

    def infer(model, inputs, destination, **kwargs):
        calls.append((model, inputs, destination, kwargs))
        assert inputs[0].is_file()
        return dict(
            output_dir=str(destination),
            status="complete",
            summary={"succeeded": 1},
            images=[],
        )

    monkeypatch.setattr("breadboard.inference.run_inference", infer)
    answers(monkeypatch, ["1", "", "y"])
    app.infer()
    assert calls[0][3]["input_space"] == "canonical"
    assert app.recent["inference"] == str(output)
    assert (tmp_path / "run-inputs/selection.json").is_file()


def test_unsafe_zip_members_rejected(zipped, tmp_path):
    from breadboard._menu_sources import _safe_member

    for name in ("../escape.jpg", "/absolute.jpg", "folder\\escape.jpg"):
        with pytest.raises(ValueError, match="Unsafe"):
            _safe_member(zipfile.ZipInfo(name))
    info = zipfile.ZipInfo("link.jpg")
    info.external_attr = 0o120777 << 16
    with pytest.raises(ValueError, match="Unsafe"):
        _safe_member(info)


def test_direct_cli_defaults_unchanged_and_menu_default_is_distinct(monkeypatch):
    calls = []
    monkeypatch.setattr(menu, "run_menu", lambda **kwargs: calls.append(kwargs) or 0)
    assert main(["menu"]) == 0
    assert calls == [dict(assets_config=None, runs_root=None)]
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    from breadboard.cli import cmd_runs_list

    # Existing direct command remains callable without any menu/picker.
    assert callable(cmd_runs_list)


def test_invalid_runs_root_rejected_without_prompt(monkeypatch, tmp_path, capsys):
    path = tmp_path / "archive.zip"
    path.touch()
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(
        "builtins.input", lambda *a: pytest.fail("invalid setup must not prompt")
    )
    assert menu.run_menu(runs_root=path) == 2
    assert "must name a directory" in capsys.readouterr().err


def test_missing_archive_and_unknown_split_reported(zipped):
    registry, identifier, split, archive = zipped
    with pytest.raises(ValueError, match="split"):
        dataset_catalog(registry, identifier, "not-a-split")
    archive.unlink()
    with pytest.raises(ValueError, match="missing"):
        dataset_catalog(registry, identifier, split)


def test_annotation_error_prevents_copy(zipped, tmp_path):
    registry, identifier, split, _ = zipped
    catalog = dataset_catalog(registry, identifier, split)
    catalog["rows"][0]["annotation_error"] = "Missing image annotation record"
    destination = tmp_path / "not-created"
    with pytest.raises(ValueError, match="Missing image annotation"):
        stage_images(catalog, catalog["rows"][:1], destination)
    assert not destination.exists()
