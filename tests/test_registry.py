"""A2 metadata and file checks use only tiny local files, never real models/datasets."""

from __future__ import annotations

import hashlib
import json

import pytest

from breadboard.registry import Registry, RegistryError, validate_manifest


@pytest.fixture(autouse=True)
def no_user_config(monkeypatch):
    monkeypatch.delenv("BREADBOARD_ASSET_CONFIG", raising=False)


@pytest.fixture
def manifest(tmp_path):
    def asset(name, content):
        (tmp_path / name).write_bytes(content)
        return {
            "root": "fixtures",
            "filename": name,
            "path": name,
            "sha256": hashlib.sha256(content).hexdigest(),
        }

    def common(identifier, assets):
        return {
            "id": identifier,
            "assets": assets,
            "classes": ["resistor"],
            "keypoints": {
                "schema": "resistor-endpoints",
                "names": ["end_0", "end_1"],
                "definitions": ["First insertion point", "Second insertion point"],
                "ordering": "x_ascending",
                "interchangeable": True,
            },
            "input_space": "canonical",
            "image_size_wh": [1024, 340],
            "provenance": {"description": "Synthetic fixture", "references": ["test"]},
            "verification": {
                "status": "documented",
                "verified": [],
                "documented": ["Test data"],
                "unknown": [],
            },
            "limitations": ["Not a real model or dataset"],
        }

    model = common("model-1", {"checkpoint": asset("checkpoint.bin", b"model fixture")})
    model.update(
        architecture="rf-detr",
        inference={
            "resolution_hw": [696, 696],
            "resolution_multiple": 24,
            "device": "cpu",
            "confidence_threshold": 0.5,
            "loader": "test",
        },
    )
    dataset = common(
        "dataset-1",
        {
            "images": asset("images.zip", b"image fixture"),
            "annotations": asset("labels.json", b"annotation fixture"),
        },
    )
    dataset.update(
        annotation_format="test-json",
        annotation_asset="annotations",
        image_count=2,
        splits={"unsplit": 2},
        physical_splits_verified=False,
        exact_hole_labels={"status": "absent", "details": "No physical hole labels"},
        grouping={
            "status": "unknown",
            "count": None,
            "independently_verified": False,
            "method": "unknown",
            "source": "unknown",
            "limitations": "unknown",
        },
    )
    return {"schema_version": 1, "models": [model], "datasets": [dataset]}


def load(tmp_path, manifest, **kwargs):
    path = tmp_path / "registry.json"
    path.write_text(json.dumps(manifest))
    return Registry(path, **kwargs)


def test_valid_manifest_listing_lookup_and_copies(tmp_path, manifest):
    registry = load(tmp_path, manifest)
    assert registry.list_models() == ["model-1"]
    assert registry.list_datasets() == ["dataset-1"]
    assert registry.get_dataset("dataset-1")["splits"] == {"unsplit": 2}
    model = registry.get_model("model-1")
    model["classes"].append("wire")
    assert registry.get_model("model-1")["classes"] == ["resistor"]


def test_bundled_manifest_is_valid_without_assets():
    registry = Registry()
    assert registry.list_models() == ["rf-detr-resistor-synth10kv0-rp170"]
    assert registry.list_datasets() == ["external-resistors-67", "rp170-canonical"]
    for identifier in registry.list_datasets():
        entry = registry.get_dataset(identifier)
        assert entry["physical_splits_verified"] is False
        assert entry["exact_hole_labels"]["status"] == "absent"
        assert registry.compatibility(registry.list_models()[0], identifier) == []


@pytest.mark.parametrize(
    "kind,identifier,expected",
    [
        ("model", "model-1", ["checkpoint"]),
        ("dataset", "dataset-1", ["images", "annotations"]),
    ],
)
def test_present_and_matching_checksums(tmp_path, manifest, kind, identifier, expected):
    registry = load(tmp_path, manifest, roots={"fixtures": tmp_path})
    checks = registry.check_assets(kind, identifier)
    assert [c.asset for c in checks] == expected
    assert all(c.status == "verified" and c.ok for c in checks)
    checks = registry.check_assets(kind, identifier, checksum=False)
    assert all(c.status == "present" and "not checked" in c.detail for c in checks)


def test_missing_and_incorrect_assets_are_separate(tmp_path, manifest):
    registry = load(tmp_path, manifest, roots={"fixtures": tmp_path})
    (tmp_path / "images.zip").write_bytes(b"changed")
    (tmp_path / "labels.json").unlink()
    checks = registry.check_assets("dataset", "dataset-1")
    assert [c.status for c in checks] == ["checksum_mismatch", "missing"]
    assert all(not c.ok for c in checks)
    assert "actual=" in checks[0].detail


def test_unconfigured_root_does_not_prevent_listing(tmp_path, manifest):
    registry = load(tmp_path, manifest)
    check = registry.check_assets("model", "model-1")[0]
    assert check.status == "unconfigured"
    assert check.path is None and not check.ok
    assert "fixtures" in check.detail
    assert registry.list_models() == ["model-1"]


def test_unreadable_asset_is_reported(tmp_path, manifest, monkeypatch):
    registry = load(tmp_path, manifest, roots={"fixtures": tmp_path})
    asset_path = tmp_path / "checkpoint.bin"
    path_type = type(asset_path)
    original = path_type.open

    def denied(self, *args, **kwargs):
        if self == asset_path:
            raise PermissionError("fixture denied")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(path_type, "open", denied)
    check = registry.check_assets("model", "model-1")[0]
    assert check.status == "unreadable" and not check.ok
    assert "fixture denied" in check.detail


def test_relative_config_env_and_explicit_root_override(tmp_path, manifest, monkeypatch):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    config = config_dir / "paths.json"
    config.write_text(json.dumps({"roots": {"fixtures": ".."}}))
    monkeypatch.setenv("BREADBOARD_ASSET_CONFIG", str(config))
    registry = load(tmp_path, manifest)
    assert registry.check_assets("model", "model-1")[0].status == "verified"
    registry = load(tmp_path, manifest, roots={"fixtures": tmp_path / "absent"})
    assert registry.check_assets("model", "model-1")[0].status == "missing"
    registry = load(tmp_path, manifest, config=config)
    assert registry.check_assets("dataset", "dataset-1")[1].status == "verified"


@pytest.mark.parametrize(
    "config_text",
    [
        "not json",
        '{"roots":[]}',
        '{"roots":{"fixtures":null}}',
        '{"roots":{"fixtures":""}}',
        '{"roots":{"fixtures":"/one","fixtures":"/two"}}',
    ],
)
def test_invalid_config_is_clear(tmp_path, manifest, config_text):
    config = tmp_path / "paths.json"
    config.write_text(config_text)
    with pytest.raises(RegistryError):
        load(tmp_path, manifest, config=config)


@pytest.mark.parametrize("kind", ["model", "dataset"])
def test_unknown_identifiers(tmp_path, manifest, kind):
    registry = load(tmp_path, manifest)
    with pytest.raises(KeyError, match=f"Unknown {kind} identifier"):
        getattr(registry, f"get_{kind}")("not-registered")
    with pytest.raises(KeyError):
        registry.check_assets(kind, "not-registered")


def test_unknown_kind_and_compatibility_identifier(tmp_path, manifest):
    registry = load(tmp_path, manifest)
    with pytest.raises(RegistryError, match="expected model or dataset"):
        registry.check_assets("other", "model-1")
    with pytest.raises(KeyError, match="Unknown dataset"):
        registry.compatibility("model-1", "unknown")


@pytest.mark.parametrize(
    "field",
    [
        "id",
        "assets",
        "classes",
        "keypoints",
        "input_space",
        "image_size_wh",
        "provenance",
        "verification",
        "limitations",
        "architecture",
        "inference",
    ],
)
def test_missing_required_model_metadata(manifest, field):
    del manifest["models"][0][field]
    with pytest.raises(RegistryError, match="models"):
        validate_manifest(manifest)


@pytest.mark.parametrize(
    "path", ["/absolute.bin", "../outside.bin", "C:/file.bin", "dir\\file.bin"]
)
def test_nonportable_asset_paths(manifest, path):
    manifest["models"][0]["assets"]["checkpoint"]["path"] = path
    with pytest.raises(RegistryError, match="portable relative"):
        validate_manifest(manifest)


def test_bad_digest_and_filename(manifest):
    asset = manifest["models"][0]["assets"]["checkpoint"]
    asset["sha256"] = "not-sha256"
    with pytest.raises(RegistryError, match="sha256"):
        validate_manifest(manifest)
    asset["sha256"] = "a" * 64
    asset["filename"] = "different.bin"
    with pytest.raises(RegistryError, match="basename"):
        validate_manifest(manifest)


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("image_count", -1, "image_count"),
        ("image_count", True, "image_count"),
        ("splits", {"train": 1}, "sum"),
        ("splits", {"unsplit": -1}, "nonnegative"),
        ("annotation_asset", "missing", "annotation_asset"),
        ("physical_splits_verified", "yes", "boolean"),
        ("physical_splits_verified", True, "verified grouping"),
    ],
)
def test_invalid_dataset_metadata(manifest, field, value, message):
    manifest["datasets"][0][field] = value
    with pytest.raises(RegistryError, match=message):
        validate_manifest(manifest)


@pytest.mark.parametrize(
    "field,value",
    [
        ("resolution_hw", [704, 704]),
        ("resolution_hw", [0, 696]),
        ("resolution_multiple", 0),
        ("resolution_multiple", True),
        ("confidence_threshold", 1.1),
        ("confidence_threshold", float("nan")),
    ],
)
def test_invalid_inference_settings(manifest, field, value):
    manifest["models"][0]["inference"][field] = value
    with pytest.raises(RegistryError):
        validate_manifest(manifest)


def test_invalid_schema_and_duplicate_ids(manifest):
    manifest["schema_version"] = True
    with pytest.raises(RegistryError, match="version 1"):
        validate_manifest(manifest)
    manifest["schema_version"] = 1
    manifest["models"].append(manifest["models"][0])
    with pytest.raises(RegistryError, match="duplicate model id"):
        validate_manifest(manifest)


def test_invalid_keypoints_and_grouping(manifest):
    kp = manifest["models"][0]["keypoints"]
    kp["names"].append("third")
    with pytest.raises(RegistryError, match="definition"):
        validate_manifest(manifest)
    kp["names"].pop()
    manifest["datasets"][0]["grouping"]["status"] = "verified"
    with pytest.raises(RegistryError, match="contradicts"):
        validate_manifest(manifest)


def test_bad_manifest_json_and_duplicate_keys(tmp_path):
    path = tmp_path / "registry.json"
    for text in ("not JSON", '{"schema_version":1,"schema_version":2}'):
        path.write_text(text)
        with pytest.raises(RegistryError):
            Registry(path)


def test_symmetric_endpoints_allow_annotation_order(tmp_path, manifest):
    manifest["datasets"][0]["keypoints"]["ordering"] = "annotation_order"
    manifest["datasets"][0]["keypoints"]["names"].reverse()
    registry = load(tmp_path, manifest)
    assert registry.compatibility("model-1", "dataset-1") == []


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("classes", ["wire"], "class sets"),
        ("input_space", "raw", "spaces differ"),
        ("input_space", "unknown", "space is unknown"),
        ("image_size_wh", [800, 600], "dimensions differ"),
        ("image_size_wh", None, "dimensions are unknown"),
    ],
)
def test_incompatible_classes_spaces_and_dimensions(
    tmp_path, manifest, field, value, message
):
    manifest["datasets"][0][field] = value
    registry = load(tmp_path, manifest)
    assert any(message in e for e in registry.compatibility("model-1", "dataset-1"))


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("schema", "different-semantics", "schemas"),
        ("names", ["tip_0", "tip_1"], "endpoint names"),
        ("interchangeable", False, "interchangeability"),
        ("ordering", "unknown", "ordering is unknown"),
    ],
)
def test_incompatible_keypoint_schemas(tmp_path, manifest, field, value, message):
    manifest["datasets"][0]["keypoints"][field] = value
    registry = load(tmp_path, manifest)
    assert any(message in e for e in registry.compatibility("model-1", "dataset-1"))


def test_ordered_endpoints_require_same_order(tmp_path, manifest):
    for kind in ("models", "datasets"):
        manifest[kind][0]["keypoints"]["interchangeable"] = False
    manifest["datasets"][0]["keypoints"]["ordering"] = "annotation_order"
    registry = load(tmp_path, manifest)
    assert "Ordered keypoints have incompatible ordering" in registry.compatibility(
        "model-1",
        "dataset-1",
    )
