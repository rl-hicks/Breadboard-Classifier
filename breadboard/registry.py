"""A2 asset metadata, local presence/checksums, and direct-use compatibility.

No model imports, archive extraction, inference, evaluation, or network access.
Loading validates the manifest; asset checks and compatibility are separate.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

DEFAULT_MANIFEST = Path(__file__).with_name("registry.json")
_ID = re.compile(r"[a-z0-9][a-z0-9_-]*")
_SHA256 = re.compile(r"[0-9a-fA-F]{64}")


class RegistryError(ValueError):
    """Malformed manifest or local path configuration."""


def _require(condition: bool, where: str, message: str) -> None:
    if not condition:
        raise RegistryError(f"{where}: {message}")


def _object(value: Any, where: str) -> dict:
    _require(isinstance(value, dict), where, "expected an object")
    return value


def _text(value: Any, where: str) -> str:
    _require(
        isinstance(value, str) and bool(value.strip()), where, "expected nonempty text"
    )
    return value


def _strings(value: Any, where: str, *, nonempty: bool = False) -> list:
    _require(isinstance(value, list), where, "expected a list of strings")
    if nonempty:
        _require(bool(value), where, "must not be empty")
    for item in value:
        _text(item, where)
    _require(len(set(value)) == len(value), where, "duplicate values")
    return value


def _size(value: Any, where: str) -> None:
    _require(
        isinstance(value, list)
        and len(value) == 2
        and all(type(n) is int and n > 0 for n in value),
        where,
        "expected two positive integer dimensions",
    )


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        _require(key not in result, key, "duplicate JSON key")
        result[key] = value
    return result


def _read_json(path: Path) -> dict:
    try:
        return _object(
            json.loads(
                path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_keys
            ),
            str(path),
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RegistryError(f"Cannot read JSON {path}: {exc}") from exc


def _validate_entry(entry: Any, kind: str, where: str) -> None:
    entry = _object(entry, where)
    identifier = _text(entry.get("id"), f"{where}.id")
    _require(
        bool(_ID.fullmatch(identifier)), where, "id must use lowercase letters/digits/_/-"
    )
    assets = _object(entry.get("assets"), f"{where}.assets")
    primary = "checkpoint" if kind == "model" else "images"
    _require(primary in assets, where, f"assets must contain {primary}")
    for name, value in assets.items():
        loc = f"{where}.assets.{name}"
        _text(name, loc)
        asset = _object(value, loc)
        root = _text(asset.get("root"), f"{loc}.root")
        _require(bool(_ID.fullmatch(root)), loc, "invalid root name")
        path = _text(asset.get("path"), f"{loc}.path")
        relative = PurePosixPath(path)
        _require(
            not relative.is_absolute()
            and ".." not in relative.parts
            and relative.name != ""
            and "\\" not in path
            and ":" not in path,
            loc,
            "path must be a portable relative POSIX file path without '..'",
        )
        filename = _text(asset.get("filename"), f"{loc}.filename")
        _require(relative.name == filename, loc, "filename must equal the path basename")
        digest = _text(asset.get("sha256"), f"{loc}.sha256")
        _require(
            bool(_SHA256.fullmatch(digest)), loc, "sha256 must contain 64 hex digits"
        )

    _strings(entry.get("classes"), f"{where}.classes", nonempty=True)
    keypoints = _object(entry.get("keypoints"), f"{where}.keypoints")
    _text(keypoints.get("schema"), f"{where}.keypoints.schema")
    names = _strings(keypoints.get("names"), f"{where}.keypoints.names", nonempty=True)
    definitions = _strings(
        keypoints.get("definitions"),
        f"{where}.keypoints.definitions",
        nonempty=True,
    )
    _require(len(names) == len(definitions), where, "each keypoint needs a definition")
    _require(
        keypoints.get("ordering")
        in ("x_ascending", "annotation_order", "fixed", "unknown"),
        where,
        "unsupported keypoint ordering",
    )
    _require(
        type(keypoints.get("interchangeable")) is bool,
        where,
        "keypoints.interchangeable must be boolean",
    )
    _require(
        entry.get("input_space") in ("canonical", "raw", "unknown"),
        where,
        "input_space must be canonical, raw, or unknown",
    )
    _require(
        "image_size_wh" in entry, where, "image_size_wh is required (null if unknown)"
    )
    if entry["image_size_wh"] is not None:
        _size(entry["image_size_wh"], f"{where}.image_size_wh")
    provenance = _object(entry.get("provenance"), f"{where}.provenance")
    _text(provenance.get("description"), f"{where}.provenance.description")
    _strings(
        provenance.get("references"), f"{where}.provenance.references", nonempty=True
    )
    verification = _object(entry.get("verification"), f"{where}.verification")
    _require(
        verification.get("status")
        in ("runtime_verified", "asset_verified", "documented", "unavailable"),
        where,
        "invalid verification status",
    )
    for field in ("verified", "documented", "unknown"):
        _strings(verification.get(field), f"{where}.verification.{field}")
    _strings(entry.get("limitations"), f"{where}.limitations")

    if kind == "model":
        _text(entry.get("architecture"), f"{where}.architecture")
        inference = _object(entry.get("inference"), f"{where}.inference")
        _size(inference.get("resolution_hw"), f"{where}.inference.resolution_hw")
        multiple = inference.get("resolution_multiple")
        _require(
            type(multiple) is int and multiple > 0,
            where,
            "resolution_multiple must be a positive integer",
        )
        _require(
            all(n % multiple == 0 for n in inference["resolution_hw"]),
            where,
            "inference resolution is not divisible by resolution_multiple",
        )
        _text(inference.get("device"), f"{where}.inference.device")
        _text(inference.get("loader"), f"{where}.inference.loader")
        threshold = inference.get("confidence_threshold")
        _require(
            type(threshold) in (float, int) and 0 <= threshold <= 1,
            where,
            "confidence_threshold must be in [0, 1]",
        )
        return

    count = entry.get("image_count")
    _require(type(count) is int and count >= 0, where, "image_count must be nonnegative")
    splits = _object(entry.get("splits"), f"{where}.splits")
    _require(bool(splits), where, "splits must be nonempty; use unsplit if appropriate")
    for name, size in splits.items():
        _text(name, f"{where}.splits")
        _require(
            type(size) is int and size >= 0, where, "split counts must be nonnegative"
        )
    _require(sum(splits.values()) == count, where, "split counts must sum to image_count")
    _text(entry.get("annotation_format"), f"{where}.annotation_format")
    annotation_asset = _text(entry.get("annotation_asset"), f"{where}.annotation_asset")
    _require(
        annotation_asset in assets, where, "annotation_asset must reference an asset"
    )
    _require(
        type(entry.get("physical_splits_verified")) is bool,
        where,
        "physical_splits_verified must be boolean",
    )
    holes = _object(entry.get("exact_hole_labels"), f"{where}.exact_hole_labels")
    _require(
        holes.get("status") in ("absent", "unknown", "unverified", "verified"),
        where,
        "invalid exact_hole_labels.status",
    )
    _text(holes.get("details"), f"{where}.exact_hole_labels.details")
    grouping = _object(entry.get("grouping"), f"{where}.grouping")
    _require(
        grouping.get("status") in ("unknown", "documented", "inferred", "verified"),
        where,
        "invalid grouping.status",
    )
    _require(
        type(grouping.get("independently_verified")) is bool,
        where,
        "grouping.independently_verified must be boolean",
    )
    _require(
        (grouping["status"] == "verified") == grouping["independently_verified"],
        where,
        "grouping verification flag contradicts its status",
    )
    group_count = grouping.get("count")
    _require(
        group_count is None or (type(group_count) is int and 0 < group_count <= count),
        where,
        "grouping.count must be null or between 1 and image_count",
    )
    if entry["physical_splits_verified"]:
        _require(
            grouping["independently_verified"],
            where,
            "verified physical splits require verified grouping",
        )
    for field in ("method", "source", "limitations"):
        _text(grouping.get(field), f"{where}.grouping.{field}")


def validate_manifest(manifest: Any) -> None:
    """Raise RegistryError with field context; does not inspect asset contents."""
    manifest = _object(manifest, "manifest")
    _require(
        type(manifest.get("schema_version")) is int and manifest["schema_version"] == 1,
        "manifest.schema_version",
        "only version 1 is supported",
    )
    for kind, plural in (("model", "models"), ("dataset", "datasets")):
        entries = manifest.get(plural)
        _require(isinstance(entries, list), plural, "expected a list")
        seen = set()
        for index, entry in enumerate(entries):
            where = f"{plural}[{index}]"
            _validate_entry(entry, kind, where)
            _require(entry["id"] not in seen, where, f"duplicate {kind} id {entry['id']}")
            seen.add(entry["id"])


@dataclass(frozen=True)
class AssetCheck:
    """One asset's current local state; 'present' does not imply checksum verification."""

    asset: str
    path: Path | None
    status: str
    detail: str

    @property
    def ok(self) -> bool:
        return self.status in ("present", "verified")


class Registry:
    """Read validated metadata, with machine-local asset roots kept outside the manifest.

    Config is {'roots': {'name': '/path'}}. Relative config values resolve against
    its directory; explicit roots resolve against cwd and override config values.
    BREADBOARD_ASSET_CONFIG supplies the config filename when config is omitted.
    Returned entries are copies so callers cannot invalidate loaded metadata.
    """

    def __init__(
        self,
        manifest: str | Path = DEFAULT_MANIFEST,
        *,
        config: str | Path | None = None,
        roots: dict[str, str | Path] | None = None,
    ) -> None:
        data = _read_json(Path(manifest))
        validate_manifest(data)
        self._entries = {
            kind: {entry["id"]: entry for entry in data[plural]}
            for kind, plural in (("model", "models"), ("dataset", "datasets"))
        }
        self._roots: dict[str, Path] = {}
        config = config or os.environ.get("BREADBOARD_ASSET_CONFIG")
        if config:
            config_path = Path(config).expanduser().resolve()
            values = _object(_read_json(config_path).get("roots"), "config.roots")
            self._set_roots(values, config_path.parent)
        if roots is not None:
            self._set_roots(_object(roots, "roots"), Path.cwd())

    def _set_roots(self, values: dict, base: Path) -> None:
        for name, value in values.items():
            _require(
                isinstance(name, str) and bool(_ID.fullmatch(name)),
                "roots",
                "root names must use lowercase letters/digits/_/-",
            )
            _require(
                isinstance(value, (str, Path)) and bool(str(value).strip()),
                f"roots.{name}",
                "expected a nonempty local directory path",
            )
            path = Path(value).expanduser()
            self._roots[name] = (base / path).resolve()

    def list_models(self) -> list[str]:
        return sorted(self._entries["model"])

    def list_datasets(self) -> list[str]:
        return sorted(self._entries["dataset"])

    def _entry(self, kind: str, identifier: str) -> dict:
        _require(kind in self._entries, "kind", "expected model or dataset")
        if identifier not in self._entries[kind]:
            raise KeyError(f"Unknown {kind} identifier: {identifier!r}")
        return self._entries[kind][identifier]

    def get_model(self, identifier: str) -> dict:
        return copy.deepcopy(self._entry("model", identifier))

    def get_dataset(self, identifier: str) -> dict:
        return copy.deepcopy(self._entry("dataset", identifier))

    def check_assets(
        self,
        kind: str,
        identifier: str,
        *,
        checksum: bool = True,
    ) -> list[AssetCheck]:
        """Check all entry assets, reporting failures individually without downloading."""
        checks = []
        for name, asset in self._entry(kind, identifier)["assets"].items():
            root = self._roots.get(asset["root"])
            if root is None:
                checks.append(
                    AssetCheck(
                        name,
                        None,
                        "unconfigured",
                        f"Configure asset root {asset['root']!r}",
                    )
                )
                continue
            path = root / asset["path"]
            try:
                if not path.is_file():
                    checks.append(AssetCheck(name, path, "missing", "Not a regular file"))
                    continue
                if not checksum:
                    checks.append(
                        AssetCheck(name, path, "present", "Checksum not checked")
                    )
                    continue
                digest = hashlib.sha256()
                with path.open("rb") as source:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        digest.update(chunk)
                actual = digest.hexdigest()
                expected = asset["sha256"].lower()
                status = "verified" if actual == expected else "checksum_mismatch"
                checks.append(
                    AssetCheck(
                        name, path, status, f"expected={expected}; actual={actual}"
                    )
                )
            except OSError as exc:
                checks.append(AssetCheck(name, path, "unreadable", str(exc)))
        return checks

    def compatibility(self, model_id: str, dataset_id: str) -> list[str]:
        """Return direct-use incompatibilities; [] means metadata matches, not accuracy.

        No rectification, class filtering, resizing, or endpoint conversion is done.
        Endpoint order can differ only when both schemas declare interchangeability.
        """
        model = self._entry("model", model_id)
        dataset = self._entry("dataset", dataset_id)
        errors = []
        if set(model["classes"]) != set(dataset["classes"]):
            errors.append("Component class sets differ; no implicit class filtering")
        mk, dk = model["keypoints"], dataset["keypoints"]
        if mk["schema"] != dk["schema"] or set(mk["names"]) != set(dk["names"]):
            errors.append("Keypoint schemas or endpoint names differ")
        if mk["interchangeable"] != dk["interchangeable"]:
            errors.append("Keypoint interchangeability differs")
        if "unknown" in (mk["ordering"], dk["ordering"]):
            errors.append("Keypoint ordering is unknown")
        elif not (mk["interchangeable"] and dk["interchangeable"]) and (
            mk["ordering"] != dk["ordering"] or mk["names"] != dk["names"]
        ):
            errors.append("Ordered keypoints have incompatible ordering")
        if "unknown" in (model["input_space"], dataset["input_space"]):
            errors.append("Input coordinate space is unknown")
        elif model["input_space"] != dataset["input_space"]:
            errors.append("Input coordinate spaces differ; no implicit rectification")
        ms, ds = model["image_size_wh"], dataset["image_size_wh"]
        if ms is not None and ds is not None and ms != ds:
            errors.append("Image dimensions differ; no implicit resizing")
        elif (ms is None or ds is None) and "canonical" in (
            model["input_space"],
            dataset["input_space"],
        ):
            errors.append("Canonical image dimensions are unknown")
        return errors
