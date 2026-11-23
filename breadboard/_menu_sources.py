"""Menu-only adapter for selected images in the existing registered ZIP formats.

The evaluation reader supplies image identity and split rules. No scoring,
inference, annotation editing, or automatic extraction of an entire ZIP occurs.
"""

from __future__ import annotations

import json
import shutil
import stat
import zipfile
from pathlib import Path, PurePosixPath

from breadboard.registry import Registry

IMAGE_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
    ".heic",
    ".heif",
}


def image_files(path: Path) -> list[Path]:
    """Validate a local image/directory; directories include immediate images only."""
    path = path.expanduser().resolve()
    if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
        return [path]
    if path.is_dir():
        files = sorted(
            p
            for p in path.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        )
        if files:
            return files
        raise ValueError(
            "No supported images in this directory (subfolders are not scanned)."
        )
    if path.suffix.lower() == ".zip":
        raise ValueError(
            "Use Registered dataset images for ZIP input; select a registered archive."
        )
    raise ValueError(
        "Choose an existing image or image directory (JPEG, PNG, HEIC, TIFF, WebP, BMP)."
    )


def _safe_member(info: zipfile.ZipInfo) -> None:
    path = PurePosixPath(info.filename)
    if (
        path.is_absolute()
        or ".." in path.parts
        or "\\" in info.filename
        or stat.S_ISLNK(info.external_attr >> 16)
        or info.file_size > 64 * 1024**2
    ):
        raise ValueError(f"Unsafe or oversized ZIP image member: {info.filename}")


def dataset_catalog(registry: Registry, identifier: str, split: str) -> dict:
    """Verify registered assets and reuse A4a's reader, without matching/scoring."""
    from breadboard._evaluation_scoring import load_legacy
    from breadboard.evaluation import _dataset_images

    dataset = registry.get_dataset(identifier)
    if split not in dataset["splits"]:
        raise ValueError("Choose a split listed in the dataset registry.")
    checks = registry.check_assets("dataset", identifier)
    failures = [f"{c.asset}: {c.status}: {c.detail}" for c in checks if not c.ok]
    if failures:
        raise ValueError("; ".join(failures))
    paths = {c.asset: c.path for c in checks}
    archive = paths["images"]
    with zipfile.ZipFile(archive) as source:
        for info in source.infolist():
            if Path(info.filename).suffix.lower() in IMAGE_SUFFIXES:
                _safe_member(info)
    legacy, _ = load_legacy()
    rows = _dataset_images(
        dataset, split, archive, paths[dataset["annotation_asset"]], legacy
    )
    return dict(dataset=dataset, split=split, archive=archive, rows=rows)


def stage_images(catalog: dict, rows: list[dict], destination: Path) -> list[Path]:
    """Copy selected bytes to a new persistent folder and preserve archive identity.

    Flattening is intentional: A4a identifies these registered images by unique
    basename plus content checksum. No ZIP member path becomes an output path.
    Failed copies are retained for inspection; callers must select a new output.
    """
    from breadboard.inference import _sha256

    archive = catalog["archive"]
    dataset = catalog["dataset"]
    if _sha256(archive) != dataset["assets"]["images"]["sha256"]:
        raise ValueError("Dataset archive changed since selection; choose it again.")
    names = [PurePosixPath(row["member"]).name for row in rows]
    if not rows or len(set(names)) != len(names):
        raise ValueError("Select at least one image with distinct filenames.")
    with zipfile.ZipFile(archive) as source:
        for row in rows:
            _safe_member(source.getinfo(row["member"]))
            if row.get("annotation_error"):
                raise ValueError(f"{row['image']}: {row['annotation_error']}")
        destination.mkdir(parents=True, exist_ok=False)
        paths = []
        for row, name in zip(rows, names, strict=True):
            target = destination / name
            with source.open(row["member"]) as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            if _sha256(target) != row["sha256"]:
                raise ValueError(f"Extracted image checksum mismatch: {name}")
            paths.append(target)
    provenance = dict(
        schema_version=1,
        dataset_id=dataset["id"],
        split=catalog["split"],
        archive=str(archive),
        archive_sha256=dataset["assets"]["images"]["sha256"],
        input_space=dataset["input_space"],
        image_size_wh=dataset["image_size_wh"],
        images=[
            dict(member=row["member"], sha256=row["sha256"], file=name)
            for row, name in zip(rows, names, strict=True)
        ],
    )
    (destination / "selection.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )
    return paths
