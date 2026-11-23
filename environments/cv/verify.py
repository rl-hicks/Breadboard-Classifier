"""Verify the A1 CPU environment using local assets; no outputs or downloads."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import io
import os
import platform
import sys
import tomllib
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WORKSPACE = REPO.parent
CHECKPOINT_NAME = "rf-detr-704-square-norm-synth10kv0-rp170.pth"
CHECKPOINT_SHA256 = "9c6220f3cd78e34bfa2d62fce6c0051dc86e9b734d3cd9185c8ed9e67e241fc9"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def deny_network(event: str, _args: tuple) -> None:
    """Prevent dependency code from downloading weights during this smoke test."""
    if event in {"socket.connect", "socket.getaddrinfo", "urllib.Request"}:
        raise RuntimeError(f"Network access disabled during verification: {event}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=WORKSPACE / "vision-experiments/checkpoints" / CHECKPOINT_NAME,
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=WORKSPACE / "vision-experiments/datasets/rp170-expanded-norm-x.zip",
        help="Existing pose ZIP; first annotated validation image is used",
    )
    parser.add_argument(
        "--image", type=Path, help="Alternatively, an existing canonical image"
    )
    parser.add_argument(
        "--hartley",
        type=Path,
        default=WORKSPACE / "resistor-pose-inference",
    )
    parser.add_argument(
        "--experiments",
        type=Path,
        default=WORKSPACE / "vision-experiments",
    )
    parser.add_argument("--shape", type=int, default=696)
    parser.add_argument(
        "--lightweight",
        action="store_true",
        help="Check versions/imports/presence; do not hash/load weights or infer",
    )
    args = parser.parse_args()

    require(sys.version_info[:2] == (3, 12), "Use CPython 3.12")
    require(platform.python_implementation() == "CPython", "Use CPython")
    require(
        sys.platform == "linux" and platform.machine() == "x86_64",
        "The A1 lock targets Linux/WSL x86_64 CPU",
    )
    print(f"Python: {platform.python_version()} ({sys.executable})", flush=True)

    lock = tomllib.loads(Path(__file__).with_name("uv.lock").read_text())
    # The default documented sync includes the dev group used by existing tests.
    packages = [p for p in lock["package"] if "registry" in p["source"]]
    for package in packages:
        actual = importlib.metadata.version(package["name"])
        require(actual == package["version"], f"{package['name']}: {actual} != lock")
        if package["name"] in ("rfdetr", "torch", "torchvision", "supervision", "numpy"):
            print(f"  {package['name']}: {actual}", flush=True)
    print(f"Locked distribution versions: {len(packages)} match", flush=True)

    for path in (
        args.checkpoint,
        args.hartley / "inference.py",
        args.experiments / "scripts/evaluate_resistors.py",
    ):
        require(path.is_file(), f"Missing local file: {path}")
    require(
        (args.image or args.dataset).is_file(),
        f"Missing local sample asset: {args.image or args.dataset}",
    )
    if not args.lightweight:
        with args.checkpoint.open("rb") as checkpoint:
            digest = hashlib.file_digest(checkpoint, "sha256").hexdigest()
        require(
            digest == CHECKPOINT_SHA256,
            "Checkpoint differs from the audited RF-DETR model",
        )
        print(f"Checkpoint SHA256: {digest}", flush=True)

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    sys.addaudithook(deny_network)
    sys.path.insert(0, str(args.hartley.resolve()))
    sys.path.insert(0, str((args.experiments / "scripts").resolve()))
    modules = {
        name: importlib.import_module(name)
        for name in (
            "breadboard",
            "breadboard.rectify",
            "breadboard.netlist",
            "rfdetr",
            "torch",
            "torchvision",
            "supervision",
            "cv2",
            "onnxruntime",
            "numpy",
            "scipy",
            "matplotlib",
            "PIL",
            "pillow_heif",
            "helpers",
            "inference",
            "evaluate_resistors",
            "evaluate_exact_holes",
        )
    }
    require(
        Path(modules["breadboard"].__file__).resolve() == REPO / "breadboard/__init__.py",
        "Classifier import must resolve to this team's checkout",
    )
    for name in ("helpers", "inference"):
        require(
            Path(modules[name].__file__).resolve()
            == args.hartley.resolve() / f"{name}.py",
            f"{name} imported from the wrong repository",
        )
    print(
        "Team Classifier, Hartley inference/helpers, evaluation imports: OK", flush=True
    )

    if args.lightweight:
        print(
            "PASS: lightweight checks; local assets present; "
            "checkpoint checksum/loading/inference NOT checked"
        )
        return

    import numpy as np
    import torch
    from PIL import Image

    torch.set_num_threads(2)
    torch.manual_seed(470)
    model = modules["inference"].RFDETRKeypointPreview.from_checkpoint(
        str(args.checkpoint.resolve()),
        device="cpu",
    )
    config = model.model_config
    divisor = config.patch_size * config.num_windows
    require(
        args.shape > 0 and args.shape % divisor == 0,
        f"Inference size must be a positive multiple of {divisor}",
    )
    require(config.num_keypoints_per_class == [2], "Expected two resistor endpoints")
    print(
        f"Checkpoint loaded: saved resolution={config.resolution}; "
        f"supported multiple={divisor}; smoke resolution={args.shape}",
        flush=True,
    )

    if args.image:
        with Image.open(args.image) as source:
            image = source.convert("RGB")
        sample = str(args.image)
    else:
        with zipfile.ZipFile(args.dataset) as archive:
            candidates = modules["evaluate_resistors"].candidate_images(archive, "val")
            require(bool(candidates), "No annotated validation images in the local ZIP")
            sample = candidates[0]
            with Image.open(io.BytesIO(archive.read(sample))) as source:
                image = source.convert("RGB")
    require(image.size == (1024, 340), "Sample must already be canonical 1024x340")
    with torch.inference_mode():
        prediction = model.predict(
            image,
            threshold=0.5,
            shape=(args.shape, args.shape),
            include_source_image=False,
        )
    xy = np.asarray(prediction.xy)
    require(xy.ndim == 3 and xy.shape[1:] == (2, 2), "Unexpected keypoint shape")
    require(len(xy) > 0 and bool(np.isfinite(xy).all()), "No finite resistor predictions")
    components = modules["helpers"].keypoints_to_components(["resistor"], prediction)
    netlist_type = modules["breadboard.netlist"].Netlist
    netlist = netlist_type(components=components, name="A1 smoke verification")
    restored = netlist_type.from_json(netlist.to_json())
    require(len(restored.components) == len(components), "Netlist round-trip failed")
    print(f"Sample: {sample}")
    print(
        f"PASS: {len(xy)} poses; {len(components)} mapped components; Netlist round-trip"
    )


if __name__ == "__main__":
    main()
