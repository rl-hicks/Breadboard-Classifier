# Breadboard Classifier

A student builds a circuit on a breadboard, photographs it, and the system tells them what is
wired wrong and how to fix it — in language a 13-year-old can act on.

Part of Sonoma State's Learning by Making / STEMACES program.
**Start with [CLAUDE.md](CLAUDE.md)** for the project's state and constraints,
[ARCHITECTURE.md](ARCHITECTURE.md) for the design and why.

## Setup

```bash
python3 -m venv venv
./venv/bin/pip install -e ".[dev]"
./.claude/verify.sh          # lint, format, types, tests — should print PASS
```

The gate's type check needs `pyright` on the PATH, which the line above does not install
(`brew install pyright`, or `npm install -g pyright`). Without it the gate prints FAILED at
"types" and nothing else is wrong. In a fresh clone about 58 tests skip, because the photos and
recordings they use are not in git (`CLAUDE.md`, "Test data, baselines and knobs").

## RF-DETR environment (A1)

Use this separate environment for the existing resistor checkpoint and evaluation
scripts. All A1 changes were made on feature branch
`feat/a1-reproducible-cv-environment` in both repositories. It preserves both existing environments: `venv/` here and
`../vision-experiments/.venv/`. The supported target is **Linux/WSL x86_64,
CPython 3.12, CPU**; verified on Ubuntu 24.04 with Python 3.12.3 and uv 0.11.28.
GPU, native Windows, other Python minors, and YOLO are outside A1.

### Repository and script handoff

The toolkit changes are on `feat/a1-reproducible-cv-environment`, based on team
Classifier commit `80a3176610d7c2093612f2647c574dd19d4ff97f`. The branch and final
handoff commits are local until the owner explicitly publishes or transfers them;
a clone of the public default branch alone does **not** contain this toolkit.
After the feature branch is made available, start with:

```bash
git clone https://github.com/rl-hicks/Breadboard-Classifier.git
git -C Breadboard-Classifier switch --track origin/feat/a1-reproducible-cv-environment
git clone https://github.com/hartleyblakey/resistor-pose-inference.git
git -C resistor-pose-inference switch -c feat/a1-rf-imports \
  10bbb1da60e775a662c9ee3d20331a383213d3a6
```

Alternatively, use a team-transferred Git checkout containing the final local
commits. Record `git rev-parse HEAD` in both checkouts when handing them over.
The already-committed Hartley compatibility revision is
`ed24a0c81c04493a8cb7f853d40319e132d1c5b6`, based exactly on the audited upstream
revision above. It contains only the supplied import patch. Do not assume that
local commit is available from Hartley's public remote: applying the checked-in
patch below reproduces its source changes without requiring an unpublished branch.
If you already created `feat/a1-rf-imports` with the clone commands above, omit the
duplicate `git switch -c` below and proceed with `git apply --check`.

**The existing `vision-experiments` workspace is not a Git repository.** There is
no verified clone URL or commit to invent. Obtain its existing scripts directly
from the team and retain their upstream attribution. At minimum, A4a needs
`scripts/evaluate_resistors.py`; A1's existing import verification also needs
`scripts/evaluate_exact_holes.py`. A4b's optional capture-group metadata comes from
the existing bias-audit outputs; those outputs are not needed for basic evaluation
or error analysis. No experimental scripts or assets are installed by `uv sync`.

Verified script SHA256 values for this handoff:

| Local workspace file | SHA256 |
|---|---|
| `scripts/evaluate_resistors.py` | `6a6297459378508ac907e2af5021047f24c7da51d6160131d9af8c071b390ebe` |
| `scripts/evaluate_exact_holes.py` | `3e3f4ba6825122283d8c79695439a977e0a0246f10d7741273b640875002347e` |
| `scripts/audit_user_resistors.py` (historical audit) | `45ce674bac8cfe8e2e199d1f7e1ff9bf99c73aa5bfa8b198d617f20b9ea96d80` |
| Hartley `helpers.py` at the pinned revision | `a37eb15da3a29b834155840cb77494da787b4e9c5218e2acbb5b6fd7a322fd60` |

Compare `sha256sum` output with this table after obtaining the scripts. Also obtain
the existing model, image archives, and annotation JSON separately from the team;
A2's checksums verify those files. Their distribution and local asset-root
configuration are manual handoff requirements, not missing automated downloads.
This keeps the toolkit connected to the existing scoring and normalizer code
without silently vendoring another evaluation system.

### Reproduce the environment

Prerequisites: Python 3.12 with venv support and uv 0.11.28 on PATH (for example,
install that uv version with pipx). On minimal Linux installations, OpenCV may
also need the distribution's `libgl1` and GLib runtime packages. Dependency
installation needs network access; verification does not.

Keep the existing sibling layout:

```text
cs470/
  Breadboard-Classifier/       # team checkout containing this A1 configuration
  resistor-pose-inference/     # Hartley's source
  vision-experiments/          # existing scripts and local assets
    scripts/
    checkpoints/rf-detr-704-square-norm-synth10kv0-rp170.pth
    datasets/rp170-expanded-norm-x.zip
```

Use the team checkout containing these A1 files. The audited Classifier base was
`80a3176610d7c2093612f2647c574dd19d4ff97f`; do not reset an A1 checkout to that
base. Hartley's audited revision was `10bbb1da60e775a662c9ee3d20331a383213d3a6`.
Supply the existing checkpoint, evaluation scripts, and sample ZIP from the
project's local assets; they are not installed, downloaded, or bundled here.
Alternatively the verifier accepts `--image /path/to/canonical-image.jpg`
instead of reading the ZIP. The image must already be 1024x340 and contain a resistor.

Hartley's root script imports YOLO eagerly even for RF-DETR. On an unmodified
checkout at the audited revision, apply the supplied **import-only** compatibility
patch on a feature branch. It postpones the existing YOLO import until its branch
is selected; it does not change inference or evaluation algorithms:

```bash
# Run from Breadboard-Classifier. Do this once on a clean Hartley checkout.
git -C ../resistor-pose-inference switch -c feat/a1-rf-imports \
  10bbb1da60e775a662c9ee3d20331a383213d3a6
git -C ../resistor-pose-inference apply --check \
  "$PWD/environments/cv/hartley-rf-only.patch"
git -C ../resistor-pose-inference apply \
  "$PWD/environments/cv/hartley-rf-only.patch"

cd environments/cv
uv sync --locked --python python3.12 --no-python-downloads
uv pip check --python .venv/bin/python
.venv/bin/python -B verify.py
```

Skip patch application when the Hartley checkout already contains these changes
(e.g. `ed24a0c`). From the Classifier directory,
`git -C ../resistor-pose-inference apply --reverse --check "$PWD/environments/cv/hartley-rf-only.patch"`
checks that the supplied patch is already present without changing files.
`uv sync` creates only `environments/cv/.venv/`; do not override
`UV_PROJECT_ENVIRONMENT` to point to either old environment. The lock includes the
default development group for the tests below. Use `--locked`, not an update or
upgrade command. The local Classifier is installed editable from `../..`; its
source revision is supplied by the team checkout rather than downloaded from Git.

### Dependency and compatibility decisions

| Dependency | Supported version |
|---|---|
| Python | 3.12.x; verified 3.12.3 |
| RF-DETR | 1.11.2 (base inference package; no training extras) |
| PyTorch / torchvision | 2.15.0+cpu / 0.29.2+cpu |
| supervision | 0.31.4 |
| NumPy / SciPy | 2.5.4 / 1.18.1 |
| Pillow / Matplotlib | 13.0.0 / 3.11.2 |
| OpenCV / ONNX Runtime | 5.0.0.93 / 1.31.1 |
| fastquadtree | 2.4.2 |
| pytest / Ruff | 9.2.0 / 0.17.3 |

`environments/cv/pyproject.toml` declares the environment and constrains the union
of versions installed in the two working environments. Constraints only restrict
packages needed by the selected dependency graph; they do not install unused
packages. `uv.lock` records the complete resolved graph, sources, and artifact
hashes. PyTorch and torchvision use an explicit CPU-only index, while other
registry dependencies use PyPI. Setuptools is held at 78.1.0 for both runtime and
editable-build resolution. There are no RF-DETR training extras, Albumentations,
Ultralytics, TensorFlow, DocAligner, or separately installed breadboard-normalizer.

The successful historical RF-DETR runs came from
`vision-experiments/.venv` (Python 3.12.3, RF-DETR 1.11.2, torch 2.15.0+cpu).
Classifier's `venv` supplied the geometry/rectification dependencies; both old
environments passed `pip check` before this work. The new environment combines
their compatible pinned dependencies without upgrading either original environment.

Hartley's `pyproject.toml`, `.python-version`, and lock declare Python 3.13.
No reason for that minimum is recorded, and no 3.13-only requirement was found in
the used RF-DETR path: RF-DETR and supervision declare Python >=3.10, and the
actual Hartley imports and smoke inference pass under 3.12.3. We leave Hartley's
package metadata alone and use its root source modules in this environment.
Do **not** run Hartley's `uv sync` or install its package into this environment:
that would select its older upstream Classifier and YOLO dependencies. Its
packaged console entry point is still a placeholder. The import patch is
distributed here so reproduction does not depend on an unpublished Hartley branch.

The Classifier dependency always resolves to this team's checkout, including its
already-vendored normalizer. Hartley's upstream Git dependency
(`stonestephenson/Breadboard-Classifier`, locked there at `758d5a3`) is bypassed.

### Verification and existing tests

`verify.py` checks Python/platform, every locked registry version, imports and
module locations, checkpoint SHA256, checkpoint loading, and resolution validity.
It calls the existing `RFDETRKeypointPreview.from_checkpoint(..., device="cpu")`
API and predicts on one local canonical image, then uses Hartley's existing
mapping and the team's Netlist serializer. It makes no evaluation changes and
writes no prediction/report files. Network connections are blocked during the
model check, so a missing asset cannot silently trigger a model download.

The expected checkpoint SHA256 is
`9c6220f3cd78e34bfa2d62fce6c0051dc86e9b734d3cd9185c8ed9e67e241fc9`.
The saved model resolution is 704, but the installed runtime requires multiples
of `patch_size * num_windows = 12 * 2 = 24`. The smoke test explicitly uses
**696x696**, matching the existing external audit. The earlier endpoint evaluator
uses **672x672**, which is also valid; 720 is valid too. No saved model config or
evaluation default is changed. Hartley's original standalone CLI constructor is
not the supported A1 verification path; use the checkpoint-aware API above.

From `Breadboard-Classifier`:

```bash
PYTHONDONTWRITEBYTECODE=1 environments/cv/.venv/bin/python -m pytest \
  -p no:cacheprovider -o addopts= tests/ -q
PYTHONDONTWRITEBYTECODE=1 environments/cv/.venv/bin/python -m unittest discover \
  -s ../vision-experiments/scripts -p test_evaluate_exact_holes.py -v
environments/cv/.venv/bin/ruff check environments/cv/verify.py
environments/cv/.venv/bin/ruff format --check environments/cv/verify.py
```

Verification on 2026-11-22: a fresh locked environment installed successfully;
dependency checks and all 78 locked registry versions passed. The sample
`rp170-expanded-norm-x/images/val/20260712_131045.jpg` produced four raw poses,
three mapped components, and a successful Netlist JSON round-trip at 696x696.
Hartley's existing `run()` also succeeded with `input_space='canonical'`,
`model_space='canonical'`, `model_type='rf-detr'`, `threshold=0.5`, and
`shape=(696,696)`; its annotated PNG and Netlist JSON were written only to a
temporary directory and removed afterward. No inference rewrite was needed.
The Classifier suite passed (425 passed, 58 skipped); all 24 existing exact-hole
tests passed. Skips require missing photo/hardware fixtures and do not validate
real-photo rectification. RF-DETR/PyTorch emit upstream deprecation and
unoptimized-inference warnings; the smoke check still completes successfully.

The pre-existing full `.claude/verify.sh` gate also requires a separately
installed `pyright`, which is not part of A1. Do not treat the checks above as a
claim that its type-check stage ran. This setup establishes environment
compatibility and a sample inference, not model accuracy or A2 functionality.

## Model and dataset registry (A2)

The packaged `breadboard/registry.json` is the version-1 registry;
`breadboard/registry.py` provides a standard-library-only API. It never loads
models, runs inference/evaluation, downloads files, or alters assets.
A1's environment and lockfile are unchanged.

| Identifier | Registered assets | Verified inventory |
|---|---|---|
| `rf-detr-resistor-synth10kv0-rp170` | Existing RF-DETR checkpoint | A1 CPU inference at 696x696; canonical input is 1024x340 |
| `rp170-canonical` | `rp170-expanded-norm-x.zip` (images and labels) | 684 images: 529 train, 155 val; 3,094 two-endpoint resistor labels |
| `external-resistors-67` | `normalized resistor dataset 2.zip` and `resistor_annotations.json` | 67 unsplit images, one resistor each, 134 endpoints with null hole IDs |

All images were inspected as 1024x340. All four files' SHA256 values were checked
on 2026-11-22. The manifest distinguishes inspected facts, documented claims, and
unknowns in each entry's `verification` and `provenance` fields. Those records are
historical evidence; current availability/checksums are checked separately.

Neither dataset has independently verified physical-build splits or exact-hole
labels. RP170's 170 configurations are a documented claim, not verified grouping.
The external audit's 13 groups are inferred from endpoint proximity; the source
and method are recorded, but per-image group assignments are not embedded.
The external collection is called `unsplit`, not a verified held-out test split.
Other checkpoints have not been registered because their assets/metadata have
not been verified locally.

### Local asset paths

Asset records contain `root`, relative POSIX `path`, `filename`, and `sha256`.
The root is a logical name, not a hard-coded user directory. Files can live
anywhere outside the repository. No root is assumed by default.

From `Breadboard-Classifier`, copy and edit the example:

```bash
cp environments/cv/assets.example.json environments/cv/assets.local.json
# Edit "experiments" and "external" to your existing local asset directories.
export BREADBOARD_ASSET_CONFIG="$PWD/environments/cv/assets.local.json"
```

`assets.local.json` is gitignored. The configuration is
`{"roots": {"experiments": "/path/to/vision-experiments", "external": "/path/to/files"}}`.
The external directory contains both its image ZIP and annotation JSON.
Relative root paths resolve against the config file's directory; `~` is supported.
Alternatively pass `Registry(config=...)` or
`Registry(roots={"experiments": Path(...), "external": Path(...)})`.
Explicit roots override config entries and resolve relative to the current
working directory. An explicit config filename overrides the environment variable.

### API and validation

`Registry()` validates required metadata on load, without requiring local assets.
It accepts `manifest=...` for another manifest. The API includes:

- `list_models()`, `list_datasets()`: sorted identifiers.
- `get_model(id)`, `get_dataset(id)`: independent copies of entry dictionaries.
- `check_assets("model" | "dataset", id, checksum=True)`: one `AssetCheck` per
  required file, with `asset`, `path`, `status`, `detail`, and `ok`.
- `compatibility(model_id, dataset_id)`: a list of incompatibility messages;
  an empty list means the metadata is compatible for direct use.

Unknown IDs raise `KeyError`; invalid metadata/configuration raises
`RegistryError` with field context. File checks distinguish `unconfigured`,
`missing`, `unreadable`, `checksum_mismatch`, and `verified`. Passing
`checksum=False` reports `present` without claiming checksum verification.
All declared files are required, including separate annotation files.

Validate the existing local files with A1's interpreter:

```bash
environments/cv/.venv/bin/python -B - <<'PY'
from breadboard.registry import Registry

registry = Registry()
failed = False
for kind, ids in (("model", registry.list_models()),
                  ("dataset", registry.list_datasets())):
    for identifier in ids:
        for check in registry.check_assets(kind, identifier):
            print(kind, identifier, check.asset, check.status, check.detail)
            failed |= not check.ok
for dataset in registry.list_datasets():
    errors = registry.compatibility("rf-detr-resistor-synth10kv0-rp170", dataset)
    print(dataset, errors or "metadata compatible")
    failed |= bool(errors)
raise SystemExit(1 if failed else 0)
PY
```

Compatibility requires equal component-class sets and matching keypoint schema
identifiers/names. Endpoint ordering may differ only when both entries explicitly
declare interchangeability: RP170/model x-order and external annotation-order are
compatible for unordered resistor pairs. Unknown coordinate spaces/orderings and
unknown canonical dimensions are not silently accepted. Known image dimensions
must match. Square model inference resolution is separate from image coordinates.

Compatibility does **not** check file presence, annotation-parser support, physical
split independence, exact-hole ground truth, or runtime/model accuracy. Call asset
checks separately. A3 must select the appropriate existing reader and preserve
these distinctions; A2 performs no conversion, filtering, rectification, or resizing.

### Adding an entry

Edit the `models` or `datasets` array in `breadboard/registry.json`, use a new
lowercase identifier, and compute SHA256 from the actual local file
(`sha256sum /path/to/file`). Register images and annotations separately when
they are separate files. Add a root to your local configuration if needed.

Required metadata (validated by `validate_manifest()`):

| Entry | Required fields |
|---|---|
| All | `id`, `assets`, `classes`, `keypoints` (schema, names, definitions, ordering, interchangeable), `input_space`, `image_size_wh`, `provenance` (description/references), `verification` (status/verified/documented/unknown lists), `limitations` |
| Model | `architecture`; a `checkpoint` asset; `inference` with resolution_hw, resolution_multiple, device, confidence_threshold, loader |
| Dataset | An `images` asset; annotation_format, annotation_asset, image_count, splits, physical_splits_verified, exact_hole_labels (status/details), grouping (status, independently_verified, method, source, limitations) |

`splits` maps names to image counts that sum to `image_count`. Use `unsplit`
when no split assignment exists. Each registered entry currently uses one
keypoint schema shared by its classes. Use `unknown` for unknown coordinate
space/ordering, `null` for unknown image dimensions or grouping count, and
explain unknowns instead of inventing information. Hashes are always required;
an unverified filename alone is insufficient to register another checkpoint.

Optional descriptive fields include verification date, annotation layout/counts,
grouping count, saved resolution, runtime versions, inference settings, and notes.
Additional descriptive keys are retained but are not interpreted by the validator.
Verification status may be `runtime_verified`, `asset_verified`, `documented`,
or `unavailable`; it does not override current file checks.

Tests use tiny temporary files, not real datasets/checkpoints:

```bash
PYTHONDONTWRITEBYTECODE=1 environments/cv/.venv/bin/python -m pytest \
  -p no:cacheprovider -o addopts= tests/test_registry.py -q
```

A2 verification on 2026-11-22: all four real asset checksums matched; both
registered datasets passed metadata compatibility with the registered model.
All 59 registry fixture tests passed; the full suite passed with 484 passed and
58 fixture-dependent skips. Ruff lint/format, A1 lock consistency, dependency
checks, and wheel packaging checks passed. The wheel includes the registry
module/JSON and no model or dataset binaries. No inference was run for A2.

## Unified inference (A3)

`python -m breadboard infer` and
`breadboard.inference.run_inference()` use A1's environment and A2's registry.
The supported backend is the registered canonical RF-DETR resistor checkpoint.
Hartley's existing `keypoints_to_components`, `draw_keypoints`, and
`draw_components` helpers are imported unchanged from its checkout. Classifier's
`load_photo` and `rectify` handle photographs. A3 replaces the old script's
batch/output handling because it skipped rejected images and did not save raw
predictions; it does not replace mapping, normalization, or evaluation algorithms.

### CLI

Run from `Breadboard-Classifier`, with A2 asset roots configured as above:

```bash
# Raw photo: normalize, infer, map predicted holes, save Netlist and images.
environments/cv/.venv/bin/python -B -m breadboard infer \
  ../resistor-pose-inference/examples/_MG_8272.JPG \
  --model rf-detr-resistor-synth10kv0-rp170 \
  --assets-config environments/cv/assets.local.json \
  --input-space raw --visualize --circuit-json -o out/my-first-run

# Already-normalized images: one or more files and/or directories.
environments/cv/.venv/bin/python -B -m breadboard infer \
  /path/to/canonical-images /path/to/another-image.jpg \
  --model rf-detr-resistor-synth10kv0-rp170 \
  --input-space canonical --confidence 0.35 --resolution 672 \
  --visualize --circuit-json -o out/my-second-run
```

Omit `--assets-config` when `BREADBOARD_ASSET_CONFIG` is set. Hartley helpers
default to the sibling `resistor-pose-inference` checkout; override with
`--hartley-dir` or `BREADBOARD_HARTLEY_DIR`. They are needed only for
visualization/hole conversion; raw-prediction-only runs do not require them.
No YOLO dependency or implementation is added.

Defaults come from the registered model: confidence 0.5, resolution 696x696,
CPU, two threads, seed 470. Overrides must be finite confidence in [0,1] and a
positive square resolution divisible by 24. **704 is rejected**, never silently
rounded. Other structurally supported sizes are recorded as differing from the
registry's validated resolution; passing validation is not an accuracy guarantee.
The loaded checkpoint's class/keypoint count and resolution divisor are also
checked against the registry.

Input space defaults to `raw`; mark already-normalized images `canonical`.
Canonical inputs must match the registry's 1024x340 size and bypass rectification.
Raw inputs must pass the existing rectifier's `ok` checks. Raw inference needs the
existing corner-model ONNX under `BREADBOARD_MODEL_DIR` or Classifier's
`data/models/`; an absent file is reported without downloading it.

Directories expand one level in sorted order. Explicit input order is retained.
Every child gets a result, including unreadable/non-image files and subdirectories;
an empty directory gets an invalid-input result. Repeated paths are separate
requests with unique run-local image IDs. All entries in a run use one input-space
setting; use separate runs for mixed raw/canonical inputs.

Exit codes: **0** all images succeeded; **1** one or more recorded runtime/image
failures; **2** invalid setup/configuration or an output filesystem error.
Every existing output directory, even an empty one, is refused. There is no
overwrite/resume switch. Use `out/` (gitignored) or an external directory.

### Python API

```python
from breadboard.inference import run_inference
from breadboard.registry import Registry

report = run_inference(
    "rf-detr-resistor-synth10kv0-rp170",
    inputs=["/path/to/photo.jpg"],       # or a single path/directory
    output_dir="out/new-api-run",
    input_space="raw",
    confidence=0.5,
    resolution=696,
    visualize=True,
    circuit_json=True,
    registry=Registry(config="environments/cv/assets.local.json"),
    hartley_dir="../resistor-pose-inference",
)
print(report["status"], report["summary"])
```

The model is loaded once per run through A1's
`RFDETRKeypointPreview.from_checkpoint(..., device="cpu")`, under Torch inference
mode. Its seed and the normalizer's OpenCV seed are explicit. The return value is
the same JSON-compatible dictionary saved as `run.json`. Setup failures raise
`InferenceError`, `RegistryError`, `KeyError`, or filesystem errors before a
usable run; runtime initialization and per-image errors are recorded. The API
does not make existing output files writable or remove failed runs.

### Outputs and coordinate conventions

```text
new-api-run/
  run.json
  images/
    000000/
      raw.json
      processed.json     # with --visualize or --circuit-json
      netlist.json       # with --circuit-json
      annotated.png      # with --visualize
      holes.png          # with --visualize
```

`run.json` contains the model ID and metadata snapshot, checkpoint path/hash,
effective settings, input paths/hashes, runtime versions, output links, normalization
results/homography, per-image statuses, and counts. Progress is saved after each
image by atomically replacing this run's own manifest. A forcibly interrupted run
may remain `running` with pending entries; that is not a completed result.

`raw.json` stores every returned detection **after the model confidence threshold,
before snapping or deduplication**, in its original prediction order. For example
(abbreviated/rounded from the local canonical smoke run):

```json
{
  "schema_version": 1,
  "image_id": "000000",
  "coordinate_space": "canonical",
  "image_size_wh": [1024, 340],
  "detections": [{
    "id": "detection-0000",
    "class_id": 0,
    "component_class": "resistor",
    "confidence": 0.864711,
    "bbox_xyxy": [823.278, 110.376, 972.739, 230.207],
    "keypoints_xy": [[825.506, 114.857], [934.706, 226.341]]
  }]
}
```

Bounding boxes are null when unavailable; empty detections are a valid success.
Pixel coordinates are **1024x340 canonical pixels, not 696x696 inference pixels**.
For raw photos, input dimensions refer to EXIF-transposed RGB, and the recorded
`photo_to_canonical` matrix maps that frame to canonical pixels. Visualizations
use the canonical image. A3 does not project predictions back onto the original
photo or fabricate keypoint confidences.

`processed.json` contains existing Component dictionaries, explicitly labeled
`is_ground_truth: false` and `partial: true`. Hartley's nearest-hole snapping and
highest-confidence unordered-hole-pair deduplication are unchanged.
`netlist.json` uses the existing Classifier schema and a name beginning
`Predicted partial resistor netlist`; it loads with `Netlist.from_json()`.
It contains only predicted resistors, not a verified or complete circuit.

Image statuses include `success`, `invalid_input`, `normalization_failed`,
`normalization_rejected`, `normalization_error`, `inference_error`,
`postprocessing_error`, `visualization_error`, `output_error`, and
`initialization_error`. Errors carry messages. Raw predictions are saved before
postprocessing, so mapping/drawing failures retain their raw JSON and output links.

### Verification and A4 boundary

Routine tests mock model execution and use tiny images/files:

```bash
PYTHONDONTWRITEBYTECODE=1 environments/cv/.venv/bin/python -m pytest \
  -p no:cacheprovider -o addopts= tests/test_inference.py tests/test_registry.py -q
```

On 2026-11-22, real CLI verification used the existing checkpoint with network
access disabled: two local canonical RP170 images succeeded (four poses and three
mapped components each), and an intentionally missing third image was reported
while the batch completed. Hartley's raw `_MG_8272.JPG` passed normalization and
inference (six poses, five mapped components). Both runs generated annotated/holes
PNGs and Classifier-compatible Netlist JSON under gitignored `out/a3-*-smoke/`.
The raw-photo overlay was visually inspected. All 42 A3 unit tests and 59 A2
registry tests passed; the full Classifier suite passed with 526 passed and
58 fixture-dependent skips. All 24 existing exact-hole tests and A1's checkpoint
smoke check passed again. Ruff lint/format, Git whitespace, A1 lock consistency,
and dependency checks passed. The separate pyright gate remains unrun because
pyright is not installed; no type-check success is claimed.

For later evaluation, use `raw.json` for unsnapped predictions and keep failed
inputs in coverage accounting. Processed hole predictions are never ground truth.
Object confidence remains the existing helper's per-pin confidence; nearest-hole
snapping still has no distance rejection. No evaluation metrics, split rules,
accuracy claims, or A4 functionality are added. Only this RF-DETR backend and
canonical model frame are implemented; GPU/YOLO/raw-space models are unsupported.
The backend loader is a single function boundary for later supported adapters.

## Unified evaluation (A4a)

A4a scores **saved A3 raw predictions**; it never loads the checkpoint or reruns
inference. Activate A1's environment and configure A2's asset roots as above.
The existing `vision-experiments/scripts/evaluate_resistors.py` must be available:
the evaluator imports its `read_labels`, `endpoint_distances`, `deduplicate`,
`assign_matches` (legacy mode), and `finite_stats` functions without calling its
inference entry point. The default location is the sibling `vision-experiments`
checkout; override with `--experiments-dir` / `BREADBOARD_EXPERIMENTS_DIR`.
Its path and SHA-256 are recorded in every result. No new dependencies are needed.

### CLI and API

From the repository root, with A1's environment activated:

~~~bash
python -m breadboard evaluate \
  --run out/a3-canonical-smoke \
  --dataset rp170-canonical --split val \
  --assets-config environments/cv/assets.local.json \
  --match-px 32 --endpoint-px 8 --dedup-px 8 \
  --output out/evaluation-rp170

# Use an existing A3 run made from the external canonical images:
python -m breadboard evaluate \
  --run /path/to/existing/external-a3-run \
  --dataset external-resistors-67 --split unsplit \
  --assets-config environments/cv/assets.local.json \
  --match-px 8 --endpoint-px 8 \
  --output out/evaluation-external
~~~

Outputs require a **new directory**, including when an existing directory is empty.
Exit codes: `0` = complete dataset coverage with no unmatched run inputs;
`1` = partial coverage or no evaluable images (reports still written);
`2` = invalid setup. Valid raw predictions from a postprocessing/visualization
failure remain evaluable; the original failure is retained in coverage and image records.

~~~python
from breadboard.evaluation import evaluate_run
from breadboard.registry import Registry

report = evaluate_run(
    "out/a3-canonical-smoke", "rp170-canonical", "out/evaluation-api",
    split="val", match_px=32, endpoint_px=8, dedup_px=8,
    registry=Registry(config="environments/cv/assets.local.json"),
    # confidence=0.6,  # optional; cannot be below the saved inference threshold
    # matching_policy="legacy-hungarian-postgate-v1",
    # experiments_dir="../vision-experiments",
)
print(report["coverage"], report["metrics"])
~~~

`--annotations` / `annotations=` optionally locates the registered annotation
asset elsewhere: the complete ZIP for RP170, or the endpoint JSON for the external
set. It must match A2's checksum. Register changed labels as a new dataset entry
instead of silently changing the ground truth for an existing ID.

### Validation, annotation support, and coverage

The full registered split is the coverage denominator, even for a small inference
run. Every asset checksum is checked before scoring. The recorded checkpoint
checksum and model metadata must agree with A2; the checkpoint file itself is
unnecessary. Saved raw predictions must agree with the run's image/model IDs,
confidence floor, dimensions, endpoint schema, and coordinate space.

Image names plus byte checksums establish identity against ZIP members. Renamed
inputs can match a unique byte checksum. Duplicate/ambiguous inputs, changed image
bytes, missing raw files, and invalid predictions are reported without scoring.
Original loose input photographs need not still exist. A changing source run is
rejected before writing output; evaluate a stable saved snapshot.

Both registered datasets are canonical. A4a therefore requires A3 canonical
inputs from those datasets; a newly rectified raw photograph is not assumed to
share the annotation frame. No implicit coordinate transforms, clipping, resizing,
or hole snapping are applied. Nontrivial EXIF orientation in a registered image
requires an explicit annotation transform and is rejected.

RP170 labels use the existing YOLO-pose reader, with additional checks for class 0,
11 finite fields, two annotated endpoints, and image bounds. Images with absent or
invalid labels remain in coverage. Empty label files represent negative images.
External JSON supports the existing per-image `endpoints[2]` form and the
`resistors: [{id, endpoints}, ...]` form used by the exact-hole evaluation reader;
`resistors: []` explicitly represents a negative image. The forms cannot be mixed.
Each endpoint uses `x_px`/`y_px`; each image needs its filename and `width_px`/
`height_px`. Multiple resistors are supported; missing annotations do not imply
an empty image. Duplicate/foreign annotation image identities are setup errors.

`metrics_scope` is `evaluated_images_only`. Failed/missing/rejected images remain
in `coverage` and `per_image.json`; they are **not** silently scored as empty
detections, and their unknown FP/FN counts are not fabricated. Coverage reports
known ground-truth counts on unevaluated images separately. If nothing can be
scored, aggregate `metrics` is null.

### Scoring policies and historical compatibility

Both policies filter at the saved confidence threshold (or an explicit higher
threshold), then reuse confidence-first pixel deduplication: remove a prediction
when **both** aligned endpoint errors against a retained prediction are strictly
below `dedup_px`. At exactly the tolerance, the detection is retained. This is
pixel deduplication, not A3's predicted-hole-pair deduplication.

- `gated-max-cardinality-v1` (default): valid pairs have maximum endpoint error
  **at most** `match_px`. Hungarian assignment first maximizes the number of valid
  pairs, then minimizes their total maximum-endpoint distance. Endpoints are
  sorted lexicographically by `(x, y)` before the unchanged minimum-sum alignment
  and deduplication functions, making equal-cost alignment ties independent of
  supplied endpoint order. Saved prediction/annotation coordinates remain unchanged.
- `legacy-hungarian-postgate-v1`: calls the original matching and deduplication
  functions on the original endpoint order. It minimizes total distance before
  rejecting pairs outside the gate, preserving historical scoring and tie behavior.

The pre-gate issue is confirmed by a regression with distance matrix
`[[0, 10], [sqrt(73), sqrt(333)]]` and gate 10. Legacy matching selects the diagonal
and rejects one pair: TP=1, FP=1, FN=1. The corrected policy selects the valid
off-diagonal: TP=2, FP=0, FN=0. Equal-sum endpoint alignment ties also have a
regression: legacy can choose errors `[20, 0]` instead of `[10, 10]` after an
endpoint reversal; deterministic ordering removes this order dependence.

Precision, recall, and F1 use deduplicated one-to-one detection counts.
Zero-denominator precision/recall/F1 are zero, matching the historical script.
Localization summaries cover **matched endpoints only** (mean/median/p90/max,
rounded to three decimals by the existing helper). The both-endpoints percentage
uses matched resistors as its denominator and `endpoint_px` as an inclusive
tolerance; it is null when there are no matches. Require
`0 <= endpoint_px <= match_px`; deduplication tolerance is independently nonnegative.

No physical-hole or electrical-node accuracy is computed. The annotation adapters
follow the existing audit/exact-hole input conventions; their one-resistor audit
assumption and predicted-hole deduplication are not imported into pixel scoring.
Original scripts and historical results are unchanged.

### Output schema (version 1)

| File | Contents |
|---|---|
| `evaluation.json` | Model/dataset IDs, split, checkpoint/annotation/asset checksums, source run path/checksum and A3 metadata, evaluation settings and named policies, helper/implementation hashes, runtime versions, coverage, aggregate metrics, output paths |
| `per_image.json` | `{schema_version, images: [...]}`; dataset member/name/hash, inference record and status, evaluation status/error, ground-truth count, raw prediction path/hash, per-image metrics, filtered/deduplicated IDs, unmatched predictions and annotations; foreign inputs have `scope: "run_only"` |
| `matches.json` | `{schema_version, matches: [...]}`; dataset image/member, A3 image ID, original prediction (ID/class/confidence/box/endpoints), ground-truth ID/class/endpoints, two endpoint errors, maximum error, tolerance outcome |

Each match records `endpoint_error_order`: `prediction_xy_lexicographic` for the
corrected policy, `prediction_raw_order` for legacy. Endpoint errors follow that
prediction ordering after minimum-sum alignment to the interchangeable truth pair.
Consumers must check `status` and `coverage` before interpreting metrics. For
example, `{"status":"missing_inference","metrics":null}` is not a missed resistor.

### Verified locally (2026-11-22)

The actual saved `out/a3-canonical-smoke` run was scored against RP170 `val`, with
confidence 0.5, match gate 32 px, endpoint tolerance 8 px, and deduplication 8 px.
Only **2/155** images were in the run: TP=6, FP=0, FN=0; matched endpoint mean
0.784 px; both endpoints within 8 px for 6/6 matches. The other 153 images and
one unmatched invalid run input are explicitly reported. These are smoke-test
metrics, **not** full RP170 validation accuracy.

The opt-in verification also adapts the existing external 67-image prediction
cache to A3's JSON shape in a temporary test directory, explicitly marking that
provenance (it is not a new A3 inference run). Both policies reproduce historical
TP/FP/FN, precision, recall, and F1 at 4/8/16/32 px. At 8 px: TP=64, FP=4, FN=3,
F1=0.9481481481. No prediction or source annotation was regenerated.
Historical external localization summaries use the highest-confidence prediction;
A4a uses matched predictions, so those localization summaries are not claimed
equivalent. Full RP170 historical results used different inference settings and
have not been reproduced from this two-image A3 run.

~~~bash
python -m pytest tests/test_evaluation.py -q
# Optional: requires both A2 asset roots, the saved smoke run, and existing
# vision-experiments/outputs/bias-audit-2026-11-21 cache files.
BREADBOARD_EVALUATION_LOCAL_ASSETS=1 \
BREADBOARD_ASSET_CONFIG=environments/cv/assets.local.json \
python -m pytest tests/test_evaluation_local.py -v
~~~

Verification with A1's existing environment: 75 focused A4a tests passed; the full
Classifier suite passed **601 tests**, with 60 skips (58 existing asset-dependent
tests and two opt-in A4a checks). Both opt-in local checks also passed when enabled.
Repository lint and formatting checks passed. The type-checking gate remains
unverified because pyright is not installed; no dependencies were installed.

Routine tests use small generated fixtures and no models. The original helper
repository is required; helper-dependent tests explicitly skip when unavailable.
There are no new packages or changes to A1/A2/A3 algorithms. Physical-build
independence and exact-hole ground truth remain unverified. A4b may consume the
saved match/unmatched records for failure analysis; visualization/reporting and
A5 model comparison are not implemented here.

## Error analysis and visualization (A4b)

A4b reads A4a's saved `evaluation.json`, `per_image.json`, and `matches.json`.
It does **not** load a model, rerun inference, rematch objects, change thresholds,
or recalculate evaluation results. It checks identities, counts, coverage, and
saved match errors before presenting the recorded outcomes.

### Usage

With A1's environment activated, from the repository root:

~~~bash
python -m breadboard analyze \
  --evaluation out/a4a-rp170-verified \
  --output out/analysis-rp170

# Relocated assets or helpers:
python -m breadboard analyze \
  --evaluation /path/to/saved-evaluation/evaluation.json \
  --images-archive /path/to/original-dataset.zip \
  --hartley-dir ../resistor-pose-inference \
  --max-overlays 20 \
  --output out/analysis-new

# Optional: import the existing external audit's capture/configuration metadata.
python -m breadboard analyze \
  --evaluation out/a4a-final-verification/test_external_cache_equivalent0/gated-max-cardinality-v1-8 \
  --audit-dir ../vision-experiments/outputs/bias-audit-2026-11-21 \
  --output out/analysis-external
~~~

The last example analyzes the **existing A4a verification artifact**, whose
provenance identifies a format adaptation of the pre-A3 historical prediction
cache. It does not generate a new A3 run or a new evaluation.

Python entry point:

~~~python
from breadboard.analysis import analyze_evaluation

report = analyze_evaluation(
    "out/a4a-rp170-verified", "out/analysis-api",
    max_overlays=20,
    # images_archive="/path/to/relocated/dataset.zip",
    # hartley_dir="../resistor-pose-inference",
    # audit_dir="../vision-experiments/outputs/bias-audit-2026-11-21",
)
print(report["failure_counts"], report["visualization_counts"])
~~~

Both entry points require a new output directory, even if an existing one is
empty. CLI exit `0` means the report was generated; missing assets/overlays and
subgroup limitations are recorded in the report rather than treated as new model
failures. Exit `2` means invalid/inconsistent source records, configuration, or
output location. `--max-overlays 0` produces tables without requiring image assets
or visualization helpers. The overlay limit does not limit analysis or rankings.

### Failure definitions and rankings

- False positives and misses come directly from A4a's unmatched predictions and
  ground-truth objects. Unmatched predictions have **no assigned endpoint error**.
  A wrong pose outside the match gate can yield both FP and FN; A4b does not infer
  that correspondence or label its cause.
- A matched resistor is a localization failure when A4a records that its maximum
  endpoint error exceeds `endpoint_px`. It remains a detection TP under A4a's
  `match_px` gate. Threshold equality is accepted, as in A4a.
- Images rank by descending FP+FN count, then matched localization-failure count,
  then largest matched endpoint error, with filename as a deterministic tie break.
  This is error-count triage, not a normalized comparison across scene densities.
- Predictions rank FP first (higher confidence first), then localization failures
  by error, then within-tolerance matches by error. The latter are explicitly
  labeled successful at the configured tolerance; a large rank alone is not failure.
- Unevaluated/rejected/failed inputs remain separate, with original status/reason.
  They do not enter object accuracy denominators or the worst evaluated-image list.
  A4a's original source statuses also retain postprocessing/visualization failures.

### Verified overlays and reuse

Overlays use the original ZIP member recorded by A4a. A4b checks the archive
checksum, individual image checksum, A3/dataset canonical coordinate space,
dimensions, and EXIF orientation. `--images-archive` can relocate the same archive;
it cannot silently replace it. Raw photographs are not used as canonical backgrounds.
If a check fails, the image gets an explicit visualization limitation and no overlay.

Hartley's existing `helpers.draw_keypoints`, loaded through A3's helper loader,
draws the same boxes/vertices used by A3. The helper defaults to the sibling
`resistor-pose-inference` checkout; `--hartley-dir` or `BREADBOARD_HARTLEY_DIR`
overrides it. Pillow pair lines and cross/square markers adapt the existing
`inspect_failures.py` and `evaluate_exact_holes.py` drawing patterns. The
top-level `inspect_failures.py` script is not imported because it runs inference.
Its matching/scoring code and the historical bias-summary scorer are not rerun.

Green crosses mark matched ground-truth endpoints; magenta crosses mark missed
objects. Cyan squares mark matched predictions within tolerance, amber squares
mark matched localization failures, and red squares mark false positives.
Shared M labels identify saved pairs; prediction labels include confidence and
maximum error when assigned. Labels and marker shapes supplement color.
The legend sits above the image; coordinates within the photo are unchanged.
Out-of-frame predictions remain unchanged numerically and are flagged as clipped
for display. No predicted holes are presented as ground truth.

Original annotation files and A3 raw files need not still be present: the saved
A4a matches and unmatched objects contain the evaluated endpoints. Missing
annotation assets are reported. Missing/malformed endpoints in A4a itself are an
invalid source, not an empty annotation set.

### Breakdowns and interpretation

Orientation follows the existing audit/exact-hole definition using **ground-truth**
geometry: horizontal at angles up to 22.5 degrees, vertical from 67.5 degrees, and
diagonal otherwise. Degenerate or unverifiable geometry is unknown. Orientation
recall and within-tolerance fractions use GT denominators. FP objects have no
assigned GT orientation, so subgroup precision/F1 is not invented.

Confidence bins `[0,0.5)`, `[0.5,0.75)`, `[0.75,0.9)`, and `[0.9,1]` describe
already-retained predictions and their precision/localization outcomes; this is
not a threshold sweep. Misses have no confidence. Error-magnitude counts distinguish
zero error, positive error within tolerance, and error exceeding tolerance, using
saved matched errors only. Exact values remain in the prediction rankings.

Optional `--audit-dir` consumes the existing `data-audit.json`, `records.json`,
and `scored-records.json`. Dataset/annotation/checkpoint hashes and per-image hashes
must agree with A4a. Only capture/group metadata is imported, not historical scores:
existing inferred cluster IDs, brightness groups, and board regions. Their source
checksums are recorded. Unknown metadata is explicitly unknown; filename similarity
is not used to invent physical-build membership. Invalid optional metadata disables
those groups with a reason while preserving the evaluation analysis.

Configuration/capture summaries pool descriptive counts within each group.
Repeated photos are not independent builds, imported clusters are not verified
physical configurations, and unknown does not mean one common build. No statistical
significance, overfitting, or systematic-bias claim is made. Camera/exposure and
other unavailable capture metadata remain unknown.

### Outputs (schema version 1)

| Output | Contents |
|---|---|
| `analysis.json` | Unchanged A4a metrics/coverage/settings; source file hashes; failure counts; complete image/prediction rankings; missed and unevaluated records; breakdowns; optional metadata provenance; per-image overlay statuses |
| `report.html` | Standalone developer report with overall results, failure types, top rankings, breakdowns, limitations, and embedded PNGs; links to individual overlays and the full JSON |
| `overlays/image-NNNNNN.png` | Up to `max_overlays` verified images, selected in ranking order; no asset or model copies |

The report uses escaped static HTML/CSS and base64 images, with no scripts, web
framework, server, or external resources. The original evaluation files and
historical analysis outputs remain unchanged. Generated outputs belong under the
ignored `out/` directory.

### Local verification

Existing `out/a4a-rp170-verified` results produced a report with two overlays,
no scored object failures, 153 unevaluated dataset images, and one unmatched invalid
run input. The saved external 8-pixel evaluation produced 4 FP, 3 FN, and no
*matched* localization failures: here the match gate equals the endpoint tolerance,
so the out-of-gate poses remain unmatched. Horizontal recall is 22/22 and vertical
recall is 42/45; these are descriptive counts, not a causal orientation effect.
The optional audit metadata supplied 13 inferred configuration groups. Default
visualization selection rendered 20 images; all 67 images were analyzed.

~~~bash
python -m pytest tests/test_analysis.py -q
# Opt-in checks consume existing saved artifacts and use the real renderer.
BREADBOARD_ANALYSIS_LOCAL_ASSETS=1 \
python -m pytest tests/test_analysis_local.py -v
~~~

Local generated reports: [RP170 smoke analysis](out/a4b-rp170-report/report.html)
and [external error analysis](out/a4b-external-report/report.html). These artifacts
are ignored by Git. The external report embeds 20 PNGs (about 12 MB); reduce
the overlay limit for a smaller standalone file.

Verification: 31 focused A4b tests and both opt-in local checks passed. The full
Classifier suite passed 632 tests with 62 skips (58 existing asset-dependent
tests, two opt-in A4a checks, and two opt-in A4b checks). Repository lint and format
checks passed. Type checking remains unverified because pyright is not installed;
no packages were installed or upgraded.

The local tests support `BREADBOARD_A4A_RP170`, `BREADBOARD_A4A_EXTERNAL`, and
`BREADBOARD_AUDIT_DIR` overrides for relocated saved results. They compare report
metrics/coverage to A4a, check source hashes remain unchanged, and decode the
embedded images. Routine tests use tiny generated fixtures and mock the renderer;
they explicitly fail if inference or matching is invoked.

For A5, the reusable boundary is the recorded source checksums, evaluation
settings/policies, coverage, and schema-v1 analysis records. Unknown metadata stays
unknown and unequal coverage must remain visible. No model comparison or
interactive menu is implemented by A4b.

## Model comparison and run tracking (A5)

A5 inventories existing files and compares saved A4a results. It does not load
models, datasets, or annotation archives, rerun inference/evaluation/analysis, or
maintain a separate index/database. A4b's saved-record validator and HTML table
utility are reused; A2 validates the **recorded registry snapshots** rather than
requiring historical runs to match today's registry or asset paths.

### Discover runs

With A1's environment activated, from the repository root:

~~~bash
python -m breadboard runs list --root out/
python -m breadboard runs list --root out/ --json
~~~

~~~python
from breadboard.runs import discover_runs

records = discover_runs("out")
for record in records:
    print(record["type"], record["record_status"], record["location"])
~~~

Discovery recognizes `run.json` (A3), `evaluation.json` plus its companion files
(A4a), and `analysis.json` (A4b). Each record includes its location/type, model and
checkpoint, dataset/split when known, inference/evaluation settings, processed and
evaluated image counts, source completion/failure statuses, coverage, and metrics.
`images_processed` counts non-pending input attempts, including failed attempts;
it is not a count of successful detections. Inference runs have no established
dataset/split unless that identity is recorded by evaluation.

`record_status` describes the artifact's validity separately from the original
run's `status`. A complete, readable evaluation with partial image coverage remains
a valid artifact, with its missing coverage explicitly shown. Pending inference,
missing referenced outputs, changed/missing analysis sources, malformed JSON, and
orphan prediction/evaluation files receive explicit issues. Missing roots produce
a missing record; empty directories produce an empty list. Directory symlinks and
environment/Git/cache directories are not traversed.

Existing `vision-experiments` `inference-metadata.json` and `summary.json` files
are identified as `unsupported_legacy` when no standard manifest exists. Their
available metadata is shown without inventing A3/A4 identities. The historical
confidence/resolution sensitivity scripts rescore cached predictions, so A5 does
not execute them or silently reinterpret those summaries as comparable A4a runs.

The inventory is returned/printed, not saved as an index. CLI exit `0` means no
invalid/incomplete records were found (an empty inventory is also valid); `1`
signals missing, malformed, unreadable, or incomplete records. Readable legacy
records are explicitly unsupported rather than treated as corrupted runs.

### Compare saved evaluations

~~~bash
python -m breadboard compare \
  --evaluations out/eval-a out/eval-b \
  --analysis-root out/ \
  --output out/comparison
~~~

~~~python
from breadboard.comparison import ComparisonError, compare_evaluations

try:
    comparison = compare_evaluations(
        ["out/eval-a", "out/eval-b"], "out/comparison-api",
        analysis_root="out",
    )
except ComparisonError as error:
    print(error)
    print(error.decisions)  # per-run reasons and image-population differences
~~~

Accepts two or more distinct evaluation directories or `evaluation.json` paths.
The first is the baseline; every other run receives differences relative to it.
Existing output directories, including empty ones, are refused. CLI exit `0`
means a comparison was generated; `2` means invalid input/output or incompatible
results. Rejected comparisons do not create an output directory.

Strict compatibility requires:

- Identical dataset ID, split, asset/annotation checksums, annotation format,
  selected dataset image members, coordinate space, and image dimensions.
- Compatible component classes and keypoint schema/names/interchangeability.
  Endpoint ordering can differ only for interchangeable schemas; unknown ordering
  is rejected. Model and dataset schemas must also agree within each run.
- Identical matching, endpoint-order, and deduplication policies and settings,
  including match gate, endpoint tolerance, and deduplication tolerance.
- Identical recorded scoring-helper and evaluation implementation checksums.
  This conservative check can reject even formatting-only code revisions; there
  is no unchecked override claiming those revisions are equivalent.
- Identical **evaluated** image populations, with member identities, image byte
  checksums, and saved ground-truth objects agreeing across runs.

Architecture, model ID, checkpoint, inference confidence, evaluation confidence,
and supported inference resolution may intentionally differ. These settings remain
visible in the results. Saved evaluation confidence cannot be below its inference
cache threshold. A4a metrics are copied, not recalculated.

Partial coverage is permitted only when the exact evaluated population agrees.
An equal image count is insufficient. Rejection details list images present only
in either population and any identity/ground-truth mismatches. All split images
and run-only failed inputs remain visible in the output, with original statuses
and unavailable metrics represented as null. **No shared-image intersection or
subset rescoring is implemented.** Compatibility does not prove physical-build
independence or held-out dataset separation.

### Outputs (schema version 1)

| File | Contents |
|---|---|
| `comparison.json` | Run identities and source checksums; strict compatibility decisions; shared evaluation configuration; unchanged per-run metrics and coverage; differences from baseline; per-image results/differences; run-only failures; A4b links; limitations |
| `comparison.html` | Standalone static HTML/CSS with side-by-side model/settings/metrics, differences, coverage, per-image results, compatibility decisions, and links to existing A4b reports |

Differences mean **run minus baseline**. Precision/recall/F1 differences use
fractions; tolerance-success differences use percentage points; endpoint-error
differences use pixels. Undefined endpoint summaries/success rates remain null
rather than becoming zero. TP/FP/FN and matched localization metrics are shown
together: a change in TP can change the matched-object population contributing to
mean/median/p90/max errors. No significance test or automatic model winner is inferred.

A4b links require all three saved source checksums (evaluation, per-image, matches)
to agree with the compared evaluation. Missing/stale analyses are reported during
link discovery. `--analysis-root` selects the search directory; by default A5 uses
the common parent of the evaluation directories, avoiding a filesystem-root scan.
HTML links are local and relative where possible; preserve their relative locations
when moving reports. The comparison's tables are standalone and require no scripts,
web framework, external resources, or server.

Duplicate evaluation paths are refused. Repeated source inference checksums receive
a prominent limitation: repeated evaluation artifacts are not independent model
runs. The output records source inference metadata, including provenance of any
earlier cache-format adaptation.

### Actual verification and limits

Local discovery found 4 A3 inference manifests, 20 A4a evaluations, and 6 A4b
analyses. The compatible real check used:

- `out/a4a-rp170-verified`
- `out/a4a-final-verification/test_actual_a3_saved_run0/evaluation`

These are two existing evaluations of the **same saved A3 predictions**, covering
the same 2 of 155 RP170 validation images. Both have TP=6, FP=0, FN=0; all reported
metric differences are zero. The source files remain unchanged and existing A4b
reports are linked. This verifies artifact comparison and reproducibility, **not
performance differences between independently executed models or checkpoints**.
No compatible pair of different-checkpoint real evaluations is available locally.

The existing external evaluations at 8 px and 16 px were rejected, with the
differing match/endpoint settings identified. No replacement evaluation or
manufactured real-world run was created.

~~~bash
python -m pytest tests/test_comparison.py -q
BREADBOARD_COMPARISON_LOCAL_ASSETS=1 \
python -m pytest tests/test_comparison_local.py -v
~~~

The generated local verification report is
[RP170 repeated-evaluation comparison](out/a5-rp170-comparison/comparison.html)
with [machine-readable results](out/a5-rp170-comparison/comparison.json);
both are ignored by Git.

Verification with A1's environment: 31 focused A5 tests and both opt-in real-artifact
checks passed. The full Classifier suite passed **663 tests**, with 64 skips
(58 existing asset-dependent tests and six opt-in A4a/A4b/A5 checks). Repository lint,
formatting, and diff checks passed. Type checking remains unverified because
pyright is not installed. No packages were installed or upgraded, and A4b source
hashes still match its completed verification report.

The opt-in tests use the existing `out/` layout; `BREADBOARD_RUNS_ROOT` can relocate
it. Routine tests use small synthetic saved artifacts and fail if inference,
evaluation, or A4b analysis is invoked. They exercise intentional metadata
differences, strict incompatibilities, coverage, null metrics, discovery problems,
source preservation, report links, and output protection.

A6 can consume the discovery records and structured compatibility decisions.
Incomplete records, source execution status, and partial coverage remain separate
concepts for presentation. A5 adds no interactive menu.

## Interactive terminal menu (A6)

Activate A1's environment and launch from the Classifier checkout:

```bash
source environments/cv/.venv/bin/activate
python -m breadboard menu
# Optional starting configuration (the same A2 JSON roots file used by infer/evaluate):
python -m breadboard menu --assets-config /path/to/assets.local.json --runs-root out/
```

Choose a number from **1–9**; **0** exits from the main menu. In pickers, **0**
selects the custom-path alternative. **b** backs out of a picker; **q** or **cancel**
at any prompt returns to the main menu. Pickers display 12 entries per page:
**n/p** changes pages, **/text** filters, and **/** clears the filter. Original
entry numbers remain stable while filtering. Multi-image selections accept
comma-separated numbers or inclusive ranges such as `1,3-5`.

Ctrl-C cancels the current operation; Ctrl-D exits.
Enter accepts the default shown in brackets, including a sole available choice and
the suggested new output directory. Confirmation defaults to **no**. Enter paths
directly, without shell quotes; spaces and `~` are supported. Interrupted operations
may leave partial output; inspect it with option 7 and choose a new directory when
retrying. Existing output directories, including empty directories, are refused.

| Option | Existing functionality used |
|---|---|
| 1. Models | A2 metadata, architecture/classes, recorded verification and local checkpoint presence; select an entry to inspect full metadata. |
| 2. Datasets | A2 image counts, splits, annotation formats and asset presence; select an entry for provenance and limitations. |
| 3. Inference | A3 `run_inference`; select inputs and accept recommended settings or customize confidence, resolution and optional outputs. |
| 4. Evaluation | A5 discovery, A2 compatibility and A4a `evaluate_run`; choose saved inference, compatible dataset/split, pixel tolerances, confidence and matching policy. |
| 5. Errors | A4b `analyze_evaluation`; select saved evaluation, overlay count and output directory. |
| 6. Comparison | A5 `compare_evaluations`; select a baseline, then one or more compatible evaluations. |
| 7. Previous runs | A5 `discover_runs`; show identity, execution/record status, coverage and metrics, then inspect a selected record. |
| 8. Environment | Run the existing A1 verifier with the current Python interpreter in an isolated subprocess. |
| 9. Guided Model Evaluation | Select registered images once, then run A3 inference, A4a evaluation and A4b error analysis after one confirmation. |

The menu selects asset configuration in this order: `--assets-config`,
`BREADBOARD_ASSET_CONFIG`, then `environments/cv/assets.local.json` in the
Classifier checkout when that file exists. The automatic path is relative to
the package's checkout, not the current working directory. This machine-local
file is gitignored; copy/edit `assets.example.json` once using the A2 instructions.
With that file present, `python -m breadboard menu` uses it throughout the session
without asking for its path. If no configuration is available, the menu asks;
Enter leaves it unset for metadata-only browsing. Direct CLI commands retain
their existing explicit flag/environment-variable behavior.
Missing/unconfigured files are explained and not downloaded. Presence in a listing
does **not** mean a current checksum check passed; execution APIs retain their
existing checksum validation. Hartley's and the evaluation-helper repositories use
the existing sibling defaults or `BREADBOARD_HARTLEY_DIR` and
`BREADBOARD_EXPERIMENTS_DIR`. Raw inference still needs the existing normalizer
checkpoint (`BREADBOARD_MODEL_DIR` when relocated).

Example guided workflow: choose **3**, select RF-DETR, then **Registered dataset
images**, **RP170**, and **val**. Choose one image, a small deterministic sample
(first N sorted filenames), specific images, or the entire split. Image choices
are paginated/filterable; the external 67-image archive is also supported.
Registered inputs use their recorded canonical coordinate frame automatically.
Accept **Use recommended settings** (confidence 0.5, resolution 696, annotated
images on, circuit JSON off), accept the suggested output directory with Enter,
then review the displayed image count and confirm. **Customize settings** preserves
all existing menu controls. Selecting an entire
split does not start inference until that final confirmation. Hole assignments
and Netlist JSON remain predictions, not verified physical-hole labels.

The menu verifies registered assets and reuses A4a's existing dataset reader to
build the image catalog; it never calls scoring to select images. Catalog loading
reads the split's images and annotations, so it can take a moment even for a small
selection. Entries with image/annotation validation problems cannot be selected.
Only the selected image bytes are copied **after confirmation**, to the new sibling
directory `<run-name>-inputs/`. Its `selection.json` records dataset ID, split,
archive path/hash, selected member names and image hashes. Copies remain available
for replay/inspection; A3 records those paths in its existing manifest. The original
ZIP is never changed. Unsafe member paths, symlinks and image members larger than
64 MiB are refused. Preserve that input directory with the run. A canceled prompt
creates no copies; a failed execution may retain partial inputs for inspection.

Alternatively choose **Discovered local images**: the picker offers images and
immediate-image batches from the example folders and the last valid selected
image directory, plus a custom path. Local directory input includes only supported
image files (no recursion); the menu states that other files/subfolders are excluded.
ZIP files must use the registered-dataset option, not a raw image or run path.
Raw/canonical selection is explicit for local photographs.

The default runs/output root is the Classifier checkout's `out/`, independent of
the launch directory; `--runs-root` overrides it. Outputs have unique suggested names
and never overwrite existing directories. Saved-run pickers automatically search
that root, filter the required run type, show status/model/dataset/coverage and
prioritize runs just created in this session. A custom search directory must be an
existing directory; a ZIP/JSON file is rejected before discovery. Valid search
choices are remembered separately and never change the output root. Invalid paths
do not become session defaults.

Next choose **4** and select saved inference. The menu checks registered splits
against actual input names/byte hashes, annotation validity and A4a's run/raw
prediction validators. Only splits with usable corresponding predictions are
offered, with explicit evaluated/total coverage. Verified selection provenance
prefers the original dataset/split; it is only a hint and cannot override failed
image checks. No correspondence means an explanation rather than a misleading
schema-only choice. This preview reads registered archives but never runs inference
or scoring. Raw-photo annotation correspondence remains unsupported by A4a.

Accept recommended evaluation settings in one choice: match distance, endpoint
tolerance and duplicate tolerance of 8 pixels; the saved confidence floor; and
gated maximum-cardinality matching. Customize retains every existing menu
parameter, including the explicitly named historical policy. Metrics, coverage
and limitations are displayed after execution.

Choose **5** to inspect an evaluation or **6** to compare results. After baseline
selection, A5's existing validation/compatibility decisions filter alternatives
and explain exclusions. Summaries include model, dataset/split, inference confidence
and resolution, evaluation confidence/policy/tolerances, and coverage. Same-checkpoint
comparisons with different inference settings remain allowed; incompatible scoring
or image populations remain rejected. Runs whose directory names suggest smoke
tests or verification are labeled **likely test/verification (name-based)** and
sorted after ordinary experiments (except the most recent session run). This is a
naming hint, not verified provenance; no records are hidden or changed.
Malformed/incomplete records remain inspectable in **7**; execution selection
refuses them. A well-formed partial evaluation remains usable with its coverage
limitations.

For an end-to-end workflow choose **9**. Select a model, registered dataset and split
(validation is the displayed default when present), then one image, a small sample,
specific images or the entire split. Small sample is the default; an entire split
always requires deliberate selection and final confirmation. Accept one summary of
inference/evaluation settings and up to 20 error overlays, or customize them. Accept
the new output directory and confirm once to execute all three existing APIs.

The resulting directory contains `workflow.json` plus standard `inference/`,
`evaluation/` and `analysis/` outputs, including `analysis/report.html`. Selected
archive images and provenance remain in `inference-inputs/`. The workflow manifest
records settings and each stage's status, output location and any failure.
Failures/interruption stop later stages and preserve completed outputs; those outputs
can be selected independently with options 4 or 5. An inference stage with no raw
predictions cannot continue. A small sample correctly produces **partial** evaluation
coverage against the whole registered split; its metrics describe only evaluated
images. Outputs are exclusive and never overwritten. Retry into a new directory.

Option **8** defaults to lightweight checks: Python/platform, locked distribution
versions, module imports, local repository access and asset presence. It does not
hash/load weights or run inference. Full verification requires a separate affirmative
confirmation, then checks the existing checkpoint checksum, loads RF-DETR and runs
one canonical sample. Both modes disable verifier network access and install nothing.
The menu uses configured A2 checkpoint/RP170 paths when available, otherwise paths
under the selected experiments repository. Full mode can use a canonical image
instead of the RP170 sample. Import/asset failures are reported without a Python
traceback; the direct verifier exposes full diagnostics:

```bash
python environments/cv/verify.py --lightweight
python environments/cv/verify.py
```

The menu is an optional terminal layer. It requires terminal stdin and rejects
piped/noninteractive usage with exit code 2. An invocation with no subcommand keeps
the existing argparse behavior; it does not unexpectedly start prompting. Direct
commands retain their existing flags and automation behavior:

```bash
python -m breadboard infer sample.png --model rf-detr-resistor-synth10kv0-rp170 \
  --input-space canonical --output out/sample-inference --assets-config /path/to/assets.local.json
python -m breadboard evaluate --run out/sample-inference --dataset rp170-canonical \
  --split val --match-px 8 --endpoint-px 8 --output out/sample-evaluation \
  --assets-config /path/to/assets.local.json
python -m breadboard analyze --evaluation out/sample-evaluation --output out/sample-analysis
python -m breadboard compare --evaluations out/eval-a out/eval-b --output out/comparison
python -m breadboard runs list --root out/ --json
python -m pytest tests/test_menu.py tests/test_menu_guided.py tests/test_menu_refinement.py -o addopts= -q
```

The Python entry point is `breadboard.menu.run_menu(assets_config=None, runs_root=None)`.
The menu adds no dependencies or scoring logic; ZIP selections add only input provenance. A1's only
behavior extension is `--lightweight` and display of relevant dependency versions;
the default verifier still performs its full check. Advanced relocation flags
(e.g. an A4b image-archive override or an A4a annotation override) remain available
through direct commands. Installed-package users need the full checkout for option
8 because the environment verifier and lockfile live outside the Python package.
RF-DETR resistor inference is the only supported model workflow. Exact physical-hole
accuracy, independent physical-build splits and unavailable models are not claimed.

A6 verification in the existing A1 environment: **34 focused menu tests passed**;
the full suite passed **697 tests, 64 skipped** (the existing asset-dependent and
opt-in checks). Lint, formatting and diff checks passed. Pyright was unavailable,
so type checking remains unverified. Source hashes confirmed that all eight
existing registry/inference/evaluation/scoring/analysis/report/comparison/discovery
modules remained unchanged.

A real WSL terminal session used option 5 on the existing RP170 evaluation and
generated [this analysis report](out/a6-interactive-analysis/report.html) with two
overlays. Its metrics and coverage match the source: 2/155 evaluated images,
153 unevaluated images and one unmatched run input. Both option-8 modes passed;
full verification matched 78 locked distributions, loaded the existing checkpoint
at 696, produced four poses / three mapped components on the existing RP170
sample, and passed the Netlist round trip. Model/dataset browsing also showed the
configured RP170 assets and explicitly reported missing paths for the example
external-asset root. Generated reports remain ignored by Git.

Before handoff, review/commit the feature-branch changes, configure each developer's
local asset roots and run the documented verifier on that machine. No dependencies,
checkpoints or datasets were installed, downloaded or changed for A6.

### A6.1 guided-menu verification

The guided picker and ZIP adapter are menu-only modules:
`breadboard/_menu_picker.py` and `breadboard/_menu_sources.py`. Inference, dataset
registry validation, evaluation/matching, analysis and comparison algorithms are
unchanged. Direct noninteractive command flags/defaults are unchanged; only the
menu's default runs root now resolves to the checkout.

Verification on 2026-11-23: **74 focused menu tests passed**; the complete suite,
including all six available opt-in saved-artifact checks, passed **743 tests with
58 unavailable photo/hardware-fixture skips**. Repository lint, formatting and
whitespace checks passed. Pyright remains unavailable. Tests cover both registered
ZIP formats, selected-byte copying and provenance, checksum changes, missing assets,
annotation problems, unsafe member paths, numbered/custom selections, filtering,
pagination, back/cancel, session defaults, output protection and direct CLI
compatibility.

A real terminal session used only numbered choices, default settings and explicit
execution confirmations after launching with a fresh `--runs-root`. It selected a
two-image RP170 validation sample directly from the registered ZIP, inferred at
0.5 confidence, evaluated it, generated two analysis overlays, repeated inference
at 0.65, evaluated that run and compared both evaluations. Both runs succeeded;
each evaluation explicitly covered **2/155** images (TP=6, FP=0, FN=0). The
comparison reported zero differences; this is a functional smoke check, not an
independence or generalization claim. The external ZIP catalog also verified
all 67 images and annotations. All four registered asset checksums still match;
seven underlying business-module hashes are unchanged.

The [guided comparison report](out/a61-guided-smoke-20261123/comparison-20261123T192935309108Z/comparison.html)
and `out/a61-guided-smoke-20261123/verification.json` are ignored local evidence.
Selected image copies and `selection.json` remain beside the fresh runs.

To repeat manually with your configured assets: launch `python -m breadboard menu`;
choose **3 → RF-DETR → Registered dataset images → RP170 → val → Small sample**.
Choose a small count, accept inference defaults and the numbered suggested output,
then confirm. Use **4** to select that discovered inference and the same dataset/split,
**5** to analyze its evaluation, and **6** after creating a second compatible evaluation.
No image/run path or manual ZIP extraction is needed for this workflow. Use **0**
inside a picker for custom paths, or **b/q** to back out/cancel.


### A6.2 usability verification

A6.2 keeps context previews and orchestration in menu-only modules:
`_menu_context.py` reuses A4a validation and A5 compatibility; `_menu_workflow.py`
calls the existing inference, evaluation and analysis APIs. Defaults and grouped
settings are in `menu.py` and `_menu_picker.py`. All seven underlying inference,
registry, evaluation/scoring, analysis, comparison and run-discovery modules are
byte-for-byte unchanged from the start of A6.2.

Verification on 2026-11-23: **106 focused menu tests passed** and the complete suite
with local-artifact checks enabled passed **775 tests, 58 unavailable photo/hardware
fixture skips**. Lint, formatting, whitespace, all direct command help screens and
noninteractive-menu rejection passed. Pyright is unavailable; type checking was
not performed. New tests cover displayed defaults, actual image correspondence,
stale provenance, invalid predictions/annotations, A5 compatibility, grouped settings,
canceled confirmation and failed/interrupted stages retaining completed outputs.

A real terminal session completed option **9** using Enter for displayed defaults,
RP170 validation and a two-image sample: inference complete, evaluation **partial
2/155**, analysis complete with two overlays. TP=6, FP=0, FN=0; mean matched endpoint
error=0.784 px, both endpoints within 8 px for all six matches. This is a functional
sample, not a full-dataset accuracy result. Option **4** correctly offered only
RP170 validation with recorded-source preference and matched-image coverage; external
and training images were excluded. Option **6** compared that repeated evaluation
with the guided evaluation and correctly warned that both reuse source inference.
All four registered asset checksums still match.

The [A6.2 error report](out/a62-guided-smoke-20261123/guided-evaluation-20261123T195621218914Z/analysis/report.html),
[comparison report](out/a62-guided-smoke-20261123/comparison-20261123T195921698578Z/comparison.html)
and `out/a62-guided-smoke-20261123/verification.json` are ignored local evidence.

To repeat: launch `python -m breadboard menu`, choose **9**, accept the sole model,
choose **RP170**, accept **val**, accept **Small sample**, enter **2**, accept
recommended settings and the suggested output, then type **y** to execute.
Use **4** to reevaluate saved predictions, **5** to inspect errors, or **6** to pick
a baseline and compatible alternatives. Use **Customize settings** for technical
parameters; **b/q** back out/cancel and **0** offers custom paths where applicable.

## Final toolkit acceptance and Git handoff

Final acceptance on **2026-11-23** used the existing A1 Linux/WSL CPU environment.
No additional feature or dependency was introduced during handoff.

- Full Classifier suite with all six local-artifact tests enabled:
  **703 passed, 58 skipped**. The skips require unavailable photo/hardware fixtures.
- Existing `vision-experiments` exact-hole algorithm regressions:
  **24 passed**. These tests do not establish physical-hole model accuracy.
- Repository lint, formatting and whitespace checks passed. Pyright was not
  available; the type-check stage of `.claude/verify.sh` remains unverified.
- `uv sync --locked --offline --dry-run` resolved the lock without network access;
  its only proposed refresh was the local editable Classifier package. No sync,
  reinstall, upgrade or fresh environment creation was performed during this
  final check. `uv pip check` passed for 79 installed distributions.
- A1 full verification matched all 78 locked registry distribution versions,
  verified the existing checkpoint hash, loaded at 696 and passed sample inference
  and the Netlist round trip. All four A2 asset checksums matched before and after
  the workflow.
- Fresh direct-CLI inference succeeded on two existing canonical RP170 images
  at confidence 0.5 and again at 0.65, plus Hartley's existing raw photograph.
  Visualizations and predicted partial Netlists were generated.
- Both canonical evaluations covered exactly **2/155** validation images:
  **TP=6, FP=0, FN=0**, mean matched endpoint error **0.784 px**, and **100%**
  of matched resistors within 8 px. The remaining 153 images were explicitly
  unevaluated; CLI exit 1 correctly reported partial coverage.
- Error analysis generated two overlays and retained the exact evaluation metrics
  and coverage. Strict comparison accepted the two distinct inference runs and
  reported zero metric differences. This tiny, repeated-configuration sample is
  a functional smoke check, not a generalization or independence claim.
- A real terminal session used option 6 to compare those saved evaluations.
  Direct commands worked without the menu; noninteractive menu invocation was
  explicitly refused with exit 2.

Local verification artifacts are under `out/final-handoff-20261123/`, including
`commands.json`, per-command logs, registry checks, fresh inference/evaluation
outputs, [analysis](out/final-handoff-20261123/analysis/report.html),
[direct comparison](out/final-handoff-20261123/comparison/comparison.html) and
[menu comparison](out/final-handoff-20261123/menu-comparison/comparison.html).
These links are local verification evidence, not files included in a clone.
All generated outputs, local configuration and environments remain ignored.

A cold review covered the complete feature diff and Hartley's import patch.
No blocking defect, secret, machine-specific source path, or unintended binary
asset was found in the feature additions. Existing inference, scoring, analysis
and comparison algorithms were unchanged during this final handoff.

The team still needs to publish or transfer the reviewed feature commits,
provide the existing scripts/assets, configure local paths and run the verifier
on each developer's machine. Hartley's `ed24a0c` compatibility commit stays in its
own repository; the Classifier carries its reproducible patch. No merge or push
is performed as part of acceptance. GPU, YOLO, native Windows execution, exact-hole
accuracy and independently verified physical-build splits remain unsupported or
unverified.

## Try it

The example circuits live in `examples/`. The BasicBoard ones are built from its **measured**
topology (pin 2 drives the red LED, 3 white, 4 green, 5 blue — recovered over USB, not assumed);
the Activity 3 ones come from the curriculum worksheet.

Look at a circuit:

```bash
./venv/bin/python -m breadboard show examples/basicboard.json
```

Check a correct build against the lab it belongs to:

```bash
./venv/bin/python -m breadboard check examples/basicboard.json --lab examples/basicboard.json
# This circuit matches 'basicboard'. Nothing to fix.
```

Now break something:

```bash
./venv/bin/python -m breadboard check examples/basicboard_led_moved.json \
    --lab examples/basicboard.json
# x wrong_connection   [baseline]
#   One leg of the blue LED is in the wrong place, so this part of the circuit is not joined up.
#   at j37
#   -> Move it from j37 to i36.
```

The others are worth running to see the behaviours that matter most:

| File | What it demonstrates |
|------|---------------------|
| `basicboard_led_reversed.json` | Reversed polarity reported as such, not as bad wiring |
| `basicboard_uncertain.json` | **The same displacement, but flagged as a doubtful reading — the checker declines to call it an error and asks for a better photo instead** |
| `basicboard_no_resistor.json` | Caught with **no lab file at all** (`check` without `--lab`) |
| `basicboard_dead_rail.json` | The unpowered half of a split power rail. The kit's own board turned out to have continuous rails (`board.RAILS_SPLIT`), so this only applies to a split-rail board |
| `basicboard_rewired.json` | Not a mistake: the BasicBoard as rewired on 2026-09-27 (pin 2 green, 3 blue, 4 white, 5 red) |
| `basicboard_demo.json` | The lab for the live demo board, rebuilt 2026-09-29: pin 3 white, 4 blue, 5 green, 6 red. Written as a pure circuit: each leg on a named net (`{"net": "white"}`), no holes, because a lab cannot say where things go |
| `basicboard_as_built.json` | That demo board as built, every leg in its hole, as a person described it |
| `basicboard_as_seen.json` | The same, but not which way round each LED is, which a camera cannot see: the file a vision model will one day produce |

**Activity 3 (Intro to Sensors)** is the first lab with real wiring, and its answer is fixed by
the worksheet: the light sensor's + to 3V, − to GND, OUT to A0, with three jumper wires placed
wherever the student likes.

```bash
./venv/bin/python -m breadboard check examples/activity3_on_5v.json --lab examples/activity3.json
# -> One leg of the red wire is in the wrong place. Move it from j32 to j31.
```

| File | The mistake |
|------|-------------|
| `activity3_on_5v.json` | Sensor powered from 5V; the data sheet says 3V |
| `activity3_wrong_analog.json` | Signal wire on A1, but the program only reads A0 |
| `activity3_sensor_backwards.json` | + and − swapped — can destroy the sensor |
| `activity3_wire_off_by_one.json` | A wire one column short of the sensor |
| `activity3_uncertain.json` | The same displacement, read doubtfully |

Placement is free, so a correct circuit built anywhere passes. Try editing a hole number in
`examples/basicboard.json` — move the whole build ten columns along and it still reports clean.
Move only one leg and it does not.

Regenerate the examples after editing the generator: `./venv/bin/python examples/make_examples.py`

Machine-readable output for wiring into something else: `check ... --json`.
Exit code is 0 when clean, 1 when there are findings.

## Talk to the hardware

Plug a Metro Mini in over USB (a **data** cable, not charge-only):

```bash
./venv/bin/python tools/probe.py --list      # find the port
./venv/bin/python tools/probe.py             # measure pin connectivity
./venv/bin/python tools/probe.py --sweep     # light each LED in turn; watch the board
./venv/bin/python tools/probe.py --analog    # watch A0-A5 while you change the light
```

**Blink and watch** puts a camera on `--sweep`, so nobody has to watch:

```bash
./venv/bin/python tools/blink.py --camera 1           # the camera that sees the board
# pin  3  white LED at column 27
# pin  4  blue LED at column 32
# pin  5  green LED at column 38
# pin  6  red LED at column 44
# pins 2, 7-10  nothing lit
./venv/bin/python tools/blink.py --replay data/cache/blink/<run>   # re-judge a saved run
./venv/bin/python tools/blink.py --camera 1 --lab examples/basicboard_demo.json
# Every LED lights from the right pin, so your wiring works. ...
```

It switches pins 2-10 on one at a time and finds each LED as the spot that turns white, inside
the board. A pin whose photos could not be lined up, because the board moved, is blinked again on
its own straight away, up to twice. It gives which pin drives which LED, its colour, and its column (the row is
approximate, because the LED stands above the board). When what it sees is not one clean LED,
such as a glow with no bright centre or light in two places, it says "unclear" rather than
guessing. The bar for a glow is set by each check's own photos in which nothing lit, above a
small fixed floor, so a brighter room, another camera, or light that keeps changing does not
change the answer. A board so bright that it is washed out in the picture is said to be too
bright, and nothing is judged. Frame the board large, in a lit room. The board may be held up to the camera in your
hands: the photos are lined up on the board itself before they are compared. Only
the pin under test is ever driven. Every other pin is disconnected, so pins wired together
cannot fight, and no pin can pose as a ground. A pin tied to ground is released at once. However
the run ends, the board is handed back as the program set it up.

Add `--build examples/basicboard_as_seen.json` (to `tools/blink.py` or `tools/live.py`) to say
which leg to move. That file describes the board as built, standing in for the vision model that
will one day read it from the photo; edit it to match the board and check again. It is trusted
only where blinking confirms it. If light comes from somewhere it does not predict, the answer
says the entered parts don't match the board, and shows no fix. Otherwise it goes in two steps.
First, is every part in the right place? If not, the fix down to the hole ("Move it from a33 to
a32"), drawn on the photo. Up to three fixes are named in one check, each confirmed by its own
pin, and two wires on each other's pins are said as one swap. Then, for an LED placed right that stayed dark, the causes no picture
shows, one per check, most likely first: it is the wrong way round, a leg is not pushed in, the
LED is broken, and last, ask your teacher. `tools/live.py` remembers between checks, and says
"Fixed since the last check" when the LED lights.

A camera cannot see which way round an LED is once it is in the board, so `basicboard_as_seen.json`
leaves it open (`"direction": "unknown"`): the checker accepts it either way round, and blinking
settles it, since an LED that lights from its pin must face forwards. `basicboard_as_built.json`
gives the directions, as a person can: an LED entered backwards that stays dark gets "The blue LED
is in the wrong way round… at d31, d32".

`--analog` is Activity 3's own acceptance test, measured directly. Continuity cannot see that
lab at all — a sensor is not a short, so the three jumper wires join nothing a scan detects — but
the lab counts as working when the sensor's reading follows the light falling on it, and that
is measurable. It answers *whether the circuit works*; the checker answers *why it does not*.

This runs against the **shipped** LbyM sketch with no firmware change and needs nothing from the
web app — see [docs/FIRMWARE_PROTOCOL.md](docs/FIRMWARE_PROTOCOL.md) for how, and for the safety
measures that stop it shorting an output driver.

## Find the board in a photo

```bash
./venv/bin/python -m breadboard rectify photo.jpg -o out/
# hole grid    good (confidence 1.00)
# orientation  confirmed by the rail stripes
# column fit   margin +0.053 (needs 0.02)
# verdict      usable
#   a1   at photo pixel (657, 333)
#   ...
# wrote out/photo_holes.jpg        every hole marked on the original photo
# wrote out/photo_rectified.jpg    the top-down canonical view
```

Live, on a webcam: `./venv/bin/python tools/live.py` (`--list` to find cameras; an iPhone via
Continuity Camera works well). It marks every hole on the moving picture, green when usable.

**The demo:** `tools/live.py --camera 1 --lab examples/basicboard_demo.json` with the board on
USB. Press `c`. Each LED blinks in turn on screen, then the answer is drawn on the picture: green
circles for LEDs on the right pin, red for the wrong pin, and a plain sentence for each problem
and its fix. Pull an LED leg and press `c` again to see a dark LED reported.

From Python, `rectify(load_photo(path))` gives a `Rectification`. It answers "where is hole j37
in this photo?" (`to_photo`) and "which hole is under this pixel?" (`hole_at`). Its `ok` is
False when the fit cannot be trusted: the holes fit badly, the rail stripes are unreadable, or
the column is ambiguous. Then the answer is "take a better photo". The first run downloads the
83 MB corner model into `data/models/` and checks its hash.

The rectifier is
[breadboard-normalizer](https://github.com/hartleyblakey/breadboard-normalizer) (MIT), vendored in
`breadboard/_vendor/` (credits and local changes in
`breadboard/_vendor/breadboard_normalizer/__init__.py`). Its corner model is
[DocAligner](https://github.com/DocsaidLab/DocAligner) (Apache 2.0). Results and how it compares
with our earlier attempt: [docs/SPIKE_RECTIFY.md](docs/SPIKE_RECTIFY.md).

## What works, and what does not

| | State |
|---|---|
| Circuit model and checker | **Works.** [docs/CHECKER.md](docs/CHECKER.md) |
| Electrical probe | **Works on real hardware.** [docs/FIRMWARE_PROTOCOL.md](docs/FIRMWARE_PROTOCOL.md) |
| Rectifying a photo | **Works** on all 13 test photos, and live on a webcam with the board held in a hand. [docs/SPIKE_RECTIFY.md](docs/SPIKE_RECTIFY.md) |
| Does it work? (blinking against the lab) | **Works** on the real board, for LED labs. |
| Which leg to move? | **Works**, from a build described by hand and checked by blinking. |
| Photo → circuit | **Not started.** Needs training data. A hand-written file stands in for it. |
| Probe → circuit | **Not started.** Blinking gives per-pin facts instead. |
| Activity 3 reference circuit | **Done**, from the worksheet. |
| The other activities' reference circuits | Not authored yet. |

**For LED labs the loop is closed, except for one step.** A check blinks each LED, compares what
lit with the lab, and, given a description of the build, names the leg to move. Only that
description is still written by hand; nothing yet turns a photograph into a `Netlist`. Every
example in `examples/` is hand-authored.

What electricity *can* do on its own is answer whether a circuit works: `--sweep` for the LED
labs, `--analog` for the sensor labs. What it cannot do is say *where* a wire should move, and
for Activity 3 it cannot see the wiring at all. That gap is the camera's job.

Note too that passive continuity finds *wires* reliably but not component paths: through an LED
and a 330 Ω resistor the pin sits in the chip's undefined input band, so the reading is arbitrary.
Identifying which LED is on which pin needs the `--sweep` stimulus with something watching — a
person today, the camera eventually.

## Layout

```
breadboard/     the circuit model and checker — deterministic, fully tested
  board.py      WB-102 geometry: which holes share an electrical node
  netlist.py    the data format everything produces and consumes
  graph.py      topology; deciding when two circuits are the same one
  check.py      diagnosis: findings with a repair a student can carry out
  rectify.py    find the board in a photo; map holes between photo and board
  blink.py      find each LED from a camera watching its pin switch on
  verify.py     does it work? what each pin lit, against the lab
  diagnose.py   which leg to move: a described build, trusted where blinking agrees
  cli.py        python -m breadboard
  _vendor/      the vendored breadboard-normalizer, kept in upstream style
tools/probe.py  measure a real board over USB
tools/live.py   the rectifier on a live webcam
tools/blink.py  light each LED in turn and find it on camera
spikes/         our earlier rectifier spike, superseded; kept for the record
examples/       runnable circuits, generated by make_examples.py
tests/          test_basicboard.py checks against measured hardware; photo tests
                need the local sample photos in data/cache and skip without them
docs/           design decisions, open questions, protocol notes, spike results
```
## Team Development

This fork is maintained by the Fall 2026 CS 470
capstone team.

Development changes are submitted through feature
branches and pull requests.
