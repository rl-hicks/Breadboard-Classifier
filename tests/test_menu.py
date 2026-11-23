"""A6 prompt tests use small assets and mocked existing operations."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from breadboard import menu
from breadboard.cli import main
from breadboard.registry import DEFAULT_MANIFEST

MODEL = "rf-detr-resistor-synth10kv0-rp170"


@pytest.fixture(autouse=True)
def isolate_local_asset_config(monkeypatch, tmp_path):
    # Routine tests must not inherit the developer's real asset configuration.
    monkeypatch.delenv("BREADBOARD_ASSET_CONFIG", raising=False)
    monkeypatch.setattr(menu, "LOCAL_ASSET_CONFIG", tmp_path / "absent-assets.json")


@pytest.fixture
def config(tmp_path):
    data = json.loads(DEFAULT_MANIFEST.read_text())
    for entry in data["models"] + data["datasets"]:
        for asset in entry["assets"].values():
            path = tmp_path / asset["root"] / asset["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"small fixture, not model weights")
    path = tmp_path / "assets.json"
    path.write_text(
        json.dumps(
            {
                "roots": {
                    name: str(tmp_path / name) for name in ("experiments", "external")
                }
            }
        )
    )
    return path


@pytest.fixture
def interact(monkeypatch, tmp_path):
    monkeypatch.setattr(menu, "REPO", tmp_path)
    (tmp_path / "out").mkdir(exist_ok=True)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)

    def run(answers, **kwargs):
        values = iter(answers)

        def read(prompt):
            print(prompt, end="")
            value = next(values)
            if isinstance(value, BaseException):
                raise value
            return value

        monkeypatch.setattr("builtins.input", read)
        return menu.run_menu(**kwargs)

    return run


@pytest.fixture
def records(monkeypatch, tmp_path):
    rows = []
    for index, kind in enumerate(("inference", "evaluation", "evaluation")):
        rows.append(
            dict(
                location=str(tmp_path / f"run-{index}"),
                type=kind,
                record_status="valid",
                status="partial",
                model_id=MODEL,
                dataset_id="rp170-canonical",
                split="val",
                images_processed=2,
                images_evaluated=2,
                coverage={"evaluated_images": 2},
                metrics={"f1": 1},
                inference_settings={"confidence": 0.5},
                issues=[],
            )
        )
    monkeypatch.setattr("breadboard.runs.discover_runs", lambda root: rows)
    monkeypatch.setattr(
        menu,
        "evaluation_choices",
        lambda *a: (
            [
                dict(
                    dataset_id="rp170-canonical",
                    split="val",
                    covered=2,
                    total=155,
                    run_inputs=2,
                    preferred=True,
                    failures=[],
                )
            ],
            [],
        ),
    )
    monkeypatch.setattr(
        menu,
        "comparison_choices",
        lambda baseline, candidates: (
            [r for r in candidates if r["location"] != baseline["location"]],
            [],
        ),
    )
    return rows


@pytest.mark.parametrize("choice", ["", "10", "-1", "hello"])
def test_invalid_main_selection(interact, capsys, choice):
    assert interact([choice, "0"]) == 0
    text = capsys.readouterr().out
    assert "Select an option from 0 to 9" in text
    assert "8. Verify Environment" in text


@pytest.mark.parametrize("cancel", ["q", "cancel", KeyboardInterrupt()])
def test_cancel_operation(interact, capsys, config, cancel):
    assert interact(["3", cancel, "0"], assets_config=config) == 0
    assert "Canceled" in capsys.readouterr().out


def test_eof_exits(interact, capsys):
    assert interact([EOFError()]) == 0
    assert "Input closed" in capsys.readouterr().out


def test_browse_models_and_datasets(interact, config, capsys):
    assert interact(["1", "99", "1", "2", "2", "0"], assets_config=config) == 0
    text = capsys.readouterr().out
    assert "rf-detr" in text and "runtime_verified" in text
    assert "67 images" in text and "splits=" in text
    assert "Checksum" not in text or "checksums" in text
    assert "not a new checksum check" in text and "ground_truth" not in text.lower()


def test_registry_config_prompt_and_recovery(interact, tmp_path, config, capsys):
    bad = tmp_path / "invalid.json"
    bad.write_text("not json")
    assert interact(["1", "1", str(config), "1", "0"], assets_config=bad) == 0
    text = capsys.readouterr().out
    assert "Cannot complete" in text
    assert "runtime_verified" in text
    assert "Traceback" not in text


@pytest.mark.parametrize("space", ["1", "2"])
def test_inference_settings(interact, monkeypatch, config, tmp_path, capsys, space):
    source = tmp_path / "image.png"
    source.write_bytes(b"not decoded in menu tests")
    output = tmp_path / "new-output"
    calls = []

    def infer(model, inputs, out, **settings):
        calls.append((model, inputs, out, settings))
        return dict(
            output_dir=str(out),
            status="complete",
            summary={"succeeded": 1},
            images=[{"status": "success"}],
        )

    monkeypatch.setattr("breadboard.inference.run_inference", infer)
    answers = [
        "3",
        "1",
        "2",
        "0",
        "",
        "0",
        str(tmp_path / "missing"),
        "0",
        str(source),
        space,
        "2",
        "nan",
        "2",
        "0.7",
        "704",
        "696",
        "yes",
        "y",
        "0",
        str(output),
        "y",
        "0",
    ]
    assert interact(answers, assets_config=config) == 0
    model, inputs, out, settings = calls[0]
    assert (model, inputs, out) == (MODEL, [source], output)
    assert settings["input_space"] == ("raw" if space == "1" else "canonical")
    assert settings["confidence"] == 0.7 and settings["resolution"] == 696
    assert settings["visualize"] and settings["circuit_json"]
    text = capsys.readouterr().out
    assert "Unsupported configuration" in text
    assert "not verified ground truth" in text
    assert "Review:" in text and "succeeded" in text


def test_missing_assets_does_not_infer(interact, monkeypatch, tmp_path, capsys):
    cfg = tmp_path / "empty.json"
    cfg.write_text('{"roots":{}}')
    monkeypatch.setattr(
        "breadboard.inference.run_inference",
        lambda *a, **k: pytest.fail("must not infer"),
    )
    assert interact(["3", "1", "0"], assets_config=cfg) == 0
    assert "Required assets are unavailable" in capsys.readouterr().out


def test_output_protection_and_declined_inference(
    interact, monkeypatch, config, tmp_path, capsys
):
    output = tmp_path / "new"
    monkeypatch.setattr(
        "breadboard.inference.run_inference", lambda *a, **k: pytest.fail("declined")
    )
    (tmp_path / "input.jpg").touch()
    assert (
        interact(
            [
                "3",
                "1",
                "2",
                "0",
                str(tmp_path),
                "2",
                "",
                "0",
                str(tmp_path),
                "0",
                str(output),
                "n",
                "0",
            ],
            assets_config=config,
        )
        == 0
    )
    assert not output.exists()
    assert "Output already exists" in capsys.readouterr().out


def test_evaluation_configuration(
    interact, monkeypatch, config, records, tmp_path, capsys
):
    calls = []

    def evaluate(run, dataset, output, **settings):
        calls.append((run, dataset, settings))
        return dict(
            output_dir=str(output),
            status="partial",
            metrics={"f1": 0.75},
            coverage={"evaluated_images": 2, "dataset_images": 155},
            limitations=["No independently verified physical-hole labels."],
        )

    monkeypatch.setattr("breadboard.evaluation.evaluate_run", evaluate)
    # Registry order: external then RP170; RP170 splits are train, val.
    answers = [
        "4",
        "1",
        "1",
        "2",
        "16",
        "20",
        "8",
        "4",
        "0.1",
        "0.6",
        "invalid",
        "2",
        "0",
        str(tmp_path / "eval"),
        "y",
        "0",
    ]
    assert interact(answers, assets_config=config) == 0
    run, dataset, settings = calls[0]
    assert run == records[0]["location"] and dataset == "rp170-canonical"
    assert settings == dict(
        split="val",
        match_px=16.0,
        endpoint_px=8.0,
        dedup_px=4.0,
        confidence=0.6,
        matching_policy="legacy-hungarian-postgate-v1",
        registry=settings["registry"],
    )
    text = capsys.readouterr().out
    assert "evaluated images only" in text and "155" in text
    assert "physical-hole" in text


def test_incompatible_dataset_filtered(interact, monkeypatch, config, records, capsys):
    monkeypatch.setattr(
        menu, "evaluation_choices", lambda *a: ([], ["Coordinate spaces differ"])
    )
    assert interact(["4", "1", "0"], assets_config=config) == 0
    assert "Coordinate spaces differ" in capsys.readouterr().out


def test_analysis_calls_existing_api(interact, monkeypatch, records, tmp_path, capsys):
    calls = []

    def analyze(path, output, **kwargs):
        calls.append((path, output, kwargs))
        return dict(
            output_dir=str(output),
            failure_counts={"missed": 1},
            visualization_counts={"missing_image": 1},
        )

    monkeypatch.setattr("breadboard.analysis.analyze_evaluation", analyze)
    output = tmp_path / "analysis"
    assert interact(["5", "1", "0", "0", str(output), "y", "0"]) == 0
    assert calls == [(records[1]["location"], output, {"max_overlays": 0})]
    assert "missing_image" in capsys.readouterr().out


@pytest.mark.parametrize("reject", [False, True])
def test_comparison_calls_a5(interact, monkeypatch, records, tmp_path, capsys, reject):
    calls = []

    def compare(paths, output, **kwargs):
        calls.append(paths)
        if reject:
            from breadboard.comparison import ComparisonError

            raise ComparisonError("matching tolerance differs", [])
        return dict(
            output_dir=str(output),
            repeated_source_inference=True,
            limitations=["partial coverage"],
        )

    monkeypatch.setattr("breadboard.comparison.compare_evaluations", compare)
    output = tmp_path / "comparison"
    assert interact(["6", "1", "1,1", "1", "0", str(output), "y", "0"]) == 0
    assert calls == [[r["location"] for r in records[1:]]]
    text = capsys.readouterr().out
    assert ("matching tolerance differs" if reject else "not independent runs") in text
    assert "Traceback" not in text


@pytest.mark.parametrize("status", ["invalid", "incomplete", "missing_manifest"])
def test_incomplete_runs_inspectable_not_executed(interact, records, capsys, status):
    records[1]["record_status"] = status
    records[1]["issues"] = ["Missing per_image.json"]
    assert interact(["5", "1", "q", "7", "2", "0"]) == 0
    text = capsys.readouterr().out
    assert "Cannot use" in text and "Missing per_image.json" in text
    assert f'"record_status": "{status}"' in text


def test_empty_runs(interact, monkeypatch, capsys):
    monkeypatch.setattr("breadboard.runs.discover_runs", lambda root: [])
    assert interact(["5", "q", "0"]) == 0
    assert "No matching runs" in capsys.readouterr().out


@pytest.mark.parametrize(
    "error",
    [
        OSError("permission denied"),
        ValueError("bad annotation"),
        ImportError("missing dependency"),
        RuntimeError("backend unavailable"),
    ],
)
def test_operation_error_no_traceback(
    interact, monkeypatch, records, tmp_path, capsys, error
):
    def analyze(*args, **kwargs):
        raise error

    monkeypatch.setattr("breadboard.analysis.analyze_evaluation", analyze)
    assert interact(["5", "1", "", "0", str(tmp_path / "analysis-new"), "y", "0"]) == 0
    text = capsys.readouterr().out
    assert str(error) in text and "Traceback" not in text


@pytest.mark.parametrize("full", [False, True])
def test_verification_subprocess(interact, monkeypatch, capsys, full):
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0, stdout="PASS: verifier", stderr="")

    monkeypatch.setattr(menu.subprocess, "run", run)
    monkeypatch.setattr(menu._Menu, "directory", lambda self, label, paths: paths[0])
    answers = ["8", "y" if full else "n"]
    if full:
        answers += ["1", "y"]
    assert interact([*answers, "0"]) == 0
    command, kwargs = calls[0]
    assert command[0] == sys.executable
    assert ("--lightweight" in command) is not full
    assert kwargs["capture_output"] and not kwargs.get("shell", False)
    assert "verification passed" in capsys.readouterr().out


def test_decline_expensive_verification(interact, monkeypatch):
    monkeypatch.setattr(menu.subprocess, "run", lambda *a, **k: pytest.fail("declined"))
    monkeypatch.setattr(menu._Menu, "directory", lambda self, label, paths: paths[0])
    assert interact(["8", "y", "1", "n", "0"]) == 0


def test_verifier_failure_hides_traceback(interact, monkeypatch, capsys):
    monkeypatch.setattr(
        menu.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(
            returncode=1,
            stdout="Python 3.12",
            stderr="Traceback\nRuntimeError: Missing checkpoint",
        ),
    )
    monkeypatch.setattr(menu._Menu, "directory", lambda self, label, paths: paths[0])
    assert interact(["8", "n", "0"]) == 0
    text = capsys.readouterr().out
    assert "Missing checkpoint" in text and "Traceback" not in text


def test_noninteractive_menu_preserves_direct_cli(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr("builtins.input", lambda *a: pytest.fail("must not prompt"))
    assert main(["menu"]) == 2
    assert "interactive terminal" in capsys.readouterr().err
    assert main(["runs", "list", "--root", str(tmp_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == []
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 2


def test_cli_menu_dispatch(interact, monkeypatch, config, tmp_path):
    seen = []
    monkeypatch.setattr(menu, "run_menu", lambda **kwargs: seen.append(kwargs) or 0)
    assert (
        main(["menu", "--assets-config", str(config), "--runs-root", str(tmp_path)]) == 0
    )
    assert seen == [dict(assets_config=config, runs_root=tmp_path)]


@pytest.mark.skipif(
    sys.version_info[:2] != (3, 12) or sys.platform != "linux",
    reason="A1 verification targets CPython 3.12 on Linux/WSL",
)
def test_lightweight_verifier_never_loads_or_hashes(monkeypatch, tmp_path, capsys):
    tomllib = pytest.importorskip("tomllib")
    script = Path(__file__).resolve().parents[1] / "environments/cv/verify.py"
    spec = importlib.util.spec_from_file_location("a1_verify_test", script)
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    checkpoint = tmp_path / "checkpoint.pth"
    checkpoint.write_bytes(b"never loaded")
    dataset = tmp_path / "sample.zip"
    dataset.write_bytes(b"never opened")
    hartley, experiments = tmp_path / "hartley", tmp_path / "experiments"
    hartley.mkdir()
    (hartley / "inference.py").touch()
    (experiments / "scripts").mkdir(parents=True)
    (experiments / "scripts/evaluate_resistors.py").touch()
    lock = tomllib.loads(script.with_name("uv.lock").read_text())
    versions = {
        p["name"]: p["version"] for p in lock["package"] if "registry" in p["source"]
    }
    monkeypatch.setattr(verifier.importlib.metadata, "version", versions.__getitem__)

    def module(name):
        if name == "breadboard":
            return SimpleNamespace(__file__=str(verifier.REPO / "breadboard/__init__.py"))
        return SimpleNamespace(__file__=str(hartley / f"{name}.py"))

    monkeypatch.setattr(verifier.importlib, "import_module", module)
    monkeypatch.setattr(
        verifier.hashlib, "file_digest", lambda *a: pytest.fail("must not hash weights")
    )
    monkeypatch.setattr(sys, "addaudithook", lambda *a: None)
    monkeypatch.setattr(sys, "path", list(sys.path))
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        monkeypatch.setenv(key, "1")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script),
            "--lightweight",
            "--checkpoint",
            str(checkpoint),
            "--dataset",
            str(dataset),
            "--hartley",
            str(hartley),
            "--experiments",
            str(experiments),
        ],
    )
    verifier.main()
    assert "checksum/loading/inference NOT checked" in capsys.readouterr().out


def test_local_config_automatically_used_for_both_lists(
    interact, monkeypatch, config, tmp_path, capsys
):
    monkeypatch.setattr(menu, "LOCAL_ASSET_CONFIG", config)
    monkeypatch.chdir(tmp_path)
    assert interact(["1", "1", "2", "1", "0"]) == 0
    text = capsys.readouterr().out
    assert "Asset config path" not in text
    assert "checkpoint: present" in text and "annotations: present" in text


@pytest.mark.parametrize("explicit", [False, True])
def test_config_override_precedes_local_file(monkeypatch, config, tmp_path, explicit):
    monkeypatch.setattr(menu, "LOCAL_ASSET_CONFIG", config)
    env_config = tmp_path / "environment.json"
    env_config.write_text('{"roots":{}}')
    monkeypatch.setenv("BREADBOARD_ASSET_CONFIG", str(env_config))
    selected = tmp_path / "explicit.json" if explicit else None
    instance = menu._Menu(selected, "out")
    assert instance.assets_config == (selected if explicit else str(env_config))


def test_missing_local_config_keeps_prompt(interact, capsys):
    assert interact(["1", "", "q", "0"]) == 0
    assert "Asset config path" in capsys.readouterr().out
