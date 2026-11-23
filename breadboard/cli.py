"""Command line entry point, so the checker can be used without writing Python.

python -m breadboard show  examples/basicboard.json
python -m breadboard check examples/basicboard_led_moved.json \
    --lab examples/basicboard.json
python -m breadboard check board.json          # sanity rules only, no lab
python -m breadboard rectify photo.jpg -o out/   # find the board in a photo
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from breadboard.check import Finding, check
from breadboard.graph import build
from breadboard.netlist import Netlist, NetlistError

MARK = {"error": "x", "uncertain": "?", "warning": "!"}


def _load(path: str) -> Netlist:
    try:
        return Netlist.from_json(json.loads(Path(path).read_text()))
    except FileNotFoundError:
        sys.exit(f"no such file: {path}")
    except json.JSONDecodeError as e:
        sys.exit(f"{path} is not valid JSON: {e}")
    except (NetlistError, KeyError) as e:
        sys.exit(f"{path} is not a valid circuit: {e}")


def _render(f: Finding) -> str:
    lines = [
        f"{MARK.get(f.severity, '-')} {f.kind}"
        + (f"   [{f.scope}]" if f.scope != "lab" else "")
    ]
    lines.append(f"  {f.message}")
    if f.holes:
        lines.append(f"  at {', '.join(f.holes)}")
    if f.suggestion:
        lines.append(f"  -> {f.suggestion}")
    return "\n".join(lines)


def cmd_show(args: argparse.Namespace) -> int:
    n = _load(args.netlist)
    g = build(n)
    collapsed = g.collapsed()
    print(f"name        {n.name or '(unnamed)'}")
    print(f"board       {n.board}")
    print(f"components  {len(n.components)}")
    print(f"nodes used  {len(n.nodes_used())}")
    print(
        f"topology    {len(g.edges)} connections, "
        f"{len(collapsed.edges)} after collapsing series chains"
    )
    print()
    for c in sorted(n.components, key=lambda c: (c.type, c.id)):
        where = " ".join(f"{k}={v.hole}" for k, v in sorted(c.pins.items()))
        attrs = " ".join(f"{k}={v}" for k, v in sorted(c.attrs.items()))
        flag = "" if c.origin == "student" else f" ({c.origin})"
        unsure = "" if all(p.confidence >= 1.0 for p in c.pins.values()) else "  ~unsure"
        print(f"  {c.id:<14}{c.type:<10}{where}  {attrs}{flag}{unsure}")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    student = _load(args.netlist)
    reference = _load(args.lab) if args.lab else None
    findings = check(student, reference)

    if args.json:
        print(
            json.dumps(
                [
                    {
                        "kind": f.kind,
                        "severity": f.severity,
                        "message": f.message,
                        "components": list(f.components),
                        "holes": list(f.holes),
                        "suggestion": f.suggestion,
                        "scope": f.scope,
                        "detail": f.detail,
                    }
                    for f in findings
                ],
                indent=2,
            )
        )
        return 1 if findings else 0

    if not findings:
        if reference is None:
            print(
                "No problems found. (No lab given, so only general rules ran --"
                " pass --lab to compare against the intended circuit.)"
            )
        else:
            print(f"This circuit matches '{reference.name or args.lab}'. Nothing to fix.")
        return 0

    for f in findings:
        print(_render(f))
        print()
    if any(f.severity == "uncertain" for f in findings):
        print("Not reporting an error: a clearer photo of that area may resolve it.")
    return 1


def cmd_rectify(args: argparse.Namespace) -> int:
    # Imported here so the checker commands do not pay for loading the vision stack.
    import cv2

    from breadboard.rectify import MIN_COLUMN_MARGIN, draw_holes, load_photo, rectify

    try:
        photo = load_photo(args.photo)
    except (FileNotFoundError, OSError) as e:
        sys.exit(f"cannot read {args.photo}: {e}")
    rect = rectify(photo)
    if rect is None:
        print("No board found in this photo.")
        return 1
    grade = {1.0: "good", 0.75: "imperfect"}.get(rect.confidence, "rejected")
    print(f"hole grid    {grade} (confidence {rect.confidence:.2f})")
    print(
        "orientation  "
        + ("confirmed by the rail stripes" if rect.oriented else "NOT confirmed")
    )
    print(f"column fit   margin {rect.column_margin:+.3f} (needs {MIN_COLUMN_MARGIN})")
    print(
        "verdict      "
        + ("usable" if rect.ok else "NOT usable -- ask for a better photo")
    )
    for hole in ("a1", "j1", "a63", "j63"):
        x, y = rect.to_photo(hole)
        print(f"  {hole:<4} at photo pixel ({x:.0f}, {y:.0f})")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.photo).stem
    overlay, canonical = out / f"{stem}_holes.jpg", out / f"{stem}_rectified.jpg"
    cv2.imwrite(str(overlay), cv2.cvtColor(draw_holes(photo, rect), cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(canonical), cv2.cvtColor(rect.canonical, cv2.COLOR_RGB2BGR))
    print(f"wrote {overlay}\nwrote {canonical}")
    return 0 if rect.ok else 1


def cmd_infer(args: argparse.Namespace) -> int:
    # Keep RF-DETR and Hartley dependencies out of the existing checker commands.
    from breadboard.inference import InferenceError, run_inference
    from breadboard.registry import Registry, RegistryError

    try:
        registry = Registry(config=args.assets_config)
        report = run_inference(
            args.model,
            args.inputs,
            args.output,
            input_space=args.input_space,
            confidence=args.confidence,
            resolution=args.resolution,
            visualize=args.visualize,
            circuit_json=args.circuit_json,
            registry=registry,
            hartley_dir=args.hartley_dir,
        )
    except (InferenceError, RegistryError, KeyError, OSError) as exc:
        print(f"inference setup failed: {exc}", file=sys.stderr)
        return 2
    for image in report["images"]:
        detail = f": {image['error']}" if image["error"] else ""
        print(f"{image['id']} {image['status']} {image['input_path']}{detail}")
    print(f"Run manifest: {Path(report['output_dir']) / 'run.json'}")
    return 0 if report["status"] == "complete" else 1


def cmd_evaluate(args: argparse.Namespace) -> int:
    from zipfile import BadZipFile

    from breadboard.evaluation import evaluate_run
    from breadboard.registry import Registry

    try:
        report = evaluate_run(
            args.run,
            args.dataset,
            args.output,
            split=args.split,
            match_px=args.match_px,
            endpoint_px=args.endpoint_px,
            dedup_px=args.dedup_px,
            confidence=args.confidence,
            matching_policy=args.matching_policy,
            annotations=args.annotations,
            registry=Registry(config=args.assets_config),
            experiments_dir=args.experiments_dir,
        )
    except (ValueError, KeyError, OSError, BadZipFile) as exc:
        print(f"evaluation setup failed: {exc}", file=sys.stderr)
        return 2
    coverage = report["coverage"]
    print(
        f"Evaluated {coverage['evaluated_images']}/{coverage['dataset_images']} "
        f"dataset images; {coverage['unmatched_run_inputs']} unmatched run inputs."
    )
    print(f"Evaluation: {Path(report['output_dir']) / 'evaluation.json'}")
    return 0 if report["status"] == "complete" else 1


def cmd_analyze(args: argparse.Namespace) -> int:
    from breadboard.analysis import analyze_evaluation

    try:
        report = analyze_evaluation(
            args.evaluation,
            args.output,
            images_archive=args.images_archive,
            hartley_dir=args.hartley_dir,
            audit_dir=args.audit_dir,
            max_overlays=args.max_overlays,
        )
    except (ValueError, KeyError, OSError) as exc:
        print(f"analysis failed: {exc}", file=sys.stderr)
        return 2
    print(f"Failure counts: {report['failure_counts']}")
    print(f"Visualization statuses: {report['visualization_counts']}")
    print(f"Report: {Path(report['output_dir']) / 'report.html'}")
    return 0


def cmd_runs_list(args: argparse.Namespace) -> int:
    from breadboard.runs import discover_runs

    records = discover_runs(args.root)
    if args.json:
        print(json.dumps(records, indent=2, allow_nan=False))
    elif not records:
        print("No runs found.")
    else:
        for record in records:
            print(
                f"{record['type']} {record['record_status']}/{record['status']} "
                f"{record['location']}"
            )
            print(
                f"  model={record['model_id']} checkpoint={record['checkpoint_sha256']} "
                f"dataset={record['dataset_id']} split={record['split']}"
            )
            print(
                f"  processed={record['images_processed']} "
                f"evaluated={record['images_evaluated']} metrics={record['metrics']}"
            )
            print(f"  inference={record['inference_settings']}")
            print(f"  evaluation={record['evaluation_settings']}")
            for issue in record["issues"]:
                print(f"  note: {issue}")
    return int(
        any(
            r["record_status"]
            in ("invalid", "missing", "unreadable", "missing_manifest", "incomplete")
            for r in records
        )
    )


def cmd_compare(args: argparse.Namespace) -> int:
    from breadboard.comparison import compare_evaluations

    try:
        report = compare_evaluations(
            args.evaluations,
            args.output,
            analysis_root=args.analysis_root,
        )
    except (ValueError, OSError) as exc:
        print(f"comparison rejected: {exc}", file=sys.stderr)
        return 2
    print(
        f"Compatible: {len(report['runs'])} evaluations, "
        f"{report['compatibility']['evaluated_image_count']} evaluated images."
    )
    if report["repeated_source_inference"]:
        print(
            "Note: inputs reuse a source inference run; these are not independent runs."
        )
    print(f"Report: {Path(report['output_dir']) / 'comparison.html'}")
    return 0


def cmd_menu(args: argparse.Namespace) -> int:
    from breadboard.menu import run_menu

    return run_menu(assets_config=args.assets_config, runs_root=args.runs_root)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m breadboard",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    menu = sub.add_parser("menu", help="guided terminal menu for vision workflows")
    menu.add_argument("--assets-config", type=Path, help="A2 local asset-root config")
    menu.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="run search/output root (default: checkout out/)",
    )
    menu.set_defaults(func=cmd_menu)

    s = sub.add_parser("show", help="summarise a circuit file")
    s.add_argument("netlist")
    s.set_defaults(func=cmd_show)

    c = sub.add_parser("check", help="diagnose a circuit, optionally against a lab")
    c.add_argument("netlist")
    c.add_argument("--lab", help="the lab's intended circuit to compare against")
    c.add_argument("--json", action="store_true", help="machine-readable output")
    c.set_defaults(func=cmd_check)

    r = sub.add_parser("rectify", help="find the board in a photo and name its holes")
    r.add_argument("photo")
    r.add_argument("-o", "--out", default="out", help="directory for the images")
    r.set_defaults(func=cmd_rectify)

    infer = sub.add_parser("infer", help="run a registered RF-DETR model on photos")
    infer.add_argument("inputs", nargs="+", type=Path, help="images or directories")
    infer.add_argument("--model", required=True, help="A2 registered model identifier")
    infer.add_argument(
        "-o",
        "--output",
        required=True,
        type=Path,
        help="new output directory; existing directories are refused",
    )
    infer.add_argument("--input-space", choices=("raw", "canonical"), default="raw")
    infer.add_argument("--confidence", type=float, help="override registry confidence")
    infer.add_argument("--resolution", type=int, help="square inference size in pixels")
    infer.add_argument(
        "--visualize",
        action="store_true",
        help="save detection/keypoint and predicted-hole images",
    )
    infer.add_argument(
        "--circuit-json", action="store_true", help="save predicted partial Netlist JSON"
    )
    infer.add_argument("--assets-config", type=Path, help="A2 local asset-root config")
    infer.add_argument(
        "--hartley-dir",
        type=Path,
        help="Hartley repository containing unchanged helpers.py",
    )
    infer.set_defaults(func=cmd_infer)

    evaluate = sub.add_parser("evaluate", help="evaluate saved A3 resistor predictions")
    evaluate.add_argument(
        "--run", required=True, type=Path, help="A3 run.json or directory"
    )
    evaluate.add_argument("--dataset", required=True, help="A2 registered dataset ID")
    evaluate.add_argument(
        "--split", required=True, help="registered split, e.g. val/unsplit"
    )
    evaluate.add_argument("-o", "--output", required=True, type=Path)
    evaluate.add_argument(
        "--match-px",
        required=True,
        type=float,
        help="inclusive maximum endpoint distance for a valid match",
    )
    evaluate.add_argument(
        "--endpoint-px",
        type=float,
        default=8.0,
        help="both-endpoints tolerance, at most match-px (default 8)",
    )
    evaluate.add_argument("--dedup-px", type=float, default=8.0)
    evaluate.add_argument(
        "--confidence",
        type=float,
        help="filter cached predictions; cannot lower saved threshold",
    )
    evaluate.add_argument(
        "--matching-policy",
        default="gated-max-cardinality-v1",
        choices=("gated-max-cardinality-v1", "legacy-hungarian-postgate-v1"),
    )
    evaluate.add_argument(
        "--annotations",
        type=Path,
        help="registered annotation asset at an alternate local path",
    )
    evaluate.add_argument("--assets-config", type=Path)
    evaluate.add_argument(
        "--experiments-dir",
        type=Path,
        help="vision-experiments repository containing scoring helpers",
    )
    evaluate.set_defaults(func=cmd_evaluate)

    analyze = sub.add_parser("analyze", help="inspect saved A4a errors without rescoring")
    analyze.add_argument(
        "--evaluation", required=True, type=Path, help="evaluation.json or its directory"
    )
    analyze.add_argument(
        "-o",
        "--output",
        required=True,
        type=Path,
        help="new analysis directory; existing directories are refused",
    )
    analyze.add_argument(
        "--images-archive",
        type=Path,
        help="relocated dataset ZIP; must match the recorded checksum",
    )
    analyze.add_argument(
        "--hartley-dir", type=Path, help="existing A3 visualization helpers"
    )
    analyze.add_argument(
        "--audit-dir",
        type=Path,
        help="optional existing bias-audit directory for inferred groups",
    )
    analyze.add_argument(
        "--max-overlays",
        type=int,
        default=20,
        help="render this many ranked images (default 20; 0 = tables only)",
    )
    analyze.set_defaults(func=cmd_analyze)

    runs = sub.add_parser("runs", help="discover existing filesystem run artifacts")
    run_sub = runs.add_subparsers(dest="runs_command", required=True)
    listing = run_sub.add_parser("list", help="list A3/A4 manifests and metadata issues")
    listing.add_argument("--root", required=True, type=Path)
    listing.add_argument("--json", action="store_true", help="machine-readable inventory")
    listing.set_defaults(func=cmd_runs_list)

    compare = sub.add_parser("compare", help="strictly compare saved A4a evaluations")
    compare.add_argument("--evaluations", required=True, nargs="+", type=Path)
    compare.add_argument(
        "-o",
        "--output",
        required=True,
        type=Path,
        help="new output directory; existing directories are refused",
    )
    compare.add_argument(
        "--analysis-root",
        type=Path,
        help="directory to search for checksum-matched A4b reports",
    )
    compare.set_defaults(func=cmd_compare)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
