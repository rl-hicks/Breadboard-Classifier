"""Pillow overlays and standalone HTML, reusing A3's Hartley renderer.

Cross/square markers and the static HTML layout follow the existing
vision-experiments/scripts/evaluate_exact_holes.py report. Pair lines/labels
follow inspect_failures.py, whose top-level inference must never be imported.
"""

from __future__ import annotations

import base64
import hashlib
import html
import io
import json
import os
import zipfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from breadboard.inference import _load_helpers, _sha256

COLORS = {
    "truth": "#55ff99",
    "matched": "#00e5ff",
    "localization": "#ffb000",
    "missed": "#ff66ff",
    "extra": "#ff4545",
}


def _draw_pair(draw, pair, color, label, truth, size):
    # Adapted from the existing inspect_failures.draw_pairs, with shape + text
    # coding so categories remain distinguishable without relying on color.
    points = [tuple(p) for p in pair]
    draw.line(points, fill=color, width=2)
    for x, y in points:
        if truth:
            draw.line((x - 6, y, x + 6, y), fill=color, width=3)
            draw.line((x, y - 6, x, y + 6), fill=color, width=3)
        else:
            draw.rectangle((x - 5, y - 5, x + 5, y + 5), outline=color, width=3)
    x, y = points[0 if truth else 1]
    draw.text(
        (
            max(0, min(x + 8, size[0] - 230)),
            max(0, min(y - 18 if truth else y + 8, size[1] - 18)),
        ),
        label,
        fill=color,
        font=ImageFont.load_default(size=13),
        stroke_width=2,
        stroke_fill="black",
    )


def _overlay(image, row, matches, helpers):
    predictions = [m["prediction"] for m in matches] + row["unmatched_predictions"]
    if predictions:
        import supervision as sv

        # The same utility A3 calls, with copied evaluated detections, not new
        # predictions. Semantic markers below supplement its boxes and vertices.
        keypoints = sv.KeyPoints(
            xy=np.array([p["keypoints_xy"] for p in predictions], dtype=float),
            class_id=np.zeros(len(predictions), dtype=int),
        )
        image = Image.fromarray(helpers.draw_keypoints(np.asarray(image), keypoints))
    else:
        image = image.copy()
    draw = ImageDraw.Draw(image)
    for index, match in enumerate(matches, 1):
        _draw_pair(
            draw,
            match["ground_truth"]["keypoints_xy"],
            COLORS["truth"],
            f"M{index} GT",
            True,
            image.size,
        )
        color = (
            COLORS["matched"]
            if match["both_within_tolerance"]
            else COLORS["localization"]
        )
        label = (
            f"M{index} P c={match['prediction']['confidence']:.2f} "
            f"e={match['max_endpoint_error_px']:.2f}px"
        )
        _draw_pair(
            draw, match["prediction"]["keypoints_xy"], color, label, False, image.size
        )
    for index, truth in enumerate(row["unmatched_ground_truth"], 1):
        _draw_pair(
            draw,
            truth["keypoints_xy"],
            COLORS["missed"],
            f"FN{index} {truth['id']}",
            True,
            image.size,
        )
    for index, pred in enumerate(row["unmatched_predictions"], 1):
        _draw_pair(
            draw,
            pred["keypoints_xy"],
            COLORS["extra"],
            f"FP{index} {pred['id']} c={pred['confidence']:.2f}",
            False,
            image.size,
        )
    # Header is outside the image frame; coordinates within the photo are unchanged.
    canvas = Image.new("RGB", (image.width, image.height + 72), "#111827")
    canvas.paste(image, (0, 72))
    title = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=13)
    title.text((8, 6), row["image"], fill="white", font=font)
    title.text(
        (8, 26),
        "Cross: GT (green) / missed FN (magenta). Square: matched P (cyan),",
        fill="white",
        font=font,
    )
    title.text(
        (8, 46),
        "localization failure (amber), FP (red). M labels i"
        "dentify saved pairs; e=max error.",
        fill="white",
        font=font,
    )
    return canvas


def _value(value):
    if value is None:
        return "unknown / not applicable"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _table(rows):
    if not rows:
        return "<p>No records.</p>"
    keys = list(dict.fromkeys(key for row in rows for key in row))
    head = "".join("<th>" + html.escape(key.replace("_", " ")) + "</th>" for key in keys)
    body = "".join(
        "<tr>"
        + "".join("<td>" + html.escape(_value(row.get(key))) + "</td>" for key in keys)
        + "</tr>"
        for row in rows
    )
    return (
        f"<div class='scroll'><table><thead><tr>{head}</tr></thead>"
        f"<tbody>{body}</tbody></table></div>"
    )


def _group_table(groups):
    return _table([{"group": group, **values} for group, values in groups.items()])


def _report_html(summary, output):
    esc = html.escape
    chunks = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width,initial-scale=1'>",
        "<title>Resistor error analysis</title><style>",
        "body{font:16px system-ui,sans-serif;line-height:1.5;margin:32px auto;"
        "padding:0 20px;max-width:1200px;color:#172033;background:#fafafa}"
        "h1,h2,h3{line-height:1.2}table{border-collapse:col"
        "lapse;width:100%;font-size:14px}"
        "td,th{border:1px solid #ccd2da;padding:8px;text-align:left;vertical-align:top}"
        "th{background:#edf1f5}img{max-width:100%;height:auto;border:1px solid #ccd2da}"
        ".scroll{overflow:auto}.note{background:#fff5d9;pad"
        "ding:14px;border-left:4px solid #bd8000}"
        "pre{white-space:pre-wrap;overflow-wrap:anywhere}figure{margin:24px 0}"
        "a{color:#0759aa}td{overflow-wrap:anywhere}</style></head><body>",
        "<h1>Resistor error analysis</h1>",
        f"<p>Model <strong>{esc(summary['model_id'])}</strong> &middot; "
        f"Dataset {esc(summary['dataset_id'])}, split {esc(summary['split'])}</p>",
        "<p class='note'>Saved A4a decisions only. No infer"
        "ence, matching or evaluation was rerun. "
        "Metrics cover evaluated images only. Unavailable i"
        "mages are not detection failures.</p>",
        "<h2>Overall evaluation and coverage</h2>",
        _table(
            [{"evaluation_status": summary["evaluation_status"], **summary["coverage"]}]
        ),
        _table([summary["metrics"]])
        if summary["metrics"] is not None
        else "<p>No evaluable images; accuracy is unavailable.</p>",
        "<h3>Recorded policy and thresholds</h3>",
        _table([summary["evaluation_settings"]]),
        "<h2>Failure categories</h2>",
        _table(
            [
                {"category": key, "count": value}
                for key, value in summary["failure_counts"].items()
            ]
        ),
        "<p>These counts mix explicitly labeled units (obje"
        "cts versus images). FP and FN may "
        "describe the same out-of-gate pose. We do not assi"
        "gn a localization error or cause to "
        "an unmatched prediction. Matched localization fail"
        "ures are still detection TPs under the saved gate."
        "</p>",
        "<h2>Worst evaluated images</h2>",
        f"<p>{esc(summary['ranking_policy'])}</p>",
        _table(
            [
                {
                    "rank": row["rank"],
                    "image": row["image"],
                    "FP": row["metrics"]["fp"],
                    "FN": row["metrics"]["fn"],
                    "localization_failures": row["localization_failures"],
                    "largest_matched_error_px": row["max_matched_endpoint_error_px"],
                    "visualization": row["overlay"]["status"],
                }
                for row in summary["ranked_images"][:20]
            ]
        ),
        "<p>All image and prediction ranks are retained in "
        "<a href='analysis.json'>analysis.json</a>. "
        "Within-tolerance examples are not labeled failures"
        " even if they appear in this ranking.</p>",
        "<h3>Worst retained predictions</h3>",
        _table(summary["ranked_predictions"][:20]),
        "<h3>Missed resistors</h3>",
        _table(summary["missed_resistors"]),
        "<h2>Descriptive performance breakdowns</h2>",
        "<h3>Ground-truth orientation</h3>",
        _group_table(summary["breakdowns"]["orientation"]),
        "<p>Orientation uses annotation geometry: horizonta"
        "l at most 22.5 degrees, vertical "
        "at least 67.5 degrees, otherwise diagonal. Unmatch"
        "ed predictions have no assigned "
        "ground-truth orientation, so orientation precision/F1 is not reported.</p>",
        "<h3>Detection confidence</h3>",
        _group_table(summary["breakdowns"]["confidence"]),
        "<p>Bins describe saved retained predictions, not r"
        "escoring at alternative thresholds. "
        "Missed objects have no confidence and cannot enter"
        " these precision denominators.</p>",
        "<h3>Matched endpoint error magnitude</h3>",
        _table([summary["breakdowns"]["matched_error_magnitude"]]),
        "<p>Zero, positive within tolerance, and exceeding "
        "tolerance use the saved endpoint "
        "threshold. Only matched pairs have measured errors"
        "; see prediction ranks for exact magnitudes.</p>",
        "<h3>Physical configurations</h3>",
        "<p>Status: "
        + esc(summary["breakdowns"]["physical_configuration"]["status"])
        + ". Unknown is missing metadata, not one common buil"
        "d. Imported audit clusters are inferred "
        "from annotated geometry, not independently verified physical identities.</p>",
        _group_table(summary["breakdowns"]["physical_configuration"]["groups"]),
        "<h3>Available image conditions</h3>",
        "<p>"
        + esc(
            summary["capture_metadata"].get("reason")
            or "Imported audit brightness groups and board regions"
            "; camera/exposure metadata unavailable."
        )
        + "</p>",
        _group_table(summary["breakdowns"]["capture_conditions"]["brightness_group"]),
        _group_table(summary["breakdowns"]["capture_conditions"]["board_region"]),
        "<p class='note'>Counts are descriptive, pooled ove"
        "r images. Repeated captures are "
        "not independent builds. Differences do not establi"
        "sh overfitting, a causal effect, "
        "or systematic bias. No significance tests or confi"
        "dence intervals are inferred.</p>",
        "<h2>Visual inspection</h2>",
        f"<p>Overlay limit: {summary['max_overlays']}. "
        f"Statuses: {esc(str(summary['visualization_counts']))}. "
        "Limits affect illustrations only; all evaluated images are analyzed.</p>",
        "<p>Green/magenta crosses mark saved annotation end"
        "points. Cyan/amber/red squares "
        "mark predictions. Shared M labels identify matched"
        " resistors; FN and FP identify "
        "unmatched objects. Boxes/vertices reuse A3's Hartl"
        "ey renderer. Annotations are not "
        "verified physical-hole ground truth. Images are em"
        "bedded for standalone viewing.</p>",
    ]
    for row in summary["ranked_images"]:
        overlay = row["overlay"]
        if overlay["status"] == "not_selected":
            continue
        chunks.append(f"<section id='{row['analysis_id']}'><h3>{esc(row['image'])}</h3>")
        if overlay["status"] == "generated":
            path = output / overlay["path"]
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            chunks.append(
                f"<figure><a href='{esc(overlay['path'], quote=True)}'>"
                "PNG visualization</a>"
                f"<img alt='{esc(row['image'], quote=True)}: "
                "saved endpoints and failures' "
                f"src='data:image/png;base64,{encoded}'><figcaption>"
                f"{esc(overlay['note'])}</figcaption></figure>"
            )
        else:
            chunks.append(
                "<p>Visualization unavailable: " + esc(overlay["reason"]) + "</p>"
            )
        chunks.append("</section>")
    chunks += [
        "<h2>Unevaluated / rejected / failed inputs</h2>",
        _table(
            [
                {
                    "image": row["image"],
                    "scope": row["scope"],
                    "status": row["status"],
                    "reason": row.get("error"),
                    "inference_status": (row.get("inference") or {}).get("status"),
                    "inference_error": (row.get("inference") or {}).get("error"),
                }
                for row in summary["unevaluated_images"]
            ]
        ),
        "<h3>Source run statuses (including postprocessing failures)</h3>",
        _table([summary["coverage"].get("source_image_statuses", {})]),
        "<h2>Limitations and reproducibility</h2><ul>",
        "".join("<li>" + esc(note) + "</li>" for note in summary["limitations"]),
        "</ul><details><summary>Source checksums and visual"
        "ization provenance</summary><pre>",
        esc(
            json.dumps(
                {
                    "sources": summary["sources"],
                    "images": summary["image_asset"],
                    "visualization_helper": summary.get("visualization_helper"),
                    "annotation_asset": summary["annotation_asset"],
                    "capture_metadata": {
                        k: v
                        for k, v in summary["capture_metadata"].items()
                        if k != "images"
                    },
                },
                indent=2,
            )
        ),
        "</pre></details></body></html>",
    ]
    (output / "report.html").write_text("\n".join(chunks), encoding="utf-8")


def render_analysis(
    summary: dict,
    evaluation: dict,
    matches: dict,
    output: Path,
    archive: Path | None,
    hartley: Path | None,
) -> None:
    asset = evaluation.get("dataset_assets", {}).get("images", {})
    archive = archive or Path(asset.get("path", ""))
    selected = summary["ranked_images"][: summary["max_overlays"]]
    problem = summary["coordinate_limitation"]
    summary["image_asset"] = {"path": str(archive), "status": "not_checked"}
    annotation_key = evaluation.get("dataset_metadata", {}).get("annotation_asset")
    annotation_asset = evaluation.get("dataset_assets", {}).get(annotation_key, {})
    annotation_path = annotation_asset.get("path")
    summary["annotation_asset"] = {
        **annotation_asset,
        "status": (
            "present_not_reloaded"
            if annotation_path and Path(annotation_path).is_file()
            else "unavailable_saved_endpoints_used"
        ),
    }
    if selected and problem is None:
        try:
            if not archive.is_file():
                raise ValueError(
                    "Dataset image archive is missing; saved metrics remain available"
                )
            digest = _sha256(archive)
            if digest != asset.get("sha256"):
                raise ValueError("Dataset image archive checksum differs from A4a")
            summary["image_asset"].update(status="verified", sha256=digest)
        except (OSError, ValueError) as exc:
            problem = str(exc)
            summary["image_asset"].update(status="unavailable", reason=problem)
    helpers, helper_error = None, None
    hartley = hartley or Path(
        os.environ.get("BREADBOARD_HARTLEY_DIR")
        or Path(__file__).resolve().parents[2] / "resistor-pose-inference"
    )
    with ExitStack() as stack:
        archive_file = None
        if selected and problem is None:
            try:
                archive_file = stack.enter_context(zipfile.ZipFile(archive))
            except (OSError, zipfile.BadZipFile) as exc:
                problem = f"Cannot open image archive: {exc}"
        for row in selected:
            try:
                if problem:
                    raise ValueError(problem)
                member = row["member"]
                if archive_file.namelist().count(member) != 1:
                    raise ValueError(
                        "Image member missing or ambiguous in dataset archive"
                    )
                payload = archive_file.read(member)
                if hashlib.sha256(payload).hexdigest() != row["sha256"]:
                    raise ValueError("Image byte checksum differs from saved evaluation")
                size = evaluation["dataset_metadata"]["image_size_wh"]
                if row["inference"].get("input_image_size_wh") != size:
                    raise ValueError(
                        "A3 input dimensions do not agree with annotation frame"
                    )
                with Image.open(io.BytesIO(payload)) as original:
                    if list(original.size) != size or original.getexif().get(274, 1) != 1:
                        raise ValueError(
                            "Image dimensions/EXIF orientation do not match can"
                            "onical frame"
                        )
                    photo = original.convert("RGB")
                found = matches[row["image"]]
                predictions = [m["prediction"] for m in found] + row[
                    "unmatched_predictions"
                ]
                if predictions and helpers is None and helper_error is None:
                    try:
                        helpers = _load_helpers(hartley)
                        summary["visualization_helper"] = {
                            "path": str(hartley / "helpers.py"),
                            "sha256": _sha256(hartley / "helpers.py"),
                            "function": "draw_keypoints",
                        }
                    except (OSError, ValueError, ImportError) as exc:
                        helper_error = (
                            f"Existing A3 visualization helper unavailable: {exc}"
                        )
                if predictions and helper_error:
                    raise ValueError(helper_error)
                image = _overlay(photo, row, found, helpers)
                relative = f"overlays/{row['analysis_id']}.png"
                (output / "overlays").mkdir(exist_ok=True)
                image.save(output / relative)
                outside = sum(
                    not (0 <= x < size[0] and 0 <= y < size[1])
                    for p in predictions
                    for x, y in p["keypoints_xy"]
                )
                row["overlay"] = {
                    "status": "generated",
                    "path": relative,
                    "sha256": _sha256(output / relative),
                    "note": (
                        "Canonical image, unchanged pixel coordinates; lege"
                        "nd is above the photo. "
                        f"{outside} predicted endpoints outside the frame "
                        "(rendering clips them; values are preserved)."
                    ),
                }
            except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
                row["overlay"] = {
                    "status": "unavailable",
                    "reason": f"{type(exc).__name__}: {exc}",
                }
    summary["visualization_counts"] = dict(
        Counter(r["overlay"]["status"] for r in summary["ranked_images"])
    )
    summary["renderer_sha256"] = _sha256(Path(__file__))
    _report_html(summary, output)
