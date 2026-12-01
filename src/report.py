"""Workbook generation and verification from recorded measurements."""

import math
import os
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile

import openpyxl
import xlsxwriter

NA = "N/A"
RESOURCE_FIELDS = {
    "cpu_pct": ("CPU", "%", "Pipeline process; one logical CPU = 100%"),
    "rss_mb": ("RAM RSS", "MB", "Pipeline process; decimal MB"),
    "gpu_device_pct": ("GPU utilization", "%", "Entire selected GPU"),
    "vram_device_mb": ("VRAM", "MB", "Entire selected GPU; decimal MB"),
    "vram_process_mb": ("VRAM", "MB", "Pipeline host PID; decimal MB"),
}
HEADERS = {
    "RunConfig": ("Run ID", "Pipeline", "Field", "Value"),
    "Resources": ("Timestamp UTC", "Run ID", "Pipeline", "Interval (s)", "CPU process (%)",
                  "RAM RSS process (MB)", "GPU device (%)", "VRAM device (MB)",
                  "VRAM process (MB)", "Processed FPS", "Source FPS"),
    "Latency": ("Run ID", "Pipeline", "Stage", "Scope", "Unit", "Samples", "Mean", "p50", "p95"),
    "Comparison": ("Metric", "Unit", "Python", "DeepStream", "Absolute difference",
                   "Change vs Python", "Scope", "Status"),
}


def value(item):
    if isinstance(item, (dict, list, tuple)):
        return ", ".join(str(x) for x in item)
    return NA if item is None else item


def percentile(values, q):
    ordered = sorted(values)
    if not ordered:
        return None
    position = (len(ordered)-1)*q
    index = int(position)
    return ordered[index] + (ordered[min(index+1, len(ordered)-1)] - ordered[index])*(position-index)


def summary(run):
    config, frames, resources = run
    latencies = {}
    for stage in config.get("stage_scopes", {}):
        series = [sample["latency_ms"][stage] for sample in frames if stage in sample["latency_ms"]]
        latencies[stage] = (len(series), fmean(series) if series else None,
                            percentile(series, .5), percentile(series, .95))
    means = {}
    for key in RESOURCE_FIELDS:
        series = [sample[key] for sample in resources if sample.get(key) is not None]
        means[key] = fmean(series) if series else None
    duration = (frames[-1]["end_ns"] - frames[0]["start_ns"])/1e9 if frames else 0
    throughput = len(frames)/duration if duration > 0 else None
    return latencies, means, throughput


def comparable(python, deepstream):
    a, left, _ = python
    b, right, _ = deepstream
    if a.get("status") != "ok" or b.get("status") != "ok":
        return "Backend missing or failed"
    keys = ("clip_sha256", "model_sha256", "width", "height", "batch", "confidence",
            "classes", "pacing", "output", "warmup_frames", "drop_policy")
    if any(a.get(key) != b.get(key) for key in keys):
        return "Run settings differ"
    if not left or len(left) != len(right) or any(
        x["frame"] != y["frame"] for x, y in zip(left, right)
    ):
        return "Measured frame sequences differ"
    if a.get("requested_frames") != len(left) or b.get("requested_frames") != len(right):
        return "Requested frame count was not reached"
    if any(x.get("pts_s") is None for x in (*left, *right)):
        return "Source timestamps unavailable"
    fps = a.get("source_fps") or 25
    tolerance = min(.015, .25/fps)
    first_a, first_b = left[0]["pts_s"], right[0]["pts_s"]
    if abs(first_a-first_b) > tolerance or any(
        abs((x["pts_s"]-first_a)-(y["pts_s"]-first_b)) > tolerance for x, y in zip(left, right)
    ):
        return "Source timestamps differ"
    return None


def comparison_rows(python, deepstream, p, d):
    failure = comparable(python, deepstream)
    p_latency, p_resources, p_fps = p
    d_latency, d_resources, d_fps = d
    for field, (label, unit, scope) in RESOURCE_FIELDS.items():
        yield label, unit, p_resources[field], d_resources[field], scope, failure
    yield "Processed FPS", "frames/s", p_fps, d_fps, \
        "Measured frames / time from first release to last result, includes source pacing when enabled", failure
    yield "Source FPS", "frames/s", python[0].get("source_fps"), deepstream[0].get("source_fps"), \
        "Source stream metadata; distinct from throughput", failure
    latency_groups = (
        ("decoded_to_overlay", "Released decoded frame → rendered overlay; sink excluded", True),
        ("detection_group", "Backend-native frame → detection results; individual GPU/transfer work differs", True),
        ("tracking", "Detection results → detector-to-track associations", True),
        ("inference", "Python ORT host output. DeepStream groups these operations in nvinfer", False),
        ("read_decode", "PyAV input wait + decode. DeepStream has asynchronous source/decode", False),
        ("preprocess", "Python preprocessing. DeepStream includes preprocessing in nvinfer", False),
        ("postprocess", "Python postprocessing. DeepStream includes parser in nvinfer", False),
        ("draw", "Python BGR overlay. DeepStream OSD has different conversion boundaries", False),
    )
    for stage, scope, match in latency_groups:
        empty = (0, None, None, None)
        for index, stat in enumerate(("mean", "p50", "p95"), 1):
            yield (f"{stage} {stat}", "ms", p_latency.get(stage, empty)[index],
                   d_latency.get(stage, empty)[index], scope,
                   failure if match else "Different measurement boundaries")


def write_workbook(output, python, deepstream):
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix="." + output.stem + "-", suffix=".xlsx",
                            dir=output.parent, delete=False) as staging:
        temp = Path(staging.name)
    try:
        with xlsxwriter.Workbook(temp, {"strings_to_urls": False, "strings_to_formulas": False,
                                        "remove_timezone": True, "default_date_format": "yyyy-mm-dd hh:mm:ss.000"}) as book:
            header = book.add_format({"bold": True, "bg_color": "#17365D", "font_color": "#FFFFFF"})
            number = book.add_format({"num_format": "0.000"})
            percentage = book.add_format({"num_format": "0.00%"})
            sheets = {}
            counts = {}
            for name, labels in HEADERS.items():
                sheet = book.add_worksheet(name)
                sheet.freeze_panes(1, 0)
                sheet.write_row(0, 0, labels, header)
                sheet.set_column(0, len(labels)-1, 23)
                sheets[name] = sheet
                counts[name] = 1
            sheets["Latency"].set_column(3, 3, 78)
            sheets["RunConfig"].set_column(3, 3, 76)
            sheets["Comparison"].set_column(6, 7, 68)

            def add(name, data):
                index = counts[name]
                sheets[name].write_row(index, 0, [value(x) for x in data])
                counts[name] += 1
                return index

            summaries = []
            for run in (python, deepstream):
                config, frames, resources = run
                stages, averages, fps = summary(run)
                summaries.append((stages, averages, fps))
                prefix = (config["run_id"], config["pipeline"])
                for key, item in config.items():
                    if key != "stage_scopes":
                        add("RunConfig", (*prefix, key, item))
                add("RunConfig", (*prefix, "steady_fps", fps))
                add("RunConfig", (*prefix, "resource_samples", len(resources)))
                for sample in resources:
                    timestamp = datetime.fromtimestamp(sample["timestamp_unix_s"], timezone.utc)
                    add("Resources", (timestamp, *prefix, sample["elapsed_s"],
                                      *(sample.get(key) for key in RESOURCE_FIELDS),
                                      sample.get("fps"), sample.get("source_fps")))
                for stage, result in stages.items():
                    add("Latency", (*prefix, stage, config["stage_scopes"][stage], "ms", *result))

            for metric, unit, left, right, scope, reason in comparison_rows(python, deepstream, *summaries):
                status = reason or ("OK" if left is not None and right is not None else "Missing measurement")
                index = add("Comparison", (metric, unit, left, right, NA, NA, scope, status))
                if status == "OK":
                    row = index+1
                    sheet = sheets["Comparison"]
                    sheet.write_formula(index, 4, f'=ABS(D{row}-C{row})', number, abs(right-left))
                    sheet.write_formula(index, 5, f'=IF(C{row}=0,"N/A",(D{row}-C{row})/C{row})',
                                        percentage, (right-left)/left if left else NA)

            for name, sheet in sheets.items():
                sheet.autofilter(0, 0, max(1, counts[name]-1), len(HEADERS[name])-1)
        verify_workbook(temp, (python, deepstream))
        os.link(temp, output)
    finally:
        temp.unlink(missing_ok=True)


def verify_workbook(path, runs):
    # File handles also allow validation of the temporary workbook before publication.
    with path.open("rb") as formulas_fp, path.open("rb") as values_fp:
        formulas = openpyxl.load_workbook(formulas_fp, read_only=True)
        values = openpyxl.load_workbook(values_fp, read_only=True, data_only=True)
        try:
            if formulas.sheetnames != list(HEADERS):
                raise ValueError("Unexpected workbook sheets")
            for name, labels in HEADERS.items():
                header, *rows = list(values[name].values)
                if header != labels or any(
                    isinstance(cell, str) and ("rtsp://" in cell.lower() or "rtsps://" in cell.lower())
                    for row in rows for cell in row
                ):
                    raise ValueError(f"Unexpected headers or source credentials in {name}")
            recorded = {(r[0], r[2]): r[3:] for r in list(values["Latency"].values)[1:]}
            for run in runs:
                stages, _, _ = summary(run)
                for stage, result in stages.items():
                    stored = recorded[(run[0]["run_id"], stage)]
                    if stored[:3] != (run[0]["stage_scopes"][stage], "ms", result[0]):
                        raise ValueError("Latency scope, unit, or sample count differs from trace")
                    for actual, expected in zip(stored[3:], result[1:]):
                        if ((expected is None and actual != NA) or
                                (expected is not None and not math.isclose(actual, expected, abs_tol=1e-9))):
                            raise ValueError("Latency statistics differ from trace")
            if values["Resources"].max_row != 1 + sum(len(run[2]) for run in runs):
                raise ValueError("Resource sample count differs from trace")
            for f, v in zip(list(formulas["Comparison"].values)[1:],
                            list(values["Comparison"].values)[1:]):
                _, _, left, right, absolute, relative, _, status = v
                if status == "OK":
                    if not f[4].startswith("=ABS(") or not f[5].startswith("=IF("):
                        raise ValueError("Comparison formulas are missing")
                    if not math.isclose(absolute, abs(right-left), abs_tol=1e-9):
                        raise ValueError("Absolute difference formula differs")
                    expected = (right-left)/left if left else NA
                    if (relative != expected if expected == NA else
                            not math.isclose(relative, expected, abs_tol=1e-9)):
                        raise ValueError("Relative difference formula differs")
                elif (absolute, relative) != (NA, NA):
                    raise ValueError("Incomparable metrics contain differences")
        finally:
            formulas.close()
            values.close()
