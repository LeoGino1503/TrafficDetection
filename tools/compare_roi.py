"""Compare full-frame and cropped detection on identical local-video frames."""

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.configs.settings import Settings
from src.inference.inference_factory import InferenceFactory
from src.inference.roi import InferenceROI
from src.visualization.drawer import Drawer


def project_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args():
    parser = argparse.ArgumentParser(
        description="A/B full-frame vs road ROI using the same model and frames."
    )
    parser.add_argument("video", type=project_path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--roi", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"))
    selection.add_argument("--select-roi", action="store_true", help="Select the road on the first frame with the mouse")
    parser.add_argument("--backend", choices=("onnx", "openvino", "tensorrt"))
    parser.add_argument("--model", type=project_path, help="Override MODEL_FOLDER/MODEL_NAME")
    parser.add_argument("--imgsz", type=int, help="Only affects dynamic model axes or supported TensorRT inputs")
    parser.add_argument("--max-frames", type=int, default=150, help="Maximum compared frame pairs")
    parser.add_argument("--stride", type=int, default=1, help="Compare every Nth source frame")
    parser.add_argument("--warmup", type=int, default=3, help="Unmeasured warmup pairs")
    parser.add_argument("--classes", nargs="+", type=int, default=[2, 3, 5, 7], help="COCO classes to compare (default: car motorcycle bus truck)")
    parser.add_argument("--output", type=project_path, help="New output directory; default: data/roi_ab/TIMESTAMP")
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error(f"Video not found: {args.video}")
    if args.max_frames < 1 or args.stride < 1 or args.warmup < 0:
        parser.error("--max-frames and --stride must be positive; --warmup cannot be negative")
    if args.imgsz is not None and args.imgsz < 1:
        parser.error("--imgsz must be positive")
    if any(class_id < 0 for class_id in args.classes):
        parser.error("--classes cannot contain negative IDs")
    return args


def select_roi(frame):
    # Limit the selector to a comfortable window without changing source bounds.
    height, width = frame.shape[:2]
    scale = min(1.0, 1200 / width, 800 / height)
    preview = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))))
    title = "Select the whole visible road - Enter to accept, Esc to cancel"
    try:
        x, y, w, h = cv2.selectROI(title, preview, showCrosshair=True, fromCenter=False)
    finally:
        cv2.destroyAllWindows()
    if w == 0 or h == 0:
        raise ValueError("ROI selection cancelled")
    ph, pw = preview.shape[:2]
    return (x / pw, y / ph, (x + w) / pw, (y + h) / ph)


def compare_frame(backend, frame, roi, frame_index):
    """Reuse a stateless detector and alternate order to reduce warm-cache bias."""
    original_roi = backend.roi
    modes = (("full", InferenceROI()), ("crop", roi))
    if frame_index % 2:
        modes = modes[::-1]
    result = {}
    try:
        for name, region in modes:
            backend.roi = region
            start = time.perf_counter()
            detections = backend.predict(frame)
            result[name] = {
                "detections": detections,
                "milliseconds": (time.perf_counter() - start) * 1000,
            }
    finally:
        backend.roi = original_roi
    return result


def detections_in_roi(detections, bounds, classes):
    x1, y1, x2, y2 = bounds
    return [
        detection for detection in detections
        if int(detection[5]) in classes
        and x1 <= (detection[0] + detection[2]) / 2 < x2
        and y1 <= (detection[1] + detection[3]) / 2 < y2
    ]


def comparison_image(frame, pair, bounds, classes):
    tiles = []
    drawer = Drawer(trail_enabled=False)
    width = 960
    height = max(2, round(frame.shape[0] * width / frame.shape[1] / 2) * 2)
    x1, y1, x2, y2 = bounds
    for name in ("full", "crop"):
        detections = pair[name]["detections"]
        visible = [d for d in detections if int(d[5]) in classes]
        annotated = drawer.draw(frame.copy(), visible)
        cv2.rectangle(annotated, (x1, y1), (x2 - 1, y2 - 1), (0, 255, 255), 2)
        tile = np.zeros((height + 48, width, 3), dtype=np.uint8)
        tile[48:] = cv2.resize(annotated, (width, height))
        count = len(detections_in_roi(detections, bounds, classes))
        label = f"{name.upper()} | in ROI: {count} | {pair[name]['milliseconds']:.1f} ms"
        cv2.putText(tile, label, (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    return np.hstack(tiles)


def summarize(records, name, bounds, classes):
    timings = [record[name]["milliseconds"] for record in records]
    selected = [
        detections_in_roi(record[name]["detections"], bounds, classes)
        for record in records
    ]
    observations = [detection for group in selected for detection in group]
    average_ms = float(np.mean(timings))
    return {
        "frame_pairs": len(records),
        "mean_ms": average_ms,
        "p95_ms": float(np.percentile(timings, 95)),
        "detector_fps": 1000 / average_ms if average_ms > 0 else None,
        "detections_in_roi": len(observations),
        "frames_with_detections_in_roi": sum(bool(group) for group in selected),
        "per_class_in_roi": dict(Counter(int(d[5]) for d in observations)),
        "mean_confidence_in_roi": float(np.mean([d[4] for d in observations])) if observations else None,
    }


def run(args):
    # Override only this process; source/model validation remains in Settings.
    os.environ.update({
        "MP4_ENABLED": "true", "MP4_PATH": str(args.video),
        "MP4_OUTPUT_PATH": "", "TRACKING_ENABLED": "false",
        "PYRLK": "false", "ROI_ENABLED": "false",
    })
    if args.backend:
        os.environ["INFERENCE_BACKEND"] = args.backend
    if args.model:
        os.environ["MODEL_FOLDER"] = str(args.model.parent)
        os.environ["MODEL_NAME"] = args.model.name
    if args.imgsz is not None:
        os.environ["IMGSZ"] = str(args.imgsz)
    settings = Settings()
    capture = cv2.VideoCapture(str(args.video))
    writer = None
    try:
        ok, first = capture.read()
        if not ok or first is None:
            raise RuntimeError(f"Cannot read video: {args.video}")
        box = select_roi(first) if args.select_roi else args.roi or settings.roi_box
        roi = InferenceROI(True, box)
        if roi.box == (0.0, 0.0, 1.0, 1.0):
            raise ValueError("Choose a smaller road ROI with --select-roi, --roi X1 Y1 X2 Y2, or ROI_BOX")
        bounds = roi.pixel_bounds(first.shape)
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            fps = float(settings.display_fps)
        output = args.output or PROJECT_ROOT / "data" / "roi_ab" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        # Each run owns a fresh directory to keep earlier A/B results intact.
        output.mkdir(parents=True, exist_ok=False)
        backend = InferenceFactory.create(settings)
        print(f"[A/B] ROI_BOX={','.join(f'{part:.6f}' for part in roi.box)}")
        print("[A/B] Tracking disabled; identical frames, model, CONF and IOU in both branches")
        for index in range(args.warmup):
            compare_frame(backend, first, roi, index)

        records = []
        frame_index = 0
        frame = first
        with (output / "detections.jsonl").open("w", encoding="utf-8") as details:
            while frame is not None and len(records) < args.max_frames:
                if frame_index % args.stride == 0:
                    pair = compare_frame(backend, frame, roi, len(records))
                    record = {"frame_index": frame_index, "video_seconds": frame_index / fps, **pair}
                    records.append(record)
                    details.write(json.dumps(record) + "\n")
                    canvas = comparison_image(frame, pair, bounds, set(args.classes))
                    if writer is None:
                        writer = cv2.VideoWriter(
                            str(output / "comparison.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                            fps / args.stride, (canvas.shape[1], canvas.shape[0]),
                        )
                        if not writer.isOpened():
                            raise RuntimeError("Cannot create comparison.mp4")
                    writer.write(canvas)
                    if len(records) % 10 == 0:
                        print(f"[A/B] Compared {len(records)} frame pairs")
                if len(records) >= args.max_frames:
                    break
                ok, frame = capture.read()
                if not ok:
                    frame = None
                if frame is not None and frame.shape != first.shape:
                    raise RuntimeError("Video dimensions changed; use a constant-resolution clip")
                frame_index += 1

        preprocessor = getattr(backend, "preprocessor", None)
        full_scale = crop_scale = None
        actual_input = None
        if preprocessor is not None:
            actual_input = [preprocessor.width, preprocessor.height]
            full_scale = min(preprocessor.width / first.shape[1], preprocessor.height / first.shape[0])
            crop_scale = min(preprocessor.width / (bounds[2] - bounds[0]), preprocessor.height / (bounds[3] - bounds[1]))
        summary = {
            "video": str(args.video), "model": str(settings.model_path.resolve()),
            "backend": settings.backend,
            "onnx_provider": settings.onnx_provider if settings.backend == "onnx" else None,
            "active_onnx_providers": backend.session.get_providers() if settings.backend == "onnx" else None,
            "configured_imgsz": settings.imgsz, "actual_input_width_height": actual_input,
            "source_width_height": [first.shape[1], first.shape[0]],
            "roi_box": roi.box, "roi_pixel_bounds": bounds,
            "full_resize_scale": full_scale, "crop_resize_scale": crop_scale,
            "object_pixel_scale_gain": crop_scale / full_scale if full_scale else None,
            "conf": settings.conf, "iou": settings.iou, "classes": args.classes,
            "stride": args.stride, "warmup_pairs": args.warmup, "tracking_enabled": False,
            "full": summarize(records, "full", bounds, set(args.classes)),
            "crop": summarize(records, "crop", bounds, set(args.classes)),
            "interpretation": "Counts are detection observations with box centers inside the same ROI, not unique vehicles or recall. Ground truth or manual review is needed to assess accuracy. TensorRT actual input size is not reported here.",
        }
        (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        print(f"[A/B] Results: {output}")
        return output
    finally:
        capture.release()
        if writer is not None:
            writer.release()


if __name__ == "__main__":
    try:
        run(parse_args())
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"[A/B ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
