import argparse
import csv
import json
import math
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from src.configs.runtime import read_config
from src.tracking.object_tracker import ObjectTracker
from src.visualization.drawer import Drawer


TRACKER_DIR = PROJECT_ROOT / "data" / "tracking"
OUTPUT_DIR = PROJECT_ROOT / "data" / "tracker_tests"


def resolve_path(path, default_project_path=None):
    if path:
        candidate = Path(path).expanduser()
    elif default_project_path:
        candidate = Path(default_project_path)
    else:
        candidate = Path()

    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate

    return candidate.resolve()


def create_writer(output_path, width, height, fps):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        raise RuntimeError(f"Cannot create video file: {output_path}")

    return writer


def parse_tracker_names(tracker_args):
    if tracker_args:
        names = tracker_args
    else:
        names = sorted(
            path.stem
            for path in TRACKER_DIR.glob("*.yaml")
            if path.is_file()
        )

    tracker_paths = []
    for name in names:
        path = Path(name).expanduser()
        if not path.is_absolute():
            if path.suffix.lower() != ".yaml":
                path = Path(f"{path}.yaml")
            if not path.is_file():
                path = TRACKER_DIR / path.name

        if not path.is_file():
            raise FileNotFoundError(f"Tracker config not found: {name}")

        tracker_paths.append(path.resolve())

    return tracker_paths


def test_tracker(
    model,
    video_path,
    tracker_path,
    output_path,
    imgsz,
    conf,
    iou,
    device,
    preview,
    trail_length
):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        fps = 25.0

    tracker = ObjectTracker(tracker_path, device)
    writer = create_writer(output_path, width, height, fps)
    drawer = Drawer(trail_length=trail_length)
    track_lengths = defaultdict(int)
    unique_ids = set()

    start_time = time.perf_counter()
    frame_count = 0
    detection_count = 0

    print(f"[TEST] {tracker_path.stem}: started")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            predictions = model.predict(
                source=frame,
                imgsz=imgsz,
                conf=conf,
                iou=iou,
                device=device,
                verbose=False
            )
            boxes = predictions[0].boxes if predictions else None
            detections = tracker.update(boxes, frame)
            frame = drawer.draw(frame, detections)
            detection_count += len(detections)

            for detection in detections:
                if len(detection) == 7 and detection[6] is not None:
                    track_id = int(detection[6])
                    unique_ids.add(track_id)
                    track_lengths[track_id] += 1

            cv2.rectangle(frame, (0, 0), (width, 38), (0, 0, 0), -1)
            cv2.putText(
                frame,
                f"Tracker: {tracker_path.stem}",
                (10, 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 255),
                2,
                cv2.LINE_AA
            )

            writer.write(frame)

            if preview:
                cv2.imshow(
                    "Tracker test",
                    cv2.resize(frame, (1280, 720))
                )
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        writer.release()
        cap.release()
        if preview:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - start_time
    average_detections = (
        detection_count / frame_count
        if frame_count
        else 0.0
    )

    result = {
        "tracker": tracker_path.stem,
        "tracker_config": str(tracker_path),
        "output_video": str(output_path),
        "frame_count": frame_count,
        "detection_count": detection_count,
        "average_detections_per_frame": round(
            average_detections,
            3
        ),
        "unique_track_ids": len(unique_ids),
        "elapsed_seconds": round(elapsed, 3),
        "processing_fps": round(
            frame_count / elapsed,
            3
        ) if elapsed > 0 else 0.0,
        "max_track_length": (
            max(track_lengths.values())
            if track_lengths
            else 0
        )
    }

    print(
        f"[TEST] {tracker_path.stem}: "
        f"{frame_count} frames, "
        f"{len(unique_ids)} IDs, "
        f"{result['processing_fps']} FPS"
    )

    return result


def test_trackers_grid(
    model,
    video_path,
    tracker_paths,
    output_path,
    imgsz,
    conf,
    iou,
    device,
    preview,
    trail_length,
    output_fps,
    duration
):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))

    if fps <= 0:
        fps = 25.0

    max_input_frames = math.ceil(duration * fps)
    output_frame_count = max(1, round(duration * output_fps))
    sample_indices = {
        round(frame_number * fps / output_fps)
        for frame_number in range(output_frame_count)
    }

    columns = 3
    rows = 3
    tile_width = 640
    tile_height = 360
    canvas_width = columns * tile_width
    canvas_height = rows * tile_height

    trackers = {
        tracker_path.stem: ObjectTracker(tracker_path, device)
        for tracker_path in tracker_paths
    }
    drawers = {
        tracker_path.stem: Drawer(trail_length=trail_length)
        for tracker_path in tracker_paths
    }
    writer = create_writer(
        output_path,
        canvas_width,
        canvas_height,
        output_fps
    )

    frame_count = 0
    start_time = time.perf_counter()
    metrics = {
        tracker_path.stem: {
            "frame_count": 0,
            "detection_count": 0,
            "unique_track_ids": set(),
            "track_lengths": defaultdict(int),
            "class_counts": Counter()
        }
        for tracker_path in tracker_paths
    }

    try:
        for frame_index in range(max_input_frames):
            ret, source_frame = cap.read()
            if not ret or source_frame is None:
                break

            predictions = model.predict(
                source=source_frame,
                imgsz=imgsz,
                conf=conf,
                iou=iou,
                device=device,
                verbose=False
            )
            boxes = predictions[0].boxes if predictions else None
            is_output_frame = frame_index in sample_indices

            if is_output_frame:
                canvas = np.zeros(
                    (canvas_height, canvas_width, 3),
                    dtype=np.uint8
                )

            for index, tracker_path in enumerate(tracker_paths):
                tracker_metrics = metrics[tracker_path.stem]
                detections = trackers[tracker_path.stem].update(
                    boxes,
                    source_frame
                )
                frame = drawers[tracker_path.stem].draw(
                    source_frame.copy(),
                    detections
                )

                for detection in detections:
                    if len(detection) == 7 and detection[6] is not None:
                        track_id = int(detection[6])
                        tracker_metrics["unique_track_ids"].add(track_id)
                        tracker_metrics["track_lengths"][track_id] += 1

                if not is_output_frame:
                    continue

                class_counts = Counter(
                    int(detection[5])
                    for detection in detections
                )
                tracker_metrics["frame_count"] += 1
                tracker_metrics["detection_count"] += len(detections)
                tracker_metrics["class_counts"].update(class_counts)

                tile = cv2.resize(
                    frame,
                    (tile_width, tile_height),
                    interpolation=cv2.INTER_LINEAR
                )
                footer_height = 66
                footer_top = tile_height - footer_height
                cv2.rectangle(
                    tile,
                    (0, footer_top),
                    (tile_width, tile_height),
                    (0, 0, 0),
                    -1
                )
                cv2.putText(
                    tile,
                    tracker_path.stem,
                    (12, footer_top + 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA
                )
                if class_counts:
                    class_names = []
                    for class_id, count in sorted(class_counts.items()):
                        names = model.names
                        class_name = (
                            names.get(class_id, str(class_id))
                            if isinstance(names, dict)
                            else names[class_id]
                        )
                        class_names.append(f"{class_name}: {count}")
                    counts_label = "Objects: " + " | ".join(class_names)
                else:
                    counts_label = "Objects: 0"

                count_font_scale = min(
                    0.52,
                    600 / max(1, len(counts_label) * 11)
                )
                cv2.putText(
                    tile,
                    counts_label,
                    (12, footer_top + 53),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    count_font_scale,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA
                )

                row = index // columns
                column = index % columns
                y = row * tile_height
                x = column * tile_width
                canvas[
                    y:y + tile_height,
                    x:x + tile_width
                ] = tile

            if not is_output_frame:
                continue

            writer.write(canvas)
            frame_count += 1

            if preview:
                cv2.imshow("Tracker grid", canvas)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        writer.release()
        cap.release()
        if preview:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - start_time
    results = []

    for tracker_path in tracker_paths:
        tracker_metrics = metrics[tracker_path.stem]
        processed_frames = tracker_metrics["frame_count"]
        detection_count = tracker_metrics["detection_count"]

        results.append({
            "tracker": tracker_path.stem,
            "tracker_config": str(tracker_path),
            "output_video": str(output_path),
            "layout": f"{rows}x{columns}",
            "output_fps": output_fps,
            "duration_seconds": frame_count / output_fps,
            "frame_count": processed_frames,
            "detection_count": detection_count,
            "class_counts": dict(
                tracker_metrics["class_counts"]
            ),
            "average_detections_per_frame": round(
                detection_count / processed_frames,
                3
            ) if processed_frames else 0.0,
            "unique_track_ids": len(
                tracker_metrics["unique_track_ids"]
            ),
            "elapsed_seconds": round(elapsed, 3),
            "processing_fps": round(
                processed_frames / elapsed,
                3
            ) if elapsed > 0 else 0.0,
            "max_track_length": (
                max(tracker_metrics["track_lengths"].values())
                if tracker_metrics["track_lengths"]
                else 0
            )
        })

    print(
        f"[GRID] Saved {frame_count} frames "
        f"to {output_path}"
    )

    return results


def write_summary(results, output_dir):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = output_dir / f"summary_{timestamp}.json"
    csv_path = output_dir / f"summary_{timestamp}.csv"

    json_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    if results:
        with csv_path.open("w", newline="", encoding="utf-8") as file:
            fieldnames = []
            for result in results:
                for key in result:
                    if key not in fieldnames:
                        fieldnames.append(key)

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames,
                extrasaction="ignore"
            )
            writer.writeheader()
            writer.writerows(results)

    return json_path, csv_path


def main():
    config = read_config()

    parser = argparse.ArgumentParser(
        description="Test Ultralytics trackers on a video"
    )
    parser.add_argument(
        "video",
        nargs="?",
        type=Path,
        default=(
            PROJECT_ROOT
            / "data"
            / "video"
            / "rtsp_20261127_133309.mp4"
        ),
        help="Input video path"
    )
    parser.add_argument(
        "--tracker",
        action="append",
        dest="trackers",
        help="Tracker YAML name or path; repeat to test multiple trackers"
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="YOLO model; defaults to MODEL_FOLDER/MODEL_NAME from .env"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory (default: data/tracker_tests)"
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=int(config.get("detection", "image-size", fallback="640"))
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=float(config.get("detection", "confidence", fallback="0.35"))
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=float(config.get("detection", "iou", fallback="0.45"))
    )
    parser.add_argument(
        "--trail-length",
        type=int,
        default=30,
        help="Number of center points in each visual trail"
    )
    parser.add_argument(
        "--grid-fps",
        type=float,
        default=5.0,
        help="Playback frame rate for the combined grid video (default: 5)"
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=5.0,
        help="Duration of the combined grid video in seconds (default: 5)"
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Show results while processing; press q to stop"
    )
    parser.add_argument(
        "--separate",
        action="store_true",
        help="Write one output video per tracker instead of a combined grid"
    )

    args = parser.parse_args()

    if args.imgsz <= 0:
        parser.error("--imgsz must be greater than 0")
    if not 0 < args.conf <= 1:
        parser.error("--conf must be between 0 and 1")
    if not 0 < args.iou <= 1:
        parser.error("--iou must be between 0 and 1")
    if args.trail_length <= 0:
        parser.error("--trail-length must be greater than 0")
    if args.grid_fps <= 0:
        parser.error("--grid-fps must be greater than 0")
    if args.duration <= 0:
        parser.error("--duration must be greater than 0")

    video_path = resolve_path(args.video)
    if not video_path.is_file():
        parser.error(f"Video not found: {video_path}")

    if args.model:
        model_path = resolve_path(args.model)
    else:
        model_folder = config.get("model", "folder", fallback="models")
        model_name = config.get("model", "name", fallback="yolo26m.engine")
        model_path = resolve_path(
            Path(model_folder) / model_name
        )

    if not model_path.is_file():
        parser.error(f"Model not found: {model_path}")

    output_dir = (
        resolve_path(args.output)
        if args.output
        else OUTPUT_DIR
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    tracker_paths = parse_tracker_names(args.trackers)
    if len(tracker_paths) > 9:
        parser.error("3x3 grid supports a maximum of 9 trackers")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    print(f"[TEST] Video: {video_path}")
    print(f"[TEST] Model: {model_path}")
    print(f"[TEST] Device: {device}")
    print(f"[TEST] Trackers: {[path.stem for path in tracker_paths]}")

    model = YOLO(str(model_path), task="detect")
    results = []

    if not args.separate:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = output_dir / (
            f"{video_path.stem}_7_trackers_{timestamp}.mp4"
        )

        try:
            results = test_trackers_grid(
                model=model,
                video_path=video_path,
                tracker_paths=tracker_paths,
                output_path=output_path,
                imgsz=args.imgsz,
                conf=args.conf,
                iou=args.iou,
                device=device,
                preview=args.preview,
                trail_length=args.trail_length,
                output_fps=args.grid_fps,
                duration=args.duration
            )
        except Exception as exc:
            error = str(exc)
            print(f"[GRID ERROR]: {error}")
            for tracker_path in tracker_paths:
                results.append({
                    "tracker": tracker_path.stem,
                    "tracker_config": str(tracker_path),
                    "output_video": "",
                    "layout": "3x3",
                    "frame_count": 0,
                    "detection_count": 0,
                    "average_detections_per_frame": 0.0,
                    "unique_track_ids": 0,
                    "elapsed_seconds": 0.0,
                    "processing_fps": 0.0,
                    "max_track_length": 0,
                    "error": error
                })
    else:
        for tracker_path in tracker_paths:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = output_dir / (
                f"{video_path.stem}_{tracker_path.stem}_{timestamp}.mp4"
            )

            try:
                result = test_tracker(
                    model=model,
                    video_path=video_path,
                    tracker_path=tracker_path,
                    output_path=output_path,
                    imgsz=args.imgsz,
                    conf=args.conf,
                    iou=args.iou,
                    device=device,
                    preview=args.preview,
                    trail_length=args.trail_length
                )
            except Exception as exc:
                error = str(exc)
                print(f"[TEST ERROR] {tracker_path.stem}: {error}")
                results.append({
                    "tracker": tracker_path.stem,
                    "tracker_config": str(tracker_path),
                    "output_video": "",
                    "frame_count": 0,
                    "detection_count": 0,
                    "average_detections_per_frame": 0.0,
                    "unique_track_ids": 0,
                    "elapsed_seconds": 0.0,
                    "processing_fps": 0.0,
                    "max_track_length": 0,
                    "error": error
                })
                continue

            results.append(result)

    json_path, csv_path = write_summary(results, output_dir)
    print(f"[TEST] Summary JSON: {json_path}")
    print(f"[TEST] Summary CSV: {csv_path}")


if __name__ == "__main__":
    main()
