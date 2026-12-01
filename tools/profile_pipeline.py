import argparse
import contextlib
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.configs.settings import Settings
from src.inference.inference_factory import InferenceFactory
from src.visualization.drawer import Drawer


def parse_args():
    parser = argparse.ArgumentParser(
        description="Profile OpenVINO CPU inference using a local video."
    )
    parser.add_argument(
        "--video",
        required=True,
        help="Local video path used for frame acquisition and processing."
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=100,
        help="Warm-up frames excluded from measurements (default: 100)."
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=300,
        help="Measured frames (default: 300)."
    )
    parser.add_argument(
        "--show-tracker-logs",
        action="store_true",
        help="Show the tracker's per-frame diagnostic output."
    )
    args = parser.parse_args()
    if args.warmup < 0:
        parser.error("--warmup must be zero or greater")
    if args.iterations < 1:
        parser.error("--iterations must be greater than zero")
    return args


def read_next_frame(capture):
    ok, frame = capture.read()
    if not ok:
        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = capture.read()
    if not ok or frame is None:
        raise RuntimeError("Could not read a frame from the profiling video")
    return frame


def summarize(values):
    samples = np.asarray(values, dtype=np.float64)
    average = float(np.mean(samples))
    return {
        "average": average,
        "median": float(np.median(samples)),
        "p95": float(np.percentile(samples, 95)),
        "minimum": float(np.min(samples)),
        "maximum": float(np.max(samples)),
        "fps": 1000.0 / average if average else float("inf")
    }


def profile_frame(capture, backend, drawer, timings, tracker_output):
    total_start = time.perf_counter()
    start = time.perf_counter()
    frame = read_next_frame(capture)
    if timings is not None:
        timings["Frame acquisition"].append(
            (time.perf_counter() - start) * 1000
        )

    with contextlib.redirect_stdout(tracker_output):
        detections, stage_timings = backend.predict_profiled(frame)
    if timings is not None:
        for name, elapsed_ms in stage_timings.items():
            timings[name].append(elapsed_ms)

    start = time.perf_counter()
    drawer.draw(frame.copy(), detections)
    if timings is not None:
        timings["Visualization"].append(
            (time.perf_counter() - start) * 1000
        )
        timings["Total pipeline"].append(
            (time.perf_counter() - total_start) * 1000
        )


def main():
    args = parse_args()
    video_path = Path(args.video)
    if not video_path.is_absolute():
        video_path = PROJECT_ROOT / video_path
    if not video_path.is_file():
        raise FileNotFoundError(video_path)

    settings = Settings()
    if settings.backend != "openvino":
        raise ValueError(
            "Profiling requires INFERENCE_BACKEND=openvino"
        )

    backend = InferenceFactory.create(settings)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open profiling video: {video_path}")

    drawer = Drawer(
        settings.tracking_trail_enabled,
        settings.tracking_trail_length,
        settings.tracking_trail_thickness,
        max_points_per_track=settings.tracking_trail_max_points,
        min_point_distance=settings.tracking_trail_min_point_distance,
        adaptive_sampling=settings.tracking_trail_adaptive_sampling,
        max_sampling_distance=settings.tracking_trail_max_sampling_distance,
        screen_margin=settings.tracking_trail_screen_margin,
        outside_confirm_frames=settings.tracking_trail_outside_confirm_frames,
        lost_retention_frames=settings.tracking_trail_lost_retention_frames,
        class_change_confirm_frames=(
            settings.tracking_trail_class_change_confirm_frames
        ),
        allow_class_change=settings.tracking_trail_allow_class_change
    )
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        capture.release()
        raise RuntimeError(f"Video contains no frames: {video_path}")

    tracker_output = (
        sys.stdout
        if args.show_tracker_logs
        else open(os.devnull, "w")
    )
    timings = {
        "Frame acquisition": [],
        "preprocessing": [],
        "OpenVINO inference": [],
        "YOLO postprocessing": [],
        "tracking": [],
        "Visualization": [],
        "Total pipeline": []
    }

    try:
        for _ in range(args.warmup):
            profile_frame(capture, backend, drawer, None, tracker_output)
        for _ in range(args.iterations):
            profile_frame(
                capture,
                backend,
                drawer,
                timings,
                tracker_output
            )
    finally:
        capture.release()
        if tracker_output is not sys.stdout:
            tracker_output.close()

    print(
        f"\nOpenVINO CPU profile: {args.iterations} measured frames; "
        f"{args.warmup} warm-up frames excluded"
    )
    print(
        f"Model: {settings.model_path}; "
        f"shape: {list(backend.compiled_model.input(0).shape)}; "
        f"threads: {settings.cpu_threads}; "
        f"tracking: {'enabled' if backend.tracker is not None else 'disabled'}"
    )
    print(f"OpenVINO configuration: {backend.openvino_config}")
    print(
        f"Source: {video_path} ({frame_count} frames; video loops as needed)"
    )
    if not args.show_tracker_logs:
        print("Tracker diagnostic stdout suppressed during profiling.")
    print(
        "\nStage                     Average    Median      P95      Min"
        "      Max      FPS"
    )
    print("-" * 76)
    for name, values in timings.items():
        stats = summarize(values)
        print(
            f"{name:24s} {stats['average']:8.2f} "
            f"{stats['median']:8.2f} {stats['p95']:8.2f} "
            f"{stats['minimum']:8.2f} {stats['maximum']:8.2f} "
            f"{stats['fps']:8.2f}"
        )
    print(
        "\nSteady-state excludes backend creation, model loading, "
        "compilation, and warm-up."
    )


if __name__ == "__main__":
    main()
