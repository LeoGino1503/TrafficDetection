import json
import time
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock, Thread

import cv2
import numpy as np

from src.deepstream.monitoring.tracker_evidence import annotate_observations


@dataclass
class EvidenceFrame:
    source_id: int
    frame_number: int
    pts: int
    arrival_ns: int
    nvds_pts: int | None
    inter_arrival_ms: float | None
    inter_pts_ms: float | None
    phase: str
    frame: np.ndarray | None = None
    resources: dict = field(default_factory=dict)
    overhead_ms: dict = field(default_factory=dict)
    rejections: list = field(default_factory=list)
    tracker_inputs: list = field(default_factory=list)
    b_infer_done: bool | None = None
    tracker_input_count: int | None = None
    rois: dict = field(default_factory=dict)
    inference: dict = field(default_factory=dict)
    tracking: dict | None = None
    output: np.ndarray | None = None
    display_dropped: bool = False

    def add_overhead(self, operation, elapsed_ms):
        self.overhead_ms[operation] = self.overhead_ms.get(operation, 0.0) + elapsed_ms

    @contextmanager
    def measure(self, operation):
        started = time.perf_counter()
        try:
            yield
        finally:
            self.add_overhead(operation, (time.perf_counter() - started) * 1000)

    def reject(self, roi_id, stage, reason, detection):
        with self.measure("capture_rejection"):
            self.rejections.append({
                "roi_id": roi_id, "stage": stage, "reason": reason, "detection": detection,
            })

    def add_tracker_input(self, detection, rectangle):
        with self.measure("capture_tracker_input"):
            x, y, width, height = rectangle
            self.tracker_inputs.append({
                **detection, "bbox": [x, y, x + width, y + height],
            })

    def add_roi(self, prepared, crop, letterbox):
        with self.measure("capture_roi"):
            self.rois[prepared.roi["id"]] = {
                "info": {
                    "roi_id": prepared.roi["id"],
                    "points": prepared.roi["points"],
                    "crop_xywh": prepared.rectangle,
                    "letterbox_transform": prepared.transform,
                    "tensor_shape": prepared.tensor.shape,
                    "tensor_dtype": str(prepared.tensor.dtype),
                    "class_thresholds": prepared.class_thresholds,
                    "backend_confidence_threshold": prepared.min_confidence,
                },
                "crop": crop,
                "letterbox": letterbox,
            }

    def add_predictions(self, roi_id, predictions, detections):
        with self.measure("capture_predictions"):
            self.rois[roi_id]["info"].update(
                backend_predictions=predictions,
                detections_before_cross_roi_nms=detections,
            )


class EvidenceRecorder:
    """Save startup separately from one second of steady-state input."""

    WINDOW_NS = 1_000_000_000

    def __init__(self, directory, mode, display_fps, resource_snapshot=None):
        self.directory = Path(directory) / mode
        self.mode = mode
        self.display_fps = display_fps
        self.resource_snapshot = resource_snapshot
        self.lock = Lock()
        self.startup = {"start_monotonic_ns": time.monotonic_ns()}
        self.startup_frame = None
        self.first_output_ns = None
        self.engine = {}
        self.last_arrivals = {}
        self.start_pts = None
        self.frames = {}
        self.frames_by_pts = {}
        self.writer = None

    def record_engine(self, backend):
        with self.lock:
            if self.writer is not None:
                return
            self.engine = {
                "profile_batch_sizes": backend.profile_batch_sizes,
                "effective_max_batch_size": backend.max_batch_size,
            }
            self.startup["engine_initialization_ms"] = backend.initialization_ms
            self.startup["warmup"] = backend.warmup_metrics

    def new_frame(self, source_id, frame_number, pts, arrival_ns, *, nvds_pts=None):
        started = time.perf_counter()
        with self.lock:
            if self.writer is not None:
                return None
            previous_arrival, previous_pts = self.last_arrivals.get(source_id, (None, None))
            self.last_arrivals[source_id] = arrival_ns, pts
            startup = self.first_output_ns is None
            if startup and self.startup_frame is not None:
                return None
            if not startup:
                if self.start_pts is None:
                    self.start_pts = pts
                elapsed = pts - self.start_pts
                if elapsed < 0 or elapsed >= self.WINDOW_NS:
                    self._start_writer(complete=elapsed >= self.WINDOW_NS)
                    return None

            sample = EvidenceFrame(
                source_id, frame_number, pts, arrival_ns, nvds_pts,
                (arrival_ns - previous_arrival) / 1_000_000 if previous_arrival is not None else None,
                (pts - previous_pts) / 1_000_000 if previous_pts is not None else None,
                "startup" if startup else "steady_state",
            )
            if self.resource_snapshot is not None:
                sample.resources = self.resource_snapshot()
            if startup:
                self.startup_frame = sample
            else:
                self.frames[(source_id, frame_number)] = sample
            self.frames_by_pts[pts] = sample
            sample.add_overhead("reserve_frame_and_read_resource_snapshot",
                                (time.perf_counter() - started) * 1000)
            return sample

    def record_inference(self, sample, result, extraction_ms, metadata_ms, attached_count):
        with sample.measure("capture_inference"):
            sample.inference = {
                "extraction_ms": extraction_ms,
                "metadata_ms": metadata_ms,
                "attached_count": attached_count,
                **result,
            }

    def record_tracking(self, source_id, frame_number, object_metadata, tracking_ms):
        key = source_id, frame_number
        with self.lock:
            sample = self.frames.get(key)
            if sample is None and self.startup_frame is not None:
                first = self.startup_frame
                if key == (first.source_id, first.frame_number):
                    sample = first
            if sample is not None:
                with sample.measure("capture_tracker_output"):
                    sample.tracking = {"tracking_ms": tracking_ms, "objects": object_metadata()}

    def record_display_drop(self, pts):
        with self.lock:
            sample = self.frames_by_pts.get(pts)
            if sample is not None:
                with sample.measure("capture_display_decision"):
                    sample.display_dropped = True

    def record_output(self, pts, frame):
        with self.lock:
            if self.first_output_ns is None:
                self.first_output_ns = time.monotonic_ns()
                self.startup["first_output_monotonic_ns"] = self.first_output_ns
                self.startup["time_to_first_output_ms"] = (
                    self.first_output_ns - self.startup["start_monotonic_ns"]
                ) / 1_000_000
            sample = self.frames_by_pts.get(pts)
            if sample is not None:
                with sample.measure("capture_output"):
                    sample.output = frame

    def _start_writer(self, complete):
        samples = [sample for sample in self.frames.values() if sample.frame is not None]
        self.frames.clear()
        self.frames_by_pts.clear()
        self.writer = Thread(
            target=self._write, args=(samples, complete), name="deepstream-evidence"
        )
        self.writer.start()

    def close(self):
        with self.lock:
            if self.writer is None and (self.frames or self.startup_frame is not None):
                self._start_writer(complete=False)
            writer = self.writer
        if writer is not None:
            writer.join()
        else:
            print("[EVIDENCE] No timestamped input frames received", flush=True)

    @staticmethod
    def _image(path, image):
        if not cv2.imwrite(str(path), image):
            raise OSError(f"Cannot save evidence image: {path}")

    @staticmethod
    def _boxes(frame, objects):
        annotated = frame.copy()
        for obj in objects:
            x1, y1, x2, y2 = map(round, obj["bbox"])
            label = str(obj["class_id"])
            if obj.get("track_id") is not None:
                label += f" #{obj['track_id']}"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated, label, (x1, max(15, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        return annotated

    def _write_frame(self, directory, sample):
        directory.mkdir()
        self._image(directory / "01-input.jpg", sample.frame)
        height, width = sample.frame.shape[:2]

        roi_info = []
        if sample.rois:
            polygons = sample.frame.copy()
            for index, roi in enumerate(sample.rois.values(), start=1):
                info = roi["info"]
                points = np.asarray(info["points"]) * (width - 1, height - 1)
                cv2.polylines(polygons, [np.rint(points).astype(np.int32)], True, (0, 255, 255), 2)
                crop_path = f"02-roi-{index:02d}-crop.jpg"
                letterbox_path = f"03-roi-{index:02d}-letterbox.jpg"
                self._image(directory / crop_path, roi["crop"])
                self._image(directory / letterbox_path, roi["letterbox"])
                roi_info.append({**info, "crop_image": crop_path, "letterbox_image": letterbox_path})
            self._image(directory / "02-rois.jpg", polygons)

        executions = sample.inference.get("executions", [])
        if executions:
            self._image(directory / "04-detections.jpg",
                        self._boxes(sample.frame, sample.inference["detections"]))
        if sample.tracking is not None:
            self._image(directory / "05-tracking.jpg",
                        self._boxes(sample.frame, sample.tracking["objects"]))

        output_size = None
        if sample.output is not None:
            self._image(directory / "06-output.jpg", sample.output)
            output_size = [sample.output.shape[1], sample.output.shape[0]]

        inference_status = "ran" if executions else "no_roi_due" if sample.inference else "not_reached"
        display_status = (
            "output" if sample.output is not None
            else "fps_limit_drop" if sample.display_dropped
            else "not_reached"
        )
        return {
            "directory": directory.name,
            "source_id": sample.source_id,
            "frame_number": sample.frame_number,
            "phase": sample.phase,
            "buffer_pts_ns": sample.pts,
            "nvds_frame_pts_ns": sample.nvds_pts,
            "arrival_monotonic_ns": sample.arrival_ns,
            "inter_arrival_ms": sample.inter_arrival_ms,
            "inter_pts_ms": sample.inter_pts_ms,
            "offset_ms": (sample.pts - self.start_pts) / 1_000_000 if sample.phase == "steady_state" else None,
            "input_size": [width, height],
            "output_size": output_size,
            "inference_status": inference_status,
            "display_status": display_status,
            "rois": roi_info,
            "inference": sample.inference,
            "detection_rejections": sample.rejections,
            "nvdcf_input": {
                "bInferDone": sample.b_infer_done,
                "object_count": sample.tracker_input_count,
                "detections": sample.tracker_inputs,
            },
            "tracking": sample.tracking,
            "resources": sample.resources or None,
            "evd_sync_overhead_ms": sample.overhead_ms,
        }

    def _write(self, samples, complete):
        writer_started = time.perf_counter()
        writer_cpu_started = time.thread_time()
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
            with tempfile.TemporaryDirectory(prefix=".evd-", dir=self.directory) as staging:
                directory = Path(staging)
                frames = [
                    self._write_frame(directory / f"frame-{index:04d}", sample)
                    for index, sample in enumerate(samples, start=1)
                ]
                startup = self.startup.copy()
                if self.startup_frame is not None and self.startup_frame.frame is not None:
                    startup["frame"] = self._write_frame(directory / "startup-frame", self.startup_frame)
                observations = [startup["frame"], *frames] if "frame" in startup else frames
                annotate_observations(observations)
                manifest = {
                    "schema_version": 2,
                    "mode": self.mode,
                    "engine": self.engine,
                    "startup": startup,
                    "tracker_api": {
                        "lifecycle_state_available": False,
                        "association_rejection_reason_available": False,
                    },
                    "evd_writer_before_manifest_ms": {
                        "wall": (time.perf_counter() - writer_started) * 1000,
                        "cpu": (time.thread_time() - writer_cpu_started) * 1000,
                    },
                    "display_fps": self.display_fps,
                    "window_duration_ms": self.WINDOW_NS // 1_000_000,
                    "window_complete": complete,
                    "window_start_pts_ns": self.start_pts,
                    "input_frame_count": len(frames),
                    "inference_frame_count": sum(f["inference_status"] == "ran" for f in frames),
                    "tensorrt_execution_count": sum(
                        f["inference"].get("tensorrt_execution_count", 0) for f in frames
                    ),
                    "dummy_roi_count": sum(f["inference"].get("dummy_roi_count", 0) for f in frames),
                    "output_frame_count": sum(f["display_status"] == "output" for f in frames),
                    "display_dropped_frame_count": sum(
                        f["display_status"] == "fps_limit_drop" for f in frames
                    ),
                    "frames": frames,
                }
                (directory / "evidence.json").write_text(
                    json.dumps(manifest, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
                final_path = self.directory / f"{stamp}-{directory.name.removeprefix('.evd-')}"
                # TemporaryDirectory uses 0700. Published evidence must be readable on the host.
                directory.chmod(0o755)
                directory.rename(final_path)
            print(f"[EVIDENCE] Saved {len(frames)} steady-state input frames to {final_path}", flush=True)
        except (OSError, ValueError, cv2.error) as error:
            print(f"[EVIDENCE ERROR] {error}", flush=True)
