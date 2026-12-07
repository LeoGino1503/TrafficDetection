import json
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock, Thread

import cv2
import numpy as np


@dataclass
class EvidenceFrame:
    source_id: int
    frame_number: int
    pts: int
    frame: np.ndarray
    rois: dict = field(default_factory=dict)
    inference: dict = field(default_factory=dict)
    tracking: dict | None = None
    output: np.ndarray | None = None
    display_dropped: bool = False

    def add_roi(self, prepared, crop, letterbox):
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
        self.rois[roi_id]["info"].update(
            backend_predictions=predictions,
            detections_before_cross_roi_nms=detections,
        )


class EvidenceRecorder:
    """Save the first second of timestamped DeepStream input per process."""

    WINDOW_NS = 1_000_000_000

    def __init__(self, directory, mode, display_fps):
        self.directory = Path(directory) / mode
        self.mode = mode
        self.display_fps = display_fps
        self.lock = Lock()
        self.start_pts = None
        self.frames = {}
        self.frames_by_pts = {}
        self.writer = None

    def new_frame(self, source_id, frame_number, pts, frame):
        with self.lock:
            if self.writer is not None:
                return None
            if self.start_pts is None:
                self.start_pts = pts

            elapsed = pts - self.start_pts
            if elapsed < 0 or elapsed >= self.WINDOW_NS:
                self._start_writer(complete=elapsed >= self.WINDOW_NS)
                return None

            sample = EvidenceFrame(source_id, frame_number, pts, frame)
            self.frames[(source_id, frame_number)] = sample
            self.frames_by_pts[pts] = sample
            return sample

    def record_inference(self, sample, result, extraction_ms, metadata_ms, attached_count):
        sample.inference = {
            "extraction_ms": extraction_ms,
            "metadata_ms": metadata_ms,
            "attached_count": attached_count,
            **result,
        }

    def record_tracking(self, source_id, frame_number, object_metadata, tracking_ms):
        with self.lock:
            sample = self.frames.get((source_id, frame_number))
            if sample is not None:
                sample.tracking = {"tracking_ms": tracking_ms, "objects": object_metadata()}

    def record_display_drop(self, pts):
        with self.lock:
            sample = self.frames_by_pts.get(pts)
            if sample is not None:
                sample.display_dropped = True

    def record_output(self, pts, frame):
        with self.lock:
            sample = self.frames_by_pts.get(pts)
            if sample is not None:
                sample.output = frame

    def _start_writer(self, complete):
        samples = list(self.frames.values())
        self.frames.clear()
        self.frames_by_pts.clear()
        self.writer = Thread(
            target=self._write, args=(samples, complete), name="deepstream-evidence"
        )
        self.writer.start()

    def close(self):
        with self.lock:
            if self.writer is None and self.frames:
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

        metrics = sample.inference.get("roi_metrics", [])
        batches = []
        index = 0
        while index < len(metrics):
            batch_size = metrics[index]["batch_size"]
            batches.append([item["roi_id"] for item in metrics[index:index + batch_size]])
            index += batch_size

        if batches:
            self._image(directory / "04-detections.jpg",
                        self._boxes(sample.frame, sample.inference["detections"]))
        if sample.tracking is not None:
            self._image(directory / "05-tracking.jpg",
                        self._boxes(sample.frame, sample.tracking["objects"]))

        output_size = None
        if sample.output is not None:
            self._image(directory / "06-output.jpg", sample.output)
            output_size = [sample.output.shape[1], sample.output.shape[0]]

        inference_status = "ran" if batches else "no_roi_due" if sample.inference else "not_reached"
        display_status = (
            "output" if sample.output is not None
            else "fps_limit_drop" if sample.display_dropped
            else "not_reached"
        )
        return {
            "directory": directory.name,
            "source_id": sample.source_id,
            "frame_number": sample.frame_number,
            "buffer_pts_ns": sample.pts,
            "offset_ms": (sample.pts - self.start_pts) / 1_000_000,
            "input_size": [width, height],
            "output_size": output_size,
            "inference_status": inference_status,
            "display_status": display_status,
            "rois": roi_info,
            "inference_batches": batches,
            "inference": sample.inference,
            "tracking": sample.tracking,
        }

    def _write(self, samples, complete):
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
            with tempfile.TemporaryDirectory(prefix=".evd-", dir=self.directory) as staging:
                directory = Path(staging)
                frames = [
                    self._write_frame(directory / f"frame-{index:04d}", sample)
                    for index, sample in enumerate(samples, start=1)
                ]
                manifest = {
                    "mode": self.mode,
                    "display_fps": self.display_fps,
                    "window_duration_ms": self.WINDOW_NS // 1_000_000,
                    "window_complete": complete,
                    "window_start_pts_ns": self.start_pts,
                    "input_frame_count": len(frames),
                    "inference_frame_count": sum(f["inference_status"] == "ran" for f in frames),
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
            print(f"[EVIDENCE] Saved {len(frames)} input frames to {final_path}", flush=True)
        except (OSError, ValueError, cv2.error) as error:
            print(f"[EVIDENCE ERROR] {error}", flush=True)
