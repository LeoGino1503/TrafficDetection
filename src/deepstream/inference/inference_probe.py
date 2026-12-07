import time
import traceback

from collections import defaultdict, deque
from threading import RLock

import cv2
import numpy as np
import pyds

import gi

gi.require_version("Gst", "1.0")

from gi.repository import Gst

from src.deepstream.inference.metadata_adapter import UNTRACKED_OBJECT_ID
from src.deepstream.inference.sequential_inference import TRAFFIC_LIGHT_CLASS_ID

class InferenceProbe:

    def __init__(
        self,
        roi_inference,
        metadata_adapter,
        log_interval=5.0,
        metrics_window=10.0,
        metrics_store=None,
        evidence=None
    ):

        self.roi_inference = roi_inference

        self.metadata_adapter = metadata_adapter

        self.log_interval = log_interval

        self.metrics_window = metrics_window

        self.metrics_store = metrics_store
        self.evidence = evidence

        self.lock = RLock()

        self.enabled = True

        self.frame_counts = defaultdict(int)

        self.inference_counts = defaultdict(int)

        self.roi_timestamps = defaultdict(deque)

        self.camera_timestamps = defaultdict(deque)

        self.camera_metrics = {}

        self.roi_metrics = {}

        self.last_log_time = {}

        self.error_count = 0

        self.probe_id = None

        self.probe_pad = None

        self.detect_timestamps = defaultdict(deque)

        self.detect_fps_window = 5.0
        self.traffic_light_diagnostic_frames = {}
        self.detect_only_by_roi = {}
        self.held_boxes_by_class = {}
        self.display_detection_frames = {}

    def queue_display_detections(self, source_id, frame_number, result, width, height):
        config = self.roi_inference.roi_manager.get_scheduler_config()
        enabled_rois = {
            roi["id"]: roi for roi in config["rois"] if roi.get("enabled", True)
        } if source_id == config["source_id"] else {}
        detect_only_ids = {
            roi_id for roi_id, roi in enabled_rois.items()
            if not roi.get("tracking", True)
        }
        hold_seconds = {
            (roi_id, int(class_id)): seconds
            for roi_id, roi in enabled_rois.items()
            if roi.get("tracking", True)
            for class_id, seconds in roi.get("bbox_hold_seconds", {}).items()
            if seconds > 0
        }
        detector_display_contours = defaultdict(list)
        for roi_id, class_id in hold_seconds:
            detector_display_contours[class_id].append(
                np.asarray(enabled_rois[roi_id]["points"], dtype=np.float32)
            )
        now = time.monotonic()

        with self.lock:
            for key in list(self.detect_only_by_roi):
                if key[0] == source_id and key[1] not in detect_only_ids:
                    del self.detect_only_by_roi[key]

            for roi_metrics in result["roi_metrics"]:
                roi_id = roi_metrics["roi_id"]
                key = (source_id, roi_id)
                if roi_id in detect_only_ids:
                    self.detect_only_by_roi[key] = [
                        detection
                        for detection in result["detections"]
                        if detection["roi_id"] == roi_id
                    ]

            held_updates = defaultdict(list)
            for detection in result["detections"]:
                roi_class = detection["roi_id"], detection["class_id"]
                if roi_class in hold_seconds:
                    held_updates[roi_class].append({
                        **detection,
                        "use_tracking_style": True,
                        "display_hold_seconds": hold_seconds[roi_class],
                    })
            for (roi_id, class_id), boxes in held_updates.items():
                key = (source_id, roi_id, class_id)
                _, previous = self.held_boxes_by_class.get(key, (None, []))
                self.match_display_tracks(boxes, [
                    (box["class_id"], box["bbox"], box["display_track"])
                    for box in previous
                    if "display_track" in box
                    and now - box["display_track"][1] < hold_seconds[roi_id, class_id]
                ])
                self.held_boxes_by_class[key] = now, boxes

            held_boxes = []
            for key, (detected_at, boxes) in list(self.held_boxes_by_class.items()):
                camera_id, roi_id, class_id = key
                if camera_id != source_id:
                    continue
                if now - detected_at >= hold_seconds.get((roi_id, class_id), 0):
                    del self.held_boxes_by_class[key]
                else:
                    held_boxes.extend(boxes)

            detections = [
                detection
                for (camera_id, _), boxes in self.detect_only_by_roi.items()
                if camera_id == source_id
                for detection in boxes
            ]
            if detections or detector_display_contours:
                # Bound pending snapshots if a downstream element drops frames.
                if len(self.display_detection_frames) >= 128:
                    self.display_detection_frames.pop(next(iter(self.display_detection_frames)))
                self.display_detection_frames[source_id, frame_number] = (
                    detections, held_boxes, detector_display_contours, width, height
                )

    @staticmethod
    def box_iou(a, b):
        intersection = (
            max(0, min(a[2], b[2]) - max(a[0], b[0]))
            * max(0, min(a[3], b[3]) - max(a[1], b[1]))
        )
        if intersection == 0:
            return 0.0
        area_a = (a[2] - a[0]) * (a[3] - a[1])
        area_b = (b[2] - b[0]) * (b[3] - b[1])
        return intersection / (area_a + area_b - intersection)

    @classmethod
    def match_display_tracks(cls, held_boxes, candidates):
        matches = []
        for index, detection in enumerate(held_boxes):
            for class_id, bbox, track in candidates:
                if class_id != detection["class_id"]:
                    continue
                overlap = cls.box_iou(detection["bbox"], bbox)
                if overlap >= 0.3:
                    matches.append((overlap, index, track))

        matched_boxes = set()
        matched_ids = set()
        for _, index, track in sorted(matches, reverse=True):
            if index in matched_boxes or track[0] in matched_ids:
                continue
            held_boxes[index]["display_track"] = track
            matched_boxes.add(index)
            matched_ids.add(track[0])

        for index, detection in enumerate(held_boxes):
            track = detection.get("display_track")
            if track is not None and index not in matched_boxes and track[0] in matched_ids:
                del detection["display_track"]

    @staticmethod
    def hide_tracker_display(frame_meta, contours_by_class, width, height, now):
        candidates = []
        node = frame_meta.obj_meta_list
        while node is not None:
            try:
                obj = pyds.NvDsObjectMeta.cast(node.data)
                contours = contours_by_class.get(obj.class_id)
                if contours:
                    rect = obj.rect_params
                    detector_rect = obj.detector_bbox_info.org_bbox_coords
                    boxes = []
                    inside_roi = False
                    for box in (detector_rect, rect):
                        if box.width <= 0 or box.height <= 0:
                            continue
                        boxes.append((box.left, box.top, box.left + box.width, box.top + box.height))
                        anchor = (
                            (box.left + box.width / 2) / width,
                            (box.top + box.height) / height,
                        )
                        inside_roi |= any(cv2.pointPolygonTest(c, anchor, False) >= 0 for c in contours)
                    if inside_roi:
                        rect.border_width = 0
                        rect.has_bg_color = 0
                        obj.text_params.display_text = ""
                        obj.text_params.set_bg_clr = 0
                        if obj.object_id != UNTRACKED_OBJECT_ID:
                            candidates.extend(
                                (obj.class_id, bbox, (obj.object_id, now)) for bbox in boxes
                            )
                node = node.next
            except StopIteration:
                break
        return candidates

    def attach_display_detections(self, batch_meta, frame_meta):
        key = int(frame_meta.source_id), int(frame_meta.frame_num)
        with self.lock:
            pending = self.display_detection_frames.pop(key, None)

        if pending is not None:
            detections, held_boxes, contours, width, height = pending
            if contours:
                now = time.monotonic()
                candidates = self.hide_tracker_display(frame_meta, contours, width, height, now)
                with self.lock:
                    self.match_display_tracks(held_boxes, candidates)
                    for box in held_boxes:
                        track_id, matched_at = box.get("display_track", (None, now))
                        if now - matched_at >= box["display_hold_seconds"]:
                            track_id = None
                        detections.append({**box, "display_track_id": track_id})
            if not detections:
                return
            self.metadata_adapter.attach_detections(
                batch_meta=batch_meta,
                frame_meta=frame_meta,
                result={"detections": detections},
                frame_width=width,
                frame_height=height
            )

    # ========================================
    # ATTACH PROBE
    # ========================================

    def attach(self, pad):

        if pad is None:
            raise ValueError("Invalid GstPad")

        if self.probe_id is not None:
            raise RuntimeError(
                "Inference probe already attached"
            )

        self.probe_pad = pad

        self.probe_id = pad.add_probe(
            Gst.PadProbeType.BUFFER,
            self.probe_callback
        )

        print(
            "[INFERENCE PROBE] Attached",
            flush=True
        )

        return self.probe_id

    # ========================================
    # DETACH PROBE
    # ========================================

    def detach(self):

        self.enabled = False

        if (
            self.probe_pad is not None
            and self.probe_id is not None
        ):

            self.probe_pad.remove_probe(
                self.probe_id
            )

        self.probe_id = None

        self.probe_pad = None

        print(
            "[INFERENCE PROBE] Detached",
            flush=True
        )

    # ========================================
    # EXTRACT FRAME
    # ========================================

    def extract_frame(
        self,
        gst_buffer,
        frame_meta
    ):

        surface = pyds.get_nvds_buf_surface(
            hash(gst_buffer),
            frame_meta.batch_id
        )

        if surface is None:
            raise RuntimeError(
                "Cannot extract NvBufSurface"
            )

        if (
            surface.ndim != 3
            or surface.shape[2] != 4
        ):

            raise RuntimeError(
                f"Expected RGBA frame, "
                f"received {surface.shape}"
            )

        # Create an independent BGR array.
        # Original DeepStream surface is unchanged.

        frame = cv2.cvtColor(
            surface,
            cv2.COLOR_RGBA2BGR
        )

        return frame

    # ========================================
    # UPDATE METRICS
    # ========================================

    def update_metrics(
        self,
        source_id,
        result,
        extraction_ms,
        metadata_ms,
        total_ms,
        attached_count
    ):

        now = time.monotonic()

        with self.lock:

            self.frame_counts[source_id] += 1

            self.camera_timestamps[
                source_id
            ].append(now)

            self.inference_counts[source_id] += (
                result["inference_count"]
            )

            for roi_id in result[
                "inferred_roi_ids"
            ]:

                key = (
                    source_id,
                    roi_id
                )

                self.roi_timestamps[key].append(
                    now
                )

            for metrics in result[
                "roi_metrics"
            ]:

                key = (
                    source_id,
                    metrics["roi_id"]
                )

                self.roi_metrics[key] = dict(
                    metrics
                )

            self.camera_metrics[source_id] = {
                "frame_number": (
                    result["frame_number"]
                ),

                "extraction_ms": extraction_ms,

                "roi_inference_ms": (
                    result["total_latency_ms"]
                ),

                "metadata_ms": metadata_ms,

                "total_probe_ms": total_ms,

                "inferred_roi_ids": list(
                    result["inferred_roi_ids"]
                ),

                "detection_count": attached_count
            }

    # ========================================
    # CALCULATE FPS
    # ========================================

    def calculate_fps(self, timestamps):

        now = time.monotonic()

        cutoff = now - self.metrics_window

        while timestamps and timestamps[0] < cutoff:

            timestamps.popleft()

        if len(timestamps) < 2:
            return 0.0

        elapsed = now - timestamps[0]

        if elapsed <= 0:
            return 0.0

        return (
            len(timestamps) - 1
        ) / elapsed

    # ========================================
    # GET CAMERA STATISTICS
    # ========================================

    def get_camera_statistics(
        self,
        source_id
    ):

        with self.lock:

            return {
                "source_id": source_id,

                "processing_fps": self.calculate_fps(
                    self.camera_timestamps[source_id]
                ),

                "frame_count": (
                    self.frame_counts[source_id]
                ),

                "inference_count": (
                    self.inference_counts[source_id]
                ),

                "metrics": dict(
                    self.camera_metrics.get(
                        source_id,
                        {}
                    )
                )
            }

    # ========================================
    # GET ROI STATISTICS
    # ========================================

    def get_roi_statistics(
        self,
        source_id,
        roi_id
    ):

        key = (
            source_id,
            roi_id
        )

        with self.lock:

            return {
                "source_id": source_id,

                "roi_id": roi_id,

                "actual_fps": self.calculate_fps(
                    self.roi_timestamps[key]
                ),

                "metrics": dict(
                    self.roi_metrics.get(
                        key,
                        {}
                    )
                )
            }

    # ========================================
    # PERIODIC LOGGING
    # ========================================

    def print_statistics(
        self,
        source_id
    ):

        now = time.monotonic()

        last_log = self.last_log_time.get(
            source_id,
            0
        )

        if now - last_log < self.log_interval:
            return

        self.last_log_time[source_id] = now

        stats = self.get_camera_statistics(
            source_id
        )

        metrics = stats["metrics"]

        print(
            f"\n[CAMERA {source_id}] "
            f"FPS={stats['processing_fps']:.2f} | "
            f"Frames={stats['frame_count']} | "
            f"ROI runs={stats['inference_count']}",
            flush=True
        )

        print(
            f"[LATENCY] "
            f"Extract={metrics.get('extraction_ms', 0):.2f} ms | "
            f"ROI inference={metrics.get('roi_inference_ms', 0):.2f} ms | "
            f"Metadata={metrics.get('metadata_ms', 0):.2f} ms | "
            f"Total={metrics.get('total_probe_ms', 0):.2f} ms",
            flush=True
        )

        scheduler = (
            self.roi_inference.roi_scheduler
        )

        for state in scheduler.get_statistics(
            source_id=source_id
        ):

            roi_id = state["roi_id"]

            roi_stats = self.get_roi_statistics(
                source_id,
                roi_id
            )

            roi_metrics = roi_stats["metrics"]

            print(
                f"[ROI {roi_id}] "
                f"Target={state['target_fps']:.2f} FPS | "
                f"Actual={roi_stats['actual_fps']:.2f} FPS | "
                f"Priority={state['priority']} | "
                f"Batch={roi_metrics.get('batch_size', 0)} | "
                f"Latency={roi_metrics.get('total_ms', 0):.2f} ms | "
                f"Objects={roi_metrics.get('detection_count', 0)}",
                flush=True
            )

    # ========================================
    # PROCESS ONE CAMERA FRAME
    # ========================================

    def process_frame(
        self,
        gst_buffer,
        batch_meta,
        frame_meta
    ):

        start_time = time.perf_counter()

        source_id = int(
            frame_meta.source_id
        )

        frame_number = int(
            frame_meta.frame_num
        )

        frame_time = time.monotonic()

        # ------------------------------------
        # 1. Extract camera frame
        # ------------------------------------

        extraction_start = time.perf_counter()

        frame = self.extract_frame(
            gst_buffer,
            frame_meta
        )

        extraction_ms = (
            time.perf_counter()
            - extraction_start
        ) * 1000

        frame_height, frame_width = (
            frame.shape[:2]
        )

        # ------------------------------------
        # 2. ROI inference
        # ------------------------------------

        evidence_frame = None
        if self.evidence is not None and gst_buffer.pts != Gst.CLOCK_TIME_NONE:
            evidence_frame = self.evidence.new_frame(
                source_id, frame_number, int(gst_buffer.pts), frame
            )

        result = (
            self.roi_inference.process_frame(
                source_id=source_id,
                frame=frame,
                frame_number=frame_number,
                frame_time=frame_time,
                evidence=evidence_frame
            )
        )

        # ------------------------------------
        # 3. Attach detection metadata
        # ------------------------------------

        metadata_start = time.perf_counter()

        tracking_result = {
            "detections": [
                detection for detection in result["detections"]
                if detection.get("tracking", True)
            ],
            "inferred_roi_ids": [
                metrics["roi_id"] for metrics in result["roi_metrics"]
                if metrics.get("tracking", True)
            ]
        }
        attached_count = (
            self.metadata_adapter.attach_detections(
                batch_meta=batch_meta,
                frame_meta=frame_meta,
                result=tracking_result,
                frame_width=frame_width,
                frame_height=frame_height
            )
        )
        self.queue_display_detections(
            source_id, frame_number, result, frame_width, frame_height
        )
        attached_count += sum(
            not detection.get("tracking", True)
            for detection in result["detections"]
        )

        for roi_metrics in result["roi_metrics"]:
            checks = roi_metrics.get("traffic_light_checks")
            if checks is None:
                continue

            roi_id = roi_metrics["roi_id"]
            before_tracker = [
                detection["bbox"]
                for detection in tracking_result["detections"]
                if detection["class_id"] == TRAFFIC_LIGHT_CLASS_ID
                and detection["roi_id"] == roi_id
            ]
            self.traffic_light_diagnostic_frames[source_id] = frame_number
            print(
                f"[TRAFFIC LIGHT] source={source_id} frame={frame_number} "
                f"roi={roi_id} candidates={checks} "
                f"tracking={roi_metrics.get('tracking', True)} "
                f"before_tracker={before_tracker}",
                flush=True
            )

        metadata_ms = (
            time.perf_counter()
            - metadata_start
        ) * 1000

        # ------------------------------------
        # 4. Update metrics
        # ------------------------------------

        total_ms = (
            time.perf_counter()
            - start_time
        ) * 1000

        self.update_metrics(
            source_id=source_id,
            result=result,
            extraction_ms=extraction_ms,
            metadata_ms=metadata_ms,
            total_ms=total_ms,
            attached_count=attached_count
        )

        self.publish_metrics(
            source_id=source_id,
            result=result,
            extraction_ms=extraction_ms,
            metadata_ms=metadata_ms,
            total_ms=total_ms
        )

        if evidence_frame is not None:
            self.evidence.record_inference(
                evidence_frame, result, extraction_ms, metadata_ms, attached_count
            )

        # Periodic camera, latency and ROI diagnostics.
        # self.print_statistics(
        #     source_id
        # )

    # ========================================
    # GSTREAMER PAD PROBE CALLBACK
    # ========================================

    def probe_callback(
        self,
        pad,
        info
    ):

        if not self.enabled:
            return Gst.PadProbeReturn.OK

        gst_buffer = info.get_buffer()

        if gst_buffer is None:
            return Gst.PadProbeReturn.OK

        try:

            batch_meta = (
                pyds.gst_buffer_get_nvds_batch_meta(
                    hash(gst_buffer)
                )
            )

            if batch_meta is None:
                return Gst.PadProbeReturn.OK

            frame_list = batch_meta.frame_meta_list

            while frame_list is not None:

                try:

                    frame_meta = (
                        pyds.NvDsFrameMeta.cast(
                            frame_list.data
                        )
                    )

                except StopIteration:
                    break

                try:

                    self.process_frame(
                        gst_buffer=gst_buffer,
                        batch_meta=batch_meta,
                        frame_meta=frame_meta
                    )

                except Exception as error:

                    self.error_count += 1

                    print(
                        f"[INFERENCE ERROR] "
                        f"Source={frame_meta.source_id} | "
                        f"Frame={frame_meta.frame_num} | "
                        f"Error={error}",
                        flush=True
                    )

                    traceback.print_exc()

                    # Fail closed rather than forwarding
                    # potentially incomplete detection metadata.

                    return Gst.PadProbeReturn.DROP

                try:

                    frame_list = frame_list.next

                except StopIteration:
                    break

        except Exception:

            self.error_count += 1

            traceback.print_exc()

            return Gst.PadProbeReturn.DROP

        return Gst.PadProbeReturn.OK

    def sum_metrics(*keys):

        values = [
            stage_metrics.get(key)
            for key in keys
        ]

        if any(value is None for value in values):
            return None

        return sum(values)

        stage_metrics.update({

            "total_preprocess_ms": sum_metrics(
                "extraction_ms",
                "crop_ms",
                "preprocess_ms"
            ),

            "total_inference_ms": sum_metrics(
                "h2d_ms",
                "gpu_inference_ms",
                "d2h_ms"
            ),

            "total_postprocess_ms": sum_metrics(
                "postprocess_ms",
                "nms_ms"
            )
        })

    def publish_metrics(
        self,
        source_id,
        result,
        extraction_ms,
        metadata_ms,
        total_ms
    ):

        if self.metrics_store is None:

            return

        camera_stats = (
            self.get_camera_statistics(source_id)
        )

        scheduler = (
            self.roi_inference.roi_scheduler
        )

        roi_manager = (
            self.roi_inference.roi_manager
        )

        roi_data = {}

        roi_throughput = 0.0

        for state in scheduler.get_statistics(
            source_id=source_id
        ):

            roi_id = state["roi_id"]

            stats = self.get_roi_statistics(
                source_id,
                roi_id
            )

            roi = roi_manager.get_roi(
                source_id,
                roi_id
            ) or {}

            actual_fps = stats["actual_fps"]

            enabled = roi.get("enabled", True)

            if enabled:

                roi_throughput += actual_fps

            roi_data[roi_id] = {

                "name": roi.get(
                    "name",
                    f"ROI {roi_id[:4]}"
                ),

                "actual_fps": actual_fps,

                "target_fps": state["target_fps"],

                "priority": state["priority"],

                "enabled": enabled,

                "metrics": stats.get(
                    "metrics",
                    {}
                )
            }

        # Full-frame fallback
        if "full_frame" in result["inferred_roi_ids"]:

            stats = self.get_roi_statistics(
                source_id,
                "full_frame"
            )

            config = roi_manager.get_scheduler_config()

            roi_throughput = stats["actual_fps"]

            roi_data["full_frame"] = {

                "name": "Full Frame",

                "actual_fps": stats["actual_fps"],

                "target_fps": config["source_fps"],

                "enabled": True
            }

        now = time.monotonic()

        timestamps = self.detect_timestamps[source_id]

        if result.get("inference_count", 0) > 0:
            timestamps.append(now)

        cutoff = now - self.detect_fps_window

        while timestamps and timestamps[0] < cutoff:
            timestamps.popleft()

        if len(timestamps) >= 2:
            elapsed = now - timestamps[0]

            detect_fps = (
                (len(timestamps) - 1) / elapsed
                if elapsed > 0
                else 0.0
            )
        else:
            detect_fps = 0.0

        self.metrics_store.update_pipeline({

            "processing_fps": (
                camera_stats["processing_fps"]
            ),

            "frame_count": (
                camera_stats["frame_count"]
            ),

            "inference_count": (
                camera_stats["inference_count"]
            ),

            "roi_throughput": roi_throughput,

            "inference_errors": self.error_count,

            "detect_fps": detect_fps
        })

        self.metrics_store.update_rois(
            roi_data
        )

        # ====================================
        # Aggregate latency of ROIs
        # ====================================

        # ========================================
        # Aggregate stage latency
        # ========================================

        stage_metrics = {
            "extraction_ms": extraction_ms,
            "metadata_ms": metadata_ms,
            "total_probe_ms": total_ms,
            "nms_ms": result.get("nms_ms")
        }

        stage_metrics["detection_latency_ms"] = (
            result.get("total_latency_ms")
            if result.get("inference_count", 0) > 0
            else None
        )

        roi_metrics = result.get(
            "roi_metrics",
            []
        )

        stage_keys = [
            "rectangle_ms",
            "crop_ms",
            "preprocess_ms",
            "h2d_ms",
            "gpu_inference_ms",
            "d2h_ms",
            "backend_total_ms",
            "postprocess_ms"
        ]

        for key in stage_keys:

            values = [
                metrics.get(key)
                for metrics in roi_metrics
            ]

            if any(value is None for value in values):

                stage_metrics[key] = None

            else:

                stage_metrics[key] = sum(values)

        # ========================================
        # Group standard pipeline stages
        # ========================================

        def sum_metrics(*keys):

            values = [
                stage_metrics.get(key)
                for key in keys
            ]

            if any(value is None for value in values):
                return None

            return sum(values)

        stage_metrics.update({

            "total_preprocess_ms": sum_metrics(
                "extraction_ms",
                "rectangle_ms",
                "crop_ms",
                "preprocess_ms"
            ),

            "total_inference_ms": sum_metrics(
                "backend_total_ms"
            ),

            "total_postprocess_ms": sum_metrics(
                "postprocess_ms",
                "nms_ms"
            )
        })

        # Publish to MetricsStore
        self.metrics_store.update_stages(
            stage_metrics
        )
