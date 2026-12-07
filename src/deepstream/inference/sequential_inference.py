import time

from dataclasses import dataclass

from threading import RLock

import cv2
import numpy as np

TRAFFIC_LIGHT_CLASS_ID = 9
TRAFFIC_LIGHT_ROI_ID = "ed2b7bc3"
TRAFFIC_LIGHT_CONF_THRESHOLD = 0.1


@dataclass
class PreparedROI:
    roi: dict
    tensor: np.ndarray
    rectangle: tuple
    transform: dict
    class_thresholds: dict
    min_confidence: float
    metrics: dict


class SequentialROIInference:

    MIN_INFERENCE_CROP_SIZE = 320

    def __init__(
        self,
        roi_manager,
        roi_scheduler,
        inference_backend,
        input_width=640,
        input_height=640,
        conf_threshold=0.25,
        nms_threshold=0.45
    ):

        self.roi_manager = roi_manager

        self.roi_scheduler = roi_scheduler

        self.inference_backend = inference_backend

        self.input_width = input_width
        self.input_height = input_height

        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold

        self.inference_lock = RLock()

    # ========================================
    # POLYGON -> RECTANGLE
    # ========================================

    def polygon_to_rectangle(
        self,
        points,
        frame_width,
        frame_height
    ):

        polygon = np.asarray(
            [
                [
                    min(
                        frame_width - 1,
                        max(0, int(x * frame_width))
                    ),
                    min(
                        frame_height - 1,
                        max(0, int(y * frame_height))
                    )
                ]
                for x, y in points
            ],
            dtype=np.int32
        )

        x, y, w, h = cv2.boundingRect(
            polygon
        )

        return x, y, w, h

    # ========================================
    # CROP ROI
    # ========================================

    def crop_roi(self, frame, rectangle):

        x, y, w, h = rectangle

        crop = frame[
            y:y + h,
            x:x + w
        ]

        if crop.size == 0:
            raise ValueError(
                f"Invalid ROI crop: {rectangle}"
            )

        return crop

    # ========================================
    # LETTERBOX
    # ========================================

    def letterbox(self, image):

        height, width = image.shape[:2]

        scale = min(
            self.input_width / width,
            self.input_height / height
        )

        new_width = max(
            1,
            int(round(width * scale))
        )

        new_height = max(
            1,
            int(round(height * scale))
        )

        resized = cv2.resize(
            image,
            (new_width, new_height),
            interpolation=cv2.INTER_LINEAR
        )

        pad_x = (
            self.input_width - new_width
        ) // 2

        pad_y = (
            self.input_height - new_height
        ) // 2

        canvas = np.full(
            (
                self.input_height,
                self.input_width,
                3
            ),
            114,
            dtype=np.uint8
        )

        canvas[
            pad_y:pad_y + new_height,
            pad_x:pad_x + new_width
        ] = resized

        transform = {
            "scale_x": new_width / width,
            "scale_y": new_height / height,
            "pad_x": pad_x,
            "pad_y": pad_y
        }

        return canvas, transform

    # ========================================
    # BGR -> RGB -> NCHW -> FP32
    # ========================================

    def prepare_tensor(self, image):

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        tensor = (
            image.astype(np.float32)
            / 255.0
        )

        tensor = np.transpose(
            tensor,
            (2, 0, 1)
        )

        tensor = np.expand_dims(
            tensor,
            axis=0
        )

        return np.ascontiguousarray(tensor)

    # ========================================
    # REMAP BBOX TO ORIGINAL FRAME
    # ========================================

    def remap_bbox(
        self,
        bbox,
        rectangle,
        transform
    ):

        x, y, w, h = rectangle

        scale_x = transform["scale_x"]
        scale_y = transform["scale_y"]

        pad_x = transform["pad_x"]
        pad_y = transform["pad_y"]

        x1, y1, x2, y2 = map(
            float,
            bbox
        )

        x1 = (x1 - pad_x) / scale_x
        x2 = (x2 - pad_x) / scale_x

        y1 = (y1 - pad_y) / scale_y
        y2 = (y2 - pad_y) / scale_y

        x1 = np.clip(x1, 0, w)
        x2 = np.clip(x2, 0, w)

        y1 = np.clip(y1, 0, h)
        y2 = np.clip(y2, 0, h)

        if x2 <= x1 or y2 <= y1:
            return None

        return [
            float(x1 + x),
            float(y1 + y),
            float(x2 + x),
            float(y2 + y)
        ]

    # ========================================
    # POINT IN POLYGON
    # ========================================

    def is_inside_polygon(
        self,
        bbox,
        points,
        frame_width,
        frame_height
    ):

        x1, y1, x2, y2 = bbox

        # Bottom-center of bounding box
        point_x = (x1 + x2) / 2.0
        point_y = y2

        polygon = np.asarray(
            [
                [
                    px * frame_width,
                    py * frame_height
                ]
                for px, py in points
            ],
            dtype=np.float32
        )

        result = cv2.pointPolygonTest(
            polygon,
            (
                float(point_x),
                float(point_y)
            ),
            False
        )

        return result >= 0

    # ========================================
    # PREPARE ONE ROI
    # ========================================

    def prepare_roi(self, frame, roi, evidence=None):

        frame_height, frame_width = frame.shape[:2]

        # ========================================
        # 1. Bounding Rectangle
        # ========================================

        rectangle_start = time.perf_counter()

        x, y, width, height = self.polygon_to_rectangle(
            roi["points"],
            frame_width,
            frame_height
        )

        crop_width = min(
            frame_width, max(width, self.MIN_INFERENCE_CROP_SIZE)
        )
        crop_height = min(
            frame_height, max(height, self.MIN_INFERENCE_CROP_SIZE)
        )

        # Center the expanded crop and shift it inside the frame at edges.
        crop_x = min(
            max(0, x - (crop_width - width) // 2),
            frame_width - crop_width
        )
        crop_y = min(
            max(0, y - (crop_height - height) // 2),
            frame_height - crop_height
        )
        rectangle = (crop_x, crop_y, crop_width, crop_height)

        rectangle_ms = (
            time.perf_counter() - rectangle_start
        ) * 1000

        # ========================================
        # 2. Crop
        # ========================================

        crop_start = time.perf_counter()

        crop = self.crop_roi(
            frame,
            rectangle
        )

        crop_ms = (
            time.perf_counter() - crop_start
        ) * 1000

        # ========================================
        # 3. Letterbox
        # ========================================

        letterbox_start = time.perf_counter()

        image, transform = self.letterbox(
            crop
        )

        letterbox_ms = (
            time.perf_counter() - letterbox_start
        ) * 1000

        # ========================================
        # 4. Prepare Tensor
        # ========================================

        tensor_start = time.perf_counter()

        tensor = self.prepare_tensor(
            image
        )

        tensor_ms = (
            time.perf_counter() - tensor_start
        ) * 1000

        class_thresholds = roi.get("conf_thresh", {})
        if roi["id"] == TRAFFIC_LIGHT_ROI_ID:
            class_thresholds = {
                str(TRAFFIC_LIGHT_CLASS_ID): TRAFFIC_LIGHT_CONF_THRESHOLD,
                **class_thresholds,
            }
        min_confidence = min([self.conf_threshold, *class_thresholds.values()])

        prepared = PreparedROI(
            roi=roi,
            tensor=tensor,
            rectangle=rectangle,
            transform=transform,
            class_thresholds=class_thresholds,
            min_confidence=min_confidence,
            metrics={
                "roi_id": roi["id"],
                "tracking": roi.get("tracking", True),
                "rectangle_ms": rectangle_ms,
                "crop_ms": crop_ms,
                "letterbox_ms": letterbox_ms,
                "tensor_ms": tensor_ms,
                "preprocess_ms": letterbox_ms + tensor_ms,
                "crop_width": crop.shape[1],
                "crop_height": crop.shape[0],
            }
        )

        if evidence is not None:
            evidence.add_roi(prepared, crop, image)
        return prepared

    def finish_roi(self, frame, prepared, predictions, evidence=None):
        roi = prepared.roi
        frame_height, frame_width = frame.shape[:2]

        postprocess_start = time.perf_counter()

        detections = []
        traffic_light_checks = (
            [] if roi["id"] == TRAFFIC_LIGHT_ROI_ID else None
        )

        for prediction in predictions:

            confidence = float(
                prediction["confidence"]
            )
            class_id = int(prediction["class_id"])
            checks = (
                traffic_light_checks
                if class_id == TRAFFIC_LIGHT_CLASS_ID
                else None
            )

            if confidence < prepared.class_thresholds.get(str(class_id), self.conf_threshold):
                if checks is not None:
                    checks.append(f"{confidence:.3f}:below_threshold")
                if evidence is not None:
                    evidence.reject(roi["id"], "roi_filter", "below_threshold", prediction)
                continue

            bbox = self.remap_bbox(
                prediction["bbox"],
                prepared.rectangle,
                prepared.transform
            )

            if bbox is None:
                if checks is not None:
                    checks.append(f"{confidence:.3f}:invalid_box")
                if evidence is not None:
                    evidence.reject(roi["id"], "roi_filter", "invalid_box", prediction)
                continue

            if not self.is_inside_polygon(
                bbox,
                roi["points"],
                frame_width,
                frame_height
            ):
                if checks is not None:
                    checks.append(f"{confidence:.3f}:outside_polygon")
                if evidence is not None:
                    evidence.reject(roi["id"], "roi_filter", "outside_polygon", prediction)
                continue

            if checks is not None:
                checks.append(f"{confidence:.3f}:accepted")

            detections.append({
                "roi_id": roi["id"],
                "tracking": roi.get("tracking", True),
                "class_id": class_id,
                "confidence": confidence,
                "bbox": bbox
            })

        postprocess_ms = (
            time.perf_counter()
            - postprocess_start
        ) * 1000

        metrics = {
            **prepared.metrics,
            "postprocess_ms": postprocess_ms,
            "detection_count": len(detections),
        }

        if traffic_light_checks is not None:
            metrics["traffic_light_checks"] = traffic_light_checks

        if evidence is not None:
            evidence.add_predictions(roi["id"], predictions, detections)
        return detections, metrics

    def infer_batches(self, frame, rois, evidence=None):
        for roi in rois:
            yield self.execute_batch(frame, [roi], evidence, use_batch_api=False)

    def execute_batch(self, frame, rois, evidence, *, use_batch_api):
        prepared = [self.prepare_roi(frame, roi, evidence) for roi in rois]
        pack_start = time.perf_counter()
        tensor = (
            prepared[0].tensor if len(prepared) == 1
            else np.concatenate([item.tensor for item in prepared], axis=0)
        )
        packing_ms = (time.perf_counter() - pack_start) * 1000
        thresholds = [item.min_confidence for item in prepared]
        options = {"collect_evidence": True} if evidence is not None else {}

        with self.inference_lock:
            if use_batch_api:
                predictions = self.inference_backend.infer_batch(
                    tensor, conf_thresholds=thresholds, **options
                )
            else:
                predictions = [self.inference_backend.infer(
                    tensor, conf_threshold=thresholds[0], **options
                )]
            execution = self.inference_backend.get_metrics()

        if len(predictions) != len(prepared):
            raise RuntimeError("TensorRT returned an unexpected number of ROI results")

        execution.update(
            roi_ids=[roi["id"] for roi in rois],
            input_slots=[{"roi_ids": [roi["id"]], "dummy": False} for roi in rois],
            dummy_roi_count=0,
            packing_ms=packing_ms,
        )
        if evidence is not None:
            evidence.add_overhead(
                "backend_rejection_accounting", execution.get("evd_rejection_accounting_ms", 0.0)
            )
        results = []
        for item, output in zip(prepared, predictions):
            detections, metrics = self.finish_roi(frame, item, output, evidence)
            metrics["roi_cpu_ms"] = sum(
                metrics[key] for key in (
                    "rectangle_ms", "crop_ms", "preprocess_ms", "postprocess_ms"
                )
            )
            results.append((detections, metrics))
        return execution, results

    # ========================================
    # CROSS-ROI CLASS-AWARE NMS
    # ========================================

    def merge_detections(self, detections):

        if not detections:
            return []

        class_groups = {}

        for detection in detections:

            class_id = detection["class_id"]

            class_groups.setdefault(
                class_id, []
            ).append(detection)

        results = []

        for class_id, objects in (
            class_groups.items()
        ):

            boxes = []
            scores = []

            for obj in objects:

                x1, y1, x2, y2 = obj["bbox"]

                boxes.append([
                    float(x1),
                    float(y1),
                    float(x2 - x1),
                    float(y2 - y1)
                ])

                scores.append(
                    float(obj["confidence"])
                )

            indices = cv2.dnn.NMSBoxes(
                boxes,
                scores,
                0.0,  # Scores already passed the per-ROI and class thresholds.
                self.nms_threshold
            )

            if len(indices) == 0:
                continue

            for index in np.asarray(
                indices
            ).flatten():

                results.append(
                    objects[int(index)]
                )

        return results

    # ========================================
    # PROCESS ORIGINAL CAMERA FRAME
    # ========================================

    def plan_rois(self, source_id, frame_number, frame_time):
        config = self.roi_manager.get_scheduler_config()
        full_frame = source_id == config["source_id"] and not config["rois"]

        if full_frame:
            rois = [{
                "id": "full_frame",
                "name": "Full Frame",
                "enabled": True,
                "points": [
                    [0.0, 0.0],
                    [1.0, 0.0],
                    [1.0, 1.0],
                    [0.0, 1.0]
                ]
            }]
        else:
            due_rois = self.roi_scheduler.get_due_rois(
                source_id=source_id,
                frame_number=frame_number,
                frame_time=frame_time
            )
            rois = []
            for task in due_rois:
                roi = self.roi_manager.get_roi(source_id, task["roi_id"])
                if roi is not None and roi.get("enabled", True):
                    rois.append(roi)

        return rois, full_frame

    def process_frame(
        self, source_id, frame, frame_number, frame_time=None, evidence=None, plan=None
    ):
        if frame_time is None:
            frame_time = time.monotonic()
        start_time = time.perf_counter()
        rois, full_frame = self.plan_rois(source_id, frame_number, frame_time) if plan is None else plan
        all_detections = []
        inferred_roi_ids = []
        roi_metrics = []
        executions = []

        for execution, results in self.infer_batches(frame, rois, evidence):
            execution_index = len(executions)
            executions.append(execution)
            for detections, metrics in results:
                roi_id = metrics["roi_id"]
                metrics["execution_index"] = execution_index
                all_detections.extend(detections)
                roi_metrics.append(metrics)
                inferred_roi_ids.append(roi_id)

                if not full_frame:
                    self.roi_scheduler.mark_inferred(
                        source_id=source_id,
                        roi_id=roi_id,
                        frame_number=frame_number,
                        frame_time=frame_time
                    )

        nms_start = time.perf_counter()

        detections = self.merge_detections(
            all_detections
        )

        nms_ms = (
            time.perf_counter() - nms_start
        ) * 1000

        # ========================================
        # 5. CALCULATE LATENCY
        # ========================================

        total_ms = (
            time.perf_counter() - start_time
        ) * 1000

        if evidence is not None:
            kept = {id(item) for item in detections}
            for item in all_detections:
                if id(item) not in kept:
                    evidence.reject(item["roi_id"], "cross_roi_nms", "suppressed", item)

        # ========================================
        # 6. RETURN RESULTS
        # ========================================

        return {
            "source_id": source_id,
            "frame_number": frame_number,
            "frame_time": frame_time,

            "inferred_roi_ids": inferred_roi_ids,

            "inference_count": len(
                inferred_roi_ids
            ),

            "detections": detections,

            "roi_metrics": roi_metrics,
            "executions": executions,
            "tensorrt_execution_count": len(executions),
            "dummy_roi_count": sum(execution["dummy_roi_count"] for execution in executions),

            "nms_ms": nms_ms,

            "total_latency_ms": total_ms
        }
