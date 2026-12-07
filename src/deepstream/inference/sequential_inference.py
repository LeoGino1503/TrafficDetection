import time

from threading import RLock

import cv2
import numpy as np

TRAFFIC_LIGHT_CLASS_ID = 9
TRAFFIC_LIGHT_ROI_ID = "ed2b7bc3"
TRAFFIC_LIGHT_CONF_THRESHOLD = 0.1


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

    def confidence_threshold(self, roi_id, class_id):
        if roi_id == TRAFFIC_LIGHT_ROI_ID and class_id == TRAFFIC_LIGHT_CLASS_ID:
            return TRAFFIC_LIGHT_CONF_THRESHOLD
        return self.conf_threshold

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
    # INFERENCE ONE ROI
    # ========================================

    def infer_roi(self, frame, roi):

        start_time = time.perf_counter()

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

        # Total preprocessing
        # Excludes bounding rectangle and crop

        preprocess_ms = (
            letterbox_ms + tensor_ms
        )

        # ========================================
        # 5. TensorRT Inference
        # ========================================

        infer_start = time.perf_counter()

        with self.inference_lock:

            predictions = (
                self.inference_backend.infer(
                    tensor
                )
            )

            backend_metrics = (
                self.inference_backend.get_metrics()
            )

        inference_ms = (
            time.perf_counter() - infer_start
        ) * 1000

        # ========================================
        # 6. Postprocessing
        # ========================================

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

            if confidence < self.confidence_threshold(roi["id"], class_id):
                if checks is not None:
                    checks.append(f"{confidence:.3f}:below_threshold")
                continue

            bbox = self.remap_bbox(
                prediction["bbox"],
                rectangle,
                transform
            )

            if bbox is None:
                if checks is not None:
                    checks.append(f"{confidence:.3f}:invalid_box")
                continue

            if not self.is_inside_polygon(
                bbox,
                roi["points"],
                frame_width,
                frame_height
            ):
                if checks is not None:
                    checks.append(f"{confidence:.3f}:outside_polygon")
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

        # ========================================
        # 7. Total ROI Latency
        # ========================================

        total_ms = (
            time.perf_counter() - start_time
        ) * 1000

        # ========================================
        # 8. Collect Metrics
        # ========================================

        metrics = {

            "roi_id": roi["id"],
            "tracking": roi.get("tracking", True),

            # ROI preprocessing
            "rectangle_ms": rectangle_ms,

            "crop_ms": crop_ms,

            "letterbox_ms": letterbox_ms,

            "tensor_ms": tensor_ms,

            "preprocess_ms": preprocess_ms,

            # TensorRT backend
            "h2d_ms": backend_metrics.get(
                "h2d_ms"
            ),

            "gpu_inference_ms": backend_metrics.get(
                "inference_ms"
            ),

            "d2h_ms": backend_metrics.get(
                "d2h_ms"
            ),

            "backend_total_ms": backend_metrics.get(
                "total_ms"
            ),

            "inference_ms": inference_ms,

            # Postprocessing
            "postprocess_ms": postprocess_ms,

            # Total ROI performance
            "total_ms": total_ms,

            "detection_count": len(detections),

            # ROI resolution
            "crop_width": crop.shape[1],

            "crop_height": crop.shape[0]
        }

        if traffic_light_checks is not None:
            metrics["traffic_light_checks"] = traffic_light_checks

        return detections, metrics

    # ========================================
    # CROSS-ROI CLASS-AWARE NMS
    # ========================================

    def merge_detections(self, detections):

        if not detections:
            return []

        class_groups = {}

        for detection in detections:

            class_id = detection["class_id"]

            if detection["confidence"] < self.confidence_threshold(
                detection["roi_id"], class_id
            ):
                continue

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

    def process_frame(
        self,
        source_id,
        frame,
        frame_number,
        frame_time=None
    ):

        if frame_time is None:
            frame_time = time.monotonic()

        start_time = time.perf_counter()

        all_detections = []
        inferred_roi_ids = []
        roi_metrics = []

        # ========================================
        # 1. GET ROI CONFIGURATION
        # ========================================

        config = self.roi_manager.get_scheduler_config()

        # ========================================
        # 2. FULL FRAME FALLBACK
        # ========================================

        if (
            source_id == config["source_id"]
            and not config["rois"]
        ):

            full_frame_roi = {
                "id": "full_frame",
                "name": "Full Frame",
                "enabled": True,
                "points": [
                    [0.0, 0.0],
                    [1.0, 0.0],
                    [1.0, 1.0],
                    [0.0, 1.0]
                ]
            }

            detections, metrics = self.infer_roi(
                frame,
                full_frame_roi
            )

            all_detections.extend(
                detections
            )

            roi_metrics.append(metrics)

            inferred_roi_ids.append(
                "full_frame"
            )

        # ========================================
        # 3. SEQUENTIAL ROI INFERENCE
        # ========================================

        else:

            due_rois = (
                self.roi_scheduler.get_due_rois(
                    source_id=source_id,
                    frame_number=frame_number,
                    frame_time=frame_time
                )
            )

            for task in due_rois:

                roi_id = task["roi_id"]

                roi = self.roi_manager.get_roi(
                    source_id,
                    roi_id
                )

                if roi is None:
                    continue

                if not roi.get("enabled", True):
                    continue

                detections, metrics = self.infer_roi(
                    frame,
                    roi
                )

                all_detections.extend(
                    detections
                )

                roi_metrics.append(metrics)

                inferred_roi_ids.append(
                    roi_id
                )

                self.roi_scheduler.mark_inferred(
                    source_id=source_id,
                    roi_id=roi_id,
                    frame_number=frame_number,
                    frame_time=frame_time
                )

        # ========================================
        # 4. CROSS-ROI NMS
        # ========================================

        # ========================================
        # Cross-ROI NMS
        # ========================================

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
            
            "nms_ms": nms_ms,

            "total_latency_ms": total_ms
        }
