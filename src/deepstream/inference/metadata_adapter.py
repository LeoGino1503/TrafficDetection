import math

from pathlib import Path

import pyds

from src.deepstream.visualization.class_colors import get_class_color, style_tracked_box


UNTRACKED_OBJECT_ID = 0xFFFFFFFFFFFFFFFF


class MetadataAdapter:

    def __init__(
        self,
        labels_path="/app/models/labels.txt",
        component_id=1,
        border_width=2
    ):

        self.component_id = component_id
        self.border_width = border_width

        self.labels = self.load_labels(labels_path)

    # ========================================
    # LOAD LABELS
    # ========================================

    def load_labels(self, labels_path):

        path = Path(labels_path)

        if not path.exists():
            return []

        return path.read_text(
            encoding="utf-8"
        ).splitlines()

    def get_label(self, class_id):

        if 0 <= class_id < len(self.labels):
            return self.labels[class_id]

        return f"class_{class_id}"

    # ========================================
    # VALIDATE AND CLIP BBOX
    # ========================================

    def validate_bbox(
        self,
        bbox,
        frame_width,
        frame_height
    ):

        x1, y1, x2, y2 = map(float, bbox)

        if not all(
            math.isfinite(v)
            for v in (x1, y1, x2, y2)
        ):
            return None

        x1 = max(0, min(x1, frame_width))
        x2 = max(0, min(x2, frame_width))

        y1 = max(0, min(y1, frame_height))
        y2 = max(0, min(y2, frame_height))

        width = x2 - x1
        height = y2 - y1

        if width <= 0 or height <= 0:
            return None

        return x1, y1, width, height

    # ========================================
    # CREATE OBJECT METADATA
    # ========================================

    def add_object(
        self,
        batch_meta,
        frame_meta,
        detection,
        frame_width,
        frame_height,
        evidence=None
    ):

        rectangle = self.validate_bbox(
            detection["bbox"],
            frame_width,
            frame_height
        )

        if rectangle is None:
            if evidence is not None:
                evidence.reject(detection["roi_id"], "metadata", "invalid_metadata_box", detection)
            return False

        left, top, width, height = rectangle

        class_id = int(
            detection["class_id"]
        )

        confidence = float(
            detection["confidence"]
        )

        if class_id < 0 or not math.isfinite(confidence):
            if evidence is not None:
                evidence.reject(detection["roi_id"], "metadata", "invalid_class_or_confidence", detection)
            return False

        label = self.get_label(class_id)

        # Acquire metadata from DeepStream pool

        obj_meta = (
            pyds.nvds_acquire_obj_meta_from_pool(
                batch_meta
            )
        )

        if obj_meta is None:
            raise RuntimeError(
                "Cannot acquire NvDsObjectMeta"
            )

        # -------------------------------
        # Object information
        # -------------------------------

        obj_meta.unique_component_id = (
            self.component_id
        )

        obj_meta.class_id = class_id

        obj_meta.confidence = confidence

        obj_meta.object_id = (
            UNTRACKED_OBJECT_ID
        )

        obj_meta.obj_label = label

        # -------------------------------
        # Detector bounding box
        # -------------------------------

        detector_bbox = (
            obj_meta.detector_bbox_info
            .org_bbox_coords
        )

        detector_bbox.left = left
        detector_bbox.top = top
        detector_bbox.width = width
        detector_bbox.height = height

        # -------------------------------
        # Display bounding box
        # -------------------------------

        rect = obj_meta.rect_params

        rect.left = left
        rect.top = top
        rect.width = width
        rect.height = height

        rect.border_width = self.border_width
        rect.has_bg_color = 0

        rect.border_color.set(*get_class_color(class_id))

        # -------------------------------
        # Display text
        # -------------------------------

        text = obj_meta.text_params

        text.display_text = (
            f"{label} {confidence:.2f}"
        )

        text.x_offset = int(left)

        text.y_offset = max(
            0,
            int(top) - 15
        )

        text.font_params.font_name = "Sans"

        text.font_params.font_size = 12

        text.font_params.font_color.set(
            1.0,
            1.0,
            1.0,
            1.0
        )

        text.set_bg_clr = 1

        text.text_bg_clr.set(
            0.0,
            0.0,
            0.0,
            0.7
        )

        if detection.get("use_tracking_style"):
            style_tracked_box(obj_meta, label, detection.get("display_track_id"))

        # -------------------------------
        # Attach object metadata
        # -------------------------------

        pyds.nvds_add_obj_meta_to_frame(
            frame_meta,
            obj_meta,
            None
        )

        if evidence is not None:
            evidence.add_tracker_input(detection, rectangle)
        return True

    # ========================================
    # ATTACH ALL DETECTIONS
    # ========================================

    def attach_detections(
        self,
        batch_meta,
        frame_meta,
        result,
        frame_width,
        frame_height,
        evidence=None
    ):

        detections = result["detections"]

        inferred_roi_ids = result.get("inferred_roi_ids")

        attached_count = 0

        pyds.nvds_acquire_meta_lock(
            batch_meta
        )

        try:

            for detection in detections:

                success = self.add_object(
                    batch_meta=batch_meta,
                    frame_meta=frame_meta,
                    detection=detection,
                    frame_width=frame_width,
                    frame_height=frame_height,
                    evidence=evidence
                )

                if success:
                    attached_count += 1

            # Indicate whether detection was executed
            # on this camera frame.

            if inferred_roi_ids is not None:
                frame_meta.bInferDone = bool(inferred_roi_ids)

        finally:

            pyds.nvds_release_meta_lock(
                batch_meta
            )

        return attached_count
