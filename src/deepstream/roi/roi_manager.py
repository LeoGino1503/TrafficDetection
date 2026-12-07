import json
import uuid
from pathlib import Path

import cv2
import numpy as np

DEFAULT_ROI_FPS = 5.0
DEFAULT_NEW_ROI_FPS = 1.0
DEFAULT_ROI_PRIORITY = 2

class ROIManager:

    COLORS = [
        (0, 255, 0),
        (0, 165, 255),
        (255, 200, 0),
        (255, 0, 255),
    ]

    MAX_ROIS = 4

    def __init__(
        self,
        config_path="/app/configs/rois.json"
    ):

        self.config_path = Path(config_path)
        self.rois = []

        self.source_id = 0
        self.source_fps = DEFAULT_ROI_FPS

        self.load()

    def load(self):

        if self.config_path.exists():

            data = json.loads(
                self.config_path.read_text()
            )

            self.source_id = data.get("source_id", 0)

            self.source_fps = float(
                data.get("source_fps", DEFAULT_ROI_FPS)
            )

            self.rois = data.get("rois", [])

            for roi in self.rois:

                for setting, maximum in (
                    ("conf_thresh", 1),
                    ("bbox_hold_seconds", float("inf")),
                ):
                    values = roi.get(setting, {})
                    if not isinstance(values, dict) or any(
                        not class_id.isascii()
                        or not class_id.isdecimal()
                        or (class_id != "0" and class_id.startswith("0"))
                        or type(value) not in (int, float)
                        or not 0 <= value <= maximum
                        or value == float("inf")
                        for class_id, value in values.items()
                    ):
                        raise ValueError(
                            f"Invalid {setting} for ROI {roi['id']}. "
                            "Expected class IDs mapped to valid numeric values."
                        )

                roi.setdefault(
                    "target_fps",
                    DEFAULT_ROI_FPS
                )

                roi.setdefault(
                    "priority",
                    DEFAULT_ROI_PRIORITY
                )

                roi.setdefault("enabled", True)
                roi.setdefault("tracking", True)

    def save(self):

        data = {
            "version": 2,
            "source_id": self.source_id,
            "source_fps": self.source_fps,
            "rois": self.rois
        }

        self.config_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        temp_path = self.config_path.with_suffix(".tmp")

        temp_path.write_text(
            json.dumps(data, indent=4)
        )

        temp_path.replace(self.config_path)

    def add(
        self,
        points,
        target_fps=DEFAULT_NEW_ROI_FPS,
        priority=DEFAULT_ROI_PRIORITY
    ):

        if len(self.rois) >= self.MAX_ROIS:
            raise ValueError("Maximum 4 ROI zones")

        if len(set(map(tuple, points))) < 3:
            raise ValueError("Minimum 3 vertices required")

        polygon = np.asarray(
            points,
            dtype=np.float32
        )

        if not np.isfinite(polygon).all():
            raise ValueError("Invalid coordinates")

        if np.any(polygon < 0) or np.any(polygon > 1):
            raise ValueError("Coordinates outside frame")

        if cv2.contourArea(polygon) < 0.0001:
            raise ValueError("Invalid polygon area")

        index = len(self.rois)

        roi = {
            "id": uuid.uuid4().hex[:8],
            "name": f"ROI {uuid.uuid4().hex[:4]}",
            "enabled": True,
            "tracking": True,
            "target_fps": min(
                float(target_fps),
                self.source_fps
            ),
            "priority": int(priority),
            "color": list(
                self.COLORS[index % len(self.COLORS)]
            ),
            "points": points
        }

        self.rois.append(roi)

        return roi

    def delete_at(self, x, y):

        for index in reversed(range(len(self.rois))):

            roi = self.rois[index]

            polygon = np.asarray(
                roi["points"],
                dtype=np.float32
            )

            result = cv2.pointPolygonTest(
                polygon,
                (float(x), float(y)),
                False
            )

            if result >= 0:

                self.rois.pop(index)

                return True

        return False

    def get_rectangles(self, width, height):

        rectangles = []

        for roi in self.rois:

            if not roi["enabled"]:
                continue

            polygon = np.array(
                [
                    [
                        min(width - 1, int(x * width)),
                        min(height - 1, int(y * height))
                    ]
                    for x, y in roi["points"]
                ],
                dtype=np.int32
            )

            x, y, w, h = cv2.boundingRect(polygon)

            # Align crop coordinates for video surfaces
            left = (x // 2) * 2
            top = (y // 2) * 2

            right = min(width, ((x + w + 1) // 2) * 2)
            bottom = min(height, ((y + h + 1) // 2) * 2)

            rectangles.append(
                (
                    left,
                    top,
                    right - left,
                    bottom - top
                )
            )

        return rectangles

    def get_scheduler_config(self):

        return {
            "source_id": self.source_id,
            "source_fps": self.source_fps,
            "rois": self.rois
        }

    def get_roi(self, source_id, roi_id):

        if source_id != self.source_id:
            return None

        for roi in self.rois:

            if roi["id"] == roi_id:
                return roi

        return None

    def update_roi_settings(
        self,
        roi_id,
        target_fps,
        priority
    ):

        target_fps = float(target_fps)
        priority = int(priority)

        if not np.isfinite(target_fps):
            raise ValueError("Invalid FPS")

        if target_fps <= 0:
            raise ValueError("FPS must be positive")

        if priority not in [1, 2, 3, 4]:
            raise ValueError("Priority must be 1-4")

        for roi in self.rois:

            if roi["id"] == roi_id:

                roi["target_fps"] = min(
                    target_fps,
                    self.source_fps
                )

                roi["priority"] = priority

                return True

        return False
