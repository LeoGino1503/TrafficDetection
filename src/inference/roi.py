import json
import math
from pathlib import Path

import cv2
import numpy as np


class RegionOfInterest:
    def __init__(self, config):
        self.name = config["name"]
        self.points = np.asarray(config["points"], dtype=np.float64)
        self.color = tuple(config["color"])
        self.target_fps = float(config["target_fps"])
        if (
            self.points.ndim != 2 or self.points.shape[1] != 2
            or len(self.points) < 3 or not np.isfinite(self.points).all()
            or np.any((self.points < 0) | (self.points > 1))
            or cv2.contourArea(self.points.astype(np.float32)) <= 0
        ):
            raise ValueError(f"Invalid normalized polygon for {self.name}")
        if not math.isfinite(self.target_fps) or self.target_fps <= 0:
            raise ValueError(f"target_fps must be positive for {self.name}")

    def pixel_points(self, shape):
        height, width = shape[:2]
        return np.rint(self.points * (width - 1, height - 1)).astype(np.int32)

    def predict(self, frame, predict):
        points = self.pixel_points(frame.shape)
        x, y, width, height = cv2.boundingRect(points)
        polygon = points - (x, y)
        polygon = polygon.astype(np.int32)
        crop = frame[y:y + height, x:x + width]
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(mask, [polygon], 255)
        crop = cv2.bitwise_and(crop, crop, mask=mask)
        detections = predict(crop)
        return [
            (x1 + x, y1 + y, x2 + x, y2 + y, *rest)
            for x1, y1, x2, y2, *rest in detections
            if cv2.pointPolygonTest(
                polygon, ((x1 + x2) / 2, (y1 + y2) / 2), False
            ) >= 0
        ]


def load_rois():
    path = Path(__file__).resolve().parents[2] / "configs" / "rois.json"
    if not path.is_file():
        return []
    config = json.loads(path.read_text(encoding="utf-8"))
    return [
        RegionOfInterest(roi)
        for roi in config["rois"]
        if roi.get("enabled", True)
    ]
