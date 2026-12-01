import math


class InferenceROI:
    """Crop normalized image bounds and restore detections to source pixels."""

    def __init__(self, enabled=False, box=(0.0, 0.0, 1.0, 1.0)):
        self.enabled = enabled
        self.box = self.parse_box(box)

    @staticmethod
    def parse_box(value):
        message = (
            "ROI_BOX must contain x1,y1,x2,y2 with "
            "0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1"
        )
        try:
            values = value.split(",") if isinstance(value, str) else value
            box = tuple(float(part) for part in values)
        except (TypeError, ValueError) as exc:
            raise ValueError(message) from exc
        if len(box) != 4 or not all(math.isfinite(part) for part in box):
            raise ValueError(message)
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError(message)
        return box

    @classmethod
    def from_settings(cls, settings):
        return cls(
            enabled=getattr(settings, "roi_enabled", False),
            box=getattr(settings, "roi_box", (0.0, 0.0, 1.0, 1.0)),
        )

    def pixel_bounds(self, frame_shape):
        height, width = frame_shape[:2]
        if height <= 0 or width <= 0:
            raise ValueError("Cannot crop an empty frame")
        x1, y1, x2, y2 = self.box
        return (
            math.floor(x1 * width),
            math.floor(y1 * height),
            math.ceil(x2 * width),
            math.ceil(y2 * height),
        )

    def crop(self, frame):
        if not self.enabled:
            return frame, (0, 0)
        x1, y1, x2, y2 = self.pixel_bounds(frame.shape)
        return frame[y1:y2, x1:x2], (x1, y1)

    @staticmethod
    def restore(detections, offset):
        dx, dy = offset
        if dx == 0 and dy == 0:
            return detections
        return [
            (x1 + dx, y1 + dy, x2 + dx, y2 + dy, *rest)
            for x1, y1, x2, y2, *rest in detections
        ]
