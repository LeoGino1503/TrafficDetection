import numpy as np

from ultralytics import YOLO

from src.inference.base import BaseInference
from src.tracking.object_tracker import ObjectTracker


class TensorRTBackend(BaseInference):

    def __init__(self, settings):

        self.settings = settings

        self.model = YOLO(
            str(settings.model_path),
            task="detect"
        )

        self.tracker = (
            ObjectTracker(settings.tracking_model, device="cuda:0")
            if settings.tracking_enabled
            else None
        )

        # Warmup
        dummy = np.zeros(
            (settings.imgsz, settings.imgsz, 3),
            dtype=np.uint8
        )

        self.model.predict(
            source=dummy,
            imgsz=settings.imgsz,
            conf=settings.conf,
            iou=settings.iou,
            device=0,
            verbose=False
        )

        print("[TensorRT] Engine initialized")

    def predict(self, frame):
        boxes = self._predict_boxes(frame)
        if self.tracker is not None:
            return self.tracker.update(boxes, frame)
        return self._detections_from_boxes(boxes)

    def predict_detections(self, frame):
        return self._detections_from_boxes(self._predict_boxes(frame))

    def _predict_boxes(self, frame):
        predict_options = {
            "source": frame,
            "imgsz": self.settings.imgsz,
            "conf": self.settings.conf,
            "iou": self.settings.iou,
            "device": 0,
            "verbose": False
        }

        results = self.model.predict(**predict_options)

        return results[0].boxes if results else None

    @staticmethod
    def _detections_from_boxes(boxes):
        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.cpu().numpy()
        scores = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy()

        detections = []
        for box, score, class_id in zip(xyxy, scores, classes):

            x1, y1, x2, y2 = box

            detections.append((
                int(x1), int(y1),
                int(x2), int(y2),
                float(score),
                int(class_id)
            ))

        return detections
