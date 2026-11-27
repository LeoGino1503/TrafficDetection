from pathlib import Path

import numpy as np

from ultralytics import YOLO
from ultralytics.utils.checks import check_yaml

from src.inference.base import BaseInference


class TensorRTBackend(BaseInference):

    def __init__(self, settings):

        self.settings = settings

        self.model = YOLO(
            str(settings.model_path),
            task="detect"
        )

        if settings.tracking_enabled:
            tracker_path = Path(settings.tracking_model).expanduser()

            if not tracker_path.is_absolute() and not tracker_path.is_file():
                project_root = Path(__file__).resolve().parents[2]
                project_path = project_root / tracker_path
                local_tracker_path = (
                    project_root / "data" / "tracking" / tracker_path.name
                )

                if project_path.is_file():
                    tracker_path = project_path
                elif local_tracker_path.is_file():
                    tracker_path = local_tracker_path

            self.tracking_model = check_yaml(str(tracker_path))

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

        predict_options = {
            "source": frame,
            "imgsz": self.settings.imgsz,
            "conf": self.settings.conf,
            "iou": self.settings.iou,
            "device": 0,
            "verbose": False
        }

        if self.settings.tracking_enabled:
            results = self.model.track(
                **predict_options,
                tracker=self.tracking_model,
                persist=True
            )
        else:
            results = self.model.predict(**predict_options)

        detections = []

        if not results:
            return detections

        boxes = results[0].boxes

        if boxes is None or len(boxes) == 0:
            return detections

        xyxy = boxes.xyxy.cpu().numpy()
        scores = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy()

        track_ids = None

        if self.settings.tracking_enabled:
            box_ids = boxes.id
            track_ids = (
                [None] * len(boxes)
                if box_ids is None
                else box_ids.int().cpu().tolist()
            )

        for index, (box, score, class_id) in enumerate(
            zip(xyxy, scores, classes)
        ):

            x1, y1, x2, y2 = box

            detection = (
                int(x1), int(y1),
                int(x2), int(y2),
                float(score),
                int(class_id)
            )

            if track_ids is not None:
                detection += (track_ids[index],)

            detections.append(detection)

        return detections
