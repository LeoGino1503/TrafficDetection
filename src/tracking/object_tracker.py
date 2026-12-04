from pathlib import Path

import numpy as np
import torch
from ultralytics.engine.results import Boxes
from ultralytics.trackers.track import TRACKER_MAP
from ultralytics.utils import IterableSimpleNamespace, YAML
from ultralytics.utils.checks import check_yaml


class ObjectTracker:

    def __init__(self, config_path, device="cpu"):

        config_path = Path(config_path).expanduser()

        if not config_path.is_absolute() and not config_path.is_file():
            project_root = Path(__file__).resolve().parents[2]
            project_path = project_root / config_path
            config_path = (
                project_path
                if project_path.is_file()
                else project_root / "data" / "tracking" / config_path.name
            )

        if not config_path.is_file():
            raise FileNotFoundError(config_path)

        config_path = check_yaml(str(config_path))
        config = IterableSimpleNamespace(**YAML.load(config_path))
        config.device = torch.device(device)

        tracker_class = TRACKER_MAP.get(config.tracker_type)
        if tracker_class is None:
            supported = ", ".join(sorted(TRACKER_MAP))
            raise ValueError(
                f"Unsupported tracker type '{config.tracker_type}'. "
                f"Supported types: {supported}"
            )

        self.tracker = tracker_class(args=config)

    def update_detections(self, detections, frame):
        boxes = Boxes(
            np.asarray(detections, dtype=np.float32).reshape(-1, 6),
            frame.shape[:2]
        )
        return self.update(boxes, frame)

    def update(self, boxes, frame):

        if boxes is None:
            boxes = Boxes(
                np.empty((0, 6), dtype=np.float32),
                frame.shape[:2]
            )

        tracker_input = boxes.cpu().numpy()
        tracks = self.tracker.update(tracker_input, frame)
        if hasattr(self.tracker, "tracked_stracks"):
            print("\n--- ACTIVE TRACKS ---")
            for track in self.tracker.tracked_stracks:
                print(
                    f"ID={track.track_id}, "
                    f"state={track.state}, "
                    f"activated={track.is_activated}, "
                    f"bbox={track.xyxy}"
                )
        if hasattr(self.tracker, "lost_stracks"):
            print("\n--- LOST TRACKS ---")
            for track in self.tracker.lost_stracks:
                print(
                    f"ID={track.track_id}, "
                    f"state={track.state}, "
                    f"bbox={track.xyxy}"
                )

        detections = self._untracked_detections(tracker_input)

        if len(tracks) == 0:
            return detections

        if tracks.ndim != 2 or tracks.shape[1] < 8:
            raise RuntimeError(
                f"Unexpected tracker output shape: {tracks.shape}"
            )

        tracked = []
        matched_detection_indices = set()

        for (
            x1, y1, x2, y2,
            track_id, confidence, class_id, detection_index
        ) in tracks[:, :8]:
            detection_index = int(detection_index)
            if 0 <= detection_index < len(detections):
                matched_detection_indices.add(detection_index)

            tracked.append((
                int(x1), int(y1), int(x2), int(y2),
                float(confidence), int(class_id), int(track_id)
            ))

        tracked.extend(
            detection
            for index, detection in enumerate(detections)
            if index not in matched_detection_indices
        )

        return tracked

    @staticmethod
    def _untracked_detections(boxes):

        if len(boxes) == 0:
            return []

        xyxy = boxes.xyxy
        scores = boxes.conf
        classes = boxes.cls

        return [
            (
                int(box[0]), int(box[1]),
                int(box[2]), int(box[3]),
                float(score), int(class_id)
            )
            for box, score, class_id in zip(xyxy, scores, classes)
        ]
