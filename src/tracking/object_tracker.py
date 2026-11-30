from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics.engine.results import Boxes
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.trackers.track import TRACKER_MAP
from ultralytics.utils import IterableSimpleNamespace, YAML
from ultralytics.utils.checks import check_yaml


class _PerObjectPyrLKBoTSORT(BOTSORT):

    def __init__(self, args):
        super().__init__(args)
        self._previous_gray = None
        self._current_gray = None
        self._points_by_track = {}
        self._boxes_by_track = {}

    @staticmethod
    def _gray(frame):
        if frame.ndim == 2:
            return frame
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def _features_in_box(gray, box):
        height, width = gray.shape[:2]
        x1, y1, x2, y2 = np.rint(box).astype(int)
        x1 = max(0, min(x1, width))
        x2 = max(0, min(x2, width))
        y1 = max(0, min(y1, height))
        y2 = max(0, min(y2, height))

        if x2 <= x1 or y2 <= y1:
            return None

        inset_x = max(2, (x2 - x1) // 10)
        inset_y = max(2, (y2 - y1) // 10)
        x1 = min(x1 + inset_x, x2)
        x2 = max(x2 - inset_x, x1)
        y1 = min(y1 + inset_y, y2)
        y2 = max(y2 - inset_y, y1)

        if x2 <= x1 or y2 <= y1:
            return None

        mask = np.zeros_like(gray)
        mask[y1:y2, x1:x2] = 255
        return cv2.goodFeaturesToTrack(
            gray,
            maxCorners=40,
            qualityLevel=0.01,
            minDistance=4,
            mask=mask,
            blockSize=3
        )

    def _pre_first_associate(
        self,
        strack_pool,
        unconfirmed,
        img,
        results_high
    ):
        if img is None:
            return

        current_gray = self._gray(img)
        self._current_gray = current_gray

        if (
            self._previous_gray is None
            or self._previous_gray.shape != current_gray.shape
        ):
            return

        for track in strack_pool + unconfirmed:
            track_id = track.track_id
            previous_points = self._points_by_track.get(track_id)
            previous_box = self._boxes_by_track.get(track_id)

            if (
                previous_points is None
                or len(previous_points) < 3
                or previous_box is None
                or track.mean is None
            ):
                continue

            current_points, forward_status, _ = cv2.calcOpticalFlowPyrLK(
                self._previous_gray,
                current_gray,
                previous_points,
                None,
                winSize=(21, 21),
                maxLevel=3
            )

            if current_points is None or forward_status is None:
                self._points_by_track.pop(track_id, None)
                continue

            backward_points, backward_status, _ = cv2.calcOpticalFlowPyrLK(
                current_gray,
                self._previous_gray,
                current_points,
                None,
                winSize=(21, 21),
                maxLevel=3
            )

            if backward_points is None or backward_status is None:
                self._points_by_track.pop(track_id, None)
                continue

            forward_error = np.linalg.norm(
                backward_points - previous_points,
                axis=2
            ).reshape(-1)
            valid = (
                (forward_status.reshape(-1) == 1)
                & (backward_status.reshape(-1) == 1)
                & (forward_error <= 1.5)
            )

            if np.count_nonzero(valid) < 3:
                self._points_by_track.pop(track_id, None)
                continue

            tracked_points = current_points[valid]
            displacement = np.median(
                (tracked_points - previous_points[valid]).reshape(-1, 2),
                axis=0
            )

            track.mean[:2] = previous_box[:2] + displacement
            self._points_by_track[track_id] = tracked_points

    def remember_frame(self):
        if self._current_gray is None:
            return

        tracked = self.tracked_stracks
        lost = self.lost_stracks
        live_ids = {track.track_id for track in tracked + lost}

        self._points_by_track = {
            track_id: points
            for track_id, points in self._points_by_track.items()
            if track_id in live_ids
        }
        self._boxes_by_track = {
            track_id: box
            for track_id, box in self._boxes_by_track.items()
            if track_id in live_ids
        }

        tracked_ids = {track.track_id for track in tracked}
        for track in tracked + lost:
            if track.mean is None:
                continue

            track_id = track.track_id
            self._boxes_by_track[track_id] = track.mean[:4].copy()

            if track_id in tracked_ids:
                points = self._features_in_box(
                    self._current_gray,
                    track.xyxy
                )
                if points is None or len(points) < 3:
                    self._points_by_track.pop(track_id, None)
                else:
                    self._points_by_track[track_id] = points

        self._previous_gray = self._current_gray
        self._current_gray = None


class ObjectTracker:

    def __init__(
        self,
        config_path,
        device="cpu",
        pyrlk_enabled=False
    ):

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

        if pyrlk_enabled:
            if config.tracker_type != "botsort":
                raise ValueError(
                    "PYRLK is currently supported only with BoT-SORT"
                )
            config.gmc_method = "none"
            tracker_class = _PerObjectPyrLKBoTSORT

        self.pyrlk_enabled = pyrlk_enabled
        self.tracker = tracker_class(args=config)

    def update(self, boxes, frame):

        if boxes is None:
            boxes = Boxes(
                np.empty((0, 6), dtype=np.float32),
                frame.shape[:2]
            )

        tracker_input = boxes.cpu().numpy()
        tracks = self.tracker.update(tracker_input, frame)
        if getattr(self, "pyrlk_enabled", False):
            self.tracker.remember_frame()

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

        detections = self._untracked_detections(boxes)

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

        xyxy = boxes.xyxy.cpu().numpy()
        scores = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy()

        return [
            (
                int(box[0]), int(box[1]),
                int(box[2]), int(box[3]),
                float(score), int(class_id)
            )
            for box, score, class_id in zip(xyxy, scores, classes)
        ]
