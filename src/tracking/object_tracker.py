from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics.engine.results import Boxes
from ultralytics.trackers.basetrack import TrackState
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.trackers.track import TRACKER_MAP
from ultralytics.trackers.utils import matching
from ultralytics.utils import IterableSimpleNamespace, YAML
from ultralytics.utils.checks import check_yaml


class _DistanceAssociationBoTSORT(BOTSORT):

    def __init__(self, args):
        super().__init__(args)
        self.distance_association_enabled = bool(
            getattr(args, "distance_association_enabled", False)
        )
        self.distance_max_normalized = float(
            getattr(args, "distance_max_normalized", 3.0)
        )
        self.distance_max_displacement_px = float(
            getattr(args, "distance_max_displacement_px", 250.0)
        )
        self.distance_gate_growth_per_missed_frame = float(
            getattr(args, "distance_gate_growth_per_missed_frame", 0.25)
        )
        self.distance_max_gate_growth = float(
            getattr(args, "distance_max_gate_growth", 2.0)
        )
        self.distance_max_velocity_error = getattr(
            args, "distance_max_velocity_error", None
        )
        if self.distance_max_velocity_error is not None:
            self.distance_max_velocity_error = float(
                self.distance_max_velocity_error
            )
        self.distance_min_direction_cosine = getattr(
            args, "distance_min_direction_cosine", None
        )
        if self.distance_min_direction_cosine is not None:
            self.distance_min_direction_cosine = float(
                self.distance_min_direction_cosine
            )
        self.distance_association_debug = bool(
            getattr(args, "distance_association_debug", False)
        )
        self._last_observed_centers = {}

        if self.distance_max_normalized <= 0:
            raise ValueError("distance_max_normalized must be greater than zero")
        if self.distance_max_displacement_px <= 0:
            raise ValueError(
                "distance_max_displacement_px must be greater than zero"
            )
        if self.distance_gate_growth_per_missed_frame < 0:
            raise ValueError(
                "distance_gate_growth_per_missed_frame cannot be negative"
            )
        if self.distance_max_gate_growth < 1:
            raise ValueError("distance_max_gate_growth must be at least one")
        if (
            self.distance_max_velocity_error is not None
            and self.distance_max_velocity_error < 0
        ):
            raise ValueError(
                "distance_max_velocity_error cannot be negative"
            )
        if (
            self.distance_min_direction_cosine is not None
            and not -1 <= self.distance_min_direction_cosine <= 1
        ):
            raise ValueError(
                "distance_min_direction_cosine must be between -1 and 1"
            )

    def _post_first_association(
        self,
        strack_pool,
        detections,
        u_track,
        u_detection,
        activated,
        refind,
    ):
        if (
            not self.distance_association_enabled
            or len(u_track) == 0
            or len(u_detection) == 0
        ):
            return u_track, u_detection

        unmatched_track_indices = list(u_track)
        unmatched_detection_indices = list(u_detection)
        unmatched_tracks = [
            strack_pool[index] for index in unmatched_track_indices
        ]
        unmatched_detections = [
            detections[index] for index in unmatched_detection_indices
        ]
        costs, _, normalized_distances = self._distance_costs(
            unmatched_tracks,
            unmatched_detections,
        )
        matches, remaining_tracks, remaining_detections = (
            matching.linear_assignment(costs, thresh=1.0)
        )

        if self.distance_association_debug:
            for track_index, detection_index in matches:
                track = unmatched_tracks[int(track_index)]
                detection = unmatched_detections[int(detection_index)]
                iou = 1.0 - matching.iou_distance(
                    [track], [detection]
                )[0, 0]
                print(
                    f"[TRACKING] track_id={track.track_id} "
                    f"detection_index={detection.idx} "
                    f"iou={iou:.3f} normalized_distance="
                    f"{normalized_distances[track_index, detection_index]:.3f} "
                    f"method=distance recovered="
                    f"{track.state == TrackState.Lost}"
                )

        self._apply_matches(
            matches,
            unmatched_tracks,
            unmatched_detections,
            activated,
            refind,
        )
        return (
            [
                unmatched_track_indices[int(index)]
                for index in remaining_tracks
            ],
            [
                unmatched_detection_indices[int(index)]
                for index in remaining_detections
            ],
        )

    def _distance_costs(self, tracks, detections):
        epsilon = np.finfo(np.float32).eps
        predicted_centers = np.asarray(
            [
                track.mean[:2]
                if track.mean is not None
                else (np.nan, np.nan)
                for track in tracks
            ],
            dtype=np.float32,
        )
        detection_boxes = np.asarray(
            [detection.xywh for detection in detections],
            dtype=np.float32,
        )
        detection_centers = detection_boxes[:, :2]
        box_scales = np.maximum(
            np.hypot(detection_boxes[:, 2], detection_boxes[:, 3]),
            epsilon,
        )
        distances = np.linalg.norm(
            predicted_centers[:, None, :] - detection_centers[None, :, :],
            axis=2,
        )
        normalized_distances = distances / box_scales[None, :]

        missed_frames = np.asarray(
            [
                max(0, self.frame_id - track.frame_id - 1)
                for track in tracks
            ],
            dtype=np.float32,
        )
        gate_growth = np.minimum(
            1.0
            + missed_frames * self.distance_gate_growth_per_missed_frame,
            self.distance_max_gate_growth,
        )
        gates = np.minimum(
            self.distance_max_normalized
            * gate_growth[:, None]
            * box_scales[None, :],
            self.distance_max_displacement_px,
        )

        track_classes = np.asarray(
            [int(track.cls) for track in tracks],
            dtype=np.int64,
        )
        detection_classes = np.asarray(
            [int(detection.cls) for detection in detections],
            dtype=np.int64,
        )
        valid = (
            (distances <= gates)
            & (track_classes[:, None] == detection_classes[None, :])
            & np.isfinite(distances)
        )

        if (
            self.distance_max_velocity_error is not None
            or self.distance_min_direction_cosine is not None
        ):
            for track_index, track in enumerate(tracks):
                last_center = self._last_observed_centers.get(track.track_id)
                if last_center is None or track.mean is None:
                    continue

                elapsed_frames = max(1, self.frame_id - track.frame_id)
                observed_motion = detection_centers - last_center
                observed_velocity = observed_motion / elapsed_frames
                predicted_velocity = track.mean[4:6]

                if self.distance_max_velocity_error is not None:
                    velocity_errors = np.linalg.norm(
                        observed_velocity - predicted_velocity[None, :],
                        axis=1,
                    )
                    valid[track_index] &= (
                        velocity_errors <= self.distance_max_velocity_error
                    )

                if self.distance_min_direction_cosine is not None:
                    motion_lengths = np.linalg.norm(
                        observed_motion,
                        axis=1,
                    )
                    velocity_length = np.linalg.norm(predicted_velocity)
                    if velocity_length > epsilon:
                        moving = motion_lengths > epsilon
                        cosines = np.zeros_like(motion_lengths)
                        cosines[moving] = (
                            observed_motion[moving] @ predicted_velocity
                        ) / (motion_lengths[moving] * velocity_length)
                        direction_matches = (
                            ~moving
                            | (
                                cosines
                                >= self.distance_min_direction_cosine
                            )
                        )
                        valid[track_index] &= direction_matches

        costs = np.full(distances.shape, 2.0, dtype=np.float32)
        # Keep feasible costs low so LAP favors matching more valid pairs.
        assignment_scale = 1.0 / (max(distances.shape) + 1)
        costs[valid] = (
            distances[valid] / gates[valid] * assignment_scale
        )
        return costs, distances, normalized_distances

    def remember_frame(self):
        live_tracks = self.tracked_stracks + self.lost_stracks
        live_ids = {track.track_id for track in live_tracks}
        self._last_observed_centers = {
            track_id: center
            for track_id, center in self._last_observed_centers.items()
            if track_id in live_ids
        }

        for track in self.tracked_stracks:
            if track.frame_id == self.frame_id and track.mean is not None:
                self._last_observed_centers[track.track_id] = (
                    track.mean[:2].copy()
                )


class _PerObjectPyrLKBoTSORT(_DistanceAssociationBoTSORT):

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
        super().remember_frame()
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
        elif getattr(config, "distance_association_enabled", False):
            if config.tracker_type != "botsort":
                raise ValueError(
                    "Distance association is currently supported only "
                    "with BoT-SORT"
                )
            tracker_class = _DistanceAssociationBoTSORT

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
        if hasattr(self.tracker, "remember_frame"):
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
