from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics.engine.results import Boxes
from ultralytics.trackers.basetrack import TrackState
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.trackers.track import TRACKER_MAP
from ultralytics.trackers.utils import matching
from ultralytics.trackers.utils.stracks import joint_stracks, sub_stracks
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
        self.long_jump_classes = set(getattr(args, "long_jump_classes", []))
        self._object_patches = {}
        self._association_image = None
        self.first_hit_thresholds = dict.fromkeys(
            getattr(args, "first_hit_classes", []),
            float(getattr(args, "first_hit_confidence", 1.0)),
        )
        self.first_hit_thresholds.update(
            (int(class_id), float(confidence))
            for class_id, confidence in getattr(args, "first_hit_thresholds", {}).items()
        )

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

    def update(self, results, img=None, feats=None, **kwargs):
        # BYTETracker.update hardcodes class-blind deduplication. Reuse its
        # association stages, then merge the track pools with class-aware IoU.
        self.frame_id += 1
        self._association_image = img
        activated, refind, lost, removed = [], [], [], []

        high, low, high_mask, low_mask = self._split_detections(results)
        detections = self.init_track(high, self._input_for(img, feats, high_mask))
        low_detections = self.init_track(low, self._input_for(img, feats, low_mask))
        for candidates, mask in ((detections, high_mask), (low_detections, low_mask)):
            for track, index in zip(candidates, np.flatnonzero(mask)):
                track.idx = index
                track.next_id = self._ids.__next__

        unconfirmed, tracked = self._split_tracked()
        pool = joint_stracks(tracked, self.lost_stracks)
        self.multi_predict(pool)
        self._pre_first_associate(pool, unconfirmed, img, high)

        unmatched_tracks, unmatched_detections = self._first_association(
            pool, detections, activated, refind
        )
        unmatched_tracks, unmatched_detections = self._post_first_association(
            pool, detections, unmatched_tracks, unmatched_detections, activated, refind
        )
        self._second_association(pool, unmatched_tracks, low_detections, activated, refind, lost)
        unmatched_detections, detections = self._unconfirmed_association(
            unconfirmed, unmatched_detections, detections, activated, removed
        )
        self._init_new_tracks(unmatched_detections, detections, activated, refind)
        self._remove_stale_lost(removed)
        self._merge_tracks(activated, refind, lost, removed)
        self._remember_object_patches(results, img)
        self._association_image = None
        return self._format_output()

    @staticmethod
    def _object_patch(img, box):
        height, width = img.shape[:2]
        x1, y1, x2, y2 = np.rint(box).astype(int)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if min(x2 - x1, y2 - y1) < 12:
            return None
        patch = cv2.resize(img[y1:y2, x1:x2], (40, 40), interpolation=cv2.INTER_AREA)
        if patch.ndim == 3:
            patch = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        return patch if patch[4:-4, 4:-4].std() >= 8 else None

    def _remember_object_patches(self, results, img):
        if not self.long_jump_classes:
            return
        if img is None:
            self._object_patches.clear()
            return
        self._object_patches = {
            track.track_id: self._object_patches[track.track_id]
            for track in self.lost_stracks
            if self.frame_id - track.frame_id <= 2
            and track.track_id in self._object_patches
        }
        for track in self.tracked_stracks:
            if track.frame_id != self.frame_id or int(track.cls) not in self.long_jump_classes:
                continue
            patch = self._object_patch(img, results.xyxy[track.idx])
            if patch is not None:
                self._object_patches[track.track_id] = (results.xywh[track.idx].copy(), patch)

    def _long_jump_matches(self, tracks, detections, detection_boxes, allowed, normal_matches):
        img = self._association_image
        if img is None or not self._object_patches:
            return np.zeros_like(normal_matches)

        # Require a recent observation and search only within a fraction of
        # the frame diagonal when the normal displacement gate is exceeded.
        max_jump = 0.35 * np.hypot(*img.shape[:2])
        similarities = np.full(normal_matches.shape, -1, dtype=np.float32)
        patches = {}
        for row, track in enumerate(tracks):
            previous = self._object_patches.get(track.track_id)
            if previous is None or self.frame_id - track.frame_id > 3:
                continue
            old_box, old_patch = previous
            ratios = detection_boxes[:, 2:] / old_box[2:]
            displacement = np.linalg.norm(detection_boxes[:, :2] - old_box[:2], axis=1)
            nearby = (
                allowed[row]
                & (displacement <= max_jump)
                & np.all((ratios >= 0.5) & (ratios <= 2), axis=1)
            )
            for col in np.flatnonzero(nearby):
                if col not in patches:
                    patches[col] = self._object_patch(img, detections[col].xyxy)
                patch = patches[col]
                if patch is not None:
                    scores = cv2.matchTemplate(patch, old_patch[4:-4, 4:-4], cv2.TM_CCOEFF_NORMED)
                    similarities[row, col] = scores.max()

        # Require the match to be unique in both directions, including
        # competing boxes that are inside the normal distance gate.
        best_columns = similarities.argmax(axis=1)
        best_rows = similarities.argmax(axis=0)
        matched = np.zeros_like(normal_matches)
        for row, col in enumerate(best_columns):
            score = similarities[row, col]
            if normal_matches[row, col] or score < 0.88 or best_rows[col] != row:
                continue
            similarities[row, col] = -1
            competitor = max(similarities[row].max(), similarities[:, col].max())
            similarities[row, col] = score
            if score - competitor >= 0.08:
                matched[row, col] = True
        return matched

    def _merge_tracks(self, activated, refind, lost, removed):
        tracked = [t for t in self.tracked_stracks if t.state == TrackState.Tracked]
        tracked = joint_stracks(joint_stracks(tracked, activated), refind)
        lost = sub_stracks(self.lost_stracks, tracked) + lost
        lost = sub_stracks(lost, self.removed_stracks)
        lost = sub_stracks(lost, removed)

        costs = self._same_class_costs(matching.iou_distance(tracked, lost), tracked, lost)
        duplicate_tracked, duplicate_lost = set(), set()
        for i, j in zip(*np.where(costs < 0.15)):
            active_age = tracked[i].frame_id - tracked[i].start_frame
            lost_age = lost[j].frame_id - lost[j].start_frame
            if active_age > lost_age:
                duplicate_lost.add(j)
            else:
                duplicate_tracked.add(i)

        self.tracked_stracks = [t for i, t in enumerate(tracked) if i not in duplicate_tracked]
        self.lost_stracks = [t for i, t in enumerate(lost) if i not in duplicate_lost]
        self.removed_stracks_frame = removed
        self.removed_stracks = (self.removed_stracks + removed)[-1000:]

    def _init_new_tracks(self, u_detection, detections, activated, refind=None):
        super()._init_new_tracks(u_detection, detections, activated, refind)
        for index in u_detection:
            track = detections[index]
            threshold = self.first_hit_thresholds.get(int(track.cls))
            if (
                track.state == TrackState.Tracked
                and threshold is not None
                and track.score >= threshold
            ):
                track.is_activated = True

    @staticmethod
    def _same_class_costs(costs, tracks, detections):
        # Rider and motorcycle boxes often overlap more than consecutive
        # observations of the motorcycle do.
        track_classes = np.asarray([t.cls for t in tracks])
        detection_classes = np.asarray([d.cls for d in detections])
        costs[track_classes[:, None] != detection_classes[None, :]] = 2.0
        return costs

    def get_dists(self, tracks, detections):
        costs = super().get_dists(tracks, detections)
        return self._same_class_costs(costs, tracks, detections)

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
                    f"method={'appearance' if costs[track_index, detection_index] < 0 else 'distance'} "
                    f"recovered="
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

    def _second_association(
        self, strack_pool, u_track, detections_second, activated, refind, lost
    ):
        """Recover active tracks with low-confidence detections."""
        tracks = [
            strack_pool[index] for index in u_track
            if strack_pool[index].state == TrackState.Tracked
        ]
        costs = matching.iou_distance(tracks, detections_second)
        costs = self._same_class_costs(costs, tracks, detections_second)
        matches, remaining_tracks, remaining_detections = (
            matching.linear_assignment(costs, thresh=0.5)
        )
        self._apply_matches(matches, tracks, detections_second, activated, refind)

        if (
            self.distance_association_enabled
            and len(remaining_tracks) > 0
            and len(remaining_detections) > 0
        ):
            candidates = [tracks[index] for index in remaining_tracks]
            detections = [
                detections_second[index] for index in remaining_detections
            ]
            costs, _, _ = self._distance_costs(candidates, detections)
            matches, unmatched, _ = matching.linear_assignment(costs, thresh=1.0)
            self._apply_matches(matches, candidates, detections, activated, refind)
            remaining_tracks = [remaining_tracks[int(index)] for index in unmatched]

        for index in remaining_tracks:
            track = tracks[int(index)]
            track.mark_lost()
            lost.append(track)

    def _unconfirmed_association(
        self,
        unconfirmed,
        u_detection,
        detections,
        activated,
        removed,
    ):
        """Confirm new tracks with IoU, then motion distance when needed."""
        detections = [detections[index] for index in u_detection]
        if not unconfirmed:
            return list(range(len(detections))), detections

        iou_costs = self.get_dists(unconfirmed, detections)
        matches, u_unconfirmed, u_detection = matching.linear_assignment(
            iou_costs,
            thresh=0.7,
        )

        if (
            self.distance_association_enabled
            and len(u_unconfirmed) > 0
            and len(u_detection) > 0
        ):
            unmatched_tracks = [
                unconfirmed[index] for index in u_unconfirmed
            ]
            unmatched_detections = [
                detections[index] for index in u_detection
            ]
            distance_costs, _, _ = self._distance_costs(
                unmatched_tracks,
                unmatched_detections,
            )
            distance_matches, remaining_tracks, remaining_detections = (
                matching.linear_assignment(distance_costs, thresh=1.0)
            )
            matches = list(matches) + [
                [
                    u_unconfirmed[int(track_index)],
                    u_detection[int(detection_index)],
                ]
                for track_index, detection_index in distance_matches
            ]
            u_unconfirmed = [
                u_unconfirmed[int(index)] for index in remaining_tracks
            ]
            u_detection = [
                u_detection[int(index)] for index in remaining_detections
            ]

        for track_index, detection_index in matches:
            unconfirmed[int(track_index)].update(
                detections[int(detection_index)],
                self.frame_id,
            )
            activated.append(unconfirmed[int(track_index)])

        for track_index in u_unconfirmed:
            track = unconfirmed[int(track_index)]
            # A distant object can drop below detector confidence for
            # one update before there are two observations to confirm it.
            if (
                int(track.cls) in self.first_hit_thresholds
                and self.frame_id - track.frame_id == 1
            ):
                continue
            track.mark_removed()
            removed.append(track)

        return u_detection, detections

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
        allowed = (
            (track_classes[:, None] == detection_classes[None, :])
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
                    allowed[track_index] &= (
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
                        allowed[track_index] &= direction_matches

        valid = allowed & (distances <= gates)
        costs = np.full(distances.shape, 2.0, dtype=np.float32)
        # Keep feasible costs low so LAP favors matching more valid pairs.
        assignment_scale = 1.0 / (max(distances.shape) + 1)
        # Squared error breaks ties between two moderate displacements and
        # a short/long pair that swaps adjacent vehicles travelling together.
        costs[valid] = np.square(distances[valid] / gates[valid]) * assignment_scale
        if (allowed & ~valid).any():
            long_jumps = self._long_jump_matches(tracks, detections, detection_boxes, allowed, valid)
            costs[long_jumps] = -assignment_scale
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

        # Leave a border for the corner detector's gradient and local maxima.
        left, top = max(0, x1 - 3), max(0, y1 - 3)
        region = gray[top:min(y2 + 3, height), left:min(x2 + 3, width)]
        mask = np.zeros(region.shape, dtype=np.uint8)
        mask[y1 - top:y2 - top, x1 - left:x2 - left] = 255
        points = cv2.goodFeaturesToTrack(
            region,
            maxCorners=40,
            qualityLevel=0.01,
            minDistance=4,
            mask=mask,
            blockSize=3
        )
        if points is not None:
            points += np.array([left, top], dtype=np.float32)
        return points

    def _pre_first_associate(
        self,
        strack_pool,
        unconfirmed,
        img,
        results_high
    ):
        if img is None:
            return

        self._current_gray = self._gray(img)
        self.advance_flow(self._current_gray)
        for track in strack_pool + unconfirmed:
            box = self._boxes_by_track.get(track.track_id)
            if box is not None and track.mean is not None:
                track.mean[:4] = box

    def advance_flow(self, current_gray, *, require_consensus=False):
        previous_gray, self._previous_gray = self._previous_gray, current_gray
        points_by_track, self._points_by_track = self._points_by_track, {}
        boxes_by_track, self._boxes_by_track = self._boxes_by_track, {}
        if (
            previous_gray is None
            or previous_gray.shape != current_gray.shape
            or not points_by_track
        ):
            return

        # Run LK once per image pair so all vehicles share the same pyramids.
        previous = np.concatenate(list(points_by_track.values()))
        current, forward_status, _ = cv2.calcOpticalFlowPyrLK(
            previous_gray, current_gray, previous, None,
            winSize=(21, 21), maxLevel=3,
        )
        if current is None or forward_status is None:
            return
        backward, backward_status, _ = cv2.calcOpticalFlowPyrLK(
            current_gray, previous_gray, current, None,
            winSize=(21, 21), maxLevel=3,
        )
        if backward is None or backward_status is None:
            return

        height, width = current_gray.shape
        xy = current.reshape(-1, 2)
        valid = (
            (forward_status.ravel() == 1)
            & (backward_status.ravel() == 1)
            & (np.linalg.norm(backward - previous, axis=2).ravel() <= 1.5)
            & (xy[:, 0] >= 0) & (xy[:, 0] < width)
            & (xy[:, 1] >= 0) & (xy[:, 1] < height)
        )
        offset = 0
        for track_id, old_points in points_by_track.items():
            end = offset + len(old_points)
            keep = valid[offset:end]
            new_points = current[offset:end][keep]
            offset = end
            minimum = max(3, (len(old_points) + 1) // 2) if require_consensus else 3
            if len(new_points) < minimum:
                continue

            previous_box = boxes_by_track[track_id]
            old_xy = old_points[keep].reshape(-1, 2)
            new_xy = new_points.reshape(-1, 2)
            transform, inliers = cv2.estimateAffinePartial2D(
                old_xy, new_xy,
                method=cv2.RANSAC,
                ransacReprojThreshold=2.0,
            )
            box = previous_box.copy()
            scale = np.hypot(transform[0, 0], transform[1, 0]) if transform is not None else 0
            if (
                0.5 <= scale <= 2.0
                and np.isfinite(transform).all()
                and np.count_nonzero(inliers) >= minimum
            ):
                box[:2] = transform[:, :2] @ previous_box[:2] + transform[:, 2]
                box[2:4] *= scale
                new_points = new_points[inliers.ravel().astype(bool)]
            elif require_consensus:
                continue
            else:
                box[:2] += np.median(new_xy - old_xy, axis=0)
            self._boxes_by_track[track_id] = box
            self._points_by_track[track_id] = new_points

    def remember_frame(self, observations):
        super().remember_frame()
        if self._current_gray is None:
            return

        tracked = self.tracked_stracks
        lost = self.lost_stracks
        # A long-lost track may be reacquired by BoT-SORT. Stop following
        # its image points after a short gap to avoid following background.
        live_ids = {track.track_id for track in tracked}
        live_ids.update(
            track.track_id for track in lost
            if self.frame_id - track.frame_id <= 2
        )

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

        for track in tracked:
            if track.frame_id != self.frame_id:
                continue

            track_id = track.track_id
            points = self._features_in_box(self._current_gray, observations.xyxy[track.idx])
            if points is None or len(points) < 3:
                self._points_by_track.pop(track_id, None)
                self._boxes_by_track.pop(track_id, None)
            else:
                self._points_by_track[track_id] = points
                self._boxes_by_track[track_id] = observations.xywh[track.idx].copy()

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
        self.class_box_scales = {
            int(class_id): float(scale)
            for class_id, scale in getattr(config, "class_box_scales", {}).items()
        }
        if any(not np.isfinite(scale) or scale < 1 for scale in self.class_box_scales.values()):
            raise ValueError("class_box_scales values must be finite and at least 1")
        self.display_scaled_boxes = bool(getattr(config, "display_scaled_boxes", False))
        print(
            f"[TRACKING] config={config_path} class_box_scales={self.class_box_scales} "
            f"display_scaled_boxes={self.display_scaled_boxes}"
        )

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

    def update(self, boxes, frame, *, intermediate_frames=()):

        if boxes is None:
            boxes = Boxes(
                np.empty((0, 6), dtype=np.float32),
                frame.shape[:2]
            )

        tracker_input = boxes.cpu().numpy()
        scales = getattr(self, "class_box_scales", {})
        if scales and len(tracker_input):
            data = tracker_input.data.copy()
            for class_id, scale in scales.items():
                selected = data[:, 5] == class_id
                centers = (data[selected, :2] + data[selected, 2:4]) / 2
                half_sizes = (data[selected, 2:4] - data[selected, :2]) * scale / 2
                data[selected, :2] = centers - half_sizes
                data[selected, 2:4] = centers + half_sizes
            # Preserve centers at image edges; image-crop consumers clip bounds.
            tracker_input = Boxes(data, frame.shape[:2])
        tracker = self.tracker
        if isinstance(tracker, _PerObjectPyrLKBoTSORT):
            for gray in intermediate_frames:
                tracker.advance_flow(gray, require_consensus=True)
        tracks = tracker.update(tracker_input, frame)
        if isinstance(tracker, _PerObjectPyrLKBoTSORT):
            tracker.remember_frame(tracker_input)
        elif hasattr(tracker, "remember_frame"):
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

        display_boxes = boxes
        if scales and getattr(self, "display_scaled_boxes", False):
            display_data = tracker_input.data.copy()
            height, width = frame.shape[:2]
            display_data[:, [0, 2]] = np.clip(display_data[:, [0, 2]], 0, width - 1)
            display_data[:, [1, 3]] = np.clip(display_data[:, [1, 3]], 0, height - 1)
            display_boxes = Boxes(display_data, frame.shape[:2])
        detections = self._untracked_detections(display_boxes)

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
                if int(class_id) in scales:
                    x1, y1, x2, y2 = detections[detection_index][:4]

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

        boxes = boxes.cpu().numpy()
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
