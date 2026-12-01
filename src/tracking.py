"""Track detections while preserving their original geometry and confidence."""

from collections import deque
from types import SimpleNamespace

import cv2
import numpy as np
from ultralytics.engine.results import Boxes
from ultralytics.trackers.bot_sort import BOTSORT

from src.config import TRAIL_POINTS


def patch(image, box):
    x1, y1, x2, y2 = (round(float(v)) for v in box)
    crop = image[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)]
    if min(crop.shape[:2]) < 6:
        return None
    return cv2.resize(crop, (24, 24), interpolation=cv2.INTER_AREA)


def center(box):
    return (box[:2] + box[2:]) / 2


class RoadBoTSORT(BOTSORT):
    def __init__(self, confidence):
        super().__init__(SimpleNamespace(
            track_high_thresh=confidence, track_low_thresh=confidence * 0.5,
            new_track_thresh=confidence, track_buffer=15, match_thresh=0.8,
            fuse_score=False, gmc_method="none", proximity_thresh=0.5,
            appearance_thresh=0.8, with_reid=False,
        ))
        self.appearance = {}
        self.frame = None

    def get_dists(self, tracks, detections):
        costs = super().get_dists(tracks, detections)
        for row, track in enumerate(tracks):
            for col, detection in enumerate(detections):
                if track.cls != detection.cls:
                    costs[row, col] = 1
        return costs

    def _post_first_association(self, pool, detections, u_track, u_detection, activated, refind):
        # A fixed camera can observe disjoint boxes at low frame rates. Reconnect
        # only recent, same-class candidates with a unique visual match both ways.
        costs = np.full((len(u_track), len(u_detection)), -1.0)
        for row, index in enumerate(u_track):
            track = pool[index]
            prev = self.appearance.get(track.track_id)
            if prev is None or self.frame_id - prev[0] > 3 or prev[2] is None:
                continue
            _, last_box, last_patch = prev
            size = np.maximum(last_box[2:] - last_box[:2], 1)
            for col, det_index in enumerate(u_detection):
                detection = detections[det_index]
                if detection.cls != track.cls:
                    continue
                box = detection.xyxy
                ratio = (box[2:] - box[:2]) / size
                if (np.any(ratio < 0.65) or np.any(ratio > 1.55)
                        or np.linalg.norm((center(box) - center(last_box)) / size) > 3.5):
                    continue
                current = patch(self.frame, box)
                if current is not None and np.std(last_patch) >= 8 and np.std(current) >= 8:
                    costs[row, col] = cv2.matchTemplate(current, last_patch, cv2.TM_CCOEFF_NORMED)[0, 0]
        pairs = []
        for row, col in zip(*np.where(costs >= 0.86)):
            if np.count_nonzero(costs[row] > costs[row, col] - 0.08) == 1 and np.count_nonzero(
                costs[:, col] > costs[row, col] - 0.08
            ) == 1:
                pairs.append((u_track[row], u_detection[col]))
        self._apply_matches(pairs, pool, detections, activated, refind)
        matched_tracks = {i for i, _ in pairs}
        matched_detections = {j for _, j in pairs}
        return [i for i in u_track if i not in matched_tracks], [
            j for j in u_detection if j not in matched_detections]

    def assign(self, detections, frame):
        values = np.asarray(
            [(*d.box, d.confidence, d.class_id) for d in detections], dtype=np.float32
        ).reshape(-1, 6)
        self.frame = frame
        rows = self.update(Boxes(values, frame.shape[:2]), frame)
        self.frame = None
        ids = {int(r[7]): int(r[4]) for r in rows}
        for index, track_id in ids.items():
            box = values[index, :4].copy()
            self.appearance[track_id] = (self.frame_id, box, patch(frame, box))
        self.appearance = {
            i: item for i, item in self.appearance.items() if self.frame_id - item[0] <= 3
        }
        return ids


class Trails:
    def __init__(self, max_points=TRAIL_POINTS):
        self.max_points = max_points
        self.points = {}

    def update(self, detections, ids, alive):
        self.points = {key: value for key, value in self.points.items() if key in alive}
        for index, track_id in ids.items():
            x1, _, x2, y2 = detections[index].box
            self.points.setdefault(track_id, deque(maxlen=self.max_points)).append(((x1+x2)/2, y2))
        return self.points
