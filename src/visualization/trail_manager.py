import math
from collections import deque


class TrailManager:
    """Keep missed tracks until exit is confirmed or their retention expires."""

    def __init__(
        self,
        max_points_per_track=200,
        min_point_distance=5,
        adaptive_sampling=True,
        max_sampling_distance=15,
        screen_margin=20,
        outside_confirm_frames=3,
        lost_retention_frames=60,
        class_change_confirm_frames=3,
        allow_class_change=False
    ):
        self.max_points_per_track = int(max_points_per_track)
        self.min_point_distance = float(min_point_distance)
        self.adaptive_sampling = bool(adaptive_sampling)
        self.max_sampling_distance = float(max_sampling_distance)
        self.screen_margin = int(screen_margin)
        self.outside_confirm_frames = int(outside_confirm_frames)
        self.lost_retention_frames = int(lost_retention_frames)
        self.class_change_confirm_frames = int(class_change_confirm_frames)
        self.allow_class_change = bool(allow_class_change)
        self.trails = {}
        self._current_trail_keys = {}
        self._next_generation = 0
        self._exited_track_ids = {}

        if self.max_points_per_track <= 0:
            raise ValueError("max_points_per_track must be greater than zero")
        if self.min_point_distance <= 0:
            raise ValueError("min_point_distance must be greater than zero")
        if self.max_sampling_distance < self.min_point_distance:
            raise ValueError(
                "max_sampling_distance must be at least min_point_distance"
            )
        if self.screen_margin < 0:
            raise ValueError("screen_margin cannot be negative")
        if self.outside_confirm_frames <= 0:
            raise ValueError("outside_confirm_frames must be greater than zero")
        if self.lost_retention_frames <= 0:
            raise ValueError("lost_retention_frames must be greater than zero")
        if self.class_change_confirm_frames <= 0:
            raise ValueError(
                "class_change_confirm_frames must be greater than zero"
            )

    def prune(self, frame_number):
        expired_keys = []
        for trail_key, trail in self.trails.items():
            if (
                frame_number - trail["last_update_frame"]
                > self.lost_retention_frames
            ):
                expired_keys.append(trail_key)
        for trail_key in expired_keys:
            self._remove_trail(trail_key)

        for trail in self.trails.values():
            if trail["last_update_frame"] < frame_number:
                if trail["state"] in {"active", "class_mismatch"}:
                    trail["state"] = "lost"
                if (
                    trail["pending_class_frame"] is not None
                    and frame_number - trail["pending_class_frame"] > 1
                ):
                    self._clear_pending_class(trail)

        expired_ids = [
            track_id
            for track_id, exited_frame in self._exited_track_ids.items()
            if frame_number - exited_frame > self.lost_retention_frames
        ]
        for track_id in expired_ids:
            del self._exited_track_ids[track_id]

    def update(
        self,
        track_id,
        box,
        class_id,
        frame_width,
        frame_height,
        frame_number,
        class_name=None
    ):
        track_id = int(track_id)
        outside = self._outside_screen(box, frame_width, frame_height)
        if track_id in self._exited_track_ids:
            if outside:
                self._exited_track_ids[track_id] = frame_number
                return None
            del self._exited_track_ids[track_id]

        class_id = int(class_id)
        trail_key = self._current_trail_keys.get(track_id)
        trail = self.trails.get(trail_key)
        if trail is None:
            return self._start_trail(
                track_id,
                box,
                class_id,
                class_name,
                frame_width,
                frame_height,
                frame_number
            )

        if trail["class_id"] != class_id:
            return self._handle_class_mismatch(
                trail_key,
                trail,
                box,
                class_id,
                class_name,
                frame_width,
                frame_height,
                frame_number
            )

        self._clear_pending_class(trail)
        return self._update_trail(
            trail_key,
            trail,
            box,
            frame_width,
            frame_height,
            frame_number
        )

    def get_current_trail(self, track_id):
        trail_key = self._current_trail_keys.get(int(track_id))
        return self.trails.get(trail_key)

    def _start_trail(
        self,
        track_id,
        box,
        class_id,
        class_name,
        frame_width,
        frame_height,
        frame_number
    ):
        self._next_generation += 1
        trail_key = (track_id, self._next_generation)
        trail = {
            "track_id": track_id,
            "generation": self._next_generation,
            "class_id": class_id,
            "class_name": class_name,
            "points": deque(maxlen=self.max_points_per_track),
            "last_update_frame": frame_number,
            "state": "active",
            "last_observed_center": None,
            "last_observed_frame": None,
            "outside_count": 0,
            "pending_class_id": None,
            "pending_class_name": None,
            "pending_class_count": 0,
            "pending_class_frame": None
        }
        self.trails[trail_key] = trail
        self._current_trail_keys[track_id] = trail_key
        return self._update_trail(
            trail_key,
            trail,
            box,
            frame_width,
            frame_height,
            frame_number
        )

    def _handle_class_mismatch(
        self,
        trail_key,
        trail,
        box,
        class_id,
        class_name,
        frame_width,
        frame_height,
        frame_number
    ):
        is_consecutive = (
            trail["pending_class_id"] == class_id
            and trail["pending_class_frame"] == frame_number - 1
        )
        if is_consecutive:
            trail["pending_class_count"] += 1
        else:
            trail["pending_class_id"] = class_id
            trail["pending_class_name"] = class_name
            trail["pending_class_count"] = 1
        trail["pending_class_frame"] = frame_number
        trail["state"] = "class_mismatch"

        if trail["pending_class_count"] < self.class_change_confirm_frames:
            return None

        if self.allow_class_change:
            trail["state"] = "superseded"
            self._clear_pending_class(trail)
        else:
            self._remove_trail(trail_key)

        if self._current_trail_keys.get(trail["track_id"]) == trail_key:
            del self._current_trail_keys[trail["track_id"]]

        return self._start_trail(
            trail["track_id"],
            box,
            class_id,
            class_name,
            frame_width,
            frame_height,
            frame_number
        )

    def _update_trail(
        self,
        trail_key,
        trail,
        box,
        frame_width,
        frame_height,
        frame_number
    ):
        previous_frame = trail["last_update_frame"]
        trail["last_update_frame"] = frame_number
        trail["state"] = "active"

        if self._outside_screen(box, frame_width, frame_height):
            if frame_number - previous_frame > 1:
                trail["outside_count"] = 0
            trail["outside_count"] += 1
            if trail["outside_count"] >= self.outside_confirm_frames:
                self._remove_trail(trail_key)
                self._exited_track_ids[trail["track_id"]] = frame_number
                return None
            return trail

        trail["outside_count"] = 0
        center = (
            int((box[0] + box[2]) / 2),
            int((box[1] + box[3]) / 2)
        )
        self._append_point(trail, center, frame_number)
        return trail

    def _remove_trail(self, trail_key):
        trail = self.trails.pop(trail_key, None)
        if (
            trail is not None
            and self._current_trail_keys.get(trail["track_id"]) == trail_key
        ):
            del self._current_trail_keys[trail["track_id"]]

    @staticmethod
    def _clear_pending_class(trail):
        trail["pending_class_id"] = None
        trail["pending_class_name"] = None
        trail["pending_class_count"] = 0
        trail["pending_class_frame"] = None

    def _outside_screen(self, box, frame_width, frame_height):
        margin = self.screen_margin
        return (
            box[2] < -margin
            or box[0] > frame_width + margin
            or box[3] < -margin
            or box[1] > frame_height + margin
        )

    def _append_point(self, trail, center, frame_number):
        previous_center = trail["last_observed_center"]
        previous_frame = trail["last_observed_frame"]
        if previous_center is None:
            trail["points"].append(center)
        else:
            observed_distance = math.dist(center, previous_center)
            elapsed_frames = max(1, frame_number - previous_frame)
            speed = observed_distance / elapsed_frames

            if self.adaptive_sampling:
                threshold = max(
                    self.min_point_distance,
                    self.max_sampling_distance
                    / (1 + speed / self.min_point_distance)
                )
            else:
                threshold = self.min_point_distance

            last_stored = trail["points"][-1]
            distance = math.dist(center, last_stored)
            if distance >= threshold:
                steps = min(
                    8,
                    max(1, math.ceil(distance / self.max_sampling_distance))
                )
                for step in range(1, steps + 1):
                    fraction = step / steps
                    point = (
                        round(last_stored[0] + (center[0] - last_stored[0]) * fraction),
                        round(last_stored[1] + (center[1] - last_stored[1]) * fraction)
                    )
                    if point != trail["points"][-1]:
                        trail["points"].append(point)

        trail["last_observed_center"] = center
        trail["last_observed_frame"] = frame_number
