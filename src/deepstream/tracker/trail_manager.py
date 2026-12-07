from collections import deque
from dataclasses import dataclass, field
from math import hypot
from typing import Optional


@dataclass
class TrackState:
    track_id: int
    class_id: int
    smoothed_position: tuple = None

    trail_points: deque = field(
        default_factory=lambda: deque(maxlen=100)
    )

    last_seen_frame: int = 0
    missing_frames: int = 0
    outside_frames: int = 0

    last_position: tuple = None
    rendered_points: Optional[tuple] = None
    movement_frames: int = 0


class TrailManager:

    def __init__(
        self,
        max_points=100,
        min_distance=5,
        max_sampling_distance=50,
        missing_retention_frames=60,
        outside_confirm_frames=3,
        screen_margin=20,
        movement_confirm_frames=1,
    ):

        self.max_points = max_points
        self.min_distance = min_distance
        self.max_sampling_distance = max_sampling_distance

        self.missing_retention_frames = (
            missing_retention_frames
        )

        self.outside_confirm_frames = (
            outside_confirm_frames
        )

        self.screen_margin = screen_margin
        self.movement_confirm_frames = movement_confirm_frames

        self.tracks = {}

    @staticmethod
    def distance(p1, p2):

        return hypot(
            p2[0] - p1[0],
            p2[1] - p1[1]
        )

    def update(
        self,
        source_id,
        class_id,
        track_id,
        point,
        frame_num,
    ):

        key = (
            source_id,
            class_id,
            track_id
        )

        state = self.tracks.get(key)

        if state is None:

            state = TrackState(
                track_id=track_id,
                class_id=class_id,
                trail_points=deque(
                    maxlen=self.max_points
                )
            )

            self.tracks[key] = state

        state.missing_frames = 0
        state.outside_frames = 0
        state.last_seen_frame = frame_num

        # Adaptive EMA
        smoothed_point = self.smooth_point(
            state.smoothed_position,
            point
        )

        state.smoothed_position = smoothed_point
        state.last_position = point

        # Compare against the last accepted point so slow movement can build up.
        if not state.trail_points:
            state.trail_points.append(smoothed_point)
            return state

        last_point = state.trail_points[-1]
        if (
            self.distance(last_point, smoothed_point) < self.min_distance
            or self.distance(last_point, point) < self.min_distance
        ):
            state.movement_frames = 0
            return state

        state.movement_frames += 1
        if state.movement_frames >= self.movement_confirm_frames:
            state.trail_points.append(smoothed_point)
            state.rendered_points = None
            state.movement_frames = 0

        return state

    def mark_missing(
        self,
        source_id,
        observed_keys,
        frame_num
    ):

        expired = []

        for key, state in self.tracks.items():

            if key[0] != source_id:
                continue

            if key in observed_keys:
                continue

            state.missing_frames = (
                frame_num - state.last_seen_frame
            )
            state.movement_frames = 0

            if (
                state.missing_frames
                > self.missing_retention_frames
            ):

                expired.append(key)

        for key in expired:
            del self.tracks[key]

    def get_tracks(self, source_id):

        return {
            key: state
            for key, state in self.tracks.items()
            if key[0] == source_id
        }

    def remove(self, source_id, class_id, track_id):

        key = (
            source_id,
            class_id,
            track_id
        )

        self.tracks.pop(key, None)

    def smooth_point(self, previous, current):

        if previous is None:
            return current

        distance = self.distance(previous, current)

        # Adaptive smoothing
        if distance < 5:
            alpha = 0.15

        elif distance < 20:
            alpha = 0.4

        elif distance < 50:
            alpha = 0.7

        else:
            alpha = 0.9

        x = alpha * current[0] + (1 - alpha) * previous[0]
        y = alpha * current[1] + (1 - alpha) * previous[1]

        return (x, y)
