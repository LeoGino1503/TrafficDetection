from collections import deque
from dataclasses import dataclass, field
from math import hypot


@dataclass
class TrackState:
    track_id: int
    class_id: int

    trail_points: deque = field(
        default_factory=lambda: deque(maxlen=100)
    )

    last_seen_frame: int = 0
    missing_frames: int = 0
    outside_frames: int = 0

    last_position: tuple = None


class TrailManager:

    def __init__(
        self,
        max_points=100,
        min_distance=5,
        max_sampling_distance=50,
        missing_retention_frames=60,
        outside_confirm_frames=3,
        screen_margin=20,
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

        if not state.trail_points:

            state.trail_points.append(point)

        else:

            last_point = state.trail_points[-1]

            dist = self.distance(
                last_point,
                point
            )

            if dist >= self.min_distance:

                state.trail_points.append(point)

        state.last_position = point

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
