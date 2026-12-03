from collections import deque
from dataclasses import dataclass, field

import pyds


TRAIL_MAX_POINTS = 100
TRAIL_MIN_DISTANCE = 500

TRAIL_MISSING_RETENTION_FRAMES = 60
TRAIL_OUTSIDE_CONFIRM_FRAMES = 3

TRAIL_SCREEN_MARGIN = 20

MAX_LINES_PER_DISPLAY_META = 16

INVALID_TRACK_ID = 0xFFFFFFFFFFFFFFFF


@dataclass
class TrackState:
    track_id: int
    class_id: int

    trail_points: deque = field(
        default_factory=lambda: deque(
            maxlen=TRAIL_MAX_POINTS
        )
    )

    last_seen_frame: int = 0
    missing_frames: int = 0
    outside_frames: int = 0


class TrailManager:

    def __init__(self):

        self.tracks = {}

    @staticmethod
    def distance(p1, p2):

        dx = p1[0] - p2[0]
        dy = p1[1] - p2[1]

        return (dx * dx + dy * dy) ** 0.5

    def update(
        self,
        source_id,
        track_id,
        class_id,
        point,
        frame_num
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
                class_id=class_id
            )

            self.tracks[key] = state

        state.missing_frames = 0
        state.outside_frames = 0
        state.last_seen_frame = frame_num

        if not state.trail_points:

            state.trail_points.append(point)

        else:

            last_point = state.trail_points[-1]

            distance = self.distance(
                last_point,
                point
            )

            if distance >= TRAIL_MIN_DISTANCE:

                state.trail_points.append(point)

    def mark_missing(self, source_id, observed_keys, frame_num):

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
                > TRAIL_MISSING_RETENTION_FRAMES
            ):
                expired.append(key)

        for key in expired:

            del self.tracks[key]

    def remove(self, key):

        self.tracks.pop(key, None)


trail_manager = TrailManager()


def draw_trail(frame_meta, batch_meta, state):

    points = list(state.trail_points)

    if len(points) < 2:
        return

    segments = []

    for i in range(1, len(points)):

        x1, y1 = points[i - 1]
        x2, y2 = points[i]

        segments.append((x1, y1, x2, y2))

    # DeepStream giới hạn số primitive
    # trong một NvDsDisplayMeta.

    for start in range(
        0,
        len(segments),
        MAX_LINES_PER_DISPLAY_META
    ):

        chunk = segments[
            start:start + MAX_LINES_PER_DISPLAY_META
        ]

        display_meta = (
            pyds.nvds_acquire_display_meta_from_pool(
                batch_meta
            )
        )

        display_meta.num_lines = len(chunk)

        for i, segment in enumerate(chunk):

            x1, y1, x2, y2 = segment

            line = display_meta.line_params[i]

            line.x1 = int(x1)
            line.y1 = int(y1)

            line.x2 = int(x2)
            line.y2 = int(y2)

            line.line_width = 3

            line.line_color.set(
                1.0,
                1.0,
                0.0,
                1.0
            )

        pyds.nvds_add_display_meta_to_frame(
            frame_meta,
            display_meta
        )


def tracker_probe(pad, info, user_data):

    gst_buffer = info.get_buffer()

    if gst_buffer is None:
        return pyds.Gst.PadProbeReturn.OK

    batch_meta = pyds.gst_buffer_get_nvds_batch_meta(
        hash(gst_buffer)
    )

    if batch_meta is None:
        return pyds.Gst.PadProbeReturn.OK

    l_frame = batch_meta.frame_meta_list

    while l_frame is not None:

        try:

            frame_meta = pyds.NvDsFrameMeta.cast(
                l_frame.data
            )

        except StopIteration:
            break

        source_id = frame_meta.source_id
        frame_num = frame_meta.frame_num

        observed_keys = set()

        l_obj = frame_meta.obj_meta_list

        while l_obj is not None:

            try:

                obj_meta = pyds.NvDsObjectMeta.cast(
                    l_obj.data
                )

            except StopIteration:
                break

            track_id = int(obj_meta.object_id)
            class_id = int(obj_meta.class_id)

            if track_id != INVALID_TRACK_ID:

                rect = obj_meta.rect_params

                left = rect.left
                top = rect.top

                width = rect.width
                height = rect.height

                # Bottom-center
                center_x = left + width / 2
                bottom_y = top + height

                point = (
                    int(center_x),
                    int(bottom_y)
                )

                key = (
                    source_id,
                    class_id,
                    track_id
                )

                observed_keys.add(key)

                trail_manager.update(
                    source_id,
                    track_id,
                    class_id,
                    point,
                    frame_num
                )

                # Hiển thị ID
                obj_meta.text_params.display_text = (
                    f"ID: {track_id}"
                )

            try:

                l_obj = l_obj.next

            except StopIteration:
                break

        # Cập nhật trạng thái các object mất detection.
        trail_manager.mark_missing(
            source_id,
            observed_keys,
            frame_num
        )

        # Vẽ tất cả trail còn tồn tại.
        for key, state in list(
            trail_manager.tracks.items()
        ):

            if key[0] != source_id:
                continue

            draw_trail(
                frame_meta,
                batch_meta,
                state
            )

        try:

            l_frame = l_frame.next

        except StopIteration:
            break

    return pyds.Gst.PadProbeReturn.OK
