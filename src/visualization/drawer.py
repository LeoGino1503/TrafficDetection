import colorsys
from itertools import islice

import cv2

from src.visualization.trail_manager import TrailManager


class Drawer:

    def __init__(
        self,
        trail_enabled=True,
        trail_length=30,
        trail_thickness=2,
        max_points_per_track=None,
        min_point_distance=5,
        adaptive_sampling=True,
        max_sampling_distance=15,
        screen_margin=20,
        outside_confirm_frames=3,
        lost_retention_frames=3,
        class_change_confirm_frames=3,
        allow_class_change=False
    ):
        self.trail_enabled = trail_enabled
        self.trail_length = max(1, int(trail_length))
        self.trail_thickness = max(1, int(trail_thickness))
        self.trail_manager = TrailManager(
            max_points_per_track=(
                self.trail_length
                if max_points_per_track is None
                else max_points_per_track
            ),
            min_point_distance=min_point_distance,
            adaptive_sampling=adaptive_sampling,
            max_sampling_distance=max_sampling_distance,
            screen_margin=screen_margin,
            outside_confirm_frames=outside_confirm_frames,
            lost_retention_frames=lost_retention_frames,
            class_change_confirm_frames=class_change_confirm_frames,
            allow_class_change=allow_class_change
        )
        self.trails = self.trail_manager.trails
        self.frame_count = 0

    @staticmethod
    def class_color(class_id):

        hue = (class_id * 0.618033988749895) % 1.0
        red, green, blue = colorsys.hsv_to_rgb(hue, 0.85, 1.0)

        return (
            int(blue * 255),
            int(green * 255),
            int(red * 255)
        )

    def update_trails(self, frame_shape, detections):
        self.frame_count += 1
        if not self.trail_enabled:
            return {}

        frame_height, frame_width = frame_shape[:2]
        tracked = [d for d in detections if len(d) == 7]
        current_classes = {int(d[6]): int(d[5]) for d in tracked}
        self.trail_manager.prune(self.frame_count, current_classes)
        for x1, y1, x2, y2, _, class_id, track_id in tracked:
            self.trail_manager.update(
                track_id, (int(x1), int(y1), int(x2), int(y2)), class_id,
                frame_width, frame_height, self.frame_count,
            )
        self.trail_manager.prune_missing_exits(self.frame_count, current_classes)
        return current_classes

    def draw(self, frame, detections):
        detections = tuple(detections)
        current_classes = self.update_trails(frame.shape, detections)
        for detection in detections:

            if len(detection) == 7:
                (
                    x1, y1, x2, y2,
                    confidence, class_id, track_id
                ) = detection
            elif len(detection) == 6:
                (
                    x1, y1, x2, y2,
                    confidence, class_id
                ) = detection
                track_id = None
            else:
                raise ValueError(
                    "Detection must contain 6 or 7 values"
                )

            x1 = int(x1)
            y1 = int(y1)
            x2 = int(x2)
            y2 = int(y2)

            class_id = int(class_id)

            color = self.class_color(class_id)

            if track_id is not None:
                track_id = int(track_id)

            label = (
                f"ID {track_id} | Class {class_id}: {confidence:.2f}"
                if track_id is not None
                else f"Class {class_id}: {confidence:.2f}"
            )

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            thickness = 2
            padding = 4
            (text_width, text_height), baseline = cv2.getTextSize(
                label,
                font,
                font_scale,
                thickness
            )

            frame_height, frame_width = frame.shape[:2]
            label_x = max(
                0,
                min(x1, frame_width - text_width - padding * 2)
            )
            label_y = y1 - 8

            if label_y - text_height - padding < 0:
                label_y = min(
                    frame_height - baseline - padding,
                    y1 + text_height + padding * 2
                )

            cv2.rectangle(
                frame,
                (label_x, label_y - text_height - padding),
                (
                    label_x + text_width + padding * 2,
                    label_y + baseline + padding
                ),
                color,
                -1
            )

            cv2.putText(
                frame,
                label,
                (label_x + padding, label_y),
                font,
                font_scale,
                (255, 255, 255),
                thickness
            )

        if self.trail_enabled:
            self._draw_trails(frame, current_classes)

        return frame

    def _draw_trails(self, frame, current_classes):

        frame_height, frame_width = frame.shape[:2]
        for trail in self.trails.values():
            current_class = current_classes.get(trail["track_id"])
            if current_class is not None and current_class != trail["class_id"]:
                continue

            points = trail["points"]

            if len(points) < 2:
                continue

            color = self.class_color(trail["class_id"])
            point_count = len(points)

            for index, (start, end) in enumerate(
                zip(points, islice(points, 1, None)),
                start=1
            ):
                alpha = 0.25 + 0.75 * index / (point_count - 1)
                faded_color = tuple(
                    int(channel * alpha)
                    for channel in color
                )
                visible, start, end = cv2.clipLine(
                    (0, 0, frame_width, frame_height),
                    start,
                    end
                )
                if not visible:
                    continue

                cv2.line(
                    frame,
                    start,
                    end,
                    faded_color,
                    self.trail_thickness,
                    cv2.LINE_AA
                )
