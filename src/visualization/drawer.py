import colorsys
from collections import deque

import cv2


class Drawer:

    def __init__(
        self,
        trail_enabled=True,
        trail_length=30,
        trail_thickness=2
    ):
        self.trail_enabled = trail_enabled
        self.trail_length = max(1, int(trail_length))
        self.trail_thickness = max(1, int(trail_thickness))
        self.trails = {}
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

    def draw(self, frame, detections):

        self.frame_count += 1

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

            if self.trail_enabled and track_id is not None:
                track_id = int(track_id)

                if track_id not in self.trails:
                    self.trails[track_id] = {
                        "points": deque(maxlen=self.trail_length),
                        "last_seen": self.frame_count,
                        "class_id": class_id
                    }

                trail = self.trails[track_id]
                trail["last_seen"] = self.frame_count
                trail["class_id"] = class_id
                trail["points"].append((
                    (x1 + x2) // 2,
                    (y1 + y2) // 2
                ))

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
            self._draw_trails(frame)
            self._cleanup_trails()

        return frame

    def _draw_trails(self, frame):

        for trail in self.trails.values():
            points = list(trail["points"])

            if len(points) < 2:
                continue

            color = self.class_color(trail["class_id"])

            for index in range(1, len(points)):
                alpha = 0.25 + 0.75 * index / (len(points) - 1)
                faded_color = tuple(
                    int(channel * alpha)
                    for channel in color
                )

                cv2.line(
                    frame,
                    points[index - 1],
                    points[index],
                    faded_color,
                    self.trail_thickness,
                    cv2.LINE_AA
                )

    def _cleanup_trails(self):

        expired_track_ids = [
            track_id
            for track_id, trail in self.trails.items()
            if self.frame_count - trail["last_seen"] > self.trail_length
        ]

        for track_id in expired_track_ids:
            del self.trails[track_id]