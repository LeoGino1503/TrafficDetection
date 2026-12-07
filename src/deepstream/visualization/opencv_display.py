import time

import cv2
import numpy as np

from threading import Lock

from src.deepstream.visualization.metrics_overlay import (
    MetricsOverlay
)

class OpenCVDisplay:

    WINDOW_NAME = "Traffic Monitoring"

    BUTTON_SIZE = 44
    BUTTON_SPACING = 8
    MARGIN = 15

    def __init__(self, roi_manager, display_fps=30):

        if display_fps <= 0:
            raise ValueError("DISPLAY_FPS must be greater than 0")

        self.frame_interval = 1.0 / display_fps
        self.next_render_at = 0.0

        self.roi_manager = roi_manager
        self.is_applying = False

        self.width = 1280
        self.height = 720

        self.mode = None

        self.points = []
        self.mouse_position = None
        self.hover_button = None

        self.apply_requested = False

        self.message = ""
        self.message_until = 0.0

        self.latest_frame = None
        self.frame_lock = Lock()

        self.buttons = {}

        self.metrics_store = None

        self.resource_monitor = None

        self.metrics_overlay = None

        self.frame_sequence = 0

        self.last_displayed_sequence = -1

        cv2.namedWindow(
            self.WINDOW_NAME,
            cv2.WINDOW_AUTOSIZE
        )

        cv2.setMouseCallback(
            self.WINDOW_NAME,
            self.on_mouse
        )

    # =========================================
    # Latest frame buffer
    # =========================================

    def publish(self, frame):

        with self.frame_lock:

            self.latest_frame = frame

            self.frame_sequence += 1

    def get_frame(self):

        with self.frame_lock:

            return self.latest_frame

    # =========================================
    # Coordinate mapping
    # =========================================

    def normalize(self, x, y):

        return [
            x / self.width,
            y / self.height
        ]

    def to_pixels(self, points):

        return np.array(
            [
                [
                    min(self.width - 1, int(x * self.width)),
                    min(self.height - 1, int(y * self.height))
                ]
                for x, y in points
            ],
            dtype=np.int32
        )

    # =========================================
    # Notification
    # =========================================

    def notify(self, message):

        self.message = message
        self.message_until = time.monotonic() + 4.0

    # =========================================
    # Draw button icons
    # =========================================

    def draw_icon(self, frame, name, cx, cy):

        color = (255, 255, 255)
        thickness = 2

        if name == "draw":

            points = np.array(
                [
                    [cx - 12, cy - 8],
                    [cx + 5, cy - 12],
                    [cx + 12, cy + 8],
                    [cx - 10, cy + 10]
                ],
                dtype=np.int32
            )

            cv2.polylines(
                frame,
                [points],
                True,
                color,
                thickness,
                cv2.LINE_AA
            )

            for point in points:

                cv2.circle(
                    frame,
                    tuple(point),
                    2,
                    color,
                    -1,
                    cv2.LINE_AA
                )

            # Plus sign
            cv2.line(
                frame,
                (cx - 4, cy),
                (cx + 4, cy),
                color,
                2,
                cv2.LINE_AA
            )

            cv2.line(
                frame,
                (cx, cy - 4),
                (cx, cy + 4),
                color,
                2,
                cv2.LINE_AA
            )

        elif name == "delete":

            # Trash body
            cv2.rectangle(
                frame,
                (cx - 8, cy - 6),
                (cx + 8, cy + 12),
                color,
                thickness,
                cv2.LINE_AA
            )

            # Trash lid
            cv2.line(
                frame,
                (cx - 11, cy - 10),
                (cx + 11, cy - 10),
                color,
                thickness,
                cv2.LINE_AA
            )

            cv2.rectangle(
                frame,
                (cx - 4, cy - 14),
                (cx + 4, cy - 10),
                color,
                thickness
            )

            for offset in (-3, 3):

                cv2.line(
                    frame,
                    (cx + offset, cy - 3),
                    (cx + offset, cy + 8),
                    color,
                    1,
                    cv2.LINE_AA
                )

        elif name == "apply":

            # Check icon
            cv2.line(
                frame,
                (cx - 10, cy),
                (cx - 3, cy + 8),
                color,
                3,
                cv2.LINE_AA
            )

            cv2.line(
                frame,
                (cx - 3, cy + 8),
                (cx + 12, cy - 10),
                color,
                3,
                cv2.LINE_AA
            )

    # =========================================
    # Vertical toolbar
    # =========================================

    def draw_toolbar(self, frame):

        size = self.BUTTON_SIZE

        x = self.width - size - self.MARGIN

        names = ["draw", "delete", "apply"]

        self.buttons.clear()

        for index, name in enumerate(names):

            y = self.MARGIN + index * (
                size + self.BUTTON_SPACING
            )

            self.buttons[name] = (
                x, y, x + size, y + size
            )

            color = (40, 40, 40)

            if self.is_applying:
                color = (60, 60, 60)

            if self.hover_button == name:
                color = (85, 85, 85)

            if self.mode == name:

                if name == "draw":
                    color = (200, 100, 20)

                elif name == "delete":
                    color = (40, 40, 200)

            if name == "apply":
                color = (40, 130, 40)

            region = frame[
                y:y + size,
                x:x + size
            ]

            overlay = np.full_like(region, color)

            cv2.addWeighted(
                overlay,
                0.85,
                region,
                0.15,
                0,
                region
            )

            cv2.rectangle(
                frame,
                (x, y),
                (x + size, y + size),
                (110, 110, 110),
                1,
                cv2.LINE_AA
            )

            self.draw_icon(
                frame,
                name,
                x + size // 2,
                y + size // 2
            )

        self.draw_tooltip(frame)

    # =========================================
    # Tooltip
    # =========================================

    def draw_tooltip(self, frame):

        if not self.hover_button:
            return

        labels = {
            "draw": "Draw ROI",
            "delete": "Delete ROI",
            "apply": "Apply configuration"
        }

        text = labels[self.hover_button]

        x1, y1, _, _ = self.buttons[
            self.hover_button
        ]

        (tw, th), _ = cv2.getTextSize(
            text,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            1
        )

        tx = x1 - tw - 20
        ty = y1 + 25

        cv2.rectangle(
            frame,
            (tx - 5, ty - th - 5),
            (tx + tw + 5, ty + 5),
            (30, 30, 30),
            -1
        )

        cv2.putText(
            frame,
            text,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    # =========================================
    # Button hit test
    # =========================================

    def get_button(self, x, y):

        for name, rect in self.buttons.items():

            x1, y1, x2, y2 = rect

            if x1 <= x < x2 and y1 <= y < y2:
                return name

        return None

    def inside_toolbar(self, x, y):

        left = (
            self.width
            - self.BUTTON_SIZE
            - self.MARGIN
        )

        bottom = (
            self.MARGIN
            + 3 * self.BUTTON_SIZE
            + 2 * self.BUTTON_SPACING
        )

        return (
            left <= x < self.width - self.MARGIN
            and self.MARGIN <= y < bottom
        )

    # =========================================
    # Mouse events
    # =========================================

    def on_mouse(self, event, x, y, flags, param):

        if self.is_applying:
            return

        self.mouse_position = (x, y)

        self.hover_button = self.get_button(x, y)

        if self.inside_toolbar(x, y):

            if event == cv2.EVENT_LBUTTONDOWN:

                if self.hover_button == "draw":

                    self.mode = "draw"
                    self.points = []

                    self.notify(
                        "Left click: Add point | Right click: Finish"
                    )

                elif self.hover_button == "delete":

                    self.mode = "delete"
                    self.points = []

                    self.notify("Click a polygon to delete")

                elif self.hover_button == "apply":

                    if self.points:
                        self.notify("Finish current polygon first")
                        return

                    self.mode = None

                    self.apply_requested = True

                    self.notify("Applying ROI configuration...")

            return

        if not (
            0 <= x < self.width
            and 0 <= y < self.height
        ):
            return

        if self.mode == "draw":

            if event == cv2.EVENT_LBUTTONDOWN:

                self.points.append(
                    self.normalize(x, y)
                )

            elif event == cv2.EVENT_RBUTTONDOWN:

                try:

                    self.roi_manager.add(self.points)

                    self.points = []
                    self.mode = None

                    self.notify("ROI created")

                except ValueError as error:

                    self.notify(str(error))

        elif self.mode == "delete":

            if event == cv2.EVENT_LBUTTONDOWN:

                nx, ny = self.normalize(x, y)

                if self.roi_manager.delete_at(nx, ny):

                    self.notify("ROI deleted")

                self.mode = None

    # =========================================
    # Draw saved polygons
    # =========================================

    def draw_rois(self, frame):

        for roi in self.roi_manager.rois:

            points = self.to_pixels(
                roi["points"]
            )

            color = tuple(roi["color"])

            thickness = 2

            if (
                self.mode == "delete"
                and self.mouse_position
            ):

                inside = cv2.pointPolygonTest(
                    points,
                    self.mouse_position,
                    False
                )

                if inside >= 0:

                    color = (0, 0, 255)
                    thickness = 4

            cv2.polylines(
                frame,
                [points],
                True,
                color,
                thickness,
                cv2.LINE_AA
            )

            center = np.mean(
                points,
                axis=0
            ).astype(int)

            cv2.putText(
                frame,
                roi["name"],
                tuple(center),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
                cv2.LINE_AA
            )

    # =========================================
    # Draw polygon preview
    # =========================================

    def draw_preview(self, frame):

        if not self.points:
            return

        points = self.to_pixels(self.points)

        color = (0, 255, 255)

        cv2.polylines(
            frame,
            [points],
            False,
            color,
            2,
            cv2.LINE_AA
        )

        for point in points:

            cv2.circle(
                frame,
                tuple(point),
                4,
                color,
                -1,
                cv2.LINE_AA
            )

        if self.mouse_position:

            cv2.line(
                frame,
                tuple(points[-1]),
                self.mouse_position,
                color,
                1,
                cv2.LINE_AA
            )

    # =========================================
    # Main display
    # =========================================

    def _render_frame(self, now):

        with self.frame_lock:

            frame = (
                self.latest_frame.copy()
                if self.latest_frame is not None
                else None
            )

            frame_sequence = self.frame_sequence

        has_frame = frame is not None

        if frame is None:

            canvas = np.zeros(
                (self.height, self.width, 3),
                dtype=np.uint8
            )

        else:

            canvas = cv2.resize(
                frame,
                (self.width, self.height),
                interpolation=cv2.INTER_LINEAR
            )

        self.draw_rois(canvas)
        self.draw_preview(canvas)
        self.draw_toolbar(canvas)

        if now < self.message_until:

            cv2.putText(
                canvas,
                self.message,
                (20, self.height - 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
                cv2.LINE_AA
            )

        if self.is_applying:
            cv2.putText(
                canvas,
                "Applying ROI configuration...",
                (20, self.height - 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
                cv2.LINE_AA
            )

        canvas = self.draw_metrics(canvas)

        cv2.imshow(
            self.WINDOW_NAME,
            canvas
        )

        if (
            has_frame
            and self.metrics_store is not None
            and frame_sequence != self.last_displayed_sequence
        ):

            self.metrics_store.mark_display_frame()

            self.last_displayed_sequence = frame_sequence

        # Collect benchmark performance metrics
        if has_frame and self.metrics_store is not None:

            self.metrics_store.sample_performance()

    def render(self):

        now = time.monotonic()

        if now >= self.next_render_at:
            self.next_render_at = now + self.frame_interval
            self._render_frame(now)

        key = cv2.waitKey(1) & 0xFF

        if key in (ord("m"), ord("M")):

            if self.metrics_overlay is not None:

                self.metrics_overlay.visible = (
                    not self.metrics_overlay.visible
                )

        elif key == ord("["):

            if self.metrics_overlay is not None:

                self.metrics_overlay.scroll_offset -= 3

        elif key == ord("]"):

            if self.metrics_overlay is not None:

                self.metrics_overlay.scroll_offset += 3

        if key == 27:

            self.mode = None
            self.points = []

        if key == ord("q"):
            return False

        if cv2.getWindowProperty(
            self.WINDOW_NAME,
            cv2.WND_PROP_VISIBLE
        ) < 1:
            return False

        return True

    def close(self):

        cv2.destroyAllWindows()

    def initialize_monitoring(
        self,
        metrics_store,
        resource_monitor
    ):

        self.metrics_store = metrics_store

        self.resource_monitor = resource_monitor

        self.metrics_overlay = MetricsOverlay(
            metrics_store=metrics_store,
            x=10,
            y=10,
            width=250,
            alpha=0.65,
            font_scale=0.43,
            line_height=18
        )

    def draw_metrics(self, frame):

        if self.metrics_overlay is None:

            return frame

        if self.resource_monitor is not None:

            snapshot = (
                self.resource_monitor.get_snapshot()
            )

            self.metrics_store.update_resources(
                snapshot
            )

        return self.metrics_overlay.draw(
            frame
        )
