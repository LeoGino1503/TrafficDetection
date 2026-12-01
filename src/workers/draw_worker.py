import time
import threading

from src.visualization.drawer import Drawer


class DrawWorker:

    def __init__(self, shared, settings=None):

        self.shared = shared

        self.drawer = Drawer(
            trail_enabled=(
                getattr(settings, "tracking_trail_enabled", True)
                if settings is not None
                else True
            ),
            trail_length=(
                getattr(settings, "tracking_trail_length", 30)
                if settings is not None
                else 30
            ),
            trail_thickness=(
                getattr(settings, "tracking_trail_thickness", 2)
                if settings is not None
                else 2
            ),
            max_points_per_track=(
                getattr(
                    settings,
                    "tracking_trail_max_points",
                    getattr(settings, "tracking_trail_length", 30)
                )
                if settings is not None
                else 30
            ),
            min_point_distance=(
                getattr(settings, "tracking_trail_min_point_distance", 5)
                if settings is not None
                else 5
            ),
            adaptive_sampling=(
                getattr(settings, "tracking_trail_adaptive_sampling", True)
                if settings is not None
                else True
            ),
            max_sampling_distance=(
                getattr(settings, "tracking_trail_max_sampling_distance", 15)
                if settings is not None
                else 15
            ),
            screen_margin=(
                getattr(settings, "tracking_trail_screen_margin", 20)
                if settings is not None
                else 20
            ),
            outside_confirm_frames=(
                getattr(
                    settings,
                    "tracking_trail_outside_confirm_frames",
                    3
                )
                if settings is not None
                else 3
            ),
            lost_retention_frames=(
                getattr(
                    settings,
                    "tracking_trail_lost_retention_frames",
                    3
                )
                if settings is not None
                else 3
            ),
            class_change_confirm_frames=(
                getattr(
                    settings,
                    "tracking_trail_class_change_confirm_frames",
                    3
                )
                if settings is not None
                else 3
            ),
            allow_class_change=(
                getattr(
                    settings,
                    "tracking_trail_allow_class_change",
                    False
                )
                if settings is not None
                else False
            )
        )

        self.last_result_id = -1

        self.thread = threading.Thread(
            target=self._run,
            name="Draw",
            daemon=True
        )

    def start(self):
        self.thread.start()

    def _run(self):

        print("[DRAW] Started")

        while self.shared.running:

            with self.shared.lock:

                frame = self.shared.result_frame
                detections = self.shared.detections
                result_id = self.shared.result_id

                if frame is not None and result_id != self.last_result_id:
                    pending = list(self.shared.pending_trail_updates)
                    self.shared.pending_trail_updates.clear()

            if frame is not None and result_id != self.last_result_id:
                # Even when rendering skips images, count each inference's IDs.
                for frame_shape, previous_detections in pending[:-1]:
                    self.drawer.update_trails(frame_shape, previous_detections)
                frame = self.drawer.draw(
                    frame.copy(),
                    detections
                )

                with self.shared.lock:
                    self.shared.drawn_frame = frame

                self.last_result_id = result_id

            else:
                time.sleep(0.001)

        print("[DRAW] Stopped")

    def stop(self):

        if self.thread.is_alive():
            self.thread.join(timeout=5)
