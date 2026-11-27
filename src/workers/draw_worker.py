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

                if frame is not None:
                    frame = frame.copy()
                    detections = list(detections)

            if frame is not None and result_id != self.last_result_id:

                frame = self.drawer.draw(
                    frame,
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