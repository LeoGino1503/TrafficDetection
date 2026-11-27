import time
import threading

from src.visualization.drawer import Drawer


class DrawWorker:

    def __init__(self, shared):

        self.shared = shared

        self.drawer = Drawer()

        self.last_frame_id = -1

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

                frame = self.shared.frame
                detections = self.shared.detections
                frame_id = self.shared.frame_id

                if frame is not None:
                    frame = frame.copy()
                    detections = list(detections)

            if frame is not None and frame_id != self.last_frame_id:

                frame = self.drawer.draw(
                    frame,
                    detections
                )

                with self.shared.lock:
                    self.shared.drawn_frame = frame

                self.last_frame_id = frame_id

            else:
                time.sleep(0.001)

        print("[DRAW] Stopped")

    def stop(self):

        if self.thread.is_alive():
            self.thread.join(timeout=5)