import time
import threading

from src.visualization.drawer import Drawer
from src.visualization.display import Display


class DrawWorker:

    def __init__(self, settings, shared):

        self.settings = settings
        self.shared = shared

        self.drawer = Drawer()
        self.display = Display(settings)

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

        self.display.open()

        last_display = None

        fps_count = 0
        fps_start = time.perf_counter()

        display_fps = 0.0

        while self.shared.running:

            with self.shared.lock:

                frame = self.shared.result_frame
                detections = self.shared.detections
                result_id = self.shared.result_id

                inference_ms = self.shared.inference_ms
                inference_fps = self.shared.inference_fps

                connected = self.shared.connected

                if frame is not None:
                    frame = frame.copy()
                    detections = list(detections)

            if frame is not None and result_id != self.last_result_id:

                self.last_result_id = result_id

                # Draw bounding boxes
                frame = self.drawer.draw(
                    frame,
                    detections
                )

                # Resize
                frame = self.display.resize(frame)

                # FPS
                fps_count += 1

                elapsed = time.perf_counter() - fps_start

                if elapsed >= 1.0:

                    display_fps = fps_count / elapsed

                    fps_count = 0
                    fps_start = time.perf_counter()

                # Overlay
                frame = self.display.overlay(
                    frame,
                    inference_fps,
                    inference_ms,
                    display_fps,
                    connected,
                    self.settings.backend
                )

                last_display = frame

            if last_display is not None:

                key = self.display.show(last_display)

                if key == ord("q"):

                    self.shared.running = False
                    break

            else:

                time.sleep(0.001)

        self.display.close()

        print("[DRAW] Stopped")

    def stop(self):

        if self.thread.is_alive():
            self.thread.join(timeout=5)