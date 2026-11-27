import time
import threading


class InferenceWorker:

    def __init__(self, shared, model, max_fps):

        self.shared = shared
        self.model = model
        self.min_inference_interval = 1.0 / max_fps

        self.last_frame_id = -1

        self.thread = threading.Thread(
            target=self._run,
            name="Inference",
            daemon=True
        )

    def start(self):
        self.thread.start()

    def _run(self):

        print("[INFERENCE] Started")

        fps_count = 0
        fps_start = time.perf_counter()

        inference_fps = 0.0
        last_inference_time = 0.0

        while self.shared.running:

            # Get latest frame
            with self.shared.lock:

                frame = self.shared.frame
                frame_id = self.shared.frame_id

                if frame is not None:
                    frame = frame.copy()

            if frame is None or frame_id == self.last_frame_id:

                time.sleep(0.001)
                continue

            now = time.perf_counter()
            remaining = self.min_inference_interval - (
                now - last_inference_time
            )

            if remaining > 0:
                time.sleep(remaining)
                continue

            self.last_frame_id = frame_id

            try:

                start = time.perf_counter()
                last_inference_time = start

                detections = self.model.predict(frame)

                inference_ms = (
                    time.perf_counter() - start
                ) * 1000

                # FPS
                fps_count += 1

                elapsed = time.perf_counter() - fps_start

                if elapsed >= 1.0:

                    inference_fps = fps_count / elapsed

                    fps_count = 0
                    fps_start = time.perf_counter()

                # Publish
                with self.shared.lock:

                    self.shared.result_frame = frame

                    self.shared.detections = detections

                    self.shared.result_id = frame_id

                    self.shared.inference_ms = inference_ms

                    self.shared.inference_fps = inference_fps

            except Exception as e:

                print("[INFERENCE ERROR]", e)

                time.sleep(0.01)

        print("[INFERENCE] Stopped")

    def stop(self):

        if self.thread.is_alive():
            self.thread.join(timeout=10)