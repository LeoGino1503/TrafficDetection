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
        last_result_frame_id = -1

        while self.shared.running:

            now = time.perf_counter()
            remaining = self.min_inference_interval - (
                now - last_inference_time
            )

            if remaining > 0:
                time.sleep(remaining)
                continue

            with self.shared.lock:
                frame = self.shared.frame
                frame_id = self.shared.frame_id
                history = [
                    gray
                    for source_id, gray in self.shared.flow_frames
                    if last_result_frame_id < source_id < frame_id
                ]

            if frame is None or frame_id == self.last_frame_id:
                time.sleep(0.001)
                continue

            # A gap larger than the buffer cannot be traversed frame by frame.
            consecutive = (
                last_result_frame_id >= 0
                and len(history) == frame_id - last_result_frame_id - 1
            )
            self.last_frame_id = frame_id

            try:

                start = time.perf_counter()
                last_inference_time = start

                frame = frame.copy()
                if history and consecutive:
                    detections = self.model.predict(
                        frame, intermediate_frames=history
                    )
                else:
                    detections = self.model.predict(frame)
                last_result_frame_id = frame_id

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
                    self.shared.pending_trail_updates.append((frame.shape, detections))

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
