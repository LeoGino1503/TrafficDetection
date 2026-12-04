import math
import threading
import time


class InferenceWorker:

    def __init__(self, shared, model, max_fps, roi_jobs=()):

        self.shared = shared
        self.model = model
        self.min_inference_interval = 1.0 / max_fps
        self.roi_jobs = roi_jobs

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

        if self.roi_jobs:
            self._run_rois()
        else:
            self._run_full_frame()

        print("[INFERENCE] Stopped")

    def _run_full_frame(self):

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

    def _run_rois(self):

        predict = getattr(self.model, "predict_detections", self.model.predict)
        deadlines = [0.0] * len(self.roi_jobs)
        results = [[] for _ in self.roi_jobs]
        previous_shape = None
        fps_start = time.perf_counter()
        fps_count = 0
        inference_fps = 0.0

        while self.shared.running:
            now = time.perf_counter()
            due = [index for index, deadline in enumerate(deadlines) if now >= deadline]
            if not due:
                time.sleep(min(min(deadlines) - now, 0.01))
                continue

            with self.shared.lock:
                frame_id = self.shared.frame_id
                frame = self.shared.frame

            if frame is None or frame_id == self.last_frame_id:
                time.sleep(0.001)
                continue

            self.last_frame_id = frame_id
            if frame.shape != previous_shape:
                results = [[] for _ in self.roi_jobs]
                previous_shape = frame.shape

            inference_ms = None
            for index in due:
                if not self.shared.running:
                    break
                roi, tracker = self.roi_jobs[index]
                interval = 1.0 / roi.target_fps
                start = time.perf_counter()
                try:
                    detections = roi.predict(frame, predict)
                    if tracker is not None:
                        detections = tracker.update_detections(detections, frame)
                    results[index] = detections
                    inference_ms = (time.perf_counter() - start) * 1000
                    fps_count += 1
                except Exception as error:
                    results[index] = []
                    print(f"[INFERENCE ERROR] {roi.name}: {error}")
                finally:
                    end = time.perf_counter()
                    deadline = deadlines[index] or now
                    missed = math.floor((end - deadline) / interval)
                    deadlines[index] = deadline + (missed + 1) * interval

            elapsed = time.perf_counter() - fps_start
            if elapsed >= 1.0:
                inference_fps = fps_count / elapsed
                fps_count = 0
                fps_start += elapsed

            with self.shared.lock:
                self.shared.result_frame = frame
                self.shared.detections = [item for region in results for item in region]
                self.shared.result_id = frame_id
                if inference_ms is not None:
                    self.shared.inference_ms = inference_ms
                self.shared.inference_fps = inference_fps

    def stop(self):

        if self.thread.is_alive():
            self.thread.join(timeout=10)
