import time

from copy import deepcopy
from collections import deque
from threading import RLock


class MetricsStore:

    def __init__(self, fps_window=5.0):

        self.lock = RLock()

        self.fps_window = fps_window

        self.resources = {}

        self.pipeline = {}

        self.stages = {}

        self.rois = {}

        self.display_timestamps = deque()

        self.performance_history = deque(maxlen=18000)

        self.last_sample_time = 0.0

    # ========================================
    # RESOURCE METRICS
    # ========================================

    def update_resources(self, metrics):

        with self.lock:

            self.resources.update(metrics)

    # ========================================
    # PIPELINE METRICS
    # ========================================

    def update_pipeline(self, metrics):

        with self.lock:

            self.pipeline.update(metrics)

    # ========================================
    # STAGE LATENCY
    # ========================================

    def update_stages(self, metrics):

        with self.lock:

            self.stages.update(metrics)

    # ========================================
    # ROI METRICS
    # ========================================

    def update_rois(self, metrics):

        with self.lock:

            self.rois = deepcopy(metrics)

    # ========================================
    # DISPLAY FPS
    # ========================================

    def mark_display_frame(self):

        now = time.monotonic()

        with self.lock:

            self.display_timestamps.append(now)

            self._prune_display_timestamps(now)

    def _prune_display_timestamps(self, now):

        cutoff = now - self.fps_window

        while (
            self.display_timestamps
            and self.display_timestamps[0] < cutoff
        ):

            self.display_timestamps.popleft()

    def get_display_fps(self):

        now = time.monotonic()

        with self.lock:

            self._prune_display_timestamps(now)

            timestamps = self.display_timestamps

            if len(timestamps) < 2:

                return 0.0

            elapsed = now - timestamps[0]

            if elapsed <= 0:

                return 0.0

            return (
                len(timestamps) - 1
            ) / elapsed

    # ========================================
    # GET SNAPSHOT
    # ========================================

    def get_snapshot(self):

        with self.lock:

            pipeline = self.pipeline.copy()

            pipeline["display_fps"] = (
                self.get_display_fps()
            )

            return {

                "resources": deepcopy(
                    self.resources
                ),

                "pipeline": pipeline,

                "stages": deepcopy(
                    self.stages
                ),

                "rois": deepcopy(
                    self.rois
                )
            }

    # ========================================
    # SAMPLE PERFORMANCE METRICS
    # ========================================

    def sample_performance(self):

        now = time.monotonic()

        with self.lock:

            # Sample once per second
            if now - self.last_sample_time < 1.0:
                return

            self.last_sample_time = now

            sample = {
                "timestamp": now,

                "display_fps": self.get_display_fps(),

                "detect_fps": self.pipeline.get(
                    "detect_fps"
                ),

                "detection_latency_ms": self.stages.get(
                    "detection_latency_ms"
                )
            }

            self.performance_history.append(sample)

    # ========================================
    # GET PERFORMANCE HISTORY
    # ========================================

    def get_performance_history(self):

        with self.lock:

            return [
                item.copy()
                for item in self.performance_history
            ]