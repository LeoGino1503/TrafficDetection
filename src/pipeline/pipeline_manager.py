import threading
import time

from src.core.shared_data import SharedData
from src.capture.rtsp_reader import RTSPReader
from src.inference.inference_factory import InferenceFactory
from src.inference.roi import load_rois
from src.tracking.object_tracker import ObjectTracker

from src.monitor import SystemMonitor
from src.workers.inference_worker import InferenceWorker
from src.workers.draw_worker import DrawWorker

from src.visualization.display import Display


class PipelineManager:

    def __init__(self, settings):

        self.settings = settings
        self.shared = SharedData()

        print("[PIPELINE] Initializing inference backend...")

        self.model = InferenceFactory.create(settings)
        rois = load_rois()
        roi_trackers = [
            ObjectTracker(settings.tracking_model, device="cuda:0")
            if settings.tracking_enabled else None
            for roi in rois
        ]

        self.camera = RTSPReader(
            settings,
            self.shared
        )

        self.inference_worker = InferenceWorker(
            self.shared,
            self.model,
            settings.inference_fps,
            roi_jobs=list(zip(rois, roi_trackers, strict=True)),
        )

        self.draw_worker = DrawWorker(
            self.shared,
            settings,
            rois=rois,
        )

        self.display = Display(settings)
        self.monitor = SystemMonitor(gpu_id=0)
        self.monitor_thread = threading.Thread(
            target=self._monitor_loop,
            name="System-Monitor",
            daemon=True
        )

    def _monitor_loop(self):

        try:

            while self.shared.running:

                metrics = self.monitor.update()
                self.monitor.print_metrics(metrics)

                time.sleep(1.0)

        finally:

            self.monitor.close()

    def start(self):

        print("[PIPELINE] Starting application...")

        try:

            self.monitor_thread.start()

            # Thread 1: RTSP
            self.camera.start()

            # Thread 2: Inference
            self.inference_worker.start()

            # Thread 3: Draw
            self.draw_worker.start()

            # Main Thread: Display
            print("[PIPELINE] Starting Display on Main Thread")

            self.display.run(self.shared)

        except KeyboardInterrupt:

            print("[PIPELINE] Keyboard interrupt")

        finally:

            self.stop()

    def stop(self):

        print("[PIPELINE] Stopping application...")

        with self.shared.lock:
            self.shared.running = False

        self.camera.stop()
        self.inference_worker.stop()
        self.draw_worker.stop()

        if self.monitor_thread is not None and self.monitor_thread.is_alive():
            self.monitor_thread.join(timeout=2)

        print("[PIPELINE] Application stopped")
