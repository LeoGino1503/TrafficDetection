from src.core.shared_data import SharedData
from src.capture.rtsp_reader import RTSPReader
from src.inference.inference_factory import InferenceFactory

from src.workers.inference_worker import InferenceWorker
from src.workers.draw_worker import DrawWorker

from src.visualization.display import Display


class PipelineManager:

    def __init__(self, settings):

        self.settings = settings
        self.shared = SharedData()

        print("[PIPELINE] Initializing inference backend...")

        self.model = InferenceFactory.create(settings)

        self.camera = RTSPReader(
            settings,
            self.shared
        )

        self.inference_worker = InferenceWorker(
            self.shared,
            self.model
        )

        self.draw_worker = DrawWorker(
            settings,
            self.shared
        )

        self.display = Display(settings)

    def start(self):

        print("[PIPELINE] Starting application...")

        try:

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

        print("[PIPELINE] Application stopped")