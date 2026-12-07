import time
import queue
import threading
import traceback

import gi

gi.require_version("Gst", "1.0")

from gi.repository import Gst, GLib

from src.configs.runtime import PROJECT_ROOT, read_config
from src.deepstream.pipeline import DeepStreamPipeline

from src.deepstream.roi.roi_manager import ROIManager

from src.deepstream.visualization.opencv_display import (
    OpenCVDisplay
)

from src.deepstream.monitoring.resource_monitor import (
    ResourceMonitor
)

from src.deepstream.monitoring.evidence import EvidenceRecorder

from src.deepstream.monitoring.metrics_store import (
    MetricsStore
)

from src.deepstream.monitoring.benchmark_report import (
    BenchmarkReport
)

class PipelineWorker:

    def __init__(self, manager, display, config=None, evidence=None):

        self.config = config
        self.evidence = evidence

        self.manager = manager
        self.display = display

        self.app = None

        self.commands = queue.Queue()
        self.results = queue.Queue()

        self.stop_event = threading.Event()

        self.metrics_store = None

        self.thread = threading.Thread(
            target=self.run,
            daemon=True
        )

    # ==========================================
    # Start worker
    # ==========================================

    def start(self):

        self.thread.start()

    # ==========================================
    # Start DeepStream pipeline
    # ==========================================

    def start_pipeline(self):

        print("[PIPELINE] Creating pipeline", flush=True)

        self.app = DeepStreamPipeline(
            roi_manager=self.manager,
            config=self.config,
            evidence=self.evidence
        )

        self.app.display = self.display

        self.app.metrics_store = self.metrics_store

        self.app.build()

        print("[PIPELINE] Setting PLAYING", flush=True)

        result = self.app.pipeline.set_state(
            Gst.State.PLAYING
        )

        if result == Gst.StateChangeReturn.FAILURE:

            raise RuntimeError(
                "Failed to start pipeline"
            )

        print("[PIPELINE] PLAYING requested", flush=True)

    # ==========================================
    # Stop DeepStream pipeline
    # ==========================================

    def stop_pipeline(self):

        if self.app is None:
            return

        app = self.app
        pipeline = app.pipeline

        print(
            "[STOP 1/5] Disabling inference",
            flush=True
        )

        # Prevent new inference requests
        if app.inference_probe is not None:

            app.inference_probe.enabled = False

        # Mark RTSP shutdown
        app.is_stopping = True

        # ========================================
        # Disable appsink callbacks
        # ========================================

        print(
            "[STOP 2/5] Disabling appsink",
            flush=True
        )

        sink = pipeline.get_by_name(
            "video-appsink"
        )

        if sink is not None:

            sink.set_property(
                "emit-signals", False
            )

            sink.set_property(
                "wait-on-eos", False
            )

            sink.set_property(
                "enable-last-sample", False
            )

        # ========================================
        # Stop GStreamer pipeline
        # ========================================

        print(
            "[STOP 3/5] Setting pipeline to NULL",
            flush=True
        )

        result = pipeline.set_state(
            Gst.State.NULL
        )

        if result == Gst.StateChangeReturn.FAILURE:

            raise RuntimeError(
                "Pipeline shutdown failed"
            )

        state_result, current_state, pending_state = (
            pipeline.get_state(5 * Gst.SECOND)
        )

        if (
            state_result == Gst.StateChangeReturn.FAILURE
            or current_state != Gst.State.NULL
        ):

            raise RuntimeError(
                f"Pipeline shutdown incomplete: "
                f"{current_state}"
            )

        print(
            "[PIPELINE] State NULL confirmed",
            flush=True
        )

        # ========================================
        # Release TensorRT and CUDA resources
        # ========================================

        print(
            "[STOP 4/5] Releasing inference resources",
            flush=True
        )

        app.release_inference()

        # ========================================
        # Clear application reference
        # ========================================

        self.app = None

        print(
            "[STOP 5/5] Pipeline stopped successfully",
            flush=True
        )

    # ==========================================
    # GStreamer events
    # ==========================================

    def process_events(self):

        context = GLib.MainContext.default()

        while context.pending():
            context.iteration(False)

        if self.app is None:
            return

        bus = self.app.pipeline.get_bus()

        message = bus.timed_pop_filtered(
            0,
            Gst.MessageType.ERROR |
            Gst.MessageType.EOS
        )

        if message is None:
            return

        if message.type == Gst.MessageType.ERROR:

            error, debug = message.parse_error()

            raise RuntimeError(
                f"{error}: {debug}"
            )

        if message.type == Gst.MessageType.EOS:

            raise RuntimeError("End of stream")

    # ==========================================
    # Wait for new frame
    # ==========================================

    def wait_for_frame(self, timeout=30):

        deadline = time.monotonic() + timeout

        while time.monotonic() < deadline:

            if self.stop_event.is_set():
                raise RuntimeError("Application closing")

            self.process_events()

            if self.display.get_frame() is not None:

                print(
                    "[PIPELINE] First frame received",
                    flush=True
                )

                return

            time.sleep(0.02)

        raise RuntimeError(
            "Timeout waiting for video frame"
        )

    # ==========================================
    # Clear old frame
    # ==========================================

    def clear_frame(self):

        with self.display.frame_lock:

            self.display.latest_frame = None

    def apply_config(self):

        print(
            "[APPLY] Updating Sequential ROI configuration",
            flush=True
        )

        try:

            if self.app is None:
                raise RuntimeError(
                    "Pipeline is not running"
                )

            # ========================================
            # 1. Update ROI Scheduler
            # ========================================

            self.app.update_roi_config()

            # ========================================
            # 2. Save ROI configuration
            # ========================================

            self.manager.save()

            # ========================================
            # 3. Notify GUI
            # ========================================

            self.results.put(
                (
                    True,
                    "ROI configuration updated"
                )
            )

            print(
                "[APPLY] ROI configuration saved",
                flush=True
            )

            print(
                "[APPLY] SUCCESS",
                flush=True
            )

        except Exception as error:

            traceback.print_exc()

            self.results.put(
                (
                    False,
                    f"ROI update failed: {error}"
                )
            )

    # ==========================================
    # Worker thread loop
    # ==========================================

    def run(self):

        try:

            self.start_pipeline()

            self.wait_for_frame()

            self.results.put(
                (True, "Pipeline ready")
            )

            while not self.stop_event.is_set():

                self.process_events()

                try:

                    command = self.commands.get(
                        timeout=0.02
                    )

                except queue.Empty:

                    continue

                if command == "apply":

                    self.apply_config()

        except Exception as error:

            traceback.print_exc()

            self.results.put(
                (False, f"Pipeline error: {error}")
            )

        finally:

            self.stop_pipeline()

    # ==========================================
    # Request apply
    # ==========================================

    def request_apply(self):

        self.commands.put("apply")

    # ==========================================
    # Shutdown
    # ==========================================

    def shutdown(self):

        print(
            "[WORKER] Shutdown requested",
            flush=True
        )

        self.stop_event.set()

        if self.thread is not None:

            if self.thread.is_alive():

                self.thread.join(timeout=10)

            if self.thread.is_alive():

                print(
                    "[WARNING] Pipeline worker is still running",
                    flush=True
                )

                return False

        print(
            "[WORKER] Shutdown completed",
            flush=True
        )

        return True

def main():

    config = read_config()

    Gst.init(None)

    manager = ROIManager(
        config_path=PROJECT_ROOT / config.get("roi", "config-file", fallback="configs/rois.json")
    )

    display = OpenCVDisplay(
        manager,
        display_fps=config.getint("display", "fps", fallback=30)
    )

    metrics_store = MetricsStore(
        fps_window=5.0
    )

    resource_monitor = ResourceMonitor(
        gpu_id=0,
        sample_interval=config.getfloat("benchmark", "sample-interval", fallback=1.0),
        history_seconds=1800
    )

    benchmark_report_enabled = config.getboolean("benchmark", "report-enabled", fallback=True)

    display.initialize_monitoring(
        metrics_store=metrics_store,
        resource_monitor=resource_monitor
    )

    evidence = None
    if config.getboolean("evidence", "evidence-enabled", fallback=False):
        evidence = EvidenceRecorder(
            PROJECT_ROOT / "runs" / "evd",
            config.get("inference", "mode", fallback="sequential").strip().lower(),
            config.getfloat("display", "fps", fallback=30),
            resource_snapshot=resource_monitor.get_snapshot,
        )
        if benchmark_report_enabled:
            print("[BENCHMARK] Export disabled during EVD capture", flush=True)

    worker = PipelineWorker(manager, display, config, evidence)

    display.is_applying = True

    worker.metrics_store = metrics_store

    resource_monitor.start()

    worker.start()

    try:

        while True:

            # Keep OpenCV responsive
            if not display.render():
                break

            # User clicks Apply
            if (
                display.apply_requested
                and not display.is_applying
            ):

                display.apply_requested = False
                display.is_applying = True

                worker.request_apply()

            # Receive worker results
            try:

                success, message = (
                    worker.results.get_nowait()
                )

                display.is_applying = False

                display.notify(message)

            except queue.Empty:

                pass

            if not worker.thread.is_alive():
                break

            # Avoid excessive CPU usage
            time.sleep(0.01)

    finally:

        try:

            if benchmark_report_enabled and evidence is None:

                resource_history = (
                    resource_monitor.get_history()
                )

                performance_history = (
                    metrics_store.get_performance_history()
                )

                if resource_history and performance_history:

                    BenchmarkReport(
                        reports_dir=PROJECT_ROOT / config.get("benchmark", "reports-dir", fallback="reports"),
                        template_file=config.get(
                            "benchmark", "template-file",
                            fallback="report_Compare_DeepStream_Normal_template.csv"
                        )
                    ).export(
                        resource_history=resource_history,
                        performance_history=performance_history,
                        column="On DeepStream"
                    )

                else:

                    print(
                        "[BENCHMARK] No benchmark data available",
                        flush=True
                    )

        except Exception as error:

            print(
                f"[BENCHMARK ERROR] {error}",
                flush=True
            )

        finally:

            try:

                resource_monitor.stop()

            finally:

                try:

                    worker.shutdown()

                finally:

                    if evidence is not None:
                        evidence.close()

                    display.close()


if __name__ == "__main__":

    main()
