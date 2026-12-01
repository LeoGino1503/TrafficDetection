import cv2
import numpy as np
import time


class Display:

    def __init__(self, settings):

        self.settings = settings

        self.window_name = getattr(
            settings,
            "window_name",
            "Traffic Detection"
        )

        self.screen_width = int(
            getattr(settings, "screen_width", 1920)
        )

        self.screen_height = int(
            getattr(settings, "screen_height", 1080)
        )

        self.frame_interval = 1.0 / int(
            getattr(settings, "display_fps", 30)
        )
        self.display_fps = 0.0
        self.is_fullscreen = False

    # ==========================================
    # OPEN
    # ==========================================

    def open(self):

        cv2.namedWindow(
            self.window_name,
            cv2.WINDOW_NORMAL
        )

        self.set_fullscreen(True)

        print("[DISPLAY] Window opened")

    def set_fullscreen(self, enabled):

        self.is_fullscreen = enabled

        mode = (
            cv2.WINDOW_FULLSCREEN
            if enabled
            else cv2.WINDOW_NORMAL
        )

        cv2.setWindowProperty(
            self.window_name,
            cv2.WND_PROP_FULLSCREEN,
            mode
        )

        print(
            "[DISPLAY] Fullscreen "
            f"{'enabled' if enabled else 'disabled'}"
        )

    # ==========================================
    # RESIZE
    # ==========================================

    def resize(self, frame):

        h, w = frame.shape[:2]

        screen_w = self.screen_width
        screen_h = self.screen_height

        scale = min(
            screen_w / w,
            screen_h / h
        )

        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))

        resized = cv2.resize(
            frame,
            (new_w, new_h),
            interpolation=cv2.INTER_LINEAR
        )

        canvas = np.zeros(
            (screen_h, screen_w, 3),
            dtype=np.uint8
        )

        x = (screen_w - new_w) // 2
        y = (screen_h - new_h) // 2

        canvas[
            y:y + new_h,
            x:x + new_w
        ] = resized

        return canvas

    # ==========================================
    # OVERLAY
    # ==========================================

    def overlay(
        self,
        frame,
        inference_fps,
        inference_ms,
        display_fps,
        connected,
        backend
    ):

        backend = str(backend).lower()

        device = {
            "onnx": "CUDA GPU",
            "tensorrt": "TensorRT GPU",
            "openvino": "OpenVINO CPU"
        }.get(backend, backend.upper())

        information = [

            (
                f"{device} | Inference FPS: {inference_fps:.1f}",
                (0, 255, 0)
            ),

            (
                f"Display FPS: {display_fps:.1f}",
                (0, 255, 255)
            ),

            (
                f"Inference: {inference_ms:.2f} ms",
                (0, 255, 255)
            ),

            (
                f"RTSP: {'CONNECTED' if connected else 'RECONNECTING'}",
                (0, 255, 0) if connected else (0, 0, 255)
            )
        ]

        for index, (text, color) in enumerate(information):

            cv2.putText(
                frame,
                text,
                (30, 50 + index * 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

        return frame

    # ==========================================
    # SHOW
    # ==========================================

    def show(self, frame):

        cv2.imshow(
            self.window_name,
            frame
        )

        return cv2.waitKey(1) & 0xFF

    # ==========================================
    # DISPLAY LOOP
    # ==========================================

    def run(self, shared):

        self.open()

        previous_time = time.perf_counter()

        print("[DISPLAY] Started")

        try:

            while True:

                loop_start = time.perf_counter()

                # Get shared data
                with shared.lock:

                    if not shared.running:
                        break

                    # Prefer the frame annotated by DrawWorker.
                    if shared.drawn_frame is not None:

                        frame = shared.drawn_frame.copy()

                    elif shared.frame is not None:

                        frame = shared.frame.copy()

                    else:

                        frame = None

                    connected = shared.connected

                    inference_fps = shared.inference_fps
                    inference_ms = shared.inference_ms

                # Calculate display FPS
                elapsed = loop_start - previous_time

                if elapsed > 0:

                    current_fps = 1.0 / elapsed

                    if self.display_fps == 0:
                        self.display_fps = current_fps
                    else:
                        self.display_fps = (
                            0.9 * self.display_fps
                            + 0.1 * current_fps
                        )

                previous_time = loop_start

                # Backend
                backend = (
                    getattr(self.settings, "backend", None)
                    or getattr(
                        self.settings,
                        "inference_backend",
                        "unknown"
                    )
                )

                # No frame available
                if frame is None:

                    frame = np.zeros(
                        (
                            self.screen_height,
                            self.screen_width,
                            3
                        ),
                        dtype=np.uint8
                    )

                    cv2.putText(
                        frame,
                        "WAITING FOR VIDEO SOURCE...",
                        (50, 100),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 255),
                        2
                    )

                else:

                    frame = self.resize(frame)

                # Overlay
                frame = self.overlay(
                    frame=frame,
                    inference_fps=inference_fps,
                    inference_ms=inference_ms,
                    display_fps=self.display_fps,
                    connected=connected,
                    backend=backend
                )

                # Show
                key = self.show(frame)

                if key in (ord("f"), ord("F")):

                    self.set_fullscreen(not self.is_fullscreen)

                if key == ord("q") or key == 27:

                    print("[DISPLAY] Exit requested")

                    with shared.lock:
                        shared.running = False

                    break

                remaining = self.frame_interval - (
                    time.perf_counter() - loop_start
                )

                if remaining > 0:
                    time.sleep(remaining)

        finally:

            self.close()

            print("[DISPLAY] Stopped")

    # ==========================================
    # CLOSE
    # ==========================================

    def close(self):

        cv2.destroyAllWindows()