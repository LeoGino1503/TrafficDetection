import threading
import time

import cv2


class MP4Reader:

    def __init__(self, settings, shared):
        self.settings = settings
        self.shared = shared
        self.cap = None
        self.running = False
        self.writer = None
        self.output_width = 0
        self.output_height = 0
        self.thread = threading.Thread(
            target=self._reader,
            name="MP4-Reader",
            daemon=True
        )

    def start(self):
        if self.thread.is_alive():
            return
        self.running = True
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread.is_alive():
            self.thread.join(timeout=12)
        self._release()

    def _open(self):
        print(f"[MP4] Opening: {self.settings.mp4_path}")
        cap = cv2.VideoCapture(str(self.settings.mp4_path))
        if not cap.isOpened():
            cap.release()
            print("[MP4] Open failed")
            with self.shared.lock:
                self.shared.running = False
            return None

        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0:
            fps = float(self.settings.display_fps)

        with self.shared.lock:
            self.shared.connected = True
            self.shared.mp4_fps = fps

        print(f"[MP4] Opened at {fps:.2f} FPS")
        return cap

    def _release(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
            print(
                f"[MP4] Output saved: "
                f"{getattr(self.settings, 'mp4_output_path', None)}"
            )
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        with self.shared.lock:
            self.shared.connected = False

    def _open_writer(self, frame, fps):
        mp4_output_path = getattr(
            self.settings,
            "mp4_output_path",
            None
        )
        if mp4_output_path is None:
            return
        output_path = str(mp4_output_path)
        from pathlib import Path

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        height, width = frame.shape[:2]
        self.output_width = width
        self.output_height = height
        self.writer = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )
        if not self.writer.isOpened():
            self.writer.release()
            self.writer = None
            raise RuntimeError(
                f"Cannot create MP4 output: {output_path}"
            )

    def _reader(self):
        print("[MP4] Reader started")

        while self.running and self.shared.running:
            if self.cap is None:
                self.cap = self._open()
                if self.cap is None:
                    break

            ret, frame = self.cap.read()
            if not ret or frame is None:
                print("[MP4] End of video")
                with self.shared.lock:
                    self.shared.running = False
                break

            fps = float(
                getattr(
                    self.shared,
                    "mp4_fps",
                    self.settings.display_fps
                )
            )
            if self.writer is None:
                self._open_writer(frame, fps)

            with self.shared.lock:
                self.shared.frame = frame
                self.shared.frame_id += 1
                output_frame = (
                    self.shared.drawn_frame.copy()
                    if self.shared.drawn_frame is not None
                    else frame.copy()
                )

            if self.writer is not None:
                if output_frame.shape[:2] != (self.output_height, self.output_width):
                    output_frame = cv2.resize(
                        output_frame,
                        (self.output_width, self.output_height),
                        interpolation=cv2.INTER_LINEAR
                    )
                self.writer.write(output_frame)

            time.sleep(1.0 / fps)

        self._release()
        print("[MP4] Reader stopped")
