import cv2
import os
import time
import threading


class RTSPReader:

    def __init__(self, settings, shared):

        self.settings = settings
        self.shared = shared

        self.cap = None
        self.running = False

        self.thread = threading.Thread(
            target=self._reader,
            name="RTSP-Reader",
            daemon=True
        )

    # ==========================================
    # START / STOP
    # ==========================================

    def start(self):

        if self.thread.is_alive():
            return

        self.running = True
        self.thread.start()

    def stop(self):

        self.running = False

        if self.thread.is_alive():
            self.thread.join(timeout=12)

    # ==========================================
    # CONNECT
    # ==========================================

    def _connect(self):

        print("[RTSP] Connecting...")

        os.environ.setdefault(
            "OPENCV_FFMPEG_CAPTURE_OPTIONS",
            "rtsp_transport;tcp"
        )

        params = [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000
        ]

        cap = cv2.VideoCapture()

        try:

            opened = cap.open(
                self.settings.rtsp_url,
                cv2.CAP_FFMPEG,
                params
            )

        except (TypeError, cv2.error) as e:

            print("[RTSP] Timeout parameters unsupported:", e)

            cap.release()

            cap = cv2.VideoCapture(
                self.settings.rtsp_url,
                cv2.CAP_FFMPEG
            )

            opened = cap.isOpened()

        if not opened or not cap.isOpened():

            cap.release()

            print("[RTSP] Connection failed")

            return None

        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        print("[RTSP] Connected")

        return cap

    # ==========================================
    # RELEASE
    # ==========================================

    def _release(self):

        if self.cap is not None:

            self.cap.release()
            self.cap = None

        with self.shared.lock:
            self.shared.connected = False

    # ==========================================
    # READER LOOP
    # ==========================================

    def _reader(self):

        print("[RTSP] Reader started")

        while self.running and self.shared.running:

            try:

                if self.cap is None:

                    self.cap = self._connect()

                    if self.cap is None:

                        time.sleep(self.settings.reconnect_delay)
                        continue

                    with self.shared.lock:
                        self.shared.connected = True

                ret, frame = self.cap.read()

                if not ret or frame is None:

                    print("[RTSP] Read failed")

                    self._release()

                    time.sleep(self.settings.reconnect_delay)
                    continue

                with self.shared.lock:

                    self.shared.frame = frame
                    self.shared.frame_id += 1

            except Exception as e:

                print("[RTSP ERROR]", e)

                self._release()

                time.sleep(self.settings.reconnect_delay)

        self._release()

        print("[RTSP] Reader stopped")
