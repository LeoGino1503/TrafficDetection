import threading
from collections import deque

import cv2


class SharedData:

    def __init__(self, optical_flow=False):

        self.lock = threading.Lock()
        self.optical_flow = optical_flow
        self.flow_frames = deque(maxlen=12)

        # RTSP
        self.frame = None
        self.frame_id = 0
        self.connected = False
        self.mp4_fps = 0.0

        # Inference
        self.result_frame = None
        self.detections = []
        self.result_id = 0
        self.pending_trail_updates = deque()
        self.drawn_frame = None

        # Performance
        self.inference_ms = 0.0
        self.inference_fps = 0.0

        # Application
        self.running = True

    def publish_frame(self, frame):
        gray = None
        if self.optical_flow:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        with self.lock:
            self.frame = frame
            self.frame_id += 1
            if gray is not None:
                self.flow_frames.append((self.frame_id, gray))
