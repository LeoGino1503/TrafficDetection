import threading


class SharedData:

    def __init__(self):

        self.lock = threading.Lock()

        # RTSP
        self.frame = None
        self.frame_id = 0
        self.connected = False
        self.mp4_fps = 0.0

        # Inference
        self.result_frame = None
        self.detections = []
        self.result_id = 0
        self.drawn_frame = None

        # Performance
        self.inference_ms = 0.0
        self.inference_fps = 0.0

        # Application
        self.running = True
