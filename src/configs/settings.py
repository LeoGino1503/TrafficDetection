import os
from pathlib import Path
from dotenv import load_dotenv


class Settings:

    def __init__(self):

        load_dotenv()

        # Model
        self.model_folder = Path(
            os.getenv("MODEL_FOLDER", "models")
        )

        self.backend = os.getenv(
            "INFERENCE_BACKEND", "onnx"
        ).strip().lower()

        self.model_name = os.getenv(
            "MODEL_NAME", "yolo26n.onnx"
        )

        self.model_path = self.model_folder / self.model_name

        # RTSP
        self.rtsp_url = os.getenv("RTSP_URL")

        self.reconnect_delay = 2

        # Detection
        self.imgsz = int(os.getenv("IMGSZ", 640))
        self.conf = float(os.getenv("CONF", 0.5))
        self.iou = float(os.getenv("IOU", 0.45))

        # Frame rates
        self.display_fps = int(os.getenv("DISPLAY_FPS", 30))
        self.inference_fps = int(os.getenv("INFERENCE_FPS", 5))

        # CPU
        self.cpu_threads = int(
            os.getenv("CPU_THREADS", 4)
        )

        # Display
        self.screen_width = int(
            os.getenv("SCREEN_WIDTH", 1920)
        )

        self.screen_height = int(
            os.getenv("SCREEN_HEIGHT", 1080)
        )

        self.window_name = (
            f"YOLO26 - {self.backend.upper()} RTSP"
        )

        self.validate()

    def validate(self):

        extensions = {
            "onnx": ".onnx",
            "openvino": ".xml",
            "tensorrt": ".engine"
        }

        if self.backend not in extensions:
            raise ValueError(
                f"Unsupported backend: {self.backend}"
            )

        if self.model_path.suffix.lower() != extensions[self.backend]:
            raise ValueError(
                f"{self.backend} requires "
                f"{extensions[self.backend]} model"
            )

        if not self.model_path.exists():
            raise FileNotFoundError(self.model_path)

        if not self.rtsp_url:
            raise ValueError("RTSP_URL is not configured")

        if self.display_fps <= 0:
            raise ValueError("DISPLAY_FPS must be greater than 0")

        if self.inference_fps <= 0:
            raise ValueError("INFERENCE_FPS must be greater than 0")
