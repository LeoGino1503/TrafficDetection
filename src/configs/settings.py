import os
from pathlib import Path
from dotenv import load_dotenv


class Settings:

    def __init__(self):

        project_root = Path(__file__).resolve().parents[2]
        load_dotenv(project_root / ".env")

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

        self.onnx_provider = os.getenv(
            "ONNX_PROVIDER", "auto"
        ).strip().lower()

        # RTSP
        self.rtsp_url = os.getenv("RTSP_URL")

        self.reconnect_delay = 2

        # Detection
        self.imgsz = int(os.getenv("IMGSZ", 640))
        self.conf = float(os.getenv("CONF", 0.5))
        self.iou = float(os.getenv("IOU", 0.45))

        tracking_enabled = os.getenv(
            "TRACKING_ENABLED", "false"
        ).strip().lower()

        if tracking_enabled not in {"true", "false"}:
            raise ValueError(
                "TRACKING_ENABLED must be True or False"
            )

        self.tracking_enabled = tracking_enabled == "true"
        self.tracking_model = os.getenv(
            "TRACKING_MODEL", "bytetrack.yaml"
        ).strip()

        pyrlk_enabled = os.getenv(
            "PYRLK", "false"
        ).strip().lower()

        if pyrlk_enabled not in {"true", "false"}:
            raise ValueError("PYRLK must be True or False")

        self.pyrlk_enabled = pyrlk_enabled == "true"

        tracking_trail = os.getenv(
            "TRACKING_TRAIL_ENABLED", "true"
        ).strip().lower()

        if tracking_trail not in {"true", "false"}:
            raise ValueError(
                "TRACKING_TRAIL_ENABLED must be True or False"
            )

        self.tracking_trail_enabled = tracking_trail == "true"
        self.tracking_trail_length = int(
            os.getenv("TRACKING_TRAIL_LENGTH", "30")
        )
        self.tracking_trail_thickness = int(
            os.getenv("TRACKING_TRAIL_THICKNESS", "2")
        )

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

        if self.onnx_provider not in {"auto", "directml", "cuda"}:
            raise ValueError(
                "ONNX_PROVIDER must be auto, directml, or cuda"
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

        if self.tracking_enabled and self.backend not in {
            "onnx",
            "openvino",
            "tensorrt"
        }:
            raise ValueError(
                "Tracking is currently supported only with the "
                "ONNX, OpenVINO, and TensorRT backends"
            )

        if self.tracking_enabled and not self.tracking_model:
            raise ValueError(
                "TRACKING_MODEL must be configured when tracking is enabled"
            )

        if self.pyrlk_enabled and not self.tracking_enabled:
            raise ValueError("PYRLK requires TRACKING_ENABLED=True")

        if self.tracking_trail_length <= 0:
            raise ValueError(
                "TRACKING_TRAIL_LENGTH must be greater than 0"
            )

        if self.tracking_trail_thickness <= 0:
            raise ValueError(
                "TRACKING_TRAIL_THICKNESS must be greater than 0"
            )
