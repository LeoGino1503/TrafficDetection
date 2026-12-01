import os
from pathlib import Path
from dotenv import load_dotenv

from src.inference.roi import InferenceROI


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
        self.rtsp_enabled = os.getenv(
            "RTSP_ENABLED", "true"
        ).strip().lower() == "true"
        self.rtsp_url = os.getenv("RTSP_URL")
        self.rtsp_transport = os.getenv(
            "RTSP_TRANSPORT", "udp"
        ).strip().lower()

        self.reconnect_delay = 2

        # MP4 input/output
        self.mp4_enabled = os.getenv(
            "MP4_ENABLED", "false"
        ).strip().lower() == "true"
        mp4_path = os.getenv("MP4_PATH")
        self.mp4_path = (
            project_root / mp4_path
            if mp4_path and not Path(mp4_path).is_absolute()
            else Path(mp4_path)
            if mp4_path
            else None
        )
        mp4_output_path = os.getenv("MP4_OUTPUT_PATH")
        self.mp4_output_path = (
            project_root / mp4_output_path
            if mp4_output_path and not Path(mp4_output_path).is_absolute()
            else Path(mp4_output_path)
            if mp4_output_path
            else None
        )

        # Detection
        self.imgsz = int(os.getenv("IMGSZ", 640))
        self.conf = float(os.getenv("CONF", 0.5))
        self.iou = float(os.getenv("IOU", 0.45))

        roi_enabled = os.getenv("ROI_ENABLED", "false").strip().lower()
        if roi_enabled not in {"true", "false"}:
            raise ValueError("ROI_ENABLED must be True or False")
        self.roi_enabled = roi_enabled == "true"
        self.roi_box = InferenceROI.parse_box(
            os.getenv("ROI_BOX", "0,0,1,1")
        )

        tracking_enabled = os.getenv(
            "TRACKING_ENABLED", "false"
        ).strip().lower()

        if tracking_enabled not in {"true", "false"}:
            raise ValueError(
                "TRACKING_ENABLED must be True or False"
            )

        self.tracking_enabled = tracking_enabled == "true"
        self.tracking_model = os.getenv(
            "TRACKING_MODEL", "customtrack.yaml"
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
        max_points = os.getenv("TRACKING_TRAIL_MAX_POINTS")
        if max_points is None:
            max_points = os.getenv("TRACKING_TRAIL_LENGTH", "200")
        self.tracking_trail_max_points = int(max_points)
        self.tracking_trail_min_point_distance = float(
            os.getenv("TRACKING_TRAIL_MIN_POINT_DISTANCE", "5")
        )
        adaptive_sampling = os.getenv(
            "TRACKING_TRAIL_ADAPTIVE_SAMPLING", "true"
        ).strip().lower()
        if adaptive_sampling not in {"true", "false"}:
            raise ValueError(
                "TRACKING_TRAIL_ADAPTIVE_SAMPLING must be True or False"
            )
        self.tracking_trail_adaptive_sampling = adaptive_sampling == "true"
        self.tracking_trail_max_sampling_distance = float(
            os.getenv("TRACKING_TRAIL_MAX_SAMPLING_DISTANCE", "15")
        )
        self.tracking_trail_screen_margin = int(
            os.getenv("TRACKING_TRAIL_SCREEN_MARGIN", "20")
        )
        self.tracking_trail_outside_confirm_frames = int(
            os.getenv("TRACKING_TRAIL_OUTSIDE_CONFIRM_FRAMES", "3")
        )
        self.tracking_trail_lost_retention_frames = int(
            os.getenv("TRACKING_TRAIL_LOST_RETENTION_FRAMES", "3")
        )
        allow_class_change = os.getenv(
            "TRACKING_TRAIL_ALLOW_CLASS_CHANGE", "false"
        ).strip().lower()
        if allow_class_change not in {"true", "false"}:
            raise ValueError(
                "TRACKING_TRAIL_ALLOW_CLASS_CHANGE must be True or False"
            )
        self.tracking_trail_allow_class_change = (
            allow_class_change == "true"
        )
        self.tracking_trail_class_change_confirm_frames = int(
            os.getenv("TRACKING_TRAIL_CLASS_CHANGE_CONFIRM_FRAMES", "3")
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

        source_name = "MP4" if self.mp4_enabled else "RTSP"
        self.window_name = f"YOLO26 - {self.backend.upper()} {source_name}"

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

        if self.mp4_enabled:
            if not self.mp4_path:
                raise ValueError("MP4_PATH is not configured")
            if not self.mp4_path.is_file():
                raise FileNotFoundError(self.mp4_path)
        elif self.rtsp_enabled:
            if not self.rtsp_url:
                raise ValueError("RTSP_URL is not configured")
            if self.rtsp_transport not in {"tcp", "udp"}:
                raise ValueError("RTSP_TRANSPORT must be tcp or udp")
        else:
            raise ValueError(
                "Enable either RTSP_ENABLED or MP4_ENABLED"
            )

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

        if self.tracking_trail_max_points <= 0:
            raise ValueError(
                "TRACKING_TRAIL_MAX_POINTS must be greater than 0"
            )

        if self.tracking_trail_min_point_distance <= 0:
            raise ValueError(
                "TRACKING_TRAIL_MIN_POINT_DISTANCE must be greater than 0"
            )

        if (
            self.tracking_trail_max_sampling_distance
            < self.tracking_trail_min_point_distance
        ):
            raise ValueError(
                "TRACKING_TRAIL_MAX_SAMPLING_DISTANCE must be at least "
                "TRACKING_TRAIL_MIN_POINT_DISTANCE"
            )

        if self.tracking_trail_screen_margin < 0:
            raise ValueError(
                "TRACKING_TRAIL_SCREEN_MARGIN cannot be negative"
            )

        if self.tracking_trail_outside_confirm_frames <= 0:
            raise ValueError(
                "TRACKING_TRAIL_OUTSIDE_CONFIRM_FRAMES must be greater than 0"
            )

        if self.tracking_trail_lost_retention_frames <= 0:
            raise ValueError(
                "TRACKING_TRAIL_LOST_RETENTION_FRAMES must be greater than 0"
            )

        if self.tracking_trail_class_change_confirm_frames <= 0:
            raise ValueError(
                "TRACKING_TRAIL_CLASS_CHANGE_CONFIRM_FRAMES must be greater "
                "than 0"
            )
