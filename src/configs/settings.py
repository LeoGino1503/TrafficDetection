from pathlib import Path

from src.configs.runtime import PROJECT_ROOT, get_rtsp_url, read_config

from src.inference.roi import InferenceROI


class Settings:

    def __init__(self, config=None):

        if config is None:
            config = read_config()

        # Model
        self.model_folder = Path(
            config.get("model", "folder", fallback="models")
        )

        self.backend = config.get("model", "backend", fallback="onnx").strip().lower()

        self.model_name = config.get("model", "name", fallback="yolo26n.onnx")

        self.model_path = self.model_folder / self.model_name

        self.onnx_provider = config.get("model", "onnx-provider", fallback="auto").strip().lower()

        # RTSP
        self.rtsp_enabled = config.get("rtsp", "enabled", fallback="true").strip().lower() == "true"
        self.rtsp_url = get_rtsp_url()
        self.rtsp_transport = config.get("rtsp", "transport", fallback="udp").strip().lower()

        self.reconnect_delay = 2

        # MP4 input/output
        self.mp4_enabled = config.get(
            "mp4", "enabled", fallback="false"
        ).strip().lower() == "true"
        mp4_path = config.get("mp4", "path", fallback=None)
        self.mp4_path = (
            PROJECT_ROOT / mp4_path
            if mp4_path and not Path(mp4_path).is_absolute()
            else Path(mp4_path)
            if mp4_path
            else None
        )
        mp4_output_path = config.get("mp4", "output-path", fallback=None)
        self.mp4_output_path = (
            PROJECT_ROOT / mp4_output_path
            if mp4_output_path and not Path(mp4_output_path).is_absolute()
            else Path(mp4_output_path)
            if mp4_output_path
            else None
        )

        # Detection
        self.imgsz = int(config.get("detection", "image-size", fallback=640))
        self.conf = float(config.get("detection", "confidence", fallback=0.5))
        self.iou = float(config.get("detection", "iou", fallback=0.45))

        roi_enabled = config.get("roi", "enabled", fallback="false").strip().lower()
        if roi_enabled not in {"true", "false"}:
            raise ValueError("ROI_ENABLED must be True or False")
        self.roi_enabled = roi_enabled == "true"
        self.roi_box = InferenceROI.parse_box(
            config.get("roi", "box", fallback="0,0,1,1")
        )

        tracking_enabled = config.get("tracking", "enabled", fallback="false").strip().lower()

        if tracking_enabled not in {"true", "false"}:
            raise ValueError(
                "TRACKING_ENABLED must be True or False"
            )

        self.tracking_enabled = tracking_enabled == "true"
        self.tracking_model = config.get("tracking", "model", fallback="customtrack.yaml").strip()

        pyrlk_enabled = config.get("tracking", "pyrlk", fallback="false").strip().lower()

        if pyrlk_enabled not in {"true", "false"}:
            raise ValueError("PYRLK must be True or False")

        self.pyrlk_enabled = pyrlk_enabled == "true"

        tracking_trail = config.get("tracking.trail", "enabled", fallback="true").strip().lower()

        if tracking_trail not in {"true", "false"}:
            raise ValueError(
                "TRACKING_TRAIL_ENABLED must be True or False"
            )

        self.tracking_trail_enabled = tracking_trail == "true"
        self.tracking_trail_length = int(
            config.get("tracking.trail", "length", fallback="30")
        )
        self.tracking_trail_thickness = int(
            config.get("tracking.trail", "thickness", fallback="2")
        )
        max_points = config.get("tracking.trail", "max-points", fallback=None)
        if max_points is None:
            max_points = config.get("tracking.trail", "length", fallback="200")
        self.tracking_trail_max_points = int(max_points)
        self.tracking_trail_min_point_distance = float(
            config.get("tracking.trail", "min-point-distance", fallback="5")
        )
        adaptive_sampling = config.get("tracking.trail", "adaptive-sampling", fallback="true").strip().lower()
        if adaptive_sampling not in {"true", "false"}:
            raise ValueError(
                "TRACKING_TRAIL_ADAPTIVE_SAMPLING must be True or False"
            )
        self.tracking_trail_adaptive_sampling = adaptive_sampling == "true"
        self.tracking_trail_max_sampling_distance = float(
            config.get("tracking.trail", "max-sampling-distance", fallback="15")
        )
        self.tracking_trail_screen_margin = int(
            config.get("tracking.trail", "screen-margin", fallback="20")
        )
        self.tracking_trail_outside_confirm_frames = int(
            config.get("tracking.trail", "outside-confirm-frames", fallback="3")
        )
        self.tracking_trail_lost_retention_frames = int(
            config.get("tracking.trail", "lost-retention-frames", fallback="3")
        )
        allow_class_change = config.get("tracking.trail", "allow-class-change", fallback="false").strip().lower()
        if allow_class_change not in {"true", "false"}:
            raise ValueError(
                "TRACKING_TRAIL_ALLOW_CLASS_CHANGE must be True or False"
            )
        self.tracking_trail_allow_class_change = (
            allow_class_change == "true"
        )
        self.tracking_trail_class_change_confirm_frames = int(
            config.get("tracking.trail", "class-change-confirm-frames", fallback="3")
        )

        # Frame rates
        self.display_fps = int(config.get("display", "fps", fallback=30))
        self.inference_fps = int(config.get("detection", "fps", fallback=5))

        # CPU
        self.cpu_threads = int(
            config.get("openvino", "cpu-threads", fallback=4)
        )

        # Display
        self.screen_width = int(
            config.get("screen", "width", fallback=1920)
        )

        self.screen_height = int(
            config.get("screen", "height", fallback=1080)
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
