import onnxruntime as ort

from src.inference.base import BaseInference
from src.inference.preprocessor import Preprocessor
from src.inference.postprocessor import Postprocessor
from src.tracking.object_tracker import ObjectTracker


class ONNXBackend(BaseInference):

    def __init__(self, settings):

        self.settings = settings

        available = ort.get_available_providers()

        if "CUDAExecutionProvider" not in available:
            raise RuntimeError("CUDAExecutionProvider unavailable")

        options = ort.SessionOptions()

        options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )

        options.intra_op_num_threads = settings.cpu_threads

        providers = [
            (
                "CUDAExecutionProvider",
                {
                    "device_id": 0,
                    "cudnn_conv_algo_search": "HEURISTIC"
                }
            ),
            "CPUExecutionProvider"
        ]

        self.session = ort.InferenceSession(
            str(settings.model_path),
            sess_options=options,
            providers=providers
        )

        if "CUDAExecutionProvider" not in self.session.get_providers():
            raise RuntimeError("Failed to activate CUDA")

        self.input_name = self.session.get_inputs()[0].name

        input_shape = self.session.get_inputs()[0].shape

        if len(input_shape) != 4:
            raise RuntimeError(f"Invalid input shape: {input_shape}")

        if input_shape[0] != 1 or input_shape[1] != 3:
            raise RuntimeError(f"Expected [1,3,H,W], got {input_shape}")

        height = (
            input_shape[2]
            if isinstance(input_shape[2], int)
            else settings.imgsz
        )

        width = (
            input_shape[3]
            if isinstance(input_shape[3], int)
            else settings.imgsz
        )

        self.preprocessor = Preprocessor(width, height)

        self.postprocessor = Postprocessor(
            settings.conf,
            settings.iou
        )

        self.tracker = (
            ObjectTracker(settings.tracking_model, device="cuda:0")
            if settings.tracking_enabled
            else None
        )

        print("[ONNX] Providers:", self.session.get_providers())

    def predict(self, frame):
        detections = self.predict_detections(frame)
        if self.tracker is None:
            return detections
        return self.tracker.update_detections(detections, frame)

    def predict_detections(self, frame):

        tensor, ratio, pad_x, pad_y = (
            self.preprocessor.process(frame)
        )

        outputs = self.session.run(
            None,
            {self.input_name: tensor}
        )[0]

        return self.postprocessor.process(
            outputs,
            frame.shape,
            ratio,
            pad_x,
            pad_y
        )
