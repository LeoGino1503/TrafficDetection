import onnxruntime as ort

from src.inference.base import BaseInference
from src.inference.preprocessor import Preprocessor
from src.inference.postprocessor import Postprocessor
from src.inference.roi import InferenceROI


class ONNXBackend(BaseInference):

    def __init__(self, settings):

        self.settings = settings
        self.roi = InferenceROI.from_settings(settings)

        available = ort.get_available_providers()
        providers = {
            "directml": "DmlExecutionProvider",
            "cuda": "CUDAExecutionProvider"
        }
        provider_name = settings.onnx_provider

        if provider_name == "auto":
            selected_provider = next(
                (
                    provider
                    for provider in (
                        "DmlExecutionProvider",
                        "CUDAExecutionProvider"
                    )
                    if provider in available
                ),
                None
            )
        else:
            selected_provider = providers[provider_name]

        if selected_provider not in available:
            raise RuntimeError(
                f"ONNX provider {selected_provider} unavailable. "
                f"Available providers: {available}"
            )

        tracking_enabled = getattr(settings, "tracking_enabled", False)
        if selected_provider == "CUDAExecutionProvider" or tracking_enabled:
            # Load the CUDA and cuDNN libraries bundled with PyTorch before ORT.
            import torch

        options = ort.SessionOptions()

        options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )

        if selected_provider == "DmlExecutionProvider":
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            options.enable_mem_pattern = False
            provider_options = {"device_id": 0}
        else:
            options.intra_op_num_threads = settings.cpu_threads
            provider_options = {
                "device_id": 0,
                "cudnn_conv_algo_search": "HEURISTIC"
            }

        execution_providers = [
            (selected_provider, provider_options),
            "CPUExecutionProvider"
        ]

        self.session = ort.InferenceSession(
            str(settings.model_path),
            sess_options=options,
            providers=execution_providers
        )

        if selected_provider not in self.session.get_providers():
            raise RuntimeError(
                f"Failed to activate {selected_provider}"
            )

        self.input_name = self.session.get_inputs()[0].name

        input_shape = self.session.get_inputs()[0].shape

        if len(input_shape) != 4:
            raise RuntimeError(f"Invalid input shape: {input_shape}")

        if (
            isinstance(input_shape[0], int)
            and input_shape[0] != 1
        ) or (
            isinstance(input_shape[1], int)
            and input_shape[1] != 3
        ):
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

        self.tracker = None
        if tracking_enabled:
            from ultralytics.engine.results import Boxes

            from src.tracking.object_tracker import ObjectTracker

            self.torch = torch
            self.boxes_class = Boxes
            self.tracker = ObjectTracker(
                settings.tracking_model,
                device="cpu",
                pyrlk_enabled=getattr(settings, "pyrlk_enabled", False)
            )

        print(
            "[ONNX] Active provider:",
            selected_provider,
            "| Providers:",
            self.session.get_providers()
        )
        print(f"[ONNX] Input: {width}x{height} | configured IMGSZ={settings.imgsz}")
        if settings.imgsz != height or settings.imgsz != width:
            print("[ONNX] Model dimensions override IMGSZ for fixed input axes")
        if self.roi.enabled:
            print(f"[ROI] Enabled: {self.roi.box} (normalized source coordinates)")

    def predict(self, frame, **tracking_options):

        inference_frame, offset = self._prepare_frame(frame)
        tensor, ratio, pad_x, pad_y = (
            self.preprocessor.process(inference_frame)
        )

        outputs = self.session.run(
            None,
            {self.input_name: tensor}
        )[0]

        detections = self.postprocessor.process(
            outputs,
            inference_frame.shape,
            ratio,
            pad_x,
            pad_y
        )
        detections = self._restore_detections(detections, offset)

        if self.tracker is None:
            return detections

        boxes = self.boxes_class(
            self.torch.tensor(
                detections,
                dtype=self.torch.float32
            ).reshape(-1, 6),
            frame.shape[:2]
        )
        return self.tracker.update(boxes, frame, **tracking_options)
