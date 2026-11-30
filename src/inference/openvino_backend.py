import openvino as ov

from src.inference.base import BaseInference
from src.inference.preprocessor import Preprocessor
from src.inference.postprocessor import Postprocessor


class OpenVINOBackend(BaseInference):

    def __init__(self, settings):

        self.settings = settings

        core = ov.Core()

        if "CPU" not in core.available_devices:
            raise RuntimeError("OpenVINO CPU unavailable")

        model = core.read_model(
            str(settings.model_path)
        )

        model_input = model.input(0)

        shape = model_input.partial_shape

        if len(shape) != 4:
            raise RuntimeError(f"Invalid input shape: {shape}")

        if shape.is_dynamic:
            model.reshape({
                model_input: [
                    1, 3,
                    settings.imgsz,
                    settings.imgsz
                ]
            })

        input_shape = list(model.input(0).shape)

        if input_shape[0] != 1 or input_shape[1] != 3:
            raise RuntimeError(
                f"Expected [1,3,H,W], got {input_shape}"
            )

        height = int(input_shape[2])
        width = int(input_shape[3])

        config = {
            "INFERENCE_NUM_THREADS": settings.cpu_threads,
            "PERFORMANCE_HINT": "LATENCY",
            "NUM_STREAMS": "1"
        }

        self.compiled_model = core.compile_model(
            model,
            "CPU",
            config
        )

        self.input_layer = self.compiled_model.input(0)
        self.output_layer = self.compiled_model.output(0)

        self.preprocessor = Preprocessor(width, height)

        self.postprocessor = Postprocessor(
            settings.conf,
            settings.iou
        )

        self.tracker = None
        if settings.tracking_enabled:
            import torch
            from ultralytics.engine.results import Boxes

            from src.tracking.object_tracker import ObjectTracker

            self.torch = torch
            self.boxes_class = Boxes
            self.tracker = ObjectTracker(
                settings.tracking_model,
                device="cpu",
                pyrlk_enabled=getattr(settings, "pyrlk_enabled", False)
            )

        print("[OpenVINO] CPU initialized")

    def predict(self, frame):

        tensor, ratio, pad_x, pad_y = (
            self.preprocessor.process(frame)
        )

        output = self.compiled_model({
            self.input_layer: tensor
        })

        outputs = output[self.output_layer]

        detections = self.postprocessor.process(
            outputs,
            frame.shape,
            ratio,
            pad_x,
            pad_y
        )

        if self.tracker is None:
            return detections

        boxes = self.boxes_class(
            self.torch.tensor(
                detections,
                dtype=self.torch.float32
            ).reshape(-1, 6),
            frame.shape[:2]
        )
        return self.tracker.update(boxes, frame)