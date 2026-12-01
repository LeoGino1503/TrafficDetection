import time

import openvino as ov

from src.inference.base import BaseInference
from src.inference.preprocessor import Preprocessor
from src.inference.postprocessor import Postprocessor
from src.inference.roi import InferenceROI


class OpenVINOBackend(BaseInference):

    def __init__(self, settings):

        self.settings = settings
        self.roi = InferenceROI.from_settings(settings)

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

        self.infer_request = self.compiled_model.create_infer_request()
        self.input_layer = self.compiled_model.input(0)
        self.output_layer = self.compiled_model.output(0)
        self.openvino_config = config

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

        execution_devices = self.compiled_model.get_property(
            "EXECUTION_DEVICES"
        )
        print(
            f"[OpenVINO] CPU initialized; input={width}x{height}; "
            f"precision={model.input(0).element_type}; "
            f"threads={settings.cpu_threads}; "
            f"execution_devices={execution_devices}"
        )

        if settings.imgsz != height or settings.imgsz != width:
            print(
                f"[OpenVINO] Configured imgsz={settings.imgsz} is ignored "
                f"for this fixed-shape model"
            )
        if self.roi.enabled:
            print(f"[ROI] Enabled: {self.roi.box} (normalized source coordinates)")

    def predict(self, frame, **tracking_options):
        return self._predict(frame, **tracking_options)

    def predict_profiled(self, frame):
        timings = {}
        detections = self._predict(frame, timings)
        return detections, timings

    def _predict(self, frame, timings=None, **tracking_options):
        start = time.perf_counter() if timings is not None else 0.0
        inference_frame, offset = self._prepare_frame(frame)
        tensor, ratio, pad_x, pad_y = (
            self.preprocessor.process(inference_frame)
        )
        if timings is not None:
            timings["preprocessing"] = (time.perf_counter() - start) * 1000

        start = time.perf_counter() if timings is not None else 0.0
        outputs = self.infer_request.infer({
            self.input_layer: tensor
        })[self.output_layer]
        if timings is not None:
            timings["OpenVINO inference"] = (
                time.perf_counter() - start
            ) * 1000

        start = time.perf_counter() if timings is not None else 0.0
        detections = self.postprocessor.process(
            outputs,
            inference_frame.shape,
            ratio,
            pad_x,
            pad_y
        )
        detections = self._restore_detections(detections, offset)
        if timings is not None:
            timings["YOLO postprocessing"] = (
                time.perf_counter() - start
            ) * 1000

        start = time.perf_counter() if timings is not None else 0.0
        if self.tracker is not None:
            boxes = self.boxes_class(
                self.torch.tensor(
                    detections,
                    dtype=self.torch.float32
                ).reshape(-1, 6),
                frame.shape[:2]
            )
            detections = self.tracker.update(boxes, frame, **tracking_options)
        if timings is not None:
            timings["tracking"] = (time.perf_counter() - start) * 1000

        return detections
