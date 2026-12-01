"""YOLO26 end-to-end ONNX inference and source-space box restoration."""

import ast
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from src.config import SIZE, VEHICLES, PipelineError


@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]
    confidence: float
    class_id: int


def preprocess(frame):
    height, width = frame.shape[:2]
    scale = min(SIZE / width, SIZE / height)
    new_width, new_height = max(1, round(width * scale)), max(1, round(height * scale))
    left, top = (SIZE - new_width) // 2, (SIZE - new_height) // 2
    image = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
    image[top:top + new_height, left:left + new_width] = cv2.resize(
        frame, (new_width, new_height), interpolation=cv2.INTER_LINEAR
    )[:, :, ::-1]
    tensor = np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32) / 255
    return tensor, (new_width / width, new_height / height, left, top, width, height)


def postprocess(output, transform, threshold):
    sx, sy, left, top, width, height = transform
    detections = []
    for x1, y1, x2, y2, score, label in output[0]:
        if not np.isfinite((x1, y1, x2, y2, score, label)).all():
            continue
        if score < threshold or label != int(label) or int(label) not in VEHICLES:
            continue
        box = (
            float(np.clip((x1 - left) / sx, 0, width)),
            float(np.clip((y1 - top) / sy, 0, height)),
            float(np.clip((x2 - left) / sx, 0, width)),
            float(np.clip((y2 - top) / sy, 0, height)),
        )
        if box[2] > box[0] and box[3] > box[1]:
            detections.append(Detection(box, float(score), int(label)))
    return detections


class Detector:
    def __init__(self, path, provider, gpu):
        self.fallback = None
        if provider != "cpu":
            try:
                self.session, self.cuda_nodes = self._cuda(path, gpu)
            except PipelineError as exc:
                if provider == "cuda":
                    raise
                self.fallback = str(exc)
            else:
                self.provider = "CUDAExecutionProvider"
                self.providers = self.session.get_providers()
                return
        self.session = self._session(path, ["CPUExecutionProvider"])
        self.provider = "CPUExecutionProvider"
        self.providers = self.session.get_providers()
        self.cuda_nodes = None

    @staticmethod
    def _session(path, providers, profile=None):
        opts = ort.SessionOptions()
        opts.log_severity_level = 4
        if profile:
            opts.enable_profiling = True
            opts.profile_file_prefix = str(profile)
        try:
            session = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
        except Exception as exc:
            raise PipelineError(f"Could not initialize ONNX Runtime ({type(exc).__name__})") from None
        session.disable_fallback()
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if ([(x.name, x.shape, x.type) for x in inputs] !=
                [("images", [1, 3, SIZE, SIZE], "tensor(float)")] or
                [(x.name, x.shape, x.type) for x in outputs] !=
                [("output0", [1, 300, 6], "tensor(float)")]):
            raise PipelineError("Unsupported ONNX input or output contract")
        names = session.get_modelmeta().custom_metadata_map.get("names")
        if names:
            try:
                labels = ast.literal_eval(names)
                valid = all(labels[k] == v for k, v in VEHICLES.items())
            except (ValueError, SyntaxError, KeyError, TypeError, IndexError):
                valid = False
            if not valid:
                raise PipelineError("ONNX class mapping does not match the vehicle classes")
        return session

    @classmethod
    def _cuda(cls, path, gpu):
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise PipelineError("CUDAExecutionProvider is unavailable in this ONNX Runtime installation")
        providers = [("CUDAExecutionProvider", {"device_id": str(gpu)}), "CPUExecutionProvider"]
        with tempfile.TemporaryDirectory(prefix="traffic-ort-") as temp:
            session = cls._session(path, providers, Path(temp) / "profile")
            if session.get_providers()[0] != "CUDAExecutionProvider":
                session.end_profiling()
                raise PipelineError("CUDAExecutionProvider could not initialize; check CUDA and cuDNN")
            try:
                session.run(["output0"], {"images": np.zeros((1, 3, SIZE, SIZE), np.float32)})
            except Exception as exc:
                detail = "cuDNN failed" if "CUDNN" in str(exc) else type(exc).__name__
                raise PipelineError(f"CUDA inference probe failed ({detail})") from None
            finally:
                trace = session.end_profiling()
            with open(trace, encoding="utf-8") as report:
                events = json.load(report)
            executed = (event.get("args", {}) for event in events if event.get("cat") == "Node")
            nodes = sum(args.get("provider") == "CUDAExecutionProvider" for args in executed
                        if args.get("op_name") and not args["op_name"].startswith("Memcpy"))
            if not nodes:
                raise PipelineError("CUDA inference probe recorded zero GPU node executions")
        return session, nodes

    def infer(self, tensor):
        # Host output from run() is ready for NumPy when the call returns.
        return self.session.run(["output0"], {"images": tensor})[0]
