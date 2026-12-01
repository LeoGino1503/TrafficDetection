from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.inference import onnx_backend


class ONNXBackendTests(unittest.TestCase):

    def create_fake_ort(self, input_shape):
        session = SimpleNamespace(
            get_inputs=lambda: [
                SimpleNamespace(name="images", shape=input_shape)
            ],
            get_providers=lambda: ["DmlExecutionProvider"]
        )

        return SimpleNamespace(
            get_available_providers=lambda: ["DmlExecutionProvider"],
            SessionOptions=SimpleNamespace,
            GraphOptimizationLevel=SimpleNamespace(ORT_ENABLE_ALL="all"),
            ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL="sequential"),
            InferenceSession=lambda *args, **kwargs: session
        )

    def create_settings(self):
        return SimpleNamespace(
            onnx_provider="directml",
            model_path=Path("model.onnx"),
            imgsz=640,
            conf=0.5,
            iou=0.45,
            tracking_enabled=False
        )

    def test_accepts_dynamic_batch_and_spatial_dimensions(self):
        with (
            patch.object(
                onnx_backend,
                "ort",
                self.create_fake_ort(["batch", 3, "height", "width"])
            ),
            patch.object(onnx_backend, "Preprocessor") as preprocessor,
            patch.object(onnx_backend, "Postprocessor")
        ):
            backend = onnx_backend.ONNXBackend(self.create_settings())

        preprocessor.assert_called_once_with(640, 640)
        self.assertEqual(backend.input_name, "images")

    def test_rejects_incompatible_static_batch_dimension(self):
        with patch.object(
            onnx_backend,
            "ort",
            self.create_fake_ort([2, 3, 640, 640])
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                r"Expected \[1,3,H,W\]"
            ):
                onnx_backend.ONNXBackend(self.create_settings())
