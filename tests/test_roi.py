from configparser import ConfigParser
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from ultralytics.engine.results import Boxes

from src.configs.settings import Settings
from src.inference.onnx_backend import ONNXBackend
from src.inference.openvino_backend import OpenVINOBackend
from src.inference.tensorrt_backend import TensorRTBackend
from src.inference.preprocessor import Preprocessor
from src.inference.postprocessor import Postprocessor
from src.inference.roi import InferenceROI
from tools.compare_roi import compare_frame, detections_in_roi, summarize


class ROITests(unittest.TestCase):
    def test_rejects_invalid_or_nonfinite_bounds(self):
        for value in ("0,0,1", "0,0,nan,1", "0,0,inf,1", "a,0,1,1", "0,0,0,1", "0,0,1,2", "0.8,0,0.2,1", "-0.1,0,1,1"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "ROI_BOX"):
                InferenceROI(True, value)

    def test_disabled_roi_preserves_source_and_enabled_bounds_round_outwards(self):
        frame = np.zeros((101, 201, 3), dtype=np.uint8)
        unchanged, offset = InferenceROI().crop(frame)
        self.assertIs(unchanged, frame)
        self.assertEqual(offset, (0, 0))
        roi = InferenceROI(True, (0.25, 0.25, 0.75, 0.75))
        cropped, offset = roi.crop(frame)
        self.assertEqual(roi.pixel_bounds(frame.shape), (50, 25, 151, 76))
        self.assertEqual(cropped.shape, (51, 101, 3))
        self.assertEqual(offset, (50, 25))

    def test_settings_parse_roi_from_config(self):
        config = ConfigParser(interpolation=None)
        config.read_string("[roi]\nenabled = True\nbox = 0.1, 0.2, 0.9, 1")
        with patch("src.configs.settings.get_rtsp_url"), patch.object(Settings, "validate"):
            settings = Settings(config)
        self.assertTrue(settings.roi_enabled)
        self.assertEqual(settings.roi_box, (0.1, 0.2, 0.9, 1.0))

    def test_settings_rejects_invalid_roi_switch(self):
        config = ConfigParser(interpolation=None)
        config.read_string("[roi]\nenabled = yes")
        with (
            patch("src.configs.settings.get_rtsp_url"),
            self.assertRaisesRegex(ValueError, "ROI_ENABLED"),
        ):
            Settings(config)


class ROIBackendTests(unittest.TestCase):
    def make_backend(self, backend_class, roi=None):
        backend = backend_class.__new__(backend_class)
        backend.roi = roi or InferenceROI(True, (0.25, 0.25, 0.75, 0.75))
        backend.settings = SimpleNamespace(imgsz=320, conf=0.3, iou=0.45)
        backend.tracker = None
        backend.torch = torch
        backend.boxes_class = Boxes
        if backend_class is TensorRTBackend:
            backend.model = SimpleNamespace(
                predict=lambda **kwargs: [SimpleNamespace(boxes=Boxes(
                    torch.tensor([[10, 10, 60, 40, 0.9, 2]]), kwargs["source"].shape[:2]
                ))]
            )
        else:
            backend.preprocessor = Preprocessor(320, 320)
            backend.postprocessor = Postprocessor(0.3, 0.45)
            # A 200x100 crop becomes 320x160 plus 80 pixels padding per side.
            output = np.array([[[16, 96, 96, 144, 0.9, 2]]], dtype=np.float32)
            backend.input_name = "images"
            backend.session = SimpleNamespace(run=lambda *args: [output])
            backend.input_layer = "input"
            backend.output_layer = "output"
            backend.infer_request = SimpleNamespace(infer=lambda inputs: {"output": output})
        return backend

    def test_all_backends_restore_box_after_crop_and_letterbox(self):
        frame = np.zeros((200, 400, 3), dtype=np.uint8)
        for backend_class in (ONNXBackend, OpenVINOBackend, TensorRTBackend):
            with self.subTest(backend=backend_class.__name__):
                backend = self.make_backend(backend_class)
                detections = backend.predict(frame)
                self.assertEqual(detections[0][:4], (110, 60, 160, 90))
                self.assertEqual(detections[0][5], 2)
                self.assertEqual(len(detections[0]), 6)

    def test_tracking_and_optical_flow_receive_original_coordinates_and_frames(self):
        frame = np.zeros((200, 400, 3), dtype=np.uint8)
        history = [np.zeros((200, 400), dtype=np.uint8)]
        for backend_class in (ONNXBackend, OpenVINOBackend, TensorRTBackend):
            with self.subTest(backend=backend_class.__name__):
                backend = self.make_backend(backend_class)
                calls = []

                def update(boxes, image, **options):
                    calls.append((boxes, image, options))
                    return [(110, 60, 160, 90, 0.9, 2, 7)]

                backend.tracker = SimpleNamespace(update=update)
                detections = backend.predict(frame, intermediate_frames=history)
                boxes, image, options = calls[0]
                np.testing.assert_allclose(boxes.xyxy.numpy(), [[110, 60, 160, 90]])
                self.assertEqual(boxes.orig_shape, (200, 400))
                self.assertIs(image, frame)
                self.assertIs(options["intermediate_frames"], history)
                self.assertEqual(detections[0][6], 7)

    def test_tensorrt_crop_from_origin_still_uses_source_shape_for_tracking(self):
        backend = self.make_backend(TensorRTBackend, InferenceROI(True, (0, 0, 0.5, 0.5)))
        frame = np.zeros((200, 400, 3), dtype=np.uint8)
        calls = []
        backend.tracker = SimpleNamespace(update=lambda boxes, image: calls.append(boxes) or [])
        backend.predict(frame)
        self.assertEqual(calls[0].orig_shape, frame.shape[:2])
        np.testing.assert_allclose(calls[0].xyxy.numpy(), [[10, 10, 60, 40]])

    def test_disabled_roi_preserves_original_input_in_every_backend(self):
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        for backend_class in (ONNXBackend, OpenVINOBackend, TensorRTBackend):
            with self.subTest(backend=backend_class.__name__):
                backend = self.make_backend(backend_class, InferenceROI(False))
                detections = backend.predict(frame)
                self.assertEqual(detections[0][:4], (10, 10, 60, 40))


class ROIComparisonTests(unittest.TestCase):
    def test_both_branches_measure_same_region_and_requested_classes(self):
        detections = [(0, 0, 10, 10, 0.9, 2), (110, 60, 140, 90, 0.8, 3), (110, 60, 140, 90, 0.8, 0)]
        bounds = (100, 50, 200, 100)
        selected = detections_in_roi(detections, bounds, {2, 3, 5, 7})
        self.assertEqual(selected, [detections[1]])
        record = {"full": {"detections": detections, "milliseconds": 10}}
        stats = summarize([record], "full", bounds, {2, 3, 5, 7})
        self.assertEqual(stats["detections_in_roi"], 1)
        self.assertEqual(stats["per_class_in_roi"], {3: 1})

    def test_comparison_reuses_same_frame_alternates_order_and_restores_roi(self):
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        roi = InferenceROI(True, (0.25, 0.25, 0.75, 0.75))
        original = InferenceROI()
        calls = []
        backend = SimpleNamespace(roi=original)

        def predict(image):
            self.assertIs(image, frame)
            calls.append(backend.roi.enabled)
            return []

        backend.predict = predict
        compare_frame(backend, frame, roi, 0)
        compare_frame(backend, frame, roi, 1)
        self.assertEqual(calls, [False, True, True, False])
        self.assertIs(backend.roi, original)

    def test_comparison_restores_roi_after_backend_error(self):
        original = InferenceROI()
        backend = SimpleNamespace(roi=original)
        backend.predict = lambda frame: (_ for _ in ()).throw(RuntimeError("inference failed"))
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            compare_frame(backend, np.zeros((10, 10, 3)), InferenceROI(True), 0)
        self.assertIs(backend.roi, original)


if __name__ == "__main__":
    unittest.main()
