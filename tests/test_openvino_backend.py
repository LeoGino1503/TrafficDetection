import unittest

from src.inference.openvino_backend import OpenVINOBackend


class FakePreprocessor:
    def process(self, frame):
        return "tensor", 1.0, 0, 0


class FakeInferRequest:
    def __init__(self):
        self.calls = []

    def infer(self, inputs):
        self.calls.append(inputs)
        return {"output": "predictions"}


class FakePostprocessor:
    def process(self, outputs, shape, ratio, pad_x, pad_y):
        return [(1, 2, 3, 4, 0.9, 0)]


class OpenVINOBackendTests(unittest.TestCase):

    def test_reuses_infer_request_and_reports_stage_timings(self):
        backend = OpenVINOBackend.__new__(OpenVINOBackend)
        backend.infer_request = FakeInferRequest()
        backend.input_layer = "input"
        backend.output_layer = "output"
        backend.preprocessor = FakePreprocessor()
        backend.postprocessor = FakePostprocessor()
        backend.tracker = None

        frame = type("Frame", (), {"shape": (10, 20, 3)})()
        detections, timings = backend.predict_profiled(frame)

        self.assertEqual(len(backend.infer_request.calls), 1)
        self.assertEqual(
            backend.infer_request.calls[0],
            {"input": "tensor"}
        )
        self.assertEqual(detections, [(1, 2, 3, 4, 0.9, 0)])
        self.assertEqual(
            set(timings),
            {
                "preprocessing",
                "OpenVINO inference",
                "YOLO postprocessing",
                "tracking"
            }
        )
        self.assertTrue(all(value >= 0 for value in timings.values()))

        backend.predict(frame)
        self.assertEqual(len(backend.infer_request.calls), 2)


if __name__ == "__main__":
    unittest.main()
