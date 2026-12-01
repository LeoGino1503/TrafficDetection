from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from ultralytics.engine.results import Boxes

from src.inference.openvino_backend import OpenVINOBackend
from src.inference.onnx_backend import ONNXBackend
from src.inference.tensorrt_backend import TensorRTBackend
from src.tracking.object_tracker import ObjectTracker


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_standalone_tracker_assigns_stable_ids():
    tracker = ObjectTracker(
        PROJECT_ROOT / "data" / "tracking" / "bytetrack.yaml",
        device="cpu"
    )
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    first_boxes = Boxes(
        torch.tensor([[10, 10, 30, 30, 0.9, 2]], dtype=torch.float32),
        frame.shape[:2]
    )
    next_boxes = Boxes(
        torch.tensor([[12, 10, 32, 30, 0.9, 2]], dtype=torch.float32),
        frame.shape[:2]
    )

    first = tracker.update(first_boxes, frame)
    second = tracker.update(next_boxes, frame)

    assert len(first[0]) == 7
    assert second[0][6] == first[0][6]


def test_tracker_preserves_unmatched_detections_without_ids():
    class FakeTracker:
        def update(self, tracker_input, frame):
            assert len(tracker_input) == 2
            return np.array(
                [[10, 10, 30, 30, 7, 0.9, 2, 0]],
                dtype=np.float32
            )

    tracker = ObjectTracker.__new__(ObjectTracker)
    tracker.tracker = FakeTracker()
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    boxes = Boxes(
        torch.tensor([
            [10, 10, 30, 30, 0.9, 2],
            [50, 50, 80, 80, 0.8, 2]
        ], dtype=torch.float32),
        frame.shape[:2]
    )

    detections = tracker.update(boxes, frame)

    assert detections[0][:4] == (10, 10, 30, 30)
    assert np.isclose(detections[0][4], 0.9)
    assert detections[0][5:] == (2, 7)
    assert detections[1][:4] == (50, 50, 80, 80)
    assert np.isclose(detections[1][4], 0.8)
    assert detections[1][5:] == (2,)


def test_pyrlk_preserves_track_id_across_zero_iou():
    tracker = ObjectTracker(
        PROJECT_ROOT / "data" / "tracking" / "customtrack.yaml",
        pyrlk_enabled=True
    )
    tracker.tracker.distance_association_enabled = False
    rng = np.random.default_rng(42)
    texture = cv2.resize(
        rng.integers(30, 255, (12, 12, 3), dtype=np.uint8),
        (60, 60),
        interpolation=cv2.INTER_CUBIC
    )
    first_frame = np.zeros((140, 220, 3), dtype=np.uint8)
    second_frame = np.zeros_like(first_frame)
    first_frame[30:90, 20:80] = texture
    second_frame[30:90, 85:145] = texture
    first_boxes = Boxes(
        torch.tensor([[20, 30, 80, 90, 0.95, 2]], dtype=torch.float32),
        first_frame.shape[:2]
    )
    second_boxes = Boxes(
        torch.tensor([[85, 30, 145, 90, 0.95, 2]], dtype=torch.float32),
        second_frame.shape[:2]
    )

    first = tracker.update(first_boxes, first_frame)
    second = tracker.update(second_boxes, second_frame)

    assert first[0][6] == second[0][6]


def test_distance_fallback_keeps_id_when_boxes_do_not_overlap():
    tracker = ObjectTracker(
        PROJECT_ROOT / "data" / "tracking" / "customtrack.yaml"
    )
    frame = np.zeros((120, 180, 3), dtype=np.uint8)
    first_boxes = Boxes(
        torch.tensor([[10, 40, 30, 60, 0.99, 2]], dtype=torch.float32),
        frame.shape[:2],
    )
    next_boxes = Boxes(
        torch.tensor([[90, 40, 110, 60, 0.99, 2]], dtype=torch.float32),
        frame.shape[:2],
    )

    first = tracker.update(first_boxes, frame)
    second = tracker.update(next_boxes, frame)

    assert first[0][6] == second[0][6]


def test_distance_fallback_recovers_after_missed_frames():
    frame = np.zeros((120, 180, 3), dtype=np.uint8)
    first_boxes = Boxes(
        torch.tensor([[10, 40, 30, 60, 0.99, 2]], dtype=torch.float32),
        frame.shape[:2],
    )
    recovered_boxes = Boxes(
        torch.tensor([[100, 40, 120, 60, 0.99, 2]], dtype=torch.float32),
        frame.shape[:2],
    )

    for missed_frames in (1, 2):
        tracker = ObjectTracker(
            PROJECT_ROOT / "data" / "tracking" / "customtrack.yaml"
        )
        first = tracker.update(first_boxes, frame)
        empty_boxes = Boxes(
            torch.empty((0, 6), dtype=torch.float32),
            frame.shape[:2],
        )
        for _ in range(missed_frames):
            tracker.update(empty_boxes, frame)

        recovered = tracker.update(recovered_boxes, frame)

        assert recovered[0][6] == first[0][6]


def test_distance_fallback_keeps_oppositely_moving_vehicle_ids():
    tracker = ObjectTracker(
        PROJECT_ROOT / "data" / "tracking" / "customtrack.yaml"
    )
    frame = np.zeros((100, 240, 3), dtype=np.uint8)
    boxes_by_frame = (
        [[10, 30, 30, 50, 0.95, 2], [170, 30, 190, 50, 0.95, 2]],
        [[35, 30, 55, 50, 0.95, 2], [145, 30, 165, 50, 0.95, 2]],
        [[60, 30, 80, 50, 0.95, 2], [120, 30, 140, 50, 0.95, 2]],
    )
    results = []
    for rows in boxes_by_frame:
        boxes = Boxes(
            torch.tensor(rows, dtype=torch.float32),
            frame.shape[:2],
        )
        results.append(tracker.update(boxes, frame))

    first_ids = [
        result[6]
        for result in sorted(results[0], key=lambda result: result[0])
    ]
    final_ids = [
        result[6]
        for result in sorted(results[-1], key=lambda result: result[0])
    ]

    assert final_ids == first_ids


def test_distance_assignment_is_one_to_one_for_multiple_vehicles():
    tracker = ObjectTracker(
        PROJECT_ROOT / "data" / "tracking" / "customtrack.yaml"
    )
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    first_boxes = Boxes(
        torch.tensor([
            [10, 20, 30, 40, 0.95, 2],
            [50, 20, 70, 40, 0.95, 2],
        ], dtype=torch.float32),
        frame.shape[:2],
    )
    next_boxes = Boxes(
        torch.tensor([
            [90, 20, 110, 40, 0.95, 2],
            [130, 20, 150, 40, 0.95, 2],
        ], dtype=torch.float32),
        frame.shape[:2],
    )

    first = tracker.update(first_boxes, frame)
    second = tracker.update(next_boxes, frame)
    first_ids = [
        result[6]
        for result in sorted(first, key=lambda result: result[0])
    ]
    second_ids = [
        result[6]
        for result in sorted(second, key=lambda result: result[0])
    ]

    assert second_ids == first_ids
    assert len(set(second_ids)) == 2


def test_stationary_vehicle_keeps_id():
    tracker = ObjectTracker(
        PROJECT_ROOT / "data" / "tracking" / "customtrack.yaml"
    )
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    boxes = Boxes(
        torch.tensor([[30, 30, 50, 50, 0.95, 2]], dtype=torch.float32),
        frame.shape[:2],
    )

    first = tracker.update(boxes, frame)
    second = tracker.update(boxes, frame)
    third = tracker.update(boxes, frame)

    assert first[0][6] == second[0][6] == third[0][6]


def test_distance_fallback_accepts_direction_change():
    tracker = ObjectTracker(
        PROJECT_ROOT / "data" / "tracking" / "customtrack.yaml"
    )
    frame = np.zeros((100, 120, 3), dtype=np.uint8)
    results = []
    for x1 in (10, 60, 20):
        boxes = Boxes(
            torch.tensor(
                [[x1, 30, x1 + 20, 50, 0.95, 2]],
                dtype=torch.float32,
            ),
            frame.shape[:2],
        )
        results.append(tracker.update(boxes, frame))

    assert results[0][0][6] == results[1][0][6] == results[2][0][6]


def test_distance_fallback_does_not_match_different_classes():
    tracker = ObjectTracker(
        PROJECT_ROOT / "data" / "tracking" / "customtrack.yaml"
    )
    frame = np.zeros((100, 180, 3), dtype=np.uint8)
    first_boxes = Boxes(
        torch.tensor([[10, 30, 30, 50, 0.95, 2]], dtype=torch.float32),
        frame.shape[:2],
    )
    next_boxes = Boxes(
        torch.tensor([[90, 30, 110, 50, 0.95, 3]], dtype=torch.float32),
        frame.shape[:2],
    )

    first = tracker.update(first_boxes, frame)
    second = tracker.update(next_boxes, frame)

    assert len(second[0]) == 6
    tracked_ids = [
        detection[6]
        for detection in second
        if len(detection) == 7
    ]
    assert first[0][6] not in tracked_ids


def test_distance_fallback_does_not_predict_twice():
    tracker = ObjectTracker(
        PROJECT_ROOT / "data" / "tracking" / "customtrack.yaml"
    )
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    boxes = Boxes(
        torch.tensor([[10, 30, 30, 50, 0.95, 2]], dtype=torch.float32),
        frame.shape[:2],
    )
    predict = tracker.tracker.multi_predict
    predict_calls = 0

    def count_predictions(tracks):
        nonlocal predict_calls
        predict_calls += 1
        return predict(tracks)

    tracker.tracker.multi_predict = count_predictions
    tracker.update(boxes, frame)

    assert predict_calls == 1


def test_tensorrt_backend_runs_predict_then_tracker():
    class FakeModel:
        called_predict = False

        def predict(self, **kwargs):
            self.called_predict = True
            return [SimpleNamespace(boxes=None)]

    class FakeTracker:
        called_update = False

        def update(self, boxes, frame):
            self.called_update = True
            assert boxes is None
            return []

    backend = TensorRTBackend.__new__(TensorRTBackend)
    backend.settings = SimpleNamespace(
        imgsz=640,
        conf=0.35,
        iou=0.45
    )
    backend.model = FakeModel()
    backend.tracker = FakeTracker()

    detections = backend.predict(
        np.zeros((100, 100, 3), dtype=np.uint8)
    )

    assert detections == []
    assert backend.model.called_predict
    assert backend.tracker.called_update


def test_onnx_backend_passes_detections_to_tracker():
    class FakePreprocessor:
        def process(self, frame):
            return np.zeros((1, 3, 10, 10)), 1.0, 0, 0

    class FakeSession:
        def run(self, output_names, inputs):
            assert list(inputs) == ["input"]
            return [np.zeros((1, 6), dtype=np.float32)]

    class FakePostprocessor:
        def process(self, outputs, shape, ratio, pad_x, pad_y):
            return [(10, 10, 30, 30, 0.9, 2)]

    class FakeTracker:
        def update(self, boxes, frame):
            assert isinstance(boxes, Boxes)
            assert np.allclose(
                boxes.data,
                [[10, 10, 30, 30, 0.9, 2]]
            )
            assert frame.shape == (100, 100, 3)
            return [(10, 10, 30, 30, 0.9, 2, 1)]

    backend = ONNXBackend.__new__(ONNXBackend)
    backend.input_name = "input"
    backend.session = FakeSession()
    backend.preprocessor = FakePreprocessor()
    backend.postprocessor = FakePostprocessor()
    backend.torch = torch
    backend.boxes_class = Boxes
    backend.tracker = FakeTracker()

    detections = backend.predict(
        np.zeros((100, 100, 3), dtype=np.uint8)
    )

    assert detections == [(10, 10, 30, 30, 0.9, 2, 1)]


def test_openvino_backend_passes_detections_to_tracker():
    class FakePreprocessor:
        def process(self, frame):
            return np.zeros((1, 3, 10, 10)), 1.0, 0, 0

    class FakeCompiledModel:
        def __call__(self, inputs):
            return {"output": np.zeros((1, 6))}

    class FakePostprocessor:
        def process(self, outputs, shape, ratio, pad_x, pad_y):
            return [(10, 10, 30, 30, 0.9, 2)]

    class FakeTracker:
        def update(self, boxes, frame):
            assert isinstance(boxes, Boxes)
            assert np.allclose(
                boxes.data,
                [[10, 10, 30, 30, 0.9, 2]]
            )
            assert frame.shape == (100, 100, 3)
            return [(10, 10, 30, 30, 0.9, 2, 1)]

    backend = OpenVINOBackend.__new__(OpenVINOBackend)
    backend.input_layer = "input"
    backend.output_layer = "output"
    backend.compiled_model = FakeCompiledModel()
    backend.preprocessor = FakePreprocessor()
    backend.postprocessor = FakePostprocessor()
    backend.torch = torch
    backend.boxes_class = Boxes
    backend.tracker = FakeTracker()

    detections = backend.predict(
        np.zeros((100, 100, 3), dtype=np.uint8)
    )

    assert detections == [(10, 10, 30, 30, 0.9, 2, 1)]
