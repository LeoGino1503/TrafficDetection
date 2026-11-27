from pathlib import Path
from types import SimpleNamespace

import numpy as np
from ultralytics.engine.results import Boxes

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
        np.array([[10, 10, 30, 30, 0.9, 2]], dtype=np.float32),
        frame.shape[:2]
    )
    next_boxes = Boxes(
        np.array([[12, 10, 32, 30, 0.9, 2]], dtype=np.float32),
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
        np.array([
            [10, 10, 30, 30, 0.9, 2],
            [50, 50, 80, 80, 0.8, 2]
        ], dtype=np.float32),
        frame.shape[:2]
    )

    detections = tracker.update(boxes, frame)

    assert detections[0][:4] == (10, 10, 30, 30)
    assert np.isclose(detections[0][4], 0.9)
    assert detections[0][5:] == (2, 7)
    assert detections[1][:4] == (50, 50, 80, 80)
    assert np.isclose(detections[1][4], 0.8)
    assert detections[1][5:] == (2,)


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
