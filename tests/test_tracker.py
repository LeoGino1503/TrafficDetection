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
from src.visualization.drawer import Drawer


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


def test_pyrlk_uses_intermediate_camera_frames_to_keep_motorcycle_trail():
    rng = np.random.default_rng(42)
    texture = cv2.resize(
        rng.integers(35, 255, (11, 10), dtype=np.uint8),
        (44, 48), interpolation=cv2.INTER_CUBIC,
    )
    initial = np.full((300, 500), 15, dtype=np.uint8)
    initial[50:98, 300:344] = texture
    frames = []
    for step in range(8):
        scale = 1 + 0.05 * step
        x, y = 300 - 20 * step, 50 + 10 * step
        transform = np.array(
            [[scale, 0, x - 300 * scale], [0, scale, y - 50 * scale]],
            dtype=np.float32,
        )
        frames.append(cv2.warpAffine(initial, transform, (500, 300), borderValue=15))

    far = Boxes(torch.tensor([[300, 50, 344, 98, 0.58, 3]]), initial.shape)
    near = Boxes(torch.tensor([[x, y, x + 44 * scale, y + 48 * scale, 0.58, 3]]), initial.shape)
    for history in ((), frames[1:-1]):
        tracker = ObjectTracker("customtrack.yaml", pyrlk_enabled=True)
        # Isolate the effect of optical flow from the distance fallback.
        tracker.tracker.distance_association_enabled = False
        tracker.tracker.args.match_thresh = 0.35
        before = tracker.update(far, frames[0])
        after = tracker.update(near, frames[-1], intermediate_frames=history)
        assert (before[0][6] == after[0][6]) == bool(history)
        if history:
            drawer = Drawer()
            drawer.draw(cv2.cvtColor(frames[0], cv2.COLOR_GRAY2BGR), before)
            drawer.draw(cv2.cvtColor(frames[-1], cv2.COLOR_GRAY2BGR), after)
            assert len(drawer.trails) == 1
            assert len(next(iter(drawer.trails.values()))["points"]) > 1


def test_fast_vehicle_keeps_id_and_trail_beyond_the_distance_gate():
    rng = np.random.default_rng(42)
    texture = cv2.resize(rng.integers(30, 240, (12, 10), dtype=np.uint8), (40, 58))
    for enable_long_jump in (False, True):
        tracker = ObjectTracker("customtrack.yaml", pyrlk_enabled=True)
        if not enable_long_jump:
            tracker.tracker.long_jump_classes.clear()
        drawer = Drawer()
        ids = []
        for x, scale in ((44, 1), (560, 1.2), (1090, 1.4)):
            frame = np.zeros((540, 1800), dtype=np.uint8)
            image = cv2.resize(texture, (round(40 * scale), round(58 * scale)))
            height, width = image.shape
            frame[100:100 + height, x:x + width] = image
            boxes = Boxes(torch.tensor([[x, 100, x + width, 100 + height, 0.9, 3]]), frame.shape)
            detections = tracker.update(boxes, frame)
            ids.append(detections[0][6])
            drawer.draw(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR), detections)

        assert (len(set(ids)) == 1) == enable_long_jump
        if enable_long_jump:
            assert len(drawer.trails) == 1
            assert len(drawer.trail_manager.get_current_trail(ids[0])["points"]) > 2


def test_long_jump_does_not_attach_id_when_two_vehicle_crops_are_indistinguishable():
    tracker = ObjectTracker("customtrack.yaml", pyrlk_enabled=True)
    texture = np.random.default_rng(42).integers(30, 240, (52, 40), dtype=np.uint8)

    def update_at(positions):
        frame = np.zeros((540, 1800), dtype=np.uint8)
        detections = []
        for x, y in positions:
            frame[y:y + 52, x:x + 40] = texture
            detections.append([x, y, x + 40, y + 52, 0.9, 3])
        return tracker.update(Boxes(torch.tensor(detections), frame.shape), frame)

    initial = update_at([(44, 210)])
    ambiguous = update_at([(560, 110), (560, 310)])
    assert len(ambiguous) == 2
    assert initial[0][6] not in {d[6] for d in ambiguous}


def test_class_zero_keeps_its_trail_moving_from_upper_right_to_lower_left():
    tracker = ObjectTracker("customtrack.yaml", pyrlk_enabled=True)
    drawer = Drawer()
    frame_shape = (720, 1800)
    tracker.update(None, np.zeros(frame_shape, dtype=np.uint8))
    texture = cv2.resize(
        np.random.default_rng(42).integers(30, 240, (15, 8), dtype=np.uint8),
        (40, 80),
    )
    tracked_ids = []
    for x, y in ((1470, 70), (1000, 240), (515, 460), (45, 610)):
        frame = np.zeros(frame_shape, dtype=np.uint8)
        frame[y:y + 80, x:x + 40] = texture
        boxes = Boxes(
            torch.tensor([[x, y, x + 40, y + 80, 0.70, 0]], dtype=torch.float32),
            frame_shape,
        )
        detections = tracker.update(boxes, frame)
        assert len(detections) == 1
        assert len(detections[0]) == 7
        tracked_ids.append(detections[0][6])
        drawer.draw(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR), detections)

    assert len(set(tracked_ids)) == 1
    assert len(drawer.trails) == 1
    trail = drawer.trail_manager.get_current_trail(tracked_ids[0])
    assert trail["points"][0][0] > trail["points"][-1][0]
    assert trail["points"][0][1] < trail["points"][-1][1]


def test_approaching_vehicle_keeps_id_and_trail_with_growing_disjoint_boxes():
    # Approaching traffic moves farther in pixels and grows between updates.
    for pyrlk_enabled in (False, True):
        tracker = ObjectTracker(
            PROJECT_ROOT / "data" / "tracking" / "customtrack.yaml",
            pyrlk_enabled=pyrlk_enabled,
        )
        drawer = Drawer(max_points_per_track=200)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        rows = (
            [610, 80, 630, 100, 0.95, 2],
            [600, 130, 640, 170, 0.95, 2],
            [580, 210, 660, 290, 0.95, 2],
            [540, 330, 700, 490, 0.95, 2],
        )
        track_ids = []
        for row in rows:
            boxes = Boxes(torch.tensor([row]), frame.shape[:2])
            detections = tracker.update(boxes, frame)
            assert len(detections) == 1
            assert len(detections[0]) == 7
            track_ids.append(detections[0][6])
            drawer.draw(frame.copy(), detections)

        assert len(set(track_ids)) == 1
        assert len(drawer.trails) == 1
        trail = drawer.trail_manager.get_current_trail(track_ids[0])
        assert len(trail["points"]) >= len(rows)
        assert trail["points"][-1][1] > trail["points"][0][1]


def test_pyrlk_predicts_box_growth_when_vehicle_approaches(monkeypatch):
    tracker = ObjectTracker(
        PROJECT_ROOT / "data" / "tracking" / "customtrack.yaml",
        pyrlk_enabled=True,
    ).tracker
    previous = np.array([
        [40, 40], [60, 40], [40, 60], [60, 60], [50, 50],
    ], dtype=np.float32).reshape(-1, 1, 2)
    # Zoom by 1.5 about (50, 50), then move down 30 pixels.
    current = (previous - 50) * 1.5 + [50, 80]
    current = current.astype(np.float32)
    status = np.ones((len(previous), 1), dtype=np.uint8)
    outputs = iter(((current, status, None), (previous, status, None)))
    monkeypatch.setattr(
        cv2, "calcOpticalFlowPyrLK", lambda *args, **kwargs: next(outputs)
    )
    track = SimpleNamespace(
        track_id=1,
        mean=np.array([50, 50, 40, 40, 0, 0, 0, 0], dtype=np.float64),
    )
    tracker._previous_gray = np.zeros((160, 160), dtype=np.uint8)
    tracker._points_by_track[1] = previous
    tracker._boxes_by_track[1] = track.mean[:4].copy()

    tracker._pre_first_associate(
        [track], [], np.zeros((160, 160, 3), dtype=np.uint8), None
    )

    np.testing.assert_allclose(track.mean[:4], [50, 80, 60, 60], atol=0.01)


def test_pyrlk_keeps_id_when_textured_vehicle_moves_closer():
    tracker = ObjectTracker(
        PROJECT_ROOT / "data" / "tracking" / "customtrack.yaml",
        pyrlk_enabled=True,
    )
    # Isolate optical flow from distance recovery and require a close box fit.
    tracker.tracker.distance_association_enabled = False
    tracker.tracker.args.match_thresh = 0.25
    rng = np.random.default_rng(42)
    texture = cv2.resize(
        rng.integers(30, 255, (12, 12, 3), dtype=np.uint8),
        (60, 60), interpolation=cv2.INTER_CUBIC,
    )
    first_frame = np.zeros((220, 220, 3), dtype=np.uint8)
    first_frame[50:110, 50:110] = texture
    second_frame = cv2.warpAffine(
        first_frame,
        np.array([[1.4, 0, -32], [0, 1.4, -2]], dtype=np.float32),
        (220, 220),
    )
    first_boxes = Boxes(
        torch.tensor([[50, 50, 110, 110, 0.95, 2]]), first_frame.shape[:2],
    )
    second_boxes = Boxes(
        torch.tensor([[38, 68, 122, 152, 0.95, 2]]), second_frame.shape[:2],
    )

    first = tracker.update(first_boxes, first_frame)
    second = tracker.update(second_boxes, second_frame)

    assert len(second) == 1
    assert len(second[0]) == 7
    assert second[0][6] == first[0][6]


def test_motorcycle_and_overlapping_rider_keep_separate_ids_and_trail():
    tracker = ObjectTracker("customtrack.yaml", pyrlk_enabled=True)
    frame = np.zeros((300, 380, 3), dtype=np.uint8)
    drawer = Drawer()
    tracker.update(None, frame)  # Vehicles enter after the stream starts.

    def observe(rows):
        boxes = Boxes(torch.tensor(rows, dtype=torch.float32), frame.shape[:2])
        result = tracker.update(boxes, frame)
        drawer.draw(frame.copy(), result)
        return {d[5]: d for d in result}

    first = observe([[240, 60, 270, 105, 0.52, 3]])
    motorcycle_id = first[3][6]
    # Only the rider is detected at the motorcycle's previous location.
    rider = observe([[240, 50, 270, 94, 0.74, 0]])
    rider_id = rider[0][6]
    assert rider_id != motorcycle_id
    recovered = observe([
        [240, 50, 270, 94, 0.74, 0],
        [130, 140, 190, 230, 0.58, 3],
    ])
    assert recovered[3][6] == motorcycle_id
    assert recovered[0][6] == rider_id
    assert len(drawer.trail_manager.get_current_trail(motorcycle_id)["points"]) >= 2


def test_lost_rider_box_cannot_suppress_a_new_motorcycle_track():
    tracker = ObjectTracker("customtrack.yaml", pyrlk_enabled=True)
    frame = np.zeros((110, 110, 3), dtype=np.uint8)
    drawer = Drawer()

    def observe(row):
        boxes = Boxes(torch.tensor([row]), frame.shape[:2])
        detections = tracker.update(boxes, frame)
        drawer.draw(frame.copy(), detections)
        return detections[0]

    for _ in range(3):
        rider = observe([10, 10, 40, 65, 0.8, 0])
    first = observe([10, 10, 40, 65, 0.40, 3])
    second = observe([12, 22, 44, 80, 0.45, 3])

    assert first[6] != rider[6]
    assert second[6] == first[6]
    trail = drawer.trail_manager.get_current_trail(first[6])
    assert len(trail["points"]) >= 2


def test_weaker_new_motorcycle_needs_a_second_observation():
    tracker = ObjectTracker("customtrack.yaml")
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    tracker.update(None, frame)
    boxes = Boxes(torch.tensor([[20, 20, 40, 60, 0.3, 3]]), frame.shape[:2])
    assert len(tracker.update(boxes, frame)[0]) == 6
    pending_id = tracker.tracker.tracked_stracks[0].track_id
    assert tracker.update(None, frame) == []
    assert tracker.update(boxes, frame)[0][6] == pending_id


def test_distance_fallback_confirms_a_new_fast_track():
    tracker = ObjectTracker(
        PROJECT_ROOT / "data" / "tracking" / "customtrack.yaml"
    )
    frame = np.zeros((120, 240, 3), dtype=np.uint8)
    empty_boxes = Boxes(
        torch.empty((0, 6), dtype=torch.float32),
        frame.shape[:2],
    )
    first_boxes = Boxes(
        torch.tensor([[10, 40, 30, 60, 0.99, 2]], dtype=torch.float32),
        frame.shape[:2],
    )
    next_boxes = Boxes(
        torch.tensor([[100, 40, 120, 60, 0.99, 2]], dtype=torch.float32),
        frame.shape[:2],
    )

    # Frame 1 has no detections, so the next new track is unconfirmed.
    tracker.update(empty_boxes, frame)
    first = tracker.update(first_boxes, frame)
    pending_id = tracker.tracker.tracked_stracks[0].track_id
    second = tracker.update(next_boxes, frame)

    assert len(first[0]) == 6
    assert len(second[0]) == 7
    assert second[0][6] == pending_id


def test_distance_fallback_matches_low_confidence_detection():
    tracker = ObjectTracker(
        PROJECT_ROOT / "data" / "tracking" / "customtrack.yaml"
    )
    frame = np.zeros((120, 240, 3), dtype=np.uint8)
    first = Boxes(
        torch.tensor([[10, 40, 30, 60, 0.99, 2]], dtype=torch.float32),
        frame.shape[:2],
    )
    second = Boxes(
        torch.tensor([[100, 40, 120, 60, 0.08, 2]], dtype=torch.float32),
        frame.shape[:2],
    )

    initial = tracker.update(first, frame)
    recovered = tracker.update(second, frame)

    assert recovered[0][6] == initial[0][6]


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

    assert len(second) == 1
    assert second[0][5] == 3
    assert second[0][6] != first[0][6]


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
    history = [np.zeros((100, 100), dtype=np.uint8)]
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
        def update(self, boxes, frame, *, intermediate_frames):
            assert intermediate_frames is history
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
        np.zeros((100, 100, 3), dtype=np.uint8),
        intermediate_frames=history,
    )

    assert detections == [(10, 10, 30, 30, 0.9, 2, 1)]


def test_openvino_backend_passes_detections_to_tracker():
    class FakePreprocessor:
        def process(self, frame):
            return np.zeros((1, 3, 10, 10)), 1.0, 0, 0

    class FakeInferRequest:
        def infer(self, inputs):
            assert list(inputs) == ["input"]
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
    backend.infer_request = FakeInferRequest()
    backend.preprocessor = FakePreprocessor()
    backend.postprocessor = FakePostprocessor()
    backend.torch = torch
    backend.boxes_class = Boxes
    backend.tracker = FakeTracker()

    detections = backend.predict(
        np.zeros((100, 100, 3), dtype=np.uint8)
    )

    assert detections == [(10, 10, 30, 30, 0.9, 2, 1)]
