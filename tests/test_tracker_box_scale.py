import unittest
from types import SimpleNamespace

import numpy as np
from ultralytics.engine.results import Boxes

from src.tracking.object_tracker import ObjectTracker


class TrackerBoxScaleTests(unittest.TestCase):
    def test_person_gets_id_on_first_observation_after_empty_frame(self):
        tracker = ObjectTracker("customtrack.yaml")
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        tracker.update(None, frame)
        boxes = Boxes(np.array([[100, 50, 120, 100, .5, 0]], dtype=np.float32), frame.shape[:2])
        result = tracker.update(boxes, frame)
        self.assertEqual(len(result[0]), 7)
        next_result = tracker.update(boxes, frame)
        self.assertEqual(next_result[0][6], result[0][6])

    def test_expanded_boxes_are_visible_even_before_id_confirmation(self):
        tracker = ObjectTracker.__new__(ObjectTracker)
        tracker.class_box_scales = {0: 5}
        tracker.display_scaled_boxes = True
        tracker.tracker = SimpleNamespace(update=lambda boxes, frame: np.empty((0, 8)))
        boxes = Boxes(np.array([[10, 10, 30, 50, .9, 0], [40, 10, 60, 50, .8, 3]], dtype=np.float32), (100, 100))
        result = tracker.update(boxes, np.zeros((100, 100, 3), dtype=np.uint8))
        self.assertEqual(result[0][:4], (0, 0, 70, 99))
        self.assertEqual(result[1][:4], (40, 10, 60, 50))

    def test_confirmed_id_uses_expanded_display_box(self):
        tracker = ObjectTracker.__new__(ObjectTracker)
        tracker.class_box_scales = {0: 1.2}
        tracker.display_scaled_boxes = True
        tracker.tracker = SimpleNamespace(update=lambda boxes, frame: np.array([[8, 6, 32, 54, 7, .9, 0, 0]]))
        boxes = Boxes(np.array([[10, 10, 30, 50, .9, 0]], dtype=np.float32), (100, 100))
        result = tracker.update(boxes, np.zeros((100, 100, 3), dtype=np.uint8))
        self.assertEqual(result[0][:4], (8, 6, 32, 54))
        self.assertEqual(result[0][6], 7)

    def test_person_expands_for_association_but_output_and_other_classes_do_not(self):
        tracker = ObjectTracker.__new__(ObjectTracker)
        tracker.class_box_scales = {0: 1.2}
        captured = []

        def update(boxes, frame):
            captured.append(boxes.data.copy())
            return np.array([[8, 6, 32, 54, 7, .9, 0, 0]], dtype=np.float32)

        tracker.tracker = SimpleNamespace(update=update)
        data = np.array([[10, 10, 30, 50, .9, 0], [40, 10, 60, 50, .8, 3]], dtype=np.float32)
        original = data.copy()
        result = tracker.update(Boxes(data, (100, 100)), np.zeros((100, 100, 3), dtype=np.uint8))
        np.testing.assert_allclose(captured[0][0, :4], [8, 6, 32, 54])
        np.testing.assert_allclose(captured[0][1], original[1])
        np.testing.assert_array_equal(data, original)
        self.assertEqual(result[0][:4], (10, 10, 30, 50))
        self.assertEqual(result[0][6], 7)
        self.assertEqual(len(result[1]), 6)


if __name__ == "__main__":
    unittest.main()
