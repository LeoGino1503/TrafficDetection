import unittest

import numpy as np

from src.detection import Detection, postprocess, preprocess
from src.python_pipeline import draw
from src.report import comparable, percentile
from src.tracking import RoadBoTSORT, Trails


class PipelineTests(unittest.TestCase):
    def test_letterbox_inverse_and_filter(self):
        frame = np.zeros((723, 1281, 3), dtype=np.uint8)
        frame[:, :, 2] = 255
        tensor, transform = preprocess(frame)
        sx, sy, left, top, _, _ = transform
        self.assertEqual(tensor.shape, (1, 3, 640, 640))
        self.assertEqual(tensor[0, 0, top, 0], 1)
        self.assertEqual(tensor[0, 0, top-1, 0], 0)
        box = [100, 149, 795, 611]
        x1, y1, x2, y2 = box
        row = [x1*sx+left, y1*sy+top, x2*sx+left, y2*sy+top, .75, 2]
        output = np.array([[row, [*row[:5], 0], [*row[:5], 2.5], [*row[:4], .1, 2],
                            [*row[:4], np.nan, 2]]], np.float32)
        detections = postprocess(output, transform, .25)
        self.assertEqual(len(detections), 1)
        np.testing.assert_allclose(detections[0].box, box, atol=.0001)

    def test_stable_id_after_nonoverlapping_jump(self):
        tracker = RoadBoTSORT(.25)
        texture = np.random.default_rng(5).integers(0, 256, size=(30, 40, 3), dtype=np.uint8)
        a = np.zeros((160, 240, 3), np.uint8)
        b = a.copy()
        a[40:70, 15:55] = texture
        b[40:70, 100:140] = texture
        first = tracker.assign([Detection((15, 40, 55, 70), .8, 2)], a)
        second = tracker.assign([Detection((100, 40, 140, 70), .8, 2)], b)
        self.assertEqual(set(first), {0})
        self.assertEqual(first, second)

    def test_trails_and_unassigned_box(self):
        a = Detection((120, 110, 160, 140), .9, 2)
        b = Detection((170, 110, 210, 145), .8, 7)
        c = Detection((220, 110, 255, 155), .7, 7)
        trails = Trails(2)
        points = trails.update([a, b, c], {0: 4, 1: 8}, {4, 8})
        self.assertEqual(list(points[4]), [(140, 140)])
        self.assertEqual(list(points[8]), [(190, 145)])
        frame = np.zeros((180, 300, 3), np.uint8)
        draw(frame, [a, b, c], {0: 4, 1: 8}, points, ["FPS 5"])
        self.assertTrue(frame[140, 140].any())
        self.assertTrue(frame[145, 190].any())
        self.assertTrue(frame[140, 220].any())
        self.assertTrue(frame[6, 6].any())
        second = frame.copy()
        draw(second, [], {}, {}, ["FPS 3"])
        self.assertFalse(np.array_equal(frame[6:39, :100], second[6:39, :100]))
        trails.update([a], {0: 4}, {4, 8})
        points = trails.update([a], {0: 4}, {4})
        self.assertEqual(len(points[4]), 2)
        self.assertNotIn(8, points)

    def test_frame_comparability_and_percentiles(self):
        config = {"status": "ok", "requested_frames": 1, "source_fps": 5}
        sample = {"frame": 31, "pts_s": 6.0}
        left = (config, [sample], [])
        self.assertIsNone(comparable(left, left))
        self.assertIn("timestamps differ", comparable(left, (config, [{**sample, "pts_s": 6.2}], [])))
        self.assertEqual(percentile([1, 3, 2], .5), 2)
        self.assertAlmostEqual(percentile([1, 2, 3], .95), 2.9)


if __name__ == "__main__":
    unittest.main()
