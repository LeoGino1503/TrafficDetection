import unittest
from types import SimpleNamespace

import numpy as np

from src.deepstream.inference.dynamic_batch_inference import DynamicBatchROIInference
from src.deepstream.inference.sequential_inference import SequentialROIInference
from src.deepstream.roi.roi_scheduler import ROIScheduler


class FakeBackend:
    max_batch_size = 2

    def __init__(self):
        self.batch_sizes = []

    def infer(self, tensor, *, conf_threshold):
        return self.infer_batch(tensor, conf_thresholds=[conf_threshold])[0]

    def infer_batch(self, tensor, *, conf_thresholds):
        self.batch_sizes.append(len(tensor))
        return [
            [
                {"class_id": int(round(sample[0, 0, 0] * 255)),
                 "confidence": 0.8, "bbox": [80, 80, 240, 240]}
            ] if threshold <= 0.8 else []
            for sample, threshold in zip(tensor, conf_thresholds)
        ]

    def get_metrics(self):
        return {"inference_ms": 6.0}


class DynamicBatchInferenceTests(unittest.TestCase):
    def make_executor(self, strategy, rois):
        config = {"source_id": 0, "source_fps": 10, "rois": rois}
        manager = SimpleNamespace(
            get_scheduler_config=lambda: config,
            get_roi=lambda source, key: next(roi for roi in rois if roi["id"] == key),
        )
        scheduler = ROIScheduler()
        scheduler.update_config(**config)
        backend = FakeBackend()
        executor = strategy(manager, scheduler, backend, input_width=320, input_height=320)
        return executor, backend

    def test_batches_due_rois_in_priority_order_and_matches_sequential(self):
        frame = np.zeros((320, 320 * 6, 3), dtype=np.uint8)
        rois = []
        for index in range(6):
            frame[:, 320 * index:320 * (index + 1)] = index
            rois.append({
                "id": str(index),
                "points": [
                    [index / 6, 0], [(index + 1) / 6, 0],
                    [(index + 1) / 6, 1], [index / 6, 1],
                ],
                "priority": 3 if index == 4 else 2,
                "enabled": index != 5,
                "target_fps": 1,
                "tracking": index != 4,
                "conf_thresh": {"2": 0.9} if index == 2 else {},
            })

        dynamic, batch_backend = self.make_executor(DynamicBatchROIInference, rois)
        sequential, single_backend = self.make_executor(SequentialROIInference, rois)

        result = dynamic.process_frame(0, frame, 0, frame_time=0)
        reference = sequential.process_frame(0, frame, 0, frame_time=0)
        self.assertEqual(batch_backend.batch_sizes, [2, 2, 1])
        self.assertEqual(single_backend.batch_sizes, [1] * 5)
        self.assertEqual(result["inferred_roi_ids"], ["4", "0", "1", "2", "3"])
        self.assertEqual(result["inferred_roi_ids"], reference["inferred_roi_ids"])
        self.assertEqual(result["detections"], reference["detections"])
        self.assertEqual([d["class_id"] for d in result["detections"]], [4, 0, 1, 3])
        np.testing.assert_allclose(
            result["detections"][0]["bbox"], [1360, 80, 1520, 240], atol=1
        )
        self.assertFalse(result["detections"][0]["tracking"])
        self.assertEqual(sum(m["gpu_inference_ms"] for m in result["roi_metrics"]), 18.0)

        result = dynamic.process_frame(0, frame, 1, frame_time=0.1)
        self.assertEqual(result["inferred_roi_ids"], [])
        self.assertEqual(batch_backend.batch_sizes, [2, 2, 1])

    def test_full_frame_fallback_uses_a_single_item_batch(self):
        executor, backend = self.make_executor(DynamicBatchROIInference, [])
        result = executor.process_frame(0, np.zeros((320, 320, 3), dtype=np.uint8), 0)

        self.assertEqual(backend.batch_sizes, [1])
        self.assertEqual(result["inferred_roi_ids"], ["full_frame"])
        self.assertEqual(result["detections"][0]["bbox"], [80.0, 80.0, 240.0, 240.0])


if __name__ == "__main__":
    unittest.main()
