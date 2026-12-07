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

    def infer(self, tensor, *, conf_threshold, collect_evidence=False):
        return self.infer_batch(tensor, conf_thresholds=[conf_threshold], collect_evidence=collect_evidence)[0]

    def infer_batch(self, tensor, *, conf_thresholds, collect_evidence=False):
        self.batch_sizes.append(len(tensor))
        self.input_shape = tensor.shape
        return [
            [
                {"class_id": int(round(sample[0, 0, 0] * 255)),
                 "confidence": 0.8, "bbox": [80, 80, 240, 240]}
            ] if threshold <= 0.8 else []
            for sample, threshold in zip(tensor, conf_thresholds)
        ]

    def get_metrics(self):
        return {
            "execution_id": len(self.batch_sizes),
            "input_shape": self.input_shape,
            "output_shape": (self.input_shape[0], 1, 6),
            "batch_size": self.input_shape[0],
            "inference_ms": 6.0, "h2d_ms": 1.0, "d2h_ms": 2.0, "total_ms": 9.0,
        }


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
        for key, expected in (("inference_ms", 18.0), ("h2d_ms", 3.0), ("d2h_ms", 6.0), ("total_ms", 27.0)):
            self.assertEqual(sum(item[key] for item in result["executions"]), expected)
            self.assertTrue(all(key not in row for row in result["roi_metrics"]))
        self.assertEqual([row["execution_index"] for row in result["roi_metrics"]], [0, 0, 1, 1, 2])
        self.assertEqual([row["input_shape"][0] for row in result["executions"]], [2, 2, 1])
        self.assertEqual([row["output_shape"][0] for row in result["executions"]], [2, 2, 1])
        self.assertEqual(result["tensorrt_execution_count"], 3)
        self.assertEqual(result["dummy_roi_count"], 0)

        result = dynamic.process_frame(0, None, 1, frame_time=0.1)
        self.assertEqual(result["inferred_roi_ids"], [])
        self.assertEqual(result["executions"], [])
        self.assertEqual(result["tensorrt_execution_count"], 0)
        self.assertEqual(batch_backend.batch_sizes, [2, 2, 1])

    def test_exact_engine_limit_and_different_roi_fps(self):
        rois = [
            {
                "id": roi_id, "target_fps": fps,
                "points": [[0, 0], [1, 0], [1, 1], [0, 1]],
            }
            for roi_id, fps in (("fast", 5), ("slow", 1))
        ]
        frame = np.zeros((320, 320, 3), dtype=np.uint8)
        for strategy, first_batches in (
            (SequentialROIInference, [1, 1]),
            (DynamicBatchROIInference, [2]),
        ):
            with self.subTest(strategy=strategy.__name__):
                executor, backend = self.make_executor(strategy, rois)
                result = executor.process_frame(0, frame, 0, frame_time=0)
                self.assertEqual([b["batch_size"] for b in result["executions"]], first_batches)
                result = executor.process_frame(0, None, 1, frame_time=0.1)
                self.assertEqual(result["executions"], [])
                result = executor.process_frame(0, frame, 2, frame_time=0.2)
                self.assertEqual(result["inferred_roi_ids"], ["fast"])
                self.assertEqual(backend.batch_sizes, [*first_batches, 1])

    def test_cross_roi_nms_preserves_overlapping_detections_of_different_classes(self):
        executor, _ = self.make_executor(DynamicBatchROIInference, [])
        detections = [
            {"bbox": [10, 10, 30, 30], "confidence": 0.9, "class_id": 2},
            {"bbox": [10, 10, 30, 30], "confidence": 0.8, "class_id": 2},
            {"bbox": [10, 10, 30, 30], "confidence": 0.7, "class_id": 7},
        ]
        self.assertEqual(executor.merge_detections(detections), [detections[0], detections[2]])

    def test_full_frame_fallback_uses_a_single_item_batch(self):
        executor, backend = self.make_executor(DynamicBatchROIInference, [])
        result = executor.process_frame(0, np.zeros((320, 320, 3), dtype=np.uint8), 0)

        self.assertEqual(backend.batch_sizes, [1])
        self.assertEqual(result["inferred_roi_ids"], ["full_frame"])
        self.assertEqual(result["detections"][0]["bbox"], [80.0, 80.0, 240.0, 240.0])


if __name__ == "__main__":
    unittest.main()
