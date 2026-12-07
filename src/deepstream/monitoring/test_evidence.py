import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.deepstream.monitoring.evidence import EvidenceRecorder
from src.deepstream.monitoring.tracker_evidence import annotate_observations


class EvidenceTests(unittest.TestCase):
    def test_window_keeps_startup_warmup_and_steady_state_separate(self):
        image = np.zeros((24, 32, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            recorder = EvidenceRecorder(directory, "dynamic_batch", 5, lambda: {
                "cpu_system_percent": 25, "gpu_utilization_percent": 30,
                "ram_used_mb": 500, "gpu_memory_used_mb": 100,
            })
            recorder.record_engine(SimpleNamespace(
                profile_batch_sizes={"min": 1, "opt": 3, "max": 4},
                max_batch_size=4, initialization_ms=12,
                warmup_metrics={"elapsed_ms": 9, "executions": []},
            ))
            first = recorder.new_frame(0, 0, 0, 10_000_000, nvds_pts=11)
            first.frame = image
            recorder.record_output(0, image)
            for index in range(1, 6):
                pts = index * 200_000_000
                sample = recorder.new_frame(0, index, pts, pts + 10_000_000, nvds_pts=pts)
                sample.frame = image
                sample.b_infer_done = False
                recorder.record_inference(sample, {
                    "inference_count": 0, "executions": [], "detections": [],
                }, 0, 0, 0)
                if index == 3:
                    recorder.record_display_drop(pts)
                else:
                    recorder.record_output(pts, image)
            self.assertIsNone(recorder.new_frame(0, 6, 1_200_000_000, 1_210_000_000))
            recorder.close()

            bundle, = (Path(directory) / "dynamic_batch").iterdir()
            manifest = json.loads((bundle / "evidence.json").read_text())
            self.assertEqual(manifest["startup"]["frame"]["directory"], "startup-frame")
            self.assertEqual(manifest["startup"]["warmup"]["elapsed_ms"], 9)
            self.assertEqual(manifest["engine"]["profile_batch_sizes"], {"min": 1, "opt": 3, "max": 4})
            self.assertEqual(manifest["input_frame_count"], 5)
            self.assertEqual(manifest["output_frame_count"], 4)
            self.assertEqual(manifest["display_dropped_frame_count"], 1)
            self.assertEqual(manifest["tensorrt_execution_count"], 0)
            self.assertEqual(manifest["frames"][0]["inter_arrival_ms"], 200)
            self.assertEqual(manifest["frames"][0]["inter_pts_ms"], 200)
            self.assertEqual(manifest["frames"][0]["resources"]["gpu_memory_used_mb"], 100)
            self.assertFalse(manifest["frames"][0]["nvdcf_input"]["bInferDone"])
            self.assertTrue((bundle / "frame-0003" / "01-input.jpg").exists())
            self.assertFalse((bundle / "frame-0003" / "06-output.jpg").exists())

    def test_missing_output_and_overlapping_class_changes_are_observations(self):
        box = [10.0, 10.0, 30.0, 30.0]
        frames = []
        for index, class_id in enumerate((2, 7)):
            detection = {"class_id": class_id, "bbox": box}
            objects = [{
                "track_id": 8, "class_id": class_id, "bbox": box, "detector_bbox": box,
            }]
            tracker_input = [detection, {"class_id": 1, "bbox": [50, 50, 70, 70]}]
            frames.append({
                "source_id": 0, "frame_number": index,
                "inference": {"inference_count": 1, "detections": [detection]},
                "nvdcf_input": {"detections": tracker_input},
                "tracking": {"objects": objects},
            })
        annotate_observations(frames)
        first, second = frames
        self.assertEqual(first["tracking"]["input_output_box_comparison"][1]["status"],
                         "no_matching_output_box")
        changes = second["tracking"]["observed_track_class_changes"]
        self.assertEqual(changes, [{
            "track_id": 8, "previous_frame": 0, "previous_class_id": 2, "class_id": 7, "iou": 1.0,
        }])
        self.assertEqual(second["detector_overlap_class_differences"][0]["iou"], 1)
        self.assertNotIn("rejection_reason", first["tracking"]["input_output_box_comparison"][1])


if __name__ == "__main__":
    unittest.main()
