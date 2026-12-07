import time

import numpy as np

from src.deepstream.inference.sequential_inference import SequentialROIInference


class DynamicBatchROIInference(SequentialROIInference):
    def infer_rois(self, frame, rois, evidence=None):
        max_batch_size = self.inference_backend.max_batch_size
        for start in range(0, len(rois), max_batch_size):
            batch = [
                self.prepare_roi(frame, roi, evidence)
                for roi in rois[start:start + max_batch_size]
            ]

            infer_start = time.perf_counter()
            tensor = (
                batch[0].tensor if len(batch) == 1
                else np.concatenate([item.tensor for item in batch], axis=0)
            )
            with self.inference_lock:
                predictions = self.inference_backend.infer_batch(
                    tensor, conf_thresholds=[item.min_confidence for item in batch]
                )
                backend_metrics = self.inference_backend.get_metrics()

            inference_ms = (time.perf_counter() - infer_start) * 1000 / len(batch)
            if len(predictions) != len(batch):
                raise RuntimeError("TensorRT returned an unexpected number of ROI results")

            # Probe metrics sum ROI timings to report frame-level stage totals.
            per_roi_metrics = {
                key: value / len(batch)
                for key, value in backend_metrics.items()
                if value is not None
            }
            for item, output in zip(batch, predictions):
                detections, metrics = self.finish_roi(
                    frame, item, output, per_roi_metrics, inference_ms, evidence
                )
                metrics["batch_size"] = len(batch)
                metrics["total_ms"] = sum(
                    metrics[key]
                    for key in (
                        "rectangle_ms", "crop_ms", "preprocess_ms",
                        "inference_ms", "postprocess_ms"
                    )
                )
                yield item.roi["id"], detections, metrics
