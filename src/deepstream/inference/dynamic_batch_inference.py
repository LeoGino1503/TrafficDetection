from src.deepstream.inference.sequential_inference import SequentialROIInference


class DynamicBatchROIInference(SequentialROIInference):
    def infer_batches(self, frame, rois, evidence=None):
        max_batch_size = self.inference_backend.max_batch_size
        for start in range(0, len(rois), max_batch_size):
            yield self.execute_batch(
                frame, rois[start:start + max_batch_size], evidence, use_batch_api=True
            )
