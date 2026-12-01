from abc import ABC, abstractmethod

from src.inference.roi import InferenceROI


class BaseInference(ABC):

    def _prepare_frame(self, frame):
        roi = getattr(self, "roi", None)
        return roi.crop(frame) if roi is not None else (frame, (0, 0))

    @staticmethod
    def _restore_detections(detections, offset):
        return InferenceROI.restore(detections, offset)

    @abstractmethod
    def predict(self, frame):
        """
        Input: Original BGR image (ROI cropping is internal to the detector).
        Output: List of detections

        Coordinates are always relative to the original image.
        (x1, y1, x2, y2, confidence, class_id[, track_id])
        """
        pass
