from abc import ABC, abstractmethod


class BaseInference(ABC):

    @abstractmethod
    def predict(self, frame):
        """
        Input: Original BGR image
        Output: List of detections

        (x1, y1, x2, y2, confidence, class_id[, track_id])
        """
        pass