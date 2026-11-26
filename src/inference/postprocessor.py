import cv2
import numpy as np


class Postprocessor:

    def __init__(self, conf, iou):

        self.conf = conf
        self.iou = iou

    def process(
        self,
        outputs,
        original_shape,
        ratio,
        pad_x,
        pad_y
    ):

        original_h, original_w = original_shape[:2]

        predictions = np.asarray(outputs)

        if predictions.ndim == 3:
            predictions = predictions[0]

        if predictions.ndim != 2:
            raise RuntimeError(
                f"Unsupported output shape: {predictions.shape}"
            )

        # YOLO26 end-to-end: [N, 6]
        if predictions.shape[-1] == 6:

            detections = predictions

        elif predictions.shape[0] == 6:

            detections = predictions.T

        else:

            if predictions.shape[0] < predictions.shape[1]:
                predictions = predictions.T

            boxes = predictions[:, :4]
            class_scores = predictions[:, 4:]

            class_ids = np.argmax(class_scores, axis=1)

            scores = class_scores[
                np.arange(len(class_scores)),
                class_ids
            ]

            valid = scores >= self.conf

            boxes = boxes[valid]
            scores = scores[valid]
            class_ids = class_ids[valid]

            if len(scores) == 0:
                return []

            cx, cy, w, h = boxes.T

            boxes_xyxy = np.column_stack((
                cx - w / 2,
                cy - h / 2,
                cx + w / 2,
                cy + h / 2
            ))

            boxes_nms = [
                [
                    float(x1),
                    float(y1),
                    float(x2 - x1),
                    float(y2 - y1)
                ]
                for x1, y1, x2, y2 in boxes_xyxy
            ]

            indices = cv2.dnn.NMSBoxes(
                boxes_nms,
                scores.astype(float).tolist(),
                self.conf,
                self.iou
            )

            if len(indices) == 0:
                return []

            indices = np.asarray(indices).flatten()

            detections = np.column_stack((
                boxes_xyxy[indices],
                scores[indices],
                class_ids[indices]
            ))

        results = []

        for detection in detections:

            if not np.isfinite(detection[:6]).all():
                continue

            x1, y1, x2, y2, score, class_id = detection[:6]

            if score < self.conf:
                continue

            # Restore original coordinates
            x1 = (x1 - pad_x) / ratio
            y1 = (y1 - pad_y) / ratio
            x2 = (x2 - pad_x) / ratio
            y2 = (y2 - pad_y) / ratio

            x1 = max(0, min(int(x1), original_w - 1))
            y1 = max(0, min(int(y1), original_h - 1))
            x2 = max(0, min(int(x2), original_w - 1))
            y2 = max(0, min(int(y2), original_h - 1))

            if x2 <= x1 or y2 <= y1:
                continue

            results.append((
                x1, y1, x2, y2,
                float(score),
                int(class_id)
            ))

        return results