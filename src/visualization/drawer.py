import cv2


class Drawer:

    def __init__(self):
        pass

    def draw(self, frame, detections):

        for (
            x1, y1, x2, y2,
            confidence, class_id
        ) in detections:

            x1 = int(x1)
            y1 = int(y1)
            x2 = int(x2)
            y2 = int(y2)

            class_id = int(class_id)

            color = (0, 255, 0)

            label = f"Class {class_id}: {confidence:.2f}"

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

        return frame