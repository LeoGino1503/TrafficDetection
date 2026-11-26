import cv2
import numpy as np


class Preprocessor:

    def __init__(self, input_width, input_height):

        self.width = input_width
        self.height = input_height

    def letterbox(self, image):

        h, w = image.shape[:2]

        ratio = min(
            self.width / w,
            self.height / h
        )

        new_w = int(round(w * ratio))
        new_h = int(round(h * ratio))

        resized = cv2.resize(
            image,
            (new_w, new_h),
            interpolation=cv2.INTER_LINEAR
        )

        pad_w = self.width - new_w
        pad_h = self.height - new_h

        left = int(round(pad_w / 2 - 0.1))
        right = int(round(pad_w / 2 + 0.1))

        top = int(round(pad_h / 2 - 0.1))
        bottom = int(round(pad_h / 2 + 0.1))

        output = cv2.copyMakeBorder(
            resized,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114)
        )

        return output, ratio, left, top

    def process(self, frame):

        image, ratio, pad_x, pad_y = self.letterbox(frame)

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        image = image.transpose(2, 0, 1)

        image = np.ascontiguousarray(
            image,
            dtype=np.float32
        )

        image /= 255.0

        image = np.expand_dims(image, axis=0)

        return image, ratio, pad_x, pad_y