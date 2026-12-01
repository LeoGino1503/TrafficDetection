import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.capture.mp4_reader import MP4Reader
from src.core.shared_data import SharedData


class MP4ReaderTests(unittest.TestCase):

    @patch("src.capture.mp4_reader.time.sleep")
    @patch("src.capture.mp4_reader.cv2.VideoCapture")
    def test_reader_reads_frames_and_stops_at_eof(
        self,
        video_capture,
        sleep
    ):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        capture = video_capture.return_value
        capture.isOpened.return_value = True
        capture.get.return_value = 25.0
        capture.read.side_effect = [
            (True, frame),
            (False, None)
        ]

        settings = SimpleNamespace(
            mp4_path="input.mp4",
            display_fps=5
        )
        shared = SharedData()
        reader = MP4Reader(settings, shared)

        reader.start()
        reader.thread.join(timeout=2)

        self.assertFalse(shared.running)
        self.assertEqual(shared.frame_id, 1)
        self.assertIsNotNone(shared.frame)
        capture.release.assert_called_once()
        sleep.assert_called_once()


if __name__ == "__main__":
    unittest.main()
