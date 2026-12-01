import os
import sys
import time
from pathlib import Path

import cv2

# Allow running this diagnostic directly with:
# python tests/test_rtsp.py
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.configs.settings import Settings


def test_rtsp():
    settings = Settings()

    # Match the application's RTSP transport and timeout settings.
    os.environ.setdefault(
        "OPENCV_FFMPEG_CAPTURE_OPTIONS",
        f"rtsp_transport;{settings.rtsp_transport}"
    )

    print("OpenCV:", cv2.__version__)
    print("RTSP URL type:", type(settings.rtsp_url))

    cap = cv2.VideoCapture()
    params = [
        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000,
        cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000,
    ]

    try:
        opened = cap.open(settings.rtsp_url, cv2.CAP_FFMPEG, params)
    except (TypeError, cv2.error) as exc:
        print("Timeout parameters unsupported; using defaults:", exc)
        cap.release()
        cap = cv2.VideoCapture(settings.rtsp_url, cv2.CAP_FFMPEG)
        opened = cap.isOpened()

    print("Opened:", opened and cap.isOpened())

    if not opened or not cap.isOpened():
        print("[ERROR] Cannot open RTSP")
        cap.release()
        return

    print("Backend:", cap.getBackendName())

    for i in range(10):
        start = time.time()

        ret, frame = cap.read()

        elapsed = (time.time() - start) * 1000

        if ret and frame is not None:
            print(
                f"Frame {i}: "
                f"Shape={frame.shape}, "
                f"Read={elapsed:.2f} ms"
            )

            cv2.imshow("RTSP Test", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        else:
            print(f"[ERROR] Read failed after {elapsed:.2f} ms")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    test_rtsp()
