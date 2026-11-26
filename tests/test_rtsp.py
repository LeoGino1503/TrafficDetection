import cv2
import time

from src.configs.settings import Settings


def test_rtsp():
    settings = Settings()

    print("OpenCV:", cv2.__version__)
    print("RTSP URL type:", type(settings.rtsp_url))

    cap = cv2.VideoCapture(
        settings.rtsp_url,
        cv2.CAP_FFMPEG
    )

    print("Opened:", cap.isOpened())

    if not cap.isOpened():
        print("[ERROR] Cannot open RTSP")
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