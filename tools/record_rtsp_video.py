import argparse
import os
import time
from datetime import datetime
from pathlib import Path

import cv2
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "video"


def create_writer(output_path, width, height, fps):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if fps <= 0:
        fps = 25.0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        raise RuntimeError(
            f"Cannot create video file: {output_path}"
        )

    return writer


def record_video(rtsp_url, duration, output_path=None):
    os.environ.setdefault(
        "OPENCV_FFMPEG_CAPTURE_OPTIONS",
        "rtsp_transport;tcp"
    )

    cap = cv2.VideoCapture()
    opened = cap.open(
        rtsp_url,
        cv2.CAP_FFMPEG,
        [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000
        ]
    )

    if not opened or not cap.isOpened():
        cap.release()
        raise RuntimeError("Cannot connect to RTSP stream")

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))

    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Invalid RTSP frame dimensions")

    if output_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = OUTPUT_DIR / f"rtsp_{timestamp}.mp4"
    else:
        output_path = Path(output_path)
        if not output_path.is_absolute():
            output_path = PROJECT_ROOT / output_path

    writer = create_writer(output_path, width, height, fps)

    start_time = time.monotonic()
    frame_count = 0

    print(
        f"[RECORD] Recording {duration:.1f}s "
        f"to {output_path}"
    )

    try:
        while time.monotonic() - start_time < duration:
            ret, frame = cap.read()

            if not ret or frame is None:
                print("[RECORD] Failed to read RTSP frame")
                time.sleep(0.01)
                continue

            frame_height, frame_width = frame.shape[:2]
            if frame_width != width or frame_height != height:
                width = frame_width
                height = frame_height
                writer.release()
                writer = create_writer(
                    output_path,
                    width,
                    height,
                    fps
                )

            writer.write(frame)
            frame_count += 1
    finally:
        writer.release()
        cap.release()

    elapsed = time.monotonic() - start_time
    print(
        f"[RECORD] Saved {frame_count} frames "
        f"({elapsed:.2f}s): {output_path}"
    )

    if frame_count == 0:
        output_path.unlink(missing_ok=True)
        raise RuntimeError("No frames were recorded")

    return output_path


def main():
    load_dotenv(PROJECT_ROOT / ".env")

    parser = argparse.ArgumentParser(
        description="Record an RTSP stream to an MP4 video"
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=5.0,
        help="Recording duration in seconds (default: 5)"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output file path (default: data/video/rtsp_TIMESTAMP.mp4)"
    )
    parser.add_argument(
        "--rtsp-url",
        default=os.getenv("RTSP_URL"),
        help="RTSP URL (default: RTSP_URL from .env)"
    )

    args = parser.parse_args()

    if args.duration <= 0:
        parser.error("--duration must be greater than 0")

    if not args.rtsp_url:
        parser.error("RTSP URL is required; set RTSP_URL or use --rtsp-url")

    record_video(
        rtsp_url=args.rtsp_url,
        duration=args.duration,
        output_path=args.output
    )


if __name__ == "__main__":
    main()
