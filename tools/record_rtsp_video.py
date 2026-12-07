import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path



PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.configs.runtime import get_rtsp_url, read_config

OUTPUT_DIR = PROJECT_ROOT / "data" / "video"


def record_video(rtsp_url, duration, output_path=None, fps=30):
    if duration <= 0:
        raise ValueError("Recording duration must be greater than 0")
    if fps <= 0:
        raise ValueError("Output FPS must be greater than 0")

    if output_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = OUTPUT_DIR / f"rtsp_{timestamp}.mp4"
    else:
        output_path = Path(output_path)
        if not output_path.is_absolute():
            output_path = PROJECT_ROOT / output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"[RECORD] Recording {duration:.1f}s "
        f"to {output_path}"
    )

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-nostdin",
        "-rtsp_transport", "tcp",
        "-i", rtsp_url,
        "-t", str(duration),
        "-map", "0:v:0",
        "-map", "0:a?",
        "-vf", f"fps={fps}",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-pix_fmt", "yuv420p",
        "-c:a", "copy",
        "-y",
        str(output_path),
    ]

    start_time = time.monotonic()
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=max(duration + 30, 30),
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "FFmpeg was not found. Install FFmpeg and add it to PATH."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        output_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"FFmpeg timed out while recording: {output_path}"
        ) from exc

    if result.returncode != 0:
        output_path.unlink(missing_ok=True)
        error = result.stderr.strip() or "unknown FFmpeg error"
        raise RuntimeError(f"FFmpeg failed to record RTSP stream: {error}")

    if not output_path.is_file() or output_path.stat().st_size == 0:
        output_path.unlink(missing_ok=True)
        raise RuntimeError("FFmpeg finished without producing a video file")

    elapsed = time.monotonic() - start_time
    print(
        f"[RECORD] Saved {output_path.stat().st_size} bytes "
        f"({elapsed:.2f}s): {output_path}"
    )

    return output_path


def main():
    config = read_config()

    parser = argparse.ArgumentParser(
        description="Record an RTSP stream at the configured display FPS"
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=60.0,
        help="Recording duration in seconds (default: 60.0)"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output file path (default: data/video/rtsp_TIMESTAMP.mp4)"
    )
    parser.add_argument(
        "--rtsp-url",
        default=get_rtsp_url(),
        help="RTSP URL (default: RTSP_URL from .env)"
    )

    args = parser.parse_args()

    if args.duration <= 0:
        parser.error("--duration must be greater than 0")

    if not args.rtsp_url:
        parser.error("RTSP URL is required; set RTSP_URL or use --rtsp-url")

    try:
        display_fps = config.getint("display", "fps", fallback=30)
    except ValueError:
        parser.error("DISPLAY_FPS must be a positive integer")
    if display_fps <= 0:
        parser.error("DISPLAY_FPS must be a positive integer")

    record_video(
        rtsp_url=args.rtsp_url,
        duration=args.duration,
        output_path=args.output,
        fps=display_fps
    )


if __name__ == "__main__":
    main()
