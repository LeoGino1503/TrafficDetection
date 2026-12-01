"""Record a clean RTSP sample as MP4, preserving encoded frame timestamps."""

import argparse
import os
import sys
import time
from pathlib import Path

import av
from dotenv import load_dotenv

from src.config import ROOT, PipelineError
from src.video import open_video, video_stream


def record(output, duration):
    if not 0 < duration < float("inf"):
        raise PipelineError("Recording duration must be finite and positive")
    if output.exists():
        raise PipelineError("Output already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(f".{output.stem}.{os.getpid()}.mp4")
    written = 0
    try:
        with open_video("rtsp") as camera, av.open(str(temp), "w", format="mp4") as clip:
            source = video_stream(camera)
            target = clip.add_stream_from_template(source)
            baseline = None
            started = time.monotonic()
            wall_limit = started + duration + 15
            for packet in camera.demux(source):
                if time.monotonic() >= wall_limit:
                    raise PipelineError("Timed out while capturing a complete clip")
                if packet.dts is None or packet.pts is None:
                    continue
                if baseline is None:
                    if not packet.is_keyframe:
                        continue
                    baseline = packet.dts
                if (packet.dts - baseline) * packet.time_base >= duration:
                    break
                packet.dts -= baseline
                packet.pts -= baseline
                packet.stream = target
                clip.mux(packet)
                written += 1
        if not written:
            raise PipelineError("Camera returned no recordable video packets")
        # Link preserves an existing recording if another process publishes first.
        os.link(temp, output)
    except (av.FFmpegError, OSError) as exc:
        raise PipelineError(f"RTSP recording failed ({type(exc).__name__})") from None
    finally:
        temp.unlink(missing_ok=True)
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=35)
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    try:
        count = record(args.output, args.seconds)
    except PipelineError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"Recorded {count} video packets")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
