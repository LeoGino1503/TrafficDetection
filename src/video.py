"""Decode with PyAV so camera credentials stay out of command lines."""

import math
import time
from dataclasses import dataclass

import av

from src.config import PipelineError, rtsp_settings

# The libav error callback can include the URL.
av.logging.set_level(av.logging.PANIC)


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float | None
    codec: str


def open_video(source, clip=None, timeout=5):
    try:
        if source == "rtsp":
            url, transport = rtsp_settings()
            return av.open(url, options={"rtsp_transport": transport}, timeout=(timeout, timeout))
        return av.open(str(clip))
    except (av.FFmpegError, OSError, ValueError):
        raise PipelineError(f"Could not open {source} video") from None


def video_stream(container):
    if not container.streams.video:
        raise PipelineError("Source has no video stream")
    return container.streams.video[0]


def stream_info(stream):
    rate = stream.average_rate or stream.guessed_rate
    fps = float(rate) if rate else None
    return VideoInfo(stream.codec_context.width, stream.codec_context.height, fps,
                     stream.codec_context.name)


def inspect_clip(clip):
    with open_video("file", clip) as container:
        return stream_info(video_stream(container))


class Pacer:
    """Release each decoded file frame at its media time, before timing processing."""

    def __init__(self, stop, fps):
        self.stop = stop
        self.fps = fps
        self.start = None
        self.last_offset = 0.0
        self.previous_pts = None

    def wait(self, pts):
        now = time.monotonic()
        if self.start is None:
            self.start = now
        elif pts is not None and self.previous_pts is not None and pts >= self.previous_pts:
            self.last_offset += pts - self.previous_pts
        elif self.fps and math.isfinite(self.fps):
            self.last_offset += 1 / self.fps
        self.previous_pts = pts
        return not self.stop.wait(max(0, self.start + self.last_offset - now))
