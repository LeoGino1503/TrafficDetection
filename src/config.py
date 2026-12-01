"""Inputs and defaults shared by both vehicle pipelines."""

import argparse
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/yolo26-opset17/yolo26n.onnx"
VEHICLES = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
SIZE = 640
TRAIL_POINTS = 24


class PipelineError(Exception):
    """A message safe to show to the operator."""


@dataclass
class Options:
    source: str
    clip: Path | None
    model: Path
    confidence: float
    gpu: int
    output: Path
    headless: bool
    duration: float | None
    warmup: int
    frames: int | None
    pace: str

    def validate(self):
        if not self.model.is_file():
            raise PipelineError("ONNX model file is missing")
        if self.source == "file" and (self.clip is None or not self.clip.is_file()):
            raise PipelineError("Provide a readable local video with --clip")
        if self.source == "rtsp" and self.clip is not None:
            raise PipelineError("Use --source file with --clip")
        if not (0 < self.confidence <= 1) or self.gpu < 0:
            raise PipelineError("Confidence must be in (0, 1] and GPU index nonnegative")
        if self.warmup < 0 or (self.frames is not None and self.frames < 1):
            raise PipelineError("Warm-up must be nonnegative and measured frames positive")
        if self.duration is not None and not (0 < self.duration < float("inf")):
            raise PipelineError("Duration must be finite and positive")


def rtsp_settings():
    url = os.environ.get("RTSP_URL", "")
    if not url.lower().startswith(("rtsp://", "rtsps://")):
        raise PipelineError("Set RTSP_URL to a camera URL in .env")
    transport = os.environ.get("RTSP_TRANSPORT", "tcp")
    if transport not in ("tcp", "udp"):
        raise PipelineError("RTSP_TRANSPORT must be tcp or udp")
    return url, transport


def common_args(parser: argparse.ArgumentParser):
    load_dotenv(ROOT / ".env")
    parser.add_argument("--source", choices=("file", "rtsp"))
    parser.add_argument("--clip", type=Path)
    parser.add_argument("--model", type=Path, default=Path(os.getenv("YOLO_MODEL") or MODEL))
    parser.add_argument("--confidence", type=float, default=os.getenv("DETECTION_CONFIDENCE") or "0.25")
    parser.add_argument("--gpu", type=int, default=os.getenv("GPU_INDEX") or "0")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--duration", type=float)
    parser.add_argument("--warmup-frames", type=int, default=0)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--pace", choices=("source", "unlimited"), default="source")
    parser.add_argument("--run-dir", type=Path)


def options_from(args):
    output = args.run_dir or ROOT / "runs"
    opts = Options(args.source or ("file" if args.clip else "rtsp"),
                   args.clip.resolve() if args.clip else None, args.model.resolve(),
                   args.confidence, args.gpu, output.resolve(), args.headless,
                   args.duration, args.warmup_frames, args.frames, args.pace)
    opts.validate()
    return opts


def standalone_options(args, name):
    opts = options_from(args)
    if opts.source == "rtsp":
        rtsp_settings()
    if args.run_dir is None:
        opts.output.mkdir(parents=True, exist_ok=True)
        opts.output = Path(tempfile.mkdtemp(prefix=f"{name}-", dir=opts.output))
    elif (opts.output / "config.json").exists():
        raise PipelineError("Run directory already contains measurements; choose a new --run-dir")
    return opts
