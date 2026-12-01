"""Launch and monitor the native DeepStream pipeline in Docker Compose."""

import argparse
import ast
import fcntl
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

import onnx

from src.config import ROOT, VEHICLES, PipelineError, common_args, rtsp_settings, standalone_options
from src.metrics import Sampler, atomic_text, overlay_lines, read_rows, run_config, sha256, write_config
from src.video import inspect_clip, open_video, stream_info, video_stream

IMAGE = "traffic-deepstream-new:6.4"
COMPOSE = ["docker", "compose", "--env-file", str(ROOT / ".env.example"),
           "-f", str(ROOT / "docker-compose.yaml")]
STAGES = {
    "upload_mux": "released CPU NV12 frame through upload and nvstreammux; includes queueing",
    "detection_group": "mux output to nvinfer output metadata; preprocess, TRT, parser and plugin scheduling",
    "tracking": "nvinfer metadata to NvDCF metadata and detector-to-track associations",
    "osd": "nvdsosd input through CPU rendering with metadata assembly; excludes upstream RGBA conversion",
    "decoded_to_overlay": "released decoded frame to overlaid image ready before sink",
}


def docker(command, *, env=None, timeout=30, failure="Docker command failed"):
    try:
        result = subprocess.run(command, capture_output=True, text=True, env=env, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        raise PipelineError(failure) from None
    if result.returncode:
        raise PipelineError(failure)
    return result.stdout.strip()


def mount(host, target, readonly=True):
    return ["--volume", f"{host}:{target}" + (":ro" if readonly else "")]


def prepare_engine(opts, image):
    image_id = docker(["docker", "image", "inspect", image, "--format", "{{.Id}}"],
                      failure="DeepStream image is unavailable; run docker compose build deepstream")
    runtime = docker(
        ["docker", "run", "--rm", "--gpus", f"device={opts.gpu}", "--entrypoint", "/bin/bash", image,
         "-ec", "dpkg-query -W -f='${Version}\\n' libnvinfer8; "
         "dpkg-query -W -f='${Version}\\n' gstreamer1.0-tools; "
         "nvidia-smi --query-gpu=name,uuid,driver_version --format=csv,noheader"],
        failure="Docker GPU probe failed; check Docker access and NVIDIA Container Toolkit",
    ).splitlines()
    if len(runtime) != 3:
        raise PipelineError("Could not determine TensorRT and GPU versions")
    trt, gst, gpu_info = runtime
    key = hashlib.sha256("|".join((sha256(opts.model), trt, gpu_info, "FP32:noTF32"))
                         .encode()).hexdigest()
    directory = ROOT / "runs" / "engine-cache" / key
    directory.mkdir(parents=True, exist_ok=True)
    engine = directory / "yolo.engine"
    with (directory / ".build.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not engine.is_file() or engine.stat().st_size == 0:
            print("Building FP32 TensorRT engine outside the measurement window", flush=True)
            temp = directory / "building.engine"
            temp.unlink(missing_ok=True)
            try:
                docker(["docker", "run", "--rm", "--gpus", f"device={opts.gpu}",
                        "--user", f"{os.getuid()}:{os.getgid()}",
                        *mount(opts.model, "/input/model.onnx"), *mount(directory, "/engine", False),
                        "--entrypoint", "/usr/src/tensorrt/bin/trtexec", image,
                        "--onnx=/input/model.onnx", "--saveEngine=/engine/building.engine",
                        "--noTF32", "--skipInference"],
                       timeout=900, failure="TensorRT FP32 engine build failed for the selected ONNX")
                if not temp.is_file() or temp.stat().st_size == 0:
                    raise PipelineError("TensorRT did not produce an engine")
                temp.replace(engine)
            finally:
                temp.unlink(missing_ok=True)
    return directory, {"image_id": image_id, "tensorrt": trt, "gstreamer": gst,
                       "engine_sha256": sha256(engine)}


def inference_files(opts):
    try:
        model = onnx.load(str(opts.model), load_external_data=False)
        graph = model.graph
        shapes = [(x.name, x.type.tensor_type.elem_type,
                   [d.dim_value for d in x.type.tensor_type.shape.dim])
                  for x in (*graph.input, *graph.output)]
        names = ast.literal_eval({p.key: p.value for p in model.metadata_props}["names"])
        if (shapes != [("images", onnx.TensorProto.FLOAT, [1, 3, 640, 640]),
                       ("output0", onnx.TensorProto.FLOAT, [1, 300, 6])]
                or any(names[k] != v for k, v in VEHICLES.items())):
            raise ValueError
        labels = [str(names[k]) for k in range(80)]
        if any(not re.fullmatch(r"[a-zA-Z0-9 _-]+", label) for label in labels):
            raise ValueError
    except Exception:
        raise PipelineError("Unsupported DeepStream ONNX contract or class labels") from None
    directory = opts.output / "input"
    directory.mkdir(exist_ok=True)
    (directory / "labels.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
    base = (ROOT / "deploy/deepstream/infer.txt").read_text(encoding="utf-8")
    (directory / "infer.txt").write_text(
        base.replace("gpu-id=0", f"gpu-id={opts.gpu}").replace(
            "pre-cluster-threshold=0.25", f"pre-cluster-threshold={opts.confidence}"),
        encoding="utf-8",
    )
    return directory


class Progress:
    def __init__(self, path, fps):
        self.path, self.fps = path, fps
        self.offset, self.total, self.measured = 0, 0, 0

    def __call__(self):
        if self.path.is_file():
            with self.path.open("rb") as stream:
                stream.seek(self.offset)
                for line in stream:
                    if not line.endswith(b"\n"):
                        break
                    row = json.loads(line)
                    self.total = row["frame"]
                    self.measured += 1
                    self.offset += len(line)
        return {"total": self.total, "measured": self.measured, "source_fps": self.fps}


def capture_info(opts):
    if opts.clip:
        return inspect_clip(opts.clip)
    with open_video("rtsp") as container:
        return stream_info(video_stream(container))


def run_attempt(opts, info, image, engine, inputs, directory, duration, frames):
    directory.mkdir(exist_ok=True)
    name = "traffic-ds-" + uuid.uuid4().hex[:12]
    environment = dict(os.environ, TRAFFIC_IMAGE=image, TD_SOURCE=opts.source, TD_PACE=opts.pace,
                       TD_WIDTH=str(info.width), TD_HEIGHT=str(info.height), TD_GPU=str(opts.gpu),
                       TD_WARMUP=str(opts.warmup), TD_FRAMES=str(frames or 0),
                       TD_DURATION=str(duration or 0), TD_DISPLAY="0" if opts.headless else "1")
    keys = [key for key in environment if key.startswith("TD_")]
    registry = ROOT / "runs" / "gstreamer-cache"
    registry.mkdir(parents=True, exist_ok=True)
    environment["GST_REGISTRY"] = "/gst-cache/registry.bin"
    keys.append("GST_REGISTRY")
    command = [*COMPOSE, "run", "--rm", "--no-deps", "-T", "--name", name, "--user",
               f"{os.getuid()}:{os.getgid()}", *mount(directory, "/run-out", False),
               *mount(inputs, "/run-data"), *mount(engine, "/engine"),
               *mount(registry, "/gst-cache", False)]
    if opts.clip:
        command += mount(opts.clip, "/video/input")
    else:
        environment["RTSP_URL"], environment["RTSP_TRANSPORT"] = rtsp_settings()
        keys += ["RTSP_URL", "RTSP_TRANSPORT"]
    if not opts.headless:
        if not os.getenv("DISPLAY"):
            raise PipelineError("DeepStream display requires X11 or XWayland; use --headless")
        command += mount(Path("/tmp/.X11-unix"), "/tmp/.X11-unix")
        environment["TRAFFIC_HOSTNAME"] = socket.gethostname()
        keys.append("DISPLAY")
        auth = Path(os.getenv("XAUTHORITY", str(Path.home() / ".Xauthority")))
        if auth.is_file():
            command += mount(auth, "/traffic-xauth")
            environment["XAUTHORITY"] = "/traffic-xauth"
            keys.append("XAUTHORITY")
    for key in keys:
        command.extend(("--env", key))
    command.append("deepstream")
    progress = Progress(directory / "frames.jsonl", info.fps)
    # RTSP plugin diagnostics may print the transport URI. Store diagnostics only for local files.
    destination = ((directory / "container.log").open("w", encoding="utf-8")
                   if opts.clip else open(os.devnull, "w", encoding="utf-8"))
    state = {"pid": None}

    def publish(sample):
        atomic_text(directory / "overlay.txt", "\n".join(overlay_lines(sample)) + "\n")

    stopped = False
    timed_out = False
    identity = {}
    with destination:
        try:
            child = subprocess.Popen(command, env=environment, stdout=destination,
                                     stderr=subprocess.STDOUT, start_new_session=True)
        except OSError:
            raise PipelineError("Could not launch Docker Compose") from None
        try:
            with Sampler(directory, lambda: state["pid"], opts.gpu, progress, publish) as sampler:
                identity = sampler.gpu.identity()
                deadline = time.monotonic() + 30
                while child.poll() is None and state["pid"] is None and time.monotonic() < deadline:
                    try:
                        state["pid"] = int(docker(
                            ["docker", "inspect", name, "--format", "{{.State.Pid}}"], timeout=3
                        )) or None
                    except (PipelineError, ValueError):
                        time.sleep(0.2)
                # Poll so standalone SIGTERM and Ctrl+C both stop the container.
                last_progress = time.monotonic()
                observed = progress.measured
                while child.poll() is None:
                    if observed != progress.measured:
                        observed = progress.measured
                        last_progress = time.monotonic()
                    limit = 10 if frames and observed >= frames else 90
                    if not observed and info.fps and opts.pace == "source":
                        limit += opts.warmup / info.fps
                    if time.monotonic() - last_progress > limit:
                        print("DeepStream made no progress before the shutdown timeout", file=sys.stderr)
                        timed_out = True
                        break
                    time.sleep(0.15)
        except KeyboardInterrupt:
            stopped = True
        finally:
            if child.poll() is None:
                subprocess.run(["docker", "stop", "--timeout", "5", name], timeout=12,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
                try:
                    child.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
    rows = read_rows(directory / "frames.jsonl")
    resources = read_rows(directory / "resources.jsonl")
    decoder = directory / "decoder.txt"
    if decoder.is_file():
        name = decoder.read_text(encoding="utf-8").strip()
        if re.fullmatch(r"[a-zA-Z0-9_-]+", name):
            identity["decoder"] = f"GStreamer / {name} (CPU)"
    return (child.returncode or int(timed_out)), stopped, rows, resources, identity


def run(opts):
    opts.output.mkdir(parents=True, exist_ok=True)
    config = run_config(opts, "DeepStream")
    image = os.getenv("TRAFFIC_IMAGE", IMAGE)
    config.update(status="starting", provider="TensorRT / nvinfer", precision="FP32 (TF32 disabled)",
                  tracker="NvDCF performance", decoder="GStreamer / libav CPU",
                  stage_scopes=STAGES, deepstream="6.4", image=image)
    write_config(opts.output, config)
    rows, resources, initial_warmup = [], [], opts.warmup
    elapsed = None
    try:
        inputs = inference_files(opts)
        engine, engine_config = prepare_engine(opts, image)
        config.update(engine_config)
        max_attempts = 1 if opts.clip else 4
        offset = 0
        for attempt in range(max_attempts):
            try:
                info = capture_info(opts)
            except PipelineError:
                if attempt + 1 == max_attempts:
                    raise
                time.sleep(1)
                continue
            config.update(width=info.width, height=info.height, codec=info.codec,
                          source_fps=info.fps, reconnects=attempt)
            code, stopped, new, samples, identity = run_attempt(
                opts, info, image, engine, inputs, opts.output / f"attempt-{attempt+1}",
                None if opts.duration is None else max(.01, opts.duration - (elapsed or 0)),
                None if opts.frames is None else opts.frames - len(rows),
            )
            config.update(identity)
            if new:
                elapsed = (elapsed or 0) + (new[-1]["end_ns"] - new[0]["start_ns"]) / 1e9
                for row in new:
                    row["frame"] += offset
                offset = new[-1]["frame"]
                rows.extend(new)
                resources.extend(samples)
            if code == 0 or stopped:
                break
            if attempt + 1 == max_attempts:
                raise PipelineError("DeepStream could not complete playback; inspect local run diagnostics"
                                    if opts.clip else "DeepStream RTSP processing failed after retries")
            time.sleep(1)
        if not rows:
            raise PipelineError("DeepStream did not measure any frames")
        config["status"] = "ok"
    except Exception as exc:
        config.update(status="failed", error=str(exc) if isinstance(exc, PipelineError) else type(exc).__name__)
        raise PipelineError(config["error"]) from None
    finally:
        if rows:
            atomic_text(opts.output / "frames.jsonl", "".join(json.dumps(row) + "\n" for row in rows))
        if resources:
            atomic_text(opts.output / "resources.jsonl",
                        "".join(json.dumps(row) + "\n" for row in resources))
        config.update(processed_frames=rows[-1]["frame"] if rows else 0,
                      measured_frames=len(rows), warmup_frames=initial_warmup,
                      dropped_frames=0 if opts.clip else None)
        write_config(opts.output, config)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_args(parser)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: signal.raise_signal(signal.SIGINT))
    try:
        opts = standalone_options(args, "deepstream")
        config = run(opts)
    except (PipelineError, OSError) as exc:
        print(str(exc) if isinstance(exc, PipelineError) else type(exc).__name__, file=sys.stderr)
        return 1
    print(f"DeepStream TensorRT: {config['measured_frames']} measured frames in {opts.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
