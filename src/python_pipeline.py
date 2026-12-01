"""Sequential file processing and reconnectable live Python pipeline."""

import os
import signal
import threading
import time
from importlib.metadata import version

import av
import cv2
import onnxruntime
import numpy as np

from src.config import PipelineError, VEHICLES
from src.detection import Detector, postprocess, preprocess
from src.metrics import FrameWriter, Sampler, formatted, overlay_lines, run_config, write_config
from src.tracking import RoadBoTSORT, Trails
from src.video import Pacer, inspect_clip, open_video, stream_info, video_stream

CLOCK = time.monotonic_ns
WINDOW = "Traffic Detection | Python"
PYTHON_STAGES = {
    "read_decode": "PyAV read/wait/decode through decoded BGR output",
    "preprocess": "BGR frame to normalized NCHW tensor",
    "inference": "ORT run with host output ready; includes necessary transfers",
    "postprocess": "ready model output to source-space detection list",
    "detection_group": "backend-native frame to detection list; preprocess + inference + postprocess",
    "tracking": "detection list to box/ID associations",
    "draw": "box/ID associations to BGR image with overlay and trails",
    "decoded_to_overlay": "released decoded frame to overlaid image ready before sink",
}


def identity_color(track_id):
    if track_id is None:
        return 150, 200, 255
    return tuple(80 + (track_id * factor) % 176 for factor in (23, 47, 71))


def draw(frame, detections, ids, trails, lines):
    scale = min(1.35, max(.58, frame.shape[1] / 1500))
    label_scale = scale * .9
    for index, obj in enumerate(detections):
        x1, y1, x2, y2 = (round(v) for v in obj.box)
        track_id = ids.get(index)
        color = identity_color(track_id)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{VEHICLES[obj.class_id]} {obj.confidence:.2f}"
        if track_id is not None:
            label += f" #{track_id}"
            points = trails[track_id]
            if len(points) > 1:
                cv2.polylines(frame, [np.asarray(points).round().astype(np.int32)], False, color, 2)
            cv2.circle(frame, tuple(round(x) for x in points[-1]), 3, color, -1)
        (label_width, label_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, label_scale, 1
        )
        label_y = max(label_height + 3, y1 - baseline - 3)
        cv2.rectangle(frame, (x1, label_y-label_height-3),
                      (x1+label_width+7, label_y+baseline), (18, 18, 18), -1)
        cv2.putText(frame, label, (x1+3, label_y), cv2.FONT_HERSHEY_SIMPLEX,
                    label_scale, (255, 255, 255), 1, cv2.LINE_AA)

    weight = max(1, round(scale))
    line_height = max(22, round(33*scale))
    longest = max(cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, weight)[0][0]
                  for line in lines)
    cv2.rectangle(frame, (6, 6), (longest+26, 17+line_height*len(lines)), (18, 18, 18), -1)
    for index, line in enumerate(lines):
        cv2.putText(frame, line, (16, 6+line_height*(index+1)), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (255, 255, 255), weight, cv2.LINE_AA)


def stage_ms(start, finish):
    return (finish - start) / 1e6


def run(opts, provider):
    opts.output.mkdir(parents=True, exist_ok=True)
    config = run_config(opts, "Python", inspect_clip(opts.clip) if opts.clip else None)
    config.update(status="starting", provider_requested=provider, stage_scopes=PYTHON_STAGES,
                  precision="FP32", tracker="BoT-SORT with bounded appearance recovery",
                  decoder="PyAV / FFmpeg CPU", ort=onnxruntime.__version__, pyav=av.__version__,
                  opencv=cv2.__version__, ultralytics=version("ultralytics"))
    write_config(opts.output, config)
    stop = threading.Event()
    previous_handlers = {sig: signal.signal(sig, lambda *_: stop.set())
                         for sig in (signal.SIGINT, signal.SIGTERM)}
    state = {"total": 0, "measured": 0, "source_fps": config["source_fps"]}
    errors = 0
    started = None
    try:
        detector = Detector(opts.model, provider, opts.gpu)
        config.update(provider=detector.provider, session_providers=detector.providers,
                      provider_fallback=detector.fallback, cuda_profile_nodes=detector.cuda_nodes)
        print(f"Python provider: {detector.provider}" +
              (f" ({detector.fallback})" if detector.fallback else ""), flush=True)
        with FrameWriter(opts.output) as writer, Sampler(
            opts.output, os.getpid, opts.gpu, state.copy
        ) as sampler:
            config.update(sampler.gpu.identity())
            tracker = RoadBoTSORT(opts.confidence)
            trails = Trails()
            if not opts.headless and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
                raise PipelineError("Display is unavailable; use --headless")
            if not opts.headless:
                cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(WINDOW, 1280, 960)
            last_refresh = 0.0
            last_stage = {}
            lines = overlay_lines(state) + ["Latency (ms): N/A"]
            while not stop.is_set():
                try:
                    with open_video(opts.source, opts.clip) as video:
                        stream = video_stream(video)
                        info = stream_info(stream)
                        config.update(width=info.width, height=info.height, source_fps=info.fps,
                                      codec=info.codec, reported_source_fps=info.fps)
                        state["source_fps"] = info.fps
                        pacer = Pacer(stop, info.fps) if opts.clip and opts.pace == "source" else None
                        frames = video.decode(stream)
                        while not stop.is_set():
                            read_started = CLOCK()
                            item = next(frames, None)
                            if item is None:
                                break
                            frame = item.to_ndarray(format="bgr24")
                            decoded = CLOCK()
                            if pacer and not pacer.wait(item.time):
                                break
                            start = CLOCK()
                            if started is None:
                                height, width = frame.shape[:2]
                                print(f"Decoded video: {width}x{height}", flush=True)
                                start = CLOCK()
                                started = start
                            tensor, transform = preprocess(frame)
                            pre = CLOCK()
                            result = detector.infer(tensor)
                            inferred = CLOCK()
                            detections = postprocess(result, transform, opts.confidence)
                            post = CLOCK()
                            ids = tracker.assign(detections, frame)
                            alive = {t.track_id for t in tracker.tracked_stracks + tracker.lost_stracks}
                            paths = trails.update(detections, ids, alive)
                            tracked = CLOCK()
                            if time.monotonic() - last_refresh >= 1:
                                lines = overlay_lines({**state, **sampler.latest}) + [
                                    "Read/decode {}".format(formatted(last_stage.get("read_decode"), " ms")),
                                    "Pre {} | ORT {} | Post {}".format(*(
                                        formatted(last_stage.get(stage), " ms")
                                        for stage in ("preprocess", "inference", "postprocess"))),
                                    "Track {} | Draw {} | Total {}".format(*(
                                        formatted(last_stage.get(stage), " ms")
                                        for stage in ("tracking", "draw", "decoded_to_overlay"))),
                                ]
                                last_refresh = time.monotonic()
                            draw(frame, detections, ids, paths, lines)
                            finished = CLOCK()
                            errors = 0
                            state["total"] += 1
                            last_stage = {
                                "read_decode": stage_ms(read_started, decoded),
                                "preprocess": stage_ms(start, pre), "inference": stage_ms(pre, inferred),
                                "postprocess": stage_ms(inferred, post), "detection_group": stage_ms(start, post),
                                "tracking": stage_ms(post, tracked), "draw": stage_ms(tracked, finished),
                                "decoded_to_overlay": stage_ms(start, finished),
                            }
                            if state["total"] > opts.warmup:
                                state["measured"] += 1
                                writer.put({"frame": state["total"], "start_ns": start, "end_ns": finished,
                                            "pts_s": item.time, "latency_ms": last_stage,
                                            "detections": len(detections), "tracked": len(ids)})
                            if not opts.headless:
                                cv2.imshow(WINDOW, frame)
                                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                                    stop.set()
                            if ((opts.frames is not None and state["measured"] >= opts.frames) or
                                    (opts.duration is not None and stage_ms(started, finished) >= opts.duration * 1000)):
                                stop.set()
                except (av.FFmpegError, PipelineError):
                    if opts.source == "file":
                        raise PipelineError("Could not read video file") from None
                if opts.source == "file" or stop.is_set():
                    break
                errors += 1
                config["reconnects"] = config.get("reconnects", 0) + 1
                if errors > 3:
                    raise PipelineError("RTSP decoder could not reconnect after three attempts")
                if opts.duration and started is not None and CLOCK() - started >= opts.duration * 1e9:
                    break
                tracker = RoadBoTSORT(opts.confidence)
                trails = Trails()
                stop.wait(1)
        if not state["measured"]:
            raise PipelineError("No frames were measured")
        config["status"] = "ok"
    except Exception as exc:
        config.update(status="failed", error=str(exc) if isinstance(exc, PipelineError) else type(exc).__name__)
        raise PipelineError(config["error"]) from None
    finally:
        config.update(processed_frames=state["total"], measured_frames=state["measured"],
                      dropped_frames=0 if opts.clip else None)
        write_config(opts.output, config)
        if not opts.headless:
            cv2.destroyAllWindows()
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
    return config
