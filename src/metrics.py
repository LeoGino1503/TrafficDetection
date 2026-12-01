"""Background telemetry and common run records."""

import hashlib
import json
import os
import platform
import queue
import threading
import time
from pathlib import Path

import psutil

try:
    import pynvml as nvml
except ImportError:
    nvml = None


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_text(path, content):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(content, encoding="utf-8")
    temp.replace(path)


def write_config(output, data):
    atomic_text(output / "config.json", json.dumps(data, indent=2, allow_nan=False))


def cpu_model():
    try:
        with Path("/proc/cpuinfo").open(encoding="utf-8") as info:
            for line in info:
                key, _, description = line.partition(":")
                if key.strip() == "model name":
                    return description.strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def run_config(opts, backend, info=None):
    try:
        distro = platform.freedesktop_os_release().get("PRETTY_NAME")
    except OSError:
        distro = None
    return {
        "run_id": opts.output.name, "pipeline": backend,
        "source": "RTSP" if opts.source == "rtsp" else opts.clip.name,
        "clip_sha256": sha256(opts.clip) if opts.clip else None,
        "model": opts.model.name, "model_sha256": sha256(opts.model),
        "os": distro or platform.system(), "kernel": platform.release(),
        "architecture": platform.machine(), "cpu": cpu_model(),
        "logical_cpus": psutil.cpu_count(), "python": platform.python_version(),
        "host_ram_mb": psutil.virtual_memory().total / 1e6,
        "width": info.width if info else None, "height": info.height if info else None,
        "source_fps": info.fps if info else None, "codec": info.codec if info else None,
        "batch": 1, "input": "640x640", "confidence": opts.confidence,
        "classes": "1,2,3,5,7", "output": "headless+overlay" if opts.headless else "display+overlay",
        "warmup_frames": opts.warmup, "requested_frames": opts.frames,
        "pacing": opts.pace if opts.source == "file" else "live",
        "drop_policy": "no intentional drops" if opts.source == "file" else "source losses unobservable",
    }


class GpuMetrics:
    def __init__(self, index):
        self.handle = None
        self.initialized = False
        if nvml:
            try:
                nvml.nvmlInit()
                self.initialized = True
                self.handle = nvml.nvmlDeviceGetHandleByIndex(index)
            except nvml.NVMLError:
                pass

    def get(self, fn):
        if self.handle is not None:
            try:
                return fn(self.handle)
            except nvml.NVMLError:
                pass
        return None

    def identity(self):
        text = self.get(nvml.nvmlDeviceGetName) if nvml else None
        driver = self.get(lambda _: nvml.nvmlSystemGetDriverVersion()) if nvml else None
        total = self.get(lambda h: nvml.nvmlDeviceGetMemoryInfo(h).total) if nvml else None
        return {"gpu_name": text, "gpu_driver": driver, "gpu_total_vram_mb": total/1e6 if total else None}

    def sample(self, pid):
        gpu = self.get(lambda h: nvml.nvmlDeviceGetUtilizationRates(h).gpu)
        memory = self.get(lambda h: nvml.nvmlDeviceGetMemoryInfo(h).used)
        compute = self.get(nvml.nvmlDeviceGetComputeRunningProcesses) if nvml else None
        graphics = self.get(nvml.nvmlDeviceGetGraphicsRunningProcesses) if nvml else None
        usage = [p.usedGpuMemory for p in (*(compute or []), *(graphics or []))
                 if p.pid == pid and p.usedGpuMemory is not None and 0 <= p.usedGpuMemory < 2**63]
        process_vram = max(usage)/1e6 if usage else None
        if process_vram is None and pid and compute is not None and graphics is not None:
            listed = any(p.pid == pid for p in (*compute, *graphics))
            if not listed:
                process_vram = 0.0
        return {"gpu_device_pct": gpu, "vram_device_mb": memory/1e6 if memory is not None else None,
                "vram_process_mb": process_vram}

    def close(self):
        if self.initialized:
            nvml.nvmlShutdown()


def formatted(value, unit):
    return "N/A" if value is None else f"{value:.1f}{unit}"


def overlay_lines(sample):
    f = lambda key, unit: formatted(sample.get(key), unit)
    return [
        f"FPS process {f('fps', '')} | source {f('source_fps', '')}",
        f"Process CPU {f('cpu_pct', '%')} | RSS {f('rss_mb', ' MB')}",
        f"Device GPU {f('gpu_device_pct', '%')} | VRAM {f('vram_device_mb', ' MB')}",
        f"Process VRAM {f('vram_process_mb', ' MB')}",
    ]


class Sampler:
    def __init__(self, output, pid, gpu, state, publish=None):
        self.output, self.pid, self.state, self.publish = output, pid, state, publish
        self.gpu = GpuMetrics(gpu)
        self.stop = threading.Event()
        self.latest = {}
        self.thread = threading.Thread(target=self._run, name="resources")
        self.error = None

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.gpu.close()
        if self.error:
            raise self.error

    def _run(self):
        try:
            self._sample()
        except Exception as exc:
            self.error = exc

    def _sample(self):
        pid, process = None, None
        previous = time.monotonic()
        state = self.state()
        count, measured = state["total"], state["measured"]
        interval = 1
        with (self.output / "resources.jsonl").open("w", encoding="utf-8") as stream:
            while not self.stop.wait(max(0, previous + interval - time.monotonic())):
                now = time.monotonic()
                current = self.state()
                current_pid = self.pid()
                cpu = rss = None
                if current_pid != pid:
                    pid, process = current_pid, None
                    if pid:
                        try:
                            process = psutil.Process(pid)
                            process.cpu_percent()
                        except psutil.Error:
                            process = None
                elif process:
                    try:
                        cpu = process.cpu_percent()
                        rss = process.memory_info().rss / 1e6
                    except psutil.Error:
                        pass
                sample = {
                    "timestamp_unix_s": time.time(), "elapsed_s": now - previous,
                    "cpu_pct": cpu, "rss_mb": rss,
                    "fps": (current["total"] - count) / (now - previous) if pid else None,
                    "source_fps": current.get("source_fps"),
                    **self.gpu.sample(pid),
                }
                self.latest = sample
                if self.publish:
                    self.publish(sample)
                if measured and current["measured"] > measured:
                    stream.write(json.dumps(sample) + "\n")
                    stream.flush()
                measured, count, previous = current["measured"], current["total"], now


class FrameWriter:
    """Single writer keeps JSON encoding and disk I/O out of the frame loop."""

    def __init__(self, directory):
        self.path = directory / "frames.jsonl"
        self.pending = queue.SimpleQueue()
        self.thread = threading.Thread(target=self._write, name="frames")
        self.error = None

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.pending.put(None)
        self.thread.join()
        if self.error:
            raise self.error

    def put(self, row):
        self.pending.put(row)

    def _write(self):
        try:
            with self.path.open("w", encoding="utf-8") as file:
                flushed = time.monotonic()
                while (row := self.pending.get()) is not None:
                    file.write(json.dumps(row) + "\n")
                    now = time.monotonic()
                    if now - flushed >= 1:
                        file.flush()
                        flushed = now
        except Exception as exc:
            self.error = exc


def read_rows(path):
    if not Path(path).is_file():
        return []
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]
