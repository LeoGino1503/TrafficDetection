import os
import time

from datetime import datetime
from threading import Thread, Event, RLock
from collections import deque

import psutil
import pynvml


class ResourceMonitor:

    MB = 1024 * 1024

    def __init__(
        self,
        gpu_id=0,
        sample_interval=1.0,
        history_seconds=1800,
        pid=None
    ):

        self.gpu_id = gpu_id
        self.sample_interval = sample_interval

        self.process = psutil.Process(
            pid or os.getpid()
        )

        self.lock = RLock()
        self.stop_event = Event()

        self.thread = None
        self.gpu_handle = None
        self.nvml_initialized = False

        self.latest_snapshot = {}

        self.history = deque(
            maxlen=max(
                1,
                int(history_seconds / sample_interval)
            )
        )

    def initialize_gpu(self):

        try:

            pynvml.nvmlInit()

            self.nvml_initialized = True

            self.gpu_handle = (
                pynvml.nvmlDeviceGetHandleByIndex(
                    self.gpu_id
                )
            )

            print(
                "[RESOURCE] GPU:",
                pynvml.nvmlDeviceGetName(
                    self.gpu_handle
                ),
                flush=True
            )

        except pynvml.NVMLError as error:

            print(
                f"[RESOURCE] NVML unavailable: {error}",
                flush=True
            )

    def gpu_query(self, function, *args):

        if self.gpu_handle is None:
            return None

        try:

            return function(
                self.gpu_handle,
                *args
            )

        except pynvml.NVMLError:

            return None

    def collect(self):

        memory = psutil.virtual_memory()

        process_cpu = self.process.cpu_percent(
            interval=None
        )

        snapshot = {

            "timestamp": datetime.now().isoformat(),

            "monotonic_time": time.monotonic(),

            # CPU
            "cpu_system_percent": (
                psutil.cpu_percent(interval=None)
            ),

            "cpu_process_percent": process_cpu,

            "cpu_process_normalized_percent": (
                process_cpu
                / (psutil.cpu_count(logical=True) or 1)
            ),

            # RAM
            "ram_used_mb": memory.used / self.MB,

            "ram_total_mb": memory.total / self.MB,

            "ram_percent": memory.percent,

            "process_rss_mb": (
                self.process.memory_info().rss
                / self.MB
            ),

            # GPU
            "gpu_utilization_percent": None,

            "gpu_memory_used_mb": None,

            "gpu_memory_total_mb": None,

            "gpu_memory_percent": None,

            "gpu_temperature_c": None,

            "gpu_power_w": None,

            "gpu_decoder_percent": None,

            "gpu_encoder_percent": None
        }

        try:
            snapshot["gpu_sm_clock_mhz"] = (
                pynvml.nvmlDeviceGetClockInfo(
                    self.gpu_handle,
                    pynvml.NVML_CLOCK_SM
                )
            )

        except pynvml.NVMLError:
            snapshot["gpu_sm_clock_mhz"] = None

        snapshot["gpu_process_memory_mb"] = (
            self.get_process_gpu_memory()
        )

        utilization = self.gpu_query(
            pynvml.nvmlDeviceGetUtilizationRates
        )

        if utilization is not None:

            snapshot["gpu_utilization_percent"] = (
                utilization.gpu
            )

        gpu_memory = self.gpu_query(
            pynvml.nvmlDeviceGetMemoryInfo
        )

        if gpu_memory is not None:

            snapshot["gpu_memory_used_mb"] = (
                gpu_memory.used / self.MB
            )

            snapshot["gpu_memory_total_mb"] = (
                gpu_memory.total / self.MB
            )

            snapshot["gpu_memory_percent"] = (
                gpu_memory.used
                / gpu_memory.total * 100
            )

        snapshot["gpu_temperature_c"] = (
            self.gpu_query(
                pynvml.nvmlDeviceGetTemperature,
                pynvml.NVML_TEMPERATURE_GPU
            )
        )

        power = self.gpu_query(
            pynvml.nvmlDeviceGetPowerUsage
        )

        if power is not None:

            snapshot["gpu_power_w"] = (
                power / 1000.0
            )

        decoder = self.gpu_query(
            pynvml.nvmlDeviceGetDecoderUtilization
        )

        if decoder is not None:

            snapshot["gpu_decoder_percent"] = (
                decoder[0]
            )

        encoder = self.gpu_query(
            pynvml.nvmlDeviceGetEncoderUtilization
        )

        if encoder is not None:

            snapshot["gpu_encoder_percent"] = (
                encoder[0]
            )

        with self.lock:

            self.latest_snapshot = snapshot.copy()

            self.history.append(snapshot.copy())

    def run(self):

        try:

            self.initialize_gpu()

            psutil.cpu_percent(interval=None)

            self.process.cpu_percent(interval=None)

            while not self.stop_event.wait(
                self.sample_interval
            ):

                try:

                    self.collect()

                except Exception as error:

                    print(
                        f"[RESOURCE ERROR] {error}",
                        flush=True
                    )

        finally:

            if self.nvml_initialized:

                pynvml.nvmlShutdown()

                self.nvml_initialized = False

                self.gpu_handle = None

    def start(self):

        if (
            self.thread is not None
            and self.thread.is_alive()
        ):
            return

        self.stop_event.clear()

        self.thread = Thread(
            target=self.run,
            name="ResourceMonitor",
            daemon=True
        )

        self.thread.start()

        print(
            "[RESOURCE] Monitor started",
            flush=True
        )

    def get_snapshot(self):

        with self.lock:

            return self.latest_snapshot.copy()

    def get_history(self):

        with self.lock:

            return [
                item.copy()
                for item in self.history
            ]

    def stop(self, timeout=5.0):

        self.stop_event.set()

        if self.thread is not None:

            self.thread.join(timeout=timeout)

            if self.thread.is_alive():
                return False

        print(
            "[RESOURCE] Monitor stopped",
            flush=True
        )

        return True

    def get_process_gpu_memory(self):

        try:

            pid = os.getpid()

            processes = (
                pynvml.nvmlDeviceGetComputeRunningProcesses(
                    self.gpu_handle
                )
            )

            for process in processes:

                if process.pid == pid:

                    memory = process.usedGpuMemory

                    if memory is None or memory == 2**64 - 1:
                        return None

                    return memory / (1024 ** 2)

            return None

        except pynvml.NVMLError:

            return None
