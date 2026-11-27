import psutil
import os
import threading

class SystemMonitor:

    def __init__(self, gpu_id=0):

        # Python process
        self.process = psutil.Process(os.getpid())

        # CPU
        self.cpu_count = psutil.cpu_count(logical=True)

        # GPU
        self.gpu_available = False
        self.gpu_handle = None

        try:
            import pynvml

            self.nvml = pynvml

            pynvml.nvmlInit()

            self.gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(
                gpu_id
            )

            self.gpu_available = True

            print("[MONITOR] NVIDIA GPU monitoring enabled")

        except Exception as e:

            print("[MONITOR] NVIDIA GPU monitoring unavailable:", e)

        # Initial CPU sampling
        psutil.cpu_percent(interval=None)
        self.process.cpu_percent(interval=None)

        # Metrics
        self.metrics = {}

    def update(self):

        # =========================================
        # CPU
        # =========================================

        cpu_percent = psutil.cpu_percent(interval=None)

        process_cpu = self.process.cpu_percent(interval=None)

        # Normalize process CPU usage to 0-100%
        process_cpu_normalized = (
            process_cpu / self.cpu_count
            if self.cpu_count
            else process_cpu
        )

        # =========================================
        # RAM
        # =========================================

        ram = psutil.virtual_memory()

        process_memory = self.process.memory_info().rss

        process_memory_mb = process_memory / (1024 ** 2)

        # =========================================
        # GPU
        # =========================================

        gpu_util = 0.0
        gpu_memory_used = 0.0
        gpu_memory_total = 0.0
        gpu_temperature = 0
        gpu_power = 0.0

        if self.gpu_available:

            try:

                # GPU utilization
                utilization = (
                    self.nvml.nvmlDeviceGetUtilizationRates(
                        self.gpu_handle
                    )
                )

                gpu_util = utilization.gpu

                # VRAM
                memory = (
                    self.nvml.nvmlDeviceGetMemoryInfo(
                        self.gpu_handle
                    )
                )

                gpu_memory_used = (
                    memory.used / (1024 ** 2)
                )

                gpu_memory_total = (
                    memory.total / (1024 ** 2)
                )

                # Temperature
                gpu_temperature = (
                    self.nvml.nvmlDeviceGetTemperature(
                        self.gpu_handle,
                        self.nvml.NVML_TEMPERATURE_GPU
                    )
                )

                # Power consumption in Watts
                try:

                    gpu_power = (
                        self.nvml.nvmlDeviceGetPowerUsage(
                            self.gpu_handle
                        ) / 1000.0
                    )

                except Exception:
                    gpu_power = 0.0

            except Exception as e:

                print("[MONITOR GPU ERROR]", e)

        # =========================================
        # SAVE METRICS
        # =========================================

        self.metrics = {

            # CPU
            "cpu_percent": cpu_percent,
            "process_cpu": process_cpu_normalized,
            "cpu_count": self.cpu_count,

            # RAM
            "ram_percent": ram.percent,
            "ram_used_gb": ram.used / (1024 ** 3),
            "ram_total_gb": ram.total / (1024 ** 3),
            "process_ram_mb": process_memory_mb,

            # GPU
            "gpu_available": self.gpu_available,
            "gpu_util": gpu_util,
            "gpu_memory_used": gpu_memory_used,
            "gpu_memory_total": gpu_memory_total,
            "gpu_temperature": gpu_temperature,
            "gpu_power": gpu_power
        }

        return self.metrics

    def close(self):

        if self.gpu_available:

            try:
                self.nvml.nvmlShutdown()

            except Exception:
                pass

    def print_metrics(self, metrics):

        print(
            "\n"
            f"[SYSTEM MONITOR]\n"
            f"CPU Usage       : {metrics['cpu_percent']:.1f}%\n"
            f"CPU Process     : {metrics['process_cpu']:.1f}%\n"
            f"RAM Usage      : {metrics['ram_used_gb']:.2f}/"
            f"{metrics['ram_total_gb']:.2f} GB "
            f"({metrics['ram_percent']:.1f}%)\n"
            f"Process RAM    : {metrics['process_ram_mb']:.1f} MB\n"
            f"GPU Usage      : {metrics['gpu_util']:.1f}%\n"
            f"GPU VRAM       : {metrics['gpu_memory_used']:.0f}/"
            f"{metrics['gpu_memory_total']:.0f} MB\n"
            f"GPU Temperature: {metrics['gpu_temperature']} C\n"
            f"GPU Power      : {metrics['gpu_power']:.1f} W\n"
        )

class SharedData:

    def __init__(self):

        self.lock = threading.Lock()

        # Latest frame from RTSP
        self.frame = None
        self.frame_id = 0

        # Latest inference result
        self.result_frame = None
        self.detections = []
        self.result_id = 0

        # Performance information
        self.inference_ms = 0.0
        self.inference_fps = 0.0

        # Status
        self.connected = False

        self.running = True