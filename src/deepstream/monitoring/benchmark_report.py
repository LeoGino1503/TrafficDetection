import csv
import os
import math
import statistics

from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

class BenchmarkReport:

    METRICS = {
        "Video FPS": "display_fps",
        "Detect FPS": "detect_fps",
        "Thời gian 1 lần detect (ms)": "detection_latency_ms",
        "CPU tiến trình (%)": "cpu_process_normalized_percent",
        "CPU toàn máy (%)": "cpu_system_percent",
        "RAM tiến trình (MB)": "process_rss_mb",
        "RAM toàn máy (%)": "ram_percent",
        "GPU sử dụng (%)": "gpu_utilization_percent",
        "Bộ giải mã NVDEC (%)": "gpu_decoder_percent",
        "VRAM của tiến trình (MB)": "gpu_process_memory_mb",
        "VRAM đã dùng (MB)": "gpu_memory_used_mb",
        "Điện năng GPU (W)": "gpu_power_w",
        "Nhiệt độ GPU (°C)": "gpu_temperature_c",
        "Xung nhịp GPU (MHz)": "gpu_sm_clock_mhz"
    }

    def __init__(
        self,
        reports_dir="/app/reports",
        template_file="report_Compare_DeepStream_Normal_template.csv"
    ):

        self.reports_dir = Path(reports_dir)

        self.reports_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.template_path = (
            self.reports_dir
            / template_file
        )

        if not self.template_path.is_file():

            raise FileNotFoundError(
                f"Benchmark template not found: {self.template_path}"
            )

    @staticmethod
    def summarize(history, key):

        values = []

        for sample in history:

            value = sample.get(key)

            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
            ):
                values.append(value)

        if not values:
            return "N/A"

        average = statistics.mean(values)

        maximum = max(values)

        return f"{average:.1f} / {maximum:.1f}"

    def export(
        self,
        resource_history,
        performance_history,
        column="On DeepStream"
    ):

        timestamp = datetime.now(
            ZoneInfo("Asia/Ho_Chi_Minh")
        ).strftime("%y%m%d%H%M")

        self.report_path = (
            self.reports_dir
            / f"report_Compare_DeepStream_Normal_{timestamp}.csv"
        )

        if self.report_path.exists():
            raise FileExistsError(
                f"Benchmark report already exists: {self.report_path}"
            )

        if column not in ("On DeepStream", "Normal"):
            raise ValueError("Invalid benchmark column")

        rows = {}

        fieldnames = [
            "Chỉ số",
            "On DeepStream",
            "Normal"
        ]

        # Read existing report
        if self.template_path.exists():

            with self.template_path.open(
                "r",
                encoding="utf-8-sig",
                newline=""
            ) as file:

                reader = csv.DictReader(file)

                if reader.fieldnames != fieldnames:
                    raise ValueError(
                        f"Unexpected CSV columns: "
                        f"{reader.fieldnames}"
                    )

                for row in reader:

                    rows[row["Chỉ số"]] = row

        # Update selected benchmark column
        for label, key in self.METRICS.items():

            if label not in rows:

                rows[label] = {
                    "Chỉ số": label,
                    "On DeepStream": "",
                    "Normal": ""
                }

            history = (
                performance_history
                if key in (
                    "display_fps",
                    "detect_fps",
                    "detection_latency_ms"
                )
                else resource_history
            )

            rows[label][column] = self.summarize(
                history,
                key
            )

        # Atomic CSV update
        temp_path = self.report_path.with_suffix(
            ".csv.tmp"
        )

        with temp_path.open(
            "w",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames
            )

            writer.writeheader()

            writer.writerows(rows.values())

        os.replace(
            temp_path,
            self.report_path
        )

        print(
            f"[BENCHMARK] Updated column: {column}",
            flush=True
        )

        print(
            f"[BENCHMARK] Report: {self.report_path}",
            flush=True
        )
