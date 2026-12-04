import math

import cv2


class MetricsOverlay:

    FONT = cv2.FONT_HERSHEY_SIMPLEX

    WHITE = (240, 240, 240)

    CYAN = (255, 220, 80)

    GREEN = (80, 255, 100)

    YELLOW = (0, 220, 255)

    RED = (60, 60, 255)

    GRAY = (180, 180, 180)

    BLACK = (0, 0, 0)

    def __init__(
        self,
        metrics_store,
        x=10,
        y=10,
        width=350,
        alpha=0.65,
        font_scale=0.43,
        line_height=18
    ):

        self.metrics_store = metrics_store

        self.x = x

        self.y = y

        self.width = width

        self.alpha = alpha

        self.font_scale = font_scale

        self.line_height = line_height

        self.visible = True

        self.scroll_offset = 0

        self.visible = True

    # ========================================
    # FORMAT VALUES
    # ========================================

    @staticmethod
    def fmt(value, unit="", digits=1):

        if value is None:

            return "N/A"

        try:

            value = float(value)

            if not math.isfinite(value):

                return "N/A"

            return f"{value:.{digits}f}{unit}"

        except (TypeError, ValueError):

            return "N/A"

    # ========================================
    # COLOR BY FPS ACHIEVEMENT
    # ========================================

    def fps_color(self, actual, target):

        if (
            actual is None
            or target is None
            or target <= 0
        ):

            return self.GRAY

        ratio = actual / target

        if ratio >= 0.95:

            return self.GREEN

        if ratio >= 0.80:

            return self.YELLOW

        return self.RED

    # ========================================
    # BUILD SYSTEM RESOURCE ROWS
    # ========================================

    def build_resource_rows(self, resources):

        cpu = self.fmt(
            resources.get("cpu_system_percent"),
            "%"
        )

        ram = self.fmt(
            resources.get("process_rss_mb"),
            " MB",
            0
        )

        gpu = self.fmt(
            resources.get("gpu_utilization_percent"),
            "%"
        )

        vram_used = self.fmt(
            resources.get("gpu_memory_used_mb"),
            "",
            0
        )

        vram_total = self.fmt(
            resources.get("gpu_memory_total_mb"),
            " MB",
            0
        )

        temp = self.fmt(
            resources.get("gpu_temperature_c"),
            " C",
            0
        )

        power = self.fmt(
            resources.get("gpu_power_w"),
            " W"
        )

        return [

            ("SYSTEM RESOURCES", self.CYAN, True),

            (
                f"CPU: {cpu}    RAM: {ram}",
                self.WHITE,
                False
            ),

            (
                f"GPU: {gpu}    VRAM: "
                f"{vram_used}/{vram_total}",
                self.WHITE,
                False
            ),

            (
                f"GPU Temp: {temp}    Power: {power}",
                self.WHITE,
                False
            )
        ]

    # ========================================
    # BUILD STAGE LATENCY ROWS
    # ========================================

    def build_latency_rows(self, stages):

        rows = [

            ("", self.WHITE, False),

            ("STAGE LATENCY", self.CYAN, True)
        ]

        # stage_names = [

        #     ("Extract", "extraction_ms"),

        #     ("Crop", "crop_ms"),

        #     ("Preprocess", "preprocess_ms"),

        #     ("H2D", "h2d_ms"),

        #     ("TensorRT", "gpu_inference_ms"),

        #     ("D2H", "d2h_ms"),

        #     ("Postprocess", "postprocess_ms"),

        #     ("Cross-ROI NMS", "nms_ms"),

        #     ("Metadata", "metadata_ms"),

        #     ("Tracking", "tracking_ms"),

        #     ("Inference Probe", "total_probe_ms"),

        #     ("E2E Latency", "e2e_latency_ms")
        # ]

        stage_names = [

            ("Preprocessing", "total_preprocess_ms"),

            ("Inference", "total_inference_ms"),

            ("Postprocessing", "total_postprocess_ms"),

            ("Metadata", "metadata_ms"),

            ("Tracking", "tracking_ms"),

            ("E2E Latency", "e2e_latency_ms")
        ]

        for label, key in stage_names:

            value = self.fmt(
                stages.get(key),
                " ms",
                2
            )

            color = (
                self.GREEN
                if key == "e2e_latency_ms"
                else self.WHITE
            )

            rows.append(
                (
                    f"{label:<18}: {value}",
                    color,
                    False
                )
            )

        return rows

    # ========================================
    # BUILD PIPELINE PERFORMANCE ROWS
    # ========================================

    def build_pipeline_rows(
        self,
        pipeline,
        rois
    ):

        rows = [

            ("", self.WHITE, False),

            (
                "PIPELINE PERFORMANCE",
                self.CYAN,
                True
            ),

            (
                "Display FPS: "
                + self.fmt(
                    pipeline.get("display_fps"),
                    "",
                    2
                ),

                self.WHITE,
                False
            ),

            (
                "Processing FPS: "
                + self.fmt(
                    pipeline.get("processing_fps"),
                    "",
                    2
                ),

                self.WHITE,
                False
            ),

            (
                "ROI Throughput: "
                + self.fmt(
                    pipeline.get("roi_throughput"),
                    " ROI/s",
                    2
                ),

                self.WHITE,
                False
            )
        ]

        for index, (roi_id, metrics) in enumerate(
            rois.items(),
            start=1
        ):

            actual = metrics.get("actual_fps")

            target = metrics.get("target_fps")

            color = self.fps_color(
                actual,
                target
            )

            name = metrics.get(
                "name",
                f"ROI {index}"
            )

            if not metrics.get("enabled", True):

                rows.append(
                    (
                        f"{name}: Disabled",
                        self.GRAY,
                        False
                    )
                )

                continue

            rows.append(
                (
                    f"{name}: "
                    f"{self.fmt(actual, '', 2)} / "
                    f"{self.fmt(target, '', 2)} FPS",

                    color,

                    False
                )
            )

        return rows

    # ========================================
    # DRAW OVERLAY
    # ========================================

    def draw(self, frame):

        if not self.visible:
            return frame

        snapshot = (
            self.metrics_store.get_snapshot()
        )

        rows = []

        rows.extend(
            self.build_resource_rows(
                snapshot["resources"]
            )
        )

        rows.extend(
            self.build_latency_rows(
                snapshot["stages"]
            )
        )

        rows.extend(
            self.build_pipeline_rows(
                snapshot["pipeline"],
                snapshot["rois"]
            )
        )

        frame_height, frame_width = frame.shape[:2]

        x1 = self.x

        y1 = self.y

        x2 = min(
            frame_width,
            x1 + self.width
        )

        if x2 <= x1 or frame_height <= y1 + 20:

            return frame

        max_rows = max(
            1,
            (frame_height - y1 - 20)
            // self.line_height
        )

        max_offset = max(
            0,
            len(rows) - max_rows
        )

        self.scroll_offset = max(
            0,
            min(self.scroll_offset, max_offset)
        )

        rows = rows[
            self.scroll_offset:
            self.scroll_offset + max_rows
        ]

        height = (
            len(rows) * self.line_height + 14
        )

        y2 = min(
            frame_height,
            y1 + height
        )

        # Semi-transparent background
        region = frame[y1:y2, x1:x2]

        background = region.copy()

        background[:] = (35, 25, 15) 

        cv2.addWeighted(
            background,
            self.alpha,
            region,
            1.0 - self.alpha,
            0,
            dst=region
        )

        # Draw border
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2 - 1, y2 - 1),
            self.GRAY,
            1
        )

        current_y = y1 + 16

        for text, color, title in rows:

            scale = (
                self.font_scale + 0.04
                if title
                else self.font_scale
            )

            # Limit text to panel width
            while text and cv2.getTextSize(
                text,
                self.FONT,
                scale,
                1
            )[0][0] > x2 - x1 - 16:

                text = text[:-1]

            cv2.putText(

                frame,

                text,

                (x1 + 8, current_y),

                self.FONT,

                scale,

                color,

                1,

                cv2.LINE_AA
            )

            current_y += self.line_height

        return frame
