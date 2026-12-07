import psutil
import os
import cv2
import time
import threading
import numpy as np
import openvino as ov

from pathlib import Path
from src.configs.runtime import get_rtsp_url, read_config


# =========================================================
# 1. CONFIGURATION
# =========================================================

config = read_config()

# Model configuration
MODEL_FOLDER = Path(config.get("model", "folder", fallback="models"))
INFERENCE_BACKEND = config.get("model", "backend", fallback="onnx").strip().lower()
MODEL_NAME = config.get("model", "name", fallback="yolo26n.onnx")

MODEL = MODEL_FOLDER / MODEL_NAME

# RTSP
RTSP_URL = get_rtsp_url()

if not RTSP_URL:
    raise ValueError("RTSP_URL is not configured in .env")

# Validate model format
if INFERENCE_BACKEND not in ("onnx", "openvino", "tensorrt"):
    raise ValueError(
        "INFERENCE_BACKEND must be 'onnx' or 'openvino' or 'tensorrt'"
    )

# Validate model extension
if INFERENCE_BACKEND == "onnx" and MODEL.suffix.lower() != ".onnx":
    raise ValueError(
        f"INFERENCE_BACKEND=onnx requires .onnx file: {MODEL}"
    )

if INFERENCE_BACKEND == "tensorrt" and MODEL.suffix.lower() != ".engine":
    raise ValueError(
        f"INFERENCE_BACKEND=tensorrt requires .engine file: {MODEL}"
    )

if INFERENCE_BACKEND == "openvino" and MODEL.suffix.lower() != ".xml":
    raise ValueError(
        f"INFERENCE_BACKEND=openvino requires .xml file: {MODEL}"
    )

if not MODEL.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL.resolve()}"
    )

# Display
SCREEN_WIDTH = int(config.get("screen", "width", fallback="1920"))
SCREEN_HEIGHT = int(config.get("screen", "height", fallback="1080"))

# Detection
IMGSZ = int(config.get("detection", "image-size", fallback="640"))
CONF = float(config.get("detection", "confidence", fallback="0.5"))
IOU = float(config.get("detection", "iou", fallback="0.45"))

# CPU configuration
CPU_THREADS = int(config.get("openvino", "cpu-threads", fallback="4"))

GPU_MODE = config.get("model", "gpu-mode", fallback="False").strip().lower() in ("true", "1", "yes", "on")


# RTSP
RECONNECT_DELAY = 2

WINDOW_NAME = f"YOLO26 - {INFERENCE_BACKEND.upper()} RTSP"

# =========================================================
# 2. RTSP CONFIGURATION
# =========================================================

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
    "rtsp_transport;tcp"
)


# =========================================================
# 3. LOAD MODEL - CPU / GPU
# =========================================================

print("[INFO] Initializing inference engine...")
trt_model = None

if INFERENCE_BACKEND == "onnx":

    import onnxruntime as ort

    print("[INFO] Backend: ONNX Runtime CUDA")

    available_providers = ort.get_available_providers()
    print("[INFO] Available providers:", available_providers)

    if "CUDAExecutionProvider" not in available_providers:
        raise RuntimeError("CUDAExecutionProvider unavailable")

    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )
    session_options.intra_op_num_threads = CPU_THREADS

    providers = [
        (
            "CUDAExecutionProvider",
            {
                "device_id": 0,
                "cudnn_conv_algo_search": "HEURISTIC"
            }
        ),
        "CPUExecutionProvider"
    ]

    session = ort.InferenceSession(
        str(MODEL),
        sess_options=session_options,
        providers=providers
    )

    if "CUDAExecutionProvider" not in session.get_providers():
        raise RuntimeError("Failed to activate CUDA provider")

    input_name = session.get_inputs()[0].name
    input_shape = session.get_inputs()[0].shape
    output_names = [output.name for output in session.get_outputs()]

    print("[INFO] Active providers:", session.get_providers())


elif INFERENCE_BACKEND == "tensorrt":

    from ultralytics import YOLO

    print("[INFO] Backend: TensorRT")

    if MODEL.suffix.lower() != ".engine":
        raise ValueError(
            f"TensorRT requires .engine file, received: {MODEL}"
        )

    # Load TensorRT engine
    trt_model = YOLO(str(MODEL), task="detect")

    # Warmup engine
    dummy_frame = np.zeros(
        (IMGSZ, IMGSZ, 3),
        dtype=np.uint8
    )

    trt_model.predict(
        source=dummy_frame,
        imgsz=IMGSZ,
        conf=CONF,
        iou=IOU,
        device=0,
        verbose=False
    )

    print("[INFO] TensorRT engine loaded and warmed up")


elif INFERENCE_BACKEND == "openvino":

    print("[INFO] Backend: OpenVINO CPU")

    core = ov.Core()

    print("[INFO] Available devices:", core.available_devices)

    if "CPU" not in core.available_devices:
        raise RuntimeError("OpenVINO CPU unavailable")

    ov_model = core.read_model(str(MODEL))

    model_input = ov_model.input(0)
    partial_shape = model_input.partial_shape

    if len(partial_shape) != 4:
        raise RuntimeError(
            f"Unsupported input shape: {partial_shape}"
        )

    if partial_shape.is_dynamic:
        ov_model.reshape({
            model_input: [1, 3, IMGSZ, IMGSZ]
        })

    input_shape = list(ov_model.input(0).shape)

    ov_config = {
        "INFERENCE_NUM_THREADS": CPU_THREADS,
        "PERFORMANCE_HINT": "LATENCY",
        "NUM_STREAMS": "1"
    }

    compiled_model = core.compile_model(
        ov_model,
        "CPU",
        ov_config
    )

    input_layer = compiled_model.input(0)

    print("[INFO] OpenVINO CPU initialized")


else:
    raise ValueError(
        f"Unsupported INFERENCE_BACKEND: {INFERENCE_BACKEND}"
    )

# =========================================================
# COMMON INPUT CONFIGURATION
# =========================================================

if INFERENCE_BACKEND != "tensorrt":

    if len(input_shape) != 4:
        raise RuntimeError(
            f"Unsupported input shape: {input_shape}"
        )

    MODEL_BATCH = (
        input_shape[0]
        if isinstance(input_shape[0], int)
        else 1
    )

    MODEL_CHANNELS = (
        input_shape[1]
        if isinstance(input_shape[1], int)
        else 3
    )

    MODEL_HEIGHT = (
        input_shape[2]
        if isinstance(input_shape[2], int)
        else IMGSZ
    )

    MODEL_WIDTH = (
        input_shape[3]
        if isinstance(input_shape[3], int)
        else IMGSZ
    )

    if MODEL_BATCH != 1 or MODEL_CHANNELS != 3:
        raise RuntimeError(
            f"Expected [1,3,H,W], got {input_shape}"
        )

else:
    MODEL_BATCH = 1
    MODEL_CHANNELS = 3
    MODEL_HEIGHT = IMGSZ
    MODEL_WIDTH = IMGSZ

print("[INFO] Model:", MODEL.resolve())
print("[INFO] Input:", MODEL_WIDTH, "x", MODEL_HEIGHT)
print("[INFO] Backend:", INFERENCE_BACKEND)

# =========================================================
# INFERENCE FUNCTION
# =========================================================


def run_inference(input_data):

    # =========================================
    # ONNX Runtime CUDA
    # =========================================
    if INFERENCE_BACKEND == "onnx":

        outputs = session.run(
            output_names,
            {
                input_name: input_data
            }
        )

        return outputs[0]

    # =========================================
    # TensorRT
    # =========================================
    elif INFERENCE_BACKEND == "tensorrt":

        # input_data ở đây là ảnh BGR gốc,
        # không phải tensor đã preprocess.

        results = trt_model.predict(
            source=input_data,
            imgsz=IMGSZ,
            conf=CONF,
            iou=IOU,
            device=0,
            verbose=False
        )

        detections = []

        if not results:
            return detections

        result = results[0]

        if result.boxes is None or len(result.boxes) == 0:
            return detections

        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        class_ids = result.boxes.cls.cpu().numpy()

        for box, score, class_id in zip(
            boxes,
            scores,
            class_ids
        ):

            x1, y1, x2, y2 = box

            detections.append((
                int(x1),
                int(y1),
                int(x2),
                int(y2),
                float(score),
                int(class_id)
            ))

        return detections

    # =========================================
    # OpenVINO CPU
    # =========================================
    elif INFERENCE_BACKEND == "openvino":

        result = compiled_model({
            input_layer: input_data
        })

        return result[compiled_model.output(0)]

    else:
        raise ValueError(
            f"Unsupported backend: {INFERENCE_BACKEND}"
        )

# =========================================================
# 4. IMAGE PREPROCESSING
# =========================================================


def letterbox(image, new_shape=(640, 640)):

    height, width = image.shape[:2]

    new_height, new_width = new_shape

    ratio = min(
        new_width / width,
        new_height / height
    )

    resized_width = int(round(width * ratio))
    resized_height = int(round(height * ratio))

    resized = cv2.resize(
        image,
        (resized_width, resized_height),
        interpolation=cv2.INTER_LINEAR
    )

    pad_width = new_width - resized_width
    pad_height = new_height - resized_height

    left = int(round(pad_width / 2 - 0.1))
    right = int(round(pad_width / 2 + 0.1))

    top = int(round(pad_height / 2 - 0.1))
    bottom = int(round(pad_height / 2 + 0.1))

    output = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114)
    )

    return output, ratio, left, top


def preprocess(image):

    image, ratio, pad_x, pad_y = letterbox(
        image,
        (MODEL_HEIGHT, MODEL_WIDTH)
    )

    # BGR -> RGB
    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    # HWC -> NCHW
    image = image.transpose(2, 0, 1)

    image = np.ascontiguousarray(
        image,
        dtype=np.float32
    )

    image /= 255.0

    image = np.expand_dims(image, axis=0)

    return image, ratio, pad_x, pad_y


# =========================================================
# 5. YOLO OUTPUT POSTPROCESSING
# =========================================================

def postprocess(
    outputs,
    original_shape,
    ratio,
    pad_x,
    pad_y
):

    original_height, original_width = original_shape[:2]

    predictions = np.asarray(outputs)

    # Remove batch dimension
    if predictions.ndim == 3:
        predictions = predictions[0]

    if predictions.ndim != 2:
        raise RuntimeError(
            f"Unsupported YOLO output shape: {predictions.shape}"
        )

    # YOLO26 end-to-end output:
    # [N, 6] = x1, y1, x2, y2, confidence, class_id
    #
    # Also supports common raw YOLO output:
    # [4 + num_classes, N] or [N, 4 + num_classes]

    if predictions.shape[-1] == 6:

        detections = predictions

    elif predictions.shape[0] == 6:

        detections = predictions.T

    else:

        # Raw YOLO output
        # Convert [channels, anchors] -> [anchors, channels]
        if predictions.shape[0] < predictions.shape[1]:
            predictions = predictions.T

        if predictions.shape[1] < 5:
            raise RuntimeError(
                f"Unsupported raw output: {predictions.shape}"
            )

        boxes_xywh = predictions[:, :4]

        class_scores = predictions[:, 4:]

        class_ids = np.argmax(
            class_scores,
            axis=1
        )

        scores = class_scores[
            np.arange(len(class_scores)),
            class_ids
        ]

        valid = scores >= CONF

        boxes_xywh = boxes_xywh[valid]
        scores = scores[valid]
        class_ids = class_ids[valid]

        if len(scores) == 0:
            return []

        cx = boxes_xywh[:, 0]
        cy = boxes_xywh[:, 1]
        w = boxes_xywh[:, 2]
        h = boxes_xywh[:, 3]

        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2

        boxes_xyxy = np.stack(
            [x1, y1, x2, y2],
            axis=1
        )

        # NMS
        boxes_for_nms = []

        for box in boxes_xyxy:
            boxes_for_nms.append([
                float(box[0]),
                float(box[1]),
                float(box[2] - box[0]),
                float(box[3] - box[1])
            ])

        indices = cv2.dnn.NMSBoxes(
            boxes_for_nms,
            scores.astype(float).tolist(),
            CONF,
            IOU
        )

        if len(indices) == 0:
            return []

        indices = np.array(indices).flatten()

        detections = np.column_stack((
            boxes_xyxy[indices],
            scores[indices],
            class_ids[indices]
        ))

    results = []

    for detection in detections:

        x1, y1, x2, y2, score, class_id = detection[:6]

        if not np.isfinite(detection[:6]).all():
            continue

        if score < CONF:
            continue

        # Remove letterbox padding and restore original scale
        x1 = (x1 - pad_x) / ratio
        y1 = (y1 - pad_y) / ratio
        x2 = (x2 - pad_x) / ratio
        y2 = (y2 - pad_y) / ratio

        # Clip coordinates
        x1 = max(0, min(int(x1), original_width - 1))
        y1 = max(0, min(int(y1), original_height - 1))
        x2 = max(0, min(int(x2), original_width - 1))
        y2 = max(0, min(int(y2), original_height - 1))

        if x2 <= x1 or y2 <= y1:
            continue

        results.append((
            x1,
            y1,
            x2,
            y2,
            float(score),
            int(class_id)
        ))

    return results


# =========================================================
# 6. DRAW DETECTIONS
# =========================================================

def draw_detections(frame, detections):

    for x1, y1, x2, y2, confidence, class_id in detections:

        color = (0, 255, 0)

        label = f"Class {class_id}: {confidence:.2f}"

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        text_y = max(y1 - 10, 20)

        cv2.putText(
            frame,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    return frame


# =========================================================
# 8. DISPLAY RESIZE
# =========================================================

def resize_to_screen(frame):

    screen_width = 1920
    screen_height = 1080

    h, w = frame.shape[:2]

    scale = min(
        screen_width / w,
        screen_height / h
    )

    new_width = int(w * scale)
    new_height = int(h * scale)

    resized = cv2.resize(
        frame,
        (new_width, new_height),
        interpolation=cv2.INTER_LINEAR
    )

    canvas = np.zeros(
        (screen_height, screen_width, 3),
        dtype=np.uint8
    )

    x = (screen_width - new_width) // 2
    y = (screen_height - new_height) // 2

    canvas[
        y:y + new_height,
        x:x + new_width
    ] = resized

    return canvas

# =========================================================
# SYSTEM MONITOR
# =========================================================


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


shared = SharedData()


# =========================================================
# 8. THREAD 1 - RTSP READER
# =========================================================

class RTSPReader:

    def __init__(self, url, shared):

        self.url = url
        self.shared = shared

        self.cap = None

        self.thread = threading.Thread(
            target=self._reader,
            name="RTSP-Reader",
            daemon=True
        )

    def start(self):

        self.thread.start()

    def _connect(self):

        print("[RTSP] Connecting...")

        params = [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10000
        ]

        try:

            cap = cv2.VideoCapture(
                self.url,
                cv2.CAP_FFMPEG,
                params
            )

        except (TypeError, cv2.error):

            cap = cv2.VideoCapture(
                self.url,
                cv2.CAP_FFMPEG
            )

        if not cap.isOpened():

            cap.release()

            print("[RTSP] Connection failed")

            return None

        cap.set(
            cv2.CAP_PROP_BUFFERSIZE,
            1
        )

        print("[RTSP] Connected")

        return cap

    def _reader(self):

        while self.shared.running:

            try:

                if self.cap is None or not self.cap.isOpened():

                    with self.shared.lock:
                        self.shared.connected = False

                    if self.cap is not None:
                        self.cap.release()

                    self.cap = self._connect()

                    if self.cap is None:

                        time.sleep(RECONNECT_DELAY)

                        continue

                    with self.shared.lock:
                        self.shared.connected = True

                ret, frame = self.cap.read()

                if ret and frame is not None:

                    # Publish latest frame
                    with self.shared.lock:

                        self.shared.frame = frame
                        self.shared.frame_id += 1

                else:

                    print("[RTSP] Read failed")

                    with self.shared.lock:
                        self.shared.connected = False

                    self.cap.release()
                    self.cap = None

                    time.sleep(RECONNECT_DELAY)

            except Exception as e:

                print("[RTSP ERROR]", e)

                with self.shared.lock:
                    self.shared.connected = False

                if self.cap is not None:

                    self.cap.release()
                    self.cap = None

                time.sleep(RECONNECT_DELAY)

        if self.cap is not None:

            self.cap.release()
            self.cap = None

        print("[RTSP] Reader stopped")

    def stop(self):

        self.thread.join(timeout=12)


# =========================================================
# 9. THREAD 2 - INFERENCE
# =========================================================

class InferenceWorker:

    def __init__(self, shared):

        self.shared = shared

        self.last_frame_id = -1

        self.thread = threading.Thread(
            target=self._inference_loop,
            name="Inference",
            daemon=True
        )

    def start(self):

        self.thread.start()

    def _inference_loop(self):

        print("[INFERENCE] Thread started")

        fps_count = 0
        fps_start = time.perf_counter()

        inference_fps = 0.0

        while self.shared.running:

            # =====================================
            # GET LATEST FRAME
            # =====================================

            with self.shared.lock:

                frame = self.shared.frame
                frame_id = self.shared.frame_id

                if frame is not None:
                    frame = frame.copy()

            if frame is None:

                time.sleep(0.001)
                continue

            # Avoid duplicate frames
            if frame_id == self.last_frame_id:

                time.sleep(0.001)
                continue

            self.last_frame_id = frame_id

            try:

                # =====================================
                # INFERENCE
                # =====================================

                start_infer = time.perf_counter()

                # -------------------------------------
                # TENSORRT
                # -------------------------------------

                if INFERENCE_BACKEND == "tensorrt":

                    # TensorRT Ultralytics nhận ảnh BGR gốc
                    # Kết quả đã được postprocess bởi Ultralytics

                    detections = run_inference(frame)

                # -------------------------------------
                # ONNX / OPENVINO
                # -------------------------------------

                else:

                    input_tensor, ratio, pad_x, pad_y = preprocess(
                        frame
                    )

                    output_data = run_inference(input_tensor)

                    detections = postprocess(
                        output_data,
                        frame.shape,
                        ratio,
                        pad_x,
                        pad_y
                    )

                # =====================================
                # INFERENCE TIME
                # =====================================

                inference_ms = (
                    time.perf_counter() - start_infer
                ) * 1000

                # =====================================
                # UPDATE FPS
                # =====================================

                fps_count += 1

                elapsed = time.perf_counter() - fps_start

                if elapsed >= 1.0:

                    inference_fps = fps_count / elapsed

                    fps_count = 0
                    fps_start = time.perf_counter()

                # =====================================
                # PUBLISH RESULT
                # =====================================

                with self.shared.lock:

                    self.shared.result_frame = frame

                    self.shared.detections = detections

                    self.shared.result_id = frame_id

                    self.shared.inference_ms = inference_ms

                    self.shared.inference_fps = inference_fps

            except Exception as e:

                print("[INFERENCE ERROR]", e)

                time.sleep(0.01)

        print("[INFERENCE] Thread stopped")

    def stop(self):

        self.thread.join(timeout=10)


# =========================================================
# 10. THREAD 3 - DRAW + DISPLAY
# =========================================================

class DrawWorker:

    def __init__(self, shared):

        self.shared = shared

        self.last_result_id = -1

        self.thread = threading.Thread(
            target=self._draw_loop,
            name="Draw",
            daemon=True
        )

    def start(self):

        self.thread.start()

    def _draw_loop(self):

        print("[DRAW] Thread started")

        cv2.namedWindow(
            WINDOW_NAME,
            cv2.WINDOW_NORMAL
        )

        cv2.setWindowProperty(
            WINDOW_NAME,
            cv2.WND_PROP_FULLSCREEN,
            cv2.WINDOW_FULLSCREEN
        )

        display_fps = 0.0
        fps_count = 0
        fps_start = time.perf_counter()

        last_display = None

        # =========================================
        # SYSTEM MONITOR
        # =========================================

        monitor = SystemMonitor(gpu_id=0)

        metrics = {}

        last_metrics_update = 0.0

        METRICS_INTERVAL = 1.0

        while self.shared.running:

            # =====================================
            # GET LATEST INFERENCE RESULT
            # =====================================

            with self.shared.lock:

                result_frame = self.shared.result_frame
                detections = self.shared.detections
                result_id = self.shared.result_id

                inference_ms = self.shared.inference_ms
                inference_fps = self.shared.inference_fps

                connected = self.shared.connected

                if result_frame is not None:
                    result_frame = result_frame.copy()
                    detections = list(detections)

            # =====================================
            # DRAW ONLY NEW RESULT
            # =====================================

            if (
                result_frame is not None
                and result_id != self.last_result_id
            ):

                self.last_result_id = result_id

                # =========================================
                # UPDATE SYSTEM METRICS
                # =========================================

                now = time.perf_counter()

                if now - last_metrics_update >= METRICS_INTERVAL:

                    metrics = monitor.update()

                    monitor.print_metrics(metrics)

                    last_metrics_update = now

                # 1. Draw bounding boxes
                t0 = time.perf_counter()

                annotated_frame = draw_detections(
                    result_frame,
                    detections
                )

                t1 = time.perf_counter()

                # 2. Resize
                display_frame = resize_to_screen(
                    annotated_frame
                )

                t2 = time.perf_counter()

                # 3. Calculate FPS
                fps_count += 1

                elapsed = time.perf_counter() - fps_start

                if elapsed >= 1.0:
                    display_fps = fps_count / elapsed
                    fps_count = 0
                    fps_start = time.perf_counter()

                # 4. Information overlay
                if INFERENCE_BACKEND == "onnx":
                    device_name = "ONNX Runtime CUDA"

                elif INFERENCE_BACKEND == "tensorrt":
                    device_name = "TensorRT GPU"

                elif INFERENCE_BACKEND == "openvino":
                    device_name = "OpenVINO CPU"

                else:
                    device_name = INFERENCE_BACKEND.upper()

                cv2.putText(
                    display_frame,
                    f"{device_name} | Inference FPS: {inference_fps:.1f}",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    display_frame,
                    f"Display FPS: {display_fps:.1f}",
                    (30, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2
                )

                cv2.putText(
                    display_frame,
                    f"Inference: {inference_ms:.2f} ms",
                    (30, 130),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2
                )

                status = (
                    "CONNECTED"
                    if connected
                    else "RECONNECTING"
                )

                status_color = (
                    (0, 255, 0)
                    if connected
                    else (0, 0, 255)
                )

                cv2.putText(
                    display_frame,
                    f"RTSP: {status}",
                    (30, 170),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    status_color,
                    2
                )

                t3 = time.perf_counter()

                last_display = display_frame

                # =================================
                # PROFILE PROCESSING
                # =================================

                draw_ms = (t1 - t0) * 1000
                resize_ms = (t2 - t1) * 1000
                overlay_ms = (t3 - t2) * 1000

                print(
                    f"[PROFILE] "
                    f"Draw: {draw_ms:.2f} ms | "
                    f"Resize: {resize_ms:.2f} ms | "
                    f"Overlay: {overlay_ms:.2f} ms"
                )

            # =====================================
            # SHOW LATEST FRAME
            # =====================================

            if last_display is not None:

                t_show_start = time.perf_counter()

                cv2.imshow(
                    WINDOW_NAME,
                    last_display
                )

                t_show_end = time.perf_counter()

            # =====================================
            # KEYBOARD
            # =====================================

            t_wait_start = time.perf_counter()

            key = cv2.waitKey(1) & 0xFF

            t_wait_end = time.perf_counter()

            if last_display is not None:

                imshow_ms = (
                    t_show_end - t_show_start
                ) * 1000

                waitkey_ms = (
                    t_wait_end - t_wait_start
                ) * 1000

                print(
                    f"[PROFILE] "
                    f"Imshow: {imshow_ms:.2f} ms | "
                    f"WaitKey: {waitkey_ms:.2f} ms"
                )

            if key == ord("q"):
                self.shared.running = False
                break

        monitor.close()

        cv2.destroyAllWindows()

    def stop(self):

        self.thread.join(timeout=5)


# =========================================================
# 11. START 3 THREADS
# =========================================================

camera = RTSPReader(
    RTSP_URL,
    shared
)

inference_worker = InferenceWorker(
    shared
)

draw_worker = DrawWorker(
    shared
)


# =========================================================
# 12. MAIN
# =========================================================

try:

    print("[INFO] Starting 3-thread pipeline...")

    # Thread 1: RTSP read
    camera.start()

    # Thread 2: YOLO inference
    inference_worker.start()

    # Thread 3: Draw and display
    draw_worker.start()

    # Main thread waits for draw thread
    draw_worker.thread.join()

except KeyboardInterrupt:

    print("[INFO] Keyboard interrupt")

finally:

    shared.running = False

    camera.stop()

    inference_worker.stop()

    draw_worker.stop()

    cv2.destroyAllWindows()

    print("[INFO] Application stopped")
