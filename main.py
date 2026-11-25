import os
import cv2
import time
import threading
import numpy as np
import openvino as ov

from pathlib import Path
from dotenv import load_dotenv


# =========================================================
# 1. CONFIGURATION
# =========================================================

load_dotenv()

# Model configuration
MODEL_FOLDER = Path(os.getenv("MODEL_FOLDER", "models"))
MODEL_FORMAT = os.getenv("MODEL_FORMAT", "onnx").strip().lower()
MODEL_NAME = os.getenv("MODEL_NAME", "yolo26n.onnx")

MODEL = MODEL_FOLDER / MODEL_NAME

# RTSP
RTSP_URL = os.getenv("RTSP_URL")

if not RTSP_URL:
    raise ValueError("RTSP_URL is not configured in .env")

# Validate model format
if MODEL_FORMAT not in ("onnx", "openvino"):
    raise ValueError(
        "MODEL_FORMAT must be 'onnx' or 'openvino'"
    )

# Validate model extension
if MODEL_FORMAT == "onnx" and MODEL.suffix.lower() != ".onnx":
    raise ValueError(
        f"MODEL_FORMAT=onnx requires .onnx file: {MODEL}"
    )

if MODEL_FORMAT == "openvino" and MODEL.suffix.lower() != ".xml":
    raise ValueError(
        f"MODEL_FORMAT=openvino requires .xml file: {MODEL}"
    )

if not MODEL.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL.resolve()}"
    )

# Display
SCREEN_WIDTH = int(os.getenv("SCREEN_WIDTH", "1920"))
SCREEN_HEIGHT = int(os.getenv("SCREEN_HEIGHT", "1080"))

# Detection
IMGSZ = int(os.getenv("IMGSZ", "640"))
CONF = float(os.getenv("CONF", "0.5"))
IOU = float(os.getenv("IOU", "0.45"))

# CPU configuration
CPU_THREADS = int(os.getenv("CPU_THREADS", "4"))

# RTSP
RECONNECT_DELAY = 2

WINDOW_NAME = f"YOLO26 - {MODEL_FORMAT.upper()} RTSP"

# =========================================================
# 2. RTSP CONFIGURATION
# =========================================================

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
    "rtsp_transport;tcp"
)


# =========================================================
# 3. LOAD MODEL WITH OPENVINO
# =========================================================

print("[INFO] Initializing OpenVINO...")

core = ov.Core()

print("[INFO] Available devices:", core.available_devices)

if "CPU" not in core.available_devices:
    raise RuntimeError("OpenVINO CPU device is unavailable")

print(f"[INFO] Model format: {MODEL_FORMAT.upper()}")
print(f"[INFO] Loading model: {MODEL.resolve()}")

# OpenVINO can read both ONNX and OpenVINO XML
ov_model = core.read_model(str(MODEL))

# Check input
model_input = ov_model.input(0)
partial_shape = model_input.partial_shape

if len(partial_shape) != 4:
    raise RuntimeError(
        f"Unsupported input shape: {partial_shape}. "
        "Expected NCHW format."
    )

# Fix dynamic input shape
if partial_shape.is_dynamic:

    print("[INFO] Dynamic input detected. Reshaping model...")

    ov_model.reshape({
        model_input: [1, 3, IMGSZ, IMGSZ]
    })

# Get final model input shape
input_shape = list(ov_model.input(0).shape)

if len(input_shape) != 4:
    raise RuntimeError(
        f"Unsupported input shape: {input_shape}"
    )

MODEL_BATCH = int(input_shape[0])
MODEL_CHANNELS = int(input_shape[1])
MODEL_HEIGHT = int(input_shape[2])
MODEL_WIDTH = int(input_shape[3])

if MODEL_BATCH != 1 or MODEL_CHANNELS != 3:
    raise RuntimeError(
        f"Expected input [1, 3, H, W], got {input_shape}"
    )

print("[INFO] Model input shape:", input_shape)

# CPU configuration
ov_config = {
    "INFERENCE_NUM_THREADS": CPU_THREADS,
    "PERFORMANCE_HINT": "LATENCY",
    "NUM_STREAMS": "1"
}

print("[INFO] Compiling model for CPU...")

compiled_model = core.compile_model(
    ov_model,
    "CPU",
    ov_config
)

input_layer = compiled_model.input(0)
output_layers = compiled_model.outputs

print("[INFO] Compiled input shape:", input_layer.shape)

print("[INFO] Model output shapes:")

for output in output_layers:
    print("   ", output.shape)

print("[INFO] Model loaded successfully!")
print("[INFO] Model format:", MODEL_FORMAT.upper())
print("[INFO] Input size:", MODEL_WIDTH, "x", MODEL_HEIGHT)
print("[INFO] CPU threads:", CPU_THREADS)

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
# 7. RTSP CAMERA THREAD
# =========================================================

class RTSPCamera:

    def __init__(self, url):

        self.url = url

        self.cap = None

        self.frame = None

        self.lock = threading.Lock()

        self.running = True

        self.connected = False

        self.frame_id = 0

        self.thread = threading.Thread(
            target=self._reader,
            daemon=True
        )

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

        print("[RTSP] Connected successfully")

        return cap

    def _reader(self):

        while self.running:

            try:

                if self.cap is None or not self.cap.isOpened():

                    self.connected = False

                    if self.cap is not None:
                        self.cap.release()

                    self.cap = self._connect()

                    if self.cap is None:

                        time.sleep(RECONNECT_DELAY)

                        continue

                    self.connected = True

                ret, frame = self.cap.read()

                if ret and frame is not None:

                    with self.lock:

                        self.frame = frame

                        self.frame_id += 1

                else:

                    print("[RTSP] Frame read failed")

                    self.connected = False

                    self.cap.release()

                    self.cap = None

                    time.sleep(RECONNECT_DELAY)

            except Exception as e:

                print("[RTSP ERROR]", e)

                self.connected = False

                if self.cap is not None:

                    self.cap.release()

                    self.cap = None

                time.sleep(RECONNECT_DELAY)

        if self.cap is not None:

            self.cap.release()

            self.cap = None

    def get_frame(self):

        with self.lock:

            if self.frame is None:
                return None, self.frame_id

            return self.frame.copy(), self.frame_id

    def stop(self):

        self.running = False

        self.thread.join(timeout=12)


# =========================================================
# 8. DISPLAY RESIZE
# =========================================================

def resize_to_screen(frame):

    h, w = frame.shape[:2]

    scale = min(
        SCREEN_WIDTH / w,
        SCREEN_HEIGHT / h
    )

    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(
        frame,
        (new_w, new_h),
        interpolation=cv2.INTER_LANCZOS4
    )

    canvas = np.zeros(
        (SCREEN_HEIGHT, SCREEN_WIDTH, 3),
        dtype=np.uint8
    )

    x = (SCREEN_WIDTH - new_w) // 2
    y = (SCREEN_HEIGHT - new_h) // 2

    canvas[
        y:y + new_h,
        x:x + new_w
    ] = resized

    return canvas


# =========================================================
# 9. START CAMERA
# =========================================================

camera = RTSPCamera(RTSP_URL)


# =========================================================
# 10. FULLSCREEN WINDOW
# =========================================================

cv2.namedWindow(
    WINDOW_NAME,
    cv2.WINDOW_NORMAL
)

cv2.setWindowProperty(
    WINDOW_NAME,
    cv2.WND_PROP_FULLSCREEN,
    cv2.WINDOW_FULLSCREEN
)


# =========================================================
# 11. MAIN LOOP
# =========================================================

last_frame_id = -1

last_display = None

fps_start = time.time()

fps_count = 0

display_fps = 0.0

inference_ms = 0.0

try:

    print("[INFO] Starting OpenVINO RTSP detection...")

    while True:

        frame, frame_id = camera.get_frame()

        if frame is not None and frame_id != last_frame_id:

            last_frame_id = frame_id

            # Resize camera frame before inference
            # infer_frame = cv2.resize(
            #     frame,
            #     (640, 480),
            #     interpolation=cv2.INTER_LINEAR
            # )
            infer_frame = frame.copy()

            # Preprocessing
            input_tensor, ratio, pad_x, pad_y = preprocess(
                infer_frame
            )

            # OpenVINO inference
            start_infer = time.perf_counter()

            outputs = compiled_model(
                {input_layer: input_tensor}
            )

            inference_ms = (
                time.perf_counter() - start_infer
            ) * 1000

            # Get output
            output_data = outputs[output_layers[0]]

            # Postprocessing
            detections = postprocess(
                output_data,
                infer_frame.shape,
                ratio,
                pad_x,
                pad_y
            )

            # Draw bounding boxes
            # annotated_frame = draw_detections(
            #     infer_frame.copy(),
            #     detections
            # )
            annotated_frame = draw_detections(
                frame.copy(),
                detections
            )

            # Fullscreen
            display_frame = resize_to_screen(
                annotated_frame
            )

            # FPS
            fps_count += 1

            elapsed = time.time() - fps_start

            if elapsed >= 1:

                display_fps = fps_count / elapsed

                fps_count = 0

                fps_start = time.time()

            # Show FPS
            cv2.putText(
                display_frame,
                f"OpenVINO FPS: {display_fps:.1f}",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            # Show inference time
            cv2.putText(
                display_frame,
                f"Inference: {inference_ms:.1f} ms",
                (30, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

            # RTSP status
            status = (
                "CONNECTED"
                if camera.connected
                else "RECONNECTING"
            )

            status_color = (
                (0, 255, 0)
                if camera.connected
                else (0, 0, 255)
            )

            cv2.putText(
                display_frame,
                f"RTSP: {status}",
                (30, 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                status_color,
                2
            )

            last_display = display_frame

        # Display latest frame
        if last_display is not None:

            cv2.imshow(
                WINDOW_NAME,
                last_display
            )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):

            break

        elif key == ord("f"):

            current = cv2.getWindowProperty(
                WINDOW_NAME,
                cv2.WND_PROP_FULLSCREEN
            )

            if current == cv2.WINDOW_FULLSCREEN:

                cv2.setWindowProperty(
                    WINDOW_NAME,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_NORMAL
                )

            else:

                cv2.setWindowProperty(
                    WINDOW_NAME,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN
                )


except KeyboardInterrupt:

    print("[INFO] Stopping application...")


finally:

    camera.stop()

    cv2.destroyAllWindows()

    print("[INFO] Application stopped")