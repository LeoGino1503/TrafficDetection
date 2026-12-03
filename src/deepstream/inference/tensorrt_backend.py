import time
import math

from pathlib import Path
from threading import RLock

import numpy as np
import tensorrt as trt
import pycuda.driver as cuda


class TensorRTBackend:

    def __init__(
        self,
        engine_path="/app/models/yolo26n_dynamic_fp32.engine",
        input_width=640,
        input_height=640,
        gpu_id=0,
        conf_threshold=0.25
    ):

        self.engine_path = Path(engine_path)

        self.input_width = input_width
        self.input_height = input_height

        self.gpu_id = gpu_id
        self.conf_threshold = conf_threshold

        self.input_shape = (
            1,
            3,
            input_height,
            input_width
        )

        self.lock = RLock()

        self.closed = False

        self.logger = trt.Logger(
            trt.Logger.WARNING
        )

        self.runtime = None
        self.engine = None
        self.context = None
        self.cuda_context = None
        self.stream = None

        self.bindings = []
        self.buffers = {}

        self.input_index = None
        self.output_indices = []

        self.inference_count = 0

        self.last_metrics = {
            "h2d_ms": 0.0,
            "inference_ms": 0.0,
            "d2h_ms": 0.0,
            "total_ms": 0.0
        }

        self.initialize()

    # ========================================
    # INITIALIZE
    # ========================================

    def initialize(self):

        if not self.engine_path.exists():

            raise FileNotFoundError(
                f"Engine not found: {self.engine_path}"
            )

        print(
            f"[TensorRT] Loading {self.engine_path}",
            flush=True
        )

        cuda.init()

        device = cuda.Device(self.gpu_id)

        # Reuse GPU primary context.
        # Do not use pycuda.autoinit.

        self.cuda_context = (
            device.retain_primary_context()
        )

        self.cuda_context.push()

        try:

            print(
                f"[TensorRT] GPU: {device.name()}",
                flush=True
            )

            trt.init_libnvinfer_plugins(
                self.logger,
                ""
            )

            self.runtime = trt.Runtime(
                self.logger
            )

            engine_bytes = (
                self.engine_path.read_bytes()
            )

            self.engine = (
                self.runtime.deserialize_cuda_engine(
                    engine_bytes
                )
            )

            if self.engine is None:

                raise RuntimeError(
                    "Cannot deserialize TensorRT engine"
                )

            if self.engine.has_implicit_batch_dimension:

                raise RuntimeError(
                    "Explicit batch engine required"
                )

            if self.engine.num_optimization_profiles != 1:

                raise RuntimeError(
                    "This backend expects one optimization profile"
                )

            self.context = (
                self.engine.create_execution_context()
            )

            if self.context is None:

                raise RuntimeError(
                    "Cannot create execution context"
                )

            self.stream = cuda.Stream()

            self.configure_bindings()

            self.allocate_buffers()

            print(
                "[TensorRT] Initialization completed",
                flush=True
            )

        except Exception:

            self.release_resources()

            self.closed = True

            raise

        finally:

            self.cuda_context.pop()

            if self.closed:

                self.cuda_context.detach()
                self.cuda_context = None

    # ========================================
    # CONFIGURE BINDINGS
    # ========================================

    def configure_bindings(self):

        input_indices = []

        for index in range(
            self.engine.num_bindings
        ):

            if self.engine.binding_is_input(index):

                input_indices.append(index)

            else:

                self.output_indices.append(index)

        if len(input_indices) != 1:

            raise RuntimeError(
                "Expected exactly one model input"
            )

        self.input_index = input_indices[0]

        if len(self.output_indices) != 1:

            raise RuntimeError(
                "Expected exactly one detection output"
            )

        original_shape = tuple(
            self.engine.get_binding_shape(
                self.input_index
            )
        )

        # Dynamic input shape

        if -1 in original_shape:

            success = self.context.set_binding_shape(
                self.input_index,
                self.input_shape
            )

            if not success:

                raise RuntimeError(
                    f"Cannot set input shape: "
                    f"{self.input_shape}"
                )

        elif original_shape != self.input_shape:

            raise RuntimeError(
                f"Engine input={original_shape}, "
                f"requested={self.input_shape}"
            )

        if not self.context.all_binding_shapes_specified:

            raise RuntimeError(
                "Binding shapes are incomplete"
            )

        print(
            f"[TensorRT] Input shape: "
            f"{self.input_shape}",
            flush=True
        )

    # ========================================
    # ALLOCATE REUSABLE BUFFERS
    # ========================================

    def allocate_buffers(self):

        self.bindings = [
            0
        ] * self.engine.num_bindings

        for index in range(
            self.engine.num_bindings
        ):

            name = self.engine.get_binding_name(
                index
            )

            shape = tuple(
                self.context.get_binding_shape(
                    index
                )
            )

            if any(dim <= 0 for dim in shape):

                raise RuntimeError(
                    f"Unresolved binding shape: "
                    f"{name}={shape}"
                )

            if self.engine.get_binding_format(index) != (
                trt.TensorFormat.LINEAR
            ):

                raise RuntimeError(
                    f"Unsupported binding format: {name}"
                )

            dtype = np.dtype(
                trt.nptype(
                    self.engine.get_binding_dtype(
                        index
                    )
                )
            )

            size = math.prod(shape)

            # Pinned CPU memory
            host_buffer = cuda.pagelocked_empty(
                size,
                dtype
            )

            # Reusable GPU memory
            device_buffer = cuda.mem_alloc(
                host_buffer.nbytes
            )

            self.buffers[index] = {
                "name": name,
                "shape": shape,
                "dtype": dtype,
                "host": host_buffer,
                "device": device_buffer
            }

            self.bindings[index] = int(
                device_buffer
            )

            print(
                f"[TensorRT] Binding: {name} | "
                f"Shape={shape} | "
                f"Dtype={dtype} | "
                f"Memory={host_buffer.nbytes / 1024:.2f} KB",
                flush=True
            )

        # Reusable CUDA timing events

        self.event_start = cuda.Event()
        self.event_h2d = cuda.Event()
        self.event_infer = cuda.Event()
        self.event_d2h = cuda.Event()

    # ========================================
    # YOLO26 POSTPROCESSING
    # ========================================

    def postprocess(self, output):

        output = np.asarray(output)

        # Expected YOLO26 end-to-end output:
        #
        # [1, N, 6]
        #
        # x1, y1, x2, y2, confidence, class_id

        if output.ndim == 3:

            if output.shape[0] != 1:

                raise RuntimeError(
                    f"Unexpected batch: {output.shape}"
                )

            output = output[0]

        if output.ndim != 2 or output.shape[-1] != 6:

            raise RuntimeError(
                f"Unsupported YOLO output shape: "
                f"{output.shape}. "
                "Expected [1, N, 6] or [N, 6]."
            )

        valid_mask = (
            np.isfinite(output).all(axis=1)
            & (output[:, 4] >= self.conf_threshold)
        )

        output = output[valid_mask]

        detections = []

        for row in output:

            x1, y1, x2, y2, conf, class_id = (
                map(float, row)
            )

            if class_id < 0 or not class_id.is_integer():
                continue

            x1 = np.clip(
                x1, 0, self.input_width
            )

            x2 = np.clip(
                x2, 0, self.input_width
            )

            y1 = np.clip(
                y1, 0, self.input_height
            )

            y2 = np.clip(
                y2, 0, self.input_height
            )

            if x2 <= x1 or y2 <= y1:
                continue

            detections.append({
                "bbox": [
                    float(x1),
                    float(y1),
                    float(x2),
                    float(y2)
                ],
                "confidence": conf,
                "class_id": int(class_id)
            })

        return detections

    # ========================================
    # INFERENCE
    # ========================================

    def infer(self, tensor):

        start_time = time.perf_counter()

        with self.lock:

            if self.closed:

                raise RuntimeError(
                    "TensorRT backend is closed"
                )

            if tuple(tensor.shape) != self.input_shape:

                raise ValueError(
                    f"Invalid tensor shape: "
                    f"{tensor.shape}. "
                    f"Expected {self.input_shape}"
                )

            self.cuda_context.push()

            try:

                input_buffer = self.buffers[
                    self.input_index
                ]

                tensor = np.ascontiguousarray(
                    tensor,
                    dtype=input_buffer["dtype"]
                )

                # Copy tensor into reusable pinned memory

                np.copyto(
                    input_buffer["host"],
                    tensor.ravel()
                )

                self.event_start.record(
                    self.stream
                )

                # -------------------------------
                # Host -> Device
                # -------------------------------

                cuda.memcpy_htod_async(
                    input_buffer["device"],
                    input_buffer["host"],
                    self.stream
                )

                self.event_h2d.record(
                    self.stream
                )

                # -------------------------------
                # TensorRT execution
                # -------------------------------

                success = (
                    self.context.execute_async_v2(
                        bindings=self.bindings,
                        stream_handle=self.stream.handle
                    )
                )

                if not success:

                    raise RuntimeError(
                        "TensorRT execution failed"
                    )

                self.event_infer.record(
                    self.stream
                )

                # -------------------------------
                # Device -> Host
                # -------------------------------

                for index in self.output_indices:

                    output_buffer = (
                        self.buffers[index]
                    )

                    cuda.memcpy_dtoh_async(
                        output_buffer["host"],
                        output_buffer["device"],
                        self.stream
                    )

                self.event_d2h.record(
                    self.stream
                )

                # Wait for current ROI inference

                self.stream.synchronize()

                # -------------------------------
                # CUDA latency measurement
                # -------------------------------

                h2d_ms = self.event_start.time_till(
                    self.event_h2d
                )

                inference_ms = self.event_h2d.time_till(
                    self.event_infer
                )

                d2h_ms = self.event_infer.time_till(
                    self.event_d2h
                )

                output_index = self.output_indices[0]

                output_buffer = (
                    self.buffers[output_index]
                )

                output = output_buffer["host"].reshape(
                    output_buffer["shape"]
                )

                detections = self.postprocess(
                    output
                )

                total_ms = (
                    time.perf_counter() - start_time
                ) * 1000

                self.inference_count += 1

                self.last_metrics = {
                    "h2d_ms": h2d_ms,
                    "inference_ms": inference_ms,
                    "d2h_ms": d2h_ms,
                    "total_ms": total_ms
                }

                return detections

            finally:

                # Ensure the CUDA context stack is
                # balanced for the current thread.

                self.cuda_context.pop()

    # ========================================
    # WARMUP
    # ========================================

    def warmup(self, iterations=10):

        print(
            f"[TensorRT] Warmup {iterations} iterations",
            flush=True
        )

        dummy = np.zeros(
            self.input_shape,
            dtype=np.float32
        )

        for _ in range(iterations):

            self.infer(dummy)

        self.inference_count = 0

        print(
            "[TensorRT] Warmup completed",
            flush=True
        )

    # ========================================
    # METRICS
    # ========================================

    def get_metrics(self):

        with self.lock:

            return dict(
                self.last_metrics
            )

    # ========================================
    # RELEASE RESOURCES
    # ========================================

    def release_resources(self):

        if self.stream is not None:

            self.stream.synchronize()

        for buffer in self.buffers.values():

            device = buffer.get("device")

            if device is not None:

                device.free()

        self.buffers.clear()
        self.bindings.clear()

        self.event_start = None
        self.event_h2d = None
        self.event_infer = None
        self.event_d2h = None

        self.stream = None
        self.context = None
        self.engine = None
        self.runtime = None

    def close(self):

        with self.lock:

            if self.closed:
                return

            self.cuda_context.push()

            try:

                self.release_resources()

                self.closed = True

            finally:

                self.cuda_context.pop()

                self.cuda_context.detach()

                self.cuda_context = None

            print(
                "[TensorRT] Resources released",
                flush=True
            )

    def __enter__(self):

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback
    ):

        self.close()
