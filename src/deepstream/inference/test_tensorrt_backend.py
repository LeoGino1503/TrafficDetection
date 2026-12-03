import time

import numpy as np

from src.deepstream.inference.tensorrt_backend import (
    TensorRTBackend
)


def main():

    backend = TensorRTBackend(
        engine_path=(
            "/app/models/yolo26n_dynamic_fp32.engine"
        ),
        input_width=640,
        input_height=640,
        gpu_id=0,
        conf_threshold=0.25
    )

    try:

        backend.warmup(
            iterations=10
        )

        tensor = np.random.random(
            (1, 3, 640, 640)
        ).astype(np.float32)

        iterations = 100

        inference_times = []
        total_times = []

        start_time = time.perf_counter()

        for index in range(iterations):

            detections = backend.infer(
                tensor
            )

            metrics = backend.get_metrics()

            inference_times.append(
                metrics["inference_ms"]
            )

            total_times.append(
                metrics["total_ms"]
            )

            print(
                f"Iteration={index:03d} | "
                f"H2D={metrics['h2d_ms']:.2f} ms | "
                f"Infer={metrics['inference_ms']:.2f} ms | "
                f"D2H={metrics['d2h_ms']:.2f} ms | "
                f"Total={metrics['total_ms']:.2f} ms | "
                f"Objects={len(detections)}"
            )

        elapsed = (
            time.perf_counter() - start_time
        )

        print("\n===== BENCHMARK =====")

        print(
            f"Iterations: {iterations}"
        )

        print(
            f"Average GPU inference: "
            f"{np.mean(inference_times):.2f} ms"
        )

        print(
            f"Average backend latency: "
            f"{np.mean(total_times):.2f} ms"
        )

        print(
            f"P95 latency: "
            f"{np.percentile(total_times, 95):.2f} ms"
        )

        print(
            f"Backend FPS: "
            f"{1000 / np.mean(total_times):.2f}"
        )

        print(
            f"Loop throughput: "
            f"{iterations / elapsed:.2f} FPS"
        )

    finally:

        backend.close()


if __name__ == "__main__":

    main()
