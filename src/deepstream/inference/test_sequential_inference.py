import numpy as np

from src.deepstream.roi.roi_manager import (
    ROIManager
)

from src.deepstream.roi.roi_scheduler import (
    ROIScheduler
)

from src.deepstream.inference.sequential_inference import (
    SequentialROIInference
)


class MockInferenceBackend:

    def infer(self, tensor):

        assert tensor.shape == (
            1, 3, 640, 640
        )

        assert tensor.dtype == np.float32

        # Simulate model output

        return [
            {
                "bbox": [200, 200, 400, 400],
                "confidence": 0.9,
                "class_id": 2
            }
        ]


manager = ROIManager()

scheduler = ROIScheduler()

config = manager.get_scheduler_config()

scheduler.update_config(
    source_id=config["source_id"],
    rois=config["rois"],
    source_fps=config["source_fps"]
)

executor = SequentialROIInference(
    roi_manager=manager,
    roi_scheduler=scheduler,
    inference_backend=MockInferenceBackend()
)

frame = np.zeros(
    (1080, 1920, 3),
    dtype=np.uint8
)

source_fps = config["source_fps"]

duration = 10

total_frames = int(
    source_fps * duration
)

total_inference_count = 0

for frame_number in range(total_frames):

    frame_time = (
        frame_number / source_fps
    )

    result = executor.process_frame(
        source_id=config["source_id"],
        frame=frame,
        frame_number=frame_number,
        frame_time=frame_time
    )

    total_inference_count += (
        result["inference_count"]
    )

    print(
        f"Frame={frame_number:03d} | "
        f"ROI={result['inferred_roi_ids']} | "
        f"Infer={result['inference_count']} | "
        f"Latency={result['total_latency_ms']:.2f} ms"
    )

print("\n===== STATISTICS =====")

for stat in scheduler.get_statistics():

    print(
        f"ROI={stat['roi_id']} | "
        f"Target FPS={stat['target_fps']} | "
        f"Actual FPS="
        f"{stat['inference_count'] / duration:.2f}"
    )

print(
    f"Total inference: {total_inference_count}"
)
