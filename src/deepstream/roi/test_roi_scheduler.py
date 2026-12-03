from src.deepstream.roi.roi_manager import ROIManager
from src.deepstream.roi.roi_scheduler import ROIScheduler


manager = ROIManager()

scheduler = ROIScheduler()

config = manager.get_scheduler_config()

scheduler.update_config(
    source_id=config["source_id"],
    rois=config["rois"],
    source_fps=config["source_fps"]
)

SOURCE_ID = config["source_id"]

SOURCE_FPS = config["source_fps"]

DURATION = 10

TOTAL_FRAMES = int(
    SOURCE_FPS * DURATION
)

print("\n===== START TEST =====\n")

for frame_number in range(TOTAL_FRAMES):

    frame_time = (
        frame_number / SOURCE_FPS
    )

    due_rois = scheduler.get_due_rois(
        source_id=SOURCE_ID,
        frame_number=frame_number,
        frame_time=frame_time
    )

    roi_ids = [
        roi["roi_id"]
        for roi in due_rois
    ]

    print(
        f"Frame={frame_number:03d} | "
        f"Time={frame_time:.2f}s | "
        f"Infer={roi_ids}"
    )

    for roi in due_rois:

        # Simulate successful inference

        scheduler.mark_inferred(
            source_id=SOURCE_ID,
            roi_id=roi["roi_id"],
            frame_number=frame_number,
            frame_time=frame_time
        )

print("\n===== STATISTICS =====\n")

for stat in scheduler.get_statistics():

    actual_fps = (
        stat["inference_count"]
        / DURATION
    )

    print(
        f"ROI={stat['roi_id']} | "
        f"Target FPS={stat['target_fps']:.2f} | "
        f"Actual FPS={actual_fps:.2f} | "
        f"Count={stat['inference_count']}"
    )

