from pathlib import Path
from configparser import ConfigParser

MAX_ROI_SLOTS = 4

DUMMY_ROI = (0, 0, 64, 64)

PREPROCESS_CONFIG = Path(
    "/app/configs/config_preprocess.txt"
)

INFERENCE_CONFIG = Path(
    "/app/configs/config_infer_primary_yolo26.txt"
)


def read_config(path):

    config = ConfigParser(interpolation=None)

    if not config.read(path):
        raise FileNotFoundError(path)

    return config


def write_config(config, path):

    temp_path = path.with_suffix(".tmp")

    with temp_path.open("w") as file:
        config.write(file, space_around_delimiters=False)

    temp_path.replace(path)


def generate_configs(
    roi_manager,
    frame_width=1920,
    frame_height=1080
):

    # rectangles = roi_manager.get_rectangles(
    #     frame_width,
    #     frame_height
    # )

    # # Full-frame inference when no ROI exists
    # if not rectangles:

    #     rectangles = [
    #         (0, 0, frame_width, frame_height)
    #     ]

    rectangles = build_roi_slots(
        roi_manager,
        frame_width,
        frame_height
    )

    batch_size = MAX_ROI_SLOTS

    if batch_size > 4:
        raise ValueError(
            "TensorRT Engine supports maximum batch 4"
        )

    preprocess = read_config(PREPROCESS_CONFIG)
    inference = read_config(INFERENCE_CONFIG)

    roi_params = ";".join(
        str(value)
        for rectangle in rectangles
        for value in rectangle
    )

    # nvdspreprocess
    preprocess["property"]["network-input-shape"] = (
        f"{batch_size};3;640;640"
    )

    preprocess["property"]["processing-width"] = "640"
    preprocess["property"]["processing-height"] = "640"

    preprocess["group-0"]["process-on-roi"] = "1"
    preprocess["group-0"]["roi-params-src-0"] = roi_params
    preprocess["group-0"]["draw-roi"] = "0"

    # nvinfer
    inference["property"]["batch-size"] = str(batch_size)

    inference["property"]["input-tensor-from-meta"] = "1"

    inference["property"]["infer-dims"] = "3;640;640"

    write_config(preprocess, PREPROCESS_CONFIG)
    write_config(inference, INFERENCE_CONFIG)

    print(
        f"[ROI] Active inference regions: {batch_size}",
        flush=True
    )

    print(
        f"[ROI] Rectangles: {rectangles}",
        flush=True
    )

    return batch_size

def build_roi_slots(
    roi_manager,
    frame_width=1920,
    frame_height=1080
):

    rectangles = roi_manager.get_rectangles(
        frame_width,
        frame_height
    )

    if len(rectangles) > MAX_ROI_SLOTS:
        raise ValueError(
            f"Maximum {MAX_ROI_SLOTS} ROI zones"
        )

    if not rectangles:
        rectangles = [
            (0, 0, frame_width, frame_height)
        ]

    slots = list(rectangles)

    while len(slots) < MAX_ROI_SLOTS:
        slots.append(DUMMY_ROI)

    return slots