from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

from ultralytics import YOLO


def main():
    parser = ArgumentParser(description="Export YOLO26n to ONNX.")
    parser.add_argument("--data", type=Path, help="Dataset YAML or coco8.yaml for INT8 calibration.")
    args = parser.parse_args()

    calibration_data = None
    if args.data is not None:
        if args.data.is_file():
            calibration_data = str(args.data.resolve())
        elif args.data == Path("coco8.yaml"):
            calibration_data = "coco8.yaml"
        else:
            parser.error(f"Dataset YAML not found: {args.data}. Use a local YAML file or --data coco8.yaml.")

    weights = Path("yolo26n.pt")
    model = YOLO(str(weights))
    export_options = {"format": "onnx", "nms": False, "agnostic_nms": True}

    if calibration_data is None:
        model.export(**export_options)
    else:
        # Ultralytics deletes its intermediate FP32 export after quantizing.
        with TemporaryDirectory(dir=weights.parent) as work_dir:
            temp_weights = Path(work_dir) / weights.name
            copy2(model.ckpt_path, temp_weights)
            int8_path = Path(
                YOLO(str(temp_weights)).export(
                    **export_options, quantize=8, data=calibration_data
                )
            )
            output_path = int8_path.replace(weights.parent / int8_path.name)
        print(f"INT8 model saved to {output_path}")

    Path("labels.txt").write_text("\n".join(model.names.values()), encoding="utf-8")


if __name__ == "__main__":
    main()
