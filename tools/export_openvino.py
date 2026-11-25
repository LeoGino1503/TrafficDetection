from ultralytics import YOLO

model = YOLO("models/yolo26n.pt")

model.export(
    format="openvino",
    imgsz=320,
    half=False
)