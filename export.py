from ultralytics import YOLO

# Load a pre-trained YOLOv8 model
model = YOLO('yolov8l.pt')

# Export the model
model.export(
    format="engine",
    batch=64,
    device=0,
    half=True,
)