from ultralytics import YOLO
import cv2
import time
# Load pre-trained YOLOv8 model
model = YOLO('yolov8l.pt')

# Load test video
cap = cv2.VideoCapture("test.mp4")

# Get video properties
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

# Video writer
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(
    "output.mp4",
    fourcc,
    fps,
    (width, height)
)

while cap.isOpened():
    start_time = time.time()
    # Read frame
    ret, frame = cap.read()
    if not ret:
        break

    # Tracking
    result = model.track(
        frame,
        persist=True,
        conf=0.3, iou=0.5, max_det=1000,
        tracker="bytetrack.yaml"
        )
    # FPS calculation
    fps = 1/ (time.time() - start_time)
    # Annotate frame
    annotated_frame = result[0].plot()
    # Add FPS
    cv2.putText(
        annotated_frame,
        f"FPS: {fps:.2f}",
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 0),
        2
    )
    # Write annotated frame to output video
    out.write(annotated_frame)
    
cap.release()
out.release()