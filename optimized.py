from ultralytics import YOLO
import time


from model import objdet
from track import Tracker
from vidio import IO

BATCH_SIZE = 64

yolo = objdet('yolov8l.engine')
tracker = Tracker()
io = IO("test.mp4", "64.mp4", BATCH_SIZE)

while io.cap.isOpened():
    start_time = time.time()

    # Read frames in batches
    frames = io.read_frame()
    if frames is None:
        break
    # Get the detections
    dets = yolo(frames)
    # Track across detections
    tracked_objects = tracker.update(dets)

    # Calculate FPS
    fps = len(frames) / (time.time() - start_time)
    # Write annotated frames to output video
    io.write_frame(frames, tracked_objects, fps)

io.cap.release()
io.out.release()