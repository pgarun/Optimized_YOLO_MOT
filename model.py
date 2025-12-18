import torch
import torch.nn as nn
from ultralytics import YOLO

class objdet(nn.Module):
    def __init__(self, model_path):
        super(objdet, self).__init__()
        self.model = YOLO(model_path, task='detect')
    
    def forward(self, x):
        with torch.no_grad():
            results = self.model.predict(
                x,
                conf=0.3, iou=0.5, max_det=100
            )
        
        det = []
        for result in results:
            frame_dets = []
            if result.boxes is not None:
                for i in range(len(result.boxes)):
                    box = result.boxes.xyxy[i].cpu().numpy()
                    x1, y1, x2, y2 = box
                    score = float(result.boxes.conf[i].cpu().numpy())
                    class_id = int(result.boxes.cls[i].cpu().numpy())
                    frame_dets.append([x1, y1, x2, y2, score, class_id])
            det.append(frame_dets)
        return det