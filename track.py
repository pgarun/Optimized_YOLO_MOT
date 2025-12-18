from supervision import ByteTrack, Detections
import numpy as np

class Tracker():
    def __init__(self):
        self.tracker = ByteTrack()
    
    def update(self, detections):
        tracked_per_frame = []
        
        for frame_dets in detections:
            if not frame_dets or len(frame_dets) == 0:
                tracked_per_frame.append(None)
                continue
            
            detections_array = np.array(frame_dets)
            xyxy = detections_array[:, :4]
            confidence = detections_array[:, 4]
            class_id = detections_array[:, 5].astype(int)
            
            # Create supervision Detections object
            sv_detections = Detections(
                xyxy=xyxy,
                confidence=confidence,
                class_id=class_id
            )
            
            # Update tracker and get tracked detections
            tracked_detections = self.tracker.update_with_detections(sv_detections)
            tracked_per_frame.append(tracked_detections)
        
        return tracked_per_frame