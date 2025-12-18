import cv2

class IO():
    def __init__(self, video_path, output_path, BATCH_SIZE=32):
        # Load video
        self.cap = cv2.VideoCapture(video_path)

        # Get video properties
        self.width  = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)

        # Video writer
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.out = cv2.VideoWriter(
            output_path,
            fourcc,
            self.fps,
            (self.width, self.height)
        )

        self.BATCH_SIZE = BATCH_SIZE
    
    def read_frame(self):
        frames = []
        for _ in range(self.BATCH_SIZE):
            ret, frame = self.cap.read()
            if not ret:
                return None
            frames.append(frame)
        return frames
    
    def write_frame(self, frames, tracked_object, fps):
        for frame, tracks in zip(frames, tracked_object):
            # Draw all tracked objects for this frame
            if tracks is not None and hasattr(tracks, 'xyxy'):
                for i, box in enumerate(tracks.xyxy):
                    x1, y1, x2, y2 = map(int, box)
                    
                    # Get tracker ID if available
                    track_id = tracks.tracker_id[i] if tracks.tracker_id is not None else -1
                    
                    # Get confidence if available
                    conf = tracks.confidence[i] if tracks.confidence is not None else 0.0

                    # bounding box
                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

                    # label
                    cv2.putText(
                        frame,
                        f"ID {int(track_id)}",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )
            
            # Add FPS overlay
            cv2.putText(
                frame,
                f"FPS: {fps:.2f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )
            
            # Write frame to output video
            self.out.write(frame)