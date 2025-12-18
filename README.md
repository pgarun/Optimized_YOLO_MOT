# YOLOv8 Object Tracking Pipeline

This repository demonstrates different approaches to real-time object detection and multi-object tracking (MOT) using YOLOv8 and ByteTrack. The project includes implementations ranging from simple per-frame processing to optimized batch processing with TensorRT acceleration.

## 📋 Project Overview

The project explores two main implementation strategies:

### 1. **Baseline** (`baseline.py`)
- **Approach:** Sequential per-frame processing with YOLO tracking
- **Model:** YOLOv8L (PyTorch `.pt` format)
- **Processing:** Single frame at a time
- **Tracker:** YOLO's built-in ByteTrack via `model.track()`
- **Output:** `output.mp4`
- **Key Metrics:**
  - No batching overhead
  - Simple implementation
  - Slower due to per-frame GPU kernel launches

### 2. **Optimized** (`optimized.py`)
- **Approach:** Batch processing with TensorRT inference
- **Model:** YOLOv8L converted to TensorRT (`.engine` format)
- **Batch Size:** 64 frames per batch
- **Processing Pipeline:**
  1. Read 64 frames in parallel (I/O thread-friendly)
  2. Batch inference on GPU (TensorRT)
  3. Tracking with supervision's ByteTrack
  4. Output video generation
- **Components:**
  - `model.py`: YOLOv8 wrapper for batch inference
  - `track.py`: ByteTrack wrapper using supervision library
  - `vidio.py`: Batch I/O handler (read/write frames and annotations)
- **Output:** `64.mp4`
- **Key Metrics:**
  - Faster throughput vs baseline
  - Reduced per-frame kernel launch overhead
  - Better GPU utilization

## 🎯 Output Comparison

| Metric | Baseline | Optimized |
|--------|----------------------|-------------------|
| **Size** | 185 MB | 158 MB |
| **Batch Size** | 1 | 64 |
| **Model Format** | PyTorch (.pt) | TensorRT (.engine) |
| **Processing** | Per-frame | Batched |
| **Inference time** | 5.6ms | 1.9ms |
| **Inference Method** | model.track() | Batch inference + tracking |
| **Object Tracking** | YOLO ByteTrack | Supervision ByteTrack |

### Comparison

**Baseline:<br>**
![Baseline Output - 1:00 to 1:30](outputs/output_60to90.gif)

**Optimized:<br>**
![Optimized Output - 1:00 to 1:30](outputs/64_60to90.gif)

**Key Observations:**
- **Baseline:** Slower FPS (~130)
- **Optimized:** Higher FPS (~220), processes frames faster
- **Quality:** Both maintain consistent object tracking IDs
- **Detection:** Nearly identical detections; differences are minimal
- **Speed Gain:** Batch processing delivers ~2x throughput improvement.

## 📦 Installation

```bash
# Create conda environment
conda create -n objdet python=3.10

# Activate environment
conda activate objdet

# Install dependencies
pip install ultralytics opencv-python torch torchvision supervision tensorrt
```

## 🚀 Running the Pipelines

### Baseline (Simple Per-Frame)
```bash
python baseline.py
# Output: output.mp4
```

### Optimized (Batch + TensorRT)
```bash
# First convert model to TensorRT (one-time)
python export.py

# Then run optimized pipeline
python optimized.py
# Output: 64.mp4
```

## 📊 Model Formats

The repository includes YOLOv8L in multiple formats:

| Format | File | Size | Use Case |
|--------|------|------|----------|
| **PyTorch** | `yolov8l.pt` | 84 MB | Baseline, fine-tuning |
| **ONNX** | `yolov8l.onnx` | 167 MB | Cross-platform, CPU inference |
| **TensorRT** | `yolov8l.engine` | 87 MB | GPU-optimized |

### Converting Between Formats
For TensorRT `export.py` can be used.
```python
from ultralytics import YOLO

# Load and export to different formats
model = YOLO('yolov8l.pt')
model.export(format='onnx')    # ONNX export
model.export(format='engine')  # TensorRT export
```

## 🏗️ Architecture

### Core Components

**model.py** - Wrapper for batch detection
```python
class objdet(nn.Module):
    def forward(self, batch_frames):
        # Returns: List[List[x1, y1, x2, y2, score, class_id]]
        # One list per frame
```

**track.py** - ByteTrack wrapper (supervision)
```python
class Tracker:
    def update(self, detections_per_frame):
        # Input: List of detection lists (per frame)
        # Output: List of Detections objects with tracker_id
```

**vidio.py** - Batch I/O handler
```python
class IO:
    def read_frame():   # Read BATCH_SIZE frames
    def write_frame():  # Write annotated frames with FPS overlay
```

## 📈 Performance Characteristics

### Throughput (FPS)
- **Baseline:** 120 FPS
- **Optimized (Batch=64):** 230 FPS


### Latency
- **Per-frame (baseline):** Lower individual frame latency 5.6ms.
- **Batch=64:** Higher aggregate latency (64 frames delayed), but better throughput, 1.9ms.


## 📝 Notes

- All videos use YOLOv8L, so detection quality is identical
- Batch size can be tuned (32, 64, 128) based on GPU memory
- ByteTrack parameters can be adjusted for better tracking

## 📚 References

- [YOLOv8 Ultralytics](https://github.com/ultralytics/ultralytics)
- [ByteTrack Paper](https://arxiv.org/abs/2110.06864)
- [Supervision Library](https://github.com/roboflow/supervision)
- [TensorRT Optimization](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)

---