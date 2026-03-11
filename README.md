# YOLOv8 Real-Time Object Detection with TensorRT on Jetson

A real-time object detection system built in **C++**, running **YOLOv8** accelerated by **NVIDIA TensorRT** on a Jetson Orin Nano. The system processes a live IP camera stream and achieves **~30 FPS** — a 5–6× speedup over equivalent Python/CPU implementations.

---

## Performance

| Environment | FPS |
|---|---|
| Python (CPU) | 5–6 fps |
| **C++ + TensorRT (GPU)** | **~30 fps** |

### Per-frame breakdown

| Processing Stage | Execution Time (ms) |
|---|---|
| Pre-processing (Resize + HWC→NCHW) | 2.5 |
| TensorRT Inference (GPU) | 8.2 |
| Post-processing (NMS) | 1.1 |

> **Note:** The main bottleneck is OpenCV's display rendering to the LCD screen, not the inference itself.

---

## How It Works

### Architecture
The system runs on a **multi-threaded** pipeline to keep video capture smooth and decoupled from inference:

- **Capture Thread** — Receives frames from the IP camera URL and stores them in a shared buffer
- **Processing Thread** — Grabs the latest frame, pre-processes it, runs GPU inference, and renders results

### YOLOv8 Inference
The **YOLOv8n** (nano) model is used — the most efficient variant for embedded devices. It produces an output matrix of shape `84 × 8400`, representing bounding box coordinates and class scores for up to 8400 candidate detections in a single forward pass.

### HWC → NCHW Conversion
OpenCV stores images in **HWC** (Height × Width × Channel) format, but TensorRT requires **NCHW** (Batch × Channel × Height × Width) for efficient parallel processing. The pre-processing step handles this conversion:

### NMS (Non-Maximum Suppression)
To remove duplicate detections of the same object, **IoU-based NMS** is applied after inference, filtering overlapping bounding boxes by confidence threshold:
---

## Build & Run

### Requirements

- **OS:** Linux (tested on Jetson Orin Nano)
- **Hardware:** NVIDIA Jetson Orin Nano (or any CUDA-capable device)
- **Software:** OpenCV 4.x, TensorRT, CUDA 12.x

### Step 1 — Export YOLOv8 to ONNX

```bash
yolo export model=yolov8n.pt format=onnx imgsz=640
```

### Step 2 — Convert ONNX to TensorRT Engine (FP16)

```bash
/usr/src/tensorrt/bin/trtexec --onnx=yolov8n.onnx --saveEngine=yolov8n.engine --fp16
```

### Step 3 — Build the C++ Project

```bash
mkdir build
cp yolov8n.engine build/
cd build
cmake ..
make
```

### Step 4 — Run

```bash
./yolo_in_c
```

> By default, the app connects to an IP camera stream. To use a local `.mp4` file instead, swap the commented lines in `main.cpp`.

---

## References

- NVIDIA Corporation, *TensorRT Developer Guide*, 2024
- OpenCV Team, [OpenCV Documentation](https://docs.opencv.org/)
- Ultralytics, *YOLOv8 Architecture*, 2023
