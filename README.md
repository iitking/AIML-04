# 🚗 Autonomous Driving Perception Stack

A production-grade, real-time vision pipeline for autonomous vehicles that detects lanes, vehicles, and pedestrians, tracks them across frames, estimates metric distances, and integrates with the CARLA driving simulator through ROS 2.

Built with YOLOv8 fine-tuned on the **KITTI Vision Benchmark**, ByteTrack multi-object tracking, classical + deep learning lane detection, MiDaS monocular depth estimation, and TensorRT-optimized inference.

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF?style=flat-square&logo=yolo&logoColor=black)](https://docs.ultralytics.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![TensorRT](https://img.shields.io/badge/TensorRT-FP16-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://developer.nvidia.com/tensorrt)
[![ROS 2](https://img.shields.io/badge/ROS_2-Humble-22314E?style=flat-square&logo=ros&logoColor=white)](https://docs.ros.org/)
[![CARLA](https://img.shields.io/badge/CARLA-0.9.x-1A1A2E?style=flat-square)](https://carla.org/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue?style=flat-square)](LICENSE)

---

## Architecture

```
                        Camera Stream (CARLA / Dashcam Video)
                                    │
                                    ▼
                    ┌───────────────────────────────┐
                    │   Perception Pipeline Engine   │
                    └───┬───────┬───────┬───────┬───┘
                        │       │       │       │
                        ▼       ▼       ▼       ▼
                    ┌───────┐ ┌─────┐ ┌─────┐ ┌───────┐
                    │ YOLO  │ │Lane │ │MiDaS│ │  BEV  │
                    │Detect │ │ Det │ │Depth│ │ Radar │
                    └───┬───┘ └──┬──┘ └──┬──┘ └───┬───┘
                        │        │       │        │
                        ▼        │       ▼        │
                    ┌───────┐    │  ┌─────────┐   │
                    │  Byte │    │  │Distance │   │
                    │ Track │────┼──│  & TTC  │───┘
                    └───┬───┘    │  └────┬────┘
                        │        │       │
                        ▼        ▼       ▼
                    ┌───────────────────────────┐
                    │    Cockpit HUD Renderer    │
                    │  + ADAS Safety Warnings    │
                    └───────────────────────────┘
                                │
                    ┌───────────┴───────────┐
                    ▼                       ▼
            ┌──────────────┐      ┌─────────────────┐
            │  FastAPI Web │      │   ROS 2 Topics   │
            │  Dashboard   │      │ /perception/...  │
            └──────────────┘      └─────────────────┘
```

---

## Features

### Object Detection & Tracking
- **YOLOv8n** fine-tuned on KITTI Vision Benchmark (7,481 real driving images)
- **ByteTrack** multi-object tracker with 8-state Kalman filter
- Hungarian algorithm IoU-based association across frames
- 4 classes: car, pedestrian, cyclist, truck

### Lane Detection
- **Classical pipeline:** HLS/Sobel thresholding → BEV warp → sliding window histogram → 2nd-order polynomial fit
- **Deep learning:** YOLOv8-seg instance segmentation for drivable area
- Side-by-side comparison script with latency benchmarks
- Real-world curvature radius (m) and lateral offset computation

### Depth Estimation & Collision Safety
- **MiDaS** (Intel ISL) monocular depth with geometric fallback
- Ground-plane homography + median depth pooling for metric distance (m)
- Relative velocity estimation and Time-to-Collision (TTC)
- ADAS warnings: Forward Collision Warning (FCW), Automatic Emergency Braking (AEB), Lane Departure Warning (LDW)

### Simulator & ROS 2 Integration
- CARLA Simulator client with ego-vehicle spawning and RGB camera sensor
- ROS 2 Humble/Jazzy perception node with pub/sub topics
- Mock ROS 2 node for environments without ROS 2 installed

### Model Optimization
- ONNX export (opset 17) for cross-platform deployment
- TensorRT FP16 engine compilation for NVIDIA GPUs
- Comprehensive latency/FPS benchmarking across runtimes

---

## Benchmarks

Evaluated on 1280×720 driving video frames:

| Engine | Hardware | Mean Latency | FPS | Speedup |
|--------|----------|-------------|-----|---------|
| PyTorch FP32 | Apple M2 (CPU) | 27.3 ms | 36.6 | 1.00× |
| PyTorch MPS | Apple M2 (GPU) | 9.6 ms | 104.0 | **2.84×** |
| ONNX Runtime | CPU EP | 31.7 ms | 31.6 | 0.86× |
| TensorRT FP16 | NVIDIA T4 (CUDA) | **6.8 ms** | **147.1** | **4.02×** |

---

## Project Structure

```
├── app.py                          # FastAPI live streaming dashboard
├── configs/
│   ├── perception.yaml             # Full system configuration
│   └── kitti_yolo.yaml             # KITTI dataset config for YOLO training
├── data/
│   ├── videos/                     # Real road dashcam benchmark videos
│   │   ├── highway_driving.mp4
│   │   ├── curved_challenge.mp4
│   │   └── urban_pedestrians.mp4
│   └── scripts/                    # Dataset exploration & format converters
│       ├── explore_dataset.py
│       ├── convert_kitti_to_yolo.py
│       └── generate_sample_kitti.py
├── notebooks/
│   └── kitti_yolo_finetune.ipynb   # Colab notebook: KITTI fine-tuning on T4 GPU
├── perception/
│   ├── pipeline.py                 # End-to-end perception coordinator
│   ├── detection/
│   │   ├── yolo_detector.py        # YOLO inference wrapper (MPS/CUDA/CPU)
│   │   └── train_yolo.py           # Fine-tuning script with W&B support
│   ├── tracking/
│   │   ├── byte_track.py           # ByteTrack multi-object tracker
│   │   ├── kalman_filter.py        # 8-state Kalman filter
│   │   └── matching.py             # Hungarian algorithm IoU association
│   ├── lane_detection/
│   │   ├── classical_lane.py       # OpenCV sliding window + polynomial
│   │   ├── seg_lane.py             # Deep learning segmentation
│   │   └── compare_lanes.py        # Classical vs DL comparison
│   ├── depth_estimation/
│   │   ├── midas_depth.py          # MiDaS monocular depth
│   │   └── distance_estimator.py   # Metric distance + TTC + ADAS
│   ├── fusion/
│   │   └── bev_radar.py            # Top-down BEV radar visualizer
│   └── visualizer/
│       └── hud_display.py          # Cockpit HUD renderer
├── simulator/
│   ├── carla_client.py             # CARLA Python API client
│   └── carla_streamer.py           # Video stream manager
├── ros2_bridge/
│   ├── ros2_perception_node.py     # ROS 2 perception publisher
│   ├── mock_ros2_node.py           # Zero-dependency ROS 2 emulator
│   ├── package.xml
│   ├── setup.py
│   └── launch/
│       └── perception_launch.py
├── optimization/
│   ├── export_onnx.py              # PyTorch → ONNX export
│   ├── export_tensorrt.py          # ONNX → TensorRT FP16 compilation
│   ├── onnx_inference.py           # ONNX Runtime inference wrapper
│   └── benchmark.py                # Cross-runtime latency benchmark
├── experiments/
│   └── wandb_logger.py             # Weights & Biases metric logger
├── scripts/
│   ├── run_perception_demo.py      # 1-click master runner
│   └── generate_demo_video.py      # Demo video with ADAS reactions
├── tests/                          # Automated unit tests (9 tests)
├── templates/
│   └── index.html                  # Live web dashboard UI
├── docker/
│   ├── Dockerfile.tensorrt
│   ├── docker-compose.yml
│   └── colab_tensorrt_demo.ipynb
└── requirements.txt
```

---

## Quick Start

### 1. Install Dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Fine-Tune YOLO on KITTI (Google Colab Recommended)

Open `notebooks/kitti_yolo_finetune.ipynb` in Google Colab with a T4 GPU runtime:
- Downloads the real KITTI 2D Object Detection dataset
- Converts annotations to YOLO format
- Fine-tunes YOLOv8n for 30 epochs
- Exports to ONNX
- Download `best.pt` → place in `perception/detection/weights/`

Or fine-tune locally:
```bash
python perception/detection/train_yolo.py --epochs 30 --batch 8 --device cpu
```

### 3. Run the Live Dashboard

```bash
python app.py
# Open http://localhost:8000
```

Switch between scenarios from the sidebar controls.

### 4. Run All Pipeline Steps

```bash
python scripts/run_perception_demo.py --mode full --frames 120
```

Modes: `eda` | `train` | `lane` | `benchmark` | `video` | `ros2` | `full`

### 5. Run Tests

```bash
pytest tests/ -v
```

All 9 unit tests cover object detection, Kalman filtering, ByteTrack ID consistency, lane polynomial fitting, and monocular depth estimation.

### 6. ONNX Export & TensorRT Benchmark

```bash
python scripts/run_perception_demo.py --mode benchmark
```

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Object Detection | YOLOv8 (Ultralytics) |
| Multi-Object Tracking | ByteTrack + Kalman Filter |
| Lane Detection | OpenCV (classical) + YOLOv8-seg |
| Depth Estimation | MiDaS (Intel ISL) |
| Simulator | CARLA 0.9.x |
| Communication | ROS 2 Humble / Jazzy |
| Model Optimization | ONNX Runtime, NVIDIA TensorRT |
| Experiment Tracking | Weights & Biases |
| Web Dashboard | FastAPI + MJPEG Streaming |
| Training Dataset | KITTI Vision Benchmark |

---

## Datasets

| Dataset | Purpose | Size |
|---------|---------|------|
| [KITTI Vision Benchmark](http://www.cvlibs.net/datasets/kitti/) | YOLO fine-tuning (primary) | 7,481 images |
| [BDD100K](https://www.bdd100k.com/) | Alternative training | 100K images |
| [CULane](https://xingangpan.github.io/projects/CULane.html) | Lane detection evaluation | 133K images |
| Real dashcam videos | Live pipeline benchmarks | 3 clips |

---

## License

Apache License 2.0
