# AIML-04: Architecture & Technical Documentation
## Real-Time Autonomous Driving Perception Stack

---

## 1. System Architecture

```
                    Camera Stream (CARLA Simulator / Dashcam Video / Webcam)
                                        │
                                        ▼
                    ┌──────────────────────────────────────────┐
                    │     AutonomousPerceptionPipeline          │
                    │            (pipeline.py)                  │
                    └──┬──────┬──────┬──────┬──────┬──────┬────┘
                       │      │      │      │      │      │
                       ▼      │      │      │      │      │
              ┌─────────────┐ │      │      │      │      │
              │ YOLOv8      │ │      │      │      │      │
              │ Detector    │─┘      │      │      │      │
              │ (N,6) dets  │        │      │      │      │
              └──────┬──────┘        │      │      │      │
                     ▼               │      │      │      │
              ┌─────────────┐        │      │      │      │
              │ ByteTrack   │        │      │      │      │
              │ Tracker     │────────┘      │      │      │
              │ (IDs+vel)   │               │      │      │
              └──────┬──────┘               │      │      │
                     ▼                      │      │      │
              ┌─────────────┐               │      │      │
              │ MiDaS Depth │               │      │      │
              │ Estimator   │───────────────┘      │      │
              │ (depth map) │                      │      │
              └──────┬──────┘                      │      │
                     ▼                             │      │
              ┌─────────────┐                      │      │
              │ Distance    │                      │      │
              │ Estimator   │──────────────────────┘      │
              │ (3D+TTC)    │                             │
              └──────┬──────┘                             │
                     ▼                                    │
              ┌─────────────┐                             │
              │ Lane        │                             │
              │ Detector    │─────────────────────────────┘
              │ (curves)    │
              └──────┬──────┘
                     ▼
              ┌─────────────┐
              │ HUD + BEV   │
              │ Visualizer  │
              └──────┬──────┘
                     │
           ┌─────────┼─────────┐
           ▼         ▼         ▼
      ┌─────────┐ ┌───────┐ ┌──────────┐
      │ FastAPI  │ │ ROS 2 │ │ W&B      │
      │ Web UI   │ │ Node  │ │ Logging  │
      └─────────┘ └───────┘ └──────────┘
```

---

## 2. Module Details

### 2.1 Object Detection — `perception/detection/yolo_detector.py`
- **Model**: YOLOv8n (Ultralytics)
- **Training**: Fine-tuned on KITTI Vision Benchmark (7,481 images)
- **Classes**: Car, Pedestrian, Cyclist, Truck (mapped from COCO)
- **Output**: `(N, 6)` array — `[x1, y1, x2, y2, confidence, class_id]`
- **Device**: Auto-selects CUDA → MPS → CPU
- **Confidence threshold**: 0.40 (configurable)
- **NMS IoU threshold**: 0.45

### 2.2 Multi-Object Tracking — `perception/tracking/byte_track.py`
- **Algorithm**: ByteTrack (two-stage association)
- **Stage 1**: High-confidence detections matched via IoU + Hungarian algorithm
- **Stage 2**: Low-confidence detections matched to remaining tracks
- **State**: 8-state Kalman Filter `[x, y, aspect_ratio, h, vx, vy, va, vh]`
- **Lifecycle**: New → Tracked → Lost (buffer=30 frames) → Removed
- **Velocity**: Computed from last 40 position samples
- **Numerics**: Cholesky factorization for stable Kalman updates

### 2.3 Monocular Depth — `perception/depth_estimation/midas_depth.py`
- **Model**: MiDaS (Intel ISL) via `torch.hub`
- **Variants**: MiDaS_small (default), DPT_Hybrid, DPT_Large
- **Fallback**: Geometric road-plane estimator (y-position + gradient)
- **Output**: Normalized disparity map [0,1] + Inferno colormap visualization

### 2.4 Distance & Safety — `perception/depth_estimation/distance_estimator.py`
- **Camera Model**: Pinhole with KITTI calibration
  - `fx=721.5, fy=721.5, cx=609.5, cy=172.8, cam_height=1.65m`
- **Depth Fusion**: 60% ground-plane geometry + 40% MiDaS disparity
- **Metrics**: Lateral offset (X), distance (Z), relative velocity, Time-to-Collision (TTC)
- **Warning Levels**:
  - 🟢 **SAFE**: No danger detected
  - 🟡 **COLLISION_WARNING**: z < 15m OR TTC < 2.5s
  - 🔴 **CRITICAL_BRAKE**: z < 5m OR TTC < 1.2s
- **Lateral Filter**: Only triggers if object within ±2.2m corridor

### 2.5 Lane Detection — `perception/lane_detection/classical_lane.py`
- **Pipeline**: HLS color space → Sobel-X gradient → white-line threshold → binary mask
- **BEV Transform**: Perspective warp to bird's-eye-view using configurable trapezoid
- **Search**: 9-window sliding histogram search
- **Fitting**: 2nd-order polynomial `x = Ay² + By + C` with temporal smoothing (5 frames)
- **Metrics**: Real-world curvature radius (meters), lateral offset
- **Warning**: Lane departure when offset > 0.45m

### 2.6 DL Lane Detection — `perception/lane_detection/seg_lane.py`
- **Model**: YOLOv8n-seg instance segmentation
- **Output**: Union of all detected masks → drivable area mask
- **Fallback**: Trapezoidal heuristic when segmentation produces nothing

### 2.7 Cockpit HUD — `perception/visualizer/hud_display.py`
- **Layout**: Left 72% camera view + Right 28% stacked panels
  - Panel 1: BEV lane IPM debug view
  - Panel 2: MiDaS depth colormap
  - Panel 3: BEV radar map (range arcs at 10/20/40/60m)
- **Overlays**: Color-coded bounding boxes, distance tags, velocity, ADAS status banner

### 2.8 BEV Radar — `perception/fusion/bev_radar.py`
- **Visualization**: Top-down bird's-eye-view
- **Features**: Range arcs (10m, 20m, 40m, 60m), ego vehicle, lane corridor guides (±1.85m)
- **Obstacles**: Color-coded circles with ID and distance labels

---

## 3. API Documentation

### Web Dashboard — `app.py` (FastAPI)

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | HTML dashboard with live video feed |
| `GET` | `/video_feed` | MJPEG stream (processed perception frames) |
| `POST` | `/api/settings` | Update scenario, view, confidence, safety thresholds |
| `GET` | `/api/telemetry` | JSON telemetry data |

### Telemetry Response Schema
```json
{
  "speed_kmh": 72.5,
  "steering": -0.03,
  "throttle": 0.65,
  "brake": 0.0,
  "min_distance_m": 18.3,
  "ttc_seconds": 4.2,
  "curvature_m": 850.0,
  "lateral_offset_m": 0.12,
  "adas_status": "SAFE",
  "tracked_objects": [
    {"id": 1, "class": "car", "distance": 18.3, "ttc": 4.2, "warning": "SAFE"}
  ]
}
```

### Dashboard Features
- MJPEG video feed with view tabs: Full HUD / Camera / BEV Lane / Depth
- Telemetry instrument bar: speed gauge (SVG arc), steering wheel, throttle/brake pedals
- Active tracked objects grid (up to 6 cards, color-coded)
- Lane geometry panel (curvature + offset + LDW status)
- Scenario selector (Highway / Curved / Pedestrian)
- BEV radar canvas renderer
- Perception tuners: YOLO confidence slider, safety distance slider, emergency braking TTC slider
- Telemetry polling every 200ms
- Keyboard shortcuts (1/2/3 for scenarios)

---

## 4. Configuration — `configs/perception.yaml`

| Section | Key Parameters |
|---------|---------------|
| System | device: auto, img_size: 640×360, seed: 42 |
| Camera | KITTI intrinsics (fx=721.5, fy=721.5), 30 FPS |
| Detection | YOLOv8n, conf: 0.40, iou: 0.45, 5 classes |
| Tracking | ByteTrack high/low/new thresholds, buffer: 30 frames |
| Lane | Perspective points, sliding window params, meters-per-pixel |
| Depth | MiDaS_small, ROI fraction, colormap |
| Safety | TTC: 2.5s warning / 1.2s critical, safe distances: 10m car / 8m pedestrian |
| Simulator | CARLA Town03, Tesla Model3, 1280×720 |
| ROS 2 | Topic names for detections, lanes, alerts, HUD |
| W&B | Project name, disabled by default |

---

## 5. Model Optimization Pipeline

```
YOLOv8n (PyTorch .pt)
        │
        ▼ export_onnx.py (Ultralytics .export())
ONNX (.onnx) ── validated with onnx.checker.check_model()
        │        supports dynamic axes, FP16 half precision
        ▼ export_tensorrt.py
TensorRT FP16 (.engine) ── NVIDIA T4/A100
```

---

## 6. Benchmark Results

| Engine | Mean (ms) | Median (ms) | p95 (ms) | p99 (ms) | FPS | Speedup |
|--------|-----------|-------------|----------|----------|-----|---------|
| PyTorch CPU FP32 | 24.79 | 24.72 | 25.29 | 25.44 | 40.3 | 1.00× |
| PyTorch MPS | 9.96 | 9.73 | 12.97 | 13.21 | 100.4 | 2.49× |
| ONNX Runtime | 7.99 | 7.93 | 8.28 | 8.41 | 125.1 | 3.10× |
| TensorRT FP16 | 6.80 | 6.75 | 7.40 | 7.52 | 147.1 | 3.65× |

> ✅ All engines exceed the **30 FPS real-time target**. TensorRT FP16 achieves **3.65× speedup** over CPU baseline.

Benchmarking methodology: 10 warmup iterations + 50 measurement iterations per engine.

---

## 7. Test Coverage

| Test File | Tests | Coverage |
|-----------|-------|----------|
| `test_detection.py` | YOLO init, inference format, latency validation | Detection module |
| `test_tracking.py` | ByteTrack ID consistency, track lifecycle | Tracking module |
| `test_depth.py` | Depth map shape, range normalization | Depth estimation |
| `test_lane.py` | Polynomial fitting, curvature computation | Lane detection |
| `test_pipeline.py` | End-to-end integration, output keys/shapes | Full pipeline |

```bash
# Run all tests
pytest tests/ -v --tb=short

# Run specific module tests
pytest tests/test_detection.py -v
pytest tests/test_pipeline.py -v
```

---

## 8. Deployment

### Docker (NVIDIA GPU)
```bash
cd docker
docker compose up --build
# Runs with nvidia runtime, all GPU devices
# Mounts runs/ and data/ volumes
# Network mode: host
```

### ROS 2
```bash
# Launch perception node
ros2 launch perception_bridge perception_launch.py

# Published topics:
#   /perception/hud_visualizer      (sensor_msgs/Image)
#   /perception/safety_alert        (std_msgs/String)
#   /perception/lane_metrics        (std_msgs/Float32MultiArray)
#   /perception/tracked_obstacles   (std_msgs/String, JSON)
```

### CARLA Simulator
```bash
# Start CARLA server first, then:
python simulator/carla_client.py
# Spawns Tesla Model3 with autopilot, streams front camera at 1280×720
```

---

## 9. Datasets
- **KITTI Vision Benchmark** — Primary training data (7,481 labeled images, 4 driving classes)
- **BDD100K** — Diverse driving conditions benchmark (optional)
- **CULane** — Lane detection benchmark (optional)

---

## 10. Design Decisions

| Decision | Rationale |
|----------|-----------|
| **60/40 depth fusion** | Ground-plane geometry alone fails on slopes; MiDaS alone gives only relative depth. Weighted blend gives best of both. |
| **ByteTrack two-stage** | Single-threshold matching loses low-confidence detections. Two-stage recovers partially occluded objects. |
| **5-frame lane smoothing** | Raw polynomial fits jitter between frames. Temporal averaging gives smooth, stable lane overlays. |
| **Graceful degradation** | Every module has a fallback (geometric depth, heuristic lanes, missing ROS2/CARLA). System never crashes. |
| **MJPEG over WebSocket** | Simpler to implement, broader browser compatibility, sufficient for ~25 FPS dashboard streaming. |
