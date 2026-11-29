# 🎤 Final Internship Presentation — 10-Minute Outline
## Nexvia Technologies | AI/ML Division

---

## Slide 1: Title (30 seconds)

**"AI/ML Internship at Nexvia Technologies"**
- Nivesh Kumar Meena, November 2026
- Project Codes: AIML-04 & AIML-02
- Nexvia Technologies Logo

> **Speaker Notes:** Introduce yourself, your role as an AI/ML intern, and briefly mention that you'll present two projects you built from scratch.

---

## Slide 2: Agenda (15 seconds)

1. Project 1: Autonomous Driving Perception
2. Project 2: Medical Imaging AI System
3. Architecture Deep-Dives
4. Challenges & Solutions
5. Results & Demos
6. Key Learnings & Next Steps

---

## Slides 3–4: AIML-04 — Problem & Motivation (1 minute)

### The Problem
- Autonomous vehicles need to perceive their environment in **real-time**
- Multiple perception tasks must run simultaneously: detection, tracking, depth, lanes
- Safety-critical: false negatives in object detection can be fatal
- **Performance target**: >30 FPS for real-time operation

### Our Approach
- Unified perception pipeline chaining **6 specialized modules**
- YOLOv8 for detection, ByteTrack for tracking, MiDaS for depth
- Classical + DL hybrid lane detection
- ADAS safety warnings: Forward Collision Warning, Autonomous Emergency Braking, Lane Departure Warning

> **Speaker Notes:** Explain why autonomous driving perception is hard — multiple tasks, real-time constraints, safety requirements. Mention the KITTI dataset as the standard benchmark in this field.

---

## Slides 5–6: AIML-04 — Architecture & Design (1.5 minutes)

### Pipeline Architecture
- Show the system architecture diagram (ASCII or graphic)
- **6-module chain**: YOLO → ByteTrack → MiDaS → Distance → Lanes → HUD
- Each module's input/output clearly defined
- Multiple output targets: Web UI, ROS 2, W&B logging

### Key Design Decisions
| Decision | Why |
|----------|-----|
| ByteTrack two-stage association | Handles both high and low confidence detections |
| 60/40 depth fusion (geometric + neural) | Neither alone gives metric accuracy |
| 5-frame temporal smoothing | Eliminates lane polynomial jitter |
| Graceful degradation throughout | System never crashes, always has a fallback |

> **Speaker Notes:** Walk through the architecture diagram step by step. Emphasize the dual depth fusion as your own engineering solution.

---

## Slide 7: AIML-04 — Results & Demo (1 minute)

### Performance Benchmarks

| Engine | FPS | Speedup |
|--------|-----|---------|
| PyTorch CPU | 40.3 | 1.0× |
| PyTorch MPS (Apple) | 100.4 | 2.5× |
| ONNX Runtime | 125.1 | 3.1× |
| **TensorRT FP16** | **147.1** | **3.65×** |

### Demo Highlights
- ✅ Live cockpit HUD with BEV radar
- ✅ ADAS warnings triggering in real-time
- ✅ Web dashboard with adjustable parameters
- ✅ 5 test files with 9+ unit tests passing

> **Speaker Notes:** Show the benchmark table, emphasize ALL engines exceed 30 FPS target. Play the demo video or show screenshots of the dashboard. The 3.65× speedup from TensorRT is the headline number.

---

## Slides 8–9: AIML-02 — Problem & Motivation (1 minute)

### The Problem
- Radiologists face overwhelming workload (thousands of images per day)
- Diagnostic errors affect 10-15% of cases
- Need AI **assistance**, NOT replacement
- **Explainability is critical** for clinical trust

### Our Approach
- End-to-end platform: DICOM upload → AI analysis → radiologist review
- DenseNet-121 for 14 chest pathologies (NIH ChestX-ray14 dataset)
- Grad-CAM heatmaps for explainability — *show where the model is looking*
- Full audit trail for compliance

> **Speaker Notes:** Explain the clinical context — why radiologists need AI assistance. Stress that this is an assistive tool, not a replacement. The NIH ChestX-ray14 dataset has 112,120 images.

---

## Slides 10–11: AIML-02 — Architecture & Design (1.5 minutes)

### Microservices Architecture
- **8 Docker Compose services** working together
- Show architecture diagram: Nginx → React / FastAPI / Orthanc PACS
- Celery + Redis for asynchronous ML inference
- PostgreSQL with 5 tables + complete audit logs

### ML Pipeline (3 models)
| Model | Task | Input → Output |
|-------|------|----------------|
| DenseNet-121 | 14-class multi-label classification | (3,224,224) → 14 sigmoid probs |
| MONAI U-Net | Binary lung segmentation | (1,512,512) → lung mask |
| Grad-CAM | Attention visualization | model + image → heatmap overlay |

### Security
- JWT + bcrypt + RBAC (admin / radiologist / viewer)
- Every action logged in audit_logs table

> **Speaker Notes:** Walk through the microservices diagram. Explain the DICOM workflow: upload → Orthanc → Celery → ML → results. Highlight the three-model inference pipeline.

---

## Slide 12: AIML-02 — Results & Demo (1 minute)

### ML Performance
- 14 pathology labels with reference AUROCs (Wang et al. 2017 baseline)
- **Mean AUROC target: ≥0.70** (reference: 0.7453)
- Grad-CAM correctly highlights pathology regions on chest X-rays

### Platform Features Demo
- ✅ Complete DICOM workflow (upload → analyze → review)
- ✅ Dashboard with real-time statistics and recent studies
- ✅ Radiologist review with approve/reject/needs-review decisions
- ✅ 20+ REST API endpoints with Swagger documentation
- ✅ Full audit trail for compliance

> **Speaker Notes:** Show the reference AUROC table. Demo the web UI: login → dashboard → upload → AI predictions → heatmap overlay → radiologist review form.

---

## Slide 13: Challenges & Solutions (1 minute)

### AIML-04 Challenges

| Challenge | Solution |
|-----------|----------|
| Real-time performance (<30ms/frame) | ONNX + TensorRT FP16 optimization pipeline |
| Accurate metric distance estimation | Dual fusion: 60% geometric + 40% MiDaS disparity |
| Stable multi-object tracking | ByteTrack two-stage Hungarian association |
| Lane detection jitter | 5-frame temporal polynomial smoothing |

### AIML-02 Challenges

| Challenge | Solution |
|-----------|----------|
| Complex DICOM data handling | Orthanc PACS for standardized storage + pydicom |
| Model interpretability requirement | Grad-CAM with configurable target layers |
| Heavy async ML inference | Celery + Redis distributed task queue |
| Multi-label class imbalance | BCELoss + per-class threshold optimization |

> **Speaker Notes:** Be specific about each challenge and how you solved it. This demonstrates real problem-solving ability and engineering maturity.

---

## Slide 14: Next Steps (30 seconds)

### AIML-04 Future Work
- Multi-camera fusion (surround view perception)
- 3D object detection (PointPillars, BEVFormer)
- Edge deployment on NVIDIA Jetson Orin
- V2X communication integration

### AIML-02 Future Work
- Clinical validation study with partner hospitals
- FHIR HL7 interoperability standard
- Federated learning for privacy-preserving training
- Multi-modality support (CT, MRI beyond X-ray)

---

## Slide 15: Thank You & Q&A (30 seconds)

**Summary:**
- Two production-grade AI/ML systems built from scratch
- Technologies: PyTorch, FastAPI, React, Docker, ROS 2, CARLA, MONAI
- Full-stack ML engineering: research → implementation → deployment

**GitHub:** [Repository Link]
**Contact:** [Your Email]

> **"Thank you! I'm happy to answer any questions."**

---

## 📋 Presentation Tips

1. **Time management**: Practice to hit exactly 10 minutes — set a timer
2. **Demo video**: Pre-record demos in case of live demo failures
3. **Architecture diagrams**: Use large, clear fonts, explain step by step
4. **Lead with numbers**: 147 FPS, 14 pathologies, 8 Docker services, 20+ APIs
5. **Show challenges**: Demonstrating problem-solving ability matters more than features
6. **Confidence**: You built two production-grade systems from scratch — own it!
7. **Q&A prep**: Anticipate questions about: "Why ByteTrack vs DeepSORT?", "Why DenseNet vs ResNet?", "How would you scale this?"
