# 📝 Individual Reflection
## AI/ML Internship at Nexvia Technologies

---

## Overview

During my internship at Nexvia Technologies, I was assigned two challenging AI/ML projects that pushed me to grow as both an ML engineer and a full-stack developer. This reflection covers what I learned, what I owned, and how these experiences shaped my technical growth.

---

## Project 1: AIML-04 — Real-Time Autonomous Driving Perception Stack

### What I Learned

**Deep Learning for Perception**
I gained hands-on experience with YOLOv8 object detection, fine-tuning on the KITTI dataset, and understanding how detection models work in real-world driving scenarios. The gap between "model works on a benchmark" and "model works in a real-time pipeline" was eye-opening — handling variable frame sizes, maintaining consistent FPS, and dealing with edge cases like partial occlusions all required careful engineering.

**Multi-Object Tracking**
Implementing ByteTrack from scratch with Kalman filters was one of the most educational parts of the internship. Understanding the two-stage association strategy — matching high-confidence detections first, then salvaging low-confidence ones — taught me how production tracking systems handle noisy inputs without losing track of partially visible objects.

**Monocular Depth Estimation**
Learning about MiDaS and the challenge of converting relative depth to metric distances was fascinating. The key insight was that neither pure geometry nor pure neural estimation works well alone — the solution of fusing them in a 60/40 weighted blend was something I developed through extensive experimentation with different ratios.

**Computer Vision Fundamentals**
Perspective transforms (BEV warping), sliding window algorithms, and polynomial curve fitting for lane detection gave me a deep appreciation for classical CV techniques that complement deep learning.

**Model Optimization**
The journey from PyTorch → ONNX → TensorRT taught me how critical deployment optimization is. Seeing the latency drop from 24.79ms to 6.80ms (a 3.65× speedup) was incredibly satisfying and demonstrated why optimization matters for real-time, safety-critical systems.

**System Integration**
Connecting perception modules into a coherent pipeline, handling real-time constraints at 25+ FPS, and building a web dashboard with live MJPEG streaming taught me how to think about *systems*, not just isolated models.

### What I Owned
- End-to-end perception pipeline design and implementation (6 chained modules)
- YOLOv8 fine-tuning on KITTI dataset (7,481 images, 4 driving classes)
- ByteTrack tracker with custom 8-state Kalman filter and Hungarian matching
- FastAPI web dashboard with MJPEG streaming and real-time telemetry polling
- Cross-runtime benchmarking infrastructure (PyTorch/MPS/ONNX/TensorRT)
- CARLA simulator integration and camera streaming
- ROS 2 bridge for robotics deployment (4 publisher topics)
- Complete test suite (5 test files covering all perception modules)

### Key Challenge
The hardest part was making distance estimation accurate. MiDaS gives relative depth, not metric distances. I solved this by fusing ground-plane geometry (using KITTI camera calibration: fx=721.5, cy=172.8, height=1.65m) with MiDaS disparity in a 60/40 weighted blend. This gave much more stable and accurate distance readings for ADAS safety warnings — critical when triggering emergency braking at 5m or collision warnings at 15m.

---

## Project 2: AIML-02 — AI-Assisted Medical Imaging & Diagnosis System

### What I Learned

**Medical Imaging Standards**
Working with DICOM files, understanding medical imaging standards (VOI LUT, MONOCHROME1 inversion, z-position sorting for CT slices), and integrating with Orthanc PACS was entirely new to me. The complexity of medical data formats gave me appreciation for why healthcare IT is a specialized field.

**Multi-Label Classification**
Building a DenseNet-121 classifier for 14 chest X-ray pathologies taught me key differences from single-label classification: BCELoss instead of CrossEntropy, sigmoid outputs instead of softmax, and the challenge of class imbalance when some pathologies appear in less than 1% of images.

**Model Explainability**
Implementing Grad-CAM helped me understand gradient-based visualization and why explainability matters in healthcare AI. When a model says "Pneumonia: 84.2% confidence," clinicians need to see *where* the model is looking to trust the prediction. Building this with both a library and a pure-PyTorch fallback taught me defensive programming.

**Full-Stack Development**
Building a complete platform with React frontend (7 pages, Zustand state management, TanStack React Query for data fetching), FastAPI backend (20+ endpoints with async SQLAlchemy), PostgreSQL database (5 tables with UUID PKs), Celery task queue, and Docker orchestration (8 services) gave me real production engineering experience.

**Security & Compliance**
Implementing JWT authentication with RBAC (admin/radiologist/viewer) and comprehensive audit logging taught me how security works in regulated industries. Every action — login, upload, review, deletion — is logged with the user, timestamp, and IP address.

**Async Architecture**
Using Celery with Redis for asynchronous ML inference was essential — running DenseNet-121 + U-Net + Grad-CAM can take several seconds, and blocking the API server would create terrible user experience. Learning to design async workflows with proper status tracking was valuable.

**MLOps Practices**
DVC for data versioning, MLflow for experiment tracking, Alembic for database migrations, and reproducible training pipelines showed me how ML projects should be managed in practice, not just in Jupyter notebooks.

### What I Owned
- Complete ML pipeline: DenseNet-121 classifier (14 classes) + MONAI U-Net segmenter + Grad-CAM explainability
- Backend API design and implementation (20+ REST endpoints with authentication and audit logging)
- Database schema design (5 tables with UUID PKs, proper foreign key relationships, indexed fields)
- React frontend with TypeScript (7 pages: Dashboard, Studies, Upload, Study Detail, Audit Log, Users Admin, Login)
- Docker Compose orchestration (8 services with health checks, named volumes, network isolation)
- NIH ChestX-ray14 training notebook for Google Colab (DenseNet-121, 10 epochs)
- Security architecture (JWT + bcrypt + RBAC + audit trail)
- DVC pipeline (4 stages: preprocess → train_classifier → train_segmenter → evaluate)

### Key Challenge
The biggest challenge was handling the full DICOM workflow — from upload through Orthanc PACS, to extraction of pixel data for ML inference, to storing results and generating previews for the frontend. Building robust fallbacks at each stage (synthetic previews when DICOM data isn't available, mock predictions when ML model weights aren't loaded, placeholder heatmaps when Grad-CAM fails) was essential for a smooth development experience and graceful degradation.

---

## Overall Growth

### Technical Skills Gained

| Area | Skills Acquired |
|------|----------------|
| **ML Engineering** | End-to-end ML pipelines — training, evaluation, optimization, deployment |
| **Computer Vision** | Object detection, tracking, segmentation, depth estimation, lane detection |
| **Full-Stack Dev** | React + TypeScript, FastAPI, PostgreSQL, Redis, Docker, Nginx |
| **MLOps** | DVC, MLflow, model versioning, reproducible pipelines, Celery task queues |
| **Systems Thinking** | Graceful degradation, async architectures, microservices, real-time constraints |

### Soft Skills Developed
- **Independent problem-solving**: Both projects required self-directed research, paper reading, and implementation
- **Technical documentation**: Writing clear READMEs, architecture docs, API references, and this reflection
- **Time management**: Balancing two complex projects with clear milestones and deliverables
- **Engineering judgment**: Knowing when to use a simple solution (classical lane detection) vs. a complex one (deep learning segmentation)

### What I Would Do Differently
1. **Start with comprehensive test coverage from day one** — writing tests after the fact is harder and less effective
2. **Set up CI/CD pipelines earlier** — automated testing and deployment saves time in the long run
3. **Spend more time on data augmentation** for the medical imaging classifier — data quality > model complexity
4. **Explore edge deployment (NVIDIA Jetson)** for the perception stack earlier in the project timeline
5. **Document design decisions as I make them** — it's hard to remember *why* I chose a 60/40 depth fusion ratio weeks later

---

## Conclusion

These internship projects gave me a rare opportunity to work across the full ML engineering spectrum — from reading research papers (ByteTrack, MiDaS, Grad-CAM, DenseNet) to building production systems (Docker, CI/CD, RBAC, audit logging). I built two fundamentally different systems: one focused on **real-time computer vision** with hard latency constraints, and another focused on **full-stack medical AI** with compliance requirements.

The experience confirmed my passion for applied ML engineering — the intersection of research and production where models meet real users and real constraints. I'm grateful for the challenging problems and the freedom to design solutions end-to-end.

---

*Nivesh Kumar Meena*
*AI/ML Intern, Nexvia Technologies*
*November 2026*
