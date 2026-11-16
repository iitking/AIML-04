"""YOLO object detector wrapper with device auto-selection."""

import time
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import torch
from ultralytics import YOLO


class YOLODetector:
    """Detects cars, pedestrians, cyclists, and trucks using YOLOv8."""

    DEFAULT_CLASSES = {
        0: "car",
        1: "pedestrian",
        2: "cyclist",
        3: "truck"
    }

    # COCO class ids -> autonomous driving targets
    COCO_TO_DRIVING_MAP = {
        2: (0, "car"),         # car
        0: (1, "pedestrian"),  # person
        1: (2, "cyclist"),     # bicycle
        3: (2, "cyclist"),     # motorcycle
        5: (3, "truck"),       # bus
        7: (3, "truck")        # truck
    }

    def __init__(
        self,
        weights_path: str = "yolov8n.pt",
        conf_thresh: float = 0.40,
        iou_thresh: float = 0.45,
        device: Optional[str] = None
    ):
        import os
        if os.path.exists(weights_path):
            self.weights_path = os.path.abspath(weights_path)
        elif os.path.exists(os.path.join(os.path.dirname(__file__), "weights", weights_path)):
            self.weights_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "weights", weights_path))
        else:
            self.weights_path = weights_path

        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh

        if device is None or device == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device

        print(f"[yolo] loading {self.weights_path} on {self.device}")
        self.model = YOLO(self.weights_path)
        self.is_custom_trained = "kitti" in str(self.weights_path).lower() or "best" in str(self.weights_path).lower()

    def detect(self, img_bgr: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Run detection on a BGR frame.

        Returns (N, 6) array of [x1, y1, x2, y2, score, class_id] and latency in ms.
        """
        t0 = time.perf_counter()
        results = self.model.predict(
            source=img_bgr,
            conf=self.conf_thresh,
            iou=self.iou_thresh,
            device=self.device,
            verbose=False
        )
        t1 = time.perf_counter()
        latency_ms = (t1 - t0) * 1000.0

        detections = []
        if len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            xyxy = boxes.xyxy.cpu().numpy()
            conf = boxes.conf.cpu().numpy()
            cls_ids = boxes.cls.cpu().numpy().astype(int)

            for i in range(len(xyxy)):
                raw_cls = cls_ids[i]
                score = float(conf[i])
                box = xyxy[i]

                if self.is_custom_trained:
                    if raw_cls in self.DEFAULT_CLASSES:
                        detections.append([box[0], box[1], box[2], box[3], score, raw_cls])
                else:
                    if raw_cls in self.COCO_TO_DRIVING_MAP:
                        target_cls, _ = self.COCO_TO_DRIVING_MAP[raw_cls]
                        detections.append([box[0], box[1], box[2], box[3], score, target_cls])

        dets_array = np.array(detections, dtype=np.float32) if detections else np.empty((0, 6), dtype=np.float32)
        return dets_array, latency_ms

    def get_class_name(self, class_id: int) -> str:
        return self.DEFAULT_CLASSES.get(class_id, "unknown")
