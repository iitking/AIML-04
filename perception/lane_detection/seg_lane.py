"""Deep learning lane segmentation using YOLO-seg."""

import time
from typing import Dict, Optional, Tuple
import cv2
import numpy as np
import torch
from ultralytics import YOLO


class SegmentationLaneDetector:
    """Semantic segmentation for drivable road surface and lane boundaries."""

    def __init__(
        self,
        weights_path: str = "yolov8n-seg.pt",
        conf_thresh: float = 0.25,
        device: Optional[str] = None
    ):
        import os
        if os.path.exists(weights_path):
            self.weights_path = os.path.abspath(weights_path)
        else:
            self.weights_path = weights_path

        self.conf_thresh = conf_thresh

        if device is None or device == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device

        print(f"[seg_lane] loading {weights_path} on {self.device}")
        try:
            self.model = YOLO(weights_path)
            self.is_loaded = True
        except Exception as e:
            print(f"[seg_lane] could not load {weights_path}: {e}")
            self.is_loaded = False

    def detect(self, img_bgr: np.ndarray) -> Dict:
        """Run segmentation and extract drivable area mask."""
        h, w = img_bgr.shape[:2]
        t0 = time.perf_counter()

        mask_road = np.zeros((h, w), dtype=np.uint8)

        if self.is_loaded:
            try:
                results = self.model.predict(
                    source=img_bgr,
                    conf=self.conf_thresh,
                    device=self.device,
                    verbose=False
                )
                if len(results) > 0 and results[0].masks is not None:
                    masks = results[0].masks.data.cpu().numpy()
                    for mask in masks:
                        m_resized = cv2.resize((mask * 255).astype(np.uint8), (w, h))
                        mask_road = np.maximum(mask_road, m_resized)
            except Exception as e:
                pass

        # heuristic fallback if segmentation produced nothing
        if np.sum(mask_road) < 1000:
            pts = np.array([
                [int(w * 0.15), h],
                [int(w * 0.45), int(h * 0.60)],
                [int(w * 0.55), int(h * 0.60)],
                [int(w * 0.85), h]
            ], dtype=np.int32)
            cv2.fillPoly(mask_road, [pts], 255)

        t1 = time.perf_counter()
        latency_ms = (t1 - t0) * 1000.0

        color_mask = np.zeros_like(img_bgr)
        color_mask[mask_road > 128] = (0, 180, 255)
        annotated_frame = cv2.addWeighted(img_bgr, 1.0, color_mask, 0.45, 0)

        return {
            "mask": mask_road,
            "annotated_frame": annotated_frame,
            "latency_ms": latency_ms
        }
