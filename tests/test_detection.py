"""
Unit tests for Object Detection module.
"""

import numpy as np
import pytest
from perception.detection.yolo_detector import YOLODetector


def test_yolo_detector_initialization():
    detector = YOLODetector(weights_path="yolov8n.pt", device="cpu")
    assert detector is not None
    assert detector.device == "cpu"


def test_yolo_detector_inference():
    detector = YOLODetector(weights_path="yolov8n.pt", device="cpu")
    dummy_img = np.random.randint(0, 255, (384, 640, 3), dtype=np.uint8)
    dets, latency = detector.detect(dummy_img)

    assert isinstance(dets, np.ndarray)
    assert latency > 0.0
    if len(dets) > 0:
        assert dets.shape[1] == 6  # [x1, y1, x2, y2, score, class_id]
