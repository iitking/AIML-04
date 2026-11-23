"""
Unit tests for Lane Detection modules.
"""

import numpy as np
import pytest
from perception.lane_detection.classical_lane import ClassicalLaneDetector
from perception.lane_detection.seg_lane import SegmentationLaneDetector


def test_classical_lane_detector():
    detector = ClassicalLaneDetector(img_size=(1280, 720))
    dummy_img = np.zeros((720, 1280, 3), dtype=np.uint8)

    # Draw synthetic lane lines
    import cv2
    cv2.line(dummy_img, (580, 460), (300, 720), (255, 255, 255), 6)
    cv2.line(dummy_img, (700, 460), (980, 720), (255, 255, 255), 6)

    res = detector.detect(dummy_img)
    assert "curvature_m" in res
    assert "offset_m" in res
    assert "annotated_frame" in res
    assert res["annotated_frame"].shape == (720, 1280, 3)


def test_segmentation_lane_detector():
    detector = SegmentationLaneDetector(device="cpu")
    dummy_img = np.zeros((360, 640, 3), dtype=np.uint8)
    res = detector.detect(dummy_img)
    assert "mask" in res
    assert "annotated_frame" in res
    assert res["latency_ms"] > 0
