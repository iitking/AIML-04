"""
Unit tests for End-to-End Autonomous Perception Pipeline.
"""

import numpy as np
import pytest
from perception.pipeline import AutonomousPerceptionPipeline


def test_end_to_end_pipeline():
    pipeline = AutonomousPerceptionPipeline(
        weights_path="yolov8n.pt",
        depth_model_type="MiDaS_small",
        device="cpu",
        img_size=(640, 360)
    )

    dummy_frame = np.random.randint(0, 255, (360, 640, 3), dtype=np.uint8)
    res = pipeline.process_frame(dummy_frame)

    assert "hud_frame" in res
    assert "tracked_objects" in res
    assert "lane_info" in res
    assert "depth_map" in res
    assert "fps" in res
    assert res["hud_frame"].shape == (360, 640, 3)
