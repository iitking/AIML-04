"""
Unit tests for Monocular Depth and Distance Estimation.
"""

import numpy as np
import pytest
from perception.depth_estimation.midas_depth import MiDaSDepthEstimator
from perception.depth_estimation.distance_estimator import DistanceEstimator
from perception.tracking.byte_track import STrack


def test_depth_estimation():
    depth_model = MiDaSDepthEstimator(model_type="MiDaS_small", device="cpu")
    dummy_img = np.random.randint(0, 255, (360, 640, 3), dtype=np.uint8)

    depth_map, depth_colored, latency = depth_model.estimate_depth(dummy_img)
    assert depth_map.shape == (360, 640)
    assert depth_colored.shape == (360, 640, 3)
    assert latency > 0.0


def test_distance_and_ttc_estimator():
    dist_est = DistanceEstimator(fps=30.0)
    depth_map = np.ones((720, 1280), dtype=np.float32) * 0.5

    track = STrack([540, 400, 740, 550], 0.9, 0, "car")
    track.track_id = 1

    tracks_out = dist_est.update_tracks([track], depth_map, 1280, 720)
    assert len(tracks_out) == 1
    t = tracks_out[0]
    assert "distance_m" in t
    assert "warning_level" in t
    assert t["distance_m"] > 0.0
