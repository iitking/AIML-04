"""
Unit tests for Multi-Object Tracking & Kalman Filter.
"""

import numpy as np
import pytest
from perception.tracking.kalman_filter import KalmanBoxTracker
from perception.tracking.byte_track import ByteTracker, STrack


def test_kalman_filter_cycle():
    tracker = KalmanBoxTracker()
    # measurement: [x, y, a, h]
    m0 = np.array([200.0, 150.0, 1.2, 80.0])
    mean, cov = tracker.initiate(m0)
    assert mean.shape == (8,)
    assert cov.shape == (8, 8)

    # Predict
    pred_mean, pred_cov = tracker.predict(mean, cov)
    assert pred_mean.shape == (8,)

    # Update with new measurement moving right
    m1 = np.array([205.0, 150.0, 1.2, 80.0])
    upd_mean, upd_cov = tracker.update(pred_mean, pred_cov, m1)
    assert upd_mean.shape == (8,)


def test_bytetrack_id_consistency():
    STrack.reset_id()
    tracker = ByteTracker(track_thresh=0.4, track_low_thresh=0.1, new_track_thresh=0.5)

    # Frame 1: Detection of a vehicle at [100, 100, 200, 180]
    dets_f1 = np.array([[100.0, 100.0, 200.0, 180.0, 0.85, 0]])
    tracks_f1 = tracker.update(dets_f1)
    assert len(tracks_f1) == 1
    t1_id = tracks_f1[0].track_id

    # Frame 2: Vehicle moved slightly to [104, 101, 204, 181]
    dets_f2 = np.array([[104.0, 101.0, 204.0, 181.0, 0.82, 0]])
    tracks_f2 = tracker.update(dets_f2)
    assert len(tracks_f2) == 1
    t2_id = tracks_f2[0].track_id

    # Track ID should be consistently maintained across consecutive frames
    assert t1_id == t2_id
