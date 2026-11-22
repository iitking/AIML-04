"""
End-to-end perception pipeline coordinator.

Chains object detection, multi-object tracking, lane estimation,
monocular depth, distance/TTC computation, and HUD rendering into
a single process_frame() call.
"""

import time
from typing import Dict, Optional, Tuple
import cv2
import numpy as np

from perception.detection.yolo_detector import YOLODetector
from perception.tracking.byte_track import ByteTracker
from perception.lane_detection.classical_lane import ClassicalLaneDetector
from perception.depth_estimation.midas_depth import MiDaSDepthEstimator
from perception.depth_estimation.distance_estimator import DistanceEstimator
from perception.visualizer.hud_display import HUDVisualizer


class AutonomousPerceptionPipeline:
    def __init__(
        self,
        weights_path: str = "yolov8n.pt",
        depth_model_type: str = "MiDaS_small",
        device: str = "auto",
        conf_thresh: float = 0.40,
        img_size: Tuple[int, int] = (1280, 720)
    ):
        self.img_w, self.img_h = img_size

        print("[pipeline] initializing perception stack...")
        self.detector = YOLODetector(weights_path=weights_path, conf_thresh=conf_thresh, device=device)
        self.tracker = ByteTracker(track_thresh=conf_thresh, track_low_thresh=0.15, frame_rate=30)
        self.lane_detector = ClassicalLaneDetector(img_size=img_size)
        self.depth_estimator = MiDaSDepthEstimator(model_type=depth_model_type, device=device)
        self.dist_estimator = DistanceEstimator(fps=30.0)
        self.hud_visualizer = HUDVisualizer(output_width=self.img_w, output_height=self.img_h)

        self.frame_count = 0
        self.latency_history = []
        print("[pipeline] ready.")

    def process_frame(self, frame_bgr: np.ndarray) -> Dict:
        """Run the full perception stack on one video frame."""
        t0 = time.perf_counter()
        self.frame_count += 1

        if (frame_bgr.shape[1], frame_bgr.shape[0]) != (self.img_w, self.img_h):
            img_in = cv2.resize(frame_bgr, (self.img_w, self.img_h))
        else:
            img_in = frame_bgr

        detections, det_lat_ms = self.detector.detect(img_in)

        class_names = ["car", "pedestrian", "cyclist", "truck"]
        active_tracks = self.tracker.update(detections, class_names=class_names)

        depth_map, depth_colored, depth_lat_ms = self.depth_estimator.estimate_depth(img_in)

        tracked_objects = self.dist_estimator.update_tracks(
            tracks=active_tracks,
            depth_map=depth_map,
            img_w=self.img_w,
            img_h=self.img_h
        )

        lane_info = self.lane_detector.detect(img_in)

        t1 = time.perf_counter()
        total_lat_ms = (t1 - t0) * 1000.0
        self.latency_history.append(total_lat_ms)
        if len(self.latency_history) > 30:
            self.latency_history.pop(0)
        current_fps = 1000.0 / max(1e-2, np.mean(self.latency_history))

        # assemble cockpit HUD
        lane_overlay = lane_info.get("annotated_frame", img_in)
        hud_frame = self.hud_visualizer.render_hud(
            front_frame_bgr=lane_overlay,
            lane_info=lane_info,
            tracked_objects=tracked_objects,
            depth_colored=depth_colored,
            fps=current_fps
        )

        return {
            "hud_frame": hud_frame,
            "raw_frame": img_in,
            "detections": detections,
            "tracked_objects": tracked_objects,
            "lane_info": lane_info,
            "depth_map": depth_map,
            "depth_colored": depth_colored,
            "fps": current_fps,
            "latency_ms": total_lat_ms,
            "det_lat_ms": det_lat_ms,
            "depth_lat_ms": depth_lat_ms
        }
