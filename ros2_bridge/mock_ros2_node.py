"""Mock ROS 2 pub-sub emulator for testing without a real ROS 2 install."""

import os
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import time
import json
from typing import Callable, Dict, List
import numpy as np

from simulator.carla_streamer import CarlaStreamer
from perception.pipeline import AutonomousPerceptionPipeline


class MockROS2Topic:
    def __init__(self, name: str, msg_type: str):
        self.name = name
        self.msg_type = msg_type
        self.subscribers: List[Callable] = []

    def subscribe(self, callback: Callable):
        self.subscribers.append(callback)

    def publish(self, message):
        for sub in self.subscribers:
            sub(message)


class MockROS2PerceptionSystem:
    def __init__(self, weights_path: str = "yolov8n.pt", device: str = "auto"):
        print("[mock_ros2] initializing pub/sub perception system...")

        self.topics = {
            "/carla/camera/image_raw": MockROS2Topic("/carla/camera/image_raw", "sensor_msgs/Image"),
            "/perception/hud_stream": MockROS2Topic("/perception/hud_stream", "sensor_msgs/Image"),
            "/perception/safety_alert": MockROS2Topic("/perception/safety_alert", "std_msgs/String"),
            "/perception/lane_metrics": MockROS2Topic("/perception/lane_metrics", "std_msgs/Float32MultiArray"),
            "/perception/obstacles": MockROS2Topic("/perception/obstacles", "std_msgs/String")
        }

        self.pipeline = AutonomousPerceptionPipeline(weights_path=weights_path, device=device)

        self.topics["/carla/camera/image_raw"].subscribe(self._on_image_received)
        self.topics["/perception/safety_alert"].subscribe(self._on_safety_alert)

    def _on_image_received(self, frame_bgr: np.ndarray):
        results = self.pipeline.process_frame(frame_bgr)

        self.topics["/perception/hud_stream"].publish(results["hud_frame"])

        tracked_objs = results["tracked_objects"]
        has_crit = any(o.get("warning_level") == "CRITICAL_BRAKE" for o in tracked_objs)
        has_warn = any(o.get("warning_level") == "COLLISION_WARNING" for o in tracked_objs)

        if has_crit:
            alert = "CRITICAL_BRAKE"
        elif has_warn:
            alert = "COLLISION_WARNING"
        elif results["lane_info"].get("departure_warning"):
            alert = "LANE_DEPARTURE"
        else:
            alert = "ALL_CLEAR"

        self.topics["/perception/safety_alert"].publish(alert)

        curv = results["lane_info"].get("curvature_m", 1000.0)
        off = results["lane_info"].get("offset_m", 0.0)
        self.topics["/perception/lane_metrics"].publish([curv, off])

        obs_summary = [
            f"ID{o['track_id']}({o['class_name']}): {o['distance_m']:.1f}m"
            for o in tracked_objs
        ]
        self.topics["/perception/obstacles"].publish(obs_summary)

    def _on_safety_alert(self, alert_str: str):
        if alert_str != "ALL_CLEAR":
            print(f"  /perception/safety_alert: {alert_str}")

    def run_simulation(self, num_frames: int = 60):
        print(f"[mock_ros2] streaming {num_frames} frames through ROS 2 topics...")
        streamer = CarlaStreamer()
        for frame_idx, frame in streamer.stream_frames(max_frames=num_frames):
            self.topics["/carla/camera/image_raw"].publish(frame)
            if frame_idx % 15 == 0:
                print(f"  frame {frame_idx}/{num_frames}")
        print("[mock_ros2] simulation complete")


if __name__ == "__main__":
    mock_system = MockROS2PerceptionSystem()
    mock_system.run_simulation(num_frames=30)
