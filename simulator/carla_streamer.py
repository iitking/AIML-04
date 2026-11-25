"""
Camera streamer for the perception pipeline.

Streams real dashcam driving videos or live CARLA simulator frames
into the perception stack.
"""

import os
import time
from typing import Dict, Generator, Optional, Tuple
import cv2
import numpy as np

from simulator.carla_client import CarlaSimulatorClient

VIDEO_SCENARIO_PATHS = {
    "highway": "data/videos/highway_driving.mp4",
    "curved": "data/videos/curved_challenge.mp4",
    "harder_curves": "data/videos/harder_challenge.mp4",
    "pedestrian": "data/videos/urban_pedestrians.mp4",
    "lead_vehicle_brake": "data/videos/highway_driving.mp4",
    "pedestrian_cross": "data/videos/urban_pedestrians.mp4",
    "curving_road": "data/videos/curved_challenge.mp4",
    "normal_cruise": "data/videos/highway_driving.mp4"
}


class CarlaStreamer:
    """Prioritizes real dashcam videos, falls back to live CARLA if available."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 2000,
        width: int = 1280,
        height: int = 720,
        fps: int = 30
    ):
        self.width = width
        self.height = height
        self.fps = fps
        self.dt = 1.0 / fps

        self.client = CarlaSimulatorClient(host=host, port=port, img_width=width, img_height=height)
        self.use_live_carla = self.client.connect()
        if self.use_live_carla:
            self.use_live_carla = self.client.setup_ego_vehicle_and_camera()

        if self.use_live_carla:
            print("[streamer] connected to live CARLA")
        else:
            print("[streamer] using real dashcam video streams")

        self.active_source = "highway"
        self.cap = None
        self._init_video_capture(self.active_source)

    def _resolve_video_path(self, source_name: str) -> str:
        """Find the video file path for a given scenario name."""
        rel_path = VIDEO_SCENARIO_PATHS.get(source_name, "data/videos/highway_driving.mp4")
        if os.path.exists(rel_path):
            return rel_path

        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        cand = os.path.join(root, rel_path)
        if os.path.exists(cand):
            return cand

        vid_dir = os.path.join(root, "data", "videos")
        if os.path.exists(vid_dir):
            files = [f for f in os.listdir(vid_dir) if f.endswith((".mp4", ".avi", ".mov"))]
            if files:
                return os.path.join(vid_dir, files[0])

        return rel_path

    def _init_video_capture(self, source_name: str):
        """Open video capture for the selected driving clip."""
        video_path = self._resolve_video_path(source_name)
        new_cap = cv2.VideoCapture(video_path)

        if new_cap.isOpened():
            old_cap = self.cap
            self.cap = new_cap
            self.active_source = source_name
            if old_cap is not None:
                old_cap.release()
            total_f = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            print(f"[streamer] loaded {video_path} ({total_f} frames)")
        else:
            print(f"[streamer] could not open {video_path}")

    def set_source(self, source_name: str):
        """Switch the active driving clip."""
        if source_name != self.active_source:
            self._init_video_capture(source_name)

    def get_next_frame(self, source_name: Optional[str] = None) -> np.ndarray:
        """Read and return the next camera frame, looping at end."""
        if self.use_live_carla:
            frame = self.client.get_latest_frame(timeout=0.1)
            if frame is not None:
                return frame

        if source_name and source_name != self.active_source:
            self.set_source(source_name)

        if self.cap is None or not self.cap.isOpened():
            self._init_video_capture(self.active_source)

        ret, frame = self.cap.read()
        if not ret or frame is None:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self.cap.read()

        if ret and frame is not None:
            if (frame.shape[1], frame.shape[0]) != (self.width, self.height):
                frame = cv2.resize(frame, (self.width, self.height))
            return frame

        if self.active_source != "highway":
            self.set_source("highway")
            ret, frame = self.cap.read()
            if ret and frame is not None:
                return cv2.resize(frame, (self.width, self.height))

        return np.zeros((self.height, self.width, 3), dtype=np.uint8)

    def stream_frames(self, max_frames: Optional[int] = None) -> Generator[Tuple[int, np.ndarray], None, None]:
        """Yield (frame_id, frame_bgr) continuously."""
        frame_idx = 0
        try:
            while True:
                if max_frames is not None and frame_idx >= max_frames:
                    break
                frame = self.get_next_frame()
                yield frame_idx, frame
                frame_idx += 1
                time.sleep(self.dt * 0.5)
        finally:
            if self.use_live_carla:
                self.client.cleanup()
            if self.cap is not None:
                self.cap.release()
