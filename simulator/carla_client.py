"""CARLA simulator client for ego-vehicle spawning and camera sensor streaming."""

import time
import queue
from typing import Callable, Optional
import numpy as np


class CarlaSimulatorClient:
    """Connects to a running CARLA server, spawns an ego vehicle, and streams RGB frames."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 2000,
        town: str = "Town03",
        img_width: int = 1280,
        img_height: int = 720,
        fov: float = 90.0
    ):
        self.host = host
        self.port = port
        self.town = town
        self.img_width = img_width
        self.img_height = img_height
        self.fov = fov

        self.client = None
        self.world = None
        self.ego_vehicle = None
        self.camera_sensor = None
        self.frame_queue = queue.Queue(maxsize=10)
        self.is_connected = False

    def connect(self) -> bool:
        """Try to connect to a running CARLA server."""
        try:
            import carla
            print(f"[carla] connecting to {self.host}:{self.port}...")
            self.client = carla.Client(self.host, self.port)
            self.client.set_timeout(5.0)
            self.world = self.client.get_world()
            self.is_connected = True
            print(f"[carla] connected to {self.world.get_map().name}")
            return True
        except ImportError:
            print("[carla] carla python module not installed")
            self.is_connected = False
            return False
        except Exception as e:
            print(f"[carla] no server at {self.host}:{self.port} ({e})")
            self.is_connected = False
            return False

    def setup_ego_vehicle_and_camera(self) -> bool:
        """Spawn ego vehicle and mount a front RGB camera."""
        if not self.is_connected or self.world is None:
            return False

        import carla
        blueprint_lib = self.world.get_blueprint_library()

        vehicle_bp = blueprint_lib.filter("vehicle.tesla.model3")[0]
        vehicle_bp.set_attribute("role_name", "ego_vehicle")

        spawn_points = self.world.get_map().get_spawn_points()
        spawn_point = spawn_points[0] if spawn_points else carla.Transform()
        self.ego_vehicle = self.world.spawn_actor(vehicle_bp, spawn_point)
        self.ego_vehicle.set_autopilot(True)
        print("[carla] ego vehicle spawned with autopilot")

        cam_bp = blueprint_lib.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(self.img_width))
        cam_bp.set_attribute("image_size_y", str(self.img_height))
        cam_bp.set_attribute("fov", str(self.fov))
        cam_bp.set_attribute("sensor_tick", "0.033")

        cam_transform = carla.Transform(carla.Location(x=1.6, z=1.7))
        self.camera_sensor = self.world.spawn_actor(cam_bp, cam_transform, attach_to=self.ego_vehicle)
        self.camera_sensor.listen(self._on_camera_frame)
        print("[carla] front camera attached and streaming")
        return True

    def _on_camera_frame(self, image):
        """Callback for each incoming CARLA camera frame."""
        raw_data = np.frombuffer(image.raw_data, dtype=np.uint8)
        bgra = raw_data.reshape((image.height, image.width, 4))
        bgr = bgra[:, :, :3]

        if not self.frame_queue.full():
            self.frame_queue.put(bgr)

    def get_latest_frame(self, timeout: float = 0.5) -> Optional[np.ndarray]:
        """Get the latest camera frame from the queue."""
        try:
            return self.frame_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def cleanup(self):
        """Destroy spawned sensors and ego vehicle."""
        print("[carla] cleaning up actors...")
        if self.camera_sensor is not None:
            self.camera_sensor.stop()
            self.camera_sensor.destroy()
            self.camera_sensor = None
        if self.ego_vehicle is not None:
            self.ego_vehicle.destroy()
            self.ego_vehicle = None
        self.is_connected = False
