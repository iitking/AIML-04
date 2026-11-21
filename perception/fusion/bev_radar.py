"""Top-down BEV radar map visualizer for tracked obstacles."""

from typing import Dict, List
import cv2
import numpy as np


class BEVRadarVisualizer:
    def __init__(self, size: int = 360, max_range_m: float = 60.0, lateral_range_m: float = 20.0):
        self.size = size
        self.max_range_m = max_range_m
        self.lateral_range_m = lateral_range_m

    def render(self, object_3d_list: List[Dict], lane_offset_m: float = 0.0) -> np.ndarray:
        """Draw a top-down radar view with ego vehicle and surrounding objects."""
        bev = np.zeros((self.size, self.size, 3), dtype=np.uint8)
        bev[:] = (20, 24, 28)

        cx = self.size // 2
        bottom_y = int(self.size * 0.90)

        # range arcs
        for r_m in [10.0, 20.0, 40.0, 60.0]:
            pixel_r = int((r_m / self.max_range_m) * (bottom_y - 20))
            if pixel_r > 0:
                cv2.circle(bev, (cx, bottom_y), pixel_r, (60, 70, 75), 1, cv2.LINE_AA)
                cv2.putText(bev, f"{int(r_m)}m", (cx + 5, bottom_y - pixel_r + 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 140, 150), 1)

        # ego corridor guides
        left_lane_x = cx - int((1.85 / self.lateral_range_m) * (self.size / 2))
        right_lane_x = cx + int((1.85 / self.lateral_range_m) * (self.size / 2))
        cv2.line(bev, (left_lane_x, bottom_y), (left_lane_x, 30), (70, 90, 80), 1, cv2.LINE_AA)
        cv2.line(bev, (right_lane_x, bottom_y), (right_lane_x, 30), (70, 90, 80), 1, cv2.LINE_AA)

        # ego vehicle
        ego_w, ego_h = 20, 32
        cv2.rectangle(bev, (cx - ego_w // 2, bottom_y - ego_h), (cx + ego_w // 2, bottom_y), (0, 220, 100), -1)
        triangle = np.array([[cx, bottom_y - ego_h - 6], [cx - 6, bottom_y - ego_h], [cx + 6, bottom_y - ego_h]], np.int32)
        cv2.fillPoly(bev, [triangle], (0, 255, 120))

        # obstacles
        for obj in object_3d_list:
            x_m = obj.get("x_m", 0.0)
            z_m = obj.get("distance_m", 0.0)
            tid = obj.get("track_id", 0)
            cls_name = obj.get("class_name", "car")
            warning = obj.get("warning_level", "SAFE")

            if z_m <= 0 or z_m > self.max_range_m:
                continue

            pixel_x = int(cx + (x_m / self.lateral_range_m) * (self.size / 2))
            pixel_y = int(bottom_y - (z_m / self.max_range_m) * (bottom_y - 20))

            if not (0 <= pixel_x < self.size and 0 <= pixel_y < self.size):
                continue

            if warning == "CRITICAL_BRAKE":
                color, radius = (0, 0, 255), 8
            elif warning == "COLLISION_WARNING":
                color, radius = (0, 215, 255), 7
            else:
                color = (255, 180, 0) if cls_name == "car" else (220, 100, 255)
                radius = 6

            cv2.circle(bev, (pixel_x, pixel_y), radius, color, -1, cv2.LINE_AA)
            cv2.circle(bev, (pixel_x, pixel_y), radius + 2, (255, 255, 255), 1, cv2.LINE_AA)

            lbl = f"ID{tid}:{z_m:.1f}m"
            cv2.putText(bev, lbl, (pixel_x + 8, pixel_y + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (230, 230, 230), 1)

        cv2.putText(bev, "BEV RADAR SENSOR MAP", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1)
        return bev
