"""
Object distance estimation and time-to-collision safety module.

Uses pinhole camera intrinsics + monocular depth to estimate real-world
metric distances, relative velocities, and collision warnings.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np


class DistanceEstimator:
    """Metric distance, ego 3D coordinates, relative speed, and ADAS warnings."""

    def __init__(
        self,
        fx: float = 721.5,
        fy: float = 721.5,
        cx: float = 609.5,
        cy: float = 172.8,
        cam_height_m: float = 1.65,
        fps: float = 30.0,
        warning_ttc_s: float = 2.5,
        critical_ttc_s: float = 1.2
    ):
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.cam_height_m = cam_height_m
        self.fps = fps
        self.dt = 1.0 / max(1.0, fps)
        self.warning_ttc_s = warning_ttc_s
        self.critical_ttc_s = critical_ttc_s

        self.distance_history: Dict[int, List[float]] = {}

    def estimate_distance_for_box(
        self,
        bbox: np.ndarray,
        depth_map: np.ndarray,
        img_w: int,
        img_h: int
    ) -> Tuple[float, float, float]:
        """Compute metric Z distance and lateral X offset for a bounding box."""
        x1, y1, x2, y2 = bbox
        x1 = max(0, min(int(x1), img_w - 1))
        x2 = max(0, min(int(x2), img_w - 1))
        y1 = max(0, min(int(y1), img_h - 1))
        y2 = max(0, min(int(y2), img_h - 1))

        box_w = max(1, x2 - x1)
        box_h = max(1, y2 - y1)

        # sample depth from bottom 30% of the box (ground contact region)
        roi_y_start = int(y1 + 0.70 * box_h)
        roi_depth = depth_map[roi_y_start:y2, x1:x2]

        if roi_depth.size > 0:
            median_disp = float(np.median(roi_depth))
        else:
            median_disp = float(depth_map[y2, int((x1 + x2) / 2)])

        # ground-plane geometry: Z = (fy * cam_height) / (y_bottom - cy)
        y_contact = y2
        delta_y = max(5.0, y_contact - self.cy)
        geom_dist_z = (self.fy * self.cam_height_m) / delta_y

        # disparity-based: Z ~ scale / (disp + eps)
        disp_dist_z = 35.0 / (median_disp + 0.08)

        # fuse both estimates
        z_m = float(0.6 * geom_dist_z + 0.4 * disp_dist_z)
        z_m = max(1.5, min(120.0, z_m))

        box_center_x = (x1 + x2) / 2.0
        x_m = float((box_center_x - self.cx) * z_m / self.fx)
        y_m = float((y_contact - self.cy) * z_m / self.fy)

        return x_m, y_m, z_m

    def update_tracks(
        self,
        tracks: List,
        depth_map: np.ndarray,
        img_w: int,
        img_h: int
    ) -> List[Dict]:
        """Update each track with 3D position, velocity, TTC, and safety warnings."""
        results = []

        for track in tracks:
            bbox = track.tlbr
            tid = track.track_id
            x_m, y_m, z_m = self.estimate_distance_for_box(bbox, depth_map, img_w, img_h)

            if tid not in self.distance_history:
                self.distance_history[tid] = []
            self.distance_history[tid].append(z_m)
            if len(self.distance_history[tid]) > 10:
                self.distance_history[tid].pop(0)

            # relative velocity (negative = closing)
            v_rel_mps = 0.0
            if len(self.distance_history[tid]) >= 3:
                hist = self.distance_history[tid]
                dz = hist[-1] - hist[0]
                dt = len(hist) * self.dt
                v_rel_mps = dz / max(1e-3, dt)

            # TTC only if approaching and in ego corridor
            ttc_s = float("inf")
            if v_rel_mps < -0.5:
                closing_speed = abs(v_rel_mps)
                ttc_s = z_m / closing_speed

            warning_level = "SAFE"
            if abs(x_m) < 2.2:
                if z_m < 5.0 or ttc_s < self.critical_ttc_s:
                    warning_level = "CRITICAL_BRAKE"
                elif z_m < 15.0 or ttc_s < self.warning_ttc_s:
                    warning_level = "COLLISION_WARNING"

            results.append({
                "track_id": tid,
                "class_id": track.class_id,
                "class_name": track.class_name,
                "bbox": bbox,
                "x_m": x_m,
                "y_m": y_m,
                "distance_m": z_m,
                "v_rel_mps": v_rel_mps,
                "ttc_s": ttc_s,
                "warning_level": warning_level
            })

        return results
