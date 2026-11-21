"""Cockpit heads-up display renderer for the perception stack."""

from typing import Dict, List, Optional
import cv2
import numpy as np

from perception.fusion.bev_radar import BEVRadarVisualizer


class HUDVisualizer:
    def __init__(self, output_width: int = 1280, output_height: int = 720):
        self.output_w = output_width
        self.output_h = output_height
        self.radar_vis = BEVRadarVisualizer(size=240, max_range_m=50.0)

    def render_hud(
        self,
        front_frame_bgr: np.ndarray,
        lane_info: Dict,
        tracked_objects: List[Dict],
        depth_colored: np.ndarray,
        fps: float = 30.0
    ) -> np.ndarray:
        """
        Compose a multi-panel HUD: main camera (left), BEV lane / depth /
        radar stack (right), and an ADAS warning banner (top).
        """
        canvas = np.zeros((self.output_h, self.output_w, 3), dtype=np.uint8)

        main_w = int(self.output_w * 0.72)
        side_w = self.output_w - main_w

        main_img = front_frame_bgr.copy()

        has_critical_brake = any(o.get("warning_level") == "CRITICAL_BRAKE" for o in tracked_objects)
        has_collision_warn = any(o.get("warning_level") == "COLLISION_WARNING" for o in tracked_objects)
        has_lane_departure = lane_info.get("departure_warning", False)

        # draw bounding boxes with distance tags
        for obj in tracked_objects:
            bbox = obj.get("bbox", [0, 0, 0, 0])
            tid = obj.get("track_id", 0)
            cls_name = obj.get("class_name", "car")
            dist_m = obj.get("distance_m", 0.0)
            v_rel = obj.get("v_rel_mps", 0.0)
            warn = obj.get("warning_level", "SAFE")

            x1, y1, x2, y2 = [int(v) for v in bbox]

            if warn == "CRITICAL_BRAKE":
                box_color = (0, 0, 255)
                border_thick = 3
            elif warn == "COLLISION_WARNING":
                box_color = (0, 215, 255)
                border_thick = 2
            else:
                box_color = (0, 255, 100) if cls_name == "car" else (255, 100, 255)
                border_thick = 2

            cv2.rectangle(main_img, (x1, y1), (x2, y2), box_color, border_thick)

            tag = f"#{tid} {cls_name.upper()} | {dist_m:.1f}m"
            if abs(v_rel) > 0.5:
                tag += f" | {v_rel:+.1f}m/s"

            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(main_img, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), box_color, -1)
            cv2.putText(main_img, tag, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)

        main_resized = cv2.resize(main_img, (main_w, self.output_h))
        canvas[:, :main_w] = main_resized

        # side panel stack
        sub_h = self.output_h // 3

        bev_debug = lane_info.get("bev_debug")
        if bev_debug is None or bev_debug.size == 0:
            bev_debug = np.zeros((sub_h, side_w, 3), dtype=np.uint8)
        else:
            bev_debug = cv2.resize(bev_debug, (side_w, sub_h))
        cv2.putText(bev_debug, "BEV LANE IPM & POLYNOMIAL", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
        canvas[:sub_h, main_w:] = bev_debug

        if depth_colored is not None and depth_colored.size > 0:
            depth_sub = cv2.resize(depth_colored, (side_w, sub_h))
        else:
            depth_sub = np.zeros((sub_h, side_w, 3), dtype=np.uint8)
        cv2.putText(depth_sub, "MIDAS MONOCULAR DEPTH", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
        canvas[sub_h:2*sub_h, main_w:] = depth_sub

        radar_img = self.radar_vis.render(tracked_objects, lane_info.get("offset_m", 0.0))
        radar_sub = cv2.resize(radar_img, (side_w, self.output_h - 2 * sub_h))
        canvas[2*sub_h:, main_w:] = radar_sub

        # separators
        cv2.line(canvas, (main_w, 0), (main_w, self.output_h), (50, 60, 70), 2)
        cv2.line(canvas, (main_w, sub_h), (self.output_w, sub_h), (50, 60, 70), 1)
        cv2.line(canvas, (main_w, 2 * sub_h), (self.output_w, 2 * sub_h), (50, 60, 70), 1)

        # top telemetry banner
        banner_h = 44
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (self.output_w, banner_h), (15, 18, 22), -1)

        if has_critical_brake:
            cv2.rectangle(overlay, (main_w // 4, 4), (main_w * 3 // 4, banner_h - 4), (0, 0, 200), -1)
            status_text = "CRITICAL: EMERGENCY BRAKING ACTIVATED"
            status_color = (255, 255, 255)
        elif has_collision_warn:
            cv2.rectangle(overlay, (main_w // 4, 4), (main_w * 3 // 4, banner_h - 4), (0, 180, 220), -1)
            status_text = "WARNING: FORWARD COLLISION RISK"
            status_color = (0, 0, 0)
        elif has_lane_departure:
            cv2.rectangle(overlay, (main_w // 4, 4), (main_w * 3 // 4, banner_h - 4), (0, 140, 240), -1)
            status_text = "ALERT: LANE DEPARTURE DETECTED"
            status_color = (255, 255, 255)
        else:
            status_text = "ADAS SYSTEM: ALL SYSTEMS NORMAL"
            status_color = (0, 255, 150)

        canvas = cv2.addWeighted(overlay, 0.85, canvas, 0.15, 0)

        cv2.putText(canvas, f"PERCEPTION: {fps:.1f} FPS", (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        cv2.putText(canvas, f"TRACKS: {len(tracked_objects)}", (200, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1)

        curv = lane_info.get("curvature_m", 1000.0)
        offset = lane_info.get("offset_m", 0.0)
        cv2.putText(canvas, f"CURVE: {curv:.0f}m", (310, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1)
        cv2.putText(canvas, f"OFFSET: {offset:+.2f}m", (460, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1)

        (stw, _), _ = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.putText(canvas, status_text, (main_w // 2 - stw // 2, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_color, 2)

        return canvas
