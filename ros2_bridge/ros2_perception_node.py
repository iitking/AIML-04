"""
ROS 2 perception node for CARLA camera streams.

Subscribes to front camera images, runs the perception pipeline,
and publishes detections, lane metrics, and safety alerts.
"""

import json
from typing import Optional

try:
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import Image
    from std_msgs.msg import String, Float32MultiArray
    from cv_bridge import CvBridge
    ROS2_AVAILABLE = True
except ImportError:
    ROS2_AVAILABLE = False

from perception.pipeline import AutonomousPerceptionPipeline


if ROS2_AVAILABLE:
    class ROS2PerceptionNode(Node):
        def __init__(self):
            super().__init__("autonomous_perception_node")

            self.declare_parameter("weights_path", "yolov8n.pt")
            self.declare_parameter("depth_model", "MiDaS_small")
            self.declare_parameter("device", "auto")
            self.declare_parameter("image_topic", "/carla/ego_vehicle/camera/rgb/front/image_color")

            weights = self.get_parameter("weights_path").get_parameter_value().string_value
            depth_model = self.get_parameter("depth_model").get_parameter_value().string_value
            device = self.get_parameter("device").get_parameter_value().string_value
            image_topic = self.get_parameter("image_topic").get_parameter_value().string_value

            self.get_logger().info(f"subscribing to {image_topic}")

            self.cv_bridge = CvBridge()
            self.pipeline = AutonomousPerceptionPipeline(
                weights_path=weights,
                depth_model_type=depth_model,
                device=device
            )

            self.subscription = self.create_subscription(
                Image, image_topic, self.image_callback, 10
            )

            self.hud_pub = self.create_publisher(Image, "/perception/hud_visualizer", 10)
            self.alert_pub = self.create_publisher(String, "/perception/safety_alert", 10)
            self.lane_pub = self.create_publisher(Float32MultiArray, "/perception/lane_metrics", 10)
            self.obstacles_pub = self.create_publisher(String, "/perception/tracked_obstacles", 10)

            self.get_logger().info("perception node ready")

        def image_callback(self, msg: Image):
            try:
                frame_bgr = self.cv_bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            except Exception as e:
                self.get_logger().error(f"cv_bridge conversion failed: {e}")
                return

            results = self.pipeline.process_frame(frame_bgr)

            hud_msg = self.cv_bridge.cv2_to_imgmsg(results["hud_frame"], encoding="bgr8")
            hud_msg.header = msg.header
            self.hud_pub.publish(hud_msg)

            tracked_objs = results["tracked_objects"]
            has_crit = any(o.get("warning_level") == "CRITICAL_BRAKE" for o in tracked_objs)
            has_warn = any(o.get("warning_level") == "COLLISION_WARNING" for o in tracked_objs)

            alert_msg = String()
            if has_crit:
                alert_msg.data = "CRITICAL_BRAKE"
            elif has_warn:
                alert_msg.data = "COLLISION_WARNING"
            elif results["lane_info"].get("departure_warning"):
                alert_msg.data = "LANE_DEPARTURE"
            else:
                alert_msg.data = "ALL_CLEAR"
            self.alert_pub.publish(alert_msg)

            lane_msg = Float32MultiArray()
            lane_msg.data = [
                float(results["lane_info"].get("curvature_m", 1000.0)),
                float(results["lane_info"].get("offset_m", 0.0))
            ]
            self.lane_pub.publish(lane_msg)

            obs_msg = String()
            obs_msg.data = json.dumps([
                {
                    "id": o["track_id"],
                    "class": o["class_name"],
                    "x_m": o["x_m"],
                    "distance_m": o["distance_m"],
                    "v_rel_mps": o["v_rel_mps"],
                    "ttc_s": o["ttc_s"] if o["ttc_s"] != float("inf") else -1.0
                } for o in tracked_objs
            ])
            self.obstacles_pub.publish(obs_msg)


def main(args=None):
    if not ROS2_AVAILABLE:
        print("[ros2] rclpy not found — install ROS 2 or use the mock bridge")
        return

    rclpy.init(args=args)
    node = ROS2PerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
